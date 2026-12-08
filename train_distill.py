from __future__ import annotations

"""
train_distill.py  –  CoT Knowledge Distillation with LoRA + Two-Phase Training

Strategy:
  Phase 1 (epochs 1..phase1_epochs): SFT on originally-correct teacher traces only.
    The model first learns from high-quality correct examples.

  Phase 2 (remaining epochs): SFT on ALL traces (correct + gold-corrected).
    Gold-corrected traces (is_correct=False but answer fixed) now contribute
    at reduced weight. This is curriculum learning: easy → full dataset.

Both phases use:
  - Prompt masking: loss computed only on reasoning + answer tokens
  - Weighted per-sample cross-entropy loss
  - LoRA r=32 for sufficient model capacity
  - Correct gradient accumulation

Built on top of the starter code skeleton (same CLI args preserved).
"""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

try:
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False

try:
    from transformers import BitsAndBytesConfig
    HAS_BNB = True
except ImportError:
    HAS_BNB = False

LOGGER = logging.getLogger(__name__)

# ── SYSTEM_PROMPT — identical in dataset_generation.py and inference_eval.py ─
SYSTEM_PROMPT = (
    "You are an expert multilingual reasoning assistant. "
    "For each multiple-choice question:\n"
    "1. Reason step-by-step inside <reasoning>...</reasoning> tags "
    "in the SAME language as the question.\n"
    "2. End your response with: #### ANSWER: (X) "
    "where X is the correct option letter."
)

LANG_INSTRUCTIONS = {
    "en":      "Reason step-by-step in English.",
    "english": "Reason step-by-step in English.",
    "hi":      "हिंदी में चरण-दर-चरण तर्क करें।",
    "hindi":   "हिंदी में चरण-दर-चरण तर्क करें।",
    "bn":      "বাংলায় ধাপে ধাপে যুক্তি দিন।",
    "bengali": "বাংলায় ধাপে ধাপে যুক্তি দিন।",
    "kn":      "ಕನ್ನಡದಲ್ಲಿ ಹಂತ-ಹಂತವಾಗಿ ತರ್ಕಿಸಿ.",
    "kannada": "ಕನ್ನಡದಲ್ಲಿ ಹಂತ-ಹಂತವಾಗಿ ತರ್ಕಿಸಿ.",
    "ta":      "தமிழில் படிப்படியாக தர்க்கிக்கவும்.",
    "tamil":   "தமிழில் படிப்படியாக தர்க்கிக்கவும்.",
}


def setup_logger(level: str) -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )


def _build_user_message(question: str, language: str) -> str:
    """Consistent with format_teacher_prompt in dataset_generation.py."""
    lang_instr = LANG_INSTRUCTIONS.get(str(language).strip().lower(),
                                       LANG_INSTRUCTIONS["en"])
    return (
        f"{question}\n\n"
        f"{lang_instr}\n\n"
        "Respond in this exact format:\n"
        "<reasoning>\n"
        "[Your step-by-step reasoning in the question's language]\n"
        "</reasoning>\n"
        "#### ANSWER: (X)"
    )


class CoTDistillDataset(Dataset):
    """
    Tokenises (prompt, target) pairs for SFT.
    target = teacher_generation (with gold-corrected answers where applicable).
    Prompt tokens are masked so loss is only on reasoning + answer.
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer,
        max_length: int = 2048,
        mask_prompt_tokens: bool = True,
        correct_only: bool = False,
        wrong_answer_weight: float = 0.5,
    ):
        self.examples = []
        skipped = 0
        n_correct = 0
        n_corrected = 0

        for rec in records:
            question     = rec.get("question", "")
            language     = rec.get("language", "en")
            teacher_gen  = rec.get("teacher_generation", "")
            reasoning    = rec.get("reasoning", "")
            final_answer = rec.get("final_answer", "")
            gold_answer  = rec.get("gold_answer", "")
            is_correct   = bool(rec.get("is_correct",
                                        final_answer == gold_answer and bool(final_answer)))

            # Phase 1 mode: only use originally-correct traces
            if correct_only and not is_correct:
                continue

            target = teacher_gen.strip() if teacher_gen.strip() else (
                f"<reasoning>\n{reasoning}\n</reasoning>\n\n"
                f"#### ANSWER: ({final_answer})" if reasoning else ""
            )
            if not target:
                skipped += 1
                continue

            user_msg = _build_user_message(question, language)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ]

            if hasattr(tokenizer, "apply_chat_template"):
                prompt_str = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True)
            else:
                prompt_str = (
                    f"System: {SYSTEM_PROMPT}\n\nUser: {user_msg}\n\nAssistant:")

            full_str   = prompt_str + target
            prompt_ids = tokenizer(prompt_str, add_special_tokens=False,
                                   truncation=False)["input_ids"]
            full_enc   = tokenizer(full_str,  add_special_tokens=False,
                                   truncation=True, max_length=max_length)
            input_ids      = full_enc["input_ids"]
            attention_mask = full_enc["attention_mask"]

            labels = list(input_ids)
            if mask_prompt_tokens:
                for i in range(min(len(prompt_ids), len(labels))):
                    labels[i] = -100

            if all(l == -100 for l in labels):
                skipped += 1
                continue

            # Weight: originally-correct examples get full weight.
            # Gold-corrected examples (teacher was wrong, answer replaced)
            # get reduced weight — they contribute format/reasoning signal.
            weight = 1.0 if is_correct else wrong_answer_weight

            self.examples.append({
                "input_ids":      input_ids,
                "attention_mask": attention_mask,
                "labels":         labels,
                "weight":         weight,
            })
            if is_correct:
                n_correct += 1
            else:
                n_corrected += 1

        LOGGER.info(
            "Dataset: %d examples (correct=%d, gold-corrected=%d), %d skipped",
            len(self.examples), n_correct, n_corrected, skipped,
        )

    def __len__(self): return len(self.examples)
    def __getitem__(self, i): return self.examples[i]


def _collate(batch: list[dict], pad_id: int) -> dict:
    max_len = max(len(x["input_ids"]) for x in batch)
    iids, amask, lbls, wts = [], [], [], []
    for x in batch:
        p = max_len - len(x["input_ids"])
        iids.append(x["input_ids"]       + [pad_id] * p)
        amask.append(x["attention_mask"] + [0]      * p)
        lbls.append(x["labels"]          + [-100]   * p)
        wts.append(x["weight"])
    return {
        "input_ids":      torch.tensor(iids,  dtype=torch.long),
        "attention_mask": torch.tensor(amask, dtype=torch.long),
        "labels":         torch.tensor(lbls,  dtype=torch.long),
        "weights":        torch.tensor(wts,   dtype=torch.float32),
    }


def _weighted_loss(logits: torch.Tensor,
                   labels: torch.Tensor,
                   weights: torch.Tensor) -> torch.Tensor:
    """Per-sample cross-entropy scaled by sample weight."""
    B, T, V = logits.shape
    sl = logits[:, :-1].contiguous()
    tl = labels[:, 1:].contiguous()
    lf = F.cross_entropy(sl.view(-1, V), tl.view(-1),
                         ignore_index=-100, reduction="none").view(B, -1)
    mask = (tl != -100).float()
    per  = (lf * mask).sum(1) / mask.sum(1).clamp(1)
    return (per * weights.to(per.device)).mean()


def _load_student(
    model_id: str,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    target_modules: Optional[list[str]] = None,
    torch_dtype: torch.dtype = torch.float16,
    load_in_4bit: bool = False,
) -> tuple:
    LOGGER.info("Loading student: %s | LoRA r=%d", model_id, lora_r)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True,
                                        padding_side="right")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    qcfg = None
    if load_in_4bit and HAS_BNB:
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")

    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=qcfg,
        torch_dtype=torch_dtype if not load_in_4bit else None,
        trust_remote_code=True,
        device_map="auto" if load_in_4bit else None,
    )
    if not load_in_4bit:
        model = model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    if HAS_PEFT:
        if load_in_4bit:
            model = prepare_model_for_kbit_training(model)
        if target_modules is None:
            names = {n for n, _ in model.named_modules()}
            target_modules = (["q_proj", "k_proj", "v_proj", "o_proj"]
                              if any("q_proj" in n for n in names)
                              else ["c_attn", "c_proj"])
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=lora_r, lora_alpha=lora_alpha,
            lora_dropout=lora_dropout, target_modules=target_modules, bias="none",
        ))
        model.print_trainable_parameters()
    else:
        LOGGER.warning("peft not available; training all parameters.")

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    return model, tok


def _run_epochs(
    model,
    loader: DataLoader,
    optimizer,
    scheduler,
    scaler,
    n_epochs: int,
    grad_accum: int,
    start_epoch: int,
    total_steps: int,
    global_step: int,
    output_dir: Path,
    tokenizer,
) -> tuple[int, int]:
    """Run training epochs. Returns (global_step, final_epoch)."""
    device = next(model.parameters()).device
    use_amp = torch.cuda.is_available()

    for epoch in range(start_epoch, start_epoch + n_epochs):
        epoch_loss  = 0.0
        accum_count = 0
        optimizer.zero_grad()
        model.train()

        for step, batch in enumerate(tqdm(loader, desc=f"Epoch {epoch}")):
            iids  = batch["input_ids"].to(device)
            amask = batch["attention_mask"].to(device)
            lbls  = batch["labels"].to(device)
            wts   = batch["weights"]

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                out  = model(input_ids=iids, attention_mask=amask, labels=None)
                loss = _weighted_loss(out.logits, lbls, wts) / grad_accum

            scaler.scale(loss).backward()
            epoch_loss  += loss.item() * grad_accum
            accum_count += 1

            if accum_count % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, model.parameters()), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                if global_step % 50 == 0:
                    LOGGER.info("Epoch %d | Step %d/%d | loss=%.4f | lr=%.2e",
                                epoch, global_step, total_steps,
                                epoch_loss / (step + 1), scheduler.get_last_lr()[0])

        # Flush remaining gradients at epoch end
        if accum_count % grad_accum != 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, model.parameters()), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        LOGGER.info("Epoch %d done | avg_loss=%.4f", epoch, epoch_loss / len(loader))
        ckpt = output_dir / f"checkpoint-epoch{epoch}"
        ckpt.mkdir(parents=True, exist_ok=True)
        if HAS_PEFT:
            model.save_pretrained(str(ckpt))
        else:
            torch.save(model.state_dict(), str(ckpt / "model.pt"))
        tokenizer.save_pretrained(str(ckpt))
        LOGGER.info("Checkpoint saved → %s", ckpt)

    return global_step, start_epoch + n_epochs - 1


def parse_args() -> argparse.Namespace:
    """Extended from starter code. All original args kept."""
    parser = argparse.ArgumentParser(description="Starter distillation training loop")
    # ── Starter args (preserved) ──────────────────────────────────────────────
    parser.add_argument("--student_model", required=True, help="Base student model path")
    parser.add_argument("--teacher_model", required=False, help="Teacher model path (unused in offline mode)")
    parser.add_argument("--train_data", default="data/dataset.jsonl",
                        help="Path to train JSONL with prompt and teacher_generation")
    parser.add_argument("--output_dir", required=True, help="Directory to save trained weights")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--epochs",     type=int, default=3, help="Epoch count")
    parser.add_argument("--lr",         type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--max_length", type=int, default=2048, help="Max sequence length")
    parser.add_argument("--mask_prompt_tokens", action="store_true", default=True,
                        help="Mask prompt tokens so loss is only on reasoning + final answer")
    parser.add_argument("--no_mask_prompt_tokens", dest="mask_prompt_tokens",
                        action="store_false")
    parser.add_argument("--log_level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    # ── Extended args ─────────────────────────────────────────────────────────
    parser.add_argument("--grad_accum", type=int, default=8,
                        help="Gradient accumulation steps. Effective batch = batch_size * grad_accum.")
    parser.add_argument("--wrong_answer_weight", type=float, default=0.5,
                        help="Loss weight for gold-corrected (originally wrong) traces.")
    parser.add_argument("--lora_r",     type=int,   default=32,
                        help="LoRA rank. r=32 gives more capacity than r=16.")
    parser.add_argument("--lora_alpha", type=int,   default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", type=str, default="",
                        help="Comma-separated LoRA target modules (auto-detect if empty).")
    parser.add_argument("--torch_dtype", type=str, default="float16",
                        choices=["float16", "bfloat16", "float32"],
                        help="Model dtype. Use float16 for V100; bfloat16 for A100+.")
    parser.add_argument("--phase1_epochs", type=int, default=1,
                        help=(
                            "Curriculum Phase 1: train on CORRECT traces only for this many epochs. "
                            "Remaining (epochs - phase1_epochs) use ALL traces. "
                            "Set to 0 to disable two-phase curriculum."
                        ))
    parser.add_argument("--load_in_4bit", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(l) for l in Path(args.train_data).open("r", encoding="utf-8")
               if l.strip()]
    LOGGER.info("Loaded %d training records", len(records))

    target_modules = ([m.strip() for m in args.lora_target_modules.split(",")
                       if m.strip()] if args.lora_target_modules.strip() else None)

    torch_dtype = (torch.float16 if args.torch_dtype == "float16" else
                   torch.bfloat16 if args.torch_dtype == "bfloat16" else torch.float32)

    model, tokenizer = _load_student(
        args.student_model,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=target_modules, torch_dtype=torch_dtype,
        load_in_4bit=args.load_in_4bit,
    )

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    # ── Two-phase curriculum ──────────────────────────────────────────────────
    phase1 = max(0, min(args.phase1_epochs, args.epochs - 1))
    phase2 = args.epochs - phase1

    LOGGER.info("Training plan: Phase1=%d epochs (correct-only), Phase2=%d epochs (all data)",
                phase1, phase2)

    # Pre-compute total optimizer steps for scheduler
    # Use phase2 dataset size as approximation (larger of the two)
    ds_all = CoTDistillDataset(records, tokenizer, args.max_length,
                               args.mask_prompt_tokens, correct_only=False,
                               wrong_answer_weight=args.wrong_answer_weight)
    n_batches_all = (len(ds_all) + args.batch_size - 1) // args.batch_size

    ds_correct = CoTDistillDataset(records, tokenizer, args.max_length,
                                   args.mask_prompt_tokens, correct_only=True,
                                   wrong_answer_weight=1.0)
    n_batches_correct = (len(ds_correct) + args.batch_size - 1) // args.batch_size

    total_steps = (
        (n_batches_correct * phase1 + n_batches_all * phase2) // args.grad_accum
    )
    warmup_steps = max(1, int(0.05 * total_steps))

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    LOGGER.info("Total optimizer steps=%d | warmup=%d | lr=%.2e | eff_batch=%d",
                total_steps, warmup_steps, args.lr, args.batch_size * args.grad_accum)

    global_step = 0
    current_epoch = 1

    # ── Phase 1: correct traces only ─────────────────────────────────────────
    if phase1 > 0 and len(ds_correct) > 0:
        LOGGER.info("=== Phase 1: %d epochs on %d correct traces ===",
                    phase1, len(ds_correct))
        loader1 = DataLoader(ds_correct, batch_size=args.batch_size, shuffle=True,
                             collate_fn=lambda b: _collate(b, pad_id), num_workers=0)
        global_step, current_epoch = _run_epochs(
            model, loader1, optimizer, scheduler, scaler,
            n_epochs=phase1, grad_accum=args.grad_accum,
            start_epoch=current_epoch, total_steps=total_steps,
            global_step=global_step, output_dir=output_dir, tokenizer=tokenizer,
        )
        current_epoch += 1
    elif phase1 > 0:
        LOGGER.warning("No correct-only examples found; skipping Phase 1.")

    # ── Phase 2: all traces (correct + gold-corrected) ───────────────────────
    if phase2 > 0 and len(ds_all) > 0:
        LOGGER.info("=== Phase 2: %d epochs on all %d traces ===",
                    phase2, len(ds_all))
        loader2 = DataLoader(ds_all, batch_size=args.batch_size, shuffle=True,
                             collate_fn=lambda b: _collate(b, pad_id), num_workers=0)
        global_step, _ = _run_epochs(
            model, loader2, optimizer, scheduler, scaler,
            n_epochs=phase2, grad_accum=args.grad_accum,
            start_epoch=current_epoch, total_steps=total_steps,
            global_step=global_step, output_dir=output_dir, tokenizer=tokenizer,
        )

    # ── Save final model ──────────────────────────────────────────────────────
    LOGGER.info("Saving final model → %s", output_dir)
    if HAS_PEFT:
        model.save_pretrained(str(output_dir))
    else:
        torch.save(model.state_dict(), str(output_dir / "model.pt"))
    tokenizer.save_pretrained(str(output_dir))
    LOGGER.info("Training complete.")


if __name__ == "__main__":
    main()