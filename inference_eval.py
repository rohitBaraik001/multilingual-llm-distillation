from __future__ import annotations
import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

import torch
from tqdm.auto import tqdm

from utils import load_vllm_llm, prompt_vllm

LOGGER = logging.getLogger(__name__)

LANGUAGES = ["english", "hindi", "bengali", "kannada", "tamil"]
LANGUAGE_LABELS = {
    "english": "ENGLISH", "en": "ENGLISH",
    "hindi":   "HINDI",   "hi": "HINDI",
    "bengali": "BENGALI", "bn": "BENGALI",
    "kannada": "KANNADA", "kn": "KANNADA",
    "tamil":   "TAMIL",   "ta": "TAMIL",
}

# Starter code regex — kept exactly
ANSWER_TAG_RE      = re.compile(r"####\s*ANSWER\s*:\s*([A-J])", re.IGNORECASE)
LAST_LINE_LETTER_RE = re.compile(r"\b([A-J])\b", re.IGNORECASE)

# ── SYSTEM_PROMPT — identical to dataset_generation.py and train_distill.py ──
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


def _options_to_text(options: list[str], max_chars: int = 200) -> str:
    """Format MCQ options. Truncates long option text to prevent >8192-token prompts."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lines = []
    for i, opt in enumerate(options):
        t = str(opt)
        lines.append(f"({letters[i]}) {t[:max_chars]}{'...' if len(t) > max_chars else ''}")
    return "\n".join(lines)


def _build_prompt_messages(row: dict) -> list[dict]:
    """
    Build prompt messages matching train_distill.py format exactly.
    Must be identical to format_teacher_prompt in dataset_generation.py.
    """
    question = row.get("question", "")
    options  = row.get("options", [])
    language = str(row.get("language", "en")).strip().lower()

    # Append options if they exist as a separate field (test data format)
    if options and isinstance(options, list) and "(A)" not in question and "(a)" not in question:
        full_q = f"{question}\n\n{_options_to_text(options)}"
    else:
        full_q = question

    lang_instr = LANG_INSTRUCTIONS.get(language, LANG_INSTRUCTIONS["en"])

    user_content = (
        f"{full_q}\n\n"
        f"{lang_instr}\n\n"
        "Respond in this exact format:\n"
        "<reasoning>\n"
        "[Your step-by-step reasoning in the question's language]\n"
        "</reasoning>\n"
        "#### ANSWER: (X)"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]


def _parse_answer(generation: str) -> str:
    """
    Robust answer extraction with multiple fallbacks.
    Extended from starter's ANSWER_TAG_RE + LAST_LINE_LETTER_RE pattern.
    """
    # 1. Primary: #### ANSWER: (X) — trained format (starter regex)
    m = ANSWER_TAG_RE.search(generation)
    if m:
        return m.group(1).upper()

    # 2. "The answer is X" / "The correct answer is (X)" / "Answer: X"
    m = re.search(
        r"(?:the\s+(?:correct\s+)?answer\s+is|answer\s*[:=])\s*\(?([A-J])\)?",
        generation, re.IGNORECASE,
    )
    if m:
        return m.group(1).upper()

    # 3. "option (X)" / "choice (X)"
    m = re.search(r"(?:option|choice)\s+\(?([A-J])\)?", generation, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # 4. Last non-empty line that is ONLY a letter (bare answer)
    lines = [l.strip() for l in generation.splitlines() if l.strip()]
    for line in reversed(lines[-5:]):
        m = re.fullmatch(r"\(?([A-J])\)?", line, re.IGNORECASE)
        if m:
            return m.group(1).upper()

    # 5. Letter in parentheses at end of last line: "(F)"
    if lines:
        m = re.search(r"\(([A-J])\)\s*$", lines[-1], re.IGNORECASE)
        if m:
            return m.group(1).upper()

    return ""


def _canonical_language(lang: str) -> str:
    return LANGUAGE_LABELS.get(str(lang).strip().lower(), str(lang).strip().upper())


def _try_merge_lora(base_model: str, adapter_path: str) -> str | None:
    """
    Merge LoRA adapter into base model for vLLM inference.
    Uses adapter_path + '_merged' to guarantee unique path per student model.
    (Previously both students used 'outputs/merged_for_inference' — same path
     — so the second student silently evaluated on the first's weights.)
    """
    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        merged_path = str(Path(adapter_path)) + "_merged"
        if Path(merged_path).exists() and (Path(merged_path) / "config.json").exists():
            LOGGER.info("Reusing merged model at %s", merged_path)
            return merged_path

        LOGGER.info("Merging LoRA '%s' → '%s'", adapter_path, merged_path)
        tok   = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.float16,
            trust_remote_code=True, device_map="cpu")
        model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
        Path(merged_path).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(merged_path)
        tok.save_pretrained(merged_path)
        LOGGER.info("Merged model saved → %s", merged_path)
        return merged_path
    except Exception as e:
        LOGGER.warning("LoRA merge failed (%s); using base model directly.", e)
        return None


def parse_args() -> argparse.Namespace:
    """Extended from starter. All original args kept."""
    parser = argparse.ArgumentParser(description="Run inference + eval on test JSONL")
    # ── Starter args (preserved) ──────────────────────────────────────────────
    parser.add_argument("--base_model",    required=True, help="Base student model path")
    parser.add_argument("--adapter_path",  default="",    help="Optional PEFT adapter path")
    parser.add_argument("--test_data",     required=True, help="Test JSONL path")
    parser.add_argument("--output_predictions", required=True, help="Predictions JSONL path")
    parser.add_argument("--report_file",   required=True, help="Metrics report text file")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--log_level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    # ── Extended args ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--max_model_len", type=int, default=8192,
        help=(
            "vLLM max sequence length (input + output). "
            "8192 covers all test prompts (observed max: 6918 tokens). "
            "Also prevents LLaMA-3.2's 131072 context from triggering "
            "Triton Ampere-only crash on V100 (compute 7.0)."
        ),
    )
    parser.add_argument(
        "--enforce_eager", action="store_true", default=False,
        help="Disable CUDA graphs. Required for LLaMA-3.2 on V100.",
    )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--tensor_parallel_size",   type=int,   default=1)
    parser.add_argument(
        "--dtype", type=str, default="half",
        choices=["half", "float16", "bfloat16", "float32", "auto"],
        help="Use 'half' for V100; 'bfloat16' requires Ampere+.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)

    test_path = Path(args.test_data)
    if not test_path.exists():
        raise FileNotFoundError(f"Test data not found: {test_path}")

    rows = [json.loads(l) for l in test_path.open("r", encoding="utf-8") if l.strip()]
    LOGGER.info("Loaded %d test examples", len(rows))

    # Load model — merge LoRA adapter if provided
    if args.adapter_path and args.adapter_path.strip():
        merged = _try_merge_lora(args.base_model, args.adapter_path)
        model_path = merged if merged else args.base_model
    else:
        model_path = args.base_model

    llm, tokenizer = load_vllm_llm(
        model_id=model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
    )
    LOGGER.info("Model loaded | dtype=%s | max_model_len=%d | enforce_eager=%s",
                args.dtype, args.max_model_len, args.enforce_eager)

    all_messages = [_build_prompt_messages(row) for row in rows]

    LOGGER.info("Running inference on %d examples...", len(rows))
    generations = prompt_vllm(
        llm, tokenizer,
        batch_messages=all_messages,
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        use_tqdm=True,
    )

    pred_path = Path(args.output_predictions)
    pred_path.parent.mkdir(parents=True, exist_ok=True)

    correct_by_lang: dict[str, int] = defaultdict(int)
    total_by_lang:   dict[str, int] = defaultdict(int)
    no_answer = 0

    with pred_path.open("w", encoding="utf-8") as fp:
        for row, gen in zip(rows, generations):
            pred  = _parse_answer(gen)
            gold  = str(row.get("answer", row.get("gold_answer", ""))).upper()[:1]
            lang  = str(row.get("language", "en")).strip().lower()
            label = _canonical_language(lang)

            if not pred:
                no_answer += 1
            total_by_lang[label]   += 1
            if pred and pred == gold:
                correct_by_lang[label] += 1

            # Output format per assignment spec
            fp.write(json.dumps({
                "language":         row.get("language", ""),
                "subject":          row.get("subject", ""),
                "question":         row.get("question", ""),
                "gold_answer":      gold,
                "predicted_answer": pred,
                "generation":       gen,
            }, ensure_ascii=False) + "\n")

    LOGGER.info("Predictions → %s | No-answer: %d / %d",
                pred_path, no_answer, len(rows))

    # ── Build report (per assignment spec: "<LANGUAGE> ACCURACY: xx.xx") ──────
    report_path = Path(args.report_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    total_correct = sum(correct_by_lang.values())
    total_all     = sum(total_by_lang.values())

    for lang_label in ["ENGLISH", "HINDI", "BENGALI", "KANNADA", "TAMIL"]:
        t   = total_by_lang.get(lang_label, 0)
        c   = correct_by_lang.get(lang_label, 0)
        acc = (c / t * 100) if t > 0 else 0.0
        line = f"{lang_label} ACCURACY: {acc:.2f}"
        lines.append(line)
        LOGGER.info("%s", line)

    overall = (total_correct / total_all * 100) if total_all > 0 else 0.0
    lines.append(f"OVERALL ACCURACY: {overall:.2f}")
    LOGGER.info("OVERALL ACCURACY: %.2f", overall)

    report_path.write_text("\n".join(lines) + "\n")
    LOGGER.info("Report → %s", report_path)


if __name__ == "__main__":
    main()