from __future__ import annotations
import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

from datasets import Dataset, concatenate_datasets

from data.mmlupro import MMLUPro
from utils import load_vllm_llm, prompt_vllm

LOGGER = logging.getLogger(__name__)
LANGUAGES = ["english", "hindi", "bengali", "kannada", "tamil"]

# Starter code regex — kept exactly as in starter
ANSWER_RE = re.compile(r"####\s*ANSWER\s*:\s*([A-J])", re.IGNORECASE)
REASONING_BLOCK_RE = re.compile(
    r"<reasoning>(.*?)</reasoning>",
    re.IGNORECASE | re.DOTALL,
)

# ── Prompt constants ──────────────────────────────────────────────────────────
# SYSTEM_PROMPT — must be identical across dataset_generation, train_distill,
# and inference_eval so train/test distribution matches.
SYSTEM_PROMPT = (
    "You are an expert multilingual reasoning assistant. "
    "For each multiple-choice question:\n"
    "1. Reason step-by-step inside <reasoning>...</reasoning> tags "
    "in the SAME language as the question.\n"
    "2. End your response with: #### ANSWER: (X) "
    "where X is the correct option letter."
)

# Native-script language instructions — improves non-English reasoning quality
LANG_INSTRUCTIONS = {
    "English": "Reason step-by-step in English.",
    "Hindi":   "हिंदी में चरण-दर-चरण तर्क करें।",
    "Bengali": "বাংলায় ধাপে ধাপে যুক্তি দিন।",
    "Kannada": "ಕನ್ನಡದಲ್ಲಿ ಹಂತ-ಹಂತವಾಗಿ ತರ್ಕಿಸಿ.",
    "Tamil":   "தமிழில் படிப்படியாக தர்க்கிக்கவும்.",
}

LANG_NAME_MAP = {
    "en": "English", "english": "English",
    "hi": "Hindi",   "hindi": "Hindi",
    "bn": "Bengali", "bengali": "Bengali",
    "kn": "Kannada", "kannada": "Kannada",
    "ta": "Tamil",   "tamil": "Tamil",
}


def setup_logger(level: str) -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )


def _options_to_text(options: list[str]) -> str:
    """Kept from starter code."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "\n".join(
        f"({letters[idx]}) {choice}" for idx, choice in enumerate(options)
    )


def sample_datasets(
    samples_per_language: list[int],
    split: str = "test",
    seed: int = 42,
) -> Dataset:
    """Fetch and sample the requested number of rows for each language."""
    if len(samples_per_language) != len(LANGUAGES):
        raise ValueError(
            "--num_samples must contain 5 comma-separated integers for "
            "english,hindi,bengali,kannada,tamil"
        )
    if any(count < 0 for count in samples_per_language):
        raise ValueError("--num_samples values must be >= 0")
    if sum(samples_per_language) <= 0:
        raise ValueError("--num_samples must request at least one sample")
    if sum(samples_per_language) > 10000:
        raise ValueError("Total samples must not exceed 10,000 (assignment constraint)")

    datasets = []
    for lang, count in zip(LANGUAGES, samples_per_language):
        if count == 0:
            continue
        loader = MMLUPro(language=lang, split=split, logger=LOGGER)
        ds = loader.get_dataset()
        if not ds or len(ds) == 0:
            LOGGER.warning("No data for language=%s, skipping.", lang)
            continue
        count = min(count, len(ds))
        ds = ds.shuffle(seed=seed).select(range(count))
        datasets.append(ds)
        LOGGER.info("Sampled %d rows for language=%s", len(ds), lang)

    if not datasets:
        raise RuntimeError("No data loaded for any language.")
    combined = concatenate_datasets(datasets)
    LOGGER.info("Total combined dataset size: %d", len(combined))
    return combined


def format_teacher_prompt(instruction: str, language: str) -> list[dict]:
    """
    Build a language-aware prompt that enforces reasoning and final answer.
    Extended from starter: returns chat messages list (not raw string)
    because prompt_vllm accepts batch_messages: list[list[dict]].
    """
    lang_name  = LANG_NAME_MAP.get(str(language).strip().lower(), "English")
    lang_instr = LANG_INSTRUCTIONS.get(lang_name, LANG_INSTRUCTIONS["English"])

    user_content = (
        f"{instruction}\n\n"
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


def generate_and_parse(model, tokenizer, prompt: str) -> dict[str, str]:
    """
    Query teacher model once and extract reasoning/final answer.
    Kept from starter signature; internally uses prompt_vllm for batch calls.
    Note: for efficiency, main() calls prompt_vllm in batch mode directly.
    """
    outputs = prompt_vllm(
        model, tokenizer,
        batch_messages=[prompt] if isinstance(prompt, list) else [[{"role": "user", "content": prompt}]],
        max_new_tokens=1024,
        temperature=0.0,
        top_p=1.0,
        use_tqdm=False,
    )
    raw = outputs[0] if outputs else ""
    return _parse_raw(raw)


def _parse_raw(raw_text: str) -> dict[str, str]:
    """Extract reasoning block and answer letter from teacher output."""
    reasoning = ""
    m = REASONING_BLOCK_RE.search(raw_text)
    if m:
        reasoning = m.group(1).strip()
    else:
        am = ANSWER_RE.search(raw_text)
        reasoning = raw_text[:am.start()].strip() if am else raw_text.strip()

    final_answer = ""
    am = ANSWER_RE.search(raw_text)
    if am:
        final_answer = am.group(1).upper()

    return {
        "reasoning":      reasoning,
        "final_answer":   final_answer,
        "raw_generation": raw_text,
    }


def _gold_correct_generation(raw_generation: str, gold: str) -> str:
    """
    Gold-Answer Correction: replace the teacher's wrong answer letter
    with the gold answer while keeping all the reasoning intact.

    Example:
      Teacher: <reasoning>...steps...</reasoning>\\n#### ANSWER: (C)
      Gold: F
      Result: <reasoning>...steps...</reasoning>\\n#### ANSWER: (F)

    Why this works: the reasoning process is still valuable training signal
    even when the teacher picks the wrong final option. The student learns
    the correct answer mapping without losing any reasoning data.
    This effectively doubles usable non-English training data.
    """
    corrected = re.sub(
        r"(####\s*ANSWER\s*:\s*\(?)([A-J])(\)?)",
        lambda m: f"{m.group(1)}{gold}{m.group(3)}",
        raw_generation,
        flags=re.IGNORECASE,
    )
    # If no ANSWER tag found at all, append one
    if not ANSWER_RE.search(corrected):
        corrected = corrected.rstrip() + f"\n#### ANSWER: ({gold})"
    return corrected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query teacher and build train corpus JSONL"
    )
    parser.add_argument(
        "--teacher_model", required=True,
        help="Hugging Face path to the teacher model",
    )
    parser.add_argument(
        "--num_samples", type=str, required=True,
        help="Comma-separated sample counts for english,hindi,bengali,kannada,tamil",
    )
    parser.add_argument(
        "--output_file", required=True,
        help="Output JSONL path for train corpus",
    )
    parser.add_argument("--split", default="test", help="Dataset split")
    parser.add_argument("--seed",  type=int, default=42, help="Random seed")
    parser.add_argument(
        "--max_new_tokens", type=int, default=1024,
        help=(
            "Max tokens per teacher generation. "
            "Must be >= 1024: non-English reasoning uses ~500 tokens, "
            "leaving room for the #### ANSWER tag. "
            "Previous runs used 512 which truncated 76%% of outputs."
        ),
    )
    parser.add_argument(
        "--gold_correction", action="store_true", default=True,
        help=(
            "Apply Gold-Answer Correction: keep teacher reasoning but replace "
            "wrong answer with gold answer. Maximises usable training data."
        ),
    )
    parser.add_argument(
        "--no_gold_correction", dest="gold_correction", action="store_false",
        help="Disable Gold-Answer Correction (discard wrong-answer traces instead).",
    )
    parser.add_argument(
        "--gpu_memory_utilization", type=float, default=0.90,
        help="Target fraction of GPU memory for vLLM",
    )
    parser.add_argument(
        "--tensor_parallel_size", type=int, default=1,
        help="vLLM tensor parallel size",
    )
    parser.add_argument(
        "--dtype", type=str, default="half",
        choices=["half", "float16", "bfloat16", "float32", "auto"],
        help="vLLM dtype. Use 'half' for V100 (compute 7.0). 'bfloat16' needs Ampere+.",
    )
    parser.add_argument(
        "--chunk_size", type=int, default=500,
        help="Prompts per vLLM call; results flushed to disk after each chunk.",
    )
    parser.add_argument(
        "--log_level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser.parse_args()


def _parse_num_samples(raw_value: str) -> list[int]:
    """Kept from starter code."""
    parts = [part.strip() for part in raw_value.split(",") if part.strip()]
    if len(parts) != len(LANGUAGES):
        raise ValueError(
            "--num_samples must contain exactly 5 comma-separated integers "
            "for english,hindi,bengali,kannada,tamil"
        )
    try:
        counts = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError("--num_samples must contain only integers") from exc
    if any(count < 0 for count in counts):
        raise ValueError("--num_samples values must be >= 0")
    if sum(counts) > 10000:
        raise ValueError(f"Total {sum(counts)} exceeds the 10K assignment limit.")
    return counts


def _build_instruction(row: dict[str, Any]) -> str:
    """Kept from starter code."""
    options = row["options"]
    if not isinstance(options, list):
        options = list(options)
    return f"{row['question']}\n\n{_options_to_text(options)}"


def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)

    if args.max_new_tokens < 800:
        LOGGER.warning(
            "max_new_tokens=%d is dangerously low. Non-English reasoning "
            "uses ~500 tokens; the answer tag needs ~10 more. "
            "With 512, you lose 76%% of data to truncation. "
            "Strongly recommend >= 1024.", args.max_new_tokens
        )

    samples_per_language = _parse_num_samples(args.num_samples)
    LOGGER.info("Sampling plan: %s", dict(zip(LANGUAGES, samples_per_language)))

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sampled = sample_datasets(
        samples_per_language=samples_per_language,
        split=args.split,
        seed=args.seed,
    )
    LOGGER.info("Collected %d samples", len(sampled))

    teacher, tokenizer = load_vllm_llm(
        model_id=args.teacher_model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
    )
    LOGGER.info(
        "Teacher loaded | dtype=%s | max_new_tokens=%d | gold_correction=%s",
        args.dtype, args.max_new_tokens, args.gold_correction,
    )

    all_rows         = list(sampled)
    all_instructions = [_build_instruction(row) for row in all_rows]

    # Build prompts as message lists (batch_messages format expected by prompt_vllm)
    all_prompts = [
        format_teacher_prompt(instr, row["language"])
        for instr, row in zip(all_instructions, all_rows)
    ]

    written      = 0
    n_corrected  = 0  # wrong-answer traces saved via Gold-Answer Correction
    n_no_answer  = 0  # dropped because no answer could be parsed at all

    with output_path.open("w", encoding="utf-8") as fp:
        for chunk_start in range(0, len(all_rows), args.chunk_size):
            chunk_end     = min(chunk_start + args.chunk_size, len(all_rows))
            chunk_rows    = all_rows[chunk_start:chunk_end]
            chunk_instrs  = all_instructions[chunk_start:chunk_end]
            chunk_prompts = all_prompts[chunk_start:chunk_end]

            LOGGER.info("Chunk %d-%d / %d", chunk_start + 1, chunk_end, len(all_rows))

            # Single batched vLLM call for the entire chunk
            raw_outputs = prompt_vllm(
                teacher, tokenizer,
                batch_messages=chunk_prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                use_tqdm=True,
            )

            chunk_written = 0
            for row, instruction, raw in zip(chunk_rows, chunk_instrs, raw_outputs):
                parsed = _parse_raw(raw)
                gold   = str(row.get("answer", "")).upper()[:1]

                teacher_gen  = parsed["raw_generation"]
                final_answer = parsed["final_answer"]
                is_correct   = (final_answer == gold and bool(final_answer))

                # ── Gold-Answer Correction ──────────────────────────────────
                # If teacher got wrong answer OR no answer parsed:
                #   - Apply correction: replace answer letter with gold
                #   - This preserves all reasoning traces as training data
                #   - is_correct still reflects original teacher accuracy
                if not final_answer:
                    # Teacher generated no parseable answer at all
                    # Still apply correction if generation has some content
                    if len(teacher_gen.strip()) < 20:
                        n_no_answer += 1
                        continue  # truly empty — skip
                    if args.gold_correction and gold:
                        teacher_gen  = _gold_correct_generation(teacher_gen, gold)
                        final_answer = gold
                        n_corrected += 1
                    else:
                        n_no_answer += 1
                        continue
                elif not is_correct and args.gold_correction:
                    # Teacher reasoned but picked wrong option — correct it
                    teacher_gen  = _gold_correct_generation(teacher_gen, gold)
                    final_answer = gold
                    n_corrected += 1

                # Re-parse reasoning from (possibly corrected) generation
                rm = REASONING_BLOCK_RE.search(teacher_gen)
                reasoning = rm.group(1).strip() if rm else parsed["reasoning"]

                record = {
                    "question":           instruction,
                    "reasoning":          reasoning,
                    "final_answer":       final_answer,
                    "gold_answer":        gold,
                    "is_correct":         is_correct,   # original teacher correctness
                    "language":           row["language"],
                    "subject":            row.get("subject", ""),
                    "prompt":             chunk_prompts[
                        chunk_rows.index(row)][1]["content"],
                    "teacher_generation": teacher_gen,
                }
                fp.write(json.dumps(record, ensure_ascii=False) + "\n")
                written      += 1
                chunk_written += 1

            fp.flush()
            LOGGER.info(
                "Chunk done → wrote %d | running total: %d / %d processed",
                chunk_written, written, chunk_end,
            )

    LOGGER.info(
        "DONE | saved=%d | gold_corrected=%d | skipped_empty=%d | total=%d",
        written, n_corrected, n_no_answer, len(all_rows),
    )


if __name__ == "__main__":
    main()