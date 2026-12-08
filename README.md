# Multilingual Knowledge Distillation

Offline, sequence-level distillation of multilingual reasoning from a 7B teacher to two compact instruction-tuned language models. Developed by Rohit Baraik as a COL772 coursework project at IIT Delhi.

## Objective

Investigate whether teacher-generated reasoning can supervise smaller models across model families without aligning their token vocabularies. The pipeline generates text traces once, tokenizes them separately for each student, trains parameter-efficient adapters, and evaluates multiple-choice answer accuracy across five languages.

## Architecture

```mermaid
flowchart TD
    A[Multilingual MMLU-Pro questions] --> B[Qwen2.5-7B-Instruct teacher]
    B --> C[vLLM batched reasoning generation]
    C --> D[Parse reasoning and answer]
    D --> E[Gold-answer correction and original correctness flag]
    E --> F[Offline JSONL supervision]
    F --> G[Qwen tokenizer and masked labels]
    F --> H[Llama tokenizer and masked labels]
    G --> I[Qwen2.5-1.5B-Instruct plus LoRA]
    H --> J[Llama-3.2-1B-Instruct plus LoRA]
    I --> K[Merge adapter and evaluate]
    J --> K
    K --> L[Per-language and overall answer accuracy]
```

Unlike logit-based KD, this implementation does not compare teacher and student token probabilities. The common supervision is text, so the student can use its own tokenizer.

### Data generation

The requested sampling allocation is 10,000 examples (actual retained count depends on dataset availability and parsing):

| Language | Requested examples |
| --- | ---: |
| English | 3,000 |
| Hindi | 2,500 |
| Bengali | 1,750 |
| Kannada | 1,500 |
| Tamil | 1,250 |

The teacher is prompted to reason in the language of the question and output an answer letter. When gold correction is enabled, the code replaces incorrect answer letters with the ground truth and preserves the original correctness flag. This does **not** guarantee that the reasoning itself is correct.

### Training objective

For each student, the chat prompt and teacher completion are concatenated. Prompt and padding labels are masked with `-100`, leaving the completion as the next-token prediction target. The custom loss averages cross-entropy over unmasked tokens per example, multiplies it by its sample weight, and averages across the batch. Originally correct examples have weight 1.0; the supplied runner uses 0.5 for other examples. The original report stated 0.1, so the executed setting for the archived results cannot be established without logs.

Training uses two phases: one epoch on originally correct traces, followed by two epochs on the combined corpus. Both students use LoRA with attention projection targets (`q_proj`, `k_proj`, `v_proj`, `o_proj`), rank 32, alpha 64, dropout 0.05, batch size 2 and gradient accumulation 8 (effective batch 16). The configured learning rates are 2e-4 for Qwen and 1e-4 for Llama; maximum sequence length is 2048. The runner uses FP16.

## Evaluation

The evaluation pipeline assesses multilingual reasoning and answer prediction across five languages: English, Hindi, Bengali, Kannada, and Tamil.

The framework supports:

- Language-wise and overall accuracy evaluation.
- In-family and cross-family knowledge distillation.
- Comparison of Qwen and Llama student architectures.
- Analysis of multilingual reasoning capabilities.

This project focuses on the design and implementation of a cross-architecture knowledge distillation pipeline. Further controlled baseline comparisons and held-out evaluation are required to establish performance improvements.
## Repository layout

```text
multilingual-llm-distillation/
├── dataset_generation.py   # sampling, teacher prompts and trace parsing
├── train_distill.py        # masked, weighted SFT and LoRA
├── inference_eval.py       # adapter merge, generation and metrics
├── run_distillation.sh     # generation, training, evaluation, staging
├── utils.py               # shared vLLM helpers
├── requirements.txt       # original dependency pins
└── README.md
```

## Setup and execution

Use Linux/WSL with a compatible NVIDIA GPU, CUDA/PyTorch/vLLM environment, and access to the three model repositories (Llama requires appropriate access). The dependency pins are from the original submission and have not been reinstalled in this review.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Missing prerequisites:** restore the authorized course `data/mmlupro.py` loader (and its supporting files if needed) and provide `data/test.jsonl`. The evaluation JSONL must contain questions, options, language and gold answer fields consistent with `inference_eval.py`. The dataset loader is absent from the supplied archive, so generation cannot run as distributed. The original runner uses model paths from an institute server; this copy exposes model IDs as environment variables instead.

Before running, choose a training-only split actually supported by the restored loader and verify question-level disjointness with evaluation data. The original generator defaults to `test`, so the public runner requires an explicit split rather than silently training on a test partition.

```bash
# Replace VERIFIED_SPLIT with the loader's actual training-only split.
export TRAIN_SPLIT=VERIFIED_SPLIT
# Optionally set TEACHER_MODEL, QWEN_STUDENT, LLAMA_STUDENT to local model paths.
bash run_distillation.sh data/test.jsonl
```

The runner regenerates the trace file and may overwrite local outputs/adapters. Run in a dedicated project directory. The runner retains its original environment bootstrap behavior, including a pyairports installation/fallback; inspect this before running in a shared environment.

## Limitations and next steps

- Verify training/evaluation disjointness and publish split provenance; original generator defaults to the test split.
- Evaluate teacher and untuned student baselines under the same prompt, parser and test set.
- The evaluator may fall back to a base model after an adapter merge failure; verify logs and avoid reusing stale merged checkpoints before attributing scores to adapters.
- Gold-answer replacement can leave inconsistent reasoning. Evaluate correctness of traces rather than answer letters alone.
- Report per-language accuracy, answer-parse failure rates and ablations of correction/weighting.
- Raw data, model weights, full predictions, and submission metadata are excluded; obtain permission before redistribution.

## Acknowledgements

COL772 coursework at IIT Delhi. The original submission acknowledged ChatGPT and Claude for assistance; documentation was subsequently prepared with AI assistance. Third-party models and course materials retain their respective terms. No redistribution license is asserted for course-provided code or data.
