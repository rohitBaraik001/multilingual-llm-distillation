#!/bin/bash
set -euo pipefail

# ── Resolve Python ────────────────────────────────────────────────────────────
_find_python() {
    if python -c "import sys; assert sys.version_info >= (3,7)" 2>/dev/null; then
        echo "python"; return
    fi
    if python3 -c "import sys; assert sys.version_info >= (3,7)" 2>/dev/null; then
        echo "python3"; return
    fi
    if command -v conda &>/dev/null; then
        while IFS= read -r env_path; do
            p="$env_path/bin/python"
            if [ -x "$p" ] && "$p" -c "import sys; assert sys.version_info >= (3,7)" 2>/dev/null; then
                echo "$p"; return
            fi
        done < <(conda env list 2>/dev/null | grep -v '^#' | awk '{print $NF}')
    fi
    echo "python"
}
PYTHON=$(_find_python)
echo "Using: $PYTHON  ($($PYTHON --version 2>&1))"

# ── pyairports fix ────────────────────────────────────────────────────────────
$PYTHON -c "import pyairports" 2>/dev/null || {
    echo "Installing pyairports..."
    $PYTHON -m pip install pyairports --quiet 2>/dev/null || {
        PY_USER=$($PYTHON -c "import site; print(site.getusersitepackages())")
        mkdir -p "$PY_USER/pyairports"
        printf 'AIRPORT_LIST = []\n'                  > "$PY_USER/pyairports/airports.py"
        printf 'from .airports import AIRPORT_LIST\n' > "$PY_USER/pyairports/__init__.py"
    }
}

# ── Timing ────────────────────────────────────────────────────────────────────
_elapsed() {
    local s=$(( $(date +%s) - $1 ))
    printf "%02d:%02d:%02d" $((s/3600)) $(((s%3600)/60)) $((s%60))
}
PIPELINE_START=$(date +%s)
echo "Pipeline started at: $(date '+%Y-%m-%d %H:%M:%S')"

# ── Model paths ───────────────────────────────────────────────────────────────
TEACHER_MODEL="${TEACHER_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
QWEN_STUDENT="${QWEN_STUDENT:-Qwen/Qwen2.5-1.5B-Instruct}"
LLAMA_STUDENT="${LLAMA_STUDENT:-meta-llama/Llama-3.2-1B-Instruct}"
TRAIN_SPLIT="${TRAIN_SPLIT:?Set TRAIN_SPLIT to a verified training-only split supported by the dataset loader}"

# ── Paths ───────────────────────────────────────────────────────
TRAIN_DATA="data/train.jsonl"         # teacher-generated traces (intermediate)
OUTPUTS="outputs"                     # working dir for training artifacts
FINAL_DIR="final_student"             # required submission structure
TEST_DATA="${1:-data/test.jsonl}"


# Required output layout
mkdir -p "$FINAL_DIR"/llama/{model,adapter} "$FINAL_DIR"/qwen/{base,adapter}
mkdir -p data "$OUTPUTS"

# ── Hardware ──────────────────────────────────────────────────────────────────
DTYPE="half"
TORCH_DTYPE="float16"
GPU_MEM="0.90"
TENSOR_PARALLEL="1"
MAX_MODEL_LEN=8192
MAX_NEW_TOKENS=2048

# ── Part A: Dataset generation settings ───────────────────────────────────────
DA_MAX_NEW_TOKENS=1024

# ── Part B: Training settings ─────────────────────────────────────────────────
QWEN_LR="2e-4"
LLAMA_LR="1e-4"
EPOCHS=3
BATCH_SIZE=2
GRAD_ACCUM=8
LORA_R=32
LORA_ALPHA=64
MAX_LENGTH=2048
WRONG_WEIGHT=0.5
PHASE1_EPOCHS=1

# ── Clean stale caches ────────────────────────────────────────────────────────
echo "Cleaning stale merged model caches..."
rm -rf "$OUTPUTS/merged_for_inference"
rm -rf "$OUTPUTS/qwen_student_merged"
rm -rf "$OUTPUTS/llama_student_merged"

# =============================================================================
# PART A — Dataset Generation
# Reads from data/dataset.jsonl, writes teacher traces to data/train.jsonl
# =============================================================================
echo ""
echo "=== Part A: Dataset Generation (Gold-Answer Correction) ==="
echo "    Source split: $TRAIN_SPLIT"
echo "    Started at: $(date '+%Y-%m-%d %H:%M:%S')"
PART_A_START=$(date +%s)

rm -f "$TRAIN_DATA"

$PYTHON dataset_generation.py \
    --teacher_model          "$TEACHER_MODEL" \
    --num_samples            "3000,2500,1750,1500,1250" \
    --output_file            "$TRAIN_DATA" \
    --split                  "$TRAIN_SPLIT" \
    --seed                   42 \
    --gpu_memory_utilization "$GPU_MEM" \
    --tensor_parallel_size   "$TENSOR_PARALLEL" \
    --dtype                  "$DTYPE" \
    --max_new_tokens         $DA_MAX_NEW_TOKENS \
    --chunk_size             500 \
    --gold_correction

echo "Part A done: $(wc -l < "$TRAIN_DATA") rows saved to $TRAIN_DATA"
echo "    Finished at : $(date '+%Y-%m-%d %H:%M:%S')"
echo "    Time taken  : $(_elapsed $PART_A_START)"

# =============================================================================
# PART B — Training: Qwen2.5-1.5B (in-family)
# =============================================================================
echo ""
echo "=== Part B: Training Qwen2.5-1.5B-Instruct (LR=$QWEN_LR, r=$LORA_R) ==="
echo "    Started at: $(date '+%Y-%m-%d %H:%M:%S')"
PART_B_QWEN_START=$(date +%s)

$PYTHON train_distill.py \
    --student_model       "$QWEN_STUDENT" \
    --train_data          "$TRAIN_DATA" \
    --output_dir          "$OUTPUTS/qwen_student" \
    --batch_size          $BATCH_SIZE \
    --epochs              $EPOCHS \
    --lr                  $QWEN_LR \
    --max_length          $MAX_LENGTH \
    --mask_prompt_tokens \
    --grad_accum          $GRAD_ACCUM \
    --wrong_answer_weight $WRONG_WEIGHT \
    --lora_r              $LORA_R \
    --lora_alpha          $LORA_ALPHA \
    --phase1_epochs       $PHASE1_EPOCHS \
    --torch_dtype         "$TORCH_DTYPE"

echo "    Finished at : $(date '+%Y-%m-%d %H:%M:%S')"
echo "    Time taken  : $(_elapsed $PART_B_QWEN_START)"

# =============================================================================
# PART B — Training: LLaMA-3.2-1B (cross-family)
# =============================================================================
echo ""
echo "=== Part B: Training LLaMA-3.2-1B-Instruct (LR=$LLAMA_LR, r=$LORA_R) ==="
echo "    Started at: $(date '+%Y-%m-%d %H:%M:%S')"
PART_B_LLAMA_START=$(date +%s)

$PYTHON train_distill.py \
    --student_model       "$LLAMA_STUDENT" \
    --train_data          "$TRAIN_DATA" \
    --output_dir          "$OUTPUTS/llama_student" \
    --batch_size          $BATCH_SIZE \
    --epochs              $EPOCHS \
    --lr                  $LLAMA_LR \
    --max_length          $MAX_LENGTH \
    --mask_prompt_tokens \
    --grad_accum          $GRAD_ACCUM \
    --wrong_answer_weight $WRONG_WEIGHT \
    --lora_r              $LORA_R \
    --lora_alpha          $LORA_ALPHA \
    --phase1_epochs       $PHASE1_EPOCHS \
    --torch_dtype         "$TORCH_DTYPE"

echo "    Finished at : $(date '+%Y-%m-%d %H:%M:%S')"
echo "    Time taken  : $(_elapsed $PART_B_LLAMA_START)"


# =============================================================================
# PART C — Evaluation
# =============================================================================
echo ""
echo "=== Part C: Evaluating Qwen2.5-1.5B-Instruct ==="
echo "    Started at: $(date '+%Y-%m-%d %H:%M:%S')"
PART_C_QWEN_START=$(date +%s)

$PYTHON inference_eval.py \
    --base_model             "$QWEN_STUDENT" \
    --adapter_path           "$OUTPUTS/qwen_student" \
    --test_data              "$TEST_DATA" \
    --output_predictions     "$OUTPUTS/predictions_Qwen2.5-1.5B-Instruct.jsonl" \
    --report_file            "$OUTPUTS/metrics_Qwen2.5-1.5B-Instruct.txt" \
    --max_new_tokens         $MAX_NEW_TOKENS \
    --max_model_len          $MAX_MODEL_LEN \
    --gpu_memory_utilization "$GPU_MEM" \
    --tensor_parallel_size   "$TENSOR_PARALLEL" \
    --dtype                  "$DTYPE"

echo "    Finished at : $(date '+%Y-%m-%d %H:%M:%S')"
echo "    Time taken  : $(_elapsed $PART_C_QWEN_START)"
echo "Qwen metrics:"
cat "$OUTPUTS/metrics_Qwen2.5-1.5B-Instruct.txt"

echo ""
echo "=== Part C: Evaluating LLaMA-3.2-1B-Instruct ==="
echo "    Started at: $(date '+%Y-%m-%d %H:%M:%S')"
PART_C_LLAMA_START=$(date +%s)

$PYTHON inference_eval.py \
    --base_model             "$LLAMA_STUDENT" \
    --adapter_path           "$OUTPUTS/llama_student" \
    --test_data              "$TEST_DATA" \
    --output_predictions     "$OUTPUTS/predictions_Llama-3.2-1B-Instruct.jsonl" \
    --report_file            "$OUTPUTS/metrics_Llama-3.2-1B-Instruct.txt" \
    --max_new_tokens         $MAX_NEW_TOKENS \
    --max_model_len          $MAX_MODEL_LEN \
    --enforce_eager \
    --gpu_memory_utilization "$GPU_MEM" \
    --tensor_parallel_size   "$TENSOR_PARALLEL" \
    --dtype                  "$DTYPE"

echo "    Finished at : $(date '+%Y-%m-%d %H:%M:%S')"
echo "    Time taken  : $(_elapsed $PART_C_LLAMA_START)"
echo "LLaMA metrics:"
cat "$OUTPUTS/metrics_Llama-3.2-1B-Instruct.txt"

echo ""
echo "=== Staging adapters into $FINAL_DIR/ ==="

# Qwen adapter → final_student/qwen/adapter/
rm -rf "$FINAL_DIR/qwen/adapter"
mkdir -p "$FINAL_DIR/qwen/adapter"
cp -r "$OUTPUTS/qwen_student/." "$FINAL_DIR/qwen/adapter/"

# LLaMA adapter → final_student/llama/adapter/
rm -rf "$FINAL_DIR/llama/adapter"
mkdir -p "$FINAL_DIR/llama/adapter"
cp -r "$OUTPUTS/llama_student/." "$FINAL_DIR/llama/adapter/"

echo "Final structure:"
find "$FINAL_DIR" -maxdepth 3 -print

echo ""
echo "=== Pipeline complete ==="
echo "    Finished at      : $(date '+%Y-%m-%d %H:%M:%S')"
echo "    Total time taken : $(_elapsed $PIPELINE_START)"
