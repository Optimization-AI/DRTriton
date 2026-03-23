#!/bin/bash
set -euo pipefail

# ─── User-defined variables ───────────────────────────────────────────────────
MODEL_PATH=$(realpath "../ckpts/Qwen2.5-Coder-7B_pytorch2nvrtc_sft_dataset_v6_lr1e-5_epochs10.0")
OUTPUT_DIR=$(realpath "../ckpts/Qwen2.5-Coder-7B_pytorch2nvrtc_sft_dataset_v6_lr1e-5_epochs10.0/eval/kernelbench")
LEVEL_ID=1
# ──────────────────────────────────────────────────────────────────────────────

KERNELBENCH_DIR="outputs/kernelbench_testset"
LEVEL_DIR="${KERNELBENCH_DIR}/level${LEVEL_ID}"
EVAL_DIR="${OUTPUT_DIR}/level${LEVEL_ID}"

echo "==> [1/8] Preparing KernelBench dataset (level ${LEVEL_ID})..."
python kernelbench/run_ray_prepare_kernelbench.py \
    --input_files  "${LEVEL_DIR}/kernelbench.jsonl" \
    --output_dir   "${LEVEL_DIR}/" \
    --batch_size   1 \
    --num_gpus_per_worker 1

echo "==> [2/8] Generating subproblems..."
python kernelbench/kernelbench_subproblems.py \
    --input_file   "${LEVEL_DIR}/kernelbench_meta.jsonl" \
    --output_file  "${LEVEL_DIR}/kernelbench_subproblems.jsonl" \
    --window_sizes 1 2 3 4 5

echo "==> [3/8] Converting ATen ops to torch calls..."
python kernelbench/convert_aten_to_torch.py \
    --input_file   "${LEVEL_DIR}/kernelbench_subproblems.jsonl" \
    --output_file  "${LEVEL_DIR}/kernelbench_subproblems_torch.jsonl"

echo "==> [4/8] Verifying subproblems..."
python kernelbench/run_ray_verify_subproblems.py \
    --input_file   "${LEVEL_DIR}/kernelbench_subproblems.jsonl" \
    --output_file  "${LEVEL_DIR}/kernelbench_subproblems_verified.jsonl" \
    --timeout      60

echo "==> [5/8] Running rollout (model inference)..."
python run_ray_rollout_nvrtc.py \
    --num_rollouts         5 \
    --output_dir           "${EVAL_DIR}" \
    --model_path           "${MODEL_PATH}" \
    --tensor_parallel_size 2 \
    --input_fn             "${LEVEL_DIR}/kernelbench_subproblems_verified.jsonl"

echo "==> [6/8] Compiling and verifying NVRTC outputs..."
python run_ray_compile_and_verify_nvrtc.py \
    "${EVAL_DIR}/final_rollout_output.jsonl"

echo "==> [7/8] Patching KernelBench and running final evaluation..."
python kernelbench/kernelbench_patch.py \
    --kernelbench_file "${LEVEL_DIR}/kernelbench_meta.jsonl" \
    --subproblem_file  "${EVAL_DIR}/compile_and_verify.jsonl" \
    --output_file      "${EVAL_DIR}/kernelbench_patched.jsonl"

python kernelbench/run_ray_verify_kernelbench.py \
    --input_file  "${EVAL_DIR}/kernelbench_patched.jsonl" \
    --output_file "${EVAL_DIR}/kernelbench_eval.jsonl" \
    --threshold   1e-3

echo "==> [8/8] Printing KernelBench status..."
python kernelbench/print_kernelbench_status.py \
    "${EVAL_DIR}/kernelbench_eval.jsonl"

echo "==> All steps complete. Results in: ${EVAL_DIR}/kernelbench_eval.jsonl"