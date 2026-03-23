## Dataset Preparation

Before running evaluation, convert the raw KernelBench `.py` files into JSONL format using `prepare_kernelbench_jsonl.py`. This script reads all `.py` files from each level of the KernelBench directory and writes one `kernelbench.jsonl` per level under the output directory.
```bash
python prepare_kernelbench_jsonl.py \
    --input    KernelBench \
    --output_dir outputs/kernelbench_testset
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--input` | `KernelBench` | Path to the cloned KernelBench repository |
| `--output_dir` | `outputs/kernelbench_testset` | Root output directory; a `level{N}/` subdirectory is created for each level |

This produces:
```
outputs/kernelbench_testset/
├── level1/
│   └── kernelbench.jsonl
├── level2/
│   └── kernelbench.jsonl
└── level3/
    └── kernelbench.jsonl
```

---

## Evaluation

Open `run_evaluate_kernelbench.sh` and edit the three variables at the top:
```bash
MODEL_PATH=$(realpath "../ckpts/your-model-checkpoint")
OUTPUT_DIR=$(realpath "../ckpts/your-model-checkpoint/eval/kernelbench")
LEVEL_ID=1   # KernelBench difficulty level (1, 2, or 3)
```

Then run:
```bash
bash run_evaluate_kernelbench.sh
```

### What the script does

| Step | Script | Description |
|------|--------|-------------|
| 1 | `run_ray_prepare_kernelbench.py` | Prepares the raw KernelBench dataset for the given level |
| 2 | `kernelbench_subproblems.py` | Generates sliding-window subproblems (window sizes 1–5) |
| 3 | `convert_aten_to_torch.py` | Converts ATen ops to standard `torch` calls |
| 4 | `run_ray_verify_subproblems.py` | Verifies subproblem outputs are numerically correct |
| 5 | `run_ray_rollout_nvrtc.py` | Runs LLM inference to generate NVRTC kernel candidates |
| 6 | `run_ray_compile_and_verify_nvrtc.py` | Compiles and validates generated CUDA kernels |
| 7 | `kernelbench_patch.py` + `run_ray_verify_kernelbench.py` | Patches benchmarks with best kernels and measures speedup |
| 8 | `print_kernelbench_status.py` | Prints a summary table of speedups and pass rates |

### Output

Results are written to:

```
${OUTPUT_DIR}/level${LEVEL_ID}/kernelbench_eval.jsonl
```