# Evaluation

This guide covers the three DRTriton-7B evaluations described in the paper
([arXiv:2603.21465](https://arxiv.org/abs/2603.21465)):

| Part | Benchmark | Test-time search | Paper table |
| --- | --- | --- | --- |
| [A](#a-synthetic-benchmark-without-test-time-search) | Synthetic benchmark (400 programs) | no | Table 1, "DRTriton (ours)" |
| [B](#b-synthetic-benchmark-with-test-time-search) | Synthetic benchmark (400 programs) | yes | Table 1, "DRTriton + test-time search" |
| [C](#c-kernelbench-levels-1-3-with-test-time-search) | KernelBench Level 1 / 2 / 3 (100 / 100 / 50 tasks) | yes | Table 2, "DRTriton + test-time search" |

Every command below is run from the **repository root**: the scripts read `data/config.yaml`
and import `evaluation.*` through relative paths.

## 0. Setup

### Environment

```bash
bash install.sh          # conda env in ./venv with vLLM, PyTorch, Triton
conda activate ./venv
```

You need CUDA GPUs. Generation uses vLLM, and every candidate kernel is compiled and timed on a
GPU. The scoring scripts start one worker per visible GPU. Use `CUDA_VISIBLE_DEVICES` to choose
which GPUs they use.

KernelBench scoring (Part C, steps 4 and 5) needs a second environment, because its baseline times
match a newer PyTorch than the one vLLM is installed with here:

```bash
conda create --prefix ./venv-timing python=3.10 -y
conda activate ./venv-timing
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
pip install triton==3.5.0 numpy pyyaml astor tqdm
```

Triton compiles a small C helper the first time it runs. If it fails with a compiler error such as
`crypt.h: No such file or directory`, point it at the system compiler: `export CC=/usr/bin/gcc`.

### Model

The released checkpoint is on the Hugging Face Hub as
[`siqi00/DRTriton`](https://huggingface.co/siqi00/DRTriton) (Qwen2.5-Coder-7B-Instruct after SFT
and three curriculum DRPO stages; this is the stage-3 checkpoint, step 676). vLLM can load it by
its Hub id or from a local download:

```bash
export MODEL=siqi00/DRTriton
# or: huggingface-cli download siqi00/DRTriton --local-dir ckpt/DRTriton && export MODEL=ckpt/DRTriton
```

### Data

All benchmark files ship in [data/](../data/):

| File | Tasks | Notes |
| --- | --- | --- |
| `data/synthetic_bench.jsonl` | 400 | `difficulty` 0/1/2/3 = paper Level 1/2/5/20 (operators per program). Already contains the `subproblems` used for search. |
| `data/kernelbench_level1.jsonl` | 100 | KernelBench L1, rewritten to functional `get_inputs` / `fused_operator` form, in KernelBench problem-ID order. |
| `data/kernelbench_level2.jsonl` | 100 | KernelBench L2, same format and order. |
| `data/kernelbench_level3.jsonl` | 50 | KernelBench L3, same format and order. |
| `data/kernelbench_level{1,2,3}_sub.jsonl` | 100 / 100 / 50 | The same tasks with the `subproblems` used for search (Level 1 capped at 5 per task, as in the paper), so step 1 of Part C can be skipped. |

> The paper's Table 1 was computed on an earlier version of the synthetic benchmark with 106 Level 1
> programs. We later removed 6 (a duplicate pair and two mirrored operators), so Level 1 results can
> differ from Table 1 by 1–2 points; Levels 2, 5 and 20 are unchanged.

### Settings

| Setting | Value |
| --- | --- |
| Decoding | greedy (temperature 0), one sample per prompt (`--rollout_n 1`, the default) |
| Max new tokens | 8192 (`--max_tokens 8192`) |
| Prompt | `--prompt_style original` (the prompt DRTriton was trained with; see [prompt_config.py](prompt_config.py)) |
| Subproblem size | at most 5 consecutive operators (`--max-ops 5`), at most 1024 subproblems per program (`--max-subs`, default 1024; the paper's KernelBench Level 1 run used 5) |
| Correctness | 5 random test inputs; outputs must match the PyTorch reference (see [data/config.yaml](../data/config.yaml)) |
| Speedup | `t_pytorch / t_triton`, timed with CUDA events after warmup |
| KernelBench baselines | our own timings of the KernelBench tasks on an **A100 80GB PCIe** (Torch Eager and `torch.compile` inductor), in [data/kernelbench_baselines/](../data/kernelbench_baselines/) |

## How the metrics are computed

- **Acc (%)**: tasks whose final kernel passes verification, divided by **all** tasks.
- **Faster1 (%)**: tasks whose kernel is correct **and** faster than the PyTorch reference,
  divided by **all** tasks (not by the correct ones).
- **Avg. speedup, Success**: geometric mean of the speedup over correct tasks only.
- **Avg. speedup, Full**: geometric mean over all tasks, counting each failed task as 1x
  (the original PyTorch is kept).
- **KernelBench TE / TC**: Faster1 against KernelBench's Torch Eager / `torch.compile`
  baseline times, divided by all tasks of the level.

For the synthetic benchmark, [eval_summary_v0.py](eval_summary_v0.py) prints these numbers.
Its columns map to the paper as follows:

| `eval_summary_v0.py` output | Paper column |
| --- | --- |
| *Per-Level Breakdown* -> `Acc%` for levels 0/1/2/3 | Acc at Level 1/2/5/20 |
| *Per-Level Breakdown* -> `Faster1%` for levels 0/1/2/3 | Faster1 at Level 1/2/5/20 |
| first table -> `Speedup Mean` | Avg. speedup, Success |
| first table -> `Speedup Mean (Full)` | Avg. speedup, Full |

For KernelBench, [kernelbench_eval.py](kernelbench_eval.py) prints `Acc`, `TE` and `TC`.

---

## A. Synthetic benchmark, without test-time search

The model is prompted once with the whole program and must write one Triton implementation of it.

```bash
# 1. Generate one greedy completion per program
python evaluation/vllm_gen_eval.py \
    --model_path $MODEL \
    --data_path data/synthetic_bench.jsonl \
    --output_dir evaluation_results/synthetic_nosearch/drtriton.json \
    --max_tokens 8192 \
    --prompt_style original \
    --tensor_parallel_size 4

# 2. Verify and time every completion (writes drtriton_annotated.json)
python evaluation/eval_from_json_fast.py \
    --input evaluation_results/synthetic_nosearch/drtriton.json

# 3. Summarize
python evaluation/eval_summary_v0.py --in_dir evaluation_results/synthetic_nosearch
```

`--output_dir` takes a file path, not a directory. Set `--tensor_parallel_size` to the number
of GPUs vLLM should use.

## B. Synthetic benchmark, with test-time search

Test-time search (paper, Section 4.5):

1. Split each program into all runs of 1 to 5 consecutive operators (the subproblems).
2. Generate a kernel for each subproblem.
3. Put each verified kernel back into the program.
4. Benchmark the resulting programs and keep the fastest correct one.

`data/synthetic_bench.jsonl` already contains the subproblems, so step 1 is not needed here.

```bash
# 1. Generate one greedy kernel per subproblem (about 10.9k prompts)
python evaluation/vllm_gen_subproblem.py \
    --model_path $MODEL \
    --data_path data/synthetic_bench.jsonl \
    --output_path evaluation_results/synthetic_search/drtriton.jsonl \
    --max_tokens 8192 \
    --prompt_style original \
    --tensor_parallel_size 4

# 2. Build one runnable candidate program per generated subproblem kernel
#    (writes drtriton_with_replacements.jsonl)
python evaluation/subproblem_replace.py \
    --input evaluation_results/synthetic_search/drtriton.jsonl

# 3. Verify and time every candidate; keep the fastest correct one per program
#    (best_triton / best_score / best_speedup)
python evaluation/eval_from_subproblem.py \
    --input evaluation_results/synthetic_search/drtriton_with_replacements.jsonl \
    --output evaluation_results/synthetic_search/drtriton_annotated.jsonl

# 4. Summarize
python evaluation/eval_summary_v0.py --in_dir evaluation_results/synthetic_search
```

`vllm_gen_subproblem.py` always decodes greedily. Step 3 is the slow part: the paper reports
about 2.7 hours to validate the roughly 10.6k candidates, against 0.13 hours for generation. Results are only
written once all candidates are checked, so an interrupted run starts over.

## C. KernelBench Levels 1-3, with test-time search

The search pipeline is the same as in Part B, plus two steps. First, build the subproblems from
the KernelBench tasks. Second, re-time the winning kernels and compare them with KernelBench's
baseline times.

The baseline times (Torch Eager and `torch.compile`) ship in
`data/kernelbench_baselines/A100_80G_PCIe/`. They were measured on an A100 80GB PCIe and are not
part of the KernelBench repository.

Run steps 4 and 5 in `./venv-timing` ([setup](#environment)), which has the software the baselines
match: **PyTorch 2.9.0 (CUDA 12.8) and Triton 3.5.0**.
The PyTorch version changes the timings a lot on its own. For example, on the same GPU, AlexNet
(Level 3, task 5) takes 48 ms in eager PyTorch 2.9 and 56 ms in 2.6, which is enough to change TE and TC.

Then run each level (`L=1`, `2`, `3`):

```bash
conda activate ./venv
L=2
OUT=evaluation_results/kernelbench_l$L

# 1. Split each task into subproblems of at most 5 operators.
#    Optional: data/kernelbench_level${L}_sub.jsonl already ships with these subproblems.
#    Running it rewrites that file (for L=1, add --max-subs 5 to match the paper run).
# python evaluation/subproblem.py \
#     --input data/kernelbench_level$L.jsonl \
#     --output data/kernelbench_level${L}_sub.jsonl \
#     --max-ops 5

# 2. Generate one greedy kernel per subproblem
python evaluation/vllm_gen_subproblem.py \
    --model_path $MODEL \
    --data_path data/kernelbench_level${L}_sub.jsonl \
    --output_path $OUT/drtriton.jsonl \
    --max_tokens 8192 \
    --prompt_style original \
    --tensor_parallel_size 4

# 3. Build candidate programs
python evaluation/subproblem_replace.py --input $OUT/drtriton.jsonl

# 4. Switch environment, then verify and time candidates; keep the best per task (gives Acc)
conda activate ./venv-timing
python evaluation/eval_from_subproblem.py \
    --input $OUT/drtriton_with_replacements.jsonl \
    --output $OUT/drtriton_annotated.jsonl

# 5. Re-time each winning kernel on one GPU, with nothing else running on it, and compare
#    with the KernelBench Torch Eager (TE) and torch.compile (TC) baselines
CUDA_VISIBLE_DEVICES=0 python evaluation/kernelbench_eval.py \
    --input $OUT/drtriton_annotated.jsonl \
    --level $L \
    --baseline_dir data/kernelbench_baselines/A100_80G_PCIe
```

Step 5 writes `drtriton_re_evaluated.jsonl` and prints a JSON summary. In that summary, `Acc`,
`TE` and `TC` are the paper's columns, and `TE_2x` / `TC_2x` count kernels that are at least
twice as fast. It matches result rows to baseline problems **by position**, so the annotated
file must keep all 100 / 100 / 50 tasks in the order of `data/kernelbench_level$L.jsonl`. The
script stops with an error if the row counts differ.

### Results

After fixing some issues in the evaluation scripts, we redid the KernelBench evaluation of DRTriton-7B
on an A100 80GB PCIe with PyTorch 2.9.0 (median of three timing runs). Level 3 differs from the paper.

| KernelBench | Acc (%) | TE (%) | TC (%) |
| --- | --- | --- | --- |
| Level 1 | 69 | 15 | 13 |
| Level 2 | 97 | 92 | 55 |
| Level 3 | 86 | 54 | 24 |

## Reproducibility notes

- **Acc** depends on generation and verification, not on how fast the GPU is.
- **Faster1 / TE / TC and speedups** depend on wall-clock timing. They vary with the GPU model,
  clocks, driver/Triton/PyTorch versions and other load on the GPU. Many KernelBench kernels run
  within a few percent of the baseline, so a "faster" verdict can flip between runs.
  The KernelBench baselines were measured on an **A100 80GB PCIe**. On other
  hardware, TE and TC are only meaningful against baselines measured on that same GPU type.
- Re-run step 5 of Part C (it only re-times) to see how much the timing varies on your machine.
- vLLM greedy decoding is not bit-exact across vLLM versions, GPU types or tensor-parallel sizes,
  so a few generations, and therefore a few tasks, may differ.

## Other scripts

| Script | Purpose |
| --- | --- |
| [vllm_gen_eval.py](vllm_gen_eval.py) | Whole-program generation. Besides vLLM it supports `--generation_method claude / gemini / sglang` for API baselines (with `--prompt_style openai`). `--rollout_n N` draws N samples (the first greedy, the rest at `--temperature`) for pass@k. |
| [claude_gen_subproblem.py](claude_gen_subproblem.py) | Drop-in replacement for `vllm_gen_subproblem.py` that uses the Claude API (for the Claude + test-time search baseline). |
| [openai_evaluator.py](openai_evaluator.py), [openai_multi_sample_evaluator.py](openai_multi_sample_evaluator.py) | OpenAI-API baselines. `openai_evaluator.py` retries with error feedback, up to 10 tries. |
| [eval_summary_v0.py](eval_summary_v0.py) | Synthetic-benchmark summary: Acc / Faster1 / speedup per level, pass@k when there are several samples. |
| [kernelbench_eval.py](kernelbench_eval.py) | KernelBench re-timing and TE/TC comparison. Also accepts whole-program `*_annotated.json` files. |
| [op_success_rate.py](op_success_rate.py) | Pass rate per operator. |
| [compare_eval_results.py](compare_eval_results.py) | List tasks that are correct in one annotated result file and wrong in another. |
| [convert_multi_sample_to_single.py](convert_multi_sample_to_single.py) | Reduce a multi-sample result file to one answer per task (the first correct one, otherwise the last). |
| [verify_conversion.py](verify_conversion.py) | Check that a functional KernelBench rewrite produces the same outputs as the original `nn.Module`. |
