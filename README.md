<div align="center">

# DRTriton

**Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation**

[![arXiv](https://img.shields.io/badge/arXiv-2603.21465-b31b1b.svg)](https://arxiv.org/abs/2603.21465)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-DRTriton--7B-ffcc4d.svg)](https://huggingface.co/siqi00/DRTriton)
[![Data](https://img.shields.io/badge/%F0%9F%A4%97%20Data-DRTriton--Data-ffcc4d.svg)](https://huggingface.co/datasets/siqi00/DRTriton-Data)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

</div>

DRTriton turns PyTorch programs into fast, correct [Triton](https://triton-lang.org/) GPU kernels.
We train a 7B model with reinforcement learning on synthetic PyTorch programs, then use a test-time
search that splits large programs into pieces the model can handle.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/kernelbench_l2_dark.svg">
    <img src="assets/kernelbench_l2_light.svg" width="640" alt="Bar chart: on KernelBench Level 2, DRTriton-7B with search produces a kernel faster than PyTorch eager on 92% of tasks, against 23% for GPT-5.2, 19% for Claude-Sonnet-4.5, 15% for DeepSeek-R1 and 14% for AutoTriton and Qwen-3-Coder-480B.">
  </picture>
</p>

## Highlights

### 1. A fast synthetic program generator, no LLM needed

[generator/](generator/) builds random PyTorch programs from over 60 operators, using constraint
programming to pick valid shapes and parameters. Every program is run before it is kept, so the data
is always executable. No language model is involved, so data is cheap: one GPU worker produces about
**2–4 checked programs per second**, or roughly 20,000 five-operator programs in 20 minutes on 8 GPUs.

The training data we generated, plus the SFT pairs, is on the Hub:
[**siqi00/DRTriton-Data**](https://huggingface.co/datasets/siqi00/DRTriton-Data).

### 2. A synthetic benchmark that scales with program size

[**data/synthetic_bench.jsonl**](data/synthetic_bench.jsonl) holds 406 held-out programs with
1, 2, 5 and 20 operators, so you can see where a model stops coping as programs grow. Each program
ships with its subproblems for test-time search. KernelBench Levels 1–3 are included in the same
format ([data/](data/)).

### 3. An open-weight model with a ready-to-run training pipeline

[**DRTriton-7B**](https://huggingface.co/siqi00/DRTriton) is Qwen2.5-Coder-7B-Instruct after
supervised fine-tuning ([DRTriton-SFT](https://huggingface.co/siqi00/DRTriton-SFT)) and three stages of
curriculum RL on programs of 1, 2 and 5 operators. The reward is correctness plus speed-up over
PyTorch. The full pipeline runs on one 8-GPU node with the bundled [verl](verl/):

```bash
huggingface-cli download siqi00/DRTriton-SFT --local-dir checkpoints/drtriton-sft   # or train it: examples/drtriton/sft.sh
bash examples/drtriton/train_rl.sh checkpoints/drtriton-sft                          # RL stages 1-3
```

### 4. Test-time search that works with any model

The search splits a program into every run of up to five consecutive operators, generates a kernel for
each, puts the verified kernels back, and keeps the fastest correct program. It needs no training and
helps every model we tried:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/search_kernelbench_dark.svg">
    <img src="assets/search_kernelbench_light.svg" width="640" alt="Grouped bar chart: share of KernelBench tasks with a kernel faster than PyTorch eager, without and with test-time search. Claude-Sonnet-4.5: Level 2 from 19 to 68 percent, Level 3 from 12 to 64 percent. AutoTriton: Level 2 from 14 to 32 percent, Level 3 from 14 to 48 percent.">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/search_synthetic_dark.svg">
    <img src="assets/search_synthetic_light.svg" width="640" alt="Grouped bar chart: DRTriton-7B's share of correctly converted synthetic programs, without and with test-time search. 1 operator: 87 and 87 percent. 2 operators: 75 and 96. 5 operators: 15 and 99. 20 operators: 0 and 99.">
  </picture>
</p>

Every number above can be reproduced with the scripts in [evaluation/](evaluation/); the
[evaluation guide](evaluation/README.md) walks through each benchmark step by step.

## How it works

```mermaid
flowchart LR
    G["Program generator<br/>(constraint solver)"] --> D[("Synthetic PyTorch<br/>programs")]
    D --> SFT["SFT<br/>Qwen2.5-Coder-7B"]
    SFT --> RL["Curriculum RL (DRPO)<br/>1 → 2 → 5 operators"]
    RL --> M(["DRTriton-7B"])
    P["New PyTorch<br/>program"] --> S["Test-time search<br/>split into subproblems"]
    M --> S
    S --> K["Fastest correct<br/>Triton program"]
```

## Quick start

Generate a kernel with [vLLM](https://github.com/vllm-project/vllm), from the repository root:

```python
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from evaluation.prompt_config import SYSTEM_PROMPT, get_user_prompt

pytorch_code = """import torch

def get_inputs():
    return [torch.randn([1024, 1024]), torch.randn([1024, 1024])]

def fused_operator(tensor_0, tensor_1):
    return [torch.relu(torch.add(tensor_0, tensor_1))]
"""

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("siqi00/DRTriton")
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": get_user_prompt(pytorch_code)}],
        tokenize=False, add_generation_prompt=True)
    output = LLM(model="siqi00/DRTriton").generate([prompt], SamplingParams(temperature=0.0, max_tokens=8192))
    print(output[0].outputs[0].text)   # Triton code between <triton_code> tags
```

## Repository layout

| Path | Purpose |
| --- | --- |
| [generator/](generator/) | Synthetic PyTorch computation-graph generator (CP-SAT based). See [generator/README.md](generator/README.md). |
| [evaluation/](evaluation/) | Rollout + correctness/speedup evaluation harness for models and APIs. See [evaluation/README.md](evaluation/README.md). |
| [data/](data/) | Benchmark datasets and the evaluation harness config. |
| [verl/](verl/) | Vendored [verl](https://github.com/volcengine/verl) RL training framework used for curriculum RL. |
| [examples/drtriton/](examples/drtriton/) | Scripts for supervised fine-tuning and the three RL stages. |
| [install.sh](install.sh) | Environment bootstrap (conda + vLLM/SGLang + verl, editable install). |
| [requirements.txt](requirements.txt) | Full development dependency set. |

### Datasets in `data/`

| File | Description |
| --- | --- |
| [data/synthetic_bench.jsonl](data/synthetic_bench.jsonl) | Synthetic benchmark produced by the generator, with per-sample `subproblems`. |
| [data/kernelbench_level1.jsonl](data/kernelbench_level1.jsonl) | KernelBench Level 1 tasks (single primitive ops), converted to the `fused_operator` / `get_inputs` format. |
| [data/kernelbench_level2.jsonl](data/kernelbench_level2.jsonl) | KernelBench Level 2 tasks (fused operator sequences). |
| [data/kernelbench_level3.jsonl](data/kernelbench_level3.jsonl) | KernelBench Level 3 tasks (full model architectures). |
| [data/config.yaml](data/config.yaml) | Templates the evaluation harness fills with generated Triton code to check correctness, NaN/Inf safety, dtype/shape match, and timing. |
| [data/config_train.yaml](data/config_train.yaml) | The templates the RL reward uses during training. |

Training data is on the Hugging Face Hub; see [Training data](#1-training-data).

Each task is a JSON line containing a `pytorch` field with two functions:

```python
def get_inputs():
    # returns a list of input tensors
    ...

def fused_operator(*inputs):
    # the computation to be turned into a Triton kernel
    return [outputs]
```

## Installation

```bash
git clone https://github.com/Optimization-AI/DRTriton.git && cd DRTriton
bash install.sh
```

`install.sh` creates a local conda env at `./venv` (Python 3.10), installs vLLM/SGLang (and
optionally Megatron), installs this repo editable, and adds the training/eval extras
(`hydra-core`, `datasets`, `accelerate`, `wandb`, ...). A CUDA GPU is required for kernel
execution and validation.

For a data-generation-only environment:

```bash
pip install torch ortools
```

## Usage

### 1. Training data

All training data is on the Hugging Face Hub as
[siqi00/DRTriton-Data](https://huggingface.co/datasets/siqi00/DRTriton-Data). Download it into `data/`,
where the training scripts read it:

```bash
huggingface-cli download siqi00/DRTriton-Data --repo-type dataset --include "*.parquet" --local-dir data
```

| File | Programs | Used for |
| --- | --- | --- |
| `train_sft.parquet` | 2,932 PyTorch–Triton pairs | Supervised fine-tuning |
| `train_v4_l0.parquet` | 6,156 with 1 operator | RL stage 1 |
| `train_v4_l1.parquet`, `train_v4_l1b2.parquet` | 19,785 + 19,061 with 2 operators | RL stage 2 |
| `train_v4_l2.parquet` | 21,656 with 5 operators | RL stage 3 |

Each RL file has a 200-program `test_*.parquet` companion for validation during training.

To make new synthetic programs, use the generator (one GPU per worker; every program is run before it
is kept). `--level N` gives programs with N operators:

```bash
python generator/gen.py --output_file data/random_torch_l2.jsonl --level 2 --target_count 20000
```

See [generator/README.md](generator/README.md) for the options and the supported operators.

### 2. Training

Training uses the vendored [verl](verl/) framework on one node with 8 GPUs. Run every command from the
repository root.

**Supervised fine-tuning.** Qwen2.5-Coder-7B-Instruct, 10 epochs on `train_sft.parquet`:

```bash
bash examples/drtriton/sft.sh
```

The result is released as [siqi00/DRTriton-SFT](https://huggingface.co/siqi00/DRTriton-SFT). To start
the RL stages from it instead of training your own:

```bash
huggingface-cli download siqi00/DRTriton-SFT --local-dir checkpoints/drtriton-sft
```

**Reinforcement learning.** Three DRPO stages on programs of increasing size, each starting from the
previous stage's model:

| Stage | Data | Epochs | Steps |
| --- | --- | --- | --- |
| 1 | `train_v4_l0` (1 operator) | 4 | 768 |
| 2 | `train_v4_l1` twice, then `train_v4_l1b2` (2 operators) | 1 + 1 + 1 | 618 + 618 + 595 |
| 3 | `train_v4_l2` (5 operators) | 1 | 676 |

```bash
bash examples/drtriton/train_rl.sh checkpoints/drtriton-sft
```

This runs the five training runs in order. Each one is a call to
[examples/drtriton/rl.sh](examples/drtriton/rl.sh), which holds all the hyperparameters (batch size 32,
8 rollouts per prompt, learning rate 1e-6, `tau=5`, `Lambda=0.1`, log speed reward). After each run it
converts the last checkpoint to Hugging Face format in `checkpoints/drtriton/<run>-hf`. The final model,
`checkpoints/drtriton/stage3-hf`, corresponds to the released
[siqi00/DRTriton](https://huggingface.co/siqi00/DRTriton).

The reward runs every generated kernel against the PyTorch program in `reward_model.ground_truth`. It
uses the test templates in [data/config_train.yaml](data/config_train.yaml) and the training GPUs.
Training logs to the console and to Weights & Biases: set `WANDB_API_KEY`, or remove `'wandb'` from
`trainer.logger` in `rl.sh` and `sft.sh`.

### 3. Evaluation

The [evaluation/](evaluation/) scripts run a model over a benchmark, extract the generated
Triton code, and score correctness + speedup against eager PyTorch. Typical flow:

```bash
# Pass@n rollout with a local model via vLLM
python evaluation/vllm_gen_eval.py \
    --model_path /path/to/checkpoint \
    --data_path data/kernelbench_level2.jsonl \
    --output_dir evaluation_results/kb_l2/model.json \
    --max_tokens 8192 \
    --prompt_style original \
    --tensor_parallel_size 4

# Score a results file (correctness + speedup)
python evaluation/eval_from_json_fast.py --input evaluation_results/kb_l2/model.json
```

Test-time search via subproblem decomposition:

```bash
# 1. Split programs into subproblems of at most 5 operators.
#    Skip this for the benchmarks in data/: synthetic_bench.jsonl and kernelbench_level{1,2,3}_sub.jsonl
#    already contain their subproblems. For your own data:
#    python evaluation/subproblem.py --input my_tasks.jsonl --output my_tasks_sub.jsonl --max-ops 5

# 2. Generate a Triton kernel per subproblem (vLLM / Claude / OpenAI variants exist)
python evaluation/vllm_gen_subproblem.py \
    --model_path /path/to/model \
    --data_path data/synthetic_bench.jsonl \
    --output_path evaluation_results/tts/model.jsonl \
    --tensor_parallel_size 4 --max_tokens 8192 --prompt_style original

# 3. Stitch subproblem kernels back into runnable programs
python evaluation/subproblem_replace.py --input evaluation_results/tts/model.jsonl

# 4. Correctness + speedup evaluation
python evaluation/eval_from_subproblem.py \
    --input evaluation_results/tts/model_with_replacements.jsonl \
    --output evaluation_results/tts/model_annotated.jsonl
```

Additional helpers: [evaluation/op_success_rate.py](evaluation/op_success_rate.py)
(per-operator pass rate), [evaluation/eval_summary_v0.py](evaluation/eval_summary_v0.py)
(pass@k aggregation), [evaluation/compare_eval_results.py](evaluation/compare_eval_results.py).
See [evaluation/README.md](evaluation/README.md) for more.

## How correctness is checked

For every task the harness runs the reference `fused_operator` and the generated
`triton_fused_operator` on the same inputs (repeated with fresh random inputs) and requires:
matching output count, type, shape, and dtype; no NaN/Inf; and value agreement
(`torch.norm(x - y) / (1e-6 + torch.norm(x)) < 1e-3` for floats, exact equality otherwise).
Speedup is measured with CUDA events after warmup. The exact templates live in
[data/config.yaml](data/config.yaml).

## Citation

If you use DRTriton, please cite:

```bibtex
@article{guo2026drtriton,
  title={DRTriton: Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation},
  author={Guo, Siqi and Lin, Ming and Yang, Tianbao},
  journal={arXiv preprint arXiv:2603.21465},
  year={2026}
}
```

## Acknowledgements

The [verl/](verl/) directory vendors [verl](https://github.com/volcengine/verl) (Apache-2.0).
Benchmark tasks are adapted from [KernelBench](https://github.com/ScalingIntelligence/KernelBench).

## License

DRTriton is released under the [Apache License 2.0](LICENSE). The vendored verl code is also
Apache-2.0 ([license](verl/LICENSE), [notice](verl/Notice.txt)). The KernelBench tasks in `data/`
are adapted from KernelBench, which is under the [MIT License](data/LICENSE.KernelBench).
