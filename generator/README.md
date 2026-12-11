# PyTorch synthetic program generator

`gen.py` writes random PyTorch programs for training and evaluating Triton kernel generation. A
constraint solver ([OR-Tools CP-SAT](https://developers.google.com/optimization/cp/cp_solver)) picks
tensor shapes and operator parameters that fit together, so every program is valid by construction.
No language model is involved, and it runs on CPUs only.

We used it to make all the RL training data for DRTriton
([siqi00/DRTriton-Data](https://huggingface.co/datasets/siqi00/DRTriton-Data)) and the
[synthetic benchmark](../data/synthetic_bench.jsonl).

## Quick start

```bash
pip install torch ortools
python generator/gen.py --output_file programs.jsonl --level 2 --target_count 1000 --num_workers 8
```

Each line of the output is one program:

```json
{
  "pytorch": "import torch\n\ndef get_inputs():\n    tensor_0 = torch.randn([1024, 16, 8192, 1], dtype=torch.float32)\n    tensor_1 = torch.randn([8192, 5], dtype=torch.float32)\n    return [tensor_0, tensor_1]\n\ndef fused_operator(tensor_0, tensor_1):\n    tensor_6 = torch.add(tensor_0, tensor_1)\n    tensor_8 = torch.nn.functional.logsigmoid(tensor_6)\n    return [tensor_8]",
  "difficulty": 2,
  "meta": {
    "input_shapes": [[1024, 16, 8192, 1], [8192, 5]],
    "input_dtypes": ["torch.float32", "torch.float32"],
    "output_shape": [[1024, 16, 8192, 5]],
    "output_dtype": ["torch.float32"]
  }
}
```

`get_inputs()` makes the input tensors and `fused_operator()` is the computation to turn into a Triton
kernel. `difficulty` is the `--level` the program was generated with.

## Options

| Option | Meaning |
| --- | --- |
| `--output_file` | Output JSONL file (required). Programs are appended as they are made. |
| `--level` | Operators per program (required), see below. |
| `--target_count` | Number of programs (default 10,000). |
| `--num_workers` | Parallel worker processes (default 1). |
| `--start_idx` | Index of the first program (default 0). Use it to split one job across machines. |

| `--level` | Operators per program | How operators are chosen |
| --- | --- | --- |
| 1 | 1 | Cycles through every operator in turn |
| 2 | 2 | Cycles through every ordered pair of operators |
| N ≥ 3 | N | Random operators |

## Speed

Measured on a 255-core server: one worker makes 2–4 programs per second, and
32 workers made 3,200 five-operator programs in 107 seconds, about 30 per second. At that rate,
20,000 programs take about 11 minutes.

Each worker uses several threads (the solver and PyTorch), so the machine load climbs well above
`--num_workers`. On a shared machine, start with fewer workers.

## How it works

1. **Choose operators** for the program according to `--level`.
2. **Solve for shapes and parameters.** [main_cp_sat_v1.py](main_cp_sat_v1.py) builds a graph of the
   operators and asks CP-SAT for tensor shapes, operator parameters (dimensions, strides, padding, groups
   and so on) and a compute size of 2^31 to 2^32 FLOPs. If no solution exists, it halves the lower FLOP
   limit and tries again; if a combination is impossible, the worker tries a random one instead.
3. **Write PyTorch code** for the solved graph, check that it parses and defines both functions, and
   append it to the output file.

Limits on tensors are set in [ops.py](ops.py): at most 5 dimensions, at most 8,192 per dimension and at
most 2^30 elements per tensor.

To also run every program on a GPU before keeping it, pass `run_val=True` to `get_sample()` in
[gen.py](gen.py).

## Operators

[ops.py](ops.py) defines 123 operator classes, including:

| Kind | Examples |
| --- | --- |
| Elementwise | Add, Sub, Mul, Div, Pow, Sqrt, Exp, Log, Abs, Clamp, Where, Lerp, Maximum, Minimum |
| Activations | ReLU, LeakyReLU, GELU, SELU, ELU, Mish, Swish, Sigmoid, Tanh, Softplus, Softsign, Hardswish |
| Reductions | Sum, Mean, Max, Min, Var, ArgMax, ArgMin, LogSumExp, CumSum, CumProd, Norm |
| Linear algebra | Matmul, Bmm, Linear, AddMM, Einsum, ScaledDotProductAttention |
| Normalization | BatchNorm, LayerNorm, GroupNorm, InstanceNorm, Softmax, LogSoftmax |
| Convolution and pooling | Conv1d/2d/3d, ConvTranspose1d/2d/3d, MaxPool, AvgPool, AdaptiveAvgPool |
| Losses | CrossEntropyLoss, KLDiv, SmoothL1Loss, TripletMarginLoss |
| Shape and indexing | View, Reshape, Permute, Cat, Stack, Split, Slice, Pad, Roll, Flip, Triu, Tril, Embedding |

To add an operator, define a class in `ops.py` (subclass `BasicOp`, with its shape constraints, FLOP
count and `render()`), then add it to `DEFAULT_OP_SPECS` in `main_cp_sat_v1.py`.

## Making training files

[create_parquet.py](create_parquet.py) turns generator output into the parquet format the RL trainer
reads. It shuffles the programs, keeps the last 200 for validation, and wraps each program in the
training prompt:

```bash
python generator/create_parquet.py --ops_dir programs.jsonl --local_dir data/
```

It writes `data/train.parquet` and `data/test.parquet`; rename them before making another set. Run it
in the training environment (it imports `verl`). The `reward_model.ground_truth` field holds the PyTorch
program that the RL reward checks generated kernels against.
