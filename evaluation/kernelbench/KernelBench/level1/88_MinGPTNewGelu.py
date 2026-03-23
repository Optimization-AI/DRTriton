"""Auto-generated from torch.export graph."""

import torch
import operator
from torch import device

def get_placeholders(model, *inputs):
    """
    Collect all placeholder tensors needed by graph_forward().
    """
    ph = {}

    # ── parameters ──────────────────────────────────────────────
    _param_map = {}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {}
    _buffers = dict(model.named_buffers())
    for ph_name, target in _buffer_map.items():
        ph[ph_name] = _buffers[target]

    # ── runtime inputs ───────────────────────────────────────
    ph['x'] = inputs[0]

    return ph


"""
Auto-generated forward pass from torch.export graph.
Call graph_forward(ph) where ph is a dict of placeholder tensors.
"""

import torch
import operator


def graph_forward(ph: dict):
    """
    ph: dict mapping placeholder names to tensors.
    Expected keys:
        'x'
    """
    x = ph['x']
    mul = torch.ops.aten.mul.Tensor(x, 0.5)
    pow_1 = torch.ops.aten.pow.Tensor_Scalar(x, 3.0)
    mul_1 = torch.ops.aten.mul.Tensor(pow_1, 0.044715)
    add = torch.ops.aten.add.Tensor(x, mul_1)
    mul_2 = torch.ops.aten.mul.Tensor(add, 0.7978845608028654)
    tanh = torch.ops.aten.tanh.default(mul_2)
    add_1 = torch.ops.aten.add.Tensor(tanh, 1.0)
    mul_3 = torch.ops.aten.mul.Tensor(mul, add_1)
    return (mul_3,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math

    # From https://github.com/karpathy/minGPT/blob/master/mingpt/model.py

    class Model(nn.Module):
        """
        Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
        Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
        """
        def __init__(self):
            super(Model, self).__init__()
    
        def forward(self, x):
            return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))

    batch_size = 8192
    dim = 8192

    def get_inputs():
        return [torch.rand(batch_size, dim)]

    def get_init_inputs():
        return []

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)