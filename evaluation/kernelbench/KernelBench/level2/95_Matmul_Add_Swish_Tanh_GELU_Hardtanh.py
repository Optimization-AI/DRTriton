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
    _param_map = {'p_add_value': 'add_value', 'p_matmul_weight': 'matmul.weight', 'p_matmul_bias': 'matmul.bias'}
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
        'p_add_value'
        'p_matmul_weight'
        'p_matmul_bias'
        'x'
    """
    p_add_value = ph['p_add_value']
    p_matmul_weight = ph['p_matmul_weight']
    p_matmul_bias = ph['p_matmul_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_matmul_weight, p_matmul_bias)
    add = torch.ops.aten.add.Tensor(linear, p_add_value)
    sigmoid = torch.ops.aten.sigmoid.default(add)
    mul = torch.ops.aten.mul.Tensor(sigmoid, add)
    tanh = torch.ops.aten.tanh.default(mul)
    gelu = torch.ops.aten.gelu.default(tanh)
    hardtanh = torch.ops.aten.hardtanh.default(gelu)
    return (hardtanh,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a matrix multiplication, adds a value, applies Swish, Tanh, GELU, and Hardtanh activation functions.
        """
        def __init__(self, in_features, out_features, add_value_shape):
            super(Model, self).__init__()
            self.matmul = nn.Linear(in_features, out_features)
            self.add_value = nn.Parameter(torch.randn(add_value_shape)) 

        def forward(self, x):
            x = self.matmul(x)
            x = x + self.add_value
            x = torch.sigmoid(x) * x # Swish
            x = torch.tanh(x)
            x = torch.nn.functional.gelu(x) # GELU
            x = torch.nn.functional.hardtanh(x, min_val=-1, max_val=1) # Hardtanh
            return x

    batch_size = 1024
    in_features = 8192
    out_features = 8192
    add_value_shape = (out_features,)

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, add_value_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)