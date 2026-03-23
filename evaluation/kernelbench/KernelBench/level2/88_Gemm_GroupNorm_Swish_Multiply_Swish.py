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
    _param_map = {'p_multiply_weight': 'multiply_weight', 'p_gemm_weight': 'gemm.weight', 'p_gemm_bias': 'gemm.bias', 'p_group_norm_weight': 'group_norm.weight', 'p_group_norm_bias': 'group_norm.bias'}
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
        'p_multiply_weight'
        'p_gemm_weight'
        'p_gemm_bias'
        'p_group_norm_weight'
        'p_group_norm_bias'
        'x'
    """
    p_multiply_weight = ph['p_multiply_weight']
    p_gemm_weight = ph['p_gemm_weight']
    p_gemm_bias = ph['p_gemm_bias']
    p_group_norm_weight = ph['p_group_norm_weight']
    p_group_norm_bias = ph['p_group_norm_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_gemm_weight, p_gemm_bias)
    group_norm = torch.ops.aten.group_norm.default(linear, 256, p_group_norm_weight, p_group_norm_bias)
    sigmoid = torch.ops.aten.sigmoid.default(group_norm)
    mul = torch.ops.aten.mul.Tensor(group_norm, sigmoid)
    mul_1 = torch.ops.aten.mul.Tensor(mul, p_multiply_weight)
    sigmoid_1 = torch.ops.aten.sigmoid.default(mul_1)
    mul_2 = torch.ops.aten.mul.Tensor(mul_1, sigmoid_1)
    return (mul_2,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a GEMM, GroupNorm, Swish, Multiply, and Swish operations.
        """
        def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
            super(Model, self).__init__()
            self.gemm = nn.Linear(in_features, out_features)
            self.group_norm = nn.GroupNorm(num_groups, out_features)
            self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape)) 

        def forward(self, x):
            # (batch_size, in_features) -> (batch_size, out_features)
            x = self.gemm(x)
            # (batch_size, out_features) -> (batch_size, out_features)
            x = self.group_norm(x)
            # (batch_size, out_features) -> (batch_size, out_features)
            x = x * torch.sigmoid(x)
            # (batch_size, out_features) -> (batch_size, out_features)
            x = x * self.multiply_weight
            # (batch_size, out_features) -> (batch_size, out_features)
            x = x * torch.sigmoid(x)
            return x

    batch_size = 1024
    in_features = 8192
    out_features = 8192
    num_groups = 256
    multiply_weight_shape = (out_features,)

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, num_groups, multiply_weight_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)