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
    _param_map = {'p_gemm_weight': 'gemm.weight', 'p_gemm_bias': 'gemm.bias', 'p_group_norm_weight': 'group_norm.weight', 'p_group_norm_bias': 'group_norm.bias'}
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
        'p_gemm_weight'
        'p_gemm_bias'
        'p_group_norm_weight'
        'p_group_norm_bias'
        'x'
    """
    p_gemm_weight = ph['p_gemm_weight']
    p_gemm_bias = ph['p_gemm_bias']
    p_group_norm_weight = ph['p_group_norm_weight']
    p_group_norm_bias = ph['p_group_norm_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_gemm_weight, p_gemm_bias)
    group_norm = torch.ops.aten.group_norm.default(linear, 16, p_group_norm_weight, p_group_norm_bias)
    hardtanh = torch.ops.aten.hardtanh.default(group_norm, -2.0, 2.0)
    return (hardtanh,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a GEMM, applies Group Normalization, and then HardTanh.
        """
        def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
            super(Model, self).__init__()
            self.gemm = nn.Linear(in_features, out_features)
            self.group_norm = nn.GroupNorm(num_groups, out_features)
            self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_features).
            """
            x = self.gemm(x)
            x = self.group_norm(x)
            x = self.hardtanh(x)
            return x

    batch_size = 1024
    in_features = 8192
    out_features = 8192
    num_groups = 16
    hardtanh_min = -2.0
    hardtanh_max = 2.0

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, num_groups, hardtanh_min, hardtanh_max]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)