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
    _param_map = {'p_gemm_weight': 'gemm.weight', 'p_gemm_bias': 'gemm.bias'}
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
        'x'
    """
    p_gemm_weight = ph['p_gemm_weight']
    p_gemm_bias = ph['p_gemm_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_gemm_weight, p_gemm_bias)
    mul = torch.ops.aten.mul.Tensor(linear, 0.5)
    hardtanh = torch.ops.aten.hardtanh.default(mul, -2, 2)
    gelu = torch.ops.aten.gelu.default(hardtanh)
    return (gelu,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a GEMM, scaling, hardtanh, and GELU activation.
        """
        def __init__(self, in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max):
            super(Model, self).__init__()
            self.gemm = nn.Linear(in_features, out_features)
            self.scaling_factor = scaling_factor
            self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)
            self.gelu = nn.GELU()

        def forward(self, x):
            x = self.gemm(x)
            x = x * self.scaling_factor
            x = self.hardtanh(x)
            x = self.gelu(x)
            return x

    batch_size = 2048
    in_features = 8192
    out_features = 8192
    scaling_factor = 0.5
    hardtanh_min = -2
    hardtanh_max = 2

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)