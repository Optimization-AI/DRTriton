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
    _param_map = {'p_bias': 'bias', 'p_gemm_weight': 'gemm.weight', 'p_gemm_bias': 'gemm.bias', 'p_groupnorm_weight': 'groupnorm.weight', 'p_groupnorm_bias': 'groupnorm.bias'}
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
        'p_bias'
        'p_gemm_weight'
        'p_gemm_bias'
        'p_groupnorm_weight'
        'p_groupnorm_bias'
        'x'
    """
    p_bias = ph['p_bias']
    p_gemm_weight = ph['p_gemm_weight']
    p_gemm_bias = ph['p_gemm_bias']
    p_groupnorm_weight = ph['p_groupnorm_weight']
    p_groupnorm_bias = ph['p_groupnorm_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_gemm_weight, p_gemm_bias)
    add = torch.ops.aten.add.Tensor(linear, p_bias)
    hardtanh = torch.ops.aten.hardtanh.default(add, -1.0, 1.0)
    mish = torch.ops.aten.mish.default(hardtanh)
    group_norm = torch.ops.aten.group_norm.default(mish, 256, p_groupnorm_weight, p_groupnorm_bias)
    return (group_norm,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that performs a GEMM, BiasAdd, Hardtanh, Mish, and GroupNorm operations in sequence.
        """
        def __init__(self, in_features, out_features, bias_shape, num_groups):
            super(Model, self).__init__()
            self.gemm = nn.Linear(in_features, out_features)
            self.bias = nn.Parameter(torch.randn(bias_shape))
            self.hardtanh = nn.Hardtanh()
            self.mish = nn.Mish()
            self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features)

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_features).
            """
            x = self.gemm(x)
            x = x + self.bias
            x = self.hardtanh(x)
            x = self.mish(x)
            x = self.groupnorm(x)
            return x


    batch_size = 1024
    in_features = 8192
    out_features = 8192
    bias_shape = (out_features,)
    num_groups = 256

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, bias_shape, num_groups]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)