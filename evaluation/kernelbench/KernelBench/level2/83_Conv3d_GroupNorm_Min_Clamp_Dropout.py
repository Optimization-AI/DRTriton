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
    _param_map = {'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias', 'p_norm_weight': 'norm.weight', 'p_norm_bias': 'norm.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {}
    _buffers = dict(model.named_buffers())
    for ph_name, target in _buffer_map.items():
        ph[ph_name] = _buffers[target]

    ph['c_lifted_tensor_0'] = torch.tensor(0.0, dtype=torch.float32)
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
        'p_conv_weight'
        'p_conv_bias'
        'p_norm_weight'
        'p_norm_bias'
        'c_lifted_tensor_0'
        'x'
    """
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    p_norm_weight = ph['p_norm_weight']
    p_norm_bias = ph['p_norm_bias']
    c_lifted_tensor_0 = ph['c_lifted_tensor_0']
    x = ph['x']
    conv3d = torch.ops.aten.conv3d.default(x, p_conv_weight, p_conv_bias)
    group_norm = torch.ops.aten.group_norm.default(conv3d, 8, p_norm_weight, p_norm_bias)
    lift_fresh_copy = torch.ops.aten.lift_fresh_copy.default(c_lifted_tensor_0)
    detach_ = torch.ops.aten.detach_.default(lift_fresh_copy)
    min_1 = torch.ops.aten.min.other(group_norm, detach_)
    clamp = torch.ops.aten.clamp.default(min_1, 0.0, 1.0)
    dropout = torch.ops.aten.dropout.default(clamp, 0.2, True)
    return (dropout,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a 3D convolution, applies Group Normalization, minimum, clamp, and dropout.
        """
        def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
            super(Model, self).__init__()
            self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
            self.norm = nn.GroupNorm(groups, out_channels)
            self.dropout = nn.Dropout(dropout_p)

        def forward(self, x):
            x = self.conv(x)
            x = self.norm(x)
            x = torch.min(x, torch.tensor(min_value, device=x.device))
            x = torch.clamp(x, min=min_value, max=max_value)
            x = self.dropout(x)
            return x

    batch_size = 128
    in_channels = 3
    out_channels = 16
    depth, height, width = 16, 64, 64
    kernel_size = 3
    groups = 8
    min_value = 0.0
    max_value = 1.0
    dropout_p = 0.2

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)