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
    _param_map = {'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias', 'p_group_norm_weight': 'group_norm.weight', 'p_group_norm_bias': 'group_norm.bias'}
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
        'p_conv_weight'
        'p_conv_bias'
        'p_group_norm_weight'
        'p_group_norm_bias'
        'x'
    """
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    p_group_norm_weight = ph['p_group_norm_weight']
    p_group_norm_bias = ph['p_group_norm_bias']
    x = ph['x']
    conv3d = torch.ops.aten.conv3d.default(x, p_conv_weight, p_conv_bias)
    hardswish = torch.ops.aten.hardswish.default(conv3d)
    group_norm = torch.ops.aten.group_norm.default(hardswish, 4, p_group_norm_weight, p_group_norm_bias)
    mean = torch.ops.aten.mean.dim(group_norm, [2, 3, 4])
    return (mean,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        """
        Model that performs:
        1. Conv3D
        2. HardSwish activation
        3. GroupNorm  
        4. Mean pooling across spatial dimensions
        """
        def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
            super(Model, self).__init__()
            self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
            self.group_norm = nn.GroupNorm(num_groups, out_channels)

        def forward(self, x):
            x = self.conv(x)                             # (B, C, D, H, W)
            x = F.hardswish(x)                           # Nonlinear activation
            x = self.group_norm(x)                       # Normalization over channels
            x = torch.mean(x, dim=[2, 3, 4])             # Mean over spatial dims → (B, C)
            return x

    # === Test config ===
    batch_size = 1024
    in_channels = 3
    out_channels = 16
    depth, height, width = 16, 32, 32
    kernel_size = 4

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)