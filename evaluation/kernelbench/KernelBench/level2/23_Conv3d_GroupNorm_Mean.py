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
    group_norm = torch.ops.aten.group_norm.default(conv3d, 8, p_group_norm_weight, p_group_norm_bias)
    mean = torch.ops.aten.mean.dim(group_norm, [1, 2, 3, 4])
    return (mean,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a 3D convolution, applies Group Normalization, computes the mean
        """
        def __init__(self, in_channels, out_channels, kernel_size, num_groups):
            super(Model, self).__init__()
            self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
            self.group_norm = nn.GroupNorm(num_groups, out_channels)

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            Returns:
                torch.Tensor: Output tensor of shape (batch_size, 1).
            """
            x = self.conv(x)
            x = self.group_norm(x)
            x = x.mean(dim=[1, 2, 3, 4]) # Compute mean across all dimensions except batch
            return x

    batch_size = 128
    in_channels = 3
    out_channels = 24
    D, H, W = 24, 32, 32
    kernel_size = 3
    num_groups = 8

    def get_inputs():
        return [torch.rand(batch_size, in_channels, D, H, W)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, num_groups]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)