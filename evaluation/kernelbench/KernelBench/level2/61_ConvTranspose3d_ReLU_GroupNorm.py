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
    _param_map = {'p_conv_transpose_weight': 'conv_transpose.weight', 'p_group_norm_weight': 'group_norm.weight', 'p_group_norm_bias': 'group_norm.bias'}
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
        'p_conv_transpose_weight'
        'p_group_norm_weight'
        'p_group_norm_bias'
        'x'
    """
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_group_norm_weight = ph['p_group_norm_weight']
    p_group_norm_bias = ph['p_group_norm_bias']
    x = ph['x']
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(x, p_conv_transpose_weight)
    relu = torch.ops.aten.relu.default(conv_transpose3d)
    group_norm = torch.ops.aten.group_norm.default(relu, 8, p_group_norm_weight, p_group_norm_bias)
    return (group_norm,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a transposed 3D convolution, applies ReLU, and then applies group normalization.
        """
        def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
            self.relu = nn.ReLU()
            self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_channels, D, H, W).
            """
            x = self.conv_transpose(x)
            x = self.relu(x)
            x = self.group_norm(x)
            return x

    batch_size = 16
    in_channels = 64
    out_channels = 128
    D, H, W = 32, 32, 32
    kernel_size = 3
    groups = 8
    bias = False

    def get_inputs():
        return [torch.rand(batch_size, in_channels, D, H, W)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, groups, bias]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)