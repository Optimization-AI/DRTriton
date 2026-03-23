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
    _param_map = {'p_bias': 'bias', 'p_scale': 'scale', 'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias', 'p_group_norm_weight': 'group_norm.weight', 'p_group_norm_bias': 'group_norm.bias'}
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
        'p_scale'
        'p_conv_weight'
        'p_conv_bias'
        'p_group_norm_weight'
        'p_group_norm_bias'
        'x'
    """
    p_bias = ph['p_bias']
    p_scale = ph['p_scale']
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    p_group_norm_weight = ph['p_group_norm_weight']
    p_group_norm_bias = ph['p_group_norm_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv_weight, p_conv_bias)
    add = torch.ops.aten.add.Tensor(conv2d, p_bias)
    mul = torch.ops.aten.mul.Tensor(add, p_scale)
    sigmoid = torch.ops.aten.sigmoid.default(mul)
    group_norm = torch.ops.aten.group_norm.default(sigmoid, 8, p_group_norm_weight, p_group_norm_bias)
    return (group_norm,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a convolution, adds a bias term, scales, applies sigmoid, and performs group normalization.
        """
        def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
            super(Model, self).__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
            self.bias = nn.Parameter(torch.randn(bias_shape)) 
            self.scale = nn.Parameter(torch.randn(scale_shape))
            self.group_norm = nn.GroupNorm(num_groups, out_channels)

        def forward(self, x):
            x = self.conv(x)
            x = x + self.bias
            x = x * self.scale
            x = torch.sigmoid(x)
            x = self.group_norm(x)
            return x

    batch_size = 128
    in_channels = 8
    out_channels = 32
    height = width = 256
    kernel_size = 3
    num_groups = 8
    bias_shape = (out_channels, 1, 1)
    scale_shape = (out_channels, 1, 1)

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)