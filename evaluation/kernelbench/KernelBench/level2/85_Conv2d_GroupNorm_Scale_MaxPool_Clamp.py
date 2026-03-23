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
    _param_map = {'p_scale': 'scale', 'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias', 'p_group_norm_weight': 'group_norm.weight', 'p_group_norm_bias': 'group_norm.bias'}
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
        'p_scale'
        'p_conv_weight'
        'p_conv_bias'
        'p_group_norm_weight'
        'p_group_norm_bias'
        'x'
    """
    p_scale = ph['p_scale']
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    p_group_norm_weight = ph['p_group_norm_weight']
    p_group_norm_bias = ph['p_group_norm_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv_weight, p_conv_bias)
    group_norm = torch.ops.aten.group_norm.default(conv2d, 16, p_group_norm_weight, p_group_norm_bias)
    mul = torch.ops.aten.mul.Tensor(group_norm, p_scale)
    max_pool2d = torch.ops.aten.max_pool2d.default(mul, [4, 4], [4, 4])
    clamp = torch.ops.aten.clamp.default(max_pool2d, 0.0, 1.0)
    return (clamp,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs convolution, group normalization, scaling, max pooling, and clamping.
        """
        def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
            super(Model, self).__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
            self.group_norm = nn.GroupNorm(num_groups, out_channels)
            self.scale = nn.Parameter(torch.ones(scale_shape))
            self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size)
            self.clamp_min = clamp_min
            self.clamp_max = clamp_max

        def forward(self, x):
            """
            Args:
                x: Input tensor of shape (batch_size, in_channels, height, width).
            Returns:
                Output tensor of shape (batch_size, out_channels, height', width').
            """
            x = self.conv(x)
            x = self.group_norm(x)
            x = x * self.scale
            x = self.maxpool(x)
            x = torch.clamp(x, self.clamp_min, self.clamp_max)
            return x

    batch_size = 128
    in_channels = 8
    out_channels = 64
    height, width = 128, 128 
    kernel_size = 3
    num_groups = 16
    scale_shape = (out_channels, 1, 1)
    maxpool_kernel_size = 4
    clamp_min = 0.0
    clamp_max = 1.0

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)