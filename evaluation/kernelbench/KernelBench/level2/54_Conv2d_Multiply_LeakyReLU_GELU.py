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
    _param_map = {'p_multiplier': 'multiplier', 'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias'}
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
        'p_multiplier'
        'p_conv_weight'
        'p_conv_bias'
        'x'
    """
    p_multiplier = ph['p_multiplier']
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv_weight, p_conv_bias)
    mul = torch.ops.aten.mul.Tensor(conv2d, p_multiplier)
    leaky_relu = torch.ops.aten.leaky_relu.default(mul)
    gelu = torch.ops.aten.gelu.default(leaky_relu)
    return (gelu,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a convolution, multiplies by a learnable scalar, applies LeakyReLU, and then GELU.
        """
        def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
            super(Model, self).__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
            self.multiplier = nn.Parameter(torch.randn(multiplier_shape)) 
            self.leaky_relu = nn.LeakyReLU()

        def forward(self, x):
            x = self.conv(x)
            x = x * self.multiplier
            x = self.leaky_relu(x)
            x = torch.nn.functional.gelu(x)
            return x

    batch_size = 64
    in_channels = 64
    out_channels = 64
    height, width = 256, 256
    kernel_size = 3
    multiplier_shape = (out_channels, 1, 1)

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, multiplier_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)