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
    _param_map = {'p_bias': 'bias', 'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {}
    _buffers = dict(model.named_buffers())
    for ph_name, target in _buffer_map.items():
        ph[ph_name] = _buffers[target]

    ph['c_lifted_tensor_0'] = torch.tensor(0.5, dtype=torch.float32)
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
        'p_conv_weight'
        'p_conv_bias'
        'c_lifted_tensor_0'
        'x'
    """
    p_bias = ph['p_bias']
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    c_lifted_tensor_0 = ph['c_lifted_tensor_0']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv_weight, p_conv_bias)
    lift_fresh_copy = torch.ops.aten.lift_fresh_copy.default(c_lifted_tensor_0)
    detach_ = torch.ops.aten.detach_.default(lift_fresh_copy)
    min_1 = torch.ops.aten.min.other(conv2d, detach_)
    add = torch.ops.aten.add.Tensor(min_1, p_bias)
    mul = torch.ops.aten.mul.Tensor(add, 2.0)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a convolution, takes the minimum with a constant, adds a bias term, and multiplies by a scaling factor.
        """
        def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
            super(Model, self).__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
            self.constant_value = constant_value
            self.bias = nn.Parameter(torch.randn(bias_shape))
            self.scaling_factor = scaling_factor

        def forward(self, x):
            x = self.conv(x)
            x = torch.min(x, torch.tensor(self.constant_value))
            x = x + self.bias
            x = x * self.scaling_factor
            return x

    batch_size = 128
    in_channels = 64
    out_channels = 128
    height = width = 128
    kernel_size = 3
    constant_value = 0.5
    bias_shape = (out_channels, 1, 1)
    scaling_factor = 2.0

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)