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
    _param_map = {'p_conv_transpose_weight': 'conv_transpose.weight', 'p_conv_transpose_bias': 'conv_transpose.bias'}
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
        'p_conv_transpose_weight'
        'p_conv_transpose_bias'
        'c_lifted_tensor_0'
        'x'
    """
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    c_lifted_tensor_0 = ph['c_lifted_tensor_0']
    x = ph['x']
    conv_transpose2d = torch.ops.aten.conv_transpose2d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [2, 2])
    add = torch.ops.aten.add.Tensor(conv_transpose2d, 0.5)
    lift_fresh_copy = torch.ops.aten.lift_fresh_copy.default(c_lifted_tensor_0)
    detach_ = torch.ops.aten.detach_.default(lift_fresh_copy)
    min_1 = torch.ops.aten.min.other(add, detach_)
    gelu = torch.ops.aten.gelu.default(min_1)
    mul = torch.ops.aten.mul.Tensor(gelu, 2.0)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a transposed convolution, adds a value, takes the minimum, applies GELU, and multiplies by a value.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
            self.add_value = add_value
            self.multiply_value = multiply_value

        def forward(self, x):
            x = self.conv_transpose(x)
            x = x + self.add_value
            x = torch.min(x, torch.tensor(0.0, device=x.device))
            x = torch.nn.functional.gelu(x)
            x = x * self.multiply_value
            return x

    batch_size = 128
    in_channels = 64
    out_channels = 128
    height, width = 64, 64
    kernel_size = 4
    stride = 2
    add_value = 0.5
    multiply_value = 2.0

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, add_value, multiply_value]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)