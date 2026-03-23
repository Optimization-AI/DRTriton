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
    _param_map = {'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias'}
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
        'x'
    """
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv_weight, p_conv_bias)
    sub = torch.ops.aten.sub.Tensor(conv2d, 0.5)
    hardswish = torch.ops.aten.hardswish.default(sub)
    max_pool2d = torch.ops.aten.max_pool2d.default(hardswish, [2, 2], [2, 2])
    mish = torch.ops.aten.mish.default(max_pool2d)
    return (mish,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a convolution, subtracts a value, applies HardSwish, MaxPool, and Mish activation functions.
        """
        def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
            super(Model, self).__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
            self.subtract_value = subtract_value
            self.pool = nn.MaxPool2d(pool_kernel_size)

        def forward(self, x):
            x = self.conv(x)
            x = x - self.subtract_value
            x = torch.nn.functional.hardswish(x)
            x = self.pool(x)
            x = torch.nn.functional.mish(x)
            return x

    batch_size = 128
    in_channels = 64
    out_channels = 128
    height = width = 128
    kernel_size = 3
    subtract_value = 0.5
    pool_kernel_size = 2

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)