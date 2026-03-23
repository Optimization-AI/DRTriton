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
        'x'
    """
    p_bias = ph['p_bias']
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv_weight, p_conv_bias)
    tanh = torch.ops.aten.tanh.default(conv2d)
    mul = torch.ops.aten.mul.Tensor(tanh, 2.0)
    add = torch.ops.aten.add.Tensor(mul, p_bias)
    max_pool2d = torch.ops.aten.max_pool2d.default(add, [4, 4], [4, 4])
    return (max_pool2d,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that performs a convolution, applies tanh, scaling, adds a bias term, and then max-pools.
        """
        def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
            super(Model, self).__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
            self.scaling_factor = scaling_factor
            self.bias = nn.Parameter(torch.randn(bias_shape))
            self.max_pool = nn.MaxPool2d(pool_kernel_size)

        def forward(self, x):
            # Convolution
            x = self.conv(x)
            # Tanh activation
            x = torch.tanh(x)
            # Scaling
            x = x * self.scaling_factor
            # Bias addition
            x = x + self.bias
            # Max-pooling
            x = self.max_pool(x)
            return x

    batch_size = 128
    in_channels = 8
    out_channels = 64
    height, width = 256, 256
    kernel_size = 3
    scaling_factor = 2.0
    bias_shape = (out_channels, 1, 1)
    pool_kernel_size = 4

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)