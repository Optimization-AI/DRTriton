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
    _param_map = {'p_sum_tensor': 'sum_tensor', 'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias'}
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
        'p_sum_tensor'
        'p_conv_weight'
        'p_conv_bias'
        'x'
    """
    p_sum_tensor = ph['p_sum_tensor']
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    x = ph['x']
    conv3d = torch.ops.aten.conv3d.default(x, p_conv_weight, p_conv_bias)
    leaky_relu = torch.ops.aten.leaky_relu.default(conv3d, 0.2)
    add = torch.ops.aten.add.Tensor(leaky_relu, p_sum_tensor)
    clamp = torch.ops.aten.clamp.default(add, -1.0, 1.0)
    gelu = torch.ops.aten.gelu.default(clamp)
    return (gelu,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a 3D convolution, applies LeakyReLU, sums with a tensor, clamps, and applies GELU activation.
        """
        def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
            super(Model, self).__init__()
            self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
            self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

        def forward(self, x):
            x = self.conv(x)
            x = torch.nn.functional.leaky_relu(x, negative_slope=0.2)
            x = x + self.sum_tensor
            x = torch.clamp(x, min=-1.0, max=1.0)
            x = torch.nn.functional.gelu(x)
            return x

    batch_size = 128
    in_channels = 8
    out_channels = 64
    depth, height, width = 16, 64, 64
    kernel_size = 3
    sum_tensor_shape = (out_channels, 1, 1, 1)

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, sum_tensor_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)