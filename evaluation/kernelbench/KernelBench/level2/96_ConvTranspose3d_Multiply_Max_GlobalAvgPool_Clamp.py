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
        'x'
    """
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    x = ph['x']
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [2, 2, 2], [1, 1, 1])
    mul = torch.ops.aten.mul.Tensor(conv_transpose3d, 0.5)
    max_pool3d = torch.ops.aten.max_pool3d.default(mul, [2, 2, 2], [2, 2, 2])
    adaptive_avg_pool3d = torch.ops.aten.adaptive_avg_pool3d.default(max_pool3d, [1, 1, 1])
    clamp = torch.ops.aten.clamp.default(adaptive_avg_pool3d, 0, 1)
    return (clamp,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a transposed 3D convolution, multiplies by a scalar, applies max pooling, 
        global average pooling, and clamps the output.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
            self.scale = scale
            self.maxpool = nn.MaxPool3d(kernel_size=maxpool_kernel_size)
            self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
            self.clamp_min = 0
            self.clamp_max = 1

        def forward(self, x):
            x = self.conv_transpose(x)
            x = x * self.scale
            x = self.maxpool(x)
            x = self.global_avg_pool(x)
            x = torch.clamp(x, min=self.clamp_min, max=self.clamp_max)
            return x

    batch_size = 128
    in_channels = 3
    out_channels = 16
    depth, height, width = 16, 32, 32
    kernel_size = 3
    stride = 2
    padding = 1
    scale = 0.5
    maxpool_kernel_size = 2

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)