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
    _param_map = {'p_scale1': 'scale1', 'p_bias': 'bias', 'p_scale2': 'scale2', 'p_conv_transpose_weight': 'conv_transpose.weight', 'p_conv_transpose_bias': 'conv_transpose.bias'}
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
        'p_scale1'
        'p_bias'
        'p_scale2'
        'p_conv_transpose_weight'
        'p_conv_transpose_bias'
        'x'
    """
    p_scale1 = ph['p_scale1']
    p_bias = ph['p_bias']
    p_scale2 = ph['p_scale2']
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    x = ph['x']
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [2, 2, 2], [1, 1, 1])
    mul = torch.ops.aten.mul.Tensor(conv_transpose3d, p_scale1)
    avg_pool3d = torch.ops.aten.avg_pool3d.default(mul, [2, 2, 2], [2, 2, 2])
    add = torch.ops.aten.add.Tensor(avg_pool3d, p_bias)
    mul_1 = torch.ops.aten.mul.Tensor(add, p_scale2)
    return (mul_1,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a 3D transposed convolution, scaling, average pooling, bias addition, and scaling.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
            self.scale1 = nn.Parameter(torch.tensor(scale1))
            self.avg_pool = nn.AvgPool3d(kernel_size=2)
            self.bias = nn.Parameter(torch.randn(bias_shape))
            self.scale2 = nn.Parameter(torch.tensor(scale2))

        def forward(self, x):
            x = self.conv_transpose(x)
            x = x * self.scale1
            x = self.avg_pool(x)
            x = x + self.bias
            x = x * self.scale2
            return x

    batch_size = 128
    in_channels = 3
    out_channels = 16
    depth, height, width = 16, 32, 32
    kernel_size = 3
    stride = 2
    padding = 1
    scale1 = 0.5
    scale2 = 1.0
    bias_shape = (out_channels, 1, 1, 1)

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)