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
    _param_map = {'p_sum_weight': 'sum_weight', 'p_conv_transpose_weight': 'conv_transpose.weight', 'p_conv_transpose_bias': 'conv_transpose.bias', 'p_norm_weight': 'norm.weight', 'p_norm_bias': 'norm.bias'}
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
        'p_sum_weight'
        'p_conv_transpose_weight'
        'p_conv_transpose_bias'
        'p_norm_weight'
        'p_norm_bias'
        'x'
    """
    p_sum_weight = ph['p_sum_weight']
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    p_norm_weight = ph['p_norm_weight']
    p_norm_bias = ph['p_norm_bias']
    x = ph['x']
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [2, 2, 2], [1, 1, 1], [1, 1, 1])
    add = torch.ops.aten.add.Tensor(conv_transpose3d, p_sum_weight)
    layer_norm = torch.ops.aten.layer_norm.default(add, [64], p_norm_weight, p_norm_bias)
    avg_pool3d = torch.ops.aten.avg_pool3d.default(layer_norm, [2, 2, 2], [2, 2, 2])
    gelu = torch.ops.aten.gelu.default(avg_pool3d)
    return (gelu,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a 3D transposed convolution, followed by a sum, layer normalization, average pooling, and GELU activation.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
            self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
            self.norm = nn.LayerNorm(norm_shape)
            self.avg_pool = nn.AvgPool3d(kernel_size=pool_kernel_size)
            self.gelu = nn.GELU()

        def forward(self, x):
            x = self.conv_transpose(x)
            x = x + self.sum_weight
            x = self.norm(x)
            x = self.avg_pool(x)
            x = self.gelu(x)
            return x

    batch_size = 32
    in_channels = 32
    out_channels = 64
    depth, height, width = 16, 32, 32
    kernel_size = (3, 3, 3)
    stride = (2, 2, 2)
    padding = (1, 1, 1)
    output_padding = (1, 1, 1)
    sum_weight = 1.0
    norm_shape = (out_channels,)
    pool_kernel_size = (2, 2, 2)

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)