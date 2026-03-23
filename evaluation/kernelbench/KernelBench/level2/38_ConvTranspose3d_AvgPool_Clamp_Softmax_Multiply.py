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
    _param_map = {'p_scale': 'scale', 'p_conv_transpose_weight': 'conv_transpose.weight', 'p_conv_transpose_bias': 'conv_transpose.bias'}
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
        'p_conv_transpose_weight'
        'p_conv_transpose_bias'
        'x'
    """
    p_scale = ph['p_scale']
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    x = ph['x']
    avg_pool3d = torch.ops.aten.avg_pool3d.default(x, [2, 2, 2], [2, 2, 2])
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(avg_pool3d, p_conv_transpose_weight, p_conv_transpose_bias, [2, 2, 2], [1, 1, 1], [1, 1, 1])
    clamp = torch.ops.aten.clamp.default(conv_transpose3d, 0.0, 1.0)
    view = torch.ops.aten.view.default(clamp, [32, 64, -1])
    softmax = torch.ops.aten.softmax.int(view, 2)
    view_1 = torch.ops.aten.view.default(softmax, [32, 64, 32, 64, 64])
    mul = torch.ops.aten.mul.Tensor(view_1, p_scale)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs average pooling, 3D transposed convolution, clamping,
        spatial softmax, and multiplication by a learnable scale.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
            super(Model, self).__init__()
            self.avg_pool = nn.AvgPool3d(pool_kernel_size)
            self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
            self.clamp_min = clamp_min
            self.clamp_max = clamp_max
            self.scale = nn.Parameter(torch.ones(1, out_channels, 1, 1, 1))

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, depth, height, width).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_channels, depth, height, width).
            """
            x = self.avg_pool(x)
            x = self.conv_transpose(x)
            x = torch.clamp(x, self.clamp_min, self.clamp_max)
            b, c, d, h, w = x.shape
            x = x.view(b, c, -1)                     # flatten spatial dims
            x = torch.softmax(x, dim=2)
            x = x.view(b, c, d, h, w)
            x = x * self.scale
            return x

    batch_size = 32
    in_channels = 32
    out_channels = 64
    depth, height, width = 32, 64, 64
    kernel_size = 3
    stride = 2
    padding = 1
    output_padding = 1
    pool_kernel_size = 2
    clamp_min = 0.0
    clamp_max = 1.0

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max]


    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)