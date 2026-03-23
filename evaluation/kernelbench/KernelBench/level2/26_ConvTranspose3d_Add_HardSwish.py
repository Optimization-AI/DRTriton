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
    _param_map = {'p_bias': 'bias', 'p_conv_transpose_weight': 'conv_transpose.weight', 'p_conv_transpose_bias': 'conv_transpose.bias'}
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
    ph['add_input'] = inputs[1]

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
        'p_conv_transpose_weight'
        'p_conv_transpose_bias'
        'x'
        'add_input'
    """
    p_bias = ph['p_bias']
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    x = ph['x']
    add_input = ph['add_input']
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [2, 2, 2], [1, 1, 1], [1, 1, 1])
    add = torch.ops.aten.add.Tensor(conv_transpose3d, add_input)
    hardswish = torch.ops.aten.hardswish.default(add)
    mul = torch.ops.aten.mul.Tensor(add, hardswish)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a 3D transposed convolution, adds an input tensor, and applies HardSwish activation.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
            self.bias = nn.Parameter(torch.randn(bias_shape))

        def forward(self, x, add_input):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
                add_input (torch.Tensor): Input tensor to be added after transposed convolution, of shape (batch_size, out_channels, D, H, W).
            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_channels, D, H, W) after HardSwish activation.
            """
            x = self.conv_transpose(x)
            x = x + add_input
            x = x * torch.nn.functional.hardswish(x)
            return x


    batch_size = 128
    in_channels = 32
    out_channels = 64
    D, H, W = 16, 16, 16
    kernel_size = 3
    stride = 2
    padding = 1
    output_padding = 1
    bias_shape = (out_channels, 1, 1, 1, 1)

    def get_inputs():
        return [torch.rand(batch_size, in_channels, D, H, W), torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)