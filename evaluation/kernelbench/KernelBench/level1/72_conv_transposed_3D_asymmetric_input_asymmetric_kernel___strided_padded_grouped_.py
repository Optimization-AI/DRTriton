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
    _param_map = {'p_conv_transpose3d_weight': 'conv_transpose3d.weight'}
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
        'p_conv_transpose3d_weight'
        'x'
    """
    p_conv_transpose3d_weight = ph['p_conv_transpose3d_weight']
    x = ph['x']
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(x, p_conv_transpose3d_weight, None, [2, 2, 2], [1, 2, 3], [1, 1, 1], 4)
    return (conv_transpose3d,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Performs a 3D transposed convolution operation with asymmetric input and kernel, and optional stride.

        Args:
            in_channels (int): Number of channels in the input tensor.
            out_channels (int): Number of channels produced by the convolution.
            kernel_size (tuple of ints): Size of the convolution kernel in the form (kernel_size_depth, kernel_size_height, kernel_size_width).
            stride (tuple of ints, optional): Stride of the convolution in the form (stride_depth, stride_height, stride_width). Defaults to (1, 1, 1).
            padding (tuple of ints, optional): Padding applied to the input in the form (padding_depth, padding_height, padding_width). Defaults to (0, 0, 0).
            output_padding (tuple of ints, optional): Additional size added to one side of the output shape. Defaults to (0, 0, 0).
            groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
            bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
        """
        def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
            super(Model, self).__init__()
            self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Performs the 3D transposed convolution.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, depth, height, width).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_channels, depth_out, height_out, width_out).
            """
            return self.conv_transpose3d(x)

    # Test code
    batch_size = 8
    in_channels = 32
    out_channels = 32
    kernel_size = (3, 5, 7)
    depth = 12
    height = 24
    width = 48
    stride = (2, 2, 2)
    padding = (1, 2, 3)
    output_padding = (1, 1, 1)
    groups = 4

    def get_inputs():
        x = torch.rand(batch_size, in_channels, depth, height, width)
        return [x]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, output_padding, groups]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)