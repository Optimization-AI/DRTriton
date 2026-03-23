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
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(x, p_conv_transpose3d_weight)
    return (conv_transpose3d,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Performs a transposed 3D convolution operation with asymmetric input and kernel sizes.

        Args:
            in_channels (int): Number of channels in the input tensor.
            out_channels (int): Number of channels produced by the convolution.
            kernel_size (tuple): Tuple of 3 integers representing the kernel size in the form (depth, height, width).
            stride (tuple, optional): Tuple of 3 integers representing the stride in the form (depth, height, width). Defaults to (1, 1, 1).
            padding (tuple, optional): Tuple of 3 integers representing the padding in the form (depth, height, width). Defaults to (0, 0, 0).
            output_padding (tuple, optional): Tuple of 3 integers representing the output padding in the form (depth, height, width). Defaults to (0, 0, 0).
            groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
            bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
        """
        def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
            super(Model, self).__init__()
            self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Performs the transposed 3D convolution.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, depth_in, height_in, width_in).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_channels, depth_out, height_out, width_out).
            """
            return self.conv_transpose3d(x)

    # Test code
    batch_size = 16
    in_channels = 32
    out_channels = 16
    kernel_size = (3, 5, 7)  # Asymmetric kernel size
    depth_in = 16
    height_in = 32
    width_in = 64

    def get_inputs():
        x = torch.rand(batch_size, in_channels, depth_in, height_in, width_in)
        return [x]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)