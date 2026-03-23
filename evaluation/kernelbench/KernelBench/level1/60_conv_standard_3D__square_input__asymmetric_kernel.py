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
    _param_map = {'p_conv3d_weight': 'conv3d.weight'}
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
        'p_conv3d_weight'
        'x'
    """
    p_conv3d_weight = ph['p_conv3d_weight']
    x = ph['x']
    conv3d = torch.ops.aten.conv3d.default(x, p_conv3d_weight)
    return (conv3d,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Performs a standard 3D convolution operation with a square input and an asymmetric kernel.

        Args:
            in_channels (int): Number of channels in the input tensor.
            out_channels (int): Number of channels produced by the convolution.
            kernel_size (tuple): Size of the convolution kernel (kernel_width, kernel_height, kernel_depth).
            stride (int, optional): Stride of the convolution. Defaults to 1.
            padding (int or tuple, optional): Padding applied to the input. Defaults to 0.
            dilation (int or tuple, optional): Spacing between kernel elements. Defaults to 1.
            groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
            bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
        """
        def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
            super(Model, self).__init__()
            self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Performs the 3D convolution.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, width, height, depth).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_channels, width_out, height_out, depth_out).
            """
            return self.conv3d(x)

    # Test code
    batch_size = 16
    in_channels = 3
    out_channels = 64
    kernel_size = (3, 5, 7)  # Asymmetric kernel
    width = 64
    height = 64
    depth = 64

    def get_inputs():
        x = torch.rand(batch_size, in_channels, width, height, depth)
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