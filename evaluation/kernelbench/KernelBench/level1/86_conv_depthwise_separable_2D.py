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
    _param_map = {'p_depthwise_weight': 'depthwise.weight', 'p_pointwise_weight': 'pointwise.weight'}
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
        'p_depthwise_weight'
        'p_pointwise_weight'
        'x'
    """
    p_depthwise_weight = ph['p_depthwise_weight']
    p_pointwise_weight = ph['p_pointwise_weight']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_depthwise_weight, None, [1, 1], [1, 1], [1, 1], 64)
    conv2d_1 = torch.ops.aten.conv2d.default(conv2d, p_pointwise_weight)
    return (conv2d_1,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Performs a depthwise-separable 2D convolution operation.

        Args:
            in_channels (int): Number of channels in the input tensor.
            out_channels (int): Number of channels produced by the convolution.
            kernel_size (int): Size of the convolution kernel.
            stride (int, optional): Stride of the convolution. Defaults to 1.
            padding (int, optional): Padding applied to the input. Defaults to 0.
            dilation (int, optional): Spacing between kernel elements. Defaults to 1.
            bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
        """
        def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
            super(Model, self).__init__()
            self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
            self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Performs the depthwise-separable 2D convolution.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, height, width).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_channels, height_out, width_out).
            """
            x = self.depthwise(x)
            x = self.pointwise(x)
            return x

    # Test code
    batch_size = 16
    in_channels = 64
    out_channels = 128
    kernel_size = 3
    width = 512
    height = 512
    stride = 1
    padding = 1
    dilation = 1

    def get_inputs():
        x = torch.rand(batch_size, in_channels, height, width)
        return [x]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, dilation]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)