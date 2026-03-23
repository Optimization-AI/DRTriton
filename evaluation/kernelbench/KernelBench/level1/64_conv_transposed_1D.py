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
    _param_map = {'p_conv1d_transpose_weight': 'conv1d_transpose.weight'}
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
        'p_conv1d_transpose_weight'
        'x'
    """
    p_conv1d_transpose_weight = ph['p_conv1d_transpose_weight']
    x = ph['x']
    conv_transpose1d = torch.ops.aten.conv_transpose1d.default(x, p_conv1d_transpose_weight)
    return (conv_transpose1d,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Performs a transposed 1D convolution operation.

        Args:
            in_channels (int): Number of channels in the input tensor.
            out_channels (int): Number of channels produced by the convolution.
            kernel_size (int): Size of the convolution kernel.
            stride (int, optional): Stride of the convolution. Defaults to 1.
            padding (int, optional): Padding applied to the input. Defaults to 0.
            output_padding (int, optional): Additional size added to one side of the output shape. Defaults to 0.
            groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
            bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
        """
        def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
            super(Model, self).__init__()
            self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Performs the transposed 1D convolution.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, length).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_channels, length_out).
            """
            return self.conv1d_transpose(x)

    # Test code
    batch_size = 64
    in_channels = 128
    out_channels = 128
    kernel_size = 3
    # much larger signal length for heavier workload
    length = 65536

    def get_inputs():
        x = torch.rand(batch_size, in_channels, length)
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