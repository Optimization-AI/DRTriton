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
    _param_map = {}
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
        'x'
    """
    x = ph['x']
    max_pool3d = torch.ops.aten.max_pool3d.default(x, [3, 3, 3], [2, 2, 2], [1, 1, 1], [3, 3, 3])
    return (max_pool3d,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs Max Pooling 3D.
        """
        def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
            """
            Initializes the Max Pooling 3D layer.

            Args:
                kernel_size (int): Size of the kernel for the max pooling operation.
                stride (int, optional): Stride of the pooling operation. Defaults to None, which means stride is equal to kernel_size.
                padding (int, optional): Padding applied to the input tensor. Defaults to 0.
                dilation (int, optional): Spacing between kernel elements. Defaults to 1.
                return_indices (bool, optional): Whether to return indices of the maximum values. Defaults to False.
                ceil_mode (bool, optional): When True, the output size is ceil(input_size / stride) instead of floor. Defaults to False.
            """
            super(Model, self).__init__()
            self.maxpool = nn.MaxPool3d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, return_indices=return_indices, ceil_mode=ceil_mode)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies Max Pooling 3D to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, channels, dim1, dim2, dim3).

            Returns:
                torch.Tensor: Output tensor with Max Pooling 3D applied.
            """
            return self.maxpool(x)

    batch_size = 16
    channels = 32
    dim1 = 128
    dim2 = 128
    dim3 = 128
    kernel_size = 3
    stride = 2
    padding = 1
    dilation = 3

    def get_inputs():
        x = torch.rand(batch_size, channels, dim1, dim2, dim3)
        return [x]

    def get_init_inputs():
        return [kernel_size, stride, padding, dilation]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)