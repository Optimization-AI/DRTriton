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
    max_pool2d = torch.ops.aten.max_pool2d.default(x, [4, 4], [1, 1], [1, 1])
    return (max_pool2d,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs Max Pooling 2D.
        """
        def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
            """
            Initializes the Max Pooling 2D layer.

            Args:
                kernel_size (int): Size of the pooling window.
                stride (int): Stride of the pooling window.
                padding (int): Padding to be applied before pooling.
                dilation (int): Spacing between kernel elements.
            """
            super(Model, self).__init__()
            self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies Max Pooling 2D to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width).

            Returns:
                torch.Tensor: Output tensor after Max Pooling 2D, shape (batch_size, channels, pooled_height, pooled_width).
            """
            return self.maxpool(x)

    batch_size = 32
    channels = 64
    height = 512
    width = 512
    kernel_size = 4
    stride = 1
    padding = 1
    dilation = 1

    def get_inputs():
        x = torch.rand(batch_size, channels, height, width)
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