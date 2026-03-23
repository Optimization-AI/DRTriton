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
    avg_pool1d = torch.ops.aten.avg_pool1d.default(x, [8], [1], [4])
    return (avg_pool1d,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs 1D Average Pooling.
        """
        def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
            """
            Initializes the 1D Average Pooling layer.

            Args:
                kernel_size (int): Size of the pooling window.
                stride (int, optional): Stride of the pooling operation. Defaults to 1.
                padding (int, optional): Padding applied to the input tensor. Defaults to 0.
            """
            super(Model, self).__init__()
            self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=padding)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies 1D Average Pooling to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, input_length).

            Returns:
                torch.Tensor: Output tensor with 1D Average Pooling applied, shape (batch_size, in_channels, output_length).
            """
            return self.avg_pool(x)

    batch_size = 64
    in_channels = 128
    input_length = 65536
    kernel_size = 8
    stride = 1
    padding = 4

    def get_inputs():
        x = torch.rand(batch_size, in_channels, input_length)
        return [x]

    def get_init_inputs():
        return [kernel_size, stride, padding]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)