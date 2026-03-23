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
    max_pool1d = torch.ops.aten.max_pool1d.default(x, [8], [1], [4], [3])
    return (max_pool1d,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs Max Pooling 1D.
        """
        def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
            """
            Initializes the Max Pooling 1D layer.

            Args:
                kernel_size (int): Size of the window to take a max over.
                stride (int, optional): Stride of the window. Defaults to None (same as kernel_size).
                padding (int, optional): Implicit zero padding to be added on both sides. Defaults to 0.
                dilation (int, optional): Spacing between kernel elements. Defaults to 1.
                return_indices (bool, optional): Whether to return the indices of the maximum values. Defaults to False.
            """
            super(Model, self).__init__()
            self.maxpool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, return_indices=return_indices)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies Max Pooling 1D to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, num_features, sequence_length).

            Returns:
                torch.Tensor: Output tensor with Max Pooling 1D applied, shape (batch_size, num_features, output_sequence_length).
            """
            return self.maxpool(x)

    batch_size = 64
    features = 192
    sequence_length = 65536

    kernel_size = 8
    stride      = 1
    padding     = 4
    dilation    = 3            

    return_indices = False

    def get_inputs():
        x = torch.rand(batch_size, features, sequence_length)
        return [x]

    def get_init_inputs():
        return [kernel_size, stride, padding, dilation, return_indices]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)