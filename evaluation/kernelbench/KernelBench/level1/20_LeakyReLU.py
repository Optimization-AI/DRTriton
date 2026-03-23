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
    leaky_relu = torch.ops.aten.leaky_relu.default(x)
    return (leaky_relu,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a LeakyReLU activation.
        """
        def __init__(self, negative_slope: float = 0.01):
            """
            Initializes the LeakyReLU module.

            Args:
                negative_slope (float, optional): The negative slope of the activation function. Defaults to 0.01.
            """
            super(Model, self).__init__()
            self.negative_slope = negative_slope
    
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies LeakyReLU activation to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of any shape.

            Returns:
                torch.Tensor: Output tensor with LeakyReLU applied, same shape as input.
            """
            return torch.nn.functional.leaky_relu(x, negative_slope=self.negative_slope)

    batch_size = 4096
    dim = 393216

    def get_inputs():
        x = torch.rand(batch_size, dim)
        return [x]

    def get_init_inputs():
        return []  # No special initialization inputs needed

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)