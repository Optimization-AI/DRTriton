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
    argmax = torch.ops.aten.argmax.default(x, 1)
    return (argmax,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs Argmax over a specified dimension.
        """
        def __init__(self, dim: int):
            """
            Initializes the model with the dimension to perform argmax.

            Args:
                dim (int): The dimension to perform argmax over.
            """
            super(Model, self).__init__()
            self.dim = dim

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies argmax over the specified dimension to the input tensor.

            Args:
                x (torch.Tensor): Input tensor.

            Returns:
                torch.Tensor: Output tensor with argmax applied, with the specified dimension removed.
            """
            return torch.argmax(x, dim=self.dim)

    batch_size = 128
    dim1 = 4096
    dim2 = 4095

    def get_inputs():
        x = torch.rand(batch_size, dim1, dim2)
        return [x]

    def get_init_inputs():
        return [1]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)