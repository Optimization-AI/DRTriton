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
    argmin = torch.ops.aten.argmin.default(x, 1)
    return (argmin,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that finds the index of the minimum value along a specified dimension.
        """
        def __init__(self, dim: int):
            """
            Initializes the model with the dimension to perform argmin on.

            Args:
                dim (int): Dimension along which to find the minimum value.
            """
            super(Model, self).__init__()
            self.dim = dim

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Finds the index of the minimum value along the specified dimension.

            Args:
                x (torch.Tensor): Input tensor.

            Returns:
                torch.Tensor: Tensor containing the indices of the minimum values along the specified dimension.
            """
            return torch.argmin(x, dim=self.dim)

    batch_size = 128
    dim1 = 4096
    dim2 = 4095
    dim = 1

    def get_inputs():
        x = torch.rand(batch_size, dim1, dim2)
        return [x]

    def get_init_inputs():
        return [dim]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)