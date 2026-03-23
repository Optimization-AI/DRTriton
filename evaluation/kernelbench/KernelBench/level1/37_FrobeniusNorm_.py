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
    linalg_vector_norm = torch.ops.aten.linalg_vector_norm.default(x)
    div = torch.ops.aten.div.Tensor(x, linalg_vector_norm)
    return (div,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs Frobenius norm normalization.
        """
        def __init__(self):
            """
            Initializes the Frobenius norm normalization layer.
            """
            super(Model, self).__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies Frobenius norm normalization to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of arbitrary shape.

            Returns:
                torch.Tensor: Output tensor with Frobenius norm normalization applied, same shape as input.
            """
            norm = torch.norm(x, p='fro')
            return x / norm

    batch_size = 112
    features = 64
    dim1 = 512
    dim2 = 512

    def get_inputs():
        x = torch.rand(batch_size, features, dim1, dim2)
        return [x]

    def get_init_inputs():
        return []

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)