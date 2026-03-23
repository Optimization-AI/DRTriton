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
    linalg_vector_norm = torch.ops.aten.linalg_vector_norm.default(x, 2, [1], True)
    div = torch.ops.aten.div.Tensor(x, linalg_vector_norm)
    return (div,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs L2 normalization.
        """
        def __init__(self):
            """
            Initializes the L2Norm layer.

            Args:
                dim (int): Dimension along which to normalize.
            """
            super(Model, self).__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies L2 normalization to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of shape (*, dim, *).

            Returns:
                torch.Tensor: Output tensor with L2 normalization applied, same shape as input.
            """
            return x / torch.norm(x, p=2, dim=1, keepdim=True)

    batch_size = 32768
    # choose dim so total <2^31
    dim = 65535

    def get_inputs():
        x = torch.rand(batch_size, dim)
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