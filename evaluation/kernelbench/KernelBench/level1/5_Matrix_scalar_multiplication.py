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
    ph['a'] = inputs[0]
    ph['s'] = inputs[1]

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
        'a'
        's'
    """
    a = ph['a']
    s = ph['s']
    mul = torch.ops.aten.mul.Tensor(a, 3.14)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a matrix-scalar multiplication (C = A * s)
        """
        def __init__(self):
            super(Model, self).__init__()
    
        def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
            """
            Performs matrix-scalar multiplication.

            Args:
                A: Input matrix of shape (M, N)
                s: Scalar value

            Returns:
                C: Resulting matrix of shape (M, N)
            """
            return A * s

    M = 16384 * 4
    N = 4096 * 4

    def get_inputs():
        A = torch.rand(M, N)
        s = 3.14
        return [A, s]

    def get_init_inputs():
        return []  # No special initialization inputs needed

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)