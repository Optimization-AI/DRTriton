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
    ph['b'] = inputs[1]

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
        'b'
    """
    a = ph['a']
    b = ph['b']
    diag = torch.ops.aten.diag.default(a)
    matmul = torch.ops.aten.matmul.default(diag, b)
    return (matmul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a matrix multiplication of a diagonal matrix with another matrix.
        C = diag(A) * B
        """
        def __init__(self):
            super(Model, self).__init__()
    
        def forward(self, A, B):
            """
            Performs the matrix multiplication.

            Args:
                A (torch.Tensor): A 1D tensor representing the diagonal of the diagonal matrix. Shape: (N,).
                B (torch.Tensor): A 2D tensor representing the second matrix. Shape: (N, M).

            Returns:
                torch.Tensor: The result of the matrix multiplication. Shape: (N, M).
            """
            return torch.diag(A) @ B

    M = 4096
    N = 4096

    def get_inputs():
        A = torch.rand(N)
        B = torch.rand(N, M)
        return [A, B]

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