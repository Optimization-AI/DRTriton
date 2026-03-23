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
    matmul = torch.ops.aten.matmul.default(a, b)
    tril = torch.ops.aten.tril.default(matmul)
    return (tril,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a matrix multiplication (C = A * B) where A and B are lower triangular matrices. 
        """
        def __init__(self):
            super(Model, self).__init__()
    
        def forward(self, A, B):
            """
            Performs matrix multiplication of lower triangular matrices A and B.

            Args:
                A (torch.Tensor): Lower triangular matrix of shape (N, N).
                B (torch.Tensor): Lower triangular matrix of shape (N, N).

            Returns:
                torch.Tensor: The result of matrix multiplication C of shape (N, N).
            """
            return torch.tril(torch.matmul(A, B))

    M = 4096

    def get_inputs():
        A = torch.rand(M, M)
        B = torch.rand(M, M)
        A = torch.tril(A)
        B = torch.tril(B)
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