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
    triu = torch.ops.aten.triu.default(matmul)
    return (triu,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs matrix multiplication (C = A * B) for upper triangular matrices.
        """
        def __init__(self):
            super(Model, self).__init__()
    
        def forward(self, A, B):
            """
            Performs matrix multiplication for upper triangular matrices.

            Args:
                A (torch.Tensor): Upper triangular matrix of shape (N, N).
                B (torch.Tensor): Upper triangular matrix of shape (N, N).

            Returns:
                torch.Tensor: The product of A and B, also an upper triangular matrix of shape (N, N).
            """
            return torch.triu(torch.matmul(A, B))

    N = 4096

    def get_inputs():
        """
        Generates upper triangular matrices for testing.

        Returns:
            list: A list containing two upper triangular matrices of shape (N, N).
        """
        A = torch.triu(torch.rand(N, N))
        B = torch.triu(torch.rand(N, N))
        return [A, B]

    def get_init_inputs():
        """
        No specific initialization inputs are needed for this model.

        Returns:
            list: An empty list.
        """
        return []

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)