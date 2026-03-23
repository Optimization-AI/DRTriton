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
    numpy_t = torch.ops.aten.numpy_T.default(a)
    numpy_t_1 = torch.ops.aten.numpy_T.default(b)
    matmul = torch.ops.aten.matmul.default(numpy_t, numpy_t_1)
    return (matmul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a single matrix multiplication (C = A * B)
        """
        def __init__(self):
            super(Model, self).__init__()
    
        def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            """
            Performs matrix multiplication.

            Args:
                A: Input tensor of shape (M, K).
                B: Input tensor of shape (K, N).

            Returns:
                Output tensor of shape (M, N).
            """
            return torch.matmul(A.T, B.T)

    M = 1024 * 2
    K = 4096 * 2
    N = 2048 * 2

    def get_inputs():
        A = torch.rand(K, M)
        B = torch.rand(N, K)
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