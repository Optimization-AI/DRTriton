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
    return (matmul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Performs 3D tensor-matrix multiplication.
        """
        def __init__(self):
            super(Model, self).__init__()
    
        def forward(self, A, B):
            """
            Performs 3D tensor-matrix multiplication.

            Args:
                A (torch.Tensor): Input 3D tensor of shape (N, M, K).
                B (torch.Tensor): Input matrix of shape (K, L).

            Returns:
                torch.Tensor: Output tensor of shape (N, M, L), resulting from the multiplication of A and B along the last dimension of A.
            """
            return torch.matmul(A, B)

    N = 16
    M = 1024
    K = 2048
    L = 768

    def get_inputs():
        A = torch.rand(N, M, K)
        B = torch.rand(K, L)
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