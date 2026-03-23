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
    einsum = torch.ops.aten.einsum.default('bijl,lk->bijk', [a, b])
    return (einsum,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Performs 4D tensor-matrix multiplication: 
            C[b, i, j, k] = sum_l A[b, i, j, l] * B[l, k]

        Args:
            A (torch.Tensor): Input 4D tensor of shape (b, i, j, l)
            B (torch.Tensor): Input matrix of shape (l, k)

        Returns:
            torch.Tensor: Output 4D tensor of shape (b, i, j, k)
        """
        def __init__(self):
            super(Model, self).__init__()

        def forward(self, A, B):
            """
            Performs the 4D tensor-matrix multiplication.

            Args:
                A (torch.Tensor): Input 4D tensor of shape (b, i, j, l)
                B (torch.Tensor): Input matrix of shape (l, k)

            Returns:
                torch.Tensor: Output 4D tensor of shape (b, i, j, k)
            """
            return torch.einsum("bijl,lk->bijk", A, B)

    # Test code
    b = 8
    i = 256
    j = 512
    l = 256
    k = 768

    def get_inputs():
        A = torch.rand(b, i, j, l)
        B = torch.rand(l, k)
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