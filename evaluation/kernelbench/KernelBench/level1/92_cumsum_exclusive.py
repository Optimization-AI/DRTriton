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
    select = torch.ops.aten.select.int(x, 1, 0)
    unsqueeze = torch.ops.aten.unsqueeze.default(select, 1)
    zeros_like = torch.ops.aten.zeros_like.default(unsqueeze, pin_memory=False)
    cat = torch.ops.aten.cat.default([zeros_like, x], 1)
    slice_1 = torch.ops.aten.slice.Tensor(cat, 0, 0, -1)
    cumsum = torch.ops.aten.cumsum.default(slice_1, 1)
    return (cumsum,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that performs an exclusive cumulative sum (does not include the current element).

        Parameters:
            dim (int): The dimension along which to perform the exclusive cumulative sum.
        """

        def __init__(self, dim):
            super(Model, self).__init__()
            self.dim = dim

        def forward(self, x):
            exclusive_cumsum = torch.cat((torch.zeros_like(x.select(self.dim, 0).unsqueeze(self.dim)), x), dim=self.dim)[:-1]
            return torch.cumsum(exclusive_cumsum, dim=self.dim)

    batch_size = 32768
    input_shape = (32768,)
    dim = 1

    def get_inputs():
        return [torch.rand(batch_size, *input_shape)]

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