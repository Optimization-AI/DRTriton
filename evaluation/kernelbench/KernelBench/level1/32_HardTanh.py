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
    hardtanh = torch.ops.aten.hardtanh.default(x, -1.0, 1.0)
    return (hardtanh,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        """
        Simple model that performs a HardTanh activation.
        """
        def __init__(self):
            super(Model, self).__init__()
    
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies HardTanh activation to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of any shape.

            Returns:
                torch.Tensor: Output tensor with HardTanh applied, same shape as input.
            """
            return F.hardtanh(x, min_val=-1., max_val=1.)

    batch_size = 4096
    dim = 393216

    def get_inputs():
        x = torch.rand(batch_size, dim)
        return [x]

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