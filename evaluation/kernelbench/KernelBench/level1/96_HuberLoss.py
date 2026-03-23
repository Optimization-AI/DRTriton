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
    ph['predictions'] = inputs[0]
    ph['targets'] = inputs[1]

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
        'predictions'
        'targets'
    """
    predictions = ph['predictions']
    targets = ph['targets']
    broadcast_tensors = torch.ops.aten.broadcast_tensors.default([predictions, targets])
    getitem = operator.getitem(broadcast_tensors, 0)
    getitem_1 = operator.getitem(broadcast_tensors, 1)
    smooth_l1_loss = torch.ops.aten.smooth_l1_loss.default(getitem, getitem_1)
    return (smooth_l1_loss,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that computes Smooth L1 (Huber) Loss for regression tasks.

        Parameters:
            None
        """
        def __init__(self):
            super(Model, self).__init__()

        def forward(self, predictions, targets):
            return torch.nn.functional.smooth_l1_loss(predictions, targets)

    batch_size = 32768
    input_shape = (32768,)
    dim = 1

    def get_inputs():
        scale = torch.rand(())
        return [torch.rand(batch_size, *input_shape)*scale, torch.rand(batch_size, *input_shape)]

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