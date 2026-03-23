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
    ph['anchor'] = inputs[0]
    ph['positive'] = inputs[1]
    ph['negative'] = inputs[2]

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
        'anchor'
        'positive'
        'negative'
    """
    anchor = ph['anchor']
    positive = ph['positive']
    negative = ph['negative']
    triplet_margin_loss = torch.ops.aten.triplet_margin_loss.default(anchor, positive, negative)
    return (triplet_margin_loss,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that computes Triplet Margin Loss for metric learning tasks.

        Parameters:
            margin (float): The margin between the positive and negative samples.
        """
        def __init__(self, margin=1.0):
            super(Model, self).__init__()
            self.loss_fn = torch.nn.TripletMarginLoss(margin=margin)

        def forward(self, anchor, positive, negative):
            return self.loss_fn(anchor, positive, negative)

    batch_size = 32768
    input_shape = (8192,)
    dim = 1

    def get_inputs():
        scale = torch.rand(())
        return [torch.rand(batch_size, *input_shape)*scale, torch.rand(batch_size, *input_shape), torch.rand(batch_size, *input_shape)]
    
    def get_init_inputs():
        return [1.0]  # Default margin


    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)