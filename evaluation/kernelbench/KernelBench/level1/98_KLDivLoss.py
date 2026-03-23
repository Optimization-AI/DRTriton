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
    log = torch.ops.aten.log.default(predictions)
    kl_div = torch.ops.aten.kl_div.default(log, targets, 2)
    div = torch.ops.aten.div.Tensor(kl_div, 16384)
    return (div,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that computes Kullback-Leibler Divergence for comparing two distributions.

        Parameters:
            None
        """
        def __init__(self):
            super(Model, self).__init__()

        def forward(self, predictions, targets):
            return torch.nn.functional.kl_div(torch.log(predictions), targets, reduction='batchmean')

    batch_size = 8192 * 2
    input_shape = (8192 * 2,)
    dim = 1

    def get_inputs():
        scale = torch.rand(())
        return [(torch.rand(batch_size, *input_shape)*scale).softmax(dim=-1), torch.rand(batch_size, *input_shape).softmax(dim=-1)]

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