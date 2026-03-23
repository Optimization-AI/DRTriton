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
    cross_entropy_loss = torch.ops.aten.cross_entropy_loss.default(predictions, targets)
    return (cross_entropy_loss,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that computes Cross Entropy Loss for multi-class classification tasks.

        Parameters:
            None
        """
        def __init__(self):
            super(Model, self).__init__()

        def forward(self, predictions, targets):
            return torch.nn.functional.cross_entropy(predictions, targets)

    batch_size = 32768
    num_classes = 4096
    input_shape = (num_classes,)
    dim = 1

    def get_inputs():
        return [torch.rand(batch_size, *input_shape), torch.randint(0, num_classes, (batch_size,))]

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