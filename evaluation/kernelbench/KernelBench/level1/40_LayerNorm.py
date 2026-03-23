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
    _param_map = {'p_ln_weight': 'ln.weight', 'p_ln_bias': 'ln.bias'}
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
        'p_ln_weight'
        'p_ln_bias'
        'x'
    """
    p_ln_weight = ph['p_ln_weight']
    p_ln_bias = ph['p_ln_bias']
    x = ph['x']
    layer_norm = torch.ops.aten.layer_norm.default(x, [64, 256, 256], p_ln_weight, p_ln_bias)
    return (layer_norm,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs Layer Normalization.
        """
        def __init__(self, normalized_shape: tuple):
            """
            Initializes the LayerNorm layer.

            Args:
                normalized_shape (tuple): Shape of the input tensor to be normalized.
            """
            super(Model, self).__init__()
            self.ln = nn.LayerNorm(normalized_shape=normalized_shape)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies Layer Normalization to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of shape (*, normalized_shape).

            Returns:
                torch.Tensor: Output tensor with Layer Normalization applied, same shape as input.
            """
            return self.ln(x)

    batch_size = 16
    features = 64
    dim1 = 256
    dim2 = 256

    def get_inputs():
        x = torch.rand(batch_size, features, dim1, dim2)
        return [x]

    def get_init_inputs():
        return [(features, dim1, dim2)]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)