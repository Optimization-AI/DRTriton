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
    _param_map = {'p_gn_weight': 'gn.weight', 'p_gn_bias': 'gn.bias'}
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
        'p_gn_weight'
        'p_gn_bias'
        'x'
    """
    p_gn_weight = ph['p_gn_weight']
    p_gn_bias = ph['p_gn_bias']
    x = ph['x']
    group_norm = torch.ops.aten.group_norm.default(x, 8, p_gn_weight, p_gn_bias)
    return (group_norm,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs Group Normalization.
        """
        def __init__(self, num_features: int, num_groups: int):
            """
            Initializes the GroupNorm layer.

            Args:
                num_features (int): Number of features in the input tensor.
                num_groups (int): Number of groups to divide the channels into.
            """
            super(Model, self).__init__()
            self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_features)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies Group Normalization to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, num_features, *).

            Returns:
                torch.Tensor: Output tensor with Group Normalization applied, same shape as input.
            """
            return self.gn(x)

    batch_size = 112  # scaled up
    features = 64
    num_groups = 8
    dim1 = 512
    dim2 = 512

    def get_inputs():
        x = torch.rand(batch_size, features, dim1, dim2)
        return [x]

    def get_init_inputs():
        return [features, num_groups] # num_features

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)