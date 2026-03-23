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
    _param_map = {'p_fc_weight': 'fc.weight', 'p_fc_bias': 'fc.bias', 'p_gn_weight': 'gn.weight', 'p_gn_bias': 'gn.bias'}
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
        'p_fc_weight'
        'p_fc_bias'
        'p_gn_weight'
        'p_gn_bias'
        'x'
    """
    p_fc_weight = ph['p_fc_weight']
    p_fc_bias = ph['p_fc_bias']
    p_gn_weight = ph['p_gn_weight']
    p_gn_bias = ph['p_gn_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_fc_weight, p_fc_bias)
    group_norm = torch.ops.aten.group_norm.default(linear, 512, p_gn_weight, p_gn_bias)
    leaky_relu = torch.ops.aten.leaky_relu.default(group_norm)
    add = torch.ops.aten.add.Tensor(leaky_relu, leaky_relu)
    return (add,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that performs a matrix multiplication, group normalization, leaky ReLU activation, and element-wise sum.
        """
        def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
            super(Model, self).__init__()
            self.fc = nn.Linear(input_size, hidden_size)
            self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
            self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

        def forward(self, x):
            """
            Performs the forward pass of the model.

            Args:
                x: Input tensor of shape (batch_size, input_size).

            Returns:
                Output tensor of shape (batch_size, hidden_size).
            """
            x = self.fc(x)
            x = self.gn(x)
            x = self.leaky_relu(x)
            x = x + x
            return x


    batch_size = 1024
    input_size = 8192
    hidden_size = 8192
    num_groups = 512

    def get_inputs():
        return [torch.rand(batch_size, input_size)]

    def get_init_inputs():
        return [input_size, hidden_size, num_groups]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)