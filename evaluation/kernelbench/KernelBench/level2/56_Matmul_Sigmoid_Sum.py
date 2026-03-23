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
    _param_map = {'p_linear_weight': 'linear.weight', 'p_linear_bias': 'linear.bias'}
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
        'p_linear_weight'
        'p_linear_bias'
        'x'
    """
    p_linear_weight = ph['p_linear_weight']
    p_linear_bias = ph['p_linear_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_linear_weight, p_linear_bias)
    sigmoid = torch.ops.aten.sigmoid.default(linear)
    sum_1 = torch.ops.aten.sum.dim_IntList(sigmoid, [1], True)
    return (sum_1,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a matrix multiplication, applies sigmoid, and sums the result.
        """
        def __init__(self, input_size, hidden_size):
            super(Model, self).__init__()
            self.linear = nn.Linear(input_size, hidden_size)

        def forward(self, x):
            """
            Args:
                x: Input tensor of shape (batch_size, input_size).

            Returns:
                Output tensor of shape (batch_size, 1).
            """
            x = self.linear(x)
            x = torch.sigmoid(x)
            x = torch.sum(x, dim=1, keepdim=True)
            return x

    batch_size = 128
    input_size = 32768
    hidden_size = 32768

    def get_inputs():
        return [torch.rand(batch_size, input_size)]

    def get_init_inputs():
        return [input_size, hidden_size]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)