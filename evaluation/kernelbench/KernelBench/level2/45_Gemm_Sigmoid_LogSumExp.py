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
    _param_map = {'p_linear1_weight': 'linear1.weight', 'p_linear1_bias': 'linear1.bias', 'p_linear2_weight': 'linear2.weight', 'p_linear2_bias': 'linear2.bias'}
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
        'p_linear1_weight'
        'p_linear1_bias'
        'p_linear2_weight'
        'p_linear2_bias'
        'x'
    """
    p_linear1_weight = ph['p_linear1_weight']
    p_linear1_bias = ph['p_linear1_bias']
    p_linear2_weight = ph['p_linear2_weight']
    p_linear2_bias = ph['p_linear2_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_linear1_weight, p_linear1_bias)
    sigmoid = torch.ops.aten.sigmoid.default(linear)
    linear_1 = torch.ops.aten.linear.default(sigmoid, p_linear2_weight, p_linear2_bias)
    logsumexp = torch.ops.aten.logsumexp.default(linear_1, [1])
    return (logsumexp,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a matrix multiplication (Gemm), applies Sigmoid,
        another Gemm, and computes LogSumExp over features.
        """
        def __init__(self, input_size, hidden_size, output_size):
            super(Model, self).__init__()
            self.linear1 = nn.Linear(input_size, hidden_size)
            self.linear2 = nn.Linear(hidden_size, output_size)

        def forward(self, x):
            x = self.linear1(x)
            x = torch.sigmoid(x)
            x = self.linear2(x)
            x = torch.logsumexp(x, dim=1)  # compute LogSumExp over features per sample
            return x

    batch_size = 16384
    input_size = 2048
    hidden_size = 4096
    output_size = 1024

    def get_inputs():
        return [torch.rand(batch_size, input_size)]

    def get_init_inputs():
        return [input_size, hidden_size, output_size]


    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)