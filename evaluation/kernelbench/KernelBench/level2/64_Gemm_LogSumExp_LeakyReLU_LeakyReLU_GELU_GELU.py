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
    logsumexp = torch.ops.aten.logsumexp.default(linear, [1], True)
    leaky_relu = torch.ops.aten.leaky_relu.default(logsumexp)
    leaky_relu_1 = torch.ops.aten.leaky_relu.default(leaky_relu)
    gelu = torch.ops.aten.gelu.default(leaky_relu_1)
    gelu_1 = torch.ops.aten.gelu.default(gelu)
    return (gelu_1,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a matrix multiplication (Gemm), followed by LogSumExp, LeakyReLU, 
        LeakyReLU, GELU, and GELU activations.
        """
        def __init__(self, in_features, out_features, bias=True):
            super(Model, self).__init__()
            self.linear = nn.Linear(in_features, out_features, bias=bias)

        def forward(self, x):
            # Gemm
            x = self.linear(x)
            # LogSumExp
            x = torch.logsumexp(x, dim=1, keepdim=True)
            # LeakyReLU
            x = torch.nn.functional.leaky_relu(x, negative_slope=0.01)
            # LeakyReLU
            x = torch.nn.functional.leaky_relu(x, negative_slope=0.01)
            # GELU
            x = torch.nn.functional.gelu(x)
            # GELU
            x = torch.nn.functional.gelu(x)
            return x

    batch_size = 1024
    in_features = 8192
    out_features = 8192

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)