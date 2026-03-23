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
    _param_map = {'p_bias': 'bias', 'p_gemm_weight': 'gemm.weight'}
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
        'p_bias'
        'p_gemm_weight'
        'x'
    """
    p_bias = ph['p_bias']
    p_gemm_weight = ph['p_gemm_weight']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_gemm_weight)
    add = torch.ops.aten.add.Tensor(linear, p_bias)
    relu = torch.ops.aten.relu.default(add)
    return (relu,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a matrix multiplication, adds a bias term, and applies ReLU.
        """
        def __init__(self, in_features, out_features, bias_shape):
            super(Model, self).__init__()
            self.gemm = nn.Linear(in_features, out_features, bias=False)
            self.bias = nn.Parameter(torch.randn(bias_shape))

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor with shape (batch_size, in_features).
            Returns:
                torch.Tensor: Output tensor with shape (batch_size, out_features).
            """
            x = self.gemm(x)
            x = x + self.bias
            x = torch.relu(x)
            return x

    batch_size = 1024
    in_features = 8192
    out_features = 8192
    bias_shape = (out_features,)

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, bias_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)