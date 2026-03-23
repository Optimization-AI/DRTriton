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
    _param_map = {'p_gemm_weight': 'gemm.weight', 'p_gemm_bias': 'gemm.bias'}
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
        'p_gemm_weight'
        'p_gemm_bias'
        'x'
    """
    p_gemm_weight = ph['p_gemm_weight']
    p_gemm_bias = ph['p_gemm_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_gemm_weight, p_gemm_bias)
    sigmoid = torch.ops.aten.sigmoid.default(linear)
    mul = torch.ops.aten.mul.Tensor(sigmoid, 2.0)
    add = torch.ops.aten.add.Tensor(mul, linear)
    return (add,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model implementing the pattern "Gemm_Sigmoid_Scaling_ResidualAdd".
        """
        def __init__(self, input_size, hidden_size, scaling_factor):
            super(Model, self).__init__()
            self.gemm = nn.Linear(input_size, hidden_size)
            self.scaling_factor = scaling_factor

        def forward(self, x):
            """
            Forward pass of the model.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, input_size).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, hidden_size).
            """
            x = self.gemm(x)
            original_x = x
            x = torch.sigmoid(x)
            x = x * self.scaling_factor
            x = x + original_x
            return x

    batch_size = 1024
    input_size = 8192
    hidden_size = 8192
    scaling_factor = 2.0

    def get_inputs():
        return [torch.rand(batch_size, input_size)]

    def get_init_inputs():
        return [input_size, hidden_size, scaling_factor]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)