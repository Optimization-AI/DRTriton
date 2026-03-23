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
    _param_map = {'p_matmul_weight': 'matmul.weight', 'p_matmul_bias': 'matmul.bias'}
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
        'p_matmul_weight'
        'p_matmul_bias'
        'x'
    """
    p_matmul_weight = ph['p_matmul_weight']
    p_matmul_bias = ph['p_matmul_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_matmul_weight, p_matmul_bias)
    mul = torch.ops.aten.mul.Tensor(linear, 2.0)
    add = torch.ops.aten.add.Tensor(mul, mul)
    clamp = torch.ops.aten.clamp.default(add, -10.0, 10.0)
    logsumexp = torch.ops.aten.logsumexp.default(clamp, [1], True)
    mish = torch.ops.aten.mish.default(logsumexp)
    mul_1 = torch.ops.aten.mul.Tensor(logsumexp, mish)
    return (mul_1,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a matrix multiplication, scales the result, adds a residual connection, clamps the output,
        applies LogSumExp, and finally applies the Mish activation function.
        """
        def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
            super(Model, self).__init__()
            self.matmul = nn.Linear(input_size, hidden_size)
            self.scale_factor = scale_factor
            self.clamp_min = clamp_min
            self.clamp_max = clamp_max

        def forward(self, x):
            """
            Args:
                x: Input tensor of shape (batch_size, input_size).

            Returns:
                Output tensor of shape (batch_size, hidden_size).
            """
            x = self.matmul(x)
            x = x * self.scale_factor
            x = x + x
            x = torch.clamp(x, self.clamp_min, self.clamp_max)
            x = torch.logsumexp(x, dim=1, keepdim=True)
            x = x * torch.nn.functional.mish(x)  # Mish activation
            return x

    batch_size = 1024
    input_size = 8192
    hidden_size = 8192
    scale_factor = 2.0
    clamp_min = -10.0
    clamp_max = 10.0

    def get_inputs():
        return [torch.rand(batch_size, input_size)]

    def get_init_inputs():
        return [input_size, hidden_size, scale_factor, clamp_min, clamp_max]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)