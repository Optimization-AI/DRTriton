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
    clone = torch.ops.aten.clone.default(linear)
    detach = torch.ops.aten.detach.default(clone)
    mul = torch.ops.aten.mul.Tensor(linear, 0.5)
    add = torch.ops.aten.add.Tensor(mul, detach)
    return (add,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that performs a matrix multiplication, scaling, and residual addition.

        Args:
            in_features (int): Number of input features.
            out_features (int): Number of output features.
            scaling_factor (float): Scaling factor to apply after matrix multiplication.
        """
        def __init__(self, in_features, out_features, scaling_factor):
            super(Model, self).__init__()
            self.matmul = nn.Linear(in_features, out_features)
            self.scaling_factor = scaling_factor

        def forward(self, x):
            """
            Forward pass of the model.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_features).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_features).
            """
            x = self.matmul(x)
            original_x = x.clone().detach()
            x = x * self.scaling_factor
            x = x + original_x
            return x

    batch_size = 16384
    in_features = 4096
    out_features = 4096
    scaling_factor = 0.5

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, scaling_factor]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)