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
    _param_map = {'p_bias': 'bias', 'p_matmul_weight': 'matmul.weight', 'p_matmul_bias': 'matmul.bias', 'p_group_norm_weight': 'group_norm.weight', 'p_group_norm_bias': 'group_norm.bias'}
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
        'p_matmul_weight'
        'p_matmul_bias'
        'p_group_norm_weight'
        'p_group_norm_bias'
        'x'
    """
    p_bias = ph['p_bias']
    p_matmul_weight = ph['p_matmul_weight']
    p_matmul_bias = ph['p_matmul_bias']
    p_group_norm_weight = ph['p_group_norm_weight']
    p_group_norm_bias = ph['p_group_norm_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_matmul_weight, p_matmul_bias)
    sigmoid = torch.ops.aten.sigmoid.default(linear)
    mul = torch.ops.aten.mul.Tensor(sigmoid, linear)
    add = torch.ops.aten.add.Tensor(mul, p_bias)
    group_norm = torch.ops.aten.group_norm.default(add, 64, p_group_norm_weight, p_group_norm_bias)
    return (group_norm,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that performs a matrix multiplication, applies Swish activation, sums with a bias term, and normalizes with GroupNorm.
        """
        def __init__(self, in_features, out_features, num_groups, bias_shape):
            super(Model, self).__init__()
            self.matmul = nn.Linear(in_features, out_features)
            self.bias = nn.Parameter(torch.randn(bias_shape))
            self.group_norm = nn.GroupNorm(num_groups, out_features)

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_features).
            """
            x = self.matmul(x)
            x = torch.sigmoid(x) * x  # Swish activation
            x = x + self.bias
            x = self.group_norm(x)
            return x

    batch_size = 32768
    in_features = 1024
    out_features = 4096
    num_groups = 64
    bias_shape = (out_features,)

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, num_groups, bias_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)