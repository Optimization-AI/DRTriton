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
    unsqueeze = torch.ops.aten.unsqueeze.default(linear, 1)
    max_pool1d = torch.ops.aten.max_pool1d.default(unsqueeze, [2], [2])
    squeeze = torch.ops.aten.squeeze.dim(max_pool1d, 1)
    sum_1 = torch.ops.aten.sum.dim_IntList(squeeze, [1])
    mul = torch.ops.aten.mul.Tensor(sum_1, 0.5)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs matrix multiplication, max pooling, sum, and scaling.
        """
        def __init__(self, in_features, out_features, kernel_size, scale_factor):
            super(Model, self).__init__()
            self.matmul = nn.Linear(in_features, out_features)
            self.max_pool = nn.MaxPool1d(kernel_size)
            self.scale_factor = scale_factor

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_features).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_features).
            """
            x = self.matmul(x)
            x = self.max_pool(x.unsqueeze(1)).squeeze(1)
            x = torch.sum(x, dim=1)
            x = x * self.scale_factor
            return x

    batch_size = 128
    in_features = 32768
    out_features = 32768
    kernel_size = 2
    scale_factor = 0.5

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, kernel_size, scale_factor]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)