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
    avg_pool1d = torch.ops.aten.avg_pool1d.default(unsqueeze, [16], [16])
    squeeze = torch.ops.aten.squeeze.dim(avg_pool1d, 1)
    gelu = torch.ops.aten.gelu.default(squeeze)
    mul = torch.ops.aten.mul.Tensor(gelu, 2.0)
    max_1 = torch.ops.aten.max.dim(mul, 1)
    getitem = operator.getitem(max_1, 0)
    getitem_1 = operator.getitem(max_1, 1)
    return (getitem,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model implementing the pattern "Matmul_AvgPool_GELU_Scale_Max".
        """
        def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
            super(Model, self).__init__()
            self.matmul = nn.Linear(in_features, out_features)
            self.avg_pool = nn.AvgPool1d(kernel_size=pool_kernel_size)
            self.scale_factor = scale_factor

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_features).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_features).
            """
            x = self.matmul(x)
            x = self.avg_pool(x.unsqueeze(1)).squeeze(1)
            x = torch.nn.functional.gelu(x)
            x = x * self.scale_factor
            x = torch.max(x, dim=1).values
            return x

    batch_size = 1024
    in_features = 8192
    out_features = 8192
    pool_kernel_size = 16
    scale_factor = 2.0

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, pool_kernel_size, scale_factor]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)