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
    _param_map = {'p_bias': 'bias', 'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias'}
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
        'p_conv_weight'
        'p_conv_bias'
        'x'
    """
    p_bias = ph['p_bias']
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    x = ph['x']
    conv3d = torch.ops.aten.conv3d.default(x, p_conv_weight, p_conv_bias)
    div = torch.ops.aten.div.Tensor(conv3d, 2.0)
    max_pool3d = torch.ops.aten.max_pool3d.default(div, [2, 2, 2], [2, 2, 2])
    adaptive_avg_pool3d = torch.ops.aten.adaptive_avg_pool3d.default(max_pool3d, [1, 1, 1])
    add = torch.ops.aten.add.Tensor(adaptive_avg_pool3d, p_bias)
    sum_1 = torch.ops.aten.sum.dim_IntList(add, [1])
    return (sum_1,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a 3D convolution, divides by a constant, applies max pooling,
        global average pooling, adds a bias term, and sums along a specific dimension.
        """
        def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
            super(Model, self).__init__()
            self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
            self.divisor = divisor
            self.max_pool = nn.MaxPool3d(pool_size)
            self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
            self.bias = nn.Parameter(torch.randn(bias_shape))
            self.sum_dim = sum_dim

        def forward(self, x):
            x = self.conv(x)
            x = x / self.divisor
            x = self.max_pool(x)
            x = self.global_avg_pool(x)
            x = x + self.bias
            x = torch.sum(x, dim=self.sum_dim)
            return x

    batch_size   = 128  
    in_channels  = 8            
    out_channels = 16  
    depth = 16; height = width = 64 
    kernel_size = (3, 3, 3)
    divisor = 2.0
    pool_size = (2, 2, 2)
    bias_shape = (out_channels, 1, 1, 1)
    sum_dim = 1

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)