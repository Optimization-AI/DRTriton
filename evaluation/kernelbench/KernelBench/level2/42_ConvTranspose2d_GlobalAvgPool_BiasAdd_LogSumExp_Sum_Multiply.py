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
    _param_map = {'p_bias': 'bias', 'p_conv_transpose_weight': 'conv_transpose.weight', 'p_conv_transpose_bias': 'conv_transpose.bias'}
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
        'p_conv_transpose_weight'
        'p_conv_transpose_bias'
        'x'
    """
    p_bias = ph['p_bias']
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    x = ph['x']
    conv_transpose2d = torch.ops.aten.conv_transpose2d.input(x, p_conv_transpose_weight, p_conv_transpose_bias)
    mean = torch.ops.aten.mean.dim(conv_transpose2d, [2, 3], True)
    add = torch.ops.aten.add.Tensor(mean, p_bias)
    logsumexp = torch.ops.aten.logsumexp.default(add, [1], True)
    sum_1 = torch.ops.aten.sum.dim_IntList(logsumexp, [2, 3])
    mul = torch.ops.aten.mul.Tensor(sum_1, 10.0)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a transposed convolution, global average pooling, adds a bias, applies log-sum-exp, sum, and multiplication.
        """
        def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
            self.bias = nn.Parameter(torch.randn(bias_shape))

        def forward(self, x):
            x = self.conv_transpose(x)
            x = torch.mean(x, dim=(2, 3), keepdim=True)  # Global average pooling
            x = x + self.bias
            x = torch.logsumexp(x, dim=1, keepdim=True)  # Log-sum-exp
            x = torch.sum(x, dim=(2, 3))  # Sum
            x = x * 10.0  # Multiplication
            return x

    batch_size = 16
    in_channels = 64
    out_channels = 128
    height = width = 512
    kernel_size = 3
    bias_shape = (out_channels, 1, 1)

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, bias_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)