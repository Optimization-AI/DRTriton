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
    _param_map = {'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias', 'p_bn_weight': 'bn.weight', 'p_bn_bias': 'bn.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_bn_running_mean': 'bn.running_mean', 'b_bn_running_var': 'bn.running_var', 'b_bn_num_batches_tracked': 'bn.num_batches_tracked'}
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
        'p_conv_weight'
        'p_conv_bias'
        'p_bn_weight'
        'p_bn_bias'
        'b_bn_running_mean'
        'b_bn_running_var'
        'b_bn_num_batches_tracked'
        'x'
    """
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    p_bn_weight = ph['p_bn_weight']
    p_bn_bias = ph['p_bn_bias']
    b_bn_running_mean = ph['b_bn_running_mean']
    b_bn_running_var = ph['b_bn_running_var']
    b_bn_num_batches_tracked = ph['b_bn_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv_weight, p_conv_bias)
    softplus = torch.ops.aten.softplus.default(conv2d)
    tanh = torch.ops.aten.tanh.default(softplus)
    multiply = torch.ops.aten.multiply.Tensor(tanh, conv2d)
    add_ = torch.ops.aten.add_.Tensor(b_bn_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(multiply, p_bn_weight, p_bn_bias, b_bn_running_mean, b_bn_running_var, True, 0.1, 1e-05, True)
    return (batch_norm,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a convolution, applies activation, and then applies Batch Normalization.
        """
        def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
            super(Model, self).__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
            self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)

        def forward(self, x):
            x = self.conv(x)
            x = torch.multiply(torch.tanh(torch.nn.functional.softplus(x)), x)
            x = self.bn(x)
            return x

    batch_size = 64
    in_channels = 64
    out_channels = 128
    height, width = 128, 128
    kernel_size = 3

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)