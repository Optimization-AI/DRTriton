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
    _param_map = {'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias', 'p_group_norm_weight': 'group_norm.weight', 'p_group_norm_bias': 'group_norm.bias'}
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
        'p_conv_weight'
        'p_conv_bias'
        'p_group_norm_weight'
        'p_group_norm_bias'
        'x'
    """
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    p_group_norm_weight = ph['p_group_norm_weight']
    p_group_norm_bias = ph['p_group_norm_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv_weight, p_conv_bias)
    group_norm = torch.ops.aten.group_norm.default(conv2d, 16, p_group_norm_weight, p_group_norm_bias)
    tanh = torch.ops.aten.tanh.default(group_norm)
    hardswish = torch.ops.aten.hardswish.default(tanh)
    add = torch.ops.aten.add.Tensor(conv2d, hardswish)
    logsumexp = torch.ops.aten.logsumexp.default(add, [1], True)
    return (logsumexp,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a convolution, applies Group Normalization, Tanh, HardSwish, 
        Residual Addition, and LogSumExp.
        """
        def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
            super(Model, self).__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
            self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)
            self.tanh = nn.Tanh()
            self.hard_swish = nn.Hardswish()

        def forward(self, x):
            # Convolution
            x_conv = self.conv(x)
            # Group Normalization
            x_norm = self.group_norm(x_conv)
            # Tanh
            x_tanh = self.tanh(x_norm)
            # HardSwish
            x_hard_swish = self.hard_swish(x_tanh)
            # Residual Addition
            x_res = x_conv + x_hard_swish
            # LogSumExp
            x_logsumexp = torch.logsumexp(x_res, dim=1, keepdim=True)
            return x_logsumexp

    batch_size = 128
    in_channels = 8
    out_channels = 64
    height, width = 128, 128
    kernel_size = 3
    groups = 16

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, groups]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)