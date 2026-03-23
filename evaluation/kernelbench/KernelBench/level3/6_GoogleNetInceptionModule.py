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
    _param_map = {'p_branch1x1_weight': 'branch1x1.weight', 'p_branch1x1_bias': 'branch1x1.bias', 'p_branch3x3_0_weight': 'branch3x3.0.weight', 'p_branch3x3_0_bias': 'branch3x3.0.bias', 'p_branch3x3_1_weight': 'branch3x3.1.weight', 'p_branch3x3_1_bias': 'branch3x3.1.bias', 'p_branch5x5_0_weight': 'branch5x5.0.weight', 'p_branch5x5_0_bias': 'branch5x5.0.bias', 'p_branch5x5_1_weight': 'branch5x5.1.weight', 'p_branch5x5_1_bias': 'branch5x5.1.bias', 'p_branch_pool_1_weight': 'branch_pool.1.weight', 'p_branch_pool_1_bias': 'branch_pool.1.bias'}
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
        'p_branch1x1_weight'
        'p_branch1x1_bias'
        'p_branch3x3_0_weight'
        'p_branch3x3_0_bias'
        'p_branch3x3_1_weight'
        'p_branch3x3_1_bias'
        'p_branch5x5_0_weight'
        'p_branch5x5_0_bias'
        'p_branch5x5_1_weight'
        'p_branch5x5_1_bias'
        'p_branch_pool_1_weight'
        'p_branch_pool_1_bias'
        'x'
    """
    p_branch1x1_weight = ph['p_branch1x1_weight']
    p_branch1x1_bias = ph['p_branch1x1_bias']
    p_branch3x3_0_weight = ph['p_branch3x3_0_weight']
    p_branch3x3_0_bias = ph['p_branch3x3_0_bias']
    p_branch3x3_1_weight = ph['p_branch3x3_1_weight']
    p_branch3x3_1_bias = ph['p_branch3x3_1_bias']
    p_branch5x5_0_weight = ph['p_branch5x5_0_weight']
    p_branch5x5_0_bias = ph['p_branch5x5_0_bias']
    p_branch5x5_1_weight = ph['p_branch5x5_1_weight']
    p_branch5x5_1_bias = ph['p_branch5x5_1_bias']
    p_branch_pool_1_weight = ph['p_branch_pool_1_weight']
    p_branch_pool_1_bias = ph['p_branch_pool_1_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_branch1x1_weight, p_branch1x1_bias)
    conv2d_1 = torch.ops.aten.conv2d.default(x, p_branch3x3_0_weight, p_branch3x3_0_bias)
    conv2d_2 = torch.ops.aten.conv2d.default(conv2d_1, p_branch3x3_1_weight, p_branch3x3_1_bias, [1, 1], [1, 1])
    conv2d_3 = torch.ops.aten.conv2d.default(x, p_branch5x5_0_weight, p_branch5x5_0_bias)
    conv2d_4 = torch.ops.aten.conv2d.default(conv2d_3, p_branch5x5_1_weight, p_branch5x5_1_bias, [1, 1], [2, 2])
    max_pool2d = torch.ops.aten.max_pool2d.default(x, [3, 3], [1, 1], [1, 1])
    conv2d_5 = torch.ops.aten.conv2d.default(max_pool2d, p_branch_pool_1_weight, p_branch_pool_1_bias)
    cat = torch.ops.aten.cat.default([conv2d, conv2d_2, conv2d_4, conv2d_5], 1)
    return (cat,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj):
            """
            :param in_channels: Number of input channels
            :param out_1x1: Number of output channels for the 1x1 convolution
            :param reduce_3x3: Number of output channels for the 1x1 reduction before 3x3 convolution
            :param out_3x3: Number of output channels for the 3x3 convolution
            :param reduce_5x5: Number of output channels for the 1x1 reduction before 5x5 convolution
            :param out_5x5: Number of output channels for the 5x5 convolution
            :param pool_proj: Number of output channels for the pooling projection
            """
            super(Model, self).__init__()
        
            # 1x1 convolution branch
            self.branch1x1 = nn.Conv2d(in_channels, out_1x1, kernel_size=1)
        
            # 3x3 convolution branch
            self.branch3x3 = nn.Sequential(
                nn.Conv2d(in_channels, reduce_3x3, kernel_size=1),
                nn.Conv2d(reduce_3x3, out_3x3, kernel_size=3, padding=1)
            )
        
            # 5x5 convolution branch
            self.branch5x5 = nn.Sequential(
                nn.Conv2d(in_channels, reduce_5x5, kernel_size=1),
                nn.Conv2d(reduce_5x5, out_5x5, kernel_size=5, padding=2)
            )
        
            # Max pooling branch
            self.branch_pool = nn.Sequential(
                nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
                nn.Conv2d(in_channels, pool_proj, kernel_size=1)
            )
    
        def forward(self, x):
            """
            :param x: Input tensor, shape (batch_size, in_channels, height, width)
            :return: Output tensor, shape (batch_size, out_channels, height, width)
            """
            branch1x1 = self.branch1x1(x)
            branch3x3 = self.branch3x3(x)
            branch5x5 = self.branch5x5(x)
            branch_pool = self.branch_pool(x)
        
            outputs = [branch1x1, branch3x3, branch5x5, branch_pool]
            return torch.cat(outputs, 1)

    # Test code
    in_channels = 480
    out_1x1 = 192
    reduce_3x3 = 96
    out_3x3 = 208
    reduce_5x5 = 16
    out_5x5 = 48
    pool_proj = 64
    batch_size = 10
    height = 224
    width = 224

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)