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
    _param_map = {'p_squeeze_weight': 'squeeze.weight', 'p_squeeze_bias': 'squeeze.bias', 'p_expand1x1_weight': 'expand1x1.weight', 'p_expand1x1_bias': 'expand1x1.bias', 'p_expand3x3_weight': 'expand3x3.weight', 'p_expand3x3_bias': 'expand3x3.bias'}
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
        'p_squeeze_weight'
        'p_squeeze_bias'
        'p_expand1x1_weight'
        'p_expand1x1_bias'
        'p_expand3x3_weight'
        'p_expand3x3_bias'
        'x'
    """
    p_squeeze_weight = ph['p_squeeze_weight']
    p_squeeze_bias = ph['p_squeeze_bias']
    p_expand1x1_weight = ph['p_expand1x1_weight']
    p_expand1x1_bias = ph['p_expand1x1_bias']
    p_expand3x3_weight = ph['p_expand3x3_weight']
    p_expand3x3_bias = ph['p_expand3x3_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_squeeze_weight, p_squeeze_bias)
    relu_ = torch.ops.aten.relu_.default(conv2d)
    conv2d_1 = torch.ops.aten.conv2d.default(relu_, p_expand1x1_weight, p_expand1x1_bias)
    relu__1 = torch.ops.aten.relu_.default(conv2d_1)
    conv2d_2 = torch.ops.aten.conv2d.default(relu_, p_expand3x3_weight, p_expand3x3_bias, [1, 1], [1, 1])
    relu__2 = torch.ops.aten.relu_.default(conv2d_2)
    cat = torch.ops.aten.cat.default([relu__1, relu__2], 1)
    return (cat,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, in_channels, squeeze_channels, expand1x1_channels, expand3x3_channels):
            """
            :param in_channels: Number of input channels
            :param squeeze_channels: Number of output channels for the squeeze layer
            :param expand1x1_channels: Number of output channels for the 1x1 expand layer
            :param expand3x3_channels: Number of output channels for the 3x3 expand layer
            """
            super(Model, self).__init__()
        
            self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)
            self.squeeze_activation = nn.ReLU(inplace=True)
        
            self.expand1x1 = nn.Conv2d(squeeze_channels, expand1x1_channels, kernel_size=1)
            self.expand1x1_activation = nn.ReLU(inplace=True)
        
            self.expand3x3 = nn.Conv2d(squeeze_channels, expand3x3_channels, kernel_size=3, padding=1)
            self.expand3x3_activation = nn.ReLU(inplace=True)
    
        def forward(self, x):
            """
            :param x: Input tensor, shape (batch_size, in_channels, height, width)
            :return: Output tensor, shape (batch_size, expand1x1_channels + expand3x3_channels, height, width)
            """
            x = self.squeeze_activation(self.squeeze(x))
            return torch.cat([
                self.expand1x1_activation(self.expand1x1(x)),
                self.expand3x3_activation(self.expand3x3(x))
            ], 1)

    # Test code
    batch_size = 128
    num_input_features = 3
    num_output_features = 64
    height, width = 256, 256
    squeeze_channels = 6
    expand1x1_channels = 64
    expand3x3_channels = 64

    def get_inputs():
        return [torch.rand(batch_size, num_input_features, height, width)]

    def get_init_inputs():
        return [num_input_features, squeeze_channels, expand1x1_channels, expand3x3_channels]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)