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
    _param_map = {'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias'}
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
        'x'
    """
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    x = ph['x']
    conv3d = torch.ops.aten.conv3d.default(x, p_conv_weight, p_conv_bias, [1, 1, 1], [1, 1, 1])
    max_pool3d = torch.ops.aten.max_pool3d.default(conv3d, [2, 2, 2], [2, 2, 2])
    logsumexp = torch.ops.aten.logsumexp.default(max_pool3d, [1], True)
    relu = torch.ops.aten.relu.default(logsumexp)
    return (relu,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a 3D convolution, max pooling, log sum exp, and ReLU activation.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
            super(Model, self).__init__()
            self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
            self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

        def forward(self, x):
            """
            Args:
                x: Input tensor of shape (batch_size, in_channels, depth, height, width)
            Returns:
                Output tensor of shape (batch_size, out_channels, depth', height', width')
            """
            x = self.conv(x)
            x = self.max_pool(x)
            x = torch.logsumexp(x, dim=1, keepdim=True)
            x = torch.relu(x)
            return x

    batch_size = 4
    in_channels = 32
    out_channels = 64
    depth, height, width = 32, 128, 128
    kernel_size = 3
    stride = 1
    padding = 1

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)