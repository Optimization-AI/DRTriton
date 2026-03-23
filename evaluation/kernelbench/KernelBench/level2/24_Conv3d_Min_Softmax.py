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
    conv3d = torch.ops.aten.conv3d.default(x, p_conv_weight, p_conv_bias)
    min_1 = torch.ops.aten.min.dim(conv3d, 2)
    getitem = operator.getitem(min_1, 0)
    getitem_1 = operator.getitem(min_1, 1)
    softmax = torch.ops.aten.softmax.int(getitem, 1)
    return (softmax,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs a 3D convolution, applies minimum operation along a specific dimension, 
        and then applies softmax.
        """
        def __init__(self, in_channels, out_channels, kernel_size, dim):
            super(Model, self).__init__()
            self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
            self.dim = dim

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W)
            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_channels, H, W)
            """
            x = self.conv(x)
            x = torch.min(x, dim=self.dim)[0]  # Apply minimum along the specified dimension
            x = torch.softmax(x, dim=1)  # Apply softmax along the channel dimension
            return x

    batch_size = 128
    in_channels = 3
    out_channels = 24  # Increased output channels
    D, H, W = 24, 32, 32  # Increased depth
    kernel_size = 3
    dim = 2  # Dimension along which to apply minimum operation (e.g., depth)

    def get_inputs():
        return [torch.rand(batch_size, in_channels, D, H, W)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, dim]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)