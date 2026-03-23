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
    conv2d = torch.ops.aten.conv2d.default(x, p_conv_weight, p_conv_bias)
    mul = torch.ops.aten.mul.Tensor(conv2d, 2.0)
    min_1 = torch.ops.aten.min.dim(mul, 1, True)
    getitem = operator.getitem(min_1, 0)
    getitem_1 = operator.getitem(min_1, 1)
    return (getitem,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a convolution, scales the output, and then applies a minimum operation.
        """
        def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
            super(Model, self).__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
            self.scale_factor = scale_factor

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, height, width).
            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_channels, height, width).
            """
            x = self.conv(x)
            x = x * self.scale_factor
            x = torch.min(x, dim=1, keepdim=True)[0]  # Minimum along channel dimension
            return x

    batch_size = 64
    in_channels = 64
    out_channels = 128
    height = width = 256
    kernel_size = 3
    scale_factor = 2.0

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, scale_factor]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)