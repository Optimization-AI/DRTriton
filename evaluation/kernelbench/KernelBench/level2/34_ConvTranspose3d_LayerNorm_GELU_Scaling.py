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
    _param_map = {'p_conv_transpose_weight': 'conv_transpose.weight', 'p_conv_transpose_bias': 'conv_transpose.bias', 'p_layer_norm_weight': 'layer_norm.weight', 'p_layer_norm_bias': 'layer_norm.bias'}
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
        'p_conv_transpose_weight'
        'p_conv_transpose_bias'
        'p_layer_norm_weight'
        'p_layer_norm_bias'
        'x'
    """
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    p_layer_norm_weight = ph['p_layer_norm_weight']
    p_layer_norm_bias = ph['p_layer_norm_bias']
    x = ph['x']
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [2, 2, 2], [1, 1, 1])
    layer_norm = torch.ops.aten.layer_norm.default(conv_transpose3d, [64], p_layer_norm_weight, p_layer_norm_bias)
    gelu = torch.ops.aten.gelu.default(layer_norm)
    mul = torch.ops.aten.mul.Tensor(gelu, 1.0)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a 3D transposed convolution, layer normalization, GELU activation, and scaling.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
            self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
            self.scaling_factor = scaling_factor

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_channels, D', H', W').
            """
            x = self.conv_transpose(x)
            x = self.layer_norm(x)
            x = torch.nn.functional.gelu(x)
            x = x * self.scaling_factor
            return x

    batch_size = 32
    in_channels = 32
    out_channels = 64
    D, H, W = 16, 32, 32
    kernel_size = 4
    stride = 2
    padding = 1
    bias = True
    eps = 1e-5
    scaling_factor = 1.0

    def get_inputs():
        return [torch.rand(batch_size, in_channels, D, H, W)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, bias, eps, scaling_factor]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)