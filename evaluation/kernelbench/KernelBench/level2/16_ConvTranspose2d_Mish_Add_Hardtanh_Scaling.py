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
    _param_map = {'p_conv_transpose_weight': 'conv_transpose.weight', 'p_conv_transpose_bias': 'conv_transpose.bias'}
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
        'x'
    """
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    x = ph['x']
    conv_transpose2d = torch.ops.aten.conv_transpose2d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [2, 2], [1, 1], [1, 1])
    mish = torch.ops.aten.mish.default(conv_transpose2d)
    add = torch.ops.aten.add.Tensor(mish, 0.5)
    hardtanh = torch.ops.aten.hardtanh.default(add)
    mul = torch.ops.aten.mul.Tensor(hardtanh, 2)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a transposed convolution, applies Mish activation, adds a value, 
        applies Hardtanh activation, and scales the output.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
            self.add_value = add_value
            self.scale = scale

        def forward(self, x):
            x = self.conv_transpose(x)
            x = torch.nn.functional.mish(x) # Mish activation
            x = x + self.add_value
            x = torch.nn.functional.hardtanh(x, min_val=-1, max_val=1) # Hardtanh activation
            x = x * self.scale # Scaling
            return x

    batch_size = 128
    in_channels  = 64  
    out_channels = 64  
    height = width = 128  
    kernel_size  = 3
    stride       = 2  
    padding      = 1
    output_padding = 1
    add_value = 0.5
    scale = 2

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)