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
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [1, 1, 1], [1, 1, 1])
    mean = torch.ops.aten.mean.dim(conv_transpose3d, [2], True)
    add = torch.ops.aten.add.Tensor(mean, p_bias)
    softmax = torch.ops.aten.softmax.int(add, 1)
    tanh = torch.ops.aten.tanh.default(softmax)
    mul = torch.ops.aten.mul.Tensor(tanh, 2.0)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a series of operations:
        1. Transposed 3D convolution
        2. Mean pooling (across depth)
        3. Addition
        4. Softmax (across channels)
        5. Tanh activation
        6. Scaling
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
            self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))  # Broadcastable bias over channels
            self.scaling_factor = scaling_factor

        def forward(self, x):
            x = self.conv_transpose(x)                            # (B, C, D, H, W)
            x = x.mean(dim=2, keepdim=True)                       # Mean pool over depth dim (D)
            x = x + self.bias                                     # Bias add per channel
            x = torch.softmax(x, dim=1)                           # Softmax over channels
            x = torch.tanh(x)                                     # Nonlinearity
            x = x * self.scaling_factor                           # Scaling
            return x

    # === Test config ===
    batch_size = 16
    in_channels  = 16  
    out_channels = 64  
    depth = 32; height = width = 128  
    kernel_size  = 3
    stride       = 1  
    padding = 1
    scaling_factor = 2.0

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, scaling_factor]


    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)