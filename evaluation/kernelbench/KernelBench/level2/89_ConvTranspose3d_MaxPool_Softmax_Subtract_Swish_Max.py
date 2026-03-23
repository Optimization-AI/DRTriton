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
    _param_map = {'p_subtract': 'subtract', 'p_conv_transpose_weight': 'conv_transpose.weight', 'p_conv_transpose_bias': 'conv_transpose.bias'}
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
        'p_subtract'
        'p_conv_transpose_weight'
        'p_conv_transpose_bias'
        'x'
    """
    p_subtract = ph['p_subtract']
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    x = ph['x']
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [2, 2, 2], [1, 1, 1], [1, 1, 1])
    max_pool3d = torch.ops.aten.max_pool3d.default(conv_transpose3d, [2, 2, 2], [2, 2, 2])
    softmax = torch.ops.aten.softmax.int(max_pool3d, 1)
    view = torch.ops.aten.view.default(p_subtract, [1, -1, 1, 1, 1])
    sub = torch.ops.aten.sub.Tensor(softmax, view)
    sigmoid = torch.ops.aten.sigmoid.default(sub)
    mul = torch.ops.aten.mul.Tensor(sigmoid, sub)
    max_1 = torch.ops.aten.max.dim(mul, 1)
    getitem = operator.getitem(max_1, 0)
    getitem_1 = operator.getitem(max_1, 1)
    return (getitem,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that performs a sequence of operations:
            - ConvTranspose3d
            - MaxPool3d
            - Softmax
            - Subtract
            - Swish
            - Max
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
            self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
            self.subtract = nn.Parameter(torch.randn(out_channels)) # Assuming subtraction is element-wise across channels

        def forward(self, x):
            x = self.conv_transpose(x)
            x = self.max_pool(x)
            x = torch.softmax(x, dim=1) # Apply softmax across channels (dim=1)
            x = x - self.subtract.view(1, -1, 1, 1, 1) # Subtract across channels
            x = torch.sigmoid(x) * x # Swish activation
            x = torch.max(x, dim=1)[0] # Max pooling across channels
            return x

    batch_size = 128
    in_channels = 3
    out_channels = 16
    depth, height, width = 16, 32, 32
    kernel_size = 3
    stride = 2
    padding = 1
    output_padding = 1
    pool_kernel_size = 2
    pool_stride = 2
    pool_padding = 0

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)