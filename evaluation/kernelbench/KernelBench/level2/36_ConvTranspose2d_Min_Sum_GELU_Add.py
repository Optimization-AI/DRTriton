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
    conv_transpose2d = torch.ops.aten.conv_transpose2d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [2, 2], [1, 1], [1, 1])
    min_1 = torch.ops.aten.min.dim(conv_transpose2d, 1, True)
    getitem = operator.getitem(min_1, 0)
    getitem_1 = operator.getitem(min_1, 1)
    sum_1 = torch.ops.aten.sum.dim_IntList(getitem, [2], True)
    gelu = torch.ops.aten.gelu.default(sum_1)
    add = torch.ops.aten.add.Tensor(gelu, p_bias)
    return (add,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A model that performs a convolution transpose, minimum operation, sum operation, GELU activation and addition.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
            self.bias = nn.Parameter(torch.randn(bias_shape))

        def forward(self, x):
            x = self.conv_transpose(x)
            x = torch.min(x, dim=1, keepdim=True)[0]  # Minimum operation along channel dimension
            x = torch.sum(x, dim=2, keepdim=True)  # Sum operation along height dimension
            x = torch.nn.functional.gelu(x)  # GELU activation
            x = x + self.bias
            return x

    batch_size = 16
    in_channels = 64
    out_channels = 128
    height, width = 128, 128
    kernel_size = 3
    stride = 2
    padding = 1
    output_padding = 1
    bias_shape = (1, 1, 1)

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)