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
    _param_map = {'p_conv_transpose_weight': 'conv_transpose.weight', 'p_conv_transpose_bias': 'conv_transpose.bias', 'p_batch_norm_weight': 'batch_norm.weight', 'p_batch_norm_bias': 'batch_norm.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_batch_norm_running_mean': 'batch_norm.running_mean', 'b_batch_norm_running_var': 'batch_norm.running_var', 'b_batch_norm_num_batches_tracked': 'batch_norm.num_batches_tracked'}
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
        'p_batch_norm_weight'
        'p_batch_norm_bias'
        'b_batch_norm_running_mean'
        'b_batch_norm_running_var'
        'b_batch_norm_num_batches_tracked'
        'x'
    """
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    p_batch_norm_weight = ph['p_batch_norm_weight']
    p_batch_norm_bias = ph['p_batch_norm_bias']
    b_batch_norm_running_mean = ph['b_batch_norm_running_mean']
    b_batch_norm_running_var = ph['b_batch_norm_running_var']
    b_batch_norm_num_batches_tracked = ph['b_batch_norm_num_batches_tracked']
    x = ph['x']
    conv_transpose3d = torch.ops.aten.conv_transpose3d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [2, 2, 2], [1, 1, 1])
    add_ = torch.ops.aten.add_.Tensor(b_batch_norm_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv_transpose3d, p_batch_norm_weight, p_batch_norm_bias, b_batch_norm_running_mean, b_batch_norm_running_var, True, 0.1, 1e-05, True)
    mean = torch.ops.aten.mean.dim(batch_norm, [2, 3, 4], True)
    sub = torch.ops.aten.sub.Tensor(batch_norm, mean)
    return (sub,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A 3D convolutional transpose layer followed by Batch Normalization and subtraction.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
            self.batch_norm = nn.BatchNorm3d(out_channels)

        def forward(self, x):
            x = self.conv_transpose(x)
            x = self.batch_norm(x)
            x = x - torch.mean(x, dim=(2, 3, 4), keepdim=True)  # Subtract mean along spatial dimensions
            return x

    batch_size = 16
    in_channels = 16
    out_channels = 32
    depth, height, width = 16, 32, 32
    kernel_size = 3
    stride = 2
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