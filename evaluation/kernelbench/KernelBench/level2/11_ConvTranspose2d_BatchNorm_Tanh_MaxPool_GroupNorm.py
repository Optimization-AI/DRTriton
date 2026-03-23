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
    _param_map = {'p_conv_transpose_weight': 'conv_transpose.weight', 'p_conv_transpose_bias': 'conv_transpose.bias', 'p_batch_norm_weight': 'batch_norm.weight', 'p_batch_norm_bias': 'batch_norm.bias', 'p_group_norm_weight': 'group_norm.weight', 'p_group_norm_bias': 'group_norm.bias'}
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
        'p_group_norm_weight'
        'p_group_norm_bias'
        'b_batch_norm_running_mean'
        'b_batch_norm_running_var'
        'b_batch_norm_num_batches_tracked'
        'x'
    """
    p_conv_transpose_weight = ph['p_conv_transpose_weight']
    p_conv_transpose_bias = ph['p_conv_transpose_bias']
    p_batch_norm_weight = ph['p_batch_norm_weight']
    p_batch_norm_bias = ph['p_batch_norm_bias']
    p_group_norm_weight = ph['p_group_norm_weight']
    p_group_norm_bias = ph['p_group_norm_bias']
    b_batch_norm_running_mean = ph['b_batch_norm_running_mean']
    b_batch_norm_running_var = ph['b_batch_norm_running_var']
    b_batch_norm_num_batches_tracked = ph['b_batch_norm_num_batches_tracked']
    x = ph['x']
    conv_transpose2d = torch.ops.aten.conv_transpose2d.input(x, p_conv_transpose_weight, p_conv_transpose_bias, [1, 1], [1, 1])
    add_ = torch.ops.aten.add_.Tensor(b_batch_norm_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv_transpose2d, p_batch_norm_weight, p_batch_norm_bias, b_batch_norm_running_mean, b_batch_norm_running_var, True, 0.1, 1e-05, True)
    tanh = torch.ops.aten.tanh.default(batch_norm)
    max_pool2d = torch.ops.aten.max_pool2d.default(tanh, [2, 2], [2, 2])
    group_norm = torch.ops.aten.group_norm.default(max_pool2d, 8, p_group_norm_weight, p_group_norm_bias)
    return (group_norm,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a transposed convolution, batch normalization, tanh activation, max pooling, and group normalization.
        """
        def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
            super(Model, self).__init__()
            self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
            self.batch_norm = nn.BatchNorm2d(out_channels)
            self.tanh = nn.Tanh()
            self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

        def forward(self, x):
            x = self.conv_transpose(x)
            x = self.batch_norm(x)
            x = self.tanh(x)
            x = self.max_pool(x)
            x = self.group_norm(x)
            return x

    batch_size = 512
    in_channels  = 64  
    out_channels = 128  
    height = width = 2048  
    kernel_size  = 5
    stride       = 1  
    padding      = 1
    groups       = 8
    num_groups   = 8
    height, width = 32, 32

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, groups, num_groups]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)