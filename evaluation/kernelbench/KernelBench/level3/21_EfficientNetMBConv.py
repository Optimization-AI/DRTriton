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
    _param_map = {'p_expand_conv_0_weight': 'expand_conv.0.weight', 'p_expand_conv_1_weight': 'expand_conv.1.weight', 'p_expand_conv_1_bias': 'expand_conv.1.bias', 'p_depthwise_conv_0_weight': 'depthwise_conv.0.weight', 'p_depthwise_conv_1_weight': 'depthwise_conv.1.weight', 'p_depthwise_conv_1_bias': 'depthwise_conv.1.bias', 'p_project_conv_0_weight': 'project_conv.0.weight', 'p_project_conv_1_weight': 'project_conv.1.weight', 'p_project_conv_1_bias': 'project_conv.1.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_expand_conv_1_running_mean': 'expand_conv.1.running_mean', 'b_expand_conv_1_running_var': 'expand_conv.1.running_var', 'b_expand_conv_1_num_batches_tracked': 'expand_conv.1.num_batches_tracked', 'b_depthwise_conv_1_running_mean': 'depthwise_conv.1.running_mean', 'b_depthwise_conv_1_running_var': 'depthwise_conv.1.running_var', 'b_depthwise_conv_1_num_batches_tracked': 'depthwise_conv.1.num_batches_tracked', 'b_project_conv_1_running_mean': 'project_conv.1.running_mean', 'b_project_conv_1_running_var': 'project_conv.1.running_var', 'b_project_conv_1_num_batches_tracked': 'project_conv.1.num_batches_tracked'}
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
        'p_expand_conv_0_weight'
        'p_expand_conv_1_weight'
        'p_expand_conv_1_bias'
        'p_depthwise_conv_0_weight'
        'p_depthwise_conv_1_weight'
        'p_depthwise_conv_1_bias'
        'p_project_conv_0_weight'
        'p_project_conv_1_weight'
        'p_project_conv_1_bias'
        'b_expand_conv_1_running_mean'
        'b_expand_conv_1_running_var'
        'b_expand_conv_1_num_batches_tracked'
        'b_depthwise_conv_1_running_mean'
        'b_depthwise_conv_1_running_var'
        'b_depthwise_conv_1_num_batches_tracked'
        'b_project_conv_1_running_mean'
        'b_project_conv_1_running_var'
        'b_project_conv_1_num_batches_tracked'
        'x'
    """
    p_expand_conv_0_weight = ph['p_expand_conv_0_weight']
    p_expand_conv_1_weight = ph['p_expand_conv_1_weight']
    p_expand_conv_1_bias = ph['p_expand_conv_1_bias']
    p_depthwise_conv_0_weight = ph['p_depthwise_conv_0_weight']
    p_depthwise_conv_1_weight = ph['p_depthwise_conv_1_weight']
    p_depthwise_conv_1_bias = ph['p_depthwise_conv_1_bias']
    p_project_conv_0_weight = ph['p_project_conv_0_weight']
    p_project_conv_1_weight = ph['p_project_conv_1_weight']
    p_project_conv_1_bias = ph['p_project_conv_1_bias']
    b_expand_conv_1_running_mean = ph['b_expand_conv_1_running_mean']
    b_expand_conv_1_running_var = ph['b_expand_conv_1_running_var']
    b_expand_conv_1_num_batches_tracked = ph['b_expand_conv_1_num_batches_tracked']
    b_depthwise_conv_1_running_mean = ph['b_depthwise_conv_1_running_mean']
    b_depthwise_conv_1_running_var = ph['b_depthwise_conv_1_running_var']
    b_depthwise_conv_1_num_batches_tracked = ph['b_depthwise_conv_1_num_batches_tracked']
    b_project_conv_1_running_mean = ph['b_project_conv_1_running_mean']
    b_project_conv_1_running_var = ph['b_project_conv_1_running_var']
    b_project_conv_1_num_batches_tracked = ph['b_project_conv_1_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_expand_conv_0_weight)
    add_ = torch.ops.aten.add_.Tensor(b_expand_conv_1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_expand_conv_1_weight, p_expand_conv_1_bias, b_expand_conv_1_running_mean, b_expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh_ = torch.ops.aten.hardtanh_.default(batch_norm, 0.0, 6.0)
    conv2d_1 = torch.ops.aten.conv2d.default(hardtanh_, p_depthwise_conv_0_weight, None, [2, 2], [2, 2], [1, 1], 672)
    add__1 = torch.ops.aten.add_.Tensor(b_depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_depthwise_conv_1_weight, p_depthwise_conv_1_bias, b_depthwise_conv_1_running_mean, b_depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__1 = torch.ops.aten.hardtanh_.default(batch_norm_1, 0.0, 6.0)
    conv2d_2 = torch.ops.aten.conv2d.default(hardtanh__1, p_project_conv_0_weight)
    add__2 = torch.ops.aten.add_.Tensor(b_project_conv_1_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_project_conv_1_weight, p_project_conv_1_bias, b_project_conv_1_running_mean, b_project_conv_1_running_var, True, 0.1, 1e-05, True)
    return (batch_norm_2,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
            """
            MBConv block implementation.

            :param in_channels: Number of input channels.
            :param out_channels: Number of output channels.
            :param kernel_size: Kernel size for the depthwise convolution.
            :param stride: Stride for the depthwise convolution.
            :param expand_ratio: Expansion ratio for the intermediate channels.
            """
            super(Model, self).__init__()
        
            self.use_residual = (stride == 1 and in_channels == out_channels)
            hidden_dim = in_channels * expand_ratio
        
            if expand_ratio != 1:
                self.expand_conv = nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True)
                )
        
            self.depthwise_conv = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, padding=(kernel_size-1)//2, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            )
        
            self.project_conv = nn.Sequential(
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
        def forward(self, x):
            """
            Forward pass of the MBConv block.

            :param x: The input tensor, shape (batch_size, in_channels, H, W)
            :return: The output tensor, shape (batch_size, out_channels, H', W')
            """
            identity = x
        
            if hasattr(self, 'expand_conv'):
                x = self.expand_conv(x)
        
            x = self.depthwise_conv(x)
            x = self.project_conv(x)
        
            if self.use_residual:
                x += identity
        
            return x

    # Test code
    batch_size = 10
    in_channels = 112
    out_channels = 192
    kernel_size = 5
    stride = 2
    expand_ratio = 6

    def get_inputs():
        return [torch.rand(batch_size, in_channels, 224, 224)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, expand_ratio]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)