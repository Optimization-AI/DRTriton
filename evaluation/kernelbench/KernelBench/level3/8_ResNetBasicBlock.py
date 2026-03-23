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
    _param_map = {'p_conv1_weight': 'conv1.weight', 'p_bn1_weight': 'bn1.weight', 'p_bn1_bias': 'bn1.bias', 'p_conv2_weight': 'conv2.weight', 'p_bn2_weight': 'bn2.weight', 'p_bn2_bias': 'bn2.bias', 'p_downsample_0_weight': 'downsample.0.weight', 'p_downsample_1_weight': 'downsample.1.weight', 'p_downsample_1_bias': 'downsample.1.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_bn1_running_mean': 'bn1.running_mean', 'b_bn1_running_var': 'bn1.running_var', 'b_bn1_num_batches_tracked': 'bn1.num_batches_tracked', 'b_bn2_running_mean': 'bn2.running_mean', 'b_bn2_running_var': 'bn2.running_var', 'b_bn2_num_batches_tracked': 'bn2.num_batches_tracked', 'b_downsample_1_running_mean': 'downsample.1.running_mean', 'b_downsample_1_running_var': 'downsample.1.running_var', 'b_downsample_1_num_batches_tracked': 'downsample.1.num_batches_tracked'}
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
        'p_conv1_weight'
        'p_bn1_weight'
        'p_bn1_bias'
        'p_conv2_weight'
        'p_bn2_weight'
        'p_bn2_bias'
        'p_downsample_0_weight'
        'p_downsample_1_weight'
        'p_downsample_1_bias'
        'b_bn1_running_mean'
        'b_bn1_running_var'
        'b_bn1_num_batches_tracked'
        'b_bn2_running_mean'
        'b_bn2_running_var'
        'b_bn2_num_batches_tracked'
        'b_downsample_1_running_mean'
        'b_downsample_1_running_var'
        'b_downsample_1_num_batches_tracked'
        'x'
    """
    p_conv1_weight = ph['p_conv1_weight']
    p_bn1_weight = ph['p_bn1_weight']
    p_bn1_bias = ph['p_bn1_bias']
    p_conv2_weight = ph['p_conv2_weight']
    p_bn2_weight = ph['p_bn2_weight']
    p_bn2_bias = ph['p_bn2_bias']
    p_downsample_0_weight = ph['p_downsample_0_weight']
    p_downsample_1_weight = ph['p_downsample_1_weight']
    p_downsample_1_bias = ph['p_downsample_1_bias']
    b_bn1_running_mean = ph['b_bn1_running_mean']
    b_bn1_running_var = ph['b_bn1_running_var']
    b_bn1_num_batches_tracked = ph['b_bn1_num_batches_tracked']
    b_bn2_running_mean = ph['b_bn2_running_mean']
    b_bn2_running_var = ph['b_bn2_running_var']
    b_bn2_num_batches_tracked = ph['b_bn2_num_batches_tracked']
    b_downsample_1_running_mean = ph['b_downsample_1_running_mean']
    b_downsample_1_running_var = ph['b_downsample_1_running_var']
    b_downsample_1_num_batches_tracked = ph['b_downsample_1_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv1_weight, None, [1, 1], [1, 1])
    add_ = torch.ops.aten.add_.Tensor(b_bn1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_bn1_weight, p_bn1_bias, b_bn1_running_mean, b_bn1_running_var, True, 0.1, 1e-05, True)
    relu_ = torch.ops.aten.relu_.default(batch_norm)
    conv2d_1 = torch.ops.aten.conv2d.default(relu_, p_conv2_weight, None, [1, 1], [1, 1])
    add__1 = torch.ops.aten.add_.Tensor(b_bn2_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_bn2_weight, p_bn2_bias, b_bn2_running_mean, b_bn2_running_var, True, 0.1, 1e-05, True)
    conv2d_2 = torch.ops.aten.conv2d.default(x, p_downsample_0_weight)
    add__2 = torch.ops.aten.add_.Tensor(b_downsample_1_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_downsample_1_weight, p_downsample_1_bias, b_downsample_1_running_mean, b_downsample_1_running_var, True, 0.1, 1e-05, True)
    add__3 = torch.ops.aten.add_.Tensor(batch_norm_1, batch_norm_2)
    relu__1 = torch.ops.aten.relu_.default(add__3)
    return (relu__1,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        expansion = 1

        def __init__(self, in_channels, out_channels, stride=1):
            """
            :param in_channels: Number of input channels
            :param out_channels: Number of output channels
            :param stride: Stride for the first convolutional layer
            :param downsample: Downsample layer for the shortcut connection
            """
            super(Model, self).__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion),
            )
            self.stride = stride

        def forward(self, x):
            """
            :param x: Input tensor, shape (batch_size, in_channels, height, width)
            :return: Output tensor, shape (batch_size, out_channels, height, width)
            """
            identity = x

            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)

            out = self.conv2(out)
            out = self.bn2(out)

            if self.downsample is not None:
                identity = self.downsample(x)

            out += identity
            out = self.relu(out)

            return out
    
    # Test code
    in_channels = 3
    out_channels = 64
    stride = 1
    batch_size = 10
    num_classes = 1000

    def get_inputs():
        return [torch.rand(batch_size, in_channels, 224, 224)]

    def get_init_inputs():
        return [in_channels, out_channels, stride]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)