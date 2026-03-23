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
    _param_map = {'p_conv1_weight': 'conv1.weight', 'p_bn1_weight': 'bn1.weight', 'p_bn1_bias': 'bn1.bias', 'p_conv2_weight': 'conv2.weight', 'p_bn2_weight': 'bn2.weight', 'p_bn2_bias': 'bn2.bias', 'p_conv3_weight': 'conv3.weight', 'p_bn3_weight': 'bn3.weight', 'p_bn3_bias': 'bn3.bias', 'p_shortcut_0_weight': 'shortcut.0.weight', 'p_shortcut_1_weight': 'shortcut.1.weight', 'p_shortcut_1_bias': 'shortcut.1.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_bn1_running_mean': 'bn1.running_mean', 'b_bn1_running_var': 'bn1.running_var', 'b_bn1_num_batches_tracked': 'bn1.num_batches_tracked', 'b_bn2_running_mean': 'bn2.running_mean', 'b_bn2_running_var': 'bn2.running_var', 'b_bn2_num_batches_tracked': 'bn2.num_batches_tracked', 'b_bn3_running_mean': 'bn3.running_mean', 'b_bn3_running_var': 'bn3.running_var', 'b_bn3_num_batches_tracked': 'bn3.num_batches_tracked', 'b_shortcut_1_running_mean': 'shortcut.1.running_mean', 'b_shortcut_1_running_var': 'shortcut.1.running_var', 'b_shortcut_1_num_batches_tracked': 'shortcut.1.num_batches_tracked'}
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
        'p_conv3_weight'
        'p_bn3_weight'
        'p_bn3_bias'
        'p_shortcut_0_weight'
        'p_shortcut_1_weight'
        'p_shortcut_1_bias'
        'b_bn1_running_mean'
        'b_bn1_running_var'
        'b_bn1_num_batches_tracked'
        'b_bn2_running_mean'
        'b_bn2_running_var'
        'b_bn2_num_batches_tracked'
        'b_bn3_running_mean'
        'b_bn3_running_var'
        'b_bn3_num_batches_tracked'
        'b_shortcut_1_running_mean'
        'b_shortcut_1_running_var'
        'b_shortcut_1_num_batches_tracked'
        'x'
    """
    p_conv1_weight = ph['p_conv1_weight']
    p_bn1_weight = ph['p_bn1_weight']
    p_bn1_bias = ph['p_bn1_bias']
    p_conv2_weight = ph['p_conv2_weight']
    p_bn2_weight = ph['p_bn2_weight']
    p_bn2_bias = ph['p_bn2_bias']
    p_conv3_weight = ph['p_conv3_weight']
    p_bn3_weight = ph['p_bn3_weight']
    p_bn3_bias = ph['p_bn3_bias']
    p_shortcut_0_weight = ph['p_shortcut_0_weight']
    p_shortcut_1_weight = ph['p_shortcut_1_weight']
    p_shortcut_1_bias = ph['p_shortcut_1_bias']
    b_bn1_running_mean = ph['b_bn1_running_mean']
    b_bn1_running_var = ph['b_bn1_running_var']
    b_bn1_num_batches_tracked = ph['b_bn1_num_batches_tracked']
    b_bn2_running_mean = ph['b_bn2_running_mean']
    b_bn2_running_var = ph['b_bn2_running_var']
    b_bn2_num_batches_tracked = ph['b_bn2_num_batches_tracked']
    b_bn3_running_mean = ph['b_bn3_running_mean']
    b_bn3_running_var = ph['b_bn3_running_var']
    b_bn3_num_batches_tracked = ph['b_bn3_num_batches_tracked']
    b_shortcut_1_running_mean = ph['b_shortcut_1_running_mean']
    b_shortcut_1_running_var = ph['b_shortcut_1_running_var']
    b_shortcut_1_num_batches_tracked = ph['b_shortcut_1_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add_ = torch.ops.aten.add_.Tensor(b_bn1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_bn1_weight, p_bn1_bias, b_bn1_running_mean, b_bn1_running_var, True, 0.1, 1e-05, True)
    relu = torch.ops.aten.relu.default(batch_norm)
    conv2d_1 = torch.ops.aten.conv2d.default(relu, p_conv2_weight, None, [1, 1], [1, 1], [1, 1], 120)
    add__1 = torch.ops.aten.add_.Tensor(b_bn2_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_bn2_weight, p_bn2_bias, b_bn2_running_mean, b_bn2_running_var, True, 0.1, 1e-05, True)
    view = torch.ops.aten.view.default(batch_norm_1, [10, 3, 40, 224, 224])
    transpose = torch.ops.aten.transpose.int(view, 1, 2)
    contiguous = torch.ops.aten.contiguous.default(transpose)
    view_1 = torch.ops.aten.view.default(contiguous, [10, -1, 224, 224])
    conv2d_2 = torch.ops.aten.conv2d.default(view_1, p_conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__2 = torch.ops.aten.add_.Tensor(b_bn3_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_bn3_weight, p_bn3_bias, b_bn3_running_mean, b_bn3_running_var, True, 0.1, 1e-05, True)
    relu_1 = torch.ops.aten.relu.default(batch_norm_2)
    conv2d_3 = torch.ops.aten.conv2d.default(x, p_shortcut_0_weight)
    add__3 = torch.ops.aten.add_.Tensor(b_shortcut_1_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(conv2d_3, p_shortcut_1_weight, p_shortcut_1_bias, b_shortcut_1_running_mean, b_shortcut_1_running_var, True, 0.1, 1e-05, True)
    add__4 = torch.ops.aten.add_.Tensor(relu_1, batch_norm_3)
    return (add__4,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, in_channels, out_channels, groups=3):
            """
            ShuffleNet unit implementation.

            :param in_channels: Number of input channels.
            :param out_channels: Number of output channels.
            :param groups: Number of groups for group convolution.
            """
            super(Model, self).__init__()
        
            # Ensure the output channels are divisible by groups
            assert out_channels % 4 == 0
            mid_channels = out_channels // 4
        
            # First 1x1 group convolution
            self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
            self.bn1 = nn.BatchNorm2d(mid_channels)
        
            # Depthwise 3x3 convolution
            self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1, groups=mid_channels, bias=False)
            self.bn2 = nn.BatchNorm2d(mid_channels)
        
            # Second 1x1 group convolution
            self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
            self.bn3 = nn.BatchNorm2d(out_channels)
        
            # Shuffle operation
            self.shuffle = ChannelShuffle(groups)
        
            # Shortcut connection if input and output channels are the same
            if in_channels == out_channels:
                self.shortcut = nn.Sequential()
            else:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(out_channels)
                )
    
        def forward(self, x):
            """
            Forward pass for ShuffleNet unit.

            :param x: Input tensor, shape (batch_size, in_channels, height, width)
            :return: Output tensor, shape (batch_size, out_channels, height, width)
            """
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out = self.shuffle(out)
            out = F.relu(self.bn3(self.conv3(out)))
        
            out += self.shortcut(x)
            return out

    class ChannelShuffle(nn.Module):
        def __init__(self, groups):
            """
            Channel shuffle operation.

            :param groups: Number of groups for shuffling.
            """
            super(ChannelShuffle, self).__init__()
            self.groups = groups
    
        def forward(self, x):
            """
            Forward pass for channel shuffle.

            :param x: Input tensor, shape (batch_size, channels, height, width)
            :return: Output tensor, shape (batch_size, channels, height, width)
            """
            batch_size, channels, height, width = x.size()
            channels_per_group = channels // self.groups
        
            # Reshape
            x = x.view(batch_size, self.groups, channels_per_group, height, width)
        
            # Transpose
            x = x.transpose(1, 2).contiguous()
        
            # Flatten
            x = x.view(batch_size, -1, height, width)
        
            return x
    
    batch_size = 10
    input_channels = 240
    out_channels = 480
    groups = 3
    height = 224
    width = 224
    num_classes = 1000

    def get_inputs():
        return [torch.rand(batch_size, input_channels, height, width)]

    def get_init_inputs():
        return [input_channels, out_channels, groups]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)