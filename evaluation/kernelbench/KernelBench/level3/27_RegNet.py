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
    _param_map = {'p_feature_extractor_0_0_weight': 'feature_extractor.0.0.weight', 'p_feature_extractor_0_0_bias': 'feature_extractor.0.0.bias', 'p_feature_extractor_0_1_weight': 'feature_extractor.0.1.weight', 'p_feature_extractor_0_1_bias': 'feature_extractor.0.1.bias', 'p_feature_extractor_0_3_weight': 'feature_extractor.0.3.weight', 'p_feature_extractor_0_3_bias': 'feature_extractor.0.3.bias', 'p_feature_extractor_0_4_weight': 'feature_extractor.0.4.weight', 'p_feature_extractor_0_4_bias': 'feature_extractor.0.4.bias', 'p_feature_extractor_1_0_weight': 'feature_extractor.1.0.weight', 'p_feature_extractor_1_0_bias': 'feature_extractor.1.0.bias', 'p_feature_extractor_1_1_weight': 'feature_extractor.1.1.weight', 'p_feature_extractor_1_1_bias': 'feature_extractor.1.1.bias', 'p_feature_extractor_1_3_weight': 'feature_extractor.1.3.weight', 'p_feature_extractor_1_3_bias': 'feature_extractor.1.3.bias', 'p_feature_extractor_1_4_weight': 'feature_extractor.1.4.weight', 'p_feature_extractor_1_4_bias': 'feature_extractor.1.4.bias', 'p_feature_extractor_2_0_weight': 'feature_extractor.2.0.weight', 'p_feature_extractor_2_0_bias': 'feature_extractor.2.0.bias', 'p_feature_extractor_2_1_weight': 'feature_extractor.2.1.weight', 'p_feature_extractor_2_1_bias': 'feature_extractor.2.1.bias', 'p_feature_extractor_2_3_weight': 'feature_extractor.2.3.weight', 'p_feature_extractor_2_3_bias': 'feature_extractor.2.3.bias', 'p_feature_extractor_2_4_weight': 'feature_extractor.2.4.weight', 'p_feature_extractor_2_4_bias': 'feature_extractor.2.4.bias', 'p_fc_weight': 'fc.weight', 'p_fc_bias': 'fc.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_feature_extractor_0_1_running_mean': 'feature_extractor.0.1.running_mean', 'b_feature_extractor_0_1_running_var': 'feature_extractor.0.1.running_var', 'b_feature_extractor_0_1_num_batches_tracked': 'feature_extractor.0.1.num_batches_tracked', 'b_feature_extractor_0_4_running_mean': 'feature_extractor.0.4.running_mean', 'b_feature_extractor_0_4_running_var': 'feature_extractor.0.4.running_var', 'b_feature_extractor_0_4_num_batches_tracked': 'feature_extractor.0.4.num_batches_tracked', 'b_feature_extractor_1_1_running_mean': 'feature_extractor.1.1.running_mean', 'b_feature_extractor_1_1_running_var': 'feature_extractor.1.1.running_var', 'b_feature_extractor_1_1_num_batches_tracked': 'feature_extractor.1.1.num_batches_tracked', 'b_feature_extractor_1_4_running_mean': 'feature_extractor.1.4.running_mean', 'b_feature_extractor_1_4_running_var': 'feature_extractor.1.4.running_var', 'b_feature_extractor_1_4_num_batches_tracked': 'feature_extractor.1.4.num_batches_tracked', 'b_feature_extractor_2_1_running_mean': 'feature_extractor.2.1.running_mean', 'b_feature_extractor_2_1_running_var': 'feature_extractor.2.1.running_var', 'b_feature_extractor_2_1_num_batches_tracked': 'feature_extractor.2.1.num_batches_tracked', 'b_feature_extractor_2_4_running_mean': 'feature_extractor.2.4.running_mean', 'b_feature_extractor_2_4_running_var': 'feature_extractor.2.4.running_var', 'b_feature_extractor_2_4_num_batches_tracked': 'feature_extractor.2.4.num_batches_tracked'}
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
        'p_feature_extractor_0_0_weight'
        'p_feature_extractor_0_0_bias'
        'p_feature_extractor_0_1_weight'
        'p_feature_extractor_0_1_bias'
        'p_feature_extractor_0_3_weight'
        'p_feature_extractor_0_3_bias'
        'p_feature_extractor_0_4_weight'
        'p_feature_extractor_0_4_bias'
        'p_feature_extractor_1_0_weight'
        'p_feature_extractor_1_0_bias'
        'p_feature_extractor_1_1_weight'
        'p_feature_extractor_1_1_bias'
        'p_feature_extractor_1_3_weight'
        'p_feature_extractor_1_3_bias'
        'p_feature_extractor_1_4_weight'
        'p_feature_extractor_1_4_bias'
        'p_feature_extractor_2_0_weight'
        'p_feature_extractor_2_0_bias'
        'p_feature_extractor_2_1_weight'
        'p_feature_extractor_2_1_bias'
        'p_feature_extractor_2_3_weight'
        'p_feature_extractor_2_3_bias'
        'p_feature_extractor_2_4_weight'
        'p_feature_extractor_2_4_bias'
        'p_fc_weight'
        'p_fc_bias'
        'b_feature_extractor_0_1_running_mean'
        'b_feature_extractor_0_1_running_var'
        'b_feature_extractor_0_1_num_batches_tracked'
        'b_feature_extractor_0_4_running_mean'
        'b_feature_extractor_0_4_running_var'
        'b_feature_extractor_0_4_num_batches_tracked'
        'b_feature_extractor_1_1_running_mean'
        'b_feature_extractor_1_1_running_var'
        'b_feature_extractor_1_1_num_batches_tracked'
        'b_feature_extractor_1_4_running_mean'
        'b_feature_extractor_1_4_running_var'
        'b_feature_extractor_1_4_num_batches_tracked'
        'b_feature_extractor_2_1_running_mean'
        'b_feature_extractor_2_1_running_var'
        'b_feature_extractor_2_1_num_batches_tracked'
        'b_feature_extractor_2_4_running_mean'
        'b_feature_extractor_2_4_running_var'
        'b_feature_extractor_2_4_num_batches_tracked'
        'x'
    """
    p_feature_extractor_0_0_weight = ph['p_feature_extractor_0_0_weight']
    p_feature_extractor_0_0_bias = ph['p_feature_extractor_0_0_bias']
    p_feature_extractor_0_1_weight = ph['p_feature_extractor_0_1_weight']
    p_feature_extractor_0_1_bias = ph['p_feature_extractor_0_1_bias']
    p_feature_extractor_0_3_weight = ph['p_feature_extractor_0_3_weight']
    p_feature_extractor_0_3_bias = ph['p_feature_extractor_0_3_bias']
    p_feature_extractor_0_4_weight = ph['p_feature_extractor_0_4_weight']
    p_feature_extractor_0_4_bias = ph['p_feature_extractor_0_4_bias']
    p_feature_extractor_1_0_weight = ph['p_feature_extractor_1_0_weight']
    p_feature_extractor_1_0_bias = ph['p_feature_extractor_1_0_bias']
    p_feature_extractor_1_1_weight = ph['p_feature_extractor_1_1_weight']
    p_feature_extractor_1_1_bias = ph['p_feature_extractor_1_1_bias']
    p_feature_extractor_1_3_weight = ph['p_feature_extractor_1_3_weight']
    p_feature_extractor_1_3_bias = ph['p_feature_extractor_1_3_bias']
    p_feature_extractor_1_4_weight = ph['p_feature_extractor_1_4_weight']
    p_feature_extractor_1_4_bias = ph['p_feature_extractor_1_4_bias']
    p_feature_extractor_2_0_weight = ph['p_feature_extractor_2_0_weight']
    p_feature_extractor_2_0_bias = ph['p_feature_extractor_2_0_bias']
    p_feature_extractor_2_1_weight = ph['p_feature_extractor_2_1_weight']
    p_feature_extractor_2_1_bias = ph['p_feature_extractor_2_1_bias']
    p_feature_extractor_2_3_weight = ph['p_feature_extractor_2_3_weight']
    p_feature_extractor_2_3_bias = ph['p_feature_extractor_2_3_bias']
    p_feature_extractor_2_4_weight = ph['p_feature_extractor_2_4_weight']
    p_feature_extractor_2_4_bias = ph['p_feature_extractor_2_4_bias']
    p_fc_weight = ph['p_fc_weight']
    p_fc_bias = ph['p_fc_bias']
    b_feature_extractor_0_1_running_mean = ph['b_feature_extractor_0_1_running_mean']
    b_feature_extractor_0_1_running_var = ph['b_feature_extractor_0_1_running_var']
    b_feature_extractor_0_1_num_batches_tracked = ph['b_feature_extractor_0_1_num_batches_tracked']
    b_feature_extractor_0_4_running_mean = ph['b_feature_extractor_0_4_running_mean']
    b_feature_extractor_0_4_running_var = ph['b_feature_extractor_0_4_running_var']
    b_feature_extractor_0_4_num_batches_tracked = ph['b_feature_extractor_0_4_num_batches_tracked']
    b_feature_extractor_1_1_running_mean = ph['b_feature_extractor_1_1_running_mean']
    b_feature_extractor_1_1_running_var = ph['b_feature_extractor_1_1_running_var']
    b_feature_extractor_1_1_num_batches_tracked = ph['b_feature_extractor_1_1_num_batches_tracked']
    b_feature_extractor_1_4_running_mean = ph['b_feature_extractor_1_4_running_mean']
    b_feature_extractor_1_4_running_var = ph['b_feature_extractor_1_4_running_var']
    b_feature_extractor_1_4_num_batches_tracked = ph['b_feature_extractor_1_4_num_batches_tracked']
    b_feature_extractor_2_1_running_mean = ph['b_feature_extractor_2_1_running_mean']
    b_feature_extractor_2_1_running_var = ph['b_feature_extractor_2_1_running_var']
    b_feature_extractor_2_1_num_batches_tracked = ph['b_feature_extractor_2_1_num_batches_tracked']
    b_feature_extractor_2_4_running_mean = ph['b_feature_extractor_2_4_running_mean']
    b_feature_extractor_2_4_running_var = ph['b_feature_extractor_2_4_running_var']
    b_feature_extractor_2_4_num_batches_tracked = ph['b_feature_extractor_2_4_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_feature_extractor_0_0_weight, p_feature_extractor_0_0_bias, [1, 1], [1, 1])
    add_ = torch.ops.aten.add_.Tensor(b_feature_extractor_0_1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_feature_extractor_0_1_weight, p_feature_extractor_0_1_bias, b_feature_extractor_0_1_running_mean, b_feature_extractor_0_1_running_var, True, 0.1, 1e-05, True)
    relu = torch.ops.aten.relu.default(batch_norm)
    conv2d_1 = torch.ops.aten.conv2d.default(relu, p_feature_extractor_0_3_weight, p_feature_extractor_0_3_bias, [1, 1], [1, 1])
    add__1 = torch.ops.aten.add_.Tensor(b_feature_extractor_0_4_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_feature_extractor_0_4_weight, p_feature_extractor_0_4_bias, b_feature_extractor_0_4_running_mean, b_feature_extractor_0_4_running_var, True, 0.1, 1e-05, True)
    relu_1 = torch.ops.aten.relu.default(batch_norm_1)
    max_pool2d = torch.ops.aten.max_pool2d.default(relu_1, [2, 2], [2, 2])
    conv2d_2 = torch.ops.aten.conv2d.default(max_pool2d, p_feature_extractor_1_0_weight, p_feature_extractor_1_0_bias, [1, 1], [1, 1])
    add__2 = torch.ops.aten.add_.Tensor(b_feature_extractor_1_1_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_feature_extractor_1_1_weight, p_feature_extractor_1_1_bias, b_feature_extractor_1_1_running_mean, b_feature_extractor_1_1_running_var, True, 0.1, 1e-05, True)
    relu_2 = torch.ops.aten.relu.default(batch_norm_2)
    conv2d_3 = torch.ops.aten.conv2d.default(relu_2, p_feature_extractor_1_3_weight, p_feature_extractor_1_3_bias, [1, 1], [1, 1])
    add__3 = torch.ops.aten.add_.Tensor(b_feature_extractor_1_4_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(conv2d_3, p_feature_extractor_1_4_weight, p_feature_extractor_1_4_bias, b_feature_extractor_1_4_running_mean, b_feature_extractor_1_4_running_var, True, 0.1, 1e-05, True)
    relu_3 = torch.ops.aten.relu.default(batch_norm_3)
    max_pool2d_1 = torch.ops.aten.max_pool2d.default(relu_3, [2, 2], [2, 2])
    conv2d_4 = torch.ops.aten.conv2d.default(max_pool2d_1, p_feature_extractor_2_0_weight, p_feature_extractor_2_0_bias, [1, 1], [1, 1])
    add__4 = torch.ops.aten.add_.Tensor(b_feature_extractor_2_1_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(conv2d_4, p_feature_extractor_2_1_weight, p_feature_extractor_2_1_bias, b_feature_extractor_2_1_running_mean, b_feature_extractor_2_1_running_var, True, 0.1, 1e-05, True)
    relu_4 = torch.ops.aten.relu.default(batch_norm_4)
    conv2d_5 = torch.ops.aten.conv2d.default(relu_4, p_feature_extractor_2_3_weight, p_feature_extractor_2_3_bias, [1, 1], [1, 1])
    add__5 = torch.ops.aten.add_.Tensor(b_feature_extractor_2_4_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(conv2d_5, p_feature_extractor_2_4_weight, p_feature_extractor_2_4_bias, b_feature_extractor_2_4_running_mean, b_feature_extractor_2_4_running_var, True, 0.1, 1e-05, True)
    relu_5 = torch.ops.aten.relu.default(batch_norm_5)
    max_pool2d_2 = torch.ops.aten.max_pool2d.default(relu_5, [2, 2], [2, 2])
    mean = torch.ops.aten.mean.dim(max_pool2d_2, [2, 3])
    linear = torch.ops.aten.linear.default(mean, p_fc_weight, p_fc_bias)
    return (linear,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, input_channels, stages, block_widths, output_classes):
            """
            :param input_channels: int, Number of input channels for the first layer
            :param stages: int, Number of stages in the RegNet architecture
            :param block_widths: List[int], Width (number of channels) for each block in the stages
            :param output_classes: int, Number of output classes for classification
            """
            super(Model, self).__init__()

            self.stages = stages
            self.block_widths = block_widths
        
            layers = []
            current_channels = input_channels
        
            # Construct the stages with their respective blocks
            for i in range(stages):
                layers.append(self._make_stage(current_channels, block_widths[i]))
                current_channels = block_widths[i]
        
            self.feature_extractor = nn.Sequential(*layers)
        
            # Final fully connected layer for classification
            self.fc = nn.Linear(block_widths[-1], output_classes)
    
        def _make_stage(self, in_channels, out_channels):
            """
            Creates a simple block for each stage.
            :param in_channels: int, number of input channels
            :param out_channels: int, number of output channels
            :return: nn.Sequential block with convolutional layers
            """
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2)
            )

        def forward(self, x):
            """
            Forward pass through the RegNet model.
            :param x: torch.Tensor of shape (batch_size, input_channels, height, width)
            :return: torch.Tensor of shape (batch_size, output_classes)
            """
            x = self.feature_extractor(x)
            x = torch.mean(x, dim=[2, 3])  # Global Average Pooling
            x = self.fc(x)
            return x

    # Test code for the RegNet model
    batch_size = 8
    input_channels = 3
    image_height, image_width = 224, 224
    stages = 3
    block_widths = [64, 128, 256]
    output_classes = 10

    def get_inputs():
        """ Generates random input tensor of shape (batch_size, input_channels, height, width) """
        return [torch.rand(batch_size, input_channels, image_height, image_width)]

    def get_init_inputs():
        """ Initializes model parameters """
        return [input_channels, stages, block_widths, output_classes]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)