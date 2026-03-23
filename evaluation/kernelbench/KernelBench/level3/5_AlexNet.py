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
    _param_map = {'p_conv1_weight': 'conv1.weight', 'p_conv1_bias': 'conv1.bias', 'p_conv2_weight': 'conv2.weight', 'p_conv2_bias': 'conv2.bias', 'p_conv3_weight': 'conv3.weight', 'p_conv3_bias': 'conv3.bias', 'p_conv4_weight': 'conv4.weight', 'p_conv4_bias': 'conv4.bias', 'p_conv5_weight': 'conv5.weight', 'p_conv5_bias': 'conv5.bias', 'p_fc1_weight': 'fc1.weight', 'p_fc1_bias': 'fc1.bias', 'p_fc2_weight': 'fc2.weight', 'p_fc2_bias': 'fc2.bias', 'p_fc3_weight': 'fc3.weight', 'p_fc3_bias': 'fc3.bias'}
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
        'p_conv1_weight'
        'p_conv1_bias'
        'p_conv2_weight'
        'p_conv2_bias'
        'p_conv3_weight'
        'p_conv3_bias'
        'p_conv4_weight'
        'p_conv4_bias'
        'p_conv5_weight'
        'p_conv5_bias'
        'p_fc1_weight'
        'p_fc1_bias'
        'p_fc2_weight'
        'p_fc2_bias'
        'p_fc3_weight'
        'p_fc3_bias'
        'x'
    """
    p_conv1_weight = ph['p_conv1_weight']
    p_conv1_bias = ph['p_conv1_bias']
    p_conv2_weight = ph['p_conv2_weight']
    p_conv2_bias = ph['p_conv2_bias']
    p_conv3_weight = ph['p_conv3_weight']
    p_conv3_bias = ph['p_conv3_bias']
    p_conv4_weight = ph['p_conv4_weight']
    p_conv4_bias = ph['p_conv4_bias']
    p_conv5_weight = ph['p_conv5_weight']
    p_conv5_bias = ph['p_conv5_bias']
    p_fc1_weight = ph['p_fc1_weight']
    p_fc1_bias = ph['p_fc1_bias']
    p_fc2_weight = ph['p_fc2_weight']
    p_fc2_bias = ph['p_fc2_bias']
    p_fc3_weight = ph['p_fc3_weight']
    p_fc3_bias = ph['p_fc3_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv1_weight, p_conv1_bias, [4, 4], [2, 2])
    relu_ = torch.ops.aten.relu_.default(conv2d)
    max_pool2d = torch.ops.aten.max_pool2d.default(relu_, [3, 3], [2, 2])
    conv2d_1 = torch.ops.aten.conv2d.default(max_pool2d, p_conv2_weight, p_conv2_bias, [1, 1], [2, 2])
    relu__1 = torch.ops.aten.relu_.default(conv2d_1)
    max_pool2d_1 = torch.ops.aten.max_pool2d.default(relu__1, [3, 3], [2, 2])
    conv2d_2 = torch.ops.aten.conv2d.default(max_pool2d_1, p_conv3_weight, p_conv3_bias, [1, 1], [1, 1])
    relu__2 = torch.ops.aten.relu_.default(conv2d_2)
    conv2d_3 = torch.ops.aten.conv2d.default(relu__2, p_conv4_weight, p_conv4_bias, [1, 1], [1, 1])
    relu__3 = torch.ops.aten.relu_.default(conv2d_3)
    conv2d_4 = torch.ops.aten.conv2d.default(relu__3, p_conv5_weight, p_conv5_bias, [1, 1], [1, 1])
    relu__4 = torch.ops.aten.relu_.default(conv2d_4)
    max_pool2d_2 = torch.ops.aten.max_pool2d.default(relu__4, [3, 3], [2, 2])
    flatten = torch.ops.aten.flatten.using_ints(max_pool2d_2, 1)
    linear = torch.ops.aten.linear.default(flatten, p_fc1_weight, p_fc1_bias)
    relu__5 = torch.ops.aten.relu_.default(linear)
    dropout = torch.ops.aten.dropout.default(relu__5, 0.0, True)
    linear_1 = torch.ops.aten.linear.default(dropout, p_fc2_weight, p_fc2_bias)
    relu__6 = torch.ops.aten.relu_.default(linear_1)
    dropout_1 = torch.ops.aten.dropout.default(relu__6, 0.0, True)
    linear_2 = torch.ops.aten.linear.default(dropout_1, p_fc3_weight, p_fc3_bias)
    return (linear_2,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, num_classes=1000):
            """
            :param num_classes: The number of output classes (default is 1000 for ImageNet)
            """
            super(Model, self).__init__()
        
            # First convolutional layer
            self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)
            self.relu1 = nn.ReLU(inplace=True)
            self.maxpool1 = nn.MaxPool2d(kernel_size=3, stride=2)
        
            # Second convolutional layer
            self.conv2 = nn.Conv2d(in_channels=96, out_channels=256, kernel_size=5, padding=2)
            self.relu2 = nn.ReLU(inplace=True)
            self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2)
        
            # Third convolutional layer
            self.conv3 = nn.Conv2d(in_channels=256, out_channels=384, kernel_size=3, padding=1)
            self.relu3 = nn.ReLU(inplace=True)
        
            # Fourth convolutional layer
            self.conv4 = nn.Conv2d(in_channels=384, out_channels=384, kernel_size=3, padding=1)
            self.relu4 = nn.ReLU(inplace=True)
        
            # Fifth convolutional layer
            self.conv5 = nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, padding=1)
            self.relu5 = nn.ReLU(inplace=True)
            self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2)
        
            # Fully connected layers
            self.fc1 = nn.Linear(in_features=256 * 6 * 6, out_features=4096)
            self.relu6 = nn.ReLU(inplace=True)
            self.dropout1 = nn.Dropout(p=0.0)
        
            self.fc2 = nn.Linear(in_features=4096, out_features=4096)
            self.relu7 = nn.ReLU(inplace=True)
            self.dropout2 = nn.Dropout(p=0.0)
        
            self.fc3 = nn.Linear(in_features=4096, out_features=num_classes)
    
        def forward(self, x):
            """
            :param x: The input tensor, shape (batch_size, 3, 224, 224)
            :return: The output tensor, shape (batch_size, num_classes)
            """
            x = self.conv1(x)
            x = self.relu1(x)
            x = self.maxpool1(x)
        
            x = self.conv2(x)
            x = self.relu2(x)
            x = self.maxpool2(x)
        
            x = self.conv3(x)
            x = self.relu3(x)
        
            x = self.conv4(x)
            x = self.relu4(x)
        
            x = self.conv5(x)
            x = self.relu5(x)
            x = self.maxpool3(x)
        
            x = torch.flatten(x, 1)
        
            x = self.fc1(x)
            x = self.relu6(x)
            x = self.dropout1(x)
        
            x = self.fc2(x)
            x = self.relu7(x)
            x = self.dropout2(x)
        
            x = self.fc3(x)
        
            return x

    # Test code
    batch_size = 1024
    num_classes = 1000

    def get_inputs():
        return [torch.rand(batch_size, 3, 224, 224)]

    def get_init_inputs():
        return [num_classes]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)