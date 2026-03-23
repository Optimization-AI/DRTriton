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
    _param_map = {'p_features_0_weight': 'features.0.weight', 'p_features_0_bias': 'features.0.bias', 'p_features_2_weight': 'features.2.weight', 'p_features_2_bias': 'features.2.bias', 'p_features_5_weight': 'features.5.weight', 'p_features_5_bias': 'features.5.bias', 'p_features_7_weight': 'features.7.weight', 'p_features_7_bias': 'features.7.bias', 'p_features_10_weight': 'features.10.weight', 'p_features_10_bias': 'features.10.bias', 'p_features_12_weight': 'features.12.weight', 'p_features_12_bias': 'features.12.bias', 'p_features_14_weight': 'features.14.weight', 'p_features_14_bias': 'features.14.bias', 'p_features_17_weight': 'features.17.weight', 'p_features_17_bias': 'features.17.bias', 'p_features_19_weight': 'features.19.weight', 'p_features_19_bias': 'features.19.bias', 'p_features_21_weight': 'features.21.weight', 'p_features_21_bias': 'features.21.bias', 'p_features_24_weight': 'features.24.weight', 'p_features_24_bias': 'features.24.bias', 'p_features_26_weight': 'features.26.weight', 'p_features_26_bias': 'features.26.bias', 'p_features_28_weight': 'features.28.weight', 'p_features_28_bias': 'features.28.bias', 'p_classifier_0_weight': 'classifier.0.weight', 'p_classifier_0_bias': 'classifier.0.bias', 'p_classifier_3_weight': 'classifier.3.weight', 'p_classifier_3_bias': 'classifier.3.bias', 'p_classifier_6_weight': 'classifier.6.weight', 'p_classifier_6_bias': 'classifier.6.bias'}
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
        'p_features_0_weight'
        'p_features_0_bias'
        'p_features_2_weight'
        'p_features_2_bias'
        'p_features_5_weight'
        'p_features_5_bias'
        'p_features_7_weight'
        'p_features_7_bias'
        'p_features_10_weight'
        'p_features_10_bias'
        'p_features_12_weight'
        'p_features_12_bias'
        'p_features_14_weight'
        'p_features_14_bias'
        'p_features_17_weight'
        'p_features_17_bias'
        'p_features_19_weight'
        'p_features_19_bias'
        'p_features_21_weight'
        'p_features_21_bias'
        'p_features_24_weight'
        'p_features_24_bias'
        'p_features_26_weight'
        'p_features_26_bias'
        'p_features_28_weight'
        'p_features_28_bias'
        'p_classifier_0_weight'
        'p_classifier_0_bias'
        'p_classifier_3_weight'
        'p_classifier_3_bias'
        'p_classifier_6_weight'
        'p_classifier_6_bias'
        'x'
    """
    p_features_0_weight = ph['p_features_0_weight']
    p_features_0_bias = ph['p_features_0_bias']
    p_features_2_weight = ph['p_features_2_weight']
    p_features_2_bias = ph['p_features_2_bias']
    p_features_5_weight = ph['p_features_5_weight']
    p_features_5_bias = ph['p_features_5_bias']
    p_features_7_weight = ph['p_features_7_weight']
    p_features_7_bias = ph['p_features_7_bias']
    p_features_10_weight = ph['p_features_10_weight']
    p_features_10_bias = ph['p_features_10_bias']
    p_features_12_weight = ph['p_features_12_weight']
    p_features_12_bias = ph['p_features_12_bias']
    p_features_14_weight = ph['p_features_14_weight']
    p_features_14_bias = ph['p_features_14_bias']
    p_features_17_weight = ph['p_features_17_weight']
    p_features_17_bias = ph['p_features_17_bias']
    p_features_19_weight = ph['p_features_19_weight']
    p_features_19_bias = ph['p_features_19_bias']
    p_features_21_weight = ph['p_features_21_weight']
    p_features_21_bias = ph['p_features_21_bias']
    p_features_24_weight = ph['p_features_24_weight']
    p_features_24_bias = ph['p_features_24_bias']
    p_features_26_weight = ph['p_features_26_weight']
    p_features_26_bias = ph['p_features_26_bias']
    p_features_28_weight = ph['p_features_28_weight']
    p_features_28_bias = ph['p_features_28_bias']
    p_classifier_0_weight = ph['p_classifier_0_weight']
    p_classifier_0_bias = ph['p_classifier_0_bias']
    p_classifier_3_weight = ph['p_classifier_3_weight']
    p_classifier_3_bias = ph['p_classifier_3_bias']
    p_classifier_6_weight = ph['p_classifier_6_weight']
    p_classifier_6_bias = ph['p_classifier_6_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_features_0_weight, p_features_0_bias, [1, 1], [1, 1])
    relu_ = torch.ops.aten.relu_.default(conv2d)
    conv2d_1 = torch.ops.aten.conv2d.default(relu_, p_features_2_weight, p_features_2_bias, [1, 1], [1, 1])
    relu__1 = torch.ops.aten.relu_.default(conv2d_1)
    max_pool2d = torch.ops.aten.max_pool2d.default(relu__1, [2, 2], [2, 2])
    conv2d_2 = torch.ops.aten.conv2d.default(max_pool2d, p_features_5_weight, p_features_5_bias, [1, 1], [1, 1])
    relu__2 = torch.ops.aten.relu_.default(conv2d_2)
    conv2d_3 = torch.ops.aten.conv2d.default(relu__2, p_features_7_weight, p_features_7_bias, [1, 1], [1, 1])
    relu__3 = torch.ops.aten.relu_.default(conv2d_3)
    max_pool2d_1 = torch.ops.aten.max_pool2d.default(relu__3, [2, 2], [2, 2])
    conv2d_4 = torch.ops.aten.conv2d.default(max_pool2d_1, p_features_10_weight, p_features_10_bias, [1, 1], [1, 1])
    relu__4 = torch.ops.aten.relu_.default(conv2d_4)
    conv2d_5 = torch.ops.aten.conv2d.default(relu__4, p_features_12_weight, p_features_12_bias, [1, 1], [1, 1])
    relu__5 = torch.ops.aten.relu_.default(conv2d_5)
    conv2d_6 = torch.ops.aten.conv2d.default(relu__5, p_features_14_weight, p_features_14_bias, [1, 1], [1, 1])
    relu__6 = torch.ops.aten.relu_.default(conv2d_6)
    max_pool2d_2 = torch.ops.aten.max_pool2d.default(relu__6, [2, 2], [2, 2])
    conv2d_7 = torch.ops.aten.conv2d.default(max_pool2d_2, p_features_17_weight, p_features_17_bias, [1, 1], [1, 1])
    relu__7 = torch.ops.aten.relu_.default(conv2d_7)
    conv2d_8 = torch.ops.aten.conv2d.default(relu__7, p_features_19_weight, p_features_19_bias, [1, 1], [1, 1])
    relu__8 = torch.ops.aten.relu_.default(conv2d_8)
    conv2d_9 = torch.ops.aten.conv2d.default(relu__8, p_features_21_weight, p_features_21_bias, [1, 1], [1, 1])
    relu__9 = torch.ops.aten.relu_.default(conv2d_9)
    max_pool2d_3 = torch.ops.aten.max_pool2d.default(relu__9, [2, 2], [2, 2])
    conv2d_10 = torch.ops.aten.conv2d.default(max_pool2d_3, p_features_24_weight, p_features_24_bias, [1, 1], [1, 1])
    relu__10 = torch.ops.aten.relu_.default(conv2d_10)
    conv2d_11 = torch.ops.aten.conv2d.default(relu__10, p_features_26_weight, p_features_26_bias, [1, 1], [1, 1])
    relu__11 = torch.ops.aten.relu_.default(conv2d_11)
    conv2d_12 = torch.ops.aten.conv2d.default(relu__11, p_features_28_weight, p_features_28_bias, [1, 1], [1, 1])
    relu__12 = torch.ops.aten.relu_.default(conv2d_12)
    max_pool2d_4 = torch.ops.aten.max_pool2d.default(relu__12, [2, 2], [2, 2])
    flatten = torch.ops.aten.flatten.using_ints(max_pool2d_4, 1)
    linear = torch.ops.aten.linear.default(flatten, p_classifier_0_weight, p_classifier_0_bias)
    relu__13 = torch.ops.aten.relu_.default(linear)
    dropout = torch.ops.aten.dropout.default(relu__13, 0.0, True)
    linear_1 = torch.ops.aten.linear.default(dropout, p_classifier_3_weight, p_classifier_3_bias)
    relu__14 = torch.ops.aten.relu_.default(linear_1)
    dropout_1 = torch.ops.aten.dropout.default(relu__14, 0.0, True)
    linear_2 = torch.ops.aten.linear.default(dropout_1, p_classifier_6_weight, p_classifier_6_bias)
    return (linear_2,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, num_classes=1000):
            """
            Initialize the VGG16 model.
        
            :param num_classes: The number of output classes (default is 1000 for ImageNet)
            """
            super(Model, self).__init__()
        
            # VGG16 architecture: 5 blocks of convolutional layers followed by max pooling
            self.features = nn.Sequential(
                # Block 1
                nn.Conv2d(3, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            
                # Block 2
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            
                # Block 3
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            
                # Block 4
                nn.Conv2d(256, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            
                # Block 5
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            )
        
            # Fully connected layers
            self.classifier = nn.Sequential(
                nn.Linear(512 * 7 * 7, 4096),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.0),
                nn.Linear(4096, 4096),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.0),
                nn.Linear(4096, num_classes)
            )
    
        def forward(self, x):
            """
            Forward pass of the VGG16 model.
        
            :param x: The input tensor, shape (batch_size, 3, 224, 224)
            :return: The output tensor, shape (batch_size, num_classes)
            """
            x = self.features(x)
            x = torch.flatten(x, 1)
            x = self.classifier(x)
            return x

    # Test code
    batch_size = 10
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