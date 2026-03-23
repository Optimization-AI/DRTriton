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
    _param_map = {'p_features_0_weight': 'features.0.weight', 'p_features_0_bias': 'features.0.bias', 'p_getattr_l__self___features___3___squeeze_weight': 'features.3.squeeze.weight', 'p_getattr_l__self___features___3___squeeze_bias': 'features.3.squeeze.bias', 'p_getattr_l__self___features___3___expand1x1_weight': 'features.3.expand1x1.weight', 'p_getattr_l__self___features___3___expand1x1_bias': 'features.3.expand1x1.bias', 'p_getattr_l__self___features___3___expand3x3_weight': 'features.3.expand3x3.weight', 'p_getattr_l__self___features___3___expand3x3_bias': 'features.3.expand3x3.bias', 'p_getattr_l__self___features___4___squeeze_weight': 'features.4.squeeze.weight', 'p_getattr_l__self___features___4___squeeze_bias': 'features.4.squeeze.bias', 'p_getattr_l__self___features___4___expand1x1_weight': 'features.4.expand1x1.weight', 'p_getattr_l__self___features___4___expand1x1_bias': 'features.4.expand1x1.bias', 'p_getattr_l__self___features___4___expand3x3_weight': 'features.4.expand3x3.weight', 'p_getattr_l__self___features___4___expand3x3_bias': 'features.4.expand3x3.bias', 'p_getattr_l__self___features___5___squeeze_weight': 'features.5.squeeze.weight', 'p_getattr_l__self___features___5___squeeze_bias': 'features.5.squeeze.bias', 'p_getattr_l__self___features___5___expand1x1_weight': 'features.5.expand1x1.weight', 'p_getattr_l__self___features___5___expand1x1_bias': 'features.5.expand1x1.bias', 'p_getattr_l__self___features___5___expand3x3_weight': 'features.5.expand3x3.weight', 'p_getattr_l__self___features___5___expand3x3_bias': 'features.5.expand3x3.bias', 'p_getattr_l__self___features___7___squeeze_weight': 'features.7.squeeze.weight', 'p_getattr_l__self___features___7___squeeze_bias': 'features.7.squeeze.bias', 'p_getattr_l__self___features___7___expand1x1_weight': 'features.7.expand1x1.weight', 'p_getattr_l__self___features___7___expand1x1_bias': 'features.7.expand1x1.bias', 'p_getattr_l__self___features___7___expand3x3_weight': 'features.7.expand3x3.weight', 'p_getattr_l__self___features___7___expand3x3_bias': 'features.7.expand3x3.bias', 'p_getattr_l__self___features___8___squeeze_weight': 'features.8.squeeze.weight', 'p_getattr_l__self___features___8___squeeze_bias': 'features.8.squeeze.bias', 'p_getattr_l__self___features___8___expand1x1_weight': 'features.8.expand1x1.weight', 'p_getattr_l__self___features___8___expand1x1_bias': 'features.8.expand1x1.bias', 'p_getattr_l__self___features___8___expand3x3_weight': 'features.8.expand3x3.weight', 'p_getattr_l__self___features___8___expand3x3_bias': 'features.8.expand3x3.bias', 'p_getattr_l__self___features___9___squeeze_weight': 'features.9.squeeze.weight', 'p_getattr_l__self___features___9___squeeze_bias': 'features.9.squeeze.bias', 'p_getattr_l__self___features___9___expand1x1_weight': 'features.9.expand1x1.weight', 'p_getattr_l__self___features___9___expand1x1_bias': 'features.9.expand1x1.bias', 'p_getattr_l__self___features___9___expand3x3_weight': 'features.9.expand3x3.weight', 'p_getattr_l__self___features___9___expand3x3_bias': 'features.9.expand3x3.bias', 'p_getattr_l__self___features___10___squeeze_weight': 'features.10.squeeze.weight', 'p_getattr_l__self___features___10___squeeze_bias': 'features.10.squeeze.bias', 'p_getattr_l__self___features___10___expand1x1_weight': 'features.10.expand1x1.weight', 'p_getattr_l__self___features___10___expand1x1_bias': 'features.10.expand1x1.bias', 'p_getattr_l__self___features___10___expand3x3_weight': 'features.10.expand3x3.weight', 'p_getattr_l__self___features___10___expand3x3_bias': 'features.10.expand3x3.bias', 'p_getattr_l__self___features___12___squeeze_weight': 'features.12.squeeze.weight', 'p_getattr_l__self___features___12___squeeze_bias': 'features.12.squeeze.bias', 'p_getattr_l__self___features___12___expand1x1_weight': 'features.12.expand1x1.weight', 'p_getattr_l__self___features___12___expand1x1_bias': 'features.12.expand1x1.bias', 'p_getattr_l__self___features___12___expand3x3_weight': 'features.12.expand3x3.weight', 'p_getattr_l__self___features___12___expand3x3_bias': 'features.12.expand3x3.bias', 'p_classifier_1_weight': 'classifier.1.weight', 'p_classifier_1_bias': 'classifier.1.bias'}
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
        'p_getattr_l__self___features___3___squeeze_weight'
        'p_getattr_l__self___features___3___squeeze_bias'
        'p_getattr_l__self___features___3___expand1x1_weight'
        'p_getattr_l__self___features___3___expand1x1_bias'
        'p_getattr_l__self___features___3___expand3x3_weight'
        'p_getattr_l__self___features___3___expand3x3_bias'
        'p_getattr_l__self___features___4___squeeze_weight'
        'p_getattr_l__self___features___4___squeeze_bias'
        'p_getattr_l__self___features___4___expand1x1_weight'
        'p_getattr_l__self___features___4___expand1x1_bias'
        'p_getattr_l__self___features___4___expand3x3_weight'
        'p_getattr_l__self___features___4___expand3x3_bias'
        'p_getattr_l__self___features___5___squeeze_weight'
        'p_getattr_l__self___features___5___squeeze_bias'
        'p_getattr_l__self___features___5___expand1x1_weight'
        'p_getattr_l__self___features___5___expand1x1_bias'
        'p_getattr_l__self___features___5___expand3x3_weight'
        'p_getattr_l__self___features___5___expand3x3_bias'
        'p_getattr_l__self___features___7___squeeze_weight'
        'p_getattr_l__self___features___7___squeeze_bias'
        'p_getattr_l__self___features___7___expand1x1_weight'
        'p_getattr_l__self___features___7___expand1x1_bias'
        'p_getattr_l__self___features___7___expand3x3_weight'
        'p_getattr_l__self___features___7___expand3x3_bias'
        'p_getattr_l__self___features___8___squeeze_weight'
        'p_getattr_l__self___features___8___squeeze_bias'
        'p_getattr_l__self___features___8___expand1x1_weight'
        'p_getattr_l__self___features___8___expand1x1_bias'
        'p_getattr_l__self___features___8___expand3x3_weight'
        'p_getattr_l__self___features___8___expand3x3_bias'
        'p_getattr_l__self___features___9___squeeze_weight'
        'p_getattr_l__self___features___9___squeeze_bias'
        'p_getattr_l__self___features___9___expand1x1_weight'
        'p_getattr_l__self___features___9___expand1x1_bias'
        'p_getattr_l__self___features___9___expand3x3_weight'
        'p_getattr_l__self___features___9___expand3x3_bias'
        'p_getattr_l__self___features___10___squeeze_weight'
        'p_getattr_l__self___features___10___squeeze_bias'
        'p_getattr_l__self___features___10___expand1x1_weight'
        'p_getattr_l__self___features___10___expand1x1_bias'
        'p_getattr_l__self___features___10___expand3x3_weight'
        'p_getattr_l__self___features___10___expand3x3_bias'
        'p_getattr_l__self___features___12___squeeze_weight'
        'p_getattr_l__self___features___12___squeeze_bias'
        'p_getattr_l__self___features___12___expand1x1_weight'
        'p_getattr_l__self___features___12___expand1x1_bias'
        'p_getattr_l__self___features___12___expand3x3_weight'
        'p_getattr_l__self___features___12___expand3x3_bias'
        'p_classifier_1_weight'
        'p_classifier_1_bias'
        'x'
    """
    p_features_0_weight = ph['p_features_0_weight']
    p_features_0_bias = ph['p_features_0_bias']
    p_getattr_l__self___features___3___squeeze_weight = ph['p_getattr_l__self___features___3___squeeze_weight']
    p_getattr_l__self___features___3___squeeze_bias = ph['p_getattr_l__self___features___3___squeeze_bias']
    p_getattr_l__self___features___3___expand1x1_weight = ph['p_getattr_l__self___features___3___expand1x1_weight']
    p_getattr_l__self___features___3___expand1x1_bias = ph['p_getattr_l__self___features___3___expand1x1_bias']
    p_getattr_l__self___features___3___expand3x3_weight = ph['p_getattr_l__self___features___3___expand3x3_weight']
    p_getattr_l__self___features___3___expand3x3_bias = ph['p_getattr_l__self___features___3___expand3x3_bias']
    p_getattr_l__self___features___4___squeeze_weight = ph['p_getattr_l__self___features___4___squeeze_weight']
    p_getattr_l__self___features___4___squeeze_bias = ph['p_getattr_l__self___features___4___squeeze_bias']
    p_getattr_l__self___features___4___expand1x1_weight = ph['p_getattr_l__self___features___4___expand1x1_weight']
    p_getattr_l__self___features___4___expand1x1_bias = ph['p_getattr_l__self___features___4___expand1x1_bias']
    p_getattr_l__self___features___4___expand3x3_weight = ph['p_getattr_l__self___features___4___expand3x3_weight']
    p_getattr_l__self___features___4___expand3x3_bias = ph['p_getattr_l__self___features___4___expand3x3_bias']
    p_getattr_l__self___features___5___squeeze_weight = ph['p_getattr_l__self___features___5___squeeze_weight']
    p_getattr_l__self___features___5___squeeze_bias = ph['p_getattr_l__self___features___5___squeeze_bias']
    p_getattr_l__self___features___5___expand1x1_weight = ph['p_getattr_l__self___features___5___expand1x1_weight']
    p_getattr_l__self___features___5___expand1x1_bias = ph['p_getattr_l__self___features___5___expand1x1_bias']
    p_getattr_l__self___features___5___expand3x3_weight = ph['p_getattr_l__self___features___5___expand3x3_weight']
    p_getattr_l__self___features___5___expand3x3_bias = ph['p_getattr_l__self___features___5___expand3x3_bias']
    p_getattr_l__self___features___7___squeeze_weight = ph['p_getattr_l__self___features___7___squeeze_weight']
    p_getattr_l__self___features___7___squeeze_bias = ph['p_getattr_l__self___features___7___squeeze_bias']
    p_getattr_l__self___features___7___expand1x1_weight = ph['p_getattr_l__self___features___7___expand1x1_weight']
    p_getattr_l__self___features___7___expand1x1_bias = ph['p_getattr_l__self___features___7___expand1x1_bias']
    p_getattr_l__self___features___7___expand3x3_weight = ph['p_getattr_l__self___features___7___expand3x3_weight']
    p_getattr_l__self___features___7___expand3x3_bias = ph['p_getattr_l__self___features___7___expand3x3_bias']
    p_getattr_l__self___features___8___squeeze_weight = ph['p_getattr_l__self___features___8___squeeze_weight']
    p_getattr_l__self___features___8___squeeze_bias = ph['p_getattr_l__self___features___8___squeeze_bias']
    p_getattr_l__self___features___8___expand1x1_weight = ph['p_getattr_l__self___features___8___expand1x1_weight']
    p_getattr_l__self___features___8___expand1x1_bias = ph['p_getattr_l__self___features___8___expand1x1_bias']
    p_getattr_l__self___features___8___expand3x3_weight = ph['p_getattr_l__self___features___8___expand3x3_weight']
    p_getattr_l__self___features___8___expand3x3_bias = ph['p_getattr_l__self___features___8___expand3x3_bias']
    p_getattr_l__self___features___9___squeeze_weight = ph['p_getattr_l__self___features___9___squeeze_weight']
    p_getattr_l__self___features___9___squeeze_bias = ph['p_getattr_l__self___features___9___squeeze_bias']
    p_getattr_l__self___features___9___expand1x1_weight = ph['p_getattr_l__self___features___9___expand1x1_weight']
    p_getattr_l__self___features___9___expand1x1_bias = ph['p_getattr_l__self___features___9___expand1x1_bias']
    p_getattr_l__self___features___9___expand3x3_weight = ph['p_getattr_l__self___features___9___expand3x3_weight']
    p_getattr_l__self___features___9___expand3x3_bias = ph['p_getattr_l__self___features___9___expand3x3_bias']
    p_getattr_l__self___features___10___squeeze_weight = ph['p_getattr_l__self___features___10___squeeze_weight']
    p_getattr_l__self___features___10___squeeze_bias = ph['p_getattr_l__self___features___10___squeeze_bias']
    p_getattr_l__self___features___10___expand1x1_weight = ph['p_getattr_l__self___features___10___expand1x1_weight']
    p_getattr_l__self___features___10___expand1x1_bias = ph['p_getattr_l__self___features___10___expand1x1_bias']
    p_getattr_l__self___features___10___expand3x3_weight = ph['p_getattr_l__self___features___10___expand3x3_weight']
    p_getattr_l__self___features___10___expand3x3_bias = ph['p_getattr_l__self___features___10___expand3x3_bias']
    p_getattr_l__self___features___12___squeeze_weight = ph['p_getattr_l__self___features___12___squeeze_weight']
    p_getattr_l__self___features___12___squeeze_bias = ph['p_getattr_l__self___features___12___squeeze_bias']
    p_getattr_l__self___features___12___expand1x1_weight = ph['p_getattr_l__self___features___12___expand1x1_weight']
    p_getattr_l__self___features___12___expand1x1_bias = ph['p_getattr_l__self___features___12___expand1x1_bias']
    p_getattr_l__self___features___12___expand3x3_weight = ph['p_getattr_l__self___features___12___expand3x3_weight']
    p_getattr_l__self___features___12___expand3x3_bias = ph['p_getattr_l__self___features___12___expand3x3_bias']
    p_classifier_1_weight = ph['p_classifier_1_weight']
    p_classifier_1_bias = ph['p_classifier_1_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_features_0_weight, p_features_0_bias, [2, 2])
    relu_ = torch.ops.aten.relu_.default(conv2d)
    max_pool2d = torch.ops.aten.max_pool2d.default(relu_, [3, 3], [2, 2], [0, 0], [1, 1], True)
    conv2d_1 = torch.ops.aten.conv2d.default(max_pool2d, p_getattr_l__self___features___3___squeeze_weight, p_getattr_l__self___features___3___squeeze_bias)
    relu__1 = torch.ops.aten.relu_.default(conv2d_1)
    conv2d_2 = torch.ops.aten.conv2d.default(relu__1, p_getattr_l__self___features___3___expand1x1_weight, p_getattr_l__self___features___3___expand1x1_bias)
    relu__2 = torch.ops.aten.relu_.default(conv2d_2)
    conv2d_3 = torch.ops.aten.conv2d.default(relu__1, p_getattr_l__self___features___3___expand3x3_weight, p_getattr_l__self___features___3___expand3x3_bias, [1, 1], [1, 1])
    relu__3 = torch.ops.aten.relu_.default(conv2d_3)
    cat = torch.ops.aten.cat.default([relu__2, relu__3], 1)
    conv2d_4 = torch.ops.aten.conv2d.default(cat, p_getattr_l__self___features___4___squeeze_weight, p_getattr_l__self___features___4___squeeze_bias)
    relu__4 = torch.ops.aten.relu_.default(conv2d_4)
    conv2d_5 = torch.ops.aten.conv2d.default(relu__4, p_getattr_l__self___features___4___expand1x1_weight, p_getattr_l__self___features___4___expand1x1_bias)
    relu__5 = torch.ops.aten.relu_.default(conv2d_5)
    conv2d_6 = torch.ops.aten.conv2d.default(relu__4, p_getattr_l__self___features___4___expand3x3_weight, p_getattr_l__self___features___4___expand3x3_bias, [1, 1], [1, 1])
    relu__6 = torch.ops.aten.relu_.default(conv2d_6)
    cat_1 = torch.ops.aten.cat.default([relu__5, relu__6], 1)
    conv2d_7 = torch.ops.aten.conv2d.default(cat_1, p_getattr_l__self___features___5___squeeze_weight, p_getattr_l__self___features___5___squeeze_bias)
    relu__7 = torch.ops.aten.relu_.default(conv2d_7)
    conv2d_8 = torch.ops.aten.conv2d.default(relu__7, p_getattr_l__self___features___5___expand1x1_weight, p_getattr_l__self___features___5___expand1x1_bias)
    relu__8 = torch.ops.aten.relu_.default(conv2d_8)
    conv2d_9 = torch.ops.aten.conv2d.default(relu__7, p_getattr_l__self___features___5___expand3x3_weight, p_getattr_l__self___features___5___expand3x3_bias, [1, 1], [1, 1])
    relu__9 = torch.ops.aten.relu_.default(conv2d_9)
    cat_2 = torch.ops.aten.cat.default([relu__8, relu__9], 1)
    max_pool2d_1 = torch.ops.aten.max_pool2d.default(cat_2, [3, 3], [2, 2], [0, 0], [1, 1], True)
    conv2d_10 = torch.ops.aten.conv2d.default(max_pool2d_1, p_getattr_l__self___features___7___squeeze_weight, p_getattr_l__self___features___7___squeeze_bias)
    relu__10 = torch.ops.aten.relu_.default(conv2d_10)
    conv2d_11 = torch.ops.aten.conv2d.default(relu__10, p_getattr_l__self___features___7___expand1x1_weight, p_getattr_l__self___features___7___expand1x1_bias)
    relu__11 = torch.ops.aten.relu_.default(conv2d_11)
    conv2d_12 = torch.ops.aten.conv2d.default(relu__10, p_getattr_l__self___features___7___expand3x3_weight, p_getattr_l__self___features___7___expand3x3_bias, [1, 1], [1, 1])
    relu__12 = torch.ops.aten.relu_.default(conv2d_12)
    cat_3 = torch.ops.aten.cat.default([relu__11, relu__12], 1)
    conv2d_13 = torch.ops.aten.conv2d.default(cat_3, p_getattr_l__self___features___8___squeeze_weight, p_getattr_l__self___features___8___squeeze_bias)
    relu__13 = torch.ops.aten.relu_.default(conv2d_13)
    conv2d_14 = torch.ops.aten.conv2d.default(relu__13, p_getattr_l__self___features___8___expand1x1_weight, p_getattr_l__self___features___8___expand1x1_bias)
    relu__14 = torch.ops.aten.relu_.default(conv2d_14)
    conv2d_15 = torch.ops.aten.conv2d.default(relu__13, p_getattr_l__self___features___8___expand3x3_weight, p_getattr_l__self___features___8___expand3x3_bias, [1, 1], [1, 1])
    relu__15 = torch.ops.aten.relu_.default(conv2d_15)
    cat_4 = torch.ops.aten.cat.default([relu__14, relu__15], 1)
    conv2d_16 = torch.ops.aten.conv2d.default(cat_4, p_getattr_l__self___features___9___squeeze_weight, p_getattr_l__self___features___9___squeeze_bias)
    relu__16 = torch.ops.aten.relu_.default(conv2d_16)
    conv2d_17 = torch.ops.aten.conv2d.default(relu__16, p_getattr_l__self___features___9___expand1x1_weight, p_getattr_l__self___features___9___expand1x1_bias)
    relu__17 = torch.ops.aten.relu_.default(conv2d_17)
    conv2d_18 = torch.ops.aten.conv2d.default(relu__16, p_getattr_l__self___features___9___expand3x3_weight, p_getattr_l__self___features___9___expand3x3_bias, [1, 1], [1, 1])
    relu__18 = torch.ops.aten.relu_.default(conv2d_18)
    cat_5 = torch.ops.aten.cat.default([relu__17, relu__18], 1)
    conv2d_19 = torch.ops.aten.conv2d.default(cat_5, p_getattr_l__self___features___10___squeeze_weight, p_getattr_l__self___features___10___squeeze_bias)
    relu__19 = torch.ops.aten.relu_.default(conv2d_19)
    conv2d_20 = torch.ops.aten.conv2d.default(relu__19, p_getattr_l__self___features___10___expand1x1_weight, p_getattr_l__self___features___10___expand1x1_bias)
    relu__20 = torch.ops.aten.relu_.default(conv2d_20)
    conv2d_21 = torch.ops.aten.conv2d.default(relu__19, p_getattr_l__self___features___10___expand3x3_weight, p_getattr_l__self___features___10___expand3x3_bias, [1, 1], [1, 1])
    relu__21 = torch.ops.aten.relu_.default(conv2d_21)
    cat_6 = torch.ops.aten.cat.default([relu__20, relu__21], 1)
    max_pool2d_2 = torch.ops.aten.max_pool2d.default(cat_6, [3, 3], [2, 2], [0, 0], [1, 1], True)
    conv2d_22 = torch.ops.aten.conv2d.default(max_pool2d_2, p_getattr_l__self___features___12___squeeze_weight, p_getattr_l__self___features___12___squeeze_bias)
    relu__22 = torch.ops.aten.relu_.default(conv2d_22)
    conv2d_23 = torch.ops.aten.conv2d.default(relu__22, p_getattr_l__self___features___12___expand1x1_weight, p_getattr_l__self___features___12___expand1x1_bias)
    relu__23 = torch.ops.aten.relu_.default(conv2d_23)
    conv2d_24 = torch.ops.aten.conv2d.default(relu__22, p_getattr_l__self___features___12___expand3x3_weight, p_getattr_l__self___features___12___expand3x3_bias, [1, 1], [1, 1])
    relu__24 = torch.ops.aten.relu_.default(conv2d_24)
    cat_7 = torch.ops.aten.cat.default([relu__23, relu__24], 1)
    dropout = torch.ops.aten.dropout.default(cat_7, 0.0, True)
    conv2d_25 = torch.ops.aten.conv2d.default(dropout, p_classifier_1_weight, p_classifier_1_bias)
    relu__25 = torch.ops.aten.relu_.default(conv2d_25)
    adaptive_avg_pool2d = torch.ops.aten.adaptive_avg_pool2d.default(relu__25, [1, 1])
    flatten = torch.ops.aten.flatten.using_ints(adaptive_avg_pool2d, 1)
    return (flatten,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FireModule(nn.Module):
        def __init__(self, in_channels, squeeze_channels, expand1x1_channels, expand3x3_channels):
            """
            :param in_channels: Number of input channels
            :param squeeze_channels: Number of output channels for the squeeze layer
            :param expand1x1_channels: Number of output channels for the 1x1 expand layer
            :param expand3x3_channels: Number of output channels for the 3x3 expand layer
            """
            super(FireModule, self).__init__()
        
            self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)
            self.squeeze_activation = nn.ReLU(inplace=True)
        
            self.expand1x1 = nn.Conv2d(squeeze_channels, expand1x1_channels, kernel_size=1)
            self.expand1x1_activation = nn.ReLU(inplace=True)
        
            self.expand3x3 = nn.Conv2d(squeeze_channels, expand3x3_channels, kernel_size=3, padding=1)
            self.expand3x3_activation = nn.ReLU(inplace=True)
    
        def forward(self, x):
            """
            :param x: Input tensor, shape (batch_size, in_channels, height, width)
            :return: Output tensor, shape (batch_size, expand1x1_channels + expand3x3_channels, height, width)
            """
            x = self.squeeze_activation(self.squeeze(x))
            return torch.cat([
                self.expand1x1_activation(self.expand1x1(x)),
                self.expand3x3_activation(self.expand3x3(x))
            ], 1)

    class Model(nn.Module):
        def __init__(self, num_classes=1000):
            """
            :param num_classes: Number of output classes
            """
            super(Model, self).__init__()
        
            self.features = nn.Sequential(
                nn.Conv2d(3, 96, kernel_size=7, stride=2),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                FireModule(96, 16, 64, 64),
                FireModule(128, 16, 64, 64),
                FireModule(128, 32, 128, 128),
                nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                FireModule(256, 32, 128, 128),
                FireModule(256, 48, 192, 192),
                FireModule(384, 48, 192, 192),
                FireModule(384, 64, 256, 256),
                nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                FireModule(512, 64, 256, 256),
            )
        
            self.classifier = nn.Sequential(
                nn.Dropout(p=0.0),
                nn.Conv2d(512, num_classes, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1))
            )
    
        def forward(self, x):
            """
            :param x: Input tensor, shape (batch_size, 3, height, width)
            :return: Output tensor, shape (batch_size, num_classes)
            """
            x = self.features(x)
            x = self.classifier(x)
            return torch.flatten(x, 1)

    # Test code
    batch_size = 64
    input_channels = 3
    height = 512
    width = 512
    num_classes = 1000

    def get_inputs():
        return [torch.rand(batch_size, input_channels, height, width)]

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