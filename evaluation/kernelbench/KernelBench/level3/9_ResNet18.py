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
    _param_map = {'p_conv1_weight': 'conv1.weight', 'p_bn1_weight': 'bn1.weight', 'p_bn1_bias': 'bn1.bias', 'p_getattr_l__self___layer1___0___conv1_weight': 'layer1.0.conv1.weight', 'p_getattr_l__self___layer1___0___bn1_weight': 'layer1.0.bn1.weight', 'p_getattr_l__self___layer1___0___bn1_bias': 'layer1.0.bn1.bias', 'p_getattr_l__self___layer1___0___conv2_weight': 'layer1.0.conv2.weight', 'p_getattr_l__self___layer1___0___bn2_weight': 'layer1.0.bn2.weight', 'p_getattr_l__self___layer1___0___bn2_bias': 'layer1.0.bn2.bias', 'p_getattr_l__self___layer1___1___conv1_weight': 'layer1.1.conv1.weight', 'p_getattr_l__self___layer1___1___bn1_weight': 'layer1.1.bn1.weight', 'p_getattr_l__self___layer1___1___bn1_bias': 'layer1.1.bn1.bias', 'p_getattr_l__self___layer1___1___conv2_weight': 'layer1.1.conv2.weight', 'p_getattr_l__self___layer1___1___bn2_weight': 'layer1.1.bn2.weight', 'p_getattr_l__self___layer1___1___bn2_bias': 'layer1.1.bn2.bias', 'p_getattr_l__self___layer2___0___conv1_weight': 'layer2.0.conv1.weight', 'p_getattr_l__self___layer2___0___bn1_weight': 'layer2.0.bn1.weight', 'p_getattr_l__self___layer2___0___bn1_bias': 'layer2.0.bn1.bias', 'p_getattr_l__self___layer2___0___conv2_weight': 'layer2.0.conv2.weight', 'p_getattr_l__self___layer2___0___bn2_weight': 'layer2.0.bn2.weight', 'p_getattr_l__self___layer2___0___bn2_bias': 'layer2.0.bn2.bias', 'p_getattr_l__self___layer2___0___downsample_0_weight': 'layer2.0.downsample.0.weight', 'p_getattr_l__self___layer2___0___downsample_1_weight': 'layer2.0.downsample.1.weight', 'p_getattr_l__self___layer2___0___downsample_1_bias': 'layer2.0.downsample.1.bias', 'p_getattr_l__self___layer2___1___conv1_weight': 'layer2.1.conv1.weight', 'p_getattr_l__self___layer2___1___bn1_weight': 'layer2.1.bn1.weight', 'p_getattr_l__self___layer2___1___bn1_bias': 'layer2.1.bn1.bias', 'p_getattr_l__self___layer2___1___conv2_weight': 'layer2.1.conv2.weight', 'p_getattr_l__self___layer2___1___bn2_weight': 'layer2.1.bn2.weight', 'p_getattr_l__self___layer2___1___bn2_bias': 'layer2.1.bn2.bias', 'p_getattr_l__self___layer3___0___conv1_weight': 'layer3.0.conv1.weight', 'p_getattr_l__self___layer3___0___bn1_weight': 'layer3.0.bn1.weight', 'p_getattr_l__self___layer3___0___bn1_bias': 'layer3.0.bn1.bias', 'p_getattr_l__self___layer3___0___conv2_weight': 'layer3.0.conv2.weight', 'p_getattr_l__self___layer3___0___bn2_weight': 'layer3.0.bn2.weight', 'p_getattr_l__self___layer3___0___bn2_bias': 'layer3.0.bn2.bias', 'p_getattr_l__self___layer3___0___downsample_0_weight': 'layer3.0.downsample.0.weight', 'p_getattr_l__self___layer3___0___downsample_1_weight': 'layer3.0.downsample.1.weight', 'p_getattr_l__self___layer3___0___downsample_1_bias': 'layer3.0.downsample.1.bias', 'p_getattr_l__self___layer3___1___conv1_weight': 'layer3.1.conv1.weight', 'p_getattr_l__self___layer3___1___bn1_weight': 'layer3.1.bn1.weight', 'p_getattr_l__self___layer3___1___bn1_bias': 'layer3.1.bn1.bias', 'p_getattr_l__self___layer3___1___conv2_weight': 'layer3.1.conv2.weight', 'p_getattr_l__self___layer3___1___bn2_weight': 'layer3.1.bn2.weight', 'p_getattr_l__self___layer3___1___bn2_bias': 'layer3.1.bn2.bias', 'p_getattr_l__self___layer4___0___conv1_weight': 'layer4.0.conv1.weight', 'p_getattr_l__self___layer4___0___bn1_weight': 'layer4.0.bn1.weight', 'p_getattr_l__self___layer4___0___bn1_bias': 'layer4.0.bn1.bias', 'p_getattr_l__self___layer4___0___conv2_weight': 'layer4.0.conv2.weight', 'p_getattr_l__self___layer4___0___bn2_weight': 'layer4.0.bn2.weight', 'p_getattr_l__self___layer4___0___bn2_bias': 'layer4.0.bn2.bias', 'p_getattr_l__self___layer4___0___downsample_0_weight': 'layer4.0.downsample.0.weight', 'p_getattr_l__self___layer4___0___downsample_1_weight': 'layer4.0.downsample.1.weight', 'p_getattr_l__self___layer4___0___downsample_1_bias': 'layer4.0.downsample.1.bias', 'p_getattr_l__self___layer4___1___conv1_weight': 'layer4.1.conv1.weight', 'p_getattr_l__self___layer4___1___bn1_weight': 'layer4.1.bn1.weight', 'p_getattr_l__self___layer4___1___bn1_bias': 'layer4.1.bn1.bias', 'p_getattr_l__self___layer4___1___conv2_weight': 'layer4.1.conv2.weight', 'p_getattr_l__self___layer4___1___bn2_weight': 'layer4.1.bn2.weight', 'p_getattr_l__self___layer4___1___bn2_bias': 'layer4.1.bn2.bias', 'p_fc_weight': 'fc.weight', 'p_fc_bias': 'fc.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_bn1_running_mean': 'bn1.running_mean', 'b_bn1_running_var': 'bn1.running_var', 'b_bn1_num_batches_tracked': 'bn1.num_batches_tracked', 'b_getattr_l__self___layer1___0___bn1_running_mean': 'layer1.0.bn1.running_mean', 'b_getattr_l__self___layer1___0___bn1_running_var': 'layer1.0.bn1.running_var', 'b_getattr_l__self___layer1___0___bn1_num_batches_tracked': 'layer1.0.bn1.num_batches_tracked', 'b_getattr_l__self___layer1___0___bn2_running_mean': 'layer1.0.bn2.running_mean', 'b_getattr_l__self___layer1___0___bn2_running_var': 'layer1.0.bn2.running_var', 'b_getattr_l__self___layer1___0___bn2_num_batches_tracked': 'layer1.0.bn2.num_batches_tracked', 'b_getattr_l__self___layer1___1___bn1_running_mean': 'layer1.1.bn1.running_mean', 'b_getattr_l__self___layer1___1___bn1_running_var': 'layer1.1.bn1.running_var', 'b_getattr_l__self___layer1___1___bn1_num_batches_tracked': 'layer1.1.bn1.num_batches_tracked', 'b_getattr_l__self___layer1___1___bn2_running_mean': 'layer1.1.bn2.running_mean', 'b_getattr_l__self___layer1___1___bn2_running_var': 'layer1.1.bn2.running_var', 'b_getattr_l__self___layer1___1___bn2_num_batches_tracked': 'layer1.1.bn2.num_batches_tracked', 'b_getattr_l__self___layer2___0___bn1_running_mean': 'layer2.0.bn1.running_mean', 'b_getattr_l__self___layer2___0___bn1_running_var': 'layer2.0.bn1.running_var', 'b_getattr_l__self___layer2___0___bn1_num_batches_tracked': 'layer2.0.bn1.num_batches_tracked', 'b_getattr_l__self___layer2___0___bn2_running_mean': 'layer2.0.bn2.running_mean', 'b_getattr_l__self___layer2___0___bn2_running_var': 'layer2.0.bn2.running_var', 'b_getattr_l__self___layer2___0___bn2_num_batches_tracked': 'layer2.0.bn2.num_batches_tracked', 'b_getattr_l__self___layer2___0___downsample_1_running_mean': 'layer2.0.downsample.1.running_mean', 'b_getattr_l__self___layer2___0___downsample_1_running_var': 'layer2.0.downsample.1.running_var', 'b_getattr_l__self___layer2___0___downsample_1_num_batches_tracked': 'layer2.0.downsample.1.num_batches_tracked', 'b_getattr_l__self___layer2___1___bn1_running_mean': 'layer2.1.bn1.running_mean', 'b_getattr_l__self___layer2___1___bn1_running_var': 'layer2.1.bn1.running_var', 'b_getattr_l__self___layer2___1___bn1_num_batches_tracked': 'layer2.1.bn1.num_batches_tracked', 'b_getattr_l__self___layer2___1___bn2_running_mean': 'layer2.1.bn2.running_mean', 'b_getattr_l__self___layer2___1___bn2_running_var': 'layer2.1.bn2.running_var', 'b_getattr_l__self___layer2___1___bn2_num_batches_tracked': 'layer2.1.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___0___bn1_running_mean': 'layer3.0.bn1.running_mean', 'b_getattr_l__self___layer3___0___bn1_running_var': 'layer3.0.bn1.running_var', 'b_getattr_l__self___layer3___0___bn1_num_batches_tracked': 'layer3.0.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___0___bn2_running_mean': 'layer3.0.bn2.running_mean', 'b_getattr_l__self___layer3___0___bn2_running_var': 'layer3.0.bn2.running_var', 'b_getattr_l__self___layer3___0___bn2_num_batches_tracked': 'layer3.0.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___0___downsample_1_running_mean': 'layer3.0.downsample.1.running_mean', 'b_getattr_l__self___layer3___0___downsample_1_running_var': 'layer3.0.downsample.1.running_var', 'b_getattr_l__self___layer3___0___downsample_1_num_batches_tracked': 'layer3.0.downsample.1.num_batches_tracked', 'b_getattr_l__self___layer3___1___bn1_running_mean': 'layer3.1.bn1.running_mean', 'b_getattr_l__self___layer3___1___bn1_running_var': 'layer3.1.bn1.running_var', 'b_getattr_l__self___layer3___1___bn1_num_batches_tracked': 'layer3.1.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___1___bn2_running_mean': 'layer3.1.bn2.running_mean', 'b_getattr_l__self___layer3___1___bn2_running_var': 'layer3.1.bn2.running_var', 'b_getattr_l__self___layer3___1___bn2_num_batches_tracked': 'layer3.1.bn2.num_batches_tracked', 'b_getattr_l__self___layer4___0___bn1_running_mean': 'layer4.0.bn1.running_mean', 'b_getattr_l__self___layer4___0___bn1_running_var': 'layer4.0.bn1.running_var', 'b_getattr_l__self___layer4___0___bn1_num_batches_tracked': 'layer4.0.bn1.num_batches_tracked', 'b_getattr_l__self___layer4___0___bn2_running_mean': 'layer4.0.bn2.running_mean', 'b_getattr_l__self___layer4___0___bn2_running_var': 'layer4.0.bn2.running_var', 'b_getattr_l__self___layer4___0___bn2_num_batches_tracked': 'layer4.0.bn2.num_batches_tracked', 'b_getattr_l__self___layer4___0___downsample_1_running_mean': 'layer4.0.downsample.1.running_mean', 'b_getattr_l__self___layer4___0___downsample_1_running_var': 'layer4.0.downsample.1.running_var', 'b_getattr_l__self___layer4___0___downsample_1_num_batches_tracked': 'layer4.0.downsample.1.num_batches_tracked', 'b_getattr_l__self___layer4___1___bn1_running_mean': 'layer4.1.bn1.running_mean', 'b_getattr_l__self___layer4___1___bn1_running_var': 'layer4.1.bn1.running_var', 'b_getattr_l__self___layer4___1___bn1_num_batches_tracked': 'layer4.1.bn1.num_batches_tracked', 'b_getattr_l__self___layer4___1___bn2_running_mean': 'layer4.1.bn2.running_mean', 'b_getattr_l__self___layer4___1___bn2_running_var': 'layer4.1.bn2.running_var', 'b_getattr_l__self___layer4___1___bn2_num_batches_tracked': 'layer4.1.bn2.num_batches_tracked'}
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
        'p_getattr_l__self___layer1___0___conv1_weight'
        'p_getattr_l__self___layer1___0___bn1_weight'
        'p_getattr_l__self___layer1___0___bn1_bias'
        'p_getattr_l__self___layer1___0___conv2_weight'
        'p_getattr_l__self___layer1___0___bn2_weight'
        'p_getattr_l__self___layer1___0___bn2_bias'
        'p_getattr_l__self___layer1___1___conv1_weight'
        'p_getattr_l__self___layer1___1___bn1_weight'
        'p_getattr_l__self___layer1___1___bn1_bias'
        'p_getattr_l__self___layer1___1___conv2_weight'
        'p_getattr_l__self___layer1___1___bn2_weight'
        'p_getattr_l__self___layer1___1___bn2_bias'
        'p_getattr_l__self___layer2___0___conv1_weight'
        'p_getattr_l__self___layer2___0___bn1_weight'
        'p_getattr_l__self___layer2___0___bn1_bias'
        'p_getattr_l__self___layer2___0___conv2_weight'
        'p_getattr_l__self___layer2___0___bn2_weight'
        'p_getattr_l__self___layer2___0___bn2_bias'
        'p_getattr_l__self___layer2___0___downsample_0_weight'
        'p_getattr_l__self___layer2___0___downsample_1_weight'
        'p_getattr_l__self___layer2___0___downsample_1_bias'
        'p_getattr_l__self___layer2___1___conv1_weight'
        'p_getattr_l__self___layer2___1___bn1_weight'
        'p_getattr_l__self___layer2___1___bn1_bias'
        'p_getattr_l__self___layer2___1___conv2_weight'
        'p_getattr_l__self___layer2___1___bn2_weight'
        'p_getattr_l__self___layer2___1___bn2_bias'
        'p_getattr_l__self___layer3___0___conv1_weight'
        'p_getattr_l__self___layer3___0___bn1_weight'
        'p_getattr_l__self___layer3___0___bn1_bias'
        'p_getattr_l__self___layer3___0___conv2_weight'
        'p_getattr_l__self___layer3___0___bn2_weight'
        'p_getattr_l__self___layer3___0___bn2_bias'
        'p_getattr_l__self___layer3___0___downsample_0_weight'
        'p_getattr_l__self___layer3___0___downsample_1_weight'
        'p_getattr_l__self___layer3___0___downsample_1_bias'
        'p_getattr_l__self___layer3___1___conv1_weight'
        'p_getattr_l__self___layer3___1___bn1_weight'
        'p_getattr_l__self___layer3___1___bn1_bias'
        'p_getattr_l__self___layer3___1___conv2_weight'
        'p_getattr_l__self___layer3___1___bn2_weight'
        'p_getattr_l__self___layer3___1___bn2_bias'
        'p_getattr_l__self___layer4___0___conv1_weight'
        'p_getattr_l__self___layer4___0___bn1_weight'
        'p_getattr_l__self___layer4___0___bn1_bias'
        'p_getattr_l__self___layer4___0___conv2_weight'
        'p_getattr_l__self___layer4___0___bn2_weight'
        'p_getattr_l__self___layer4___0___bn2_bias'
        'p_getattr_l__self___layer4___0___downsample_0_weight'
        'p_getattr_l__self___layer4___0___downsample_1_weight'
        'p_getattr_l__self___layer4___0___downsample_1_bias'
        'p_getattr_l__self___layer4___1___conv1_weight'
        'p_getattr_l__self___layer4___1___bn1_weight'
        'p_getattr_l__self___layer4___1___bn1_bias'
        'p_getattr_l__self___layer4___1___conv2_weight'
        'p_getattr_l__self___layer4___1___bn2_weight'
        'p_getattr_l__self___layer4___1___bn2_bias'
        'p_fc_weight'
        'p_fc_bias'
        'b_bn1_running_mean'
        'b_bn1_running_var'
        'b_bn1_num_batches_tracked'
        'b_getattr_l__self___layer1___0___bn1_running_mean'
        'b_getattr_l__self___layer1___0___bn1_running_var'
        'b_getattr_l__self___layer1___0___bn1_num_batches_tracked'
        'b_getattr_l__self___layer1___0___bn2_running_mean'
        'b_getattr_l__self___layer1___0___bn2_running_var'
        'b_getattr_l__self___layer1___0___bn2_num_batches_tracked'
        'b_getattr_l__self___layer1___1___bn1_running_mean'
        'b_getattr_l__self___layer1___1___bn1_running_var'
        'b_getattr_l__self___layer1___1___bn1_num_batches_tracked'
        'b_getattr_l__self___layer1___1___bn2_running_mean'
        'b_getattr_l__self___layer1___1___bn2_running_var'
        'b_getattr_l__self___layer1___1___bn2_num_batches_tracked'
        'b_getattr_l__self___layer2___0___bn1_running_mean'
        'b_getattr_l__self___layer2___0___bn1_running_var'
        'b_getattr_l__self___layer2___0___bn1_num_batches_tracked'
        'b_getattr_l__self___layer2___0___bn2_running_mean'
        'b_getattr_l__self___layer2___0___bn2_running_var'
        'b_getattr_l__self___layer2___0___bn2_num_batches_tracked'
        'b_getattr_l__self___layer2___0___downsample_1_running_mean'
        'b_getattr_l__self___layer2___0___downsample_1_running_var'
        'b_getattr_l__self___layer2___0___downsample_1_num_batches_tracked'
        'b_getattr_l__self___layer2___1___bn1_running_mean'
        'b_getattr_l__self___layer2___1___bn1_running_var'
        'b_getattr_l__self___layer2___1___bn1_num_batches_tracked'
        'b_getattr_l__self___layer2___1___bn2_running_mean'
        'b_getattr_l__self___layer2___1___bn2_running_var'
        'b_getattr_l__self___layer2___1___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___0___bn1_running_mean'
        'b_getattr_l__self___layer3___0___bn1_running_var'
        'b_getattr_l__self___layer3___0___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___0___bn2_running_mean'
        'b_getattr_l__self___layer3___0___bn2_running_var'
        'b_getattr_l__self___layer3___0___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___0___downsample_1_running_mean'
        'b_getattr_l__self___layer3___0___downsample_1_running_var'
        'b_getattr_l__self___layer3___0___downsample_1_num_batches_tracked'
        'b_getattr_l__self___layer3___1___bn1_running_mean'
        'b_getattr_l__self___layer3___1___bn1_running_var'
        'b_getattr_l__self___layer3___1___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___1___bn2_running_mean'
        'b_getattr_l__self___layer3___1___bn2_running_var'
        'b_getattr_l__self___layer3___1___bn2_num_batches_tracked'
        'b_getattr_l__self___layer4___0___bn1_running_mean'
        'b_getattr_l__self___layer4___0___bn1_running_var'
        'b_getattr_l__self___layer4___0___bn1_num_batches_tracked'
        'b_getattr_l__self___layer4___0___bn2_running_mean'
        'b_getattr_l__self___layer4___0___bn2_running_var'
        'b_getattr_l__self___layer4___0___bn2_num_batches_tracked'
        'b_getattr_l__self___layer4___0___downsample_1_running_mean'
        'b_getattr_l__self___layer4___0___downsample_1_running_var'
        'b_getattr_l__self___layer4___0___downsample_1_num_batches_tracked'
        'b_getattr_l__self___layer4___1___bn1_running_mean'
        'b_getattr_l__self___layer4___1___bn1_running_var'
        'b_getattr_l__self___layer4___1___bn1_num_batches_tracked'
        'b_getattr_l__self___layer4___1___bn2_running_mean'
        'b_getattr_l__self___layer4___1___bn2_running_var'
        'b_getattr_l__self___layer4___1___bn2_num_batches_tracked'
        'x'
    """
    p_conv1_weight = ph['p_conv1_weight']
    p_bn1_weight = ph['p_bn1_weight']
    p_bn1_bias = ph['p_bn1_bias']
    p_getattr_l__self___layer1___0___conv1_weight = ph['p_getattr_l__self___layer1___0___conv1_weight']
    p_getattr_l__self___layer1___0___bn1_weight = ph['p_getattr_l__self___layer1___0___bn1_weight']
    p_getattr_l__self___layer1___0___bn1_bias = ph['p_getattr_l__self___layer1___0___bn1_bias']
    p_getattr_l__self___layer1___0___conv2_weight = ph['p_getattr_l__self___layer1___0___conv2_weight']
    p_getattr_l__self___layer1___0___bn2_weight = ph['p_getattr_l__self___layer1___0___bn2_weight']
    p_getattr_l__self___layer1___0___bn2_bias = ph['p_getattr_l__self___layer1___0___bn2_bias']
    p_getattr_l__self___layer1___1___conv1_weight = ph['p_getattr_l__self___layer1___1___conv1_weight']
    p_getattr_l__self___layer1___1___bn1_weight = ph['p_getattr_l__self___layer1___1___bn1_weight']
    p_getattr_l__self___layer1___1___bn1_bias = ph['p_getattr_l__self___layer1___1___bn1_bias']
    p_getattr_l__self___layer1___1___conv2_weight = ph['p_getattr_l__self___layer1___1___conv2_weight']
    p_getattr_l__self___layer1___1___bn2_weight = ph['p_getattr_l__self___layer1___1___bn2_weight']
    p_getattr_l__self___layer1___1___bn2_bias = ph['p_getattr_l__self___layer1___1___bn2_bias']
    p_getattr_l__self___layer2___0___conv1_weight = ph['p_getattr_l__self___layer2___0___conv1_weight']
    p_getattr_l__self___layer2___0___bn1_weight = ph['p_getattr_l__self___layer2___0___bn1_weight']
    p_getattr_l__self___layer2___0___bn1_bias = ph['p_getattr_l__self___layer2___0___bn1_bias']
    p_getattr_l__self___layer2___0___conv2_weight = ph['p_getattr_l__self___layer2___0___conv2_weight']
    p_getattr_l__self___layer2___0___bn2_weight = ph['p_getattr_l__self___layer2___0___bn2_weight']
    p_getattr_l__self___layer2___0___bn2_bias = ph['p_getattr_l__self___layer2___0___bn2_bias']
    p_getattr_l__self___layer2___0___downsample_0_weight = ph['p_getattr_l__self___layer2___0___downsample_0_weight']
    p_getattr_l__self___layer2___0___downsample_1_weight = ph['p_getattr_l__self___layer2___0___downsample_1_weight']
    p_getattr_l__self___layer2___0___downsample_1_bias = ph['p_getattr_l__self___layer2___0___downsample_1_bias']
    p_getattr_l__self___layer2___1___conv1_weight = ph['p_getattr_l__self___layer2___1___conv1_weight']
    p_getattr_l__self___layer2___1___bn1_weight = ph['p_getattr_l__self___layer2___1___bn1_weight']
    p_getattr_l__self___layer2___1___bn1_bias = ph['p_getattr_l__self___layer2___1___bn1_bias']
    p_getattr_l__self___layer2___1___conv2_weight = ph['p_getattr_l__self___layer2___1___conv2_weight']
    p_getattr_l__self___layer2___1___bn2_weight = ph['p_getattr_l__self___layer2___1___bn2_weight']
    p_getattr_l__self___layer2___1___bn2_bias = ph['p_getattr_l__self___layer2___1___bn2_bias']
    p_getattr_l__self___layer3___0___conv1_weight = ph['p_getattr_l__self___layer3___0___conv1_weight']
    p_getattr_l__self___layer3___0___bn1_weight = ph['p_getattr_l__self___layer3___0___bn1_weight']
    p_getattr_l__self___layer3___0___bn1_bias = ph['p_getattr_l__self___layer3___0___bn1_bias']
    p_getattr_l__self___layer3___0___conv2_weight = ph['p_getattr_l__self___layer3___0___conv2_weight']
    p_getattr_l__self___layer3___0___bn2_weight = ph['p_getattr_l__self___layer3___0___bn2_weight']
    p_getattr_l__self___layer3___0___bn2_bias = ph['p_getattr_l__self___layer3___0___bn2_bias']
    p_getattr_l__self___layer3___0___downsample_0_weight = ph['p_getattr_l__self___layer3___0___downsample_0_weight']
    p_getattr_l__self___layer3___0___downsample_1_weight = ph['p_getattr_l__self___layer3___0___downsample_1_weight']
    p_getattr_l__self___layer3___0___downsample_1_bias = ph['p_getattr_l__self___layer3___0___downsample_1_bias']
    p_getattr_l__self___layer3___1___conv1_weight = ph['p_getattr_l__self___layer3___1___conv1_weight']
    p_getattr_l__self___layer3___1___bn1_weight = ph['p_getattr_l__self___layer3___1___bn1_weight']
    p_getattr_l__self___layer3___1___bn1_bias = ph['p_getattr_l__self___layer3___1___bn1_bias']
    p_getattr_l__self___layer3___1___conv2_weight = ph['p_getattr_l__self___layer3___1___conv2_weight']
    p_getattr_l__self___layer3___1___bn2_weight = ph['p_getattr_l__self___layer3___1___bn2_weight']
    p_getattr_l__self___layer3___1___bn2_bias = ph['p_getattr_l__self___layer3___1___bn2_bias']
    p_getattr_l__self___layer4___0___conv1_weight = ph['p_getattr_l__self___layer4___0___conv1_weight']
    p_getattr_l__self___layer4___0___bn1_weight = ph['p_getattr_l__self___layer4___0___bn1_weight']
    p_getattr_l__self___layer4___0___bn1_bias = ph['p_getattr_l__self___layer4___0___bn1_bias']
    p_getattr_l__self___layer4___0___conv2_weight = ph['p_getattr_l__self___layer4___0___conv2_weight']
    p_getattr_l__self___layer4___0___bn2_weight = ph['p_getattr_l__self___layer4___0___bn2_weight']
    p_getattr_l__self___layer4___0___bn2_bias = ph['p_getattr_l__self___layer4___0___bn2_bias']
    p_getattr_l__self___layer4___0___downsample_0_weight = ph['p_getattr_l__self___layer4___0___downsample_0_weight']
    p_getattr_l__self___layer4___0___downsample_1_weight = ph['p_getattr_l__self___layer4___0___downsample_1_weight']
    p_getattr_l__self___layer4___0___downsample_1_bias = ph['p_getattr_l__self___layer4___0___downsample_1_bias']
    p_getattr_l__self___layer4___1___conv1_weight = ph['p_getattr_l__self___layer4___1___conv1_weight']
    p_getattr_l__self___layer4___1___bn1_weight = ph['p_getattr_l__self___layer4___1___bn1_weight']
    p_getattr_l__self___layer4___1___bn1_bias = ph['p_getattr_l__self___layer4___1___bn1_bias']
    p_getattr_l__self___layer4___1___conv2_weight = ph['p_getattr_l__self___layer4___1___conv2_weight']
    p_getattr_l__self___layer4___1___bn2_weight = ph['p_getattr_l__self___layer4___1___bn2_weight']
    p_getattr_l__self___layer4___1___bn2_bias = ph['p_getattr_l__self___layer4___1___bn2_bias']
    p_fc_weight = ph['p_fc_weight']
    p_fc_bias = ph['p_fc_bias']
    b_bn1_running_mean = ph['b_bn1_running_mean']
    b_bn1_running_var = ph['b_bn1_running_var']
    b_bn1_num_batches_tracked = ph['b_bn1_num_batches_tracked']
    b_getattr_l__self___layer1___0___bn1_running_mean = ph['b_getattr_l__self___layer1___0___bn1_running_mean']
    b_getattr_l__self___layer1___0___bn1_running_var = ph['b_getattr_l__self___layer1___0___bn1_running_var']
    b_getattr_l__self___layer1___0___bn1_num_batches_tracked = ph['b_getattr_l__self___layer1___0___bn1_num_batches_tracked']
    b_getattr_l__self___layer1___0___bn2_running_mean = ph['b_getattr_l__self___layer1___0___bn2_running_mean']
    b_getattr_l__self___layer1___0___bn2_running_var = ph['b_getattr_l__self___layer1___0___bn2_running_var']
    b_getattr_l__self___layer1___0___bn2_num_batches_tracked = ph['b_getattr_l__self___layer1___0___bn2_num_batches_tracked']
    b_getattr_l__self___layer1___1___bn1_running_mean = ph['b_getattr_l__self___layer1___1___bn1_running_mean']
    b_getattr_l__self___layer1___1___bn1_running_var = ph['b_getattr_l__self___layer1___1___bn1_running_var']
    b_getattr_l__self___layer1___1___bn1_num_batches_tracked = ph['b_getattr_l__self___layer1___1___bn1_num_batches_tracked']
    b_getattr_l__self___layer1___1___bn2_running_mean = ph['b_getattr_l__self___layer1___1___bn2_running_mean']
    b_getattr_l__self___layer1___1___bn2_running_var = ph['b_getattr_l__self___layer1___1___bn2_running_var']
    b_getattr_l__self___layer1___1___bn2_num_batches_tracked = ph['b_getattr_l__self___layer1___1___bn2_num_batches_tracked']
    b_getattr_l__self___layer2___0___bn1_running_mean = ph['b_getattr_l__self___layer2___0___bn1_running_mean']
    b_getattr_l__self___layer2___0___bn1_running_var = ph['b_getattr_l__self___layer2___0___bn1_running_var']
    b_getattr_l__self___layer2___0___bn1_num_batches_tracked = ph['b_getattr_l__self___layer2___0___bn1_num_batches_tracked']
    b_getattr_l__self___layer2___0___bn2_running_mean = ph['b_getattr_l__self___layer2___0___bn2_running_mean']
    b_getattr_l__self___layer2___0___bn2_running_var = ph['b_getattr_l__self___layer2___0___bn2_running_var']
    b_getattr_l__self___layer2___0___bn2_num_batches_tracked = ph['b_getattr_l__self___layer2___0___bn2_num_batches_tracked']
    b_getattr_l__self___layer2___0___downsample_1_running_mean = ph['b_getattr_l__self___layer2___0___downsample_1_running_mean']
    b_getattr_l__self___layer2___0___downsample_1_running_var = ph['b_getattr_l__self___layer2___0___downsample_1_running_var']
    b_getattr_l__self___layer2___0___downsample_1_num_batches_tracked = ph['b_getattr_l__self___layer2___0___downsample_1_num_batches_tracked']
    b_getattr_l__self___layer2___1___bn1_running_mean = ph['b_getattr_l__self___layer2___1___bn1_running_mean']
    b_getattr_l__self___layer2___1___bn1_running_var = ph['b_getattr_l__self___layer2___1___bn1_running_var']
    b_getattr_l__self___layer2___1___bn1_num_batches_tracked = ph['b_getattr_l__self___layer2___1___bn1_num_batches_tracked']
    b_getattr_l__self___layer2___1___bn2_running_mean = ph['b_getattr_l__self___layer2___1___bn2_running_mean']
    b_getattr_l__self___layer2___1___bn2_running_var = ph['b_getattr_l__self___layer2___1___bn2_running_var']
    b_getattr_l__self___layer2___1___bn2_num_batches_tracked = ph['b_getattr_l__self___layer2___1___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___0___bn1_running_mean = ph['b_getattr_l__self___layer3___0___bn1_running_mean']
    b_getattr_l__self___layer3___0___bn1_running_var = ph['b_getattr_l__self___layer3___0___bn1_running_var']
    b_getattr_l__self___layer3___0___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___0___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___0___bn2_running_mean = ph['b_getattr_l__self___layer3___0___bn2_running_mean']
    b_getattr_l__self___layer3___0___bn2_running_var = ph['b_getattr_l__self___layer3___0___bn2_running_var']
    b_getattr_l__self___layer3___0___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___0___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___0___downsample_1_running_mean = ph['b_getattr_l__self___layer3___0___downsample_1_running_mean']
    b_getattr_l__self___layer3___0___downsample_1_running_var = ph['b_getattr_l__self___layer3___0___downsample_1_running_var']
    b_getattr_l__self___layer3___0___downsample_1_num_batches_tracked = ph['b_getattr_l__self___layer3___0___downsample_1_num_batches_tracked']
    b_getattr_l__self___layer3___1___bn1_running_mean = ph['b_getattr_l__self___layer3___1___bn1_running_mean']
    b_getattr_l__self___layer3___1___bn1_running_var = ph['b_getattr_l__self___layer3___1___bn1_running_var']
    b_getattr_l__self___layer3___1___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___1___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___1___bn2_running_mean = ph['b_getattr_l__self___layer3___1___bn2_running_mean']
    b_getattr_l__self___layer3___1___bn2_running_var = ph['b_getattr_l__self___layer3___1___bn2_running_var']
    b_getattr_l__self___layer3___1___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___1___bn2_num_batches_tracked']
    b_getattr_l__self___layer4___0___bn1_running_mean = ph['b_getattr_l__self___layer4___0___bn1_running_mean']
    b_getattr_l__self___layer4___0___bn1_running_var = ph['b_getattr_l__self___layer4___0___bn1_running_var']
    b_getattr_l__self___layer4___0___bn1_num_batches_tracked = ph['b_getattr_l__self___layer4___0___bn1_num_batches_tracked']
    b_getattr_l__self___layer4___0___bn2_running_mean = ph['b_getattr_l__self___layer4___0___bn2_running_mean']
    b_getattr_l__self___layer4___0___bn2_running_var = ph['b_getattr_l__self___layer4___0___bn2_running_var']
    b_getattr_l__self___layer4___0___bn2_num_batches_tracked = ph['b_getattr_l__self___layer4___0___bn2_num_batches_tracked']
    b_getattr_l__self___layer4___0___downsample_1_running_mean = ph['b_getattr_l__self___layer4___0___downsample_1_running_mean']
    b_getattr_l__self___layer4___0___downsample_1_running_var = ph['b_getattr_l__self___layer4___0___downsample_1_running_var']
    b_getattr_l__self___layer4___0___downsample_1_num_batches_tracked = ph['b_getattr_l__self___layer4___0___downsample_1_num_batches_tracked']
    b_getattr_l__self___layer4___1___bn1_running_mean = ph['b_getattr_l__self___layer4___1___bn1_running_mean']
    b_getattr_l__self___layer4___1___bn1_running_var = ph['b_getattr_l__self___layer4___1___bn1_running_var']
    b_getattr_l__self___layer4___1___bn1_num_batches_tracked = ph['b_getattr_l__self___layer4___1___bn1_num_batches_tracked']
    b_getattr_l__self___layer4___1___bn2_running_mean = ph['b_getattr_l__self___layer4___1___bn2_running_mean']
    b_getattr_l__self___layer4___1___bn2_running_var = ph['b_getattr_l__self___layer4___1___bn2_running_var']
    b_getattr_l__self___layer4___1___bn2_num_batches_tracked = ph['b_getattr_l__self___layer4___1___bn2_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv1_weight, None, [2, 2], [3, 3])
    add_ = torch.ops.aten.add_.Tensor(b_bn1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_bn1_weight, p_bn1_bias, b_bn1_running_mean, b_bn1_running_var, True, 0.1, 1e-05, True)
    relu_ = torch.ops.aten.relu_.default(batch_norm)
    max_pool2d = torch.ops.aten.max_pool2d.default(relu_, [3, 3], [2, 2], [1, 1])
    conv2d_1 = torch.ops.aten.conv2d.default(max_pool2d, p_getattr_l__self___layer1___0___conv1_weight, None, [1, 1], [1, 1])
    add__1 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___0___bn1_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_getattr_l__self___layer1___0___bn1_weight, p_getattr_l__self___layer1___0___bn1_bias, b_getattr_l__self___layer1___0___bn1_running_mean, b_getattr_l__self___layer1___0___bn1_running_var, True, 0.1, 1e-05, True)
    relu__1 = torch.ops.aten.relu_.default(batch_norm_1)
    conv2d_2 = torch.ops.aten.conv2d.default(relu__1, p_getattr_l__self___layer1___0___conv2_weight, None, [1, 1], [1, 1])
    add__2 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___0___bn2_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_getattr_l__self___layer1___0___bn2_weight, p_getattr_l__self___layer1___0___bn2_bias, b_getattr_l__self___layer1___0___bn2_running_mean, b_getattr_l__self___layer1___0___bn2_running_var, True, 0.1, 1e-05, True)
    add__3 = torch.ops.aten.add_.Tensor(batch_norm_2, max_pool2d)
    relu__2 = torch.ops.aten.relu_.default(add__3)
    conv2d_3 = torch.ops.aten.conv2d.default(relu__2, p_getattr_l__self___layer1___1___conv1_weight, None, [1, 1], [1, 1])
    add__4 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___1___bn1_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(conv2d_3, p_getattr_l__self___layer1___1___bn1_weight, p_getattr_l__self___layer1___1___bn1_bias, b_getattr_l__self___layer1___1___bn1_running_mean, b_getattr_l__self___layer1___1___bn1_running_var, True, 0.1, 1e-05, True)
    relu__3 = torch.ops.aten.relu_.default(batch_norm_3)
    conv2d_4 = torch.ops.aten.conv2d.default(relu__3, p_getattr_l__self___layer1___1___conv2_weight, None, [1, 1], [1, 1])
    add__5 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___1___bn2_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(conv2d_4, p_getattr_l__self___layer1___1___bn2_weight, p_getattr_l__self___layer1___1___bn2_bias, b_getattr_l__self___layer1___1___bn2_running_mean, b_getattr_l__self___layer1___1___bn2_running_var, True, 0.1, 1e-05, True)
    add__6 = torch.ops.aten.add_.Tensor(batch_norm_4, relu__2)
    relu__4 = torch.ops.aten.relu_.default(add__6)
    conv2d_5 = torch.ops.aten.conv2d.default(relu__4, p_getattr_l__self___layer2___0___conv1_weight, None, [2, 2], [1, 1])
    add__7 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___0___bn1_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(conv2d_5, p_getattr_l__self___layer2___0___bn1_weight, p_getattr_l__self___layer2___0___bn1_bias, b_getattr_l__self___layer2___0___bn1_running_mean, b_getattr_l__self___layer2___0___bn1_running_var, True, 0.1, 1e-05, True)
    relu__5 = torch.ops.aten.relu_.default(batch_norm_5)
    conv2d_6 = torch.ops.aten.conv2d.default(relu__5, p_getattr_l__self___layer2___0___conv2_weight, None, [1, 1], [1, 1])
    add__8 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___0___bn2_num_batches_tracked, 1)
    batch_norm_6 = torch.ops.aten.batch_norm.default(conv2d_6, p_getattr_l__self___layer2___0___bn2_weight, p_getattr_l__self___layer2___0___bn2_bias, b_getattr_l__self___layer2___0___bn2_running_mean, b_getattr_l__self___layer2___0___bn2_running_var, True, 0.1, 1e-05, True)
    conv2d_7 = torch.ops.aten.conv2d.default(relu__4, p_getattr_l__self___layer2___0___downsample_0_weight, None, [2, 2])
    add__9 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___0___downsample_1_num_batches_tracked, 1)
    batch_norm_7 = torch.ops.aten.batch_norm.default(conv2d_7, p_getattr_l__self___layer2___0___downsample_1_weight, p_getattr_l__self___layer2___0___downsample_1_bias, b_getattr_l__self___layer2___0___downsample_1_running_mean, b_getattr_l__self___layer2___0___downsample_1_running_var, True, 0.1, 1e-05, True)
    add__10 = torch.ops.aten.add_.Tensor(batch_norm_6, batch_norm_7)
    relu__6 = torch.ops.aten.relu_.default(add__10)
    conv2d_8 = torch.ops.aten.conv2d.default(relu__6, p_getattr_l__self___layer2___1___conv1_weight, None, [1, 1], [1, 1])
    add__11 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___1___bn1_num_batches_tracked, 1)
    batch_norm_8 = torch.ops.aten.batch_norm.default(conv2d_8, p_getattr_l__self___layer2___1___bn1_weight, p_getattr_l__self___layer2___1___bn1_bias, b_getattr_l__self___layer2___1___bn1_running_mean, b_getattr_l__self___layer2___1___bn1_running_var, True, 0.1, 1e-05, True)
    relu__7 = torch.ops.aten.relu_.default(batch_norm_8)
    conv2d_9 = torch.ops.aten.conv2d.default(relu__7, p_getattr_l__self___layer2___1___conv2_weight, None, [1, 1], [1, 1])
    add__12 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___1___bn2_num_batches_tracked, 1)
    batch_norm_9 = torch.ops.aten.batch_norm.default(conv2d_9, p_getattr_l__self___layer2___1___bn2_weight, p_getattr_l__self___layer2___1___bn2_bias, b_getattr_l__self___layer2___1___bn2_running_mean, b_getattr_l__self___layer2___1___bn2_running_var, True, 0.1, 1e-05, True)
    add__13 = torch.ops.aten.add_.Tensor(batch_norm_9, relu__6)
    relu__8 = torch.ops.aten.relu_.default(add__13)
    conv2d_10 = torch.ops.aten.conv2d.default(relu__8, p_getattr_l__self___layer3___0___conv1_weight, None, [2, 2], [1, 1])
    add__14 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___0___bn1_num_batches_tracked, 1)
    batch_norm_10 = torch.ops.aten.batch_norm.default(conv2d_10, p_getattr_l__self___layer3___0___bn1_weight, p_getattr_l__self___layer3___0___bn1_bias, b_getattr_l__self___layer3___0___bn1_running_mean, b_getattr_l__self___layer3___0___bn1_running_var, True, 0.1, 1e-05, True)
    relu__9 = torch.ops.aten.relu_.default(batch_norm_10)
    conv2d_11 = torch.ops.aten.conv2d.default(relu__9, p_getattr_l__self___layer3___0___conv2_weight, None, [1, 1], [1, 1])
    add__15 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___0___bn2_num_batches_tracked, 1)
    batch_norm_11 = torch.ops.aten.batch_norm.default(conv2d_11, p_getattr_l__self___layer3___0___bn2_weight, p_getattr_l__self___layer3___0___bn2_bias, b_getattr_l__self___layer3___0___bn2_running_mean, b_getattr_l__self___layer3___0___bn2_running_var, True, 0.1, 1e-05, True)
    conv2d_12 = torch.ops.aten.conv2d.default(relu__8, p_getattr_l__self___layer3___0___downsample_0_weight, None, [2, 2])
    add__16 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___0___downsample_1_num_batches_tracked, 1)
    batch_norm_12 = torch.ops.aten.batch_norm.default(conv2d_12, p_getattr_l__self___layer3___0___downsample_1_weight, p_getattr_l__self___layer3___0___downsample_1_bias, b_getattr_l__self___layer3___0___downsample_1_running_mean, b_getattr_l__self___layer3___0___downsample_1_running_var, True, 0.1, 1e-05, True)
    add__17 = torch.ops.aten.add_.Tensor(batch_norm_11, batch_norm_12)
    relu__10 = torch.ops.aten.relu_.default(add__17)
    conv2d_13 = torch.ops.aten.conv2d.default(relu__10, p_getattr_l__self___layer3___1___conv1_weight, None, [1, 1], [1, 1])
    add__18 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___1___bn1_num_batches_tracked, 1)
    batch_norm_13 = torch.ops.aten.batch_norm.default(conv2d_13, p_getattr_l__self___layer3___1___bn1_weight, p_getattr_l__self___layer3___1___bn1_bias, b_getattr_l__self___layer3___1___bn1_running_mean, b_getattr_l__self___layer3___1___bn1_running_var, True, 0.1, 1e-05, True)
    relu__11 = torch.ops.aten.relu_.default(batch_norm_13)
    conv2d_14 = torch.ops.aten.conv2d.default(relu__11, p_getattr_l__self___layer3___1___conv2_weight, None, [1, 1], [1, 1])
    add__19 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___1___bn2_num_batches_tracked, 1)
    batch_norm_14 = torch.ops.aten.batch_norm.default(conv2d_14, p_getattr_l__self___layer3___1___bn2_weight, p_getattr_l__self___layer3___1___bn2_bias, b_getattr_l__self___layer3___1___bn2_running_mean, b_getattr_l__self___layer3___1___bn2_running_var, True, 0.1, 1e-05, True)
    add__20 = torch.ops.aten.add_.Tensor(batch_norm_14, relu__10)
    relu__12 = torch.ops.aten.relu_.default(add__20)
    conv2d_15 = torch.ops.aten.conv2d.default(relu__12, p_getattr_l__self___layer4___0___conv1_weight, None, [2, 2], [1, 1])
    add__21 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___0___bn1_num_batches_tracked, 1)
    batch_norm_15 = torch.ops.aten.batch_norm.default(conv2d_15, p_getattr_l__self___layer4___0___bn1_weight, p_getattr_l__self___layer4___0___bn1_bias, b_getattr_l__self___layer4___0___bn1_running_mean, b_getattr_l__self___layer4___0___bn1_running_var, True, 0.1, 1e-05, True)
    relu__13 = torch.ops.aten.relu_.default(batch_norm_15)
    conv2d_16 = torch.ops.aten.conv2d.default(relu__13, p_getattr_l__self___layer4___0___conv2_weight, None, [1, 1], [1, 1])
    add__22 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___0___bn2_num_batches_tracked, 1)
    batch_norm_16 = torch.ops.aten.batch_norm.default(conv2d_16, p_getattr_l__self___layer4___0___bn2_weight, p_getattr_l__self___layer4___0___bn2_bias, b_getattr_l__self___layer4___0___bn2_running_mean, b_getattr_l__self___layer4___0___bn2_running_var, True, 0.1, 1e-05, True)
    conv2d_17 = torch.ops.aten.conv2d.default(relu__12, p_getattr_l__self___layer4___0___downsample_0_weight, None, [2, 2])
    add__23 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___0___downsample_1_num_batches_tracked, 1)
    batch_norm_17 = torch.ops.aten.batch_norm.default(conv2d_17, p_getattr_l__self___layer4___0___downsample_1_weight, p_getattr_l__self___layer4___0___downsample_1_bias, b_getattr_l__self___layer4___0___downsample_1_running_mean, b_getattr_l__self___layer4___0___downsample_1_running_var, True, 0.1, 1e-05, True)
    add__24 = torch.ops.aten.add_.Tensor(batch_norm_16, batch_norm_17)
    relu__14 = torch.ops.aten.relu_.default(add__24)
    conv2d_18 = torch.ops.aten.conv2d.default(relu__14, p_getattr_l__self___layer4___1___conv1_weight, None, [1, 1], [1, 1])
    add__25 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___1___bn1_num_batches_tracked, 1)
    batch_norm_18 = torch.ops.aten.batch_norm.default(conv2d_18, p_getattr_l__self___layer4___1___bn1_weight, p_getattr_l__self___layer4___1___bn1_bias, b_getattr_l__self___layer4___1___bn1_running_mean, b_getattr_l__self___layer4___1___bn1_running_var, True, 0.1, 1e-05, True)
    relu__15 = torch.ops.aten.relu_.default(batch_norm_18)
    conv2d_19 = torch.ops.aten.conv2d.default(relu__15, p_getattr_l__self___layer4___1___conv2_weight, None, [1, 1], [1, 1])
    add__26 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___1___bn2_num_batches_tracked, 1)
    batch_norm_19 = torch.ops.aten.batch_norm.default(conv2d_19, p_getattr_l__self___layer4___1___bn2_weight, p_getattr_l__self___layer4___1___bn2_bias, b_getattr_l__self___layer4___1___bn2_running_mean, b_getattr_l__self___layer4___1___bn2_running_var, True, 0.1, 1e-05, True)
    add__27 = torch.ops.aten.add_.Tensor(batch_norm_19, relu__14)
    relu__16 = torch.ops.aten.relu_.default(add__27)
    adaptive_avg_pool2d = torch.ops.aten.adaptive_avg_pool2d.default(relu__16, [1, 1])
    flatten = torch.ops.aten.flatten.using_ints(adaptive_avg_pool2d, 1)
    linear = torch.ops.aten.linear.default(flatten, p_fc_weight, p_fc_bias)
    return (linear,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BasicBlock(nn.Module):
        expansion = 1

        def __init__(self, in_channels, out_channels, stride=1, downsample=None):
            """
            :param in_channels: Number of input channels
            :param out_channels: Number of output channels
            :param stride: Stride for the first convolutional layer
            :param downsample: Downsample layer for the shortcut connection
            """
            super(BasicBlock, self).__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.downsample = downsample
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

    class Model(nn.Module):
        def __init__(self, num_classes=1000):
            """
            :param num_classes: Number of output classes
            """
            super(Model, self).__init__()
            self.in_channels = 64

            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

            self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)
            self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
            self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
            self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)

            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        def _make_layer(self, block, out_channels, blocks, stride=1):
            downsample = None
            if stride != 1 or self.in_channels != out_channels * block.expansion:
                downsample = nn.Sequential(
                    nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_channels * block.expansion),
                )

            layers = []
            layers.append(block(self.in_channels, out_channels, stride, downsample))
            self.in_channels = out_channels * block.expansion
            for _ in range(1, blocks):
                layers.append(block(self.in_channels, out_channels))

            return nn.Sequential(*layers)

        def forward(self, x):
            """
            :param x: Input tensor, shape (batch_size, 3, height, width)
            :return: Output tensor, shape (batch_size, num_classes)
            """
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)

            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)

            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)

            return x

    # Test code
    batch_size = 2
    num_classes = 1000
    input_shape = (batch_size, 3, 224, 224)

    def get_inputs():
        return [torch.rand(input_shape)]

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