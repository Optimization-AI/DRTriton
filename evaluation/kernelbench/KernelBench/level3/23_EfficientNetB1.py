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
    _param_map = {'p_conv1_weight': 'conv1.weight', 'p_bn1_weight': 'bn1.weight', 'p_bn1_bias': 'bn1.bias', 'p_mbconv1_0_weight': 'mbconv1.0.weight', 'p_mbconv1_1_weight': 'mbconv1.1.weight', 'p_mbconv1_1_bias': 'mbconv1.1.bias', 'p_mbconv1_3_weight': 'mbconv1.3.weight', 'p_mbconv1_4_weight': 'mbconv1.4.weight', 'p_mbconv1_4_bias': 'mbconv1.4.bias', 'p_mbconv1_6_weight': 'mbconv1.6.weight', 'p_mbconv1_7_weight': 'mbconv1.7.weight', 'p_mbconv1_7_bias': 'mbconv1.7.bias', 'p_mbconv2_0_weight': 'mbconv2.0.weight', 'p_mbconv2_1_weight': 'mbconv2.1.weight', 'p_mbconv2_1_bias': 'mbconv2.1.bias', 'p_mbconv2_3_weight': 'mbconv2.3.weight', 'p_mbconv2_4_weight': 'mbconv2.4.weight', 'p_mbconv2_4_bias': 'mbconv2.4.bias', 'p_mbconv2_6_weight': 'mbconv2.6.weight', 'p_mbconv2_7_weight': 'mbconv2.7.weight', 'p_mbconv2_7_bias': 'mbconv2.7.bias', 'p_mbconv3_0_weight': 'mbconv3.0.weight', 'p_mbconv3_1_weight': 'mbconv3.1.weight', 'p_mbconv3_1_bias': 'mbconv3.1.bias', 'p_mbconv3_3_weight': 'mbconv3.3.weight', 'p_mbconv3_4_weight': 'mbconv3.4.weight', 'p_mbconv3_4_bias': 'mbconv3.4.bias', 'p_mbconv3_6_weight': 'mbconv3.6.weight', 'p_mbconv3_7_weight': 'mbconv3.7.weight', 'p_mbconv3_7_bias': 'mbconv3.7.bias', 'p_mbconv4_0_weight': 'mbconv4.0.weight', 'p_mbconv4_1_weight': 'mbconv4.1.weight', 'p_mbconv4_1_bias': 'mbconv4.1.bias', 'p_mbconv4_3_weight': 'mbconv4.3.weight', 'p_mbconv4_4_weight': 'mbconv4.4.weight', 'p_mbconv4_4_bias': 'mbconv4.4.bias', 'p_mbconv4_6_weight': 'mbconv4.6.weight', 'p_mbconv4_7_weight': 'mbconv4.7.weight', 'p_mbconv4_7_bias': 'mbconv4.7.bias', 'p_mbconv5_0_weight': 'mbconv5.0.weight', 'p_mbconv5_1_weight': 'mbconv5.1.weight', 'p_mbconv5_1_bias': 'mbconv5.1.bias', 'p_mbconv5_3_weight': 'mbconv5.3.weight', 'p_mbconv5_4_weight': 'mbconv5.4.weight', 'p_mbconv5_4_bias': 'mbconv5.4.bias', 'p_mbconv5_6_weight': 'mbconv5.6.weight', 'p_mbconv5_7_weight': 'mbconv5.7.weight', 'p_mbconv5_7_bias': 'mbconv5.7.bias', 'p_mbconv6_0_weight': 'mbconv6.0.weight', 'p_mbconv6_1_weight': 'mbconv6.1.weight', 'p_mbconv6_1_bias': 'mbconv6.1.bias', 'p_mbconv6_3_weight': 'mbconv6.3.weight', 'p_mbconv6_4_weight': 'mbconv6.4.weight', 'p_mbconv6_4_bias': 'mbconv6.4.bias', 'p_mbconv6_6_weight': 'mbconv6.6.weight', 'p_mbconv6_7_weight': 'mbconv6.7.weight', 'p_mbconv6_7_bias': 'mbconv6.7.bias', 'p_mbconv7_0_weight': 'mbconv7.0.weight', 'p_mbconv7_1_weight': 'mbconv7.1.weight', 'p_mbconv7_1_bias': 'mbconv7.1.bias', 'p_mbconv7_3_weight': 'mbconv7.3.weight', 'p_mbconv7_4_weight': 'mbconv7.4.weight', 'p_mbconv7_4_bias': 'mbconv7.4.bias', 'p_mbconv7_6_weight': 'mbconv7.6.weight', 'p_mbconv7_7_weight': 'mbconv7.7.weight', 'p_mbconv7_7_bias': 'mbconv7.7.bias', 'p_conv2_weight': 'conv2.weight', 'p_bn2_weight': 'bn2.weight', 'p_bn2_bias': 'bn2.bias', 'p_fc_weight': 'fc.weight', 'p_fc_bias': 'fc.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_bn1_running_mean': 'bn1.running_mean', 'b_bn1_running_var': 'bn1.running_var', 'b_bn1_num_batches_tracked': 'bn1.num_batches_tracked', 'b_mbconv1_1_running_mean': 'mbconv1.1.running_mean', 'b_mbconv1_1_running_var': 'mbconv1.1.running_var', 'b_mbconv1_1_num_batches_tracked': 'mbconv1.1.num_batches_tracked', 'b_mbconv1_4_running_mean': 'mbconv1.4.running_mean', 'b_mbconv1_4_running_var': 'mbconv1.4.running_var', 'b_mbconv1_4_num_batches_tracked': 'mbconv1.4.num_batches_tracked', 'b_mbconv1_7_running_mean': 'mbconv1.7.running_mean', 'b_mbconv1_7_running_var': 'mbconv1.7.running_var', 'b_mbconv1_7_num_batches_tracked': 'mbconv1.7.num_batches_tracked', 'b_mbconv2_1_running_mean': 'mbconv2.1.running_mean', 'b_mbconv2_1_running_var': 'mbconv2.1.running_var', 'b_mbconv2_1_num_batches_tracked': 'mbconv2.1.num_batches_tracked', 'b_mbconv2_4_running_mean': 'mbconv2.4.running_mean', 'b_mbconv2_4_running_var': 'mbconv2.4.running_var', 'b_mbconv2_4_num_batches_tracked': 'mbconv2.4.num_batches_tracked', 'b_mbconv2_7_running_mean': 'mbconv2.7.running_mean', 'b_mbconv2_7_running_var': 'mbconv2.7.running_var', 'b_mbconv2_7_num_batches_tracked': 'mbconv2.7.num_batches_tracked', 'b_mbconv3_1_running_mean': 'mbconv3.1.running_mean', 'b_mbconv3_1_running_var': 'mbconv3.1.running_var', 'b_mbconv3_1_num_batches_tracked': 'mbconv3.1.num_batches_tracked', 'b_mbconv3_4_running_mean': 'mbconv3.4.running_mean', 'b_mbconv3_4_running_var': 'mbconv3.4.running_var', 'b_mbconv3_4_num_batches_tracked': 'mbconv3.4.num_batches_tracked', 'b_mbconv3_7_running_mean': 'mbconv3.7.running_mean', 'b_mbconv3_7_running_var': 'mbconv3.7.running_var', 'b_mbconv3_7_num_batches_tracked': 'mbconv3.7.num_batches_tracked', 'b_mbconv4_1_running_mean': 'mbconv4.1.running_mean', 'b_mbconv4_1_running_var': 'mbconv4.1.running_var', 'b_mbconv4_1_num_batches_tracked': 'mbconv4.1.num_batches_tracked', 'b_mbconv4_4_running_mean': 'mbconv4.4.running_mean', 'b_mbconv4_4_running_var': 'mbconv4.4.running_var', 'b_mbconv4_4_num_batches_tracked': 'mbconv4.4.num_batches_tracked', 'b_mbconv4_7_running_mean': 'mbconv4.7.running_mean', 'b_mbconv4_7_running_var': 'mbconv4.7.running_var', 'b_mbconv4_7_num_batches_tracked': 'mbconv4.7.num_batches_tracked', 'b_mbconv5_1_running_mean': 'mbconv5.1.running_mean', 'b_mbconv5_1_running_var': 'mbconv5.1.running_var', 'b_mbconv5_1_num_batches_tracked': 'mbconv5.1.num_batches_tracked', 'b_mbconv5_4_running_mean': 'mbconv5.4.running_mean', 'b_mbconv5_4_running_var': 'mbconv5.4.running_var', 'b_mbconv5_4_num_batches_tracked': 'mbconv5.4.num_batches_tracked', 'b_mbconv5_7_running_mean': 'mbconv5.7.running_mean', 'b_mbconv5_7_running_var': 'mbconv5.7.running_var', 'b_mbconv5_7_num_batches_tracked': 'mbconv5.7.num_batches_tracked', 'b_mbconv6_1_running_mean': 'mbconv6.1.running_mean', 'b_mbconv6_1_running_var': 'mbconv6.1.running_var', 'b_mbconv6_1_num_batches_tracked': 'mbconv6.1.num_batches_tracked', 'b_mbconv6_4_running_mean': 'mbconv6.4.running_mean', 'b_mbconv6_4_running_var': 'mbconv6.4.running_var', 'b_mbconv6_4_num_batches_tracked': 'mbconv6.4.num_batches_tracked', 'b_mbconv6_7_running_mean': 'mbconv6.7.running_mean', 'b_mbconv6_7_running_var': 'mbconv6.7.running_var', 'b_mbconv6_7_num_batches_tracked': 'mbconv6.7.num_batches_tracked', 'b_mbconv7_1_running_mean': 'mbconv7.1.running_mean', 'b_mbconv7_1_running_var': 'mbconv7.1.running_var', 'b_mbconv7_1_num_batches_tracked': 'mbconv7.1.num_batches_tracked', 'b_mbconv7_4_running_mean': 'mbconv7.4.running_mean', 'b_mbconv7_4_running_var': 'mbconv7.4.running_var', 'b_mbconv7_4_num_batches_tracked': 'mbconv7.4.num_batches_tracked', 'b_mbconv7_7_running_mean': 'mbconv7.7.running_mean', 'b_mbconv7_7_running_var': 'mbconv7.7.running_var', 'b_mbconv7_7_num_batches_tracked': 'mbconv7.7.num_batches_tracked', 'b_bn2_running_mean': 'bn2.running_mean', 'b_bn2_running_var': 'bn2.running_var', 'b_bn2_num_batches_tracked': 'bn2.num_batches_tracked'}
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
        'p_mbconv1_0_weight'
        'p_mbconv1_1_weight'
        'p_mbconv1_1_bias'
        'p_mbconv1_3_weight'
        'p_mbconv1_4_weight'
        'p_mbconv1_4_bias'
        'p_mbconv1_6_weight'
        'p_mbconv1_7_weight'
        'p_mbconv1_7_bias'
        'p_mbconv2_0_weight'
        'p_mbconv2_1_weight'
        'p_mbconv2_1_bias'
        'p_mbconv2_3_weight'
        'p_mbconv2_4_weight'
        'p_mbconv2_4_bias'
        'p_mbconv2_6_weight'
        'p_mbconv2_7_weight'
        'p_mbconv2_7_bias'
        'p_mbconv3_0_weight'
        'p_mbconv3_1_weight'
        'p_mbconv3_1_bias'
        'p_mbconv3_3_weight'
        'p_mbconv3_4_weight'
        'p_mbconv3_4_bias'
        'p_mbconv3_6_weight'
        'p_mbconv3_7_weight'
        'p_mbconv3_7_bias'
        'p_mbconv4_0_weight'
        'p_mbconv4_1_weight'
        'p_mbconv4_1_bias'
        'p_mbconv4_3_weight'
        'p_mbconv4_4_weight'
        'p_mbconv4_4_bias'
        'p_mbconv4_6_weight'
        'p_mbconv4_7_weight'
        'p_mbconv4_7_bias'
        'p_mbconv5_0_weight'
        'p_mbconv5_1_weight'
        'p_mbconv5_1_bias'
        'p_mbconv5_3_weight'
        'p_mbconv5_4_weight'
        'p_mbconv5_4_bias'
        'p_mbconv5_6_weight'
        'p_mbconv5_7_weight'
        'p_mbconv5_7_bias'
        'p_mbconv6_0_weight'
        'p_mbconv6_1_weight'
        'p_mbconv6_1_bias'
        'p_mbconv6_3_weight'
        'p_mbconv6_4_weight'
        'p_mbconv6_4_bias'
        'p_mbconv6_6_weight'
        'p_mbconv6_7_weight'
        'p_mbconv6_7_bias'
        'p_mbconv7_0_weight'
        'p_mbconv7_1_weight'
        'p_mbconv7_1_bias'
        'p_mbconv7_3_weight'
        'p_mbconv7_4_weight'
        'p_mbconv7_4_bias'
        'p_mbconv7_6_weight'
        'p_mbconv7_7_weight'
        'p_mbconv7_7_bias'
        'p_conv2_weight'
        'p_bn2_weight'
        'p_bn2_bias'
        'p_fc_weight'
        'p_fc_bias'
        'b_bn1_running_mean'
        'b_bn1_running_var'
        'b_bn1_num_batches_tracked'
        'b_mbconv1_1_running_mean'
        'b_mbconv1_1_running_var'
        'b_mbconv1_1_num_batches_tracked'
        'b_mbconv1_4_running_mean'
        'b_mbconv1_4_running_var'
        'b_mbconv1_4_num_batches_tracked'
        'b_mbconv1_7_running_mean'
        'b_mbconv1_7_running_var'
        'b_mbconv1_7_num_batches_tracked'
        'b_mbconv2_1_running_mean'
        'b_mbconv2_1_running_var'
        'b_mbconv2_1_num_batches_tracked'
        'b_mbconv2_4_running_mean'
        'b_mbconv2_4_running_var'
        'b_mbconv2_4_num_batches_tracked'
        'b_mbconv2_7_running_mean'
        'b_mbconv2_7_running_var'
        'b_mbconv2_7_num_batches_tracked'
        'b_mbconv3_1_running_mean'
        'b_mbconv3_1_running_var'
        'b_mbconv3_1_num_batches_tracked'
        'b_mbconv3_4_running_mean'
        'b_mbconv3_4_running_var'
        'b_mbconv3_4_num_batches_tracked'
        'b_mbconv3_7_running_mean'
        'b_mbconv3_7_running_var'
        'b_mbconv3_7_num_batches_tracked'
        'b_mbconv4_1_running_mean'
        'b_mbconv4_1_running_var'
        'b_mbconv4_1_num_batches_tracked'
        'b_mbconv4_4_running_mean'
        'b_mbconv4_4_running_var'
        'b_mbconv4_4_num_batches_tracked'
        'b_mbconv4_7_running_mean'
        'b_mbconv4_7_running_var'
        'b_mbconv4_7_num_batches_tracked'
        'b_mbconv5_1_running_mean'
        'b_mbconv5_1_running_var'
        'b_mbconv5_1_num_batches_tracked'
        'b_mbconv5_4_running_mean'
        'b_mbconv5_4_running_var'
        'b_mbconv5_4_num_batches_tracked'
        'b_mbconv5_7_running_mean'
        'b_mbconv5_7_running_var'
        'b_mbconv5_7_num_batches_tracked'
        'b_mbconv6_1_running_mean'
        'b_mbconv6_1_running_var'
        'b_mbconv6_1_num_batches_tracked'
        'b_mbconv6_4_running_mean'
        'b_mbconv6_4_running_var'
        'b_mbconv6_4_num_batches_tracked'
        'b_mbconv6_7_running_mean'
        'b_mbconv6_7_running_var'
        'b_mbconv6_7_num_batches_tracked'
        'b_mbconv7_1_running_mean'
        'b_mbconv7_1_running_var'
        'b_mbconv7_1_num_batches_tracked'
        'b_mbconv7_4_running_mean'
        'b_mbconv7_4_running_var'
        'b_mbconv7_4_num_batches_tracked'
        'b_mbconv7_7_running_mean'
        'b_mbconv7_7_running_var'
        'b_mbconv7_7_num_batches_tracked'
        'b_bn2_running_mean'
        'b_bn2_running_var'
        'b_bn2_num_batches_tracked'
        'x'
    """
    p_conv1_weight = ph['p_conv1_weight']
    p_bn1_weight = ph['p_bn1_weight']
    p_bn1_bias = ph['p_bn1_bias']
    p_mbconv1_0_weight = ph['p_mbconv1_0_weight']
    p_mbconv1_1_weight = ph['p_mbconv1_1_weight']
    p_mbconv1_1_bias = ph['p_mbconv1_1_bias']
    p_mbconv1_3_weight = ph['p_mbconv1_3_weight']
    p_mbconv1_4_weight = ph['p_mbconv1_4_weight']
    p_mbconv1_4_bias = ph['p_mbconv1_4_bias']
    p_mbconv1_6_weight = ph['p_mbconv1_6_weight']
    p_mbconv1_7_weight = ph['p_mbconv1_7_weight']
    p_mbconv1_7_bias = ph['p_mbconv1_7_bias']
    p_mbconv2_0_weight = ph['p_mbconv2_0_weight']
    p_mbconv2_1_weight = ph['p_mbconv2_1_weight']
    p_mbconv2_1_bias = ph['p_mbconv2_1_bias']
    p_mbconv2_3_weight = ph['p_mbconv2_3_weight']
    p_mbconv2_4_weight = ph['p_mbconv2_4_weight']
    p_mbconv2_4_bias = ph['p_mbconv2_4_bias']
    p_mbconv2_6_weight = ph['p_mbconv2_6_weight']
    p_mbconv2_7_weight = ph['p_mbconv2_7_weight']
    p_mbconv2_7_bias = ph['p_mbconv2_7_bias']
    p_mbconv3_0_weight = ph['p_mbconv3_0_weight']
    p_mbconv3_1_weight = ph['p_mbconv3_1_weight']
    p_mbconv3_1_bias = ph['p_mbconv3_1_bias']
    p_mbconv3_3_weight = ph['p_mbconv3_3_weight']
    p_mbconv3_4_weight = ph['p_mbconv3_4_weight']
    p_mbconv3_4_bias = ph['p_mbconv3_4_bias']
    p_mbconv3_6_weight = ph['p_mbconv3_6_weight']
    p_mbconv3_7_weight = ph['p_mbconv3_7_weight']
    p_mbconv3_7_bias = ph['p_mbconv3_7_bias']
    p_mbconv4_0_weight = ph['p_mbconv4_0_weight']
    p_mbconv4_1_weight = ph['p_mbconv4_1_weight']
    p_mbconv4_1_bias = ph['p_mbconv4_1_bias']
    p_mbconv4_3_weight = ph['p_mbconv4_3_weight']
    p_mbconv4_4_weight = ph['p_mbconv4_4_weight']
    p_mbconv4_4_bias = ph['p_mbconv4_4_bias']
    p_mbconv4_6_weight = ph['p_mbconv4_6_weight']
    p_mbconv4_7_weight = ph['p_mbconv4_7_weight']
    p_mbconv4_7_bias = ph['p_mbconv4_7_bias']
    p_mbconv5_0_weight = ph['p_mbconv5_0_weight']
    p_mbconv5_1_weight = ph['p_mbconv5_1_weight']
    p_mbconv5_1_bias = ph['p_mbconv5_1_bias']
    p_mbconv5_3_weight = ph['p_mbconv5_3_weight']
    p_mbconv5_4_weight = ph['p_mbconv5_4_weight']
    p_mbconv5_4_bias = ph['p_mbconv5_4_bias']
    p_mbconv5_6_weight = ph['p_mbconv5_6_weight']
    p_mbconv5_7_weight = ph['p_mbconv5_7_weight']
    p_mbconv5_7_bias = ph['p_mbconv5_7_bias']
    p_mbconv6_0_weight = ph['p_mbconv6_0_weight']
    p_mbconv6_1_weight = ph['p_mbconv6_1_weight']
    p_mbconv6_1_bias = ph['p_mbconv6_1_bias']
    p_mbconv6_3_weight = ph['p_mbconv6_3_weight']
    p_mbconv6_4_weight = ph['p_mbconv6_4_weight']
    p_mbconv6_4_bias = ph['p_mbconv6_4_bias']
    p_mbconv6_6_weight = ph['p_mbconv6_6_weight']
    p_mbconv6_7_weight = ph['p_mbconv6_7_weight']
    p_mbconv6_7_bias = ph['p_mbconv6_7_bias']
    p_mbconv7_0_weight = ph['p_mbconv7_0_weight']
    p_mbconv7_1_weight = ph['p_mbconv7_1_weight']
    p_mbconv7_1_bias = ph['p_mbconv7_1_bias']
    p_mbconv7_3_weight = ph['p_mbconv7_3_weight']
    p_mbconv7_4_weight = ph['p_mbconv7_4_weight']
    p_mbconv7_4_bias = ph['p_mbconv7_4_bias']
    p_mbconv7_6_weight = ph['p_mbconv7_6_weight']
    p_mbconv7_7_weight = ph['p_mbconv7_7_weight']
    p_mbconv7_7_bias = ph['p_mbconv7_7_bias']
    p_conv2_weight = ph['p_conv2_weight']
    p_bn2_weight = ph['p_bn2_weight']
    p_bn2_bias = ph['p_bn2_bias']
    p_fc_weight = ph['p_fc_weight']
    p_fc_bias = ph['p_fc_bias']
    b_bn1_running_mean = ph['b_bn1_running_mean']
    b_bn1_running_var = ph['b_bn1_running_var']
    b_bn1_num_batches_tracked = ph['b_bn1_num_batches_tracked']
    b_mbconv1_1_running_mean = ph['b_mbconv1_1_running_mean']
    b_mbconv1_1_running_var = ph['b_mbconv1_1_running_var']
    b_mbconv1_1_num_batches_tracked = ph['b_mbconv1_1_num_batches_tracked']
    b_mbconv1_4_running_mean = ph['b_mbconv1_4_running_mean']
    b_mbconv1_4_running_var = ph['b_mbconv1_4_running_var']
    b_mbconv1_4_num_batches_tracked = ph['b_mbconv1_4_num_batches_tracked']
    b_mbconv1_7_running_mean = ph['b_mbconv1_7_running_mean']
    b_mbconv1_7_running_var = ph['b_mbconv1_7_running_var']
    b_mbconv1_7_num_batches_tracked = ph['b_mbconv1_7_num_batches_tracked']
    b_mbconv2_1_running_mean = ph['b_mbconv2_1_running_mean']
    b_mbconv2_1_running_var = ph['b_mbconv2_1_running_var']
    b_mbconv2_1_num_batches_tracked = ph['b_mbconv2_1_num_batches_tracked']
    b_mbconv2_4_running_mean = ph['b_mbconv2_4_running_mean']
    b_mbconv2_4_running_var = ph['b_mbconv2_4_running_var']
    b_mbconv2_4_num_batches_tracked = ph['b_mbconv2_4_num_batches_tracked']
    b_mbconv2_7_running_mean = ph['b_mbconv2_7_running_mean']
    b_mbconv2_7_running_var = ph['b_mbconv2_7_running_var']
    b_mbconv2_7_num_batches_tracked = ph['b_mbconv2_7_num_batches_tracked']
    b_mbconv3_1_running_mean = ph['b_mbconv3_1_running_mean']
    b_mbconv3_1_running_var = ph['b_mbconv3_1_running_var']
    b_mbconv3_1_num_batches_tracked = ph['b_mbconv3_1_num_batches_tracked']
    b_mbconv3_4_running_mean = ph['b_mbconv3_4_running_mean']
    b_mbconv3_4_running_var = ph['b_mbconv3_4_running_var']
    b_mbconv3_4_num_batches_tracked = ph['b_mbconv3_4_num_batches_tracked']
    b_mbconv3_7_running_mean = ph['b_mbconv3_7_running_mean']
    b_mbconv3_7_running_var = ph['b_mbconv3_7_running_var']
    b_mbconv3_7_num_batches_tracked = ph['b_mbconv3_7_num_batches_tracked']
    b_mbconv4_1_running_mean = ph['b_mbconv4_1_running_mean']
    b_mbconv4_1_running_var = ph['b_mbconv4_1_running_var']
    b_mbconv4_1_num_batches_tracked = ph['b_mbconv4_1_num_batches_tracked']
    b_mbconv4_4_running_mean = ph['b_mbconv4_4_running_mean']
    b_mbconv4_4_running_var = ph['b_mbconv4_4_running_var']
    b_mbconv4_4_num_batches_tracked = ph['b_mbconv4_4_num_batches_tracked']
    b_mbconv4_7_running_mean = ph['b_mbconv4_7_running_mean']
    b_mbconv4_7_running_var = ph['b_mbconv4_7_running_var']
    b_mbconv4_7_num_batches_tracked = ph['b_mbconv4_7_num_batches_tracked']
    b_mbconv5_1_running_mean = ph['b_mbconv5_1_running_mean']
    b_mbconv5_1_running_var = ph['b_mbconv5_1_running_var']
    b_mbconv5_1_num_batches_tracked = ph['b_mbconv5_1_num_batches_tracked']
    b_mbconv5_4_running_mean = ph['b_mbconv5_4_running_mean']
    b_mbconv5_4_running_var = ph['b_mbconv5_4_running_var']
    b_mbconv5_4_num_batches_tracked = ph['b_mbconv5_4_num_batches_tracked']
    b_mbconv5_7_running_mean = ph['b_mbconv5_7_running_mean']
    b_mbconv5_7_running_var = ph['b_mbconv5_7_running_var']
    b_mbconv5_7_num_batches_tracked = ph['b_mbconv5_7_num_batches_tracked']
    b_mbconv6_1_running_mean = ph['b_mbconv6_1_running_mean']
    b_mbconv6_1_running_var = ph['b_mbconv6_1_running_var']
    b_mbconv6_1_num_batches_tracked = ph['b_mbconv6_1_num_batches_tracked']
    b_mbconv6_4_running_mean = ph['b_mbconv6_4_running_mean']
    b_mbconv6_4_running_var = ph['b_mbconv6_4_running_var']
    b_mbconv6_4_num_batches_tracked = ph['b_mbconv6_4_num_batches_tracked']
    b_mbconv6_7_running_mean = ph['b_mbconv6_7_running_mean']
    b_mbconv6_7_running_var = ph['b_mbconv6_7_running_var']
    b_mbconv6_7_num_batches_tracked = ph['b_mbconv6_7_num_batches_tracked']
    b_mbconv7_1_running_mean = ph['b_mbconv7_1_running_mean']
    b_mbconv7_1_running_var = ph['b_mbconv7_1_running_var']
    b_mbconv7_1_num_batches_tracked = ph['b_mbconv7_1_num_batches_tracked']
    b_mbconv7_4_running_mean = ph['b_mbconv7_4_running_mean']
    b_mbconv7_4_running_var = ph['b_mbconv7_4_running_var']
    b_mbconv7_4_num_batches_tracked = ph['b_mbconv7_4_num_batches_tracked']
    b_mbconv7_7_running_mean = ph['b_mbconv7_7_running_mean']
    b_mbconv7_7_running_var = ph['b_mbconv7_7_running_var']
    b_mbconv7_7_num_batches_tracked = ph['b_mbconv7_7_num_batches_tracked']
    b_bn2_running_mean = ph['b_bn2_running_mean']
    b_bn2_running_var = ph['b_bn2_running_var']
    b_bn2_num_batches_tracked = ph['b_bn2_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv1_weight, None, [2, 2], [1, 1])
    add_ = torch.ops.aten.add_.Tensor(b_bn1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_bn1_weight, p_bn1_bias, b_bn1_running_mean, b_bn1_running_var, True, 0.1, 1e-05, True)
    relu = torch.ops.aten.relu.default(batch_norm)
    conv2d_1 = torch.ops.aten.conv2d.default(relu, p_mbconv1_0_weight)
    add__1 = torch.ops.aten.add_.Tensor(b_mbconv1_1_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_mbconv1_1_weight, p_mbconv1_1_bias, b_mbconv1_1_running_mean, b_mbconv1_1_running_var, True, 0.1, 1e-05, True)
    hardtanh_ = torch.ops.aten.hardtanh_.default(batch_norm_1, 0.0, 6.0)
    conv2d_2 = torch.ops.aten.conv2d.default(hardtanh_, p_mbconv1_3_weight, None, [1, 1], [1, 1], [1, 1], 32)
    add__2 = torch.ops.aten.add_.Tensor(b_mbconv1_4_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_mbconv1_4_weight, p_mbconv1_4_bias, b_mbconv1_4_running_mean, b_mbconv1_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__1 = torch.ops.aten.hardtanh_.default(batch_norm_2, 0.0, 6.0)
    conv2d_3 = torch.ops.aten.conv2d.default(hardtanh__1, p_mbconv1_6_weight)
    add__3 = torch.ops.aten.add_.Tensor(b_mbconv1_7_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(conv2d_3, p_mbconv1_7_weight, p_mbconv1_7_bias, b_mbconv1_7_running_mean, b_mbconv1_7_running_var, True, 0.1, 1e-05, True)
    conv2d_4 = torch.ops.aten.conv2d.default(batch_norm_3, p_mbconv2_0_weight)
    add__4 = torch.ops.aten.add_.Tensor(b_mbconv2_1_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(conv2d_4, p_mbconv2_1_weight, p_mbconv2_1_bias, b_mbconv2_1_running_mean, b_mbconv2_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__2 = torch.ops.aten.hardtanh_.default(batch_norm_4, 0.0, 6.0)
    conv2d_5 = torch.ops.aten.conv2d.default(hardtanh__2, p_mbconv2_3_weight, None, [2, 2], [1, 1], [1, 1], 96)
    add__5 = torch.ops.aten.add_.Tensor(b_mbconv2_4_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(conv2d_5, p_mbconv2_4_weight, p_mbconv2_4_bias, b_mbconv2_4_running_mean, b_mbconv2_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__3 = torch.ops.aten.hardtanh_.default(batch_norm_5, 0.0, 6.0)
    conv2d_6 = torch.ops.aten.conv2d.default(hardtanh__3, p_mbconv2_6_weight)
    add__6 = torch.ops.aten.add_.Tensor(b_mbconv2_7_num_batches_tracked, 1)
    batch_norm_6 = torch.ops.aten.batch_norm.default(conv2d_6, p_mbconv2_7_weight, p_mbconv2_7_bias, b_mbconv2_7_running_mean, b_mbconv2_7_running_var, True, 0.1, 1e-05, True)
    conv2d_7 = torch.ops.aten.conv2d.default(batch_norm_6, p_mbconv3_0_weight)
    add__7 = torch.ops.aten.add_.Tensor(b_mbconv3_1_num_batches_tracked, 1)
    batch_norm_7 = torch.ops.aten.batch_norm.default(conv2d_7, p_mbconv3_1_weight, p_mbconv3_1_bias, b_mbconv3_1_running_mean, b_mbconv3_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__4 = torch.ops.aten.hardtanh_.default(batch_norm_7, 0.0, 6.0)
    conv2d_8 = torch.ops.aten.conv2d.default(hardtanh__4, p_mbconv3_3_weight, None, [2, 2], [1, 1], [1, 1], 144)
    add__8 = torch.ops.aten.add_.Tensor(b_mbconv3_4_num_batches_tracked, 1)
    batch_norm_8 = torch.ops.aten.batch_norm.default(conv2d_8, p_mbconv3_4_weight, p_mbconv3_4_bias, b_mbconv3_4_running_mean, b_mbconv3_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__5 = torch.ops.aten.hardtanh_.default(batch_norm_8, 0.0, 6.0)
    conv2d_9 = torch.ops.aten.conv2d.default(hardtanh__5, p_mbconv3_6_weight)
    add__9 = torch.ops.aten.add_.Tensor(b_mbconv3_7_num_batches_tracked, 1)
    batch_norm_9 = torch.ops.aten.batch_norm.default(conv2d_9, p_mbconv3_7_weight, p_mbconv3_7_bias, b_mbconv3_7_running_mean, b_mbconv3_7_running_var, True, 0.1, 1e-05, True)
    conv2d_10 = torch.ops.aten.conv2d.default(batch_norm_9, p_mbconv4_0_weight)
    add__10 = torch.ops.aten.add_.Tensor(b_mbconv4_1_num_batches_tracked, 1)
    batch_norm_10 = torch.ops.aten.batch_norm.default(conv2d_10, p_mbconv4_1_weight, p_mbconv4_1_bias, b_mbconv4_1_running_mean, b_mbconv4_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__6 = torch.ops.aten.hardtanh_.default(batch_norm_10, 0.0, 6.0)
    conv2d_11 = torch.ops.aten.conv2d.default(hardtanh__6, p_mbconv4_3_weight, None, [2, 2], [1, 1], [1, 1], 240)
    add__11 = torch.ops.aten.add_.Tensor(b_mbconv4_4_num_batches_tracked, 1)
    batch_norm_11 = torch.ops.aten.batch_norm.default(conv2d_11, p_mbconv4_4_weight, p_mbconv4_4_bias, b_mbconv4_4_running_mean, b_mbconv4_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__7 = torch.ops.aten.hardtanh_.default(batch_norm_11, 0.0, 6.0)
    conv2d_12 = torch.ops.aten.conv2d.default(hardtanh__7, p_mbconv4_6_weight)
    add__12 = torch.ops.aten.add_.Tensor(b_mbconv4_7_num_batches_tracked, 1)
    batch_norm_12 = torch.ops.aten.batch_norm.default(conv2d_12, p_mbconv4_7_weight, p_mbconv4_7_bias, b_mbconv4_7_running_mean, b_mbconv4_7_running_var, True, 0.1, 1e-05, True)
    conv2d_13 = torch.ops.aten.conv2d.default(batch_norm_12, p_mbconv5_0_weight)
    add__13 = torch.ops.aten.add_.Tensor(b_mbconv5_1_num_batches_tracked, 1)
    batch_norm_13 = torch.ops.aten.batch_norm.default(conv2d_13, p_mbconv5_1_weight, p_mbconv5_1_bias, b_mbconv5_1_running_mean, b_mbconv5_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__8 = torch.ops.aten.hardtanh_.default(batch_norm_13, 0.0, 6.0)
    conv2d_14 = torch.ops.aten.conv2d.default(hardtanh__8, p_mbconv5_3_weight, None, [1, 1], [1, 1], [1, 1], 480)
    add__14 = torch.ops.aten.add_.Tensor(b_mbconv5_4_num_batches_tracked, 1)
    batch_norm_14 = torch.ops.aten.batch_norm.default(conv2d_14, p_mbconv5_4_weight, p_mbconv5_4_bias, b_mbconv5_4_running_mean, b_mbconv5_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__9 = torch.ops.aten.hardtanh_.default(batch_norm_14, 0.0, 6.0)
    conv2d_15 = torch.ops.aten.conv2d.default(hardtanh__9, p_mbconv5_6_weight)
    add__15 = torch.ops.aten.add_.Tensor(b_mbconv5_7_num_batches_tracked, 1)
    batch_norm_15 = torch.ops.aten.batch_norm.default(conv2d_15, p_mbconv5_7_weight, p_mbconv5_7_bias, b_mbconv5_7_running_mean, b_mbconv5_7_running_var, True, 0.1, 1e-05, True)
    conv2d_16 = torch.ops.aten.conv2d.default(batch_norm_15, p_mbconv6_0_weight)
    add__16 = torch.ops.aten.add_.Tensor(b_mbconv6_1_num_batches_tracked, 1)
    batch_norm_16 = torch.ops.aten.batch_norm.default(conv2d_16, p_mbconv6_1_weight, p_mbconv6_1_bias, b_mbconv6_1_running_mean, b_mbconv6_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__10 = torch.ops.aten.hardtanh_.default(batch_norm_16, 0.0, 6.0)
    conv2d_17 = torch.ops.aten.conv2d.default(hardtanh__10, p_mbconv6_3_weight, None, [2, 2], [1, 1], [1, 1], 672)
    add__17 = torch.ops.aten.add_.Tensor(b_mbconv6_4_num_batches_tracked, 1)
    batch_norm_17 = torch.ops.aten.batch_norm.default(conv2d_17, p_mbconv6_4_weight, p_mbconv6_4_bias, b_mbconv6_4_running_mean, b_mbconv6_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__11 = torch.ops.aten.hardtanh_.default(batch_norm_17, 0.0, 6.0)
    conv2d_18 = torch.ops.aten.conv2d.default(hardtanh__11, p_mbconv6_6_weight)
    add__18 = torch.ops.aten.add_.Tensor(b_mbconv6_7_num_batches_tracked, 1)
    batch_norm_18 = torch.ops.aten.batch_norm.default(conv2d_18, p_mbconv6_7_weight, p_mbconv6_7_bias, b_mbconv6_7_running_mean, b_mbconv6_7_running_var, True, 0.1, 1e-05, True)
    conv2d_19 = torch.ops.aten.conv2d.default(batch_norm_18, p_mbconv7_0_weight)
    add__19 = torch.ops.aten.add_.Tensor(b_mbconv7_1_num_batches_tracked, 1)
    batch_norm_19 = torch.ops.aten.batch_norm.default(conv2d_19, p_mbconv7_1_weight, p_mbconv7_1_bias, b_mbconv7_1_running_mean, b_mbconv7_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__12 = torch.ops.aten.hardtanh_.default(batch_norm_19, 0.0, 6.0)
    conv2d_20 = torch.ops.aten.conv2d.default(hardtanh__12, p_mbconv7_3_weight, None, [1, 1], [1, 1], [1, 1], 1152)
    add__20 = torch.ops.aten.add_.Tensor(b_mbconv7_4_num_batches_tracked, 1)
    batch_norm_20 = torch.ops.aten.batch_norm.default(conv2d_20, p_mbconv7_4_weight, p_mbconv7_4_bias, b_mbconv7_4_running_mean, b_mbconv7_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__13 = torch.ops.aten.hardtanh_.default(batch_norm_20, 0.0, 6.0)
    conv2d_21 = torch.ops.aten.conv2d.default(hardtanh__13, p_mbconv7_6_weight)
    add__21 = torch.ops.aten.add_.Tensor(b_mbconv7_7_num_batches_tracked, 1)
    batch_norm_21 = torch.ops.aten.batch_norm.default(conv2d_21, p_mbconv7_7_weight, p_mbconv7_7_bias, b_mbconv7_7_running_mean, b_mbconv7_7_running_var, True, 0.1, 1e-05, True)
    conv2d_22 = torch.ops.aten.conv2d.default(batch_norm_21, p_conv2_weight)
    add__22 = torch.ops.aten.add_.Tensor(b_bn2_num_batches_tracked, 1)
    batch_norm_22 = torch.ops.aten.batch_norm.default(conv2d_22, p_bn2_weight, p_bn2_bias, b_bn2_running_mean, b_bn2_running_var, True, 0.1, 1e-05, True)
    relu_1 = torch.ops.aten.relu.default(batch_norm_22)
    adaptive_avg_pool2d = torch.ops.aten.adaptive_avg_pool2d.default(relu_1, [1, 1])
    flatten = torch.ops.aten.flatten.using_ints(adaptive_avg_pool2d, 1)
    linear = torch.ops.aten.linear.default(flatten, p_fc_weight, p_fc_bias)
    return (linear,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, num_classes=1000):
            """
            EfficientNetB1 architecture implementation.

            :param num_classes: The number of output classes (default is 1000 for ImageNet).
            """
            super(Model, self).__init__()
        
            # Initial convolutional layer
            self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(32)
        
            # MBConv blocks
            self.mbconv1 = self._make_mbconv_block(32, 16, 1, 1)
            self.mbconv2 = self._make_mbconv_block(16, 24, 2, 6)
            self.mbconv3 = self._make_mbconv_block(24, 40, 2, 6)
            self.mbconv4 = self._make_mbconv_block(40, 80, 2, 6)
            self.mbconv5 = self._make_mbconv_block(80, 112, 1, 6)
            self.mbconv6 = self._make_mbconv_block(112, 192, 2, 6)
            self.mbconv7 = self._make_mbconv_block(192, 320, 1, 6)
        
            # Final convolutional layer
            self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False)
            self.bn2 = nn.BatchNorm2d(1280)
        
            # Fully connected layer
            self.fc = nn.Linear(1280, num_classes)
    
        def _make_mbconv_block(self, in_channels, out_channels, stride, expand_ratio):
            """
            Creates a MBConv block.

            :param in_channels: Number of input channels.
            :param out_channels: Number of output channels.
            :param stride: Stride of the depthwise convolution.
            :param expand_ratio: Expansion ratio for the hidden layer.
            :return: A sequential MBConv block.
            """
            hidden_dim = round(in_channels * expand_ratio)
            return nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            )
    
        def forward(self, x):
            """
            Forward pass of the EfficientNetB1 model.

            :param x: Input tensor, shape (batch_size, 3, 240, 240)
            :return: Output tensor, shape (batch_size, num_classes)
            """
            x = F.relu(self.bn1(self.conv1(x)))
        
            x = self.mbconv1(x)
            x = self.mbconv2(x)
            x = self.mbconv3(x)
            x = self.mbconv4(x)
            x = self.mbconv5(x)
            x = self.mbconv6(x)
            x = self.mbconv7(x)
        
            x = F.relu(self.bn2(self.conv2(x)))
            x = F.adaptive_avg_pool2d(x, (1, 1))
            x = torch.flatten(x, 1)
            x = self.fc(x)
        
            return x

    # Test code
    batch_size = 10
    input_shape = (3, 240, 240)
    num_classes = 1000

    def get_inputs():
        return [torch.rand(batch_size, *input_shape)]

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