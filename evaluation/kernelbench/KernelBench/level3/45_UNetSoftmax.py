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
    _param_map = {'p_encoder1_double_conv_0_weight': 'encoder1.double_conv.0.weight', 'p_encoder1_double_conv_0_bias': 'encoder1.double_conv.0.bias', 'p_encoder1_double_conv_1_weight': 'encoder1.double_conv.1.weight', 'p_encoder1_double_conv_1_bias': 'encoder1.double_conv.1.bias', 'p_encoder1_double_conv_3_weight': 'encoder1.double_conv.3.weight', 'p_encoder1_double_conv_3_bias': 'encoder1.double_conv.3.bias', 'p_encoder1_double_conv_4_weight': 'encoder1.double_conv.4.weight', 'p_encoder1_double_conv_4_bias': 'encoder1.double_conv.4.bias', 'p_encoder2_double_conv_0_weight': 'encoder2.double_conv.0.weight', 'p_encoder2_double_conv_0_bias': 'encoder2.double_conv.0.bias', 'p_encoder2_double_conv_1_weight': 'encoder2.double_conv.1.weight', 'p_encoder2_double_conv_1_bias': 'encoder2.double_conv.1.bias', 'p_encoder2_double_conv_3_weight': 'encoder2.double_conv.3.weight', 'p_encoder2_double_conv_3_bias': 'encoder2.double_conv.3.bias', 'p_encoder2_double_conv_4_weight': 'encoder2.double_conv.4.weight', 'p_encoder2_double_conv_4_bias': 'encoder2.double_conv.4.bias', 'p_encoder3_double_conv_0_weight': 'encoder3.double_conv.0.weight', 'p_encoder3_double_conv_0_bias': 'encoder3.double_conv.0.bias', 'p_encoder3_double_conv_1_weight': 'encoder3.double_conv.1.weight', 'p_encoder3_double_conv_1_bias': 'encoder3.double_conv.1.bias', 'p_encoder3_double_conv_3_weight': 'encoder3.double_conv.3.weight', 'p_encoder3_double_conv_3_bias': 'encoder3.double_conv.3.bias', 'p_encoder3_double_conv_4_weight': 'encoder3.double_conv.4.weight', 'p_encoder3_double_conv_4_bias': 'encoder3.double_conv.4.bias', 'p_encoder4_double_conv_0_weight': 'encoder4.double_conv.0.weight', 'p_encoder4_double_conv_0_bias': 'encoder4.double_conv.0.bias', 'p_encoder4_double_conv_1_weight': 'encoder4.double_conv.1.weight', 'p_encoder4_double_conv_1_bias': 'encoder4.double_conv.1.bias', 'p_encoder4_double_conv_3_weight': 'encoder4.double_conv.3.weight', 'p_encoder4_double_conv_3_bias': 'encoder4.double_conv.3.bias', 'p_encoder4_double_conv_4_weight': 'encoder4.double_conv.4.weight', 'p_encoder4_double_conv_4_bias': 'encoder4.double_conv.4.bias', 'p_bottleneck_double_conv_0_weight': 'bottleneck.double_conv.0.weight', 'p_bottleneck_double_conv_0_bias': 'bottleneck.double_conv.0.bias', 'p_bottleneck_double_conv_1_weight': 'bottleneck.double_conv.1.weight', 'p_bottleneck_double_conv_1_bias': 'bottleneck.double_conv.1.bias', 'p_bottleneck_double_conv_3_weight': 'bottleneck.double_conv.3.weight', 'p_bottleneck_double_conv_3_bias': 'bottleneck.double_conv.3.bias', 'p_bottleneck_double_conv_4_weight': 'bottleneck.double_conv.4.weight', 'p_bottleneck_double_conv_4_bias': 'bottleneck.double_conv.4.bias', 'p_upconv4_weight': 'upconv4.weight', 'p_upconv4_bias': 'upconv4.bias', 'p_decoder4_double_conv_0_weight': 'decoder4.double_conv.0.weight', 'p_decoder4_double_conv_0_bias': 'decoder4.double_conv.0.bias', 'p_decoder4_double_conv_1_weight': 'decoder4.double_conv.1.weight', 'p_decoder4_double_conv_1_bias': 'decoder4.double_conv.1.bias', 'p_decoder4_double_conv_3_weight': 'decoder4.double_conv.3.weight', 'p_decoder4_double_conv_3_bias': 'decoder4.double_conv.3.bias', 'p_decoder4_double_conv_4_weight': 'decoder4.double_conv.4.weight', 'p_decoder4_double_conv_4_bias': 'decoder4.double_conv.4.bias', 'p_upconv3_weight': 'upconv3.weight', 'p_upconv3_bias': 'upconv3.bias', 'p_decoder3_double_conv_0_weight': 'decoder3.double_conv.0.weight', 'p_decoder3_double_conv_0_bias': 'decoder3.double_conv.0.bias', 'p_decoder3_double_conv_1_weight': 'decoder3.double_conv.1.weight', 'p_decoder3_double_conv_1_bias': 'decoder3.double_conv.1.bias', 'p_decoder3_double_conv_3_weight': 'decoder3.double_conv.3.weight', 'p_decoder3_double_conv_3_bias': 'decoder3.double_conv.3.bias', 'p_decoder3_double_conv_4_weight': 'decoder3.double_conv.4.weight', 'p_decoder3_double_conv_4_bias': 'decoder3.double_conv.4.bias', 'p_upconv2_weight': 'upconv2.weight', 'p_upconv2_bias': 'upconv2.bias', 'p_decoder2_double_conv_0_weight': 'decoder2.double_conv.0.weight', 'p_decoder2_double_conv_0_bias': 'decoder2.double_conv.0.bias', 'p_decoder2_double_conv_1_weight': 'decoder2.double_conv.1.weight', 'p_decoder2_double_conv_1_bias': 'decoder2.double_conv.1.bias', 'p_decoder2_double_conv_3_weight': 'decoder2.double_conv.3.weight', 'p_decoder2_double_conv_3_bias': 'decoder2.double_conv.3.bias', 'p_decoder2_double_conv_4_weight': 'decoder2.double_conv.4.weight', 'p_decoder2_double_conv_4_bias': 'decoder2.double_conv.4.bias', 'p_upconv1_weight': 'upconv1.weight', 'p_upconv1_bias': 'upconv1.bias', 'p_decoder1_double_conv_0_weight': 'decoder1.double_conv.0.weight', 'p_decoder1_double_conv_0_bias': 'decoder1.double_conv.0.bias', 'p_decoder1_double_conv_1_weight': 'decoder1.double_conv.1.weight', 'p_decoder1_double_conv_1_bias': 'decoder1.double_conv.1.bias', 'p_decoder1_double_conv_3_weight': 'decoder1.double_conv.3.weight', 'p_decoder1_double_conv_3_bias': 'decoder1.double_conv.3.bias', 'p_decoder1_double_conv_4_weight': 'decoder1.double_conv.4.weight', 'p_decoder1_double_conv_4_bias': 'decoder1.double_conv.4.bias', 'p_final_conv_weight': 'final_conv.weight', 'p_final_conv_bias': 'final_conv.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_encoder1_double_conv_1_running_mean': 'encoder1.double_conv.1.running_mean', 'b_encoder1_double_conv_1_running_var': 'encoder1.double_conv.1.running_var', 'b_encoder1_double_conv_1_num_batches_tracked': 'encoder1.double_conv.1.num_batches_tracked', 'b_encoder1_double_conv_4_running_mean': 'encoder1.double_conv.4.running_mean', 'b_encoder1_double_conv_4_running_var': 'encoder1.double_conv.4.running_var', 'b_encoder1_double_conv_4_num_batches_tracked': 'encoder1.double_conv.4.num_batches_tracked', 'b_encoder2_double_conv_1_running_mean': 'encoder2.double_conv.1.running_mean', 'b_encoder2_double_conv_1_running_var': 'encoder2.double_conv.1.running_var', 'b_encoder2_double_conv_1_num_batches_tracked': 'encoder2.double_conv.1.num_batches_tracked', 'b_encoder2_double_conv_4_running_mean': 'encoder2.double_conv.4.running_mean', 'b_encoder2_double_conv_4_running_var': 'encoder2.double_conv.4.running_var', 'b_encoder2_double_conv_4_num_batches_tracked': 'encoder2.double_conv.4.num_batches_tracked', 'b_encoder3_double_conv_1_running_mean': 'encoder3.double_conv.1.running_mean', 'b_encoder3_double_conv_1_running_var': 'encoder3.double_conv.1.running_var', 'b_encoder3_double_conv_1_num_batches_tracked': 'encoder3.double_conv.1.num_batches_tracked', 'b_encoder3_double_conv_4_running_mean': 'encoder3.double_conv.4.running_mean', 'b_encoder3_double_conv_4_running_var': 'encoder3.double_conv.4.running_var', 'b_encoder3_double_conv_4_num_batches_tracked': 'encoder3.double_conv.4.num_batches_tracked', 'b_encoder4_double_conv_1_running_mean': 'encoder4.double_conv.1.running_mean', 'b_encoder4_double_conv_1_running_var': 'encoder4.double_conv.1.running_var', 'b_encoder4_double_conv_1_num_batches_tracked': 'encoder4.double_conv.1.num_batches_tracked', 'b_encoder4_double_conv_4_running_mean': 'encoder4.double_conv.4.running_mean', 'b_encoder4_double_conv_4_running_var': 'encoder4.double_conv.4.running_var', 'b_encoder4_double_conv_4_num_batches_tracked': 'encoder4.double_conv.4.num_batches_tracked', 'b_bottleneck_double_conv_1_running_mean': 'bottleneck.double_conv.1.running_mean', 'b_bottleneck_double_conv_1_running_var': 'bottleneck.double_conv.1.running_var', 'b_bottleneck_double_conv_1_num_batches_tracked': 'bottleneck.double_conv.1.num_batches_tracked', 'b_bottleneck_double_conv_4_running_mean': 'bottleneck.double_conv.4.running_mean', 'b_bottleneck_double_conv_4_running_var': 'bottleneck.double_conv.4.running_var', 'b_bottleneck_double_conv_4_num_batches_tracked': 'bottleneck.double_conv.4.num_batches_tracked', 'b_decoder4_double_conv_1_running_mean': 'decoder4.double_conv.1.running_mean', 'b_decoder4_double_conv_1_running_var': 'decoder4.double_conv.1.running_var', 'b_decoder4_double_conv_1_num_batches_tracked': 'decoder4.double_conv.1.num_batches_tracked', 'b_decoder4_double_conv_4_running_mean': 'decoder4.double_conv.4.running_mean', 'b_decoder4_double_conv_4_running_var': 'decoder4.double_conv.4.running_var', 'b_decoder4_double_conv_4_num_batches_tracked': 'decoder4.double_conv.4.num_batches_tracked', 'b_decoder3_double_conv_1_running_mean': 'decoder3.double_conv.1.running_mean', 'b_decoder3_double_conv_1_running_var': 'decoder3.double_conv.1.running_var', 'b_decoder3_double_conv_1_num_batches_tracked': 'decoder3.double_conv.1.num_batches_tracked', 'b_decoder3_double_conv_4_running_mean': 'decoder3.double_conv.4.running_mean', 'b_decoder3_double_conv_4_running_var': 'decoder3.double_conv.4.running_var', 'b_decoder3_double_conv_4_num_batches_tracked': 'decoder3.double_conv.4.num_batches_tracked', 'b_decoder2_double_conv_1_running_mean': 'decoder2.double_conv.1.running_mean', 'b_decoder2_double_conv_1_running_var': 'decoder2.double_conv.1.running_var', 'b_decoder2_double_conv_1_num_batches_tracked': 'decoder2.double_conv.1.num_batches_tracked', 'b_decoder2_double_conv_4_running_mean': 'decoder2.double_conv.4.running_mean', 'b_decoder2_double_conv_4_running_var': 'decoder2.double_conv.4.running_var', 'b_decoder2_double_conv_4_num_batches_tracked': 'decoder2.double_conv.4.num_batches_tracked', 'b_decoder1_double_conv_1_running_mean': 'decoder1.double_conv.1.running_mean', 'b_decoder1_double_conv_1_running_var': 'decoder1.double_conv.1.running_var', 'b_decoder1_double_conv_1_num_batches_tracked': 'decoder1.double_conv.1.num_batches_tracked', 'b_decoder1_double_conv_4_running_mean': 'decoder1.double_conv.4.running_mean', 'b_decoder1_double_conv_4_running_var': 'decoder1.double_conv.4.running_var', 'b_decoder1_double_conv_4_num_batches_tracked': 'decoder1.double_conv.4.num_batches_tracked'}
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
        'p_encoder1_double_conv_0_weight'
        'p_encoder1_double_conv_0_bias'
        'p_encoder1_double_conv_1_weight'
        'p_encoder1_double_conv_1_bias'
        'p_encoder1_double_conv_3_weight'
        'p_encoder1_double_conv_3_bias'
        'p_encoder1_double_conv_4_weight'
        'p_encoder1_double_conv_4_bias'
        'p_encoder2_double_conv_0_weight'
        'p_encoder2_double_conv_0_bias'
        'p_encoder2_double_conv_1_weight'
        'p_encoder2_double_conv_1_bias'
        'p_encoder2_double_conv_3_weight'
        'p_encoder2_double_conv_3_bias'
        'p_encoder2_double_conv_4_weight'
        'p_encoder2_double_conv_4_bias'
        'p_encoder3_double_conv_0_weight'
        'p_encoder3_double_conv_0_bias'
        'p_encoder3_double_conv_1_weight'
        'p_encoder3_double_conv_1_bias'
        'p_encoder3_double_conv_3_weight'
        'p_encoder3_double_conv_3_bias'
        'p_encoder3_double_conv_4_weight'
        'p_encoder3_double_conv_4_bias'
        'p_encoder4_double_conv_0_weight'
        'p_encoder4_double_conv_0_bias'
        'p_encoder4_double_conv_1_weight'
        'p_encoder4_double_conv_1_bias'
        'p_encoder4_double_conv_3_weight'
        'p_encoder4_double_conv_3_bias'
        'p_encoder4_double_conv_4_weight'
        'p_encoder4_double_conv_4_bias'
        'p_bottleneck_double_conv_0_weight'
        'p_bottleneck_double_conv_0_bias'
        'p_bottleneck_double_conv_1_weight'
        'p_bottleneck_double_conv_1_bias'
        'p_bottleneck_double_conv_3_weight'
        'p_bottleneck_double_conv_3_bias'
        'p_bottleneck_double_conv_4_weight'
        'p_bottleneck_double_conv_4_bias'
        'p_upconv4_weight'
        'p_upconv4_bias'
        'p_decoder4_double_conv_0_weight'
        'p_decoder4_double_conv_0_bias'
        'p_decoder4_double_conv_1_weight'
        'p_decoder4_double_conv_1_bias'
        'p_decoder4_double_conv_3_weight'
        'p_decoder4_double_conv_3_bias'
        'p_decoder4_double_conv_4_weight'
        'p_decoder4_double_conv_4_bias'
        'p_upconv3_weight'
        'p_upconv3_bias'
        'p_decoder3_double_conv_0_weight'
        'p_decoder3_double_conv_0_bias'
        'p_decoder3_double_conv_1_weight'
        'p_decoder3_double_conv_1_bias'
        'p_decoder3_double_conv_3_weight'
        'p_decoder3_double_conv_3_bias'
        'p_decoder3_double_conv_4_weight'
        'p_decoder3_double_conv_4_bias'
        'p_upconv2_weight'
        'p_upconv2_bias'
        'p_decoder2_double_conv_0_weight'
        'p_decoder2_double_conv_0_bias'
        'p_decoder2_double_conv_1_weight'
        'p_decoder2_double_conv_1_bias'
        'p_decoder2_double_conv_3_weight'
        'p_decoder2_double_conv_3_bias'
        'p_decoder2_double_conv_4_weight'
        'p_decoder2_double_conv_4_bias'
        'p_upconv1_weight'
        'p_upconv1_bias'
        'p_decoder1_double_conv_0_weight'
        'p_decoder1_double_conv_0_bias'
        'p_decoder1_double_conv_1_weight'
        'p_decoder1_double_conv_1_bias'
        'p_decoder1_double_conv_3_weight'
        'p_decoder1_double_conv_3_bias'
        'p_decoder1_double_conv_4_weight'
        'p_decoder1_double_conv_4_bias'
        'p_final_conv_weight'
        'p_final_conv_bias'
        'b_encoder1_double_conv_1_running_mean'
        'b_encoder1_double_conv_1_running_var'
        'b_encoder1_double_conv_1_num_batches_tracked'
        'b_encoder1_double_conv_4_running_mean'
        'b_encoder1_double_conv_4_running_var'
        'b_encoder1_double_conv_4_num_batches_tracked'
        'b_encoder2_double_conv_1_running_mean'
        'b_encoder2_double_conv_1_running_var'
        'b_encoder2_double_conv_1_num_batches_tracked'
        'b_encoder2_double_conv_4_running_mean'
        'b_encoder2_double_conv_4_running_var'
        'b_encoder2_double_conv_4_num_batches_tracked'
        'b_encoder3_double_conv_1_running_mean'
        'b_encoder3_double_conv_1_running_var'
        'b_encoder3_double_conv_1_num_batches_tracked'
        'b_encoder3_double_conv_4_running_mean'
        'b_encoder3_double_conv_4_running_var'
        'b_encoder3_double_conv_4_num_batches_tracked'
        'b_encoder4_double_conv_1_running_mean'
        'b_encoder4_double_conv_1_running_var'
        'b_encoder4_double_conv_1_num_batches_tracked'
        'b_encoder4_double_conv_4_running_mean'
        'b_encoder4_double_conv_4_running_var'
        'b_encoder4_double_conv_4_num_batches_tracked'
        'b_bottleneck_double_conv_1_running_mean'
        'b_bottleneck_double_conv_1_running_var'
        'b_bottleneck_double_conv_1_num_batches_tracked'
        'b_bottleneck_double_conv_4_running_mean'
        'b_bottleneck_double_conv_4_running_var'
        'b_bottleneck_double_conv_4_num_batches_tracked'
        'b_decoder4_double_conv_1_running_mean'
        'b_decoder4_double_conv_1_running_var'
        'b_decoder4_double_conv_1_num_batches_tracked'
        'b_decoder4_double_conv_4_running_mean'
        'b_decoder4_double_conv_4_running_var'
        'b_decoder4_double_conv_4_num_batches_tracked'
        'b_decoder3_double_conv_1_running_mean'
        'b_decoder3_double_conv_1_running_var'
        'b_decoder3_double_conv_1_num_batches_tracked'
        'b_decoder3_double_conv_4_running_mean'
        'b_decoder3_double_conv_4_running_var'
        'b_decoder3_double_conv_4_num_batches_tracked'
        'b_decoder2_double_conv_1_running_mean'
        'b_decoder2_double_conv_1_running_var'
        'b_decoder2_double_conv_1_num_batches_tracked'
        'b_decoder2_double_conv_4_running_mean'
        'b_decoder2_double_conv_4_running_var'
        'b_decoder2_double_conv_4_num_batches_tracked'
        'b_decoder1_double_conv_1_running_mean'
        'b_decoder1_double_conv_1_running_var'
        'b_decoder1_double_conv_1_num_batches_tracked'
        'b_decoder1_double_conv_4_running_mean'
        'b_decoder1_double_conv_4_running_var'
        'b_decoder1_double_conv_4_num_batches_tracked'
        'x'
    """
    p_encoder1_double_conv_0_weight = ph['p_encoder1_double_conv_0_weight']
    p_encoder1_double_conv_0_bias = ph['p_encoder1_double_conv_0_bias']
    p_encoder1_double_conv_1_weight = ph['p_encoder1_double_conv_1_weight']
    p_encoder1_double_conv_1_bias = ph['p_encoder1_double_conv_1_bias']
    p_encoder1_double_conv_3_weight = ph['p_encoder1_double_conv_3_weight']
    p_encoder1_double_conv_3_bias = ph['p_encoder1_double_conv_3_bias']
    p_encoder1_double_conv_4_weight = ph['p_encoder1_double_conv_4_weight']
    p_encoder1_double_conv_4_bias = ph['p_encoder1_double_conv_4_bias']
    p_encoder2_double_conv_0_weight = ph['p_encoder2_double_conv_0_weight']
    p_encoder2_double_conv_0_bias = ph['p_encoder2_double_conv_0_bias']
    p_encoder2_double_conv_1_weight = ph['p_encoder2_double_conv_1_weight']
    p_encoder2_double_conv_1_bias = ph['p_encoder2_double_conv_1_bias']
    p_encoder2_double_conv_3_weight = ph['p_encoder2_double_conv_3_weight']
    p_encoder2_double_conv_3_bias = ph['p_encoder2_double_conv_3_bias']
    p_encoder2_double_conv_4_weight = ph['p_encoder2_double_conv_4_weight']
    p_encoder2_double_conv_4_bias = ph['p_encoder2_double_conv_4_bias']
    p_encoder3_double_conv_0_weight = ph['p_encoder3_double_conv_0_weight']
    p_encoder3_double_conv_0_bias = ph['p_encoder3_double_conv_0_bias']
    p_encoder3_double_conv_1_weight = ph['p_encoder3_double_conv_1_weight']
    p_encoder3_double_conv_1_bias = ph['p_encoder3_double_conv_1_bias']
    p_encoder3_double_conv_3_weight = ph['p_encoder3_double_conv_3_weight']
    p_encoder3_double_conv_3_bias = ph['p_encoder3_double_conv_3_bias']
    p_encoder3_double_conv_4_weight = ph['p_encoder3_double_conv_4_weight']
    p_encoder3_double_conv_4_bias = ph['p_encoder3_double_conv_4_bias']
    p_encoder4_double_conv_0_weight = ph['p_encoder4_double_conv_0_weight']
    p_encoder4_double_conv_0_bias = ph['p_encoder4_double_conv_0_bias']
    p_encoder4_double_conv_1_weight = ph['p_encoder4_double_conv_1_weight']
    p_encoder4_double_conv_1_bias = ph['p_encoder4_double_conv_1_bias']
    p_encoder4_double_conv_3_weight = ph['p_encoder4_double_conv_3_weight']
    p_encoder4_double_conv_3_bias = ph['p_encoder4_double_conv_3_bias']
    p_encoder4_double_conv_4_weight = ph['p_encoder4_double_conv_4_weight']
    p_encoder4_double_conv_4_bias = ph['p_encoder4_double_conv_4_bias']
    p_bottleneck_double_conv_0_weight = ph['p_bottleneck_double_conv_0_weight']
    p_bottleneck_double_conv_0_bias = ph['p_bottleneck_double_conv_0_bias']
    p_bottleneck_double_conv_1_weight = ph['p_bottleneck_double_conv_1_weight']
    p_bottleneck_double_conv_1_bias = ph['p_bottleneck_double_conv_1_bias']
    p_bottleneck_double_conv_3_weight = ph['p_bottleneck_double_conv_3_weight']
    p_bottleneck_double_conv_3_bias = ph['p_bottleneck_double_conv_3_bias']
    p_bottleneck_double_conv_4_weight = ph['p_bottleneck_double_conv_4_weight']
    p_bottleneck_double_conv_4_bias = ph['p_bottleneck_double_conv_4_bias']
    p_upconv4_weight = ph['p_upconv4_weight']
    p_upconv4_bias = ph['p_upconv4_bias']
    p_decoder4_double_conv_0_weight = ph['p_decoder4_double_conv_0_weight']
    p_decoder4_double_conv_0_bias = ph['p_decoder4_double_conv_0_bias']
    p_decoder4_double_conv_1_weight = ph['p_decoder4_double_conv_1_weight']
    p_decoder4_double_conv_1_bias = ph['p_decoder4_double_conv_1_bias']
    p_decoder4_double_conv_3_weight = ph['p_decoder4_double_conv_3_weight']
    p_decoder4_double_conv_3_bias = ph['p_decoder4_double_conv_3_bias']
    p_decoder4_double_conv_4_weight = ph['p_decoder4_double_conv_4_weight']
    p_decoder4_double_conv_4_bias = ph['p_decoder4_double_conv_4_bias']
    p_upconv3_weight = ph['p_upconv3_weight']
    p_upconv3_bias = ph['p_upconv3_bias']
    p_decoder3_double_conv_0_weight = ph['p_decoder3_double_conv_0_weight']
    p_decoder3_double_conv_0_bias = ph['p_decoder3_double_conv_0_bias']
    p_decoder3_double_conv_1_weight = ph['p_decoder3_double_conv_1_weight']
    p_decoder3_double_conv_1_bias = ph['p_decoder3_double_conv_1_bias']
    p_decoder3_double_conv_3_weight = ph['p_decoder3_double_conv_3_weight']
    p_decoder3_double_conv_3_bias = ph['p_decoder3_double_conv_3_bias']
    p_decoder3_double_conv_4_weight = ph['p_decoder3_double_conv_4_weight']
    p_decoder3_double_conv_4_bias = ph['p_decoder3_double_conv_4_bias']
    p_upconv2_weight = ph['p_upconv2_weight']
    p_upconv2_bias = ph['p_upconv2_bias']
    p_decoder2_double_conv_0_weight = ph['p_decoder2_double_conv_0_weight']
    p_decoder2_double_conv_0_bias = ph['p_decoder2_double_conv_0_bias']
    p_decoder2_double_conv_1_weight = ph['p_decoder2_double_conv_1_weight']
    p_decoder2_double_conv_1_bias = ph['p_decoder2_double_conv_1_bias']
    p_decoder2_double_conv_3_weight = ph['p_decoder2_double_conv_3_weight']
    p_decoder2_double_conv_3_bias = ph['p_decoder2_double_conv_3_bias']
    p_decoder2_double_conv_4_weight = ph['p_decoder2_double_conv_4_weight']
    p_decoder2_double_conv_4_bias = ph['p_decoder2_double_conv_4_bias']
    p_upconv1_weight = ph['p_upconv1_weight']
    p_upconv1_bias = ph['p_upconv1_bias']
    p_decoder1_double_conv_0_weight = ph['p_decoder1_double_conv_0_weight']
    p_decoder1_double_conv_0_bias = ph['p_decoder1_double_conv_0_bias']
    p_decoder1_double_conv_1_weight = ph['p_decoder1_double_conv_1_weight']
    p_decoder1_double_conv_1_bias = ph['p_decoder1_double_conv_1_bias']
    p_decoder1_double_conv_3_weight = ph['p_decoder1_double_conv_3_weight']
    p_decoder1_double_conv_3_bias = ph['p_decoder1_double_conv_3_bias']
    p_decoder1_double_conv_4_weight = ph['p_decoder1_double_conv_4_weight']
    p_decoder1_double_conv_4_bias = ph['p_decoder1_double_conv_4_bias']
    p_final_conv_weight = ph['p_final_conv_weight']
    p_final_conv_bias = ph['p_final_conv_bias']
    b_encoder1_double_conv_1_running_mean = ph['b_encoder1_double_conv_1_running_mean']
    b_encoder1_double_conv_1_running_var = ph['b_encoder1_double_conv_1_running_var']
    b_encoder1_double_conv_1_num_batches_tracked = ph['b_encoder1_double_conv_1_num_batches_tracked']
    b_encoder1_double_conv_4_running_mean = ph['b_encoder1_double_conv_4_running_mean']
    b_encoder1_double_conv_4_running_var = ph['b_encoder1_double_conv_4_running_var']
    b_encoder1_double_conv_4_num_batches_tracked = ph['b_encoder1_double_conv_4_num_batches_tracked']
    b_encoder2_double_conv_1_running_mean = ph['b_encoder2_double_conv_1_running_mean']
    b_encoder2_double_conv_1_running_var = ph['b_encoder2_double_conv_1_running_var']
    b_encoder2_double_conv_1_num_batches_tracked = ph['b_encoder2_double_conv_1_num_batches_tracked']
    b_encoder2_double_conv_4_running_mean = ph['b_encoder2_double_conv_4_running_mean']
    b_encoder2_double_conv_4_running_var = ph['b_encoder2_double_conv_4_running_var']
    b_encoder2_double_conv_4_num_batches_tracked = ph['b_encoder2_double_conv_4_num_batches_tracked']
    b_encoder3_double_conv_1_running_mean = ph['b_encoder3_double_conv_1_running_mean']
    b_encoder3_double_conv_1_running_var = ph['b_encoder3_double_conv_1_running_var']
    b_encoder3_double_conv_1_num_batches_tracked = ph['b_encoder3_double_conv_1_num_batches_tracked']
    b_encoder3_double_conv_4_running_mean = ph['b_encoder3_double_conv_4_running_mean']
    b_encoder3_double_conv_4_running_var = ph['b_encoder3_double_conv_4_running_var']
    b_encoder3_double_conv_4_num_batches_tracked = ph['b_encoder3_double_conv_4_num_batches_tracked']
    b_encoder4_double_conv_1_running_mean = ph['b_encoder4_double_conv_1_running_mean']
    b_encoder4_double_conv_1_running_var = ph['b_encoder4_double_conv_1_running_var']
    b_encoder4_double_conv_1_num_batches_tracked = ph['b_encoder4_double_conv_1_num_batches_tracked']
    b_encoder4_double_conv_4_running_mean = ph['b_encoder4_double_conv_4_running_mean']
    b_encoder4_double_conv_4_running_var = ph['b_encoder4_double_conv_4_running_var']
    b_encoder4_double_conv_4_num_batches_tracked = ph['b_encoder4_double_conv_4_num_batches_tracked']
    b_bottleneck_double_conv_1_running_mean = ph['b_bottleneck_double_conv_1_running_mean']
    b_bottleneck_double_conv_1_running_var = ph['b_bottleneck_double_conv_1_running_var']
    b_bottleneck_double_conv_1_num_batches_tracked = ph['b_bottleneck_double_conv_1_num_batches_tracked']
    b_bottleneck_double_conv_4_running_mean = ph['b_bottleneck_double_conv_4_running_mean']
    b_bottleneck_double_conv_4_running_var = ph['b_bottleneck_double_conv_4_running_var']
    b_bottleneck_double_conv_4_num_batches_tracked = ph['b_bottleneck_double_conv_4_num_batches_tracked']
    b_decoder4_double_conv_1_running_mean = ph['b_decoder4_double_conv_1_running_mean']
    b_decoder4_double_conv_1_running_var = ph['b_decoder4_double_conv_1_running_var']
    b_decoder4_double_conv_1_num_batches_tracked = ph['b_decoder4_double_conv_1_num_batches_tracked']
    b_decoder4_double_conv_4_running_mean = ph['b_decoder4_double_conv_4_running_mean']
    b_decoder4_double_conv_4_running_var = ph['b_decoder4_double_conv_4_running_var']
    b_decoder4_double_conv_4_num_batches_tracked = ph['b_decoder4_double_conv_4_num_batches_tracked']
    b_decoder3_double_conv_1_running_mean = ph['b_decoder3_double_conv_1_running_mean']
    b_decoder3_double_conv_1_running_var = ph['b_decoder3_double_conv_1_running_var']
    b_decoder3_double_conv_1_num_batches_tracked = ph['b_decoder3_double_conv_1_num_batches_tracked']
    b_decoder3_double_conv_4_running_mean = ph['b_decoder3_double_conv_4_running_mean']
    b_decoder3_double_conv_4_running_var = ph['b_decoder3_double_conv_4_running_var']
    b_decoder3_double_conv_4_num_batches_tracked = ph['b_decoder3_double_conv_4_num_batches_tracked']
    b_decoder2_double_conv_1_running_mean = ph['b_decoder2_double_conv_1_running_mean']
    b_decoder2_double_conv_1_running_var = ph['b_decoder2_double_conv_1_running_var']
    b_decoder2_double_conv_1_num_batches_tracked = ph['b_decoder2_double_conv_1_num_batches_tracked']
    b_decoder2_double_conv_4_running_mean = ph['b_decoder2_double_conv_4_running_mean']
    b_decoder2_double_conv_4_running_var = ph['b_decoder2_double_conv_4_running_var']
    b_decoder2_double_conv_4_num_batches_tracked = ph['b_decoder2_double_conv_4_num_batches_tracked']
    b_decoder1_double_conv_1_running_mean = ph['b_decoder1_double_conv_1_running_mean']
    b_decoder1_double_conv_1_running_var = ph['b_decoder1_double_conv_1_running_var']
    b_decoder1_double_conv_1_num_batches_tracked = ph['b_decoder1_double_conv_1_num_batches_tracked']
    b_decoder1_double_conv_4_running_mean = ph['b_decoder1_double_conv_4_running_mean']
    b_decoder1_double_conv_4_running_var = ph['b_decoder1_double_conv_4_running_var']
    b_decoder1_double_conv_4_num_batches_tracked = ph['b_decoder1_double_conv_4_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_encoder1_double_conv_0_weight, p_encoder1_double_conv_0_bias, [1, 1], [1, 1])
    add_ = torch.ops.aten.add_.Tensor(b_encoder1_double_conv_1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_encoder1_double_conv_1_weight, p_encoder1_double_conv_1_bias, b_encoder1_double_conv_1_running_mean, b_encoder1_double_conv_1_running_var, True, 0.1, 1e-05, True)
    softmax = torch.ops.aten.softmax.int(batch_norm, -1)
    conv2d_1 = torch.ops.aten.conv2d.default(softmax, p_encoder1_double_conv_3_weight, p_encoder1_double_conv_3_bias, [1, 1], [1, 1])
    add__1 = torch.ops.aten.add_.Tensor(b_encoder1_double_conv_4_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_encoder1_double_conv_4_weight, p_encoder1_double_conv_4_bias, b_encoder1_double_conv_4_running_mean, b_encoder1_double_conv_4_running_var, True, 0.1, 1e-05, True)
    softmax_1 = torch.ops.aten.softmax.int(batch_norm_1, -1)
    max_pool2d = torch.ops.aten.max_pool2d.default(softmax_1, [2, 2], [2, 2])
    conv2d_2 = torch.ops.aten.conv2d.default(max_pool2d, p_encoder2_double_conv_0_weight, p_encoder2_double_conv_0_bias, [1, 1], [1, 1])
    add__2 = torch.ops.aten.add_.Tensor(b_encoder2_double_conv_1_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_encoder2_double_conv_1_weight, p_encoder2_double_conv_1_bias, b_encoder2_double_conv_1_running_mean, b_encoder2_double_conv_1_running_var, True, 0.1, 1e-05, True)
    softmax_2 = torch.ops.aten.softmax.int(batch_norm_2, -1)
    conv2d_3 = torch.ops.aten.conv2d.default(softmax_2, p_encoder2_double_conv_3_weight, p_encoder2_double_conv_3_bias, [1, 1], [1, 1])
    add__3 = torch.ops.aten.add_.Tensor(b_encoder2_double_conv_4_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(conv2d_3, p_encoder2_double_conv_4_weight, p_encoder2_double_conv_4_bias, b_encoder2_double_conv_4_running_mean, b_encoder2_double_conv_4_running_var, True, 0.1, 1e-05, True)
    softmax_3 = torch.ops.aten.softmax.int(batch_norm_3, -1)
    max_pool2d_1 = torch.ops.aten.max_pool2d.default(softmax_3, [2, 2], [2, 2])
    conv2d_4 = torch.ops.aten.conv2d.default(max_pool2d_1, p_encoder3_double_conv_0_weight, p_encoder3_double_conv_0_bias, [1, 1], [1, 1])
    add__4 = torch.ops.aten.add_.Tensor(b_encoder3_double_conv_1_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(conv2d_4, p_encoder3_double_conv_1_weight, p_encoder3_double_conv_1_bias, b_encoder3_double_conv_1_running_mean, b_encoder3_double_conv_1_running_var, True, 0.1, 1e-05, True)
    softmax_4 = torch.ops.aten.softmax.int(batch_norm_4, -1)
    conv2d_5 = torch.ops.aten.conv2d.default(softmax_4, p_encoder3_double_conv_3_weight, p_encoder3_double_conv_3_bias, [1, 1], [1, 1])
    add__5 = torch.ops.aten.add_.Tensor(b_encoder3_double_conv_4_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(conv2d_5, p_encoder3_double_conv_4_weight, p_encoder3_double_conv_4_bias, b_encoder3_double_conv_4_running_mean, b_encoder3_double_conv_4_running_var, True, 0.1, 1e-05, True)
    softmax_5 = torch.ops.aten.softmax.int(batch_norm_5, -1)
    max_pool2d_2 = torch.ops.aten.max_pool2d.default(softmax_5, [2, 2], [2, 2])
    conv2d_6 = torch.ops.aten.conv2d.default(max_pool2d_2, p_encoder4_double_conv_0_weight, p_encoder4_double_conv_0_bias, [1, 1], [1, 1])
    add__6 = torch.ops.aten.add_.Tensor(b_encoder4_double_conv_1_num_batches_tracked, 1)
    batch_norm_6 = torch.ops.aten.batch_norm.default(conv2d_6, p_encoder4_double_conv_1_weight, p_encoder4_double_conv_1_bias, b_encoder4_double_conv_1_running_mean, b_encoder4_double_conv_1_running_var, True, 0.1, 1e-05, True)
    softmax_6 = torch.ops.aten.softmax.int(batch_norm_6, -1)
    conv2d_7 = torch.ops.aten.conv2d.default(softmax_6, p_encoder4_double_conv_3_weight, p_encoder4_double_conv_3_bias, [1, 1], [1, 1])
    add__7 = torch.ops.aten.add_.Tensor(b_encoder4_double_conv_4_num_batches_tracked, 1)
    batch_norm_7 = torch.ops.aten.batch_norm.default(conv2d_7, p_encoder4_double_conv_4_weight, p_encoder4_double_conv_4_bias, b_encoder4_double_conv_4_running_mean, b_encoder4_double_conv_4_running_var, True, 0.1, 1e-05, True)
    softmax_7 = torch.ops.aten.softmax.int(batch_norm_7, -1)
    max_pool2d_3 = torch.ops.aten.max_pool2d.default(softmax_7, [2, 2], [2, 2])
    conv2d_8 = torch.ops.aten.conv2d.default(max_pool2d_3, p_bottleneck_double_conv_0_weight, p_bottleneck_double_conv_0_bias, [1, 1], [1, 1])
    add__8 = torch.ops.aten.add_.Tensor(b_bottleneck_double_conv_1_num_batches_tracked, 1)
    batch_norm_8 = torch.ops.aten.batch_norm.default(conv2d_8, p_bottleneck_double_conv_1_weight, p_bottleneck_double_conv_1_bias, b_bottleneck_double_conv_1_running_mean, b_bottleneck_double_conv_1_running_var, True, 0.1, 1e-05, True)
    softmax_8 = torch.ops.aten.softmax.int(batch_norm_8, -1)
    conv2d_9 = torch.ops.aten.conv2d.default(softmax_8, p_bottleneck_double_conv_3_weight, p_bottleneck_double_conv_3_bias, [1, 1], [1, 1])
    add__9 = torch.ops.aten.add_.Tensor(b_bottleneck_double_conv_4_num_batches_tracked, 1)
    batch_norm_9 = torch.ops.aten.batch_norm.default(conv2d_9, p_bottleneck_double_conv_4_weight, p_bottleneck_double_conv_4_bias, b_bottleneck_double_conv_4_running_mean, b_bottleneck_double_conv_4_running_var, True, 0.1, 1e-05, True)
    softmax_9 = torch.ops.aten.softmax.int(batch_norm_9, -1)
    conv_transpose2d = torch.ops.aten.conv_transpose2d.input(softmax_9, p_upconv4_weight, p_upconv4_bias, [2, 2])
    cat = torch.ops.aten.cat.default([conv_transpose2d, softmax_7], 1)
    conv2d_10 = torch.ops.aten.conv2d.default(cat, p_decoder4_double_conv_0_weight, p_decoder4_double_conv_0_bias, [1, 1], [1, 1])
    add__10 = torch.ops.aten.add_.Tensor(b_decoder4_double_conv_1_num_batches_tracked, 1)
    batch_norm_10 = torch.ops.aten.batch_norm.default(conv2d_10, p_decoder4_double_conv_1_weight, p_decoder4_double_conv_1_bias, b_decoder4_double_conv_1_running_mean, b_decoder4_double_conv_1_running_var, True, 0.1, 1e-05, True)
    softmax_10 = torch.ops.aten.softmax.int(batch_norm_10, -1)
    conv2d_11 = torch.ops.aten.conv2d.default(softmax_10, p_decoder4_double_conv_3_weight, p_decoder4_double_conv_3_bias, [1, 1], [1, 1])
    add__11 = torch.ops.aten.add_.Tensor(b_decoder4_double_conv_4_num_batches_tracked, 1)
    batch_norm_11 = torch.ops.aten.batch_norm.default(conv2d_11, p_decoder4_double_conv_4_weight, p_decoder4_double_conv_4_bias, b_decoder4_double_conv_4_running_mean, b_decoder4_double_conv_4_running_var, True, 0.1, 1e-05, True)
    softmax_11 = torch.ops.aten.softmax.int(batch_norm_11, -1)
    conv_transpose2d_1 = torch.ops.aten.conv_transpose2d.input(softmax_11, p_upconv3_weight, p_upconv3_bias, [2, 2])
    cat_1 = torch.ops.aten.cat.default([conv_transpose2d_1, softmax_5], 1)
    conv2d_12 = torch.ops.aten.conv2d.default(cat_1, p_decoder3_double_conv_0_weight, p_decoder3_double_conv_0_bias, [1, 1], [1, 1])
    add__12 = torch.ops.aten.add_.Tensor(b_decoder3_double_conv_1_num_batches_tracked, 1)
    batch_norm_12 = torch.ops.aten.batch_norm.default(conv2d_12, p_decoder3_double_conv_1_weight, p_decoder3_double_conv_1_bias, b_decoder3_double_conv_1_running_mean, b_decoder3_double_conv_1_running_var, True, 0.1, 1e-05, True)
    softmax_12 = torch.ops.aten.softmax.int(batch_norm_12, -1)
    conv2d_13 = torch.ops.aten.conv2d.default(softmax_12, p_decoder3_double_conv_3_weight, p_decoder3_double_conv_3_bias, [1, 1], [1, 1])
    add__13 = torch.ops.aten.add_.Tensor(b_decoder3_double_conv_4_num_batches_tracked, 1)
    batch_norm_13 = torch.ops.aten.batch_norm.default(conv2d_13, p_decoder3_double_conv_4_weight, p_decoder3_double_conv_4_bias, b_decoder3_double_conv_4_running_mean, b_decoder3_double_conv_4_running_var, True, 0.1, 1e-05, True)
    softmax_13 = torch.ops.aten.softmax.int(batch_norm_13, -1)
    conv_transpose2d_2 = torch.ops.aten.conv_transpose2d.input(softmax_13, p_upconv2_weight, p_upconv2_bias, [2, 2])
    cat_2 = torch.ops.aten.cat.default([conv_transpose2d_2, softmax_3], 1)
    conv2d_14 = torch.ops.aten.conv2d.default(cat_2, p_decoder2_double_conv_0_weight, p_decoder2_double_conv_0_bias, [1, 1], [1, 1])
    add__14 = torch.ops.aten.add_.Tensor(b_decoder2_double_conv_1_num_batches_tracked, 1)
    batch_norm_14 = torch.ops.aten.batch_norm.default(conv2d_14, p_decoder2_double_conv_1_weight, p_decoder2_double_conv_1_bias, b_decoder2_double_conv_1_running_mean, b_decoder2_double_conv_1_running_var, True, 0.1, 1e-05, True)
    softmax_14 = torch.ops.aten.softmax.int(batch_norm_14, -1)
    conv2d_15 = torch.ops.aten.conv2d.default(softmax_14, p_decoder2_double_conv_3_weight, p_decoder2_double_conv_3_bias, [1, 1], [1, 1])
    add__15 = torch.ops.aten.add_.Tensor(b_decoder2_double_conv_4_num_batches_tracked, 1)
    batch_norm_15 = torch.ops.aten.batch_norm.default(conv2d_15, p_decoder2_double_conv_4_weight, p_decoder2_double_conv_4_bias, b_decoder2_double_conv_4_running_mean, b_decoder2_double_conv_4_running_var, True, 0.1, 1e-05, True)
    softmax_15 = torch.ops.aten.softmax.int(batch_norm_15, -1)
    conv_transpose2d_3 = torch.ops.aten.conv_transpose2d.input(softmax_15, p_upconv1_weight, p_upconv1_bias, [2, 2])
    cat_3 = torch.ops.aten.cat.default([conv_transpose2d_3, softmax_1], 1)
    conv2d_16 = torch.ops.aten.conv2d.default(cat_3, p_decoder1_double_conv_0_weight, p_decoder1_double_conv_0_bias, [1, 1], [1, 1])
    add__16 = torch.ops.aten.add_.Tensor(b_decoder1_double_conv_1_num_batches_tracked, 1)
    batch_norm_16 = torch.ops.aten.batch_norm.default(conv2d_16, p_decoder1_double_conv_1_weight, p_decoder1_double_conv_1_bias, b_decoder1_double_conv_1_running_mean, b_decoder1_double_conv_1_running_var, True, 0.1, 1e-05, True)
    softmax_16 = torch.ops.aten.softmax.int(batch_norm_16, -1)
    conv2d_17 = torch.ops.aten.conv2d.default(softmax_16, p_decoder1_double_conv_3_weight, p_decoder1_double_conv_3_bias, [1, 1], [1, 1])
    add__17 = torch.ops.aten.add_.Tensor(b_decoder1_double_conv_4_num_batches_tracked, 1)
    batch_norm_17 = torch.ops.aten.batch_norm.default(conv2d_17, p_decoder1_double_conv_4_weight, p_decoder1_double_conv_4_bias, b_decoder1_double_conv_4_running_mean, b_decoder1_double_conv_4_running_var, True, 0.1, 1e-05, True)
    softmax_17 = torch.ops.aten.softmax.int(batch_norm_17, -1)
    conv2d_18 = torch.ops.aten.conv2d.default(softmax_17, p_final_conv_weight, p_final_conv_bias)
    return (conv2d_18,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    # U-Net Implementation
    class DoubleConv(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.double_conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.Softmax(dim=-1),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.Softmax(dim=-1)
            )

        def forward(self, x):
            return self.double_conv(x)

    class Model(nn.Module):
        def __init__(self, in_channels, out_channels, features):
            """
            :param in_channels: Number of input channels
            :param out_channels: Number of output channels
            :param features: Number of base features (will be doubled in each layer)
            """
            super(Model, self).__init__()
            self.encoder1 = DoubleConv(in_channels, features)
            self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.encoder2 = DoubleConv(features, features * 2)
            self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.encoder3 = DoubleConv(features * 2, features * 4)
            self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.encoder4 = DoubleConv(features * 4, features * 8)
            self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

            self.bottleneck = DoubleConv(features * 8, features * 16)

            self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
            self.decoder4 = DoubleConv(features * 16, features * 8)
            self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
            self.decoder3 = DoubleConv(features * 8, features * 4)
            self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
            self.decoder2 = DoubleConv(features * 4, features * 2)
            self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
            self.decoder1 = DoubleConv(features * 2, features)

            self.final_conv = nn.Conv2d(features, out_channels, kernel_size=1)

        def forward(self, x):
            """
            :param x: Input tensor, shape (batch_size, in_channels, height, width)
            :return: Output tensor, shape (batch_size, out_channels, height, width)
            """
            enc1 = self.encoder1(x)
            enc2 = self.encoder2(self.pool1(enc1))
            enc3 = self.encoder3(self.pool2(enc2))
            enc4 = self.encoder4(self.pool3(enc3))

            bottleneck = self.bottleneck(self.pool4(enc4))

            dec4 = self.upconv4(bottleneck)
            dec4 = torch.cat((dec4, enc4), dim=1)
            dec4 = self.decoder4(dec4)
            dec3 = self.upconv3(dec4)
            dec3 = torch.cat((dec3, enc3), dim=1)
            dec3 = self.decoder3(dec3)
            dec2 = self.upconv2(dec3)
            dec2 = torch.cat((dec2, enc2), dim=1)
            dec2 = self.decoder2(dec2)
            dec1 = self.upconv1(dec2)
            dec1 = torch.cat((dec1, enc1), dim=1)
            dec1 = self.decoder1(dec1)

            return self.final_conv(dec1)
    
    batch_size = 8
    in_channels = 8
    out_channels = 4
    height = 64
    width = 512
    features = 64
    # Test code for UNet
    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, features]


    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)