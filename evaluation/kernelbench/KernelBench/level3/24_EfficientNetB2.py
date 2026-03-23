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
    _param_map = {'p_conv1_weight': 'conv1.weight', 'p_bn1_weight': 'bn1.weight', 'p_bn1_bias': 'bn1.bias', 'p_mbconv1_0_weight': 'mbconv1.0.weight', 'p_mbconv1_1_weight': 'mbconv1.1.weight', 'p_mbconv1_1_bias': 'mbconv1.1.bias', 'p_mbconv1_3_weight': 'mbconv1.3.weight', 'p_mbconv1_4_weight': 'mbconv1.4.weight', 'p_mbconv1_4_bias': 'mbconv1.4.bias', 'p_mbconv1_7_weight': 'mbconv1.7.weight', 'p_mbconv1_9_weight': 'mbconv1.9.weight', 'p_mbconv1_11_weight': 'mbconv1.11.weight', 'p_mbconv1_12_weight': 'mbconv1.12.weight', 'p_mbconv1_12_bias': 'mbconv1.12.bias', 'p_mbconv2_0_weight': 'mbconv2.0.weight', 'p_mbconv2_1_weight': 'mbconv2.1.weight', 'p_mbconv2_1_bias': 'mbconv2.1.bias', 'p_mbconv2_3_weight': 'mbconv2.3.weight', 'p_mbconv2_4_weight': 'mbconv2.4.weight', 'p_mbconv2_4_bias': 'mbconv2.4.bias', 'p_mbconv2_7_weight': 'mbconv2.7.weight', 'p_mbconv2_9_weight': 'mbconv2.9.weight', 'p_mbconv2_11_weight': 'mbconv2.11.weight', 'p_mbconv2_12_weight': 'mbconv2.12.weight', 'p_mbconv2_12_bias': 'mbconv2.12.bias', 'p_mbconv3_0_weight': 'mbconv3.0.weight', 'p_mbconv3_1_weight': 'mbconv3.1.weight', 'p_mbconv3_1_bias': 'mbconv3.1.bias', 'p_mbconv3_3_weight': 'mbconv3.3.weight', 'p_mbconv3_4_weight': 'mbconv3.4.weight', 'p_mbconv3_4_bias': 'mbconv3.4.bias', 'p_mbconv3_7_weight': 'mbconv3.7.weight', 'p_mbconv3_9_weight': 'mbconv3.9.weight', 'p_mbconv3_11_weight': 'mbconv3.11.weight', 'p_mbconv3_12_weight': 'mbconv3.12.weight', 'p_mbconv3_12_bias': 'mbconv3.12.bias', 'p_mbconv4_0_weight': 'mbconv4.0.weight', 'p_mbconv4_1_weight': 'mbconv4.1.weight', 'p_mbconv4_1_bias': 'mbconv4.1.bias', 'p_mbconv4_3_weight': 'mbconv4.3.weight', 'p_mbconv4_4_weight': 'mbconv4.4.weight', 'p_mbconv4_4_bias': 'mbconv4.4.bias', 'p_mbconv4_7_weight': 'mbconv4.7.weight', 'p_mbconv4_9_weight': 'mbconv4.9.weight', 'p_mbconv4_11_weight': 'mbconv4.11.weight', 'p_mbconv4_12_weight': 'mbconv4.12.weight', 'p_mbconv4_12_bias': 'mbconv4.12.bias', 'p_mbconv5_0_weight': 'mbconv5.0.weight', 'p_mbconv5_1_weight': 'mbconv5.1.weight', 'p_mbconv5_1_bias': 'mbconv5.1.bias', 'p_mbconv5_3_weight': 'mbconv5.3.weight', 'p_mbconv5_4_weight': 'mbconv5.4.weight', 'p_mbconv5_4_bias': 'mbconv5.4.bias', 'p_mbconv5_7_weight': 'mbconv5.7.weight', 'p_mbconv5_9_weight': 'mbconv5.9.weight', 'p_mbconv5_11_weight': 'mbconv5.11.weight', 'p_mbconv5_12_weight': 'mbconv5.12.weight', 'p_mbconv5_12_bias': 'mbconv5.12.bias', 'p_conv_final_weight': 'conv_final.weight', 'p_bn_final_weight': 'bn_final.weight', 'p_bn_final_bias': 'bn_final.bias', 'p_fc_weight': 'fc.weight', 'p_fc_bias': 'fc.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_bn1_running_mean': 'bn1.running_mean', 'b_bn1_running_var': 'bn1.running_var', 'b_bn1_num_batches_tracked': 'bn1.num_batches_tracked', 'b_mbconv1_1_running_mean': 'mbconv1.1.running_mean', 'b_mbconv1_1_running_var': 'mbconv1.1.running_var', 'b_mbconv1_1_num_batches_tracked': 'mbconv1.1.num_batches_tracked', 'b_mbconv1_4_running_mean': 'mbconv1.4.running_mean', 'b_mbconv1_4_running_var': 'mbconv1.4.running_var', 'b_mbconv1_4_num_batches_tracked': 'mbconv1.4.num_batches_tracked', 'b_mbconv1_12_running_mean': 'mbconv1.12.running_mean', 'b_mbconv1_12_running_var': 'mbconv1.12.running_var', 'b_mbconv1_12_num_batches_tracked': 'mbconv1.12.num_batches_tracked', 'b_mbconv2_1_running_mean': 'mbconv2.1.running_mean', 'b_mbconv2_1_running_var': 'mbconv2.1.running_var', 'b_mbconv2_1_num_batches_tracked': 'mbconv2.1.num_batches_tracked', 'b_mbconv2_4_running_mean': 'mbconv2.4.running_mean', 'b_mbconv2_4_running_var': 'mbconv2.4.running_var', 'b_mbconv2_4_num_batches_tracked': 'mbconv2.4.num_batches_tracked', 'b_mbconv2_12_running_mean': 'mbconv2.12.running_mean', 'b_mbconv2_12_running_var': 'mbconv2.12.running_var', 'b_mbconv2_12_num_batches_tracked': 'mbconv2.12.num_batches_tracked', 'b_mbconv3_1_running_mean': 'mbconv3.1.running_mean', 'b_mbconv3_1_running_var': 'mbconv3.1.running_var', 'b_mbconv3_1_num_batches_tracked': 'mbconv3.1.num_batches_tracked', 'b_mbconv3_4_running_mean': 'mbconv3.4.running_mean', 'b_mbconv3_4_running_var': 'mbconv3.4.running_var', 'b_mbconv3_4_num_batches_tracked': 'mbconv3.4.num_batches_tracked', 'b_mbconv3_12_running_mean': 'mbconv3.12.running_mean', 'b_mbconv3_12_running_var': 'mbconv3.12.running_var', 'b_mbconv3_12_num_batches_tracked': 'mbconv3.12.num_batches_tracked', 'b_mbconv4_1_running_mean': 'mbconv4.1.running_mean', 'b_mbconv4_1_running_var': 'mbconv4.1.running_var', 'b_mbconv4_1_num_batches_tracked': 'mbconv4.1.num_batches_tracked', 'b_mbconv4_4_running_mean': 'mbconv4.4.running_mean', 'b_mbconv4_4_running_var': 'mbconv4.4.running_var', 'b_mbconv4_4_num_batches_tracked': 'mbconv4.4.num_batches_tracked', 'b_mbconv4_12_running_mean': 'mbconv4.12.running_mean', 'b_mbconv4_12_running_var': 'mbconv4.12.running_var', 'b_mbconv4_12_num_batches_tracked': 'mbconv4.12.num_batches_tracked', 'b_mbconv5_1_running_mean': 'mbconv5.1.running_mean', 'b_mbconv5_1_running_var': 'mbconv5.1.running_var', 'b_mbconv5_1_num_batches_tracked': 'mbconv5.1.num_batches_tracked', 'b_mbconv5_4_running_mean': 'mbconv5.4.running_mean', 'b_mbconv5_4_running_var': 'mbconv5.4.running_var', 'b_mbconv5_4_num_batches_tracked': 'mbconv5.4.num_batches_tracked', 'b_mbconv5_12_running_mean': 'mbconv5.12.running_mean', 'b_mbconv5_12_running_var': 'mbconv5.12.running_var', 'b_mbconv5_12_num_batches_tracked': 'mbconv5.12.num_batches_tracked', 'b_bn_final_running_mean': 'bn_final.running_mean', 'b_bn_final_running_var': 'bn_final.running_var', 'b_bn_final_num_batches_tracked': 'bn_final.num_batches_tracked'}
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
        'p_mbconv1_7_weight'
        'p_mbconv1_9_weight'
        'p_mbconv1_11_weight'
        'p_mbconv1_12_weight'
        'p_mbconv1_12_bias'
        'p_mbconv2_0_weight'
        'p_mbconv2_1_weight'
        'p_mbconv2_1_bias'
        'p_mbconv2_3_weight'
        'p_mbconv2_4_weight'
        'p_mbconv2_4_bias'
        'p_mbconv2_7_weight'
        'p_mbconv2_9_weight'
        'p_mbconv2_11_weight'
        'p_mbconv2_12_weight'
        'p_mbconv2_12_bias'
        'p_mbconv3_0_weight'
        'p_mbconv3_1_weight'
        'p_mbconv3_1_bias'
        'p_mbconv3_3_weight'
        'p_mbconv3_4_weight'
        'p_mbconv3_4_bias'
        'p_mbconv3_7_weight'
        'p_mbconv3_9_weight'
        'p_mbconv3_11_weight'
        'p_mbconv3_12_weight'
        'p_mbconv3_12_bias'
        'p_mbconv4_0_weight'
        'p_mbconv4_1_weight'
        'p_mbconv4_1_bias'
        'p_mbconv4_3_weight'
        'p_mbconv4_4_weight'
        'p_mbconv4_4_bias'
        'p_mbconv4_7_weight'
        'p_mbconv4_9_weight'
        'p_mbconv4_11_weight'
        'p_mbconv4_12_weight'
        'p_mbconv4_12_bias'
        'p_mbconv5_0_weight'
        'p_mbconv5_1_weight'
        'p_mbconv5_1_bias'
        'p_mbconv5_3_weight'
        'p_mbconv5_4_weight'
        'p_mbconv5_4_bias'
        'p_mbconv5_7_weight'
        'p_mbconv5_9_weight'
        'p_mbconv5_11_weight'
        'p_mbconv5_12_weight'
        'p_mbconv5_12_bias'
        'p_conv_final_weight'
        'p_bn_final_weight'
        'p_bn_final_bias'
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
        'b_mbconv1_12_running_mean'
        'b_mbconv1_12_running_var'
        'b_mbconv1_12_num_batches_tracked'
        'b_mbconv2_1_running_mean'
        'b_mbconv2_1_running_var'
        'b_mbconv2_1_num_batches_tracked'
        'b_mbconv2_4_running_mean'
        'b_mbconv2_4_running_var'
        'b_mbconv2_4_num_batches_tracked'
        'b_mbconv2_12_running_mean'
        'b_mbconv2_12_running_var'
        'b_mbconv2_12_num_batches_tracked'
        'b_mbconv3_1_running_mean'
        'b_mbconv3_1_running_var'
        'b_mbconv3_1_num_batches_tracked'
        'b_mbconv3_4_running_mean'
        'b_mbconv3_4_running_var'
        'b_mbconv3_4_num_batches_tracked'
        'b_mbconv3_12_running_mean'
        'b_mbconv3_12_running_var'
        'b_mbconv3_12_num_batches_tracked'
        'b_mbconv4_1_running_mean'
        'b_mbconv4_1_running_var'
        'b_mbconv4_1_num_batches_tracked'
        'b_mbconv4_4_running_mean'
        'b_mbconv4_4_running_var'
        'b_mbconv4_4_num_batches_tracked'
        'b_mbconv4_12_running_mean'
        'b_mbconv4_12_running_var'
        'b_mbconv4_12_num_batches_tracked'
        'b_mbconv5_1_running_mean'
        'b_mbconv5_1_running_var'
        'b_mbconv5_1_num_batches_tracked'
        'b_mbconv5_4_running_mean'
        'b_mbconv5_4_running_var'
        'b_mbconv5_4_num_batches_tracked'
        'b_mbconv5_12_running_mean'
        'b_mbconv5_12_running_var'
        'b_mbconv5_12_num_batches_tracked'
        'b_bn_final_running_mean'
        'b_bn_final_running_var'
        'b_bn_final_num_batches_tracked'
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
    p_mbconv1_7_weight = ph['p_mbconv1_7_weight']
    p_mbconv1_9_weight = ph['p_mbconv1_9_weight']
    p_mbconv1_11_weight = ph['p_mbconv1_11_weight']
    p_mbconv1_12_weight = ph['p_mbconv1_12_weight']
    p_mbconv1_12_bias = ph['p_mbconv1_12_bias']
    p_mbconv2_0_weight = ph['p_mbconv2_0_weight']
    p_mbconv2_1_weight = ph['p_mbconv2_1_weight']
    p_mbconv2_1_bias = ph['p_mbconv2_1_bias']
    p_mbconv2_3_weight = ph['p_mbconv2_3_weight']
    p_mbconv2_4_weight = ph['p_mbconv2_4_weight']
    p_mbconv2_4_bias = ph['p_mbconv2_4_bias']
    p_mbconv2_7_weight = ph['p_mbconv2_7_weight']
    p_mbconv2_9_weight = ph['p_mbconv2_9_weight']
    p_mbconv2_11_weight = ph['p_mbconv2_11_weight']
    p_mbconv2_12_weight = ph['p_mbconv2_12_weight']
    p_mbconv2_12_bias = ph['p_mbconv2_12_bias']
    p_mbconv3_0_weight = ph['p_mbconv3_0_weight']
    p_mbconv3_1_weight = ph['p_mbconv3_1_weight']
    p_mbconv3_1_bias = ph['p_mbconv3_1_bias']
    p_mbconv3_3_weight = ph['p_mbconv3_3_weight']
    p_mbconv3_4_weight = ph['p_mbconv3_4_weight']
    p_mbconv3_4_bias = ph['p_mbconv3_4_bias']
    p_mbconv3_7_weight = ph['p_mbconv3_7_weight']
    p_mbconv3_9_weight = ph['p_mbconv3_9_weight']
    p_mbconv3_11_weight = ph['p_mbconv3_11_weight']
    p_mbconv3_12_weight = ph['p_mbconv3_12_weight']
    p_mbconv3_12_bias = ph['p_mbconv3_12_bias']
    p_mbconv4_0_weight = ph['p_mbconv4_0_weight']
    p_mbconv4_1_weight = ph['p_mbconv4_1_weight']
    p_mbconv4_1_bias = ph['p_mbconv4_1_bias']
    p_mbconv4_3_weight = ph['p_mbconv4_3_weight']
    p_mbconv4_4_weight = ph['p_mbconv4_4_weight']
    p_mbconv4_4_bias = ph['p_mbconv4_4_bias']
    p_mbconv4_7_weight = ph['p_mbconv4_7_weight']
    p_mbconv4_9_weight = ph['p_mbconv4_9_weight']
    p_mbconv4_11_weight = ph['p_mbconv4_11_weight']
    p_mbconv4_12_weight = ph['p_mbconv4_12_weight']
    p_mbconv4_12_bias = ph['p_mbconv4_12_bias']
    p_mbconv5_0_weight = ph['p_mbconv5_0_weight']
    p_mbconv5_1_weight = ph['p_mbconv5_1_weight']
    p_mbconv5_1_bias = ph['p_mbconv5_1_bias']
    p_mbconv5_3_weight = ph['p_mbconv5_3_weight']
    p_mbconv5_4_weight = ph['p_mbconv5_4_weight']
    p_mbconv5_4_bias = ph['p_mbconv5_4_bias']
    p_mbconv5_7_weight = ph['p_mbconv5_7_weight']
    p_mbconv5_9_weight = ph['p_mbconv5_9_weight']
    p_mbconv5_11_weight = ph['p_mbconv5_11_weight']
    p_mbconv5_12_weight = ph['p_mbconv5_12_weight']
    p_mbconv5_12_bias = ph['p_mbconv5_12_bias']
    p_conv_final_weight = ph['p_conv_final_weight']
    p_bn_final_weight = ph['p_bn_final_weight']
    p_bn_final_bias = ph['p_bn_final_bias']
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
    b_mbconv1_12_running_mean = ph['b_mbconv1_12_running_mean']
    b_mbconv1_12_running_var = ph['b_mbconv1_12_running_var']
    b_mbconv1_12_num_batches_tracked = ph['b_mbconv1_12_num_batches_tracked']
    b_mbconv2_1_running_mean = ph['b_mbconv2_1_running_mean']
    b_mbconv2_1_running_var = ph['b_mbconv2_1_running_var']
    b_mbconv2_1_num_batches_tracked = ph['b_mbconv2_1_num_batches_tracked']
    b_mbconv2_4_running_mean = ph['b_mbconv2_4_running_mean']
    b_mbconv2_4_running_var = ph['b_mbconv2_4_running_var']
    b_mbconv2_4_num_batches_tracked = ph['b_mbconv2_4_num_batches_tracked']
    b_mbconv2_12_running_mean = ph['b_mbconv2_12_running_mean']
    b_mbconv2_12_running_var = ph['b_mbconv2_12_running_var']
    b_mbconv2_12_num_batches_tracked = ph['b_mbconv2_12_num_batches_tracked']
    b_mbconv3_1_running_mean = ph['b_mbconv3_1_running_mean']
    b_mbconv3_1_running_var = ph['b_mbconv3_1_running_var']
    b_mbconv3_1_num_batches_tracked = ph['b_mbconv3_1_num_batches_tracked']
    b_mbconv3_4_running_mean = ph['b_mbconv3_4_running_mean']
    b_mbconv3_4_running_var = ph['b_mbconv3_4_running_var']
    b_mbconv3_4_num_batches_tracked = ph['b_mbconv3_4_num_batches_tracked']
    b_mbconv3_12_running_mean = ph['b_mbconv3_12_running_mean']
    b_mbconv3_12_running_var = ph['b_mbconv3_12_running_var']
    b_mbconv3_12_num_batches_tracked = ph['b_mbconv3_12_num_batches_tracked']
    b_mbconv4_1_running_mean = ph['b_mbconv4_1_running_mean']
    b_mbconv4_1_running_var = ph['b_mbconv4_1_running_var']
    b_mbconv4_1_num_batches_tracked = ph['b_mbconv4_1_num_batches_tracked']
    b_mbconv4_4_running_mean = ph['b_mbconv4_4_running_mean']
    b_mbconv4_4_running_var = ph['b_mbconv4_4_running_var']
    b_mbconv4_4_num_batches_tracked = ph['b_mbconv4_4_num_batches_tracked']
    b_mbconv4_12_running_mean = ph['b_mbconv4_12_running_mean']
    b_mbconv4_12_running_var = ph['b_mbconv4_12_running_var']
    b_mbconv4_12_num_batches_tracked = ph['b_mbconv4_12_num_batches_tracked']
    b_mbconv5_1_running_mean = ph['b_mbconv5_1_running_mean']
    b_mbconv5_1_running_var = ph['b_mbconv5_1_running_var']
    b_mbconv5_1_num_batches_tracked = ph['b_mbconv5_1_num_batches_tracked']
    b_mbconv5_4_running_mean = ph['b_mbconv5_4_running_mean']
    b_mbconv5_4_running_var = ph['b_mbconv5_4_running_var']
    b_mbconv5_4_num_batches_tracked = ph['b_mbconv5_4_num_batches_tracked']
    b_mbconv5_12_running_mean = ph['b_mbconv5_12_running_mean']
    b_mbconv5_12_running_var = ph['b_mbconv5_12_running_var']
    b_mbconv5_12_num_batches_tracked = ph['b_mbconv5_12_num_batches_tracked']
    b_bn_final_running_mean = ph['b_bn_final_running_mean']
    b_bn_final_running_var = ph['b_bn_final_running_var']
    b_bn_final_num_batches_tracked = ph['b_bn_final_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv1_weight, None, [2, 2], [1, 1])
    add_ = torch.ops.aten.add_.Tensor(b_bn1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_bn1_weight, p_bn1_bias, b_bn1_running_mean, b_bn1_running_var, True, 0.1, 1e-05, True)
    relu_ = torch.ops.aten.relu_.default(batch_norm)
    conv2d_1 = torch.ops.aten.conv2d.default(relu_, p_mbconv1_0_weight)
    add__1 = torch.ops.aten.add_.Tensor(b_mbconv1_1_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_mbconv1_1_weight, p_mbconv1_1_bias, b_mbconv1_1_running_mean, b_mbconv1_1_running_var, True, 0.1, 1e-05, True)
    relu__1 = torch.ops.aten.relu_.default(batch_norm_1)
    conv2d_2 = torch.ops.aten.conv2d.default(relu__1, p_mbconv1_3_weight, None, [1, 1], [1, 1], [1, 1], 96)
    add__2 = torch.ops.aten.add_.Tensor(b_mbconv1_4_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_mbconv1_4_weight, p_mbconv1_4_bias, b_mbconv1_4_running_mean, b_mbconv1_4_running_var, True, 0.1, 1e-05, True)
    relu__2 = torch.ops.aten.relu_.default(batch_norm_2)
    adaptive_avg_pool2d = torch.ops.aten.adaptive_avg_pool2d.default(relu__2, [1, 1])
    conv2d_3 = torch.ops.aten.conv2d.default(adaptive_avg_pool2d, p_mbconv1_7_weight)
    relu__3 = torch.ops.aten.relu_.default(conv2d_3)
    conv2d_4 = torch.ops.aten.conv2d.default(relu__3, p_mbconv1_9_weight)
    sigmoid = torch.ops.aten.sigmoid.default(conv2d_4)
    conv2d_5 = torch.ops.aten.conv2d.default(sigmoid, p_mbconv1_11_weight)
    add__3 = torch.ops.aten.add_.Tensor(b_mbconv1_12_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(conv2d_5, p_mbconv1_12_weight, p_mbconv1_12_bias, b_mbconv1_12_running_mean, b_mbconv1_12_running_var, True, 0.1, 1e-05, True)
    conv2d_6 = torch.ops.aten.conv2d.default(batch_norm_3, p_mbconv2_0_weight)
    add__4 = torch.ops.aten.add_.Tensor(b_mbconv2_1_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(conv2d_6, p_mbconv2_1_weight, p_mbconv2_1_bias, b_mbconv2_1_running_mean, b_mbconv2_1_running_var, True, 0.1, 1e-05, True)
    relu__4 = torch.ops.aten.relu_.default(batch_norm_4)
    conv2d_7 = torch.ops.aten.conv2d.default(relu__4, p_mbconv2_3_weight, None, [2, 2], [1, 1], [1, 1], 576)
    add__5 = torch.ops.aten.add_.Tensor(b_mbconv2_4_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(conv2d_7, p_mbconv2_4_weight, p_mbconv2_4_bias, b_mbconv2_4_running_mean, b_mbconv2_4_running_var, True, 0.1, 1e-05, True)
    relu__5 = torch.ops.aten.relu_.default(batch_norm_5)
    adaptive_avg_pool2d_1 = torch.ops.aten.adaptive_avg_pool2d.default(relu__5, [1, 1])
    conv2d_8 = torch.ops.aten.conv2d.default(adaptive_avg_pool2d_1, p_mbconv2_7_weight)
    relu__6 = torch.ops.aten.relu_.default(conv2d_8)
    conv2d_9 = torch.ops.aten.conv2d.default(relu__6, p_mbconv2_9_weight)
    sigmoid_1 = torch.ops.aten.sigmoid.default(conv2d_9)
    conv2d_10 = torch.ops.aten.conv2d.default(sigmoid_1, p_mbconv2_11_weight)
    add__6 = torch.ops.aten.add_.Tensor(b_mbconv2_12_num_batches_tracked, 1)
    batch_norm_6 = torch.ops.aten.batch_norm.default(conv2d_10, p_mbconv2_12_weight, p_mbconv2_12_bias, b_mbconv2_12_running_mean, b_mbconv2_12_running_var, True, 0.1, 1e-05, True)
    conv2d_11 = torch.ops.aten.conv2d.default(batch_norm_6, p_mbconv3_0_weight)
    add__7 = torch.ops.aten.add_.Tensor(b_mbconv3_1_num_batches_tracked, 1)
    batch_norm_7 = torch.ops.aten.batch_norm.default(conv2d_11, p_mbconv3_1_weight, p_mbconv3_1_bias, b_mbconv3_1_running_mean, b_mbconv3_1_running_var, True, 0.1, 1e-05, True)
    relu__7 = torch.ops.aten.relu_.default(batch_norm_7)
    conv2d_12 = torch.ops.aten.conv2d.default(relu__7, p_mbconv3_3_weight, None, [2, 2], [1, 1], [1, 1], 864)
    add__8 = torch.ops.aten.add_.Tensor(b_mbconv3_4_num_batches_tracked, 1)
    batch_norm_8 = torch.ops.aten.batch_norm.default(conv2d_12, p_mbconv3_4_weight, p_mbconv3_4_bias, b_mbconv3_4_running_mean, b_mbconv3_4_running_var, True, 0.1, 1e-05, True)
    relu__8 = torch.ops.aten.relu_.default(batch_norm_8)
    adaptive_avg_pool2d_2 = torch.ops.aten.adaptive_avg_pool2d.default(relu__8, [1, 1])
    conv2d_13 = torch.ops.aten.conv2d.default(adaptive_avg_pool2d_2, p_mbconv3_7_weight)
    relu__9 = torch.ops.aten.relu_.default(conv2d_13)
    conv2d_14 = torch.ops.aten.conv2d.default(relu__9, p_mbconv3_9_weight)
    sigmoid_2 = torch.ops.aten.sigmoid.default(conv2d_14)
    conv2d_15 = torch.ops.aten.conv2d.default(sigmoid_2, p_mbconv3_11_weight)
    add__9 = torch.ops.aten.add_.Tensor(b_mbconv3_12_num_batches_tracked, 1)
    batch_norm_9 = torch.ops.aten.batch_norm.default(conv2d_15, p_mbconv3_12_weight, p_mbconv3_12_bias, b_mbconv3_12_running_mean, b_mbconv3_12_running_var, True, 0.1, 1e-05, True)
    conv2d_16 = torch.ops.aten.conv2d.default(batch_norm_9, p_mbconv4_0_weight)
    add__10 = torch.ops.aten.add_.Tensor(b_mbconv4_1_num_batches_tracked, 1)
    batch_norm_10 = torch.ops.aten.batch_norm.default(conv2d_16, p_mbconv4_1_weight, p_mbconv4_1_bias, b_mbconv4_1_running_mean, b_mbconv4_1_running_var, True, 0.1, 1e-05, True)
    relu__10 = torch.ops.aten.relu_.default(batch_norm_10)
    conv2d_17 = torch.ops.aten.conv2d.default(relu__10, p_mbconv4_3_weight, None, [2, 2], [1, 1], [1, 1], 1152)
    add__11 = torch.ops.aten.add_.Tensor(b_mbconv4_4_num_batches_tracked, 1)
    batch_norm_11 = torch.ops.aten.batch_norm.default(conv2d_17, p_mbconv4_4_weight, p_mbconv4_4_bias, b_mbconv4_4_running_mean, b_mbconv4_4_running_var, True, 0.1, 1e-05, True)
    relu__11 = torch.ops.aten.relu_.default(batch_norm_11)
    adaptive_avg_pool2d_3 = torch.ops.aten.adaptive_avg_pool2d.default(relu__11, [1, 1])
    conv2d_18 = torch.ops.aten.conv2d.default(adaptive_avg_pool2d_3, p_mbconv4_7_weight)
    relu__12 = torch.ops.aten.relu_.default(conv2d_18)
    conv2d_19 = torch.ops.aten.conv2d.default(relu__12, p_mbconv4_9_weight)
    sigmoid_3 = torch.ops.aten.sigmoid.default(conv2d_19)
    conv2d_20 = torch.ops.aten.conv2d.default(sigmoid_3, p_mbconv4_11_weight)
    add__12 = torch.ops.aten.add_.Tensor(b_mbconv4_12_num_batches_tracked, 1)
    batch_norm_12 = torch.ops.aten.batch_norm.default(conv2d_20, p_mbconv4_12_weight, p_mbconv4_12_bias, b_mbconv4_12_running_mean, b_mbconv4_12_running_var, True, 0.1, 1e-05, True)
    conv2d_21 = torch.ops.aten.conv2d.default(batch_norm_12, p_mbconv5_0_weight)
    add__13 = torch.ops.aten.add_.Tensor(b_mbconv5_1_num_batches_tracked, 1)
    batch_norm_13 = torch.ops.aten.batch_norm.default(conv2d_21, p_mbconv5_1_weight, p_mbconv5_1_bias, b_mbconv5_1_running_mean, b_mbconv5_1_running_var, True, 0.1, 1e-05, True)
    relu__13 = torch.ops.aten.relu_.default(batch_norm_13)
    conv2d_22 = torch.ops.aten.conv2d.default(relu__13, p_mbconv5_3_weight, None, [1, 1], [1, 1], [1, 1], 1728)
    add__14 = torch.ops.aten.add_.Tensor(b_mbconv5_4_num_batches_tracked, 1)
    batch_norm_14 = torch.ops.aten.batch_norm.default(conv2d_22, p_mbconv5_4_weight, p_mbconv5_4_bias, b_mbconv5_4_running_mean, b_mbconv5_4_running_var, True, 0.1, 1e-05, True)
    relu__14 = torch.ops.aten.relu_.default(batch_norm_14)
    adaptive_avg_pool2d_4 = torch.ops.aten.adaptive_avg_pool2d.default(relu__14, [1, 1])
    conv2d_23 = torch.ops.aten.conv2d.default(adaptive_avg_pool2d_4, p_mbconv5_7_weight)
    relu__15 = torch.ops.aten.relu_.default(conv2d_23)
    conv2d_24 = torch.ops.aten.conv2d.default(relu__15, p_mbconv5_9_weight)
    sigmoid_4 = torch.ops.aten.sigmoid.default(conv2d_24)
    conv2d_25 = torch.ops.aten.conv2d.default(sigmoid_4, p_mbconv5_11_weight)
    add__15 = torch.ops.aten.add_.Tensor(b_mbconv5_12_num_batches_tracked, 1)
    batch_norm_15 = torch.ops.aten.batch_norm.default(conv2d_25, p_mbconv5_12_weight, p_mbconv5_12_bias, b_mbconv5_12_running_mean, b_mbconv5_12_running_var, True, 0.1, 1e-05, True)
    conv2d_26 = torch.ops.aten.conv2d.default(batch_norm_15, p_conv_final_weight)
    add__16 = torch.ops.aten.add_.Tensor(b_bn_final_num_batches_tracked, 1)
    batch_norm_16 = torch.ops.aten.batch_norm.default(conv2d_26, p_bn_final_weight, p_bn_final_bias, b_bn_final_running_mean, b_bn_final_running_var, True, 0.1, 1e-05, True)
    relu__16 = torch.ops.aten.relu_.default(batch_norm_16)
    adaptive_avg_pool2d_5 = torch.ops.aten.adaptive_avg_pool2d.default(relu__16, [1, 1])
    flatten = torch.ops.aten.flatten.using_ints(adaptive_avg_pool2d_5, 1)
    linear = torch.ops.aten.linear.default(flatten, p_fc_weight, p_fc_bias)
    return (linear,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, num_classes=1000):
            """
            EfficientNetB2 architecture implementation.

            :param num_classes: The number of output classes (default is 1000 for ImageNet).
            """
            super(Model, self).__init__()
        
            # Define the EfficientNetB2 architecture components
            self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(32)
            self.relu = nn.ReLU(inplace=True)
        
            # Define the MBConv blocks
            self.mbconv1 = self._make_mbconv_block(32, 96, 1, 3)
            self.mbconv2 = self._make_mbconv_block(96, 144, 2, 6)
            self.mbconv3 = self._make_mbconv_block(144, 192, 2, 6)
            self.mbconv4 = self._make_mbconv_block(192, 288, 2, 6)
            self.mbconv5 = self._make_mbconv_block(288, 384, 1, 6)
        
            # Final layers
            self.conv_final = nn.Conv2d(384, 1408, kernel_size=1, stride=1, padding=0, bias=False)
            self.bn_final = nn.BatchNorm2d(1408)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(1408, num_classes)
    
        def _make_mbconv_block(self, in_channels, out_channels, stride, expand_ratio):
            """
            Helper function to create a MBConv block.

            :param in_channels: Number of input channels.
            :param out_channels: Number of output channels.
            :param stride: Stride for the depthwise convolution.
            :param expand_ratio: Expansion ratio for the MBConv block.
            :return: A sequential container of layers forming the MBConv block.
            """
            layers = []
            expanded_channels = in_channels * expand_ratio
        
            # Expansion phase
            if expand_ratio != 1:
                layers.append(nn.Conv2d(in_channels, expanded_channels, kernel_size=1, stride=1, padding=0, bias=False))
                layers.append(nn.BatchNorm2d(expanded_channels))
                layers.append(nn.ReLU(inplace=True))
        
            # Depthwise convolution
            layers.append(nn.Conv2d(expanded_channels, expanded_channels, kernel_size=3, stride=stride, padding=1, groups=expanded_channels, bias=False))
            layers.append(nn.BatchNorm2d(expanded_channels))
            layers.append(nn.ReLU(inplace=True))
        
            # Squeeze and Excitation
            layers.append(nn.AdaptiveAvgPool2d((1, 1)))
            layers.append(nn.Conv2d(expanded_channels, expanded_channels // 4, kernel_size=1, stride=1, padding=0, bias=False))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Conv2d(expanded_channels // 4, expanded_channels, kernel_size=1, stride=1, padding=0, bias=False))
            layers.append(nn.Sigmoid())
        
            # Output phase
            layers.append(nn.Conv2d(expanded_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
        
            return nn.Sequential(*layers)
    
        def forward(self, x):
            """
            Forward pass of the EfficientNetB2 model.

            :param x: The input tensor, shape (batch_size, 3, 224, 224)
            :return: The output tensor, shape (batch_size, num_classes)
            """
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.mbconv1(x)
            x = self.mbconv2(x)
            x = self.mbconv3(x)
            x = self.mbconv4(x)
            x = self.mbconv5(x)
            x = self.relu(self.bn_final(self.conv_final(x)))
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)
            return x

    # Test code
    batch_size = 2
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