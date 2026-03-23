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
    _param_map = {'p_model_0_0_weight': 'model.0.0.weight', 'p_model_0_1_weight': 'model.0.1.weight', 'p_model_0_1_bias': 'model.0.1.bias', 'p_model_1_0_weight': 'model.1.0.weight', 'p_model_1_1_weight': 'model.1.1.weight', 'p_model_1_1_bias': 'model.1.1.bias', 'p_model_1_3_weight': 'model.1.3.weight', 'p_model_1_4_weight': 'model.1.4.weight', 'p_model_1_4_bias': 'model.1.4.bias', 'p_model_2_0_weight': 'model.2.0.weight', 'p_model_2_1_weight': 'model.2.1.weight', 'p_model_2_1_bias': 'model.2.1.bias', 'p_model_2_3_weight': 'model.2.3.weight', 'p_model_2_4_weight': 'model.2.4.weight', 'p_model_2_4_bias': 'model.2.4.bias', 'p_model_3_0_weight': 'model.3.0.weight', 'p_model_3_1_weight': 'model.3.1.weight', 'p_model_3_1_bias': 'model.3.1.bias', 'p_model_3_3_weight': 'model.3.3.weight', 'p_model_3_4_weight': 'model.3.4.weight', 'p_model_3_4_bias': 'model.3.4.bias', 'p_model_4_0_weight': 'model.4.0.weight', 'p_model_4_1_weight': 'model.4.1.weight', 'p_model_4_1_bias': 'model.4.1.bias', 'p_model_4_3_weight': 'model.4.3.weight', 'p_model_4_4_weight': 'model.4.4.weight', 'p_model_4_4_bias': 'model.4.4.bias', 'p_model_5_0_weight': 'model.5.0.weight', 'p_model_5_1_weight': 'model.5.1.weight', 'p_model_5_1_bias': 'model.5.1.bias', 'p_model_5_3_weight': 'model.5.3.weight', 'p_model_5_4_weight': 'model.5.4.weight', 'p_model_5_4_bias': 'model.5.4.bias', 'p_model_6_0_weight': 'model.6.0.weight', 'p_model_6_1_weight': 'model.6.1.weight', 'p_model_6_1_bias': 'model.6.1.bias', 'p_model_6_3_weight': 'model.6.3.weight', 'p_model_6_4_weight': 'model.6.4.weight', 'p_model_6_4_bias': 'model.6.4.bias', 'p_model_7_0_weight': 'model.7.0.weight', 'p_model_7_1_weight': 'model.7.1.weight', 'p_model_7_1_bias': 'model.7.1.bias', 'p_model_7_3_weight': 'model.7.3.weight', 'p_model_7_4_weight': 'model.7.4.weight', 'p_model_7_4_bias': 'model.7.4.bias', 'p_model_8_0_weight': 'model.8.0.weight', 'p_model_8_1_weight': 'model.8.1.weight', 'p_model_8_1_bias': 'model.8.1.bias', 'p_model_8_3_weight': 'model.8.3.weight', 'p_model_8_4_weight': 'model.8.4.weight', 'p_model_8_4_bias': 'model.8.4.bias', 'p_model_9_0_weight': 'model.9.0.weight', 'p_model_9_1_weight': 'model.9.1.weight', 'p_model_9_1_bias': 'model.9.1.bias', 'p_model_9_3_weight': 'model.9.3.weight', 'p_model_9_4_weight': 'model.9.4.weight', 'p_model_9_4_bias': 'model.9.4.bias', 'p_model_10_0_weight': 'model.10.0.weight', 'p_model_10_1_weight': 'model.10.1.weight', 'p_model_10_1_bias': 'model.10.1.bias', 'p_model_10_3_weight': 'model.10.3.weight', 'p_model_10_4_weight': 'model.10.4.weight', 'p_model_10_4_bias': 'model.10.4.bias', 'p_model_11_0_weight': 'model.11.0.weight', 'p_model_11_1_weight': 'model.11.1.weight', 'p_model_11_1_bias': 'model.11.1.bias', 'p_model_11_3_weight': 'model.11.3.weight', 'p_model_11_4_weight': 'model.11.4.weight', 'p_model_11_4_bias': 'model.11.4.bias', 'p_model_12_0_weight': 'model.12.0.weight', 'p_model_12_1_weight': 'model.12.1.weight', 'p_model_12_1_bias': 'model.12.1.bias', 'p_model_12_3_weight': 'model.12.3.weight', 'p_model_12_4_weight': 'model.12.4.weight', 'p_model_12_4_bias': 'model.12.4.bias', 'p_model_13_0_weight': 'model.13.0.weight', 'p_model_13_1_weight': 'model.13.1.weight', 'p_model_13_1_bias': 'model.13.1.bias', 'p_model_13_3_weight': 'model.13.3.weight', 'p_model_13_4_weight': 'model.13.4.weight', 'p_model_13_4_bias': 'model.13.4.bias', 'p_fc_weight': 'fc.weight', 'p_fc_bias': 'fc.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_model_0_1_running_mean': 'model.0.1.running_mean', 'b_model_0_1_running_var': 'model.0.1.running_var', 'b_model_0_1_num_batches_tracked': 'model.0.1.num_batches_tracked', 'b_model_1_1_running_mean': 'model.1.1.running_mean', 'b_model_1_1_running_var': 'model.1.1.running_var', 'b_model_1_1_num_batches_tracked': 'model.1.1.num_batches_tracked', 'b_model_1_4_running_mean': 'model.1.4.running_mean', 'b_model_1_4_running_var': 'model.1.4.running_var', 'b_model_1_4_num_batches_tracked': 'model.1.4.num_batches_tracked', 'b_model_2_1_running_mean': 'model.2.1.running_mean', 'b_model_2_1_running_var': 'model.2.1.running_var', 'b_model_2_1_num_batches_tracked': 'model.2.1.num_batches_tracked', 'b_model_2_4_running_mean': 'model.2.4.running_mean', 'b_model_2_4_running_var': 'model.2.4.running_var', 'b_model_2_4_num_batches_tracked': 'model.2.4.num_batches_tracked', 'b_model_3_1_running_mean': 'model.3.1.running_mean', 'b_model_3_1_running_var': 'model.3.1.running_var', 'b_model_3_1_num_batches_tracked': 'model.3.1.num_batches_tracked', 'b_model_3_4_running_mean': 'model.3.4.running_mean', 'b_model_3_4_running_var': 'model.3.4.running_var', 'b_model_3_4_num_batches_tracked': 'model.3.4.num_batches_tracked', 'b_model_4_1_running_mean': 'model.4.1.running_mean', 'b_model_4_1_running_var': 'model.4.1.running_var', 'b_model_4_1_num_batches_tracked': 'model.4.1.num_batches_tracked', 'b_model_4_4_running_mean': 'model.4.4.running_mean', 'b_model_4_4_running_var': 'model.4.4.running_var', 'b_model_4_4_num_batches_tracked': 'model.4.4.num_batches_tracked', 'b_model_5_1_running_mean': 'model.5.1.running_mean', 'b_model_5_1_running_var': 'model.5.1.running_var', 'b_model_5_1_num_batches_tracked': 'model.5.1.num_batches_tracked', 'b_model_5_4_running_mean': 'model.5.4.running_mean', 'b_model_5_4_running_var': 'model.5.4.running_var', 'b_model_5_4_num_batches_tracked': 'model.5.4.num_batches_tracked', 'b_model_6_1_running_mean': 'model.6.1.running_mean', 'b_model_6_1_running_var': 'model.6.1.running_var', 'b_model_6_1_num_batches_tracked': 'model.6.1.num_batches_tracked', 'b_model_6_4_running_mean': 'model.6.4.running_mean', 'b_model_6_4_running_var': 'model.6.4.running_var', 'b_model_6_4_num_batches_tracked': 'model.6.4.num_batches_tracked', 'b_model_7_1_running_mean': 'model.7.1.running_mean', 'b_model_7_1_running_var': 'model.7.1.running_var', 'b_model_7_1_num_batches_tracked': 'model.7.1.num_batches_tracked', 'b_model_7_4_running_mean': 'model.7.4.running_mean', 'b_model_7_4_running_var': 'model.7.4.running_var', 'b_model_7_4_num_batches_tracked': 'model.7.4.num_batches_tracked', 'b_model_8_1_running_mean': 'model.8.1.running_mean', 'b_model_8_1_running_var': 'model.8.1.running_var', 'b_model_8_1_num_batches_tracked': 'model.8.1.num_batches_tracked', 'b_model_8_4_running_mean': 'model.8.4.running_mean', 'b_model_8_4_running_var': 'model.8.4.running_var', 'b_model_8_4_num_batches_tracked': 'model.8.4.num_batches_tracked', 'b_model_9_1_running_mean': 'model.9.1.running_mean', 'b_model_9_1_running_var': 'model.9.1.running_var', 'b_model_9_1_num_batches_tracked': 'model.9.1.num_batches_tracked', 'b_model_9_4_running_mean': 'model.9.4.running_mean', 'b_model_9_4_running_var': 'model.9.4.running_var', 'b_model_9_4_num_batches_tracked': 'model.9.4.num_batches_tracked', 'b_model_10_1_running_mean': 'model.10.1.running_mean', 'b_model_10_1_running_var': 'model.10.1.running_var', 'b_model_10_1_num_batches_tracked': 'model.10.1.num_batches_tracked', 'b_model_10_4_running_mean': 'model.10.4.running_mean', 'b_model_10_4_running_var': 'model.10.4.running_var', 'b_model_10_4_num_batches_tracked': 'model.10.4.num_batches_tracked', 'b_model_11_1_running_mean': 'model.11.1.running_mean', 'b_model_11_1_running_var': 'model.11.1.running_var', 'b_model_11_1_num_batches_tracked': 'model.11.1.num_batches_tracked', 'b_model_11_4_running_mean': 'model.11.4.running_mean', 'b_model_11_4_running_var': 'model.11.4.running_var', 'b_model_11_4_num_batches_tracked': 'model.11.4.num_batches_tracked', 'b_model_12_1_running_mean': 'model.12.1.running_mean', 'b_model_12_1_running_var': 'model.12.1.running_var', 'b_model_12_1_num_batches_tracked': 'model.12.1.num_batches_tracked', 'b_model_12_4_running_mean': 'model.12.4.running_mean', 'b_model_12_4_running_var': 'model.12.4.running_var', 'b_model_12_4_num_batches_tracked': 'model.12.4.num_batches_tracked', 'b_model_13_1_running_mean': 'model.13.1.running_mean', 'b_model_13_1_running_var': 'model.13.1.running_var', 'b_model_13_1_num_batches_tracked': 'model.13.1.num_batches_tracked', 'b_model_13_4_running_mean': 'model.13.4.running_mean', 'b_model_13_4_running_var': 'model.13.4.running_var', 'b_model_13_4_num_batches_tracked': 'model.13.4.num_batches_tracked'}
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
        'p_model_0_0_weight'
        'p_model_0_1_weight'
        'p_model_0_1_bias'
        'p_model_1_0_weight'
        'p_model_1_1_weight'
        'p_model_1_1_bias'
        'p_model_1_3_weight'
        'p_model_1_4_weight'
        'p_model_1_4_bias'
        'p_model_2_0_weight'
        'p_model_2_1_weight'
        'p_model_2_1_bias'
        'p_model_2_3_weight'
        'p_model_2_4_weight'
        'p_model_2_4_bias'
        'p_model_3_0_weight'
        'p_model_3_1_weight'
        'p_model_3_1_bias'
        'p_model_3_3_weight'
        'p_model_3_4_weight'
        'p_model_3_4_bias'
        'p_model_4_0_weight'
        'p_model_4_1_weight'
        'p_model_4_1_bias'
        'p_model_4_3_weight'
        'p_model_4_4_weight'
        'p_model_4_4_bias'
        'p_model_5_0_weight'
        'p_model_5_1_weight'
        'p_model_5_1_bias'
        'p_model_5_3_weight'
        'p_model_5_4_weight'
        'p_model_5_4_bias'
        'p_model_6_0_weight'
        'p_model_6_1_weight'
        'p_model_6_1_bias'
        'p_model_6_3_weight'
        'p_model_6_4_weight'
        'p_model_6_4_bias'
        'p_model_7_0_weight'
        'p_model_7_1_weight'
        'p_model_7_1_bias'
        'p_model_7_3_weight'
        'p_model_7_4_weight'
        'p_model_7_4_bias'
        'p_model_8_0_weight'
        'p_model_8_1_weight'
        'p_model_8_1_bias'
        'p_model_8_3_weight'
        'p_model_8_4_weight'
        'p_model_8_4_bias'
        'p_model_9_0_weight'
        'p_model_9_1_weight'
        'p_model_9_1_bias'
        'p_model_9_3_weight'
        'p_model_9_4_weight'
        'p_model_9_4_bias'
        'p_model_10_0_weight'
        'p_model_10_1_weight'
        'p_model_10_1_bias'
        'p_model_10_3_weight'
        'p_model_10_4_weight'
        'p_model_10_4_bias'
        'p_model_11_0_weight'
        'p_model_11_1_weight'
        'p_model_11_1_bias'
        'p_model_11_3_weight'
        'p_model_11_4_weight'
        'p_model_11_4_bias'
        'p_model_12_0_weight'
        'p_model_12_1_weight'
        'p_model_12_1_bias'
        'p_model_12_3_weight'
        'p_model_12_4_weight'
        'p_model_12_4_bias'
        'p_model_13_0_weight'
        'p_model_13_1_weight'
        'p_model_13_1_bias'
        'p_model_13_3_weight'
        'p_model_13_4_weight'
        'p_model_13_4_bias'
        'p_fc_weight'
        'p_fc_bias'
        'b_model_0_1_running_mean'
        'b_model_0_1_running_var'
        'b_model_0_1_num_batches_tracked'
        'b_model_1_1_running_mean'
        'b_model_1_1_running_var'
        'b_model_1_1_num_batches_tracked'
        'b_model_1_4_running_mean'
        'b_model_1_4_running_var'
        'b_model_1_4_num_batches_tracked'
        'b_model_2_1_running_mean'
        'b_model_2_1_running_var'
        'b_model_2_1_num_batches_tracked'
        'b_model_2_4_running_mean'
        'b_model_2_4_running_var'
        'b_model_2_4_num_batches_tracked'
        'b_model_3_1_running_mean'
        'b_model_3_1_running_var'
        'b_model_3_1_num_batches_tracked'
        'b_model_3_4_running_mean'
        'b_model_3_4_running_var'
        'b_model_3_4_num_batches_tracked'
        'b_model_4_1_running_mean'
        'b_model_4_1_running_var'
        'b_model_4_1_num_batches_tracked'
        'b_model_4_4_running_mean'
        'b_model_4_4_running_var'
        'b_model_4_4_num_batches_tracked'
        'b_model_5_1_running_mean'
        'b_model_5_1_running_var'
        'b_model_5_1_num_batches_tracked'
        'b_model_5_4_running_mean'
        'b_model_5_4_running_var'
        'b_model_5_4_num_batches_tracked'
        'b_model_6_1_running_mean'
        'b_model_6_1_running_var'
        'b_model_6_1_num_batches_tracked'
        'b_model_6_4_running_mean'
        'b_model_6_4_running_var'
        'b_model_6_4_num_batches_tracked'
        'b_model_7_1_running_mean'
        'b_model_7_1_running_var'
        'b_model_7_1_num_batches_tracked'
        'b_model_7_4_running_mean'
        'b_model_7_4_running_var'
        'b_model_7_4_num_batches_tracked'
        'b_model_8_1_running_mean'
        'b_model_8_1_running_var'
        'b_model_8_1_num_batches_tracked'
        'b_model_8_4_running_mean'
        'b_model_8_4_running_var'
        'b_model_8_4_num_batches_tracked'
        'b_model_9_1_running_mean'
        'b_model_9_1_running_var'
        'b_model_9_1_num_batches_tracked'
        'b_model_9_4_running_mean'
        'b_model_9_4_running_var'
        'b_model_9_4_num_batches_tracked'
        'b_model_10_1_running_mean'
        'b_model_10_1_running_var'
        'b_model_10_1_num_batches_tracked'
        'b_model_10_4_running_mean'
        'b_model_10_4_running_var'
        'b_model_10_4_num_batches_tracked'
        'b_model_11_1_running_mean'
        'b_model_11_1_running_var'
        'b_model_11_1_num_batches_tracked'
        'b_model_11_4_running_mean'
        'b_model_11_4_running_var'
        'b_model_11_4_num_batches_tracked'
        'b_model_12_1_running_mean'
        'b_model_12_1_running_var'
        'b_model_12_1_num_batches_tracked'
        'b_model_12_4_running_mean'
        'b_model_12_4_running_var'
        'b_model_12_4_num_batches_tracked'
        'b_model_13_1_running_mean'
        'b_model_13_1_running_var'
        'b_model_13_1_num_batches_tracked'
        'b_model_13_4_running_mean'
        'b_model_13_4_running_var'
        'b_model_13_4_num_batches_tracked'
        'x'
    """
    p_model_0_0_weight = ph['p_model_0_0_weight']
    p_model_0_1_weight = ph['p_model_0_1_weight']
    p_model_0_1_bias = ph['p_model_0_1_bias']
    p_model_1_0_weight = ph['p_model_1_0_weight']
    p_model_1_1_weight = ph['p_model_1_1_weight']
    p_model_1_1_bias = ph['p_model_1_1_bias']
    p_model_1_3_weight = ph['p_model_1_3_weight']
    p_model_1_4_weight = ph['p_model_1_4_weight']
    p_model_1_4_bias = ph['p_model_1_4_bias']
    p_model_2_0_weight = ph['p_model_2_0_weight']
    p_model_2_1_weight = ph['p_model_2_1_weight']
    p_model_2_1_bias = ph['p_model_2_1_bias']
    p_model_2_3_weight = ph['p_model_2_3_weight']
    p_model_2_4_weight = ph['p_model_2_4_weight']
    p_model_2_4_bias = ph['p_model_2_4_bias']
    p_model_3_0_weight = ph['p_model_3_0_weight']
    p_model_3_1_weight = ph['p_model_3_1_weight']
    p_model_3_1_bias = ph['p_model_3_1_bias']
    p_model_3_3_weight = ph['p_model_3_3_weight']
    p_model_3_4_weight = ph['p_model_3_4_weight']
    p_model_3_4_bias = ph['p_model_3_4_bias']
    p_model_4_0_weight = ph['p_model_4_0_weight']
    p_model_4_1_weight = ph['p_model_4_1_weight']
    p_model_4_1_bias = ph['p_model_4_1_bias']
    p_model_4_3_weight = ph['p_model_4_3_weight']
    p_model_4_4_weight = ph['p_model_4_4_weight']
    p_model_4_4_bias = ph['p_model_4_4_bias']
    p_model_5_0_weight = ph['p_model_5_0_weight']
    p_model_5_1_weight = ph['p_model_5_1_weight']
    p_model_5_1_bias = ph['p_model_5_1_bias']
    p_model_5_3_weight = ph['p_model_5_3_weight']
    p_model_5_4_weight = ph['p_model_5_4_weight']
    p_model_5_4_bias = ph['p_model_5_4_bias']
    p_model_6_0_weight = ph['p_model_6_0_weight']
    p_model_6_1_weight = ph['p_model_6_1_weight']
    p_model_6_1_bias = ph['p_model_6_1_bias']
    p_model_6_3_weight = ph['p_model_6_3_weight']
    p_model_6_4_weight = ph['p_model_6_4_weight']
    p_model_6_4_bias = ph['p_model_6_4_bias']
    p_model_7_0_weight = ph['p_model_7_0_weight']
    p_model_7_1_weight = ph['p_model_7_1_weight']
    p_model_7_1_bias = ph['p_model_7_1_bias']
    p_model_7_3_weight = ph['p_model_7_3_weight']
    p_model_7_4_weight = ph['p_model_7_4_weight']
    p_model_7_4_bias = ph['p_model_7_4_bias']
    p_model_8_0_weight = ph['p_model_8_0_weight']
    p_model_8_1_weight = ph['p_model_8_1_weight']
    p_model_8_1_bias = ph['p_model_8_1_bias']
    p_model_8_3_weight = ph['p_model_8_3_weight']
    p_model_8_4_weight = ph['p_model_8_4_weight']
    p_model_8_4_bias = ph['p_model_8_4_bias']
    p_model_9_0_weight = ph['p_model_9_0_weight']
    p_model_9_1_weight = ph['p_model_9_1_weight']
    p_model_9_1_bias = ph['p_model_9_1_bias']
    p_model_9_3_weight = ph['p_model_9_3_weight']
    p_model_9_4_weight = ph['p_model_9_4_weight']
    p_model_9_4_bias = ph['p_model_9_4_bias']
    p_model_10_0_weight = ph['p_model_10_0_weight']
    p_model_10_1_weight = ph['p_model_10_1_weight']
    p_model_10_1_bias = ph['p_model_10_1_bias']
    p_model_10_3_weight = ph['p_model_10_3_weight']
    p_model_10_4_weight = ph['p_model_10_4_weight']
    p_model_10_4_bias = ph['p_model_10_4_bias']
    p_model_11_0_weight = ph['p_model_11_0_weight']
    p_model_11_1_weight = ph['p_model_11_1_weight']
    p_model_11_1_bias = ph['p_model_11_1_bias']
    p_model_11_3_weight = ph['p_model_11_3_weight']
    p_model_11_4_weight = ph['p_model_11_4_weight']
    p_model_11_4_bias = ph['p_model_11_4_bias']
    p_model_12_0_weight = ph['p_model_12_0_weight']
    p_model_12_1_weight = ph['p_model_12_1_weight']
    p_model_12_1_bias = ph['p_model_12_1_bias']
    p_model_12_3_weight = ph['p_model_12_3_weight']
    p_model_12_4_weight = ph['p_model_12_4_weight']
    p_model_12_4_bias = ph['p_model_12_4_bias']
    p_model_13_0_weight = ph['p_model_13_0_weight']
    p_model_13_1_weight = ph['p_model_13_1_weight']
    p_model_13_1_bias = ph['p_model_13_1_bias']
    p_model_13_3_weight = ph['p_model_13_3_weight']
    p_model_13_4_weight = ph['p_model_13_4_weight']
    p_model_13_4_bias = ph['p_model_13_4_bias']
    p_fc_weight = ph['p_fc_weight']
    p_fc_bias = ph['p_fc_bias']
    b_model_0_1_running_mean = ph['b_model_0_1_running_mean']
    b_model_0_1_running_var = ph['b_model_0_1_running_var']
    b_model_0_1_num_batches_tracked = ph['b_model_0_1_num_batches_tracked']
    b_model_1_1_running_mean = ph['b_model_1_1_running_mean']
    b_model_1_1_running_var = ph['b_model_1_1_running_var']
    b_model_1_1_num_batches_tracked = ph['b_model_1_1_num_batches_tracked']
    b_model_1_4_running_mean = ph['b_model_1_4_running_mean']
    b_model_1_4_running_var = ph['b_model_1_4_running_var']
    b_model_1_4_num_batches_tracked = ph['b_model_1_4_num_batches_tracked']
    b_model_2_1_running_mean = ph['b_model_2_1_running_mean']
    b_model_2_1_running_var = ph['b_model_2_1_running_var']
    b_model_2_1_num_batches_tracked = ph['b_model_2_1_num_batches_tracked']
    b_model_2_4_running_mean = ph['b_model_2_4_running_mean']
    b_model_2_4_running_var = ph['b_model_2_4_running_var']
    b_model_2_4_num_batches_tracked = ph['b_model_2_4_num_batches_tracked']
    b_model_3_1_running_mean = ph['b_model_3_1_running_mean']
    b_model_3_1_running_var = ph['b_model_3_1_running_var']
    b_model_3_1_num_batches_tracked = ph['b_model_3_1_num_batches_tracked']
    b_model_3_4_running_mean = ph['b_model_3_4_running_mean']
    b_model_3_4_running_var = ph['b_model_3_4_running_var']
    b_model_3_4_num_batches_tracked = ph['b_model_3_4_num_batches_tracked']
    b_model_4_1_running_mean = ph['b_model_4_1_running_mean']
    b_model_4_1_running_var = ph['b_model_4_1_running_var']
    b_model_4_1_num_batches_tracked = ph['b_model_4_1_num_batches_tracked']
    b_model_4_4_running_mean = ph['b_model_4_4_running_mean']
    b_model_4_4_running_var = ph['b_model_4_4_running_var']
    b_model_4_4_num_batches_tracked = ph['b_model_4_4_num_batches_tracked']
    b_model_5_1_running_mean = ph['b_model_5_1_running_mean']
    b_model_5_1_running_var = ph['b_model_5_1_running_var']
    b_model_5_1_num_batches_tracked = ph['b_model_5_1_num_batches_tracked']
    b_model_5_4_running_mean = ph['b_model_5_4_running_mean']
    b_model_5_4_running_var = ph['b_model_5_4_running_var']
    b_model_5_4_num_batches_tracked = ph['b_model_5_4_num_batches_tracked']
    b_model_6_1_running_mean = ph['b_model_6_1_running_mean']
    b_model_6_1_running_var = ph['b_model_6_1_running_var']
    b_model_6_1_num_batches_tracked = ph['b_model_6_1_num_batches_tracked']
    b_model_6_4_running_mean = ph['b_model_6_4_running_mean']
    b_model_6_4_running_var = ph['b_model_6_4_running_var']
    b_model_6_4_num_batches_tracked = ph['b_model_6_4_num_batches_tracked']
    b_model_7_1_running_mean = ph['b_model_7_1_running_mean']
    b_model_7_1_running_var = ph['b_model_7_1_running_var']
    b_model_7_1_num_batches_tracked = ph['b_model_7_1_num_batches_tracked']
    b_model_7_4_running_mean = ph['b_model_7_4_running_mean']
    b_model_7_4_running_var = ph['b_model_7_4_running_var']
    b_model_7_4_num_batches_tracked = ph['b_model_7_4_num_batches_tracked']
    b_model_8_1_running_mean = ph['b_model_8_1_running_mean']
    b_model_8_1_running_var = ph['b_model_8_1_running_var']
    b_model_8_1_num_batches_tracked = ph['b_model_8_1_num_batches_tracked']
    b_model_8_4_running_mean = ph['b_model_8_4_running_mean']
    b_model_8_4_running_var = ph['b_model_8_4_running_var']
    b_model_8_4_num_batches_tracked = ph['b_model_8_4_num_batches_tracked']
    b_model_9_1_running_mean = ph['b_model_9_1_running_mean']
    b_model_9_1_running_var = ph['b_model_9_1_running_var']
    b_model_9_1_num_batches_tracked = ph['b_model_9_1_num_batches_tracked']
    b_model_9_4_running_mean = ph['b_model_9_4_running_mean']
    b_model_9_4_running_var = ph['b_model_9_4_running_var']
    b_model_9_4_num_batches_tracked = ph['b_model_9_4_num_batches_tracked']
    b_model_10_1_running_mean = ph['b_model_10_1_running_mean']
    b_model_10_1_running_var = ph['b_model_10_1_running_var']
    b_model_10_1_num_batches_tracked = ph['b_model_10_1_num_batches_tracked']
    b_model_10_4_running_mean = ph['b_model_10_4_running_mean']
    b_model_10_4_running_var = ph['b_model_10_4_running_var']
    b_model_10_4_num_batches_tracked = ph['b_model_10_4_num_batches_tracked']
    b_model_11_1_running_mean = ph['b_model_11_1_running_mean']
    b_model_11_1_running_var = ph['b_model_11_1_running_var']
    b_model_11_1_num_batches_tracked = ph['b_model_11_1_num_batches_tracked']
    b_model_11_4_running_mean = ph['b_model_11_4_running_mean']
    b_model_11_4_running_var = ph['b_model_11_4_running_var']
    b_model_11_4_num_batches_tracked = ph['b_model_11_4_num_batches_tracked']
    b_model_12_1_running_mean = ph['b_model_12_1_running_mean']
    b_model_12_1_running_var = ph['b_model_12_1_running_var']
    b_model_12_1_num_batches_tracked = ph['b_model_12_1_num_batches_tracked']
    b_model_12_4_running_mean = ph['b_model_12_4_running_mean']
    b_model_12_4_running_var = ph['b_model_12_4_running_var']
    b_model_12_4_num_batches_tracked = ph['b_model_12_4_num_batches_tracked']
    b_model_13_1_running_mean = ph['b_model_13_1_running_mean']
    b_model_13_1_running_var = ph['b_model_13_1_running_var']
    b_model_13_1_num_batches_tracked = ph['b_model_13_1_num_batches_tracked']
    b_model_13_4_running_mean = ph['b_model_13_4_running_mean']
    b_model_13_4_running_var = ph['b_model_13_4_running_var']
    b_model_13_4_num_batches_tracked = ph['b_model_13_4_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_model_0_0_weight, None, [2, 2], [1, 1])
    add_ = torch.ops.aten.add_.Tensor(b_model_0_1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_model_0_1_weight, p_model_0_1_bias, b_model_0_1_running_mean, b_model_0_1_running_var, True, 0.1, 1e-05, True)
    relu_ = torch.ops.aten.relu_.default(batch_norm)
    conv2d_1 = torch.ops.aten.conv2d.default(relu_, p_model_1_0_weight, None, [1, 1], [1, 1], [1, 1], 32)
    add__1 = torch.ops.aten.add_.Tensor(b_model_1_1_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_model_1_1_weight, p_model_1_1_bias, b_model_1_1_running_mean, b_model_1_1_running_var, True, 0.1, 1e-05, True)
    relu__1 = torch.ops.aten.relu_.default(batch_norm_1)
    conv2d_2 = torch.ops.aten.conv2d.default(relu__1, p_model_1_3_weight)
    add__2 = torch.ops.aten.add_.Tensor(b_model_1_4_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_model_1_4_weight, p_model_1_4_bias, b_model_1_4_running_mean, b_model_1_4_running_var, True, 0.1, 1e-05, True)
    relu__2 = torch.ops.aten.relu_.default(batch_norm_2)
    conv2d_3 = torch.ops.aten.conv2d.default(relu__2, p_model_2_0_weight, None, [2, 2], [1, 1], [1, 1], 64)
    add__3 = torch.ops.aten.add_.Tensor(b_model_2_1_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(conv2d_3, p_model_2_1_weight, p_model_2_1_bias, b_model_2_1_running_mean, b_model_2_1_running_var, True, 0.1, 1e-05, True)
    relu__3 = torch.ops.aten.relu_.default(batch_norm_3)
    conv2d_4 = torch.ops.aten.conv2d.default(relu__3, p_model_2_3_weight)
    add__4 = torch.ops.aten.add_.Tensor(b_model_2_4_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(conv2d_4, p_model_2_4_weight, p_model_2_4_bias, b_model_2_4_running_mean, b_model_2_4_running_var, True, 0.1, 1e-05, True)
    relu__4 = torch.ops.aten.relu_.default(batch_norm_4)
    conv2d_5 = torch.ops.aten.conv2d.default(relu__4, p_model_3_0_weight, None, [1, 1], [1, 1], [1, 1], 128)
    add__5 = torch.ops.aten.add_.Tensor(b_model_3_1_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(conv2d_5, p_model_3_1_weight, p_model_3_1_bias, b_model_3_1_running_mean, b_model_3_1_running_var, True, 0.1, 1e-05, True)
    relu__5 = torch.ops.aten.relu_.default(batch_norm_5)
    conv2d_6 = torch.ops.aten.conv2d.default(relu__5, p_model_3_3_weight)
    add__6 = torch.ops.aten.add_.Tensor(b_model_3_4_num_batches_tracked, 1)
    batch_norm_6 = torch.ops.aten.batch_norm.default(conv2d_6, p_model_3_4_weight, p_model_3_4_bias, b_model_3_4_running_mean, b_model_3_4_running_var, True, 0.1, 1e-05, True)
    relu__6 = torch.ops.aten.relu_.default(batch_norm_6)
    conv2d_7 = torch.ops.aten.conv2d.default(relu__6, p_model_4_0_weight, None, [2, 2], [1, 1], [1, 1], 128)
    add__7 = torch.ops.aten.add_.Tensor(b_model_4_1_num_batches_tracked, 1)
    batch_norm_7 = torch.ops.aten.batch_norm.default(conv2d_7, p_model_4_1_weight, p_model_4_1_bias, b_model_4_1_running_mean, b_model_4_1_running_var, True, 0.1, 1e-05, True)
    relu__7 = torch.ops.aten.relu_.default(batch_norm_7)
    conv2d_8 = torch.ops.aten.conv2d.default(relu__7, p_model_4_3_weight)
    add__8 = torch.ops.aten.add_.Tensor(b_model_4_4_num_batches_tracked, 1)
    batch_norm_8 = torch.ops.aten.batch_norm.default(conv2d_8, p_model_4_4_weight, p_model_4_4_bias, b_model_4_4_running_mean, b_model_4_4_running_var, True, 0.1, 1e-05, True)
    relu__8 = torch.ops.aten.relu_.default(batch_norm_8)
    conv2d_9 = torch.ops.aten.conv2d.default(relu__8, p_model_5_0_weight, None, [1, 1], [1, 1], [1, 1], 256)
    add__9 = torch.ops.aten.add_.Tensor(b_model_5_1_num_batches_tracked, 1)
    batch_norm_9 = torch.ops.aten.batch_norm.default(conv2d_9, p_model_5_1_weight, p_model_5_1_bias, b_model_5_1_running_mean, b_model_5_1_running_var, True, 0.1, 1e-05, True)
    relu__9 = torch.ops.aten.relu_.default(batch_norm_9)
    conv2d_10 = torch.ops.aten.conv2d.default(relu__9, p_model_5_3_weight)
    add__10 = torch.ops.aten.add_.Tensor(b_model_5_4_num_batches_tracked, 1)
    batch_norm_10 = torch.ops.aten.batch_norm.default(conv2d_10, p_model_5_4_weight, p_model_5_4_bias, b_model_5_4_running_mean, b_model_5_4_running_var, True, 0.1, 1e-05, True)
    relu__10 = torch.ops.aten.relu_.default(batch_norm_10)
    conv2d_11 = torch.ops.aten.conv2d.default(relu__10, p_model_6_0_weight, None, [2, 2], [1, 1], [1, 1], 256)
    add__11 = torch.ops.aten.add_.Tensor(b_model_6_1_num_batches_tracked, 1)
    batch_norm_11 = torch.ops.aten.batch_norm.default(conv2d_11, p_model_6_1_weight, p_model_6_1_bias, b_model_6_1_running_mean, b_model_6_1_running_var, True, 0.1, 1e-05, True)
    relu__11 = torch.ops.aten.relu_.default(batch_norm_11)
    conv2d_12 = torch.ops.aten.conv2d.default(relu__11, p_model_6_3_weight)
    add__12 = torch.ops.aten.add_.Tensor(b_model_6_4_num_batches_tracked, 1)
    batch_norm_12 = torch.ops.aten.batch_norm.default(conv2d_12, p_model_6_4_weight, p_model_6_4_bias, b_model_6_4_running_mean, b_model_6_4_running_var, True, 0.1, 1e-05, True)
    relu__12 = torch.ops.aten.relu_.default(batch_norm_12)
    conv2d_13 = torch.ops.aten.conv2d.default(relu__12, p_model_7_0_weight, None, [1, 1], [1, 1], [1, 1], 512)
    add__13 = torch.ops.aten.add_.Tensor(b_model_7_1_num_batches_tracked, 1)
    batch_norm_13 = torch.ops.aten.batch_norm.default(conv2d_13, p_model_7_1_weight, p_model_7_1_bias, b_model_7_1_running_mean, b_model_7_1_running_var, True, 0.1, 1e-05, True)
    relu__13 = torch.ops.aten.relu_.default(batch_norm_13)
    conv2d_14 = torch.ops.aten.conv2d.default(relu__13, p_model_7_3_weight)
    add__14 = torch.ops.aten.add_.Tensor(b_model_7_4_num_batches_tracked, 1)
    batch_norm_14 = torch.ops.aten.batch_norm.default(conv2d_14, p_model_7_4_weight, p_model_7_4_bias, b_model_7_4_running_mean, b_model_7_4_running_var, True, 0.1, 1e-05, True)
    relu__14 = torch.ops.aten.relu_.default(batch_norm_14)
    conv2d_15 = torch.ops.aten.conv2d.default(relu__14, p_model_8_0_weight, None, [1, 1], [1, 1], [1, 1], 512)
    add__15 = torch.ops.aten.add_.Tensor(b_model_8_1_num_batches_tracked, 1)
    batch_norm_15 = torch.ops.aten.batch_norm.default(conv2d_15, p_model_8_1_weight, p_model_8_1_bias, b_model_8_1_running_mean, b_model_8_1_running_var, True, 0.1, 1e-05, True)
    relu__15 = torch.ops.aten.relu_.default(batch_norm_15)
    conv2d_16 = torch.ops.aten.conv2d.default(relu__15, p_model_8_3_weight)
    add__16 = torch.ops.aten.add_.Tensor(b_model_8_4_num_batches_tracked, 1)
    batch_norm_16 = torch.ops.aten.batch_norm.default(conv2d_16, p_model_8_4_weight, p_model_8_4_bias, b_model_8_4_running_mean, b_model_8_4_running_var, True, 0.1, 1e-05, True)
    relu__16 = torch.ops.aten.relu_.default(batch_norm_16)
    conv2d_17 = torch.ops.aten.conv2d.default(relu__16, p_model_9_0_weight, None, [1, 1], [1, 1], [1, 1], 512)
    add__17 = torch.ops.aten.add_.Tensor(b_model_9_1_num_batches_tracked, 1)
    batch_norm_17 = torch.ops.aten.batch_norm.default(conv2d_17, p_model_9_1_weight, p_model_9_1_bias, b_model_9_1_running_mean, b_model_9_1_running_var, True, 0.1, 1e-05, True)
    relu__17 = torch.ops.aten.relu_.default(batch_norm_17)
    conv2d_18 = torch.ops.aten.conv2d.default(relu__17, p_model_9_3_weight)
    add__18 = torch.ops.aten.add_.Tensor(b_model_9_4_num_batches_tracked, 1)
    batch_norm_18 = torch.ops.aten.batch_norm.default(conv2d_18, p_model_9_4_weight, p_model_9_4_bias, b_model_9_4_running_mean, b_model_9_4_running_var, True, 0.1, 1e-05, True)
    relu__18 = torch.ops.aten.relu_.default(batch_norm_18)
    conv2d_19 = torch.ops.aten.conv2d.default(relu__18, p_model_10_0_weight, None, [1, 1], [1, 1], [1, 1], 512)
    add__19 = torch.ops.aten.add_.Tensor(b_model_10_1_num_batches_tracked, 1)
    batch_norm_19 = torch.ops.aten.batch_norm.default(conv2d_19, p_model_10_1_weight, p_model_10_1_bias, b_model_10_1_running_mean, b_model_10_1_running_var, True, 0.1, 1e-05, True)
    relu__19 = torch.ops.aten.relu_.default(batch_norm_19)
    conv2d_20 = torch.ops.aten.conv2d.default(relu__19, p_model_10_3_weight)
    add__20 = torch.ops.aten.add_.Tensor(b_model_10_4_num_batches_tracked, 1)
    batch_norm_20 = torch.ops.aten.batch_norm.default(conv2d_20, p_model_10_4_weight, p_model_10_4_bias, b_model_10_4_running_mean, b_model_10_4_running_var, True, 0.1, 1e-05, True)
    relu__20 = torch.ops.aten.relu_.default(batch_norm_20)
    conv2d_21 = torch.ops.aten.conv2d.default(relu__20, p_model_11_0_weight, None, [1, 1], [1, 1], [1, 1], 512)
    add__21 = torch.ops.aten.add_.Tensor(b_model_11_1_num_batches_tracked, 1)
    batch_norm_21 = torch.ops.aten.batch_norm.default(conv2d_21, p_model_11_1_weight, p_model_11_1_bias, b_model_11_1_running_mean, b_model_11_1_running_var, True, 0.1, 1e-05, True)
    relu__21 = torch.ops.aten.relu_.default(batch_norm_21)
    conv2d_22 = torch.ops.aten.conv2d.default(relu__21, p_model_11_3_weight)
    add__22 = torch.ops.aten.add_.Tensor(b_model_11_4_num_batches_tracked, 1)
    batch_norm_22 = torch.ops.aten.batch_norm.default(conv2d_22, p_model_11_4_weight, p_model_11_4_bias, b_model_11_4_running_mean, b_model_11_4_running_var, True, 0.1, 1e-05, True)
    relu__22 = torch.ops.aten.relu_.default(batch_norm_22)
    conv2d_23 = torch.ops.aten.conv2d.default(relu__22, p_model_12_0_weight, None, [2, 2], [1, 1], [1, 1], 512)
    add__23 = torch.ops.aten.add_.Tensor(b_model_12_1_num_batches_tracked, 1)
    batch_norm_23 = torch.ops.aten.batch_norm.default(conv2d_23, p_model_12_1_weight, p_model_12_1_bias, b_model_12_1_running_mean, b_model_12_1_running_var, True, 0.1, 1e-05, True)
    relu__23 = torch.ops.aten.relu_.default(batch_norm_23)
    conv2d_24 = torch.ops.aten.conv2d.default(relu__23, p_model_12_3_weight)
    add__24 = torch.ops.aten.add_.Tensor(b_model_12_4_num_batches_tracked, 1)
    batch_norm_24 = torch.ops.aten.batch_norm.default(conv2d_24, p_model_12_4_weight, p_model_12_4_bias, b_model_12_4_running_mean, b_model_12_4_running_var, True, 0.1, 1e-05, True)
    relu__24 = torch.ops.aten.relu_.default(batch_norm_24)
    conv2d_25 = torch.ops.aten.conv2d.default(relu__24, p_model_13_0_weight, None, [1, 1], [1, 1], [1, 1], 1024)
    add__25 = torch.ops.aten.add_.Tensor(b_model_13_1_num_batches_tracked, 1)
    batch_norm_25 = torch.ops.aten.batch_norm.default(conv2d_25, p_model_13_1_weight, p_model_13_1_bias, b_model_13_1_running_mean, b_model_13_1_running_var, True, 0.1, 1e-05, True)
    relu__25 = torch.ops.aten.relu_.default(batch_norm_25)
    conv2d_26 = torch.ops.aten.conv2d.default(relu__25, p_model_13_3_weight)
    add__26 = torch.ops.aten.add_.Tensor(b_model_13_4_num_batches_tracked, 1)
    batch_norm_26 = torch.ops.aten.batch_norm.default(conv2d_26, p_model_13_4_weight, p_model_13_4_bias, b_model_13_4_running_mean, b_model_13_4_running_var, True, 0.1, 1e-05, True)
    relu__26 = torch.ops.aten.relu_.default(batch_norm_26)
    avg_pool2d = torch.ops.aten.avg_pool2d.default(relu__26, [7, 7], [7, 7])
    view = torch.ops.aten.view.default(avg_pool2d, [10, -1])
    linear = torch.ops.aten.linear.default(view, p_fc_weight, p_fc_bias)
    return (linear,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, num_classes=1000, input_channels=3, alpha=1.0):
            """
            MobileNetV1 architecture implementation.

            :param num_classes: The number of output classes (default: 1000)
            :param input_channels: The number of input channels (default: 3 for RGB images)
            :param alpha: Width multiplier (default: 1.0)
            """
            super(Model, self).__init__()
        
            def conv_bn(inp, oup, stride):
                return nn.Sequential(
                    nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
                    nn.BatchNorm2d(oup),
                    nn.ReLU(inplace=True)
                )
        
            def conv_dw(inp, oup, stride):
                return nn.Sequential(
                    nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
                    nn.BatchNorm2d(inp),
                    nn.ReLU(inplace=True),
                
                    nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(oup),
                    nn.ReLU(inplace=True),
                )
        
            self.model = nn.Sequential(
                conv_bn(input_channels, int(32 * alpha), 2),
                conv_dw(int(32 * alpha), int(64 * alpha), 1),
                conv_dw(int(64 * alpha), int(128 * alpha), 2),
                conv_dw(int(128 * alpha), int(128 * alpha), 1),
                conv_dw(int(128 * alpha), int(256 * alpha), 2),
                conv_dw(int(256 * alpha), int(256 * alpha), 1),
                conv_dw(int(256 * alpha), int(512 * alpha), 2),
                conv_dw(int(512 * alpha), int(512 * alpha), 1),
                conv_dw(int(512 * alpha), int(512 * alpha), 1),
                conv_dw(int(512 * alpha), int(512 * alpha), 1),
                conv_dw(int(512 * alpha), int(512 * alpha), 1),
                conv_dw(int(512 * alpha), int(512 * alpha), 1),
                conv_dw(int(512 * alpha), int(1024 * alpha), 2),
                conv_dw(int(1024 * alpha), int(1024 * alpha), 1),
                nn.AvgPool2d(7),
            )
            self.fc = nn.Linear(int(1024 * alpha), num_classes)
    
        def forward(self, x):
            """
            :param x: The input tensor, shape (batch_size, input_channels, height, width)
            :return: The output tensor, shape (batch_size, num_classes)
            """
            x = self.model(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x

    # Test code
    batch_size = 10
    input_channels = 3
    height = 224
    width = 224
    num_classes = 1000
    alpha = 1.0

    def get_inputs():
        return [torch.rand(batch_size, input_channels, height, width)]

    def get_init_inputs():
        return [num_classes, input_channels, alpha]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)