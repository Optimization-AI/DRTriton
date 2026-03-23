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
    _param_map = {'p_features_0_weight': 'features.0.weight', 'p_features_1_weight': 'features.1.weight', 'p_features_1_bias': 'features.1.bias', 'p_features_3_0_weight': 'features.3.0.weight', 'p_features_3_1_weight': 'features.3.1.weight', 'p_features_3_1_bias': 'features.3.1.bias', 'p_features_3_3_weight': 'features.3.3.weight', 'p_features_3_4_weight': 'features.3.4.weight', 'p_features_3_4_bias': 'features.3.4.bias', 'p_features_4_0_weight': 'features.4.0.weight', 'p_features_4_1_weight': 'features.4.1.weight', 'p_features_4_1_bias': 'features.4.1.bias', 'p_features_4_3_weight': 'features.4.3.weight', 'p_features_4_4_weight': 'features.4.4.weight', 'p_features_4_4_bias': 'features.4.4.bias', 'p_features_4_6_weight': 'features.4.6.weight', 'p_features_4_7_weight': 'features.4.7.weight', 'p_features_4_7_bias': 'features.4.7.bias', 'p_features_5_0_weight': 'features.5.0.weight', 'p_features_5_1_weight': 'features.5.1.weight', 'p_features_5_1_bias': 'features.5.1.bias', 'p_features_5_3_weight': 'features.5.3.weight', 'p_features_5_4_weight': 'features.5.4.weight', 'p_features_5_4_bias': 'features.5.4.bias', 'p_features_5_6_weight': 'features.5.6.weight', 'p_features_5_7_weight': 'features.5.7.weight', 'p_features_5_7_bias': 'features.5.7.bias', 'p_features_6_0_weight': 'features.6.0.weight', 'p_features_6_1_weight': 'features.6.1.weight', 'p_features_6_1_bias': 'features.6.1.bias', 'p_features_6_3_weight': 'features.6.3.weight', 'p_features_6_4_weight': 'features.6.4.weight', 'p_features_6_4_bias': 'features.6.4.bias', 'p_features_6_6_weight': 'features.6.6.weight', 'p_features_6_7_weight': 'features.6.7.weight', 'p_features_6_7_bias': 'features.6.7.bias', 'p_features_7_0_weight': 'features.7.0.weight', 'p_features_7_1_weight': 'features.7.1.weight', 'p_features_7_1_bias': 'features.7.1.bias', 'p_features_7_3_weight': 'features.7.3.weight', 'p_features_7_4_weight': 'features.7.4.weight', 'p_features_7_4_bias': 'features.7.4.bias', 'p_features_7_6_weight': 'features.7.6.weight', 'p_features_7_7_weight': 'features.7.7.weight', 'p_features_7_7_bias': 'features.7.7.bias', 'p_features_8_0_weight': 'features.8.0.weight', 'p_features_8_1_weight': 'features.8.1.weight', 'p_features_8_1_bias': 'features.8.1.bias', 'p_features_8_3_weight': 'features.8.3.weight', 'p_features_8_4_weight': 'features.8.4.weight', 'p_features_8_4_bias': 'features.8.4.bias', 'p_features_8_6_weight': 'features.8.6.weight', 'p_features_8_7_weight': 'features.8.7.weight', 'p_features_8_7_bias': 'features.8.7.bias', 'p_features_9_0_weight': 'features.9.0.weight', 'p_features_9_1_weight': 'features.9.1.weight', 'p_features_9_1_bias': 'features.9.1.bias', 'p_features_9_3_weight': 'features.9.3.weight', 'p_features_9_4_weight': 'features.9.4.weight', 'p_features_9_4_bias': 'features.9.4.bias', 'p_features_9_6_weight': 'features.9.6.weight', 'p_features_9_7_weight': 'features.9.7.weight', 'p_features_9_7_bias': 'features.9.7.bias', 'p_features_10_0_weight': 'features.10.0.weight', 'p_features_10_1_weight': 'features.10.1.weight', 'p_features_10_1_bias': 'features.10.1.bias', 'p_features_10_3_weight': 'features.10.3.weight', 'p_features_10_4_weight': 'features.10.4.weight', 'p_features_10_4_bias': 'features.10.4.bias', 'p_features_10_6_weight': 'features.10.6.weight', 'p_features_10_7_weight': 'features.10.7.weight', 'p_features_10_7_bias': 'features.10.7.bias', 'p_features_11_0_weight': 'features.11.0.weight', 'p_features_11_1_weight': 'features.11.1.weight', 'p_features_11_1_bias': 'features.11.1.bias', 'p_features_11_3_weight': 'features.11.3.weight', 'p_features_11_4_weight': 'features.11.4.weight', 'p_features_11_4_bias': 'features.11.4.bias', 'p_features_11_6_weight': 'features.11.6.weight', 'p_features_11_7_weight': 'features.11.7.weight', 'p_features_11_7_bias': 'features.11.7.bias', 'p_features_12_0_weight': 'features.12.0.weight', 'p_features_12_1_weight': 'features.12.1.weight', 'p_features_12_1_bias': 'features.12.1.bias', 'p_features_12_3_weight': 'features.12.3.weight', 'p_features_12_4_weight': 'features.12.4.weight', 'p_features_12_4_bias': 'features.12.4.bias', 'p_features_12_6_weight': 'features.12.6.weight', 'p_features_12_7_weight': 'features.12.7.weight', 'p_features_12_7_bias': 'features.12.7.bias', 'p_features_13_0_weight': 'features.13.0.weight', 'p_features_13_1_weight': 'features.13.1.weight', 'p_features_13_1_bias': 'features.13.1.bias', 'p_features_13_3_weight': 'features.13.3.weight', 'p_features_13_4_weight': 'features.13.4.weight', 'p_features_13_4_bias': 'features.13.4.bias', 'p_features_13_6_weight': 'features.13.6.weight', 'p_features_13_7_weight': 'features.13.7.weight', 'p_features_13_7_bias': 'features.13.7.bias', 'p_features_14_0_weight': 'features.14.0.weight', 'p_features_14_1_weight': 'features.14.1.weight', 'p_features_14_1_bias': 'features.14.1.bias', 'p_features_14_3_weight': 'features.14.3.weight', 'p_features_14_4_weight': 'features.14.4.weight', 'p_features_14_4_bias': 'features.14.4.bias', 'p_features_14_6_weight': 'features.14.6.weight', 'p_features_14_7_weight': 'features.14.7.weight', 'p_features_14_7_bias': 'features.14.7.bias', 'p_features_15_0_weight': 'features.15.0.weight', 'p_features_15_1_weight': 'features.15.1.weight', 'p_features_15_1_bias': 'features.15.1.bias', 'p_features_15_3_weight': 'features.15.3.weight', 'p_features_15_4_weight': 'features.15.4.weight', 'p_features_15_4_bias': 'features.15.4.bias', 'p_features_15_6_weight': 'features.15.6.weight', 'p_features_15_7_weight': 'features.15.7.weight', 'p_features_15_7_bias': 'features.15.7.bias', 'p_features_16_0_weight': 'features.16.0.weight', 'p_features_16_1_weight': 'features.16.1.weight', 'p_features_16_1_bias': 'features.16.1.bias', 'p_features_16_3_weight': 'features.16.3.weight', 'p_features_16_4_weight': 'features.16.4.weight', 'p_features_16_4_bias': 'features.16.4.bias', 'p_features_16_6_weight': 'features.16.6.weight', 'p_features_16_7_weight': 'features.16.7.weight', 'p_features_16_7_bias': 'features.16.7.bias', 'p_features_17_0_weight': 'features.17.0.weight', 'p_features_17_1_weight': 'features.17.1.weight', 'p_features_17_1_bias': 'features.17.1.bias', 'p_features_17_3_weight': 'features.17.3.weight', 'p_features_17_4_weight': 'features.17.4.weight', 'p_features_17_4_bias': 'features.17.4.bias', 'p_features_17_6_weight': 'features.17.6.weight', 'p_features_17_7_weight': 'features.17.7.weight', 'p_features_17_7_bias': 'features.17.7.bias', 'p_features_18_0_weight': 'features.18.0.weight', 'p_features_18_1_weight': 'features.18.1.weight', 'p_features_18_1_bias': 'features.18.1.bias', 'p_features_18_3_weight': 'features.18.3.weight', 'p_features_18_4_weight': 'features.18.4.weight', 'p_features_18_4_bias': 'features.18.4.bias', 'p_features_18_6_weight': 'features.18.6.weight', 'p_features_18_7_weight': 'features.18.7.weight', 'p_features_18_7_bias': 'features.18.7.bias', 'p_features_19_0_weight': 'features.19.0.weight', 'p_features_19_1_weight': 'features.19.1.weight', 'p_features_19_1_bias': 'features.19.1.bias', 'p_features_19_3_weight': 'features.19.3.weight', 'p_features_19_4_weight': 'features.19.4.weight', 'p_features_19_4_bias': 'features.19.4.bias', 'p_features_19_6_weight': 'features.19.6.weight', 'p_features_19_7_weight': 'features.19.7.weight', 'p_features_19_7_bias': 'features.19.7.bias', 'p_features_20_weight': 'features.20.weight', 'p_features_21_weight': 'features.21.weight', 'p_features_21_bias': 'features.21.bias', 'p_classifier_1_weight': 'classifier.1.weight', 'p_classifier_1_bias': 'classifier.1.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_features_1_running_mean': 'features.1.running_mean', 'b_features_1_running_var': 'features.1.running_var', 'b_features_1_num_batches_tracked': 'features.1.num_batches_tracked', 'b_features_3_1_running_mean': 'features.3.1.running_mean', 'b_features_3_1_running_var': 'features.3.1.running_var', 'b_features_3_1_num_batches_tracked': 'features.3.1.num_batches_tracked', 'b_features_3_4_running_mean': 'features.3.4.running_mean', 'b_features_3_4_running_var': 'features.3.4.running_var', 'b_features_3_4_num_batches_tracked': 'features.3.4.num_batches_tracked', 'b_features_4_1_running_mean': 'features.4.1.running_mean', 'b_features_4_1_running_var': 'features.4.1.running_var', 'b_features_4_1_num_batches_tracked': 'features.4.1.num_batches_tracked', 'b_features_4_4_running_mean': 'features.4.4.running_mean', 'b_features_4_4_running_var': 'features.4.4.running_var', 'b_features_4_4_num_batches_tracked': 'features.4.4.num_batches_tracked', 'b_features_4_7_running_mean': 'features.4.7.running_mean', 'b_features_4_7_running_var': 'features.4.7.running_var', 'b_features_4_7_num_batches_tracked': 'features.4.7.num_batches_tracked', 'b_features_5_1_running_mean': 'features.5.1.running_mean', 'b_features_5_1_running_var': 'features.5.1.running_var', 'b_features_5_1_num_batches_tracked': 'features.5.1.num_batches_tracked', 'b_features_5_4_running_mean': 'features.5.4.running_mean', 'b_features_5_4_running_var': 'features.5.4.running_var', 'b_features_5_4_num_batches_tracked': 'features.5.4.num_batches_tracked', 'b_features_5_7_running_mean': 'features.5.7.running_mean', 'b_features_5_7_running_var': 'features.5.7.running_var', 'b_features_5_7_num_batches_tracked': 'features.5.7.num_batches_tracked', 'b_features_6_1_running_mean': 'features.6.1.running_mean', 'b_features_6_1_running_var': 'features.6.1.running_var', 'b_features_6_1_num_batches_tracked': 'features.6.1.num_batches_tracked', 'b_features_6_4_running_mean': 'features.6.4.running_mean', 'b_features_6_4_running_var': 'features.6.4.running_var', 'b_features_6_4_num_batches_tracked': 'features.6.4.num_batches_tracked', 'b_features_6_7_running_mean': 'features.6.7.running_mean', 'b_features_6_7_running_var': 'features.6.7.running_var', 'b_features_6_7_num_batches_tracked': 'features.6.7.num_batches_tracked', 'b_features_7_1_running_mean': 'features.7.1.running_mean', 'b_features_7_1_running_var': 'features.7.1.running_var', 'b_features_7_1_num_batches_tracked': 'features.7.1.num_batches_tracked', 'b_features_7_4_running_mean': 'features.7.4.running_mean', 'b_features_7_4_running_var': 'features.7.4.running_var', 'b_features_7_4_num_batches_tracked': 'features.7.4.num_batches_tracked', 'b_features_7_7_running_mean': 'features.7.7.running_mean', 'b_features_7_7_running_var': 'features.7.7.running_var', 'b_features_7_7_num_batches_tracked': 'features.7.7.num_batches_tracked', 'b_features_8_1_running_mean': 'features.8.1.running_mean', 'b_features_8_1_running_var': 'features.8.1.running_var', 'b_features_8_1_num_batches_tracked': 'features.8.1.num_batches_tracked', 'b_features_8_4_running_mean': 'features.8.4.running_mean', 'b_features_8_4_running_var': 'features.8.4.running_var', 'b_features_8_4_num_batches_tracked': 'features.8.4.num_batches_tracked', 'b_features_8_7_running_mean': 'features.8.7.running_mean', 'b_features_8_7_running_var': 'features.8.7.running_var', 'b_features_8_7_num_batches_tracked': 'features.8.7.num_batches_tracked', 'b_features_9_1_running_mean': 'features.9.1.running_mean', 'b_features_9_1_running_var': 'features.9.1.running_var', 'b_features_9_1_num_batches_tracked': 'features.9.1.num_batches_tracked', 'b_features_9_4_running_mean': 'features.9.4.running_mean', 'b_features_9_4_running_var': 'features.9.4.running_var', 'b_features_9_4_num_batches_tracked': 'features.9.4.num_batches_tracked', 'b_features_9_7_running_mean': 'features.9.7.running_mean', 'b_features_9_7_running_var': 'features.9.7.running_var', 'b_features_9_7_num_batches_tracked': 'features.9.7.num_batches_tracked', 'b_features_10_1_running_mean': 'features.10.1.running_mean', 'b_features_10_1_running_var': 'features.10.1.running_var', 'b_features_10_1_num_batches_tracked': 'features.10.1.num_batches_tracked', 'b_features_10_4_running_mean': 'features.10.4.running_mean', 'b_features_10_4_running_var': 'features.10.4.running_var', 'b_features_10_4_num_batches_tracked': 'features.10.4.num_batches_tracked', 'b_features_10_7_running_mean': 'features.10.7.running_mean', 'b_features_10_7_running_var': 'features.10.7.running_var', 'b_features_10_7_num_batches_tracked': 'features.10.7.num_batches_tracked', 'b_features_11_1_running_mean': 'features.11.1.running_mean', 'b_features_11_1_running_var': 'features.11.1.running_var', 'b_features_11_1_num_batches_tracked': 'features.11.1.num_batches_tracked', 'b_features_11_4_running_mean': 'features.11.4.running_mean', 'b_features_11_4_running_var': 'features.11.4.running_var', 'b_features_11_4_num_batches_tracked': 'features.11.4.num_batches_tracked', 'b_features_11_7_running_mean': 'features.11.7.running_mean', 'b_features_11_7_running_var': 'features.11.7.running_var', 'b_features_11_7_num_batches_tracked': 'features.11.7.num_batches_tracked', 'b_features_12_1_running_mean': 'features.12.1.running_mean', 'b_features_12_1_running_var': 'features.12.1.running_var', 'b_features_12_1_num_batches_tracked': 'features.12.1.num_batches_tracked', 'b_features_12_4_running_mean': 'features.12.4.running_mean', 'b_features_12_4_running_var': 'features.12.4.running_var', 'b_features_12_4_num_batches_tracked': 'features.12.4.num_batches_tracked', 'b_features_12_7_running_mean': 'features.12.7.running_mean', 'b_features_12_7_running_var': 'features.12.7.running_var', 'b_features_12_7_num_batches_tracked': 'features.12.7.num_batches_tracked', 'b_features_13_1_running_mean': 'features.13.1.running_mean', 'b_features_13_1_running_var': 'features.13.1.running_var', 'b_features_13_1_num_batches_tracked': 'features.13.1.num_batches_tracked', 'b_features_13_4_running_mean': 'features.13.4.running_mean', 'b_features_13_4_running_var': 'features.13.4.running_var', 'b_features_13_4_num_batches_tracked': 'features.13.4.num_batches_tracked', 'b_features_13_7_running_mean': 'features.13.7.running_mean', 'b_features_13_7_running_var': 'features.13.7.running_var', 'b_features_13_7_num_batches_tracked': 'features.13.7.num_batches_tracked', 'b_features_14_1_running_mean': 'features.14.1.running_mean', 'b_features_14_1_running_var': 'features.14.1.running_var', 'b_features_14_1_num_batches_tracked': 'features.14.1.num_batches_tracked', 'b_features_14_4_running_mean': 'features.14.4.running_mean', 'b_features_14_4_running_var': 'features.14.4.running_var', 'b_features_14_4_num_batches_tracked': 'features.14.4.num_batches_tracked', 'b_features_14_7_running_mean': 'features.14.7.running_mean', 'b_features_14_7_running_var': 'features.14.7.running_var', 'b_features_14_7_num_batches_tracked': 'features.14.7.num_batches_tracked', 'b_features_15_1_running_mean': 'features.15.1.running_mean', 'b_features_15_1_running_var': 'features.15.1.running_var', 'b_features_15_1_num_batches_tracked': 'features.15.1.num_batches_tracked', 'b_features_15_4_running_mean': 'features.15.4.running_mean', 'b_features_15_4_running_var': 'features.15.4.running_var', 'b_features_15_4_num_batches_tracked': 'features.15.4.num_batches_tracked', 'b_features_15_7_running_mean': 'features.15.7.running_mean', 'b_features_15_7_running_var': 'features.15.7.running_var', 'b_features_15_7_num_batches_tracked': 'features.15.7.num_batches_tracked', 'b_features_16_1_running_mean': 'features.16.1.running_mean', 'b_features_16_1_running_var': 'features.16.1.running_var', 'b_features_16_1_num_batches_tracked': 'features.16.1.num_batches_tracked', 'b_features_16_4_running_mean': 'features.16.4.running_mean', 'b_features_16_4_running_var': 'features.16.4.running_var', 'b_features_16_4_num_batches_tracked': 'features.16.4.num_batches_tracked', 'b_features_16_7_running_mean': 'features.16.7.running_mean', 'b_features_16_7_running_var': 'features.16.7.running_var', 'b_features_16_7_num_batches_tracked': 'features.16.7.num_batches_tracked', 'b_features_17_1_running_mean': 'features.17.1.running_mean', 'b_features_17_1_running_var': 'features.17.1.running_var', 'b_features_17_1_num_batches_tracked': 'features.17.1.num_batches_tracked', 'b_features_17_4_running_mean': 'features.17.4.running_mean', 'b_features_17_4_running_var': 'features.17.4.running_var', 'b_features_17_4_num_batches_tracked': 'features.17.4.num_batches_tracked', 'b_features_17_7_running_mean': 'features.17.7.running_mean', 'b_features_17_7_running_var': 'features.17.7.running_var', 'b_features_17_7_num_batches_tracked': 'features.17.7.num_batches_tracked', 'b_features_18_1_running_mean': 'features.18.1.running_mean', 'b_features_18_1_running_var': 'features.18.1.running_var', 'b_features_18_1_num_batches_tracked': 'features.18.1.num_batches_tracked', 'b_features_18_4_running_mean': 'features.18.4.running_mean', 'b_features_18_4_running_var': 'features.18.4.running_var', 'b_features_18_4_num_batches_tracked': 'features.18.4.num_batches_tracked', 'b_features_18_7_running_mean': 'features.18.7.running_mean', 'b_features_18_7_running_var': 'features.18.7.running_var', 'b_features_18_7_num_batches_tracked': 'features.18.7.num_batches_tracked', 'b_features_19_1_running_mean': 'features.19.1.running_mean', 'b_features_19_1_running_var': 'features.19.1.running_var', 'b_features_19_1_num_batches_tracked': 'features.19.1.num_batches_tracked', 'b_features_19_4_running_mean': 'features.19.4.running_mean', 'b_features_19_4_running_var': 'features.19.4.running_var', 'b_features_19_4_num_batches_tracked': 'features.19.4.num_batches_tracked', 'b_features_19_7_running_mean': 'features.19.7.running_mean', 'b_features_19_7_running_var': 'features.19.7.running_var', 'b_features_19_7_num_batches_tracked': 'features.19.7.num_batches_tracked', 'b_features_21_running_mean': 'features.21.running_mean', 'b_features_21_running_var': 'features.21.running_var', 'b_features_21_num_batches_tracked': 'features.21.num_batches_tracked'}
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
        'p_features_1_weight'
        'p_features_1_bias'
        'p_features_3_0_weight'
        'p_features_3_1_weight'
        'p_features_3_1_bias'
        'p_features_3_3_weight'
        'p_features_3_4_weight'
        'p_features_3_4_bias'
        'p_features_4_0_weight'
        'p_features_4_1_weight'
        'p_features_4_1_bias'
        'p_features_4_3_weight'
        'p_features_4_4_weight'
        'p_features_4_4_bias'
        'p_features_4_6_weight'
        'p_features_4_7_weight'
        'p_features_4_7_bias'
        'p_features_5_0_weight'
        'p_features_5_1_weight'
        'p_features_5_1_bias'
        'p_features_5_3_weight'
        'p_features_5_4_weight'
        'p_features_5_4_bias'
        'p_features_5_6_weight'
        'p_features_5_7_weight'
        'p_features_5_7_bias'
        'p_features_6_0_weight'
        'p_features_6_1_weight'
        'p_features_6_1_bias'
        'p_features_6_3_weight'
        'p_features_6_4_weight'
        'p_features_6_4_bias'
        'p_features_6_6_weight'
        'p_features_6_7_weight'
        'p_features_6_7_bias'
        'p_features_7_0_weight'
        'p_features_7_1_weight'
        'p_features_7_1_bias'
        'p_features_7_3_weight'
        'p_features_7_4_weight'
        'p_features_7_4_bias'
        'p_features_7_6_weight'
        'p_features_7_7_weight'
        'p_features_7_7_bias'
        'p_features_8_0_weight'
        'p_features_8_1_weight'
        'p_features_8_1_bias'
        'p_features_8_3_weight'
        'p_features_8_4_weight'
        'p_features_8_4_bias'
        'p_features_8_6_weight'
        'p_features_8_7_weight'
        'p_features_8_7_bias'
        'p_features_9_0_weight'
        'p_features_9_1_weight'
        'p_features_9_1_bias'
        'p_features_9_3_weight'
        'p_features_9_4_weight'
        'p_features_9_4_bias'
        'p_features_9_6_weight'
        'p_features_9_7_weight'
        'p_features_9_7_bias'
        'p_features_10_0_weight'
        'p_features_10_1_weight'
        'p_features_10_1_bias'
        'p_features_10_3_weight'
        'p_features_10_4_weight'
        'p_features_10_4_bias'
        'p_features_10_6_weight'
        'p_features_10_7_weight'
        'p_features_10_7_bias'
        'p_features_11_0_weight'
        'p_features_11_1_weight'
        'p_features_11_1_bias'
        'p_features_11_3_weight'
        'p_features_11_4_weight'
        'p_features_11_4_bias'
        'p_features_11_6_weight'
        'p_features_11_7_weight'
        'p_features_11_7_bias'
        'p_features_12_0_weight'
        'p_features_12_1_weight'
        'p_features_12_1_bias'
        'p_features_12_3_weight'
        'p_features_12_4_weight'
        'p_features_12_4_bias'
        'p_features_12_6_weight'
        'p_features_12_7_weight'
        'p_features_12_7_bias'
        'p_features_13_0_weight'
        'p_features_13_1_weight'
        'p_features_13_1_bias'
        'p_features_13_3_weight'
        'p_features_13_4_weight'
        'p_features_13_4_bias'
        'p_features_13_6_weight'
        'p_features_13_7_weight'
        'p_features_13_7_bias'
        'p_features_14_0_weight'
        'p_features_14_1_weight'
        'p_features_14_1_bias'
        'p_features_14_3_weight'
        'p_features_14_4_weight'
        'p_features_14_4_bias'
        'p_features_14_6_weight'
        'p_features_14_7_weight'
        'p_features_14_7_bias'
        'p_features_15_0_weight'
        'p_features_15_1_weight'
        'p_features_15_1_bias'
        'p_features_15_3_weight'
        'p_features_15_4_weight'
        'p_features_15_4_bias'
        'p_features_15_6_weight'
        'p_features_15_7_weight'
        'p_features_15_7_bias'
        'p_features_16_0_weight'
        'p_features_16_1_weight'
        'p_features_16_1_bias'
        'p_features_16_3_weight'
        'p_features_16_4_weight'
        'p_features_16_4_bias'
        'p_features_16_6_weight'
        'p_features_16_7_weight'
        'p_features_16_7_bias'
        'p_features_17_0_weight'
        'p_features_17_1_weight'
        'p_features_17_1_bias'
        'p_features_17_3_weight'
        'p_features_17_4_weight'
        'p_features_17_4_bias'
        'p_features_17_6_weight'
        'p_features_17_7_weight'
        'p_features_17_7_bias'
        'p_features_18_0_weight'
        'p_features_18_1_weight'
        'p_features_18_1_bias'
        'p_features_18_3_weight'
        'p_features_18_4_weight'
        'p_features_18_4_bias'
        'p_features_18_6_weight'
        'p_features_18_7_weight'
        'p_features_18_7_bias'
        'p_features_19_0_weight'
        'p_features_19_1_weight'
        'p_features_19_1_bias'
        'p_features_19_3_weight'
        'p_features_19_4_weight'
        'p_features_19_4_bias'
        'p_features_19_6_weight'
        'p_features_19_7_weight'
        'p_features_19_7_bias'
        'p_features_20_weight'
        'p_features_21_weight'
        'p_features_21_bias'
        'p_classifier_1_weight'
        'p_classifier_1_bias'
        'b_features_1_running_mean'
        'b_features_1_running_var'
        'b_features_1_num_batches_tracked'
        'b_features_3_1_running_mean'
        'b_features_3_1_running_var'
        'b_features_3_1_num_batches_tracked'
        'b_features_3_4_running_mean'
        'b_features_3_4_running_var'
        'b_features_3_4_num_batches_tracked'
        'b_features_4_1_running_mean'
        'b_features_4_1_running_var'
        'b_features_4_1_num_batches_tracked'
        'b_features_4_4_running_mean'
        'b_features_4_4_running_var'
        'b_features_4_4_num_batches_tracked'
        'b_features_4_7_running_mean'
        'b_features_4_7_running_var'
        'b_features_4_7_num_batches_tracked'
        'b_features_5_1_running_mean'
        'b_features_5_1_running_var'
        'b_features_5_1_num_batches_tracked'
        'b_features_5_4_running_mean'
        'b_features_5_4_running_var'
        'b_features_5_4_num_batches_tracked'
        'b_features_5_7_running_mean'
        'b_features_5_7_running_var'
        'b_features_5_7_num_batches_tracked'
        'b_features_6_1_running_mean'
        'b_features_6_1_running_var'
        'b_features_6_1_num_batches_tracked'
        'b_features_6_4_running_mean'
        'b_features_6_4_running_var'
        'b_features_6_4_num_batches_tracked'
        'b_features_6_7_running_mean'
        'b_features_6_7_running_var'
        'b_features_6_7_num_batches_tracked'
        'b_features_7_1_running_mean'
        'b_features_7_1_running_var'
        'b_features_7_1_num_batches_tracked'
        'b_features_7_4_running_mean'
        'b_features_7_4_running_var'
        'b_features_7_4_num_batches_tracked'
        'b_features_7_7_running_mean'
        'b_features_7_7_running_var'
        'b_features_7_7_num_batches_tracked'
        'b_features_8_1_running_mean'
        'b_features_8_1_running_var'
        'b_features_8_1_num_batches_tracked'
        'b_features_8_4_running_mean'
        'b_features_8_4_running_var'
        'b_features_8_4_num_batches_tracked'
        'b_features_8_7_running_mean'
        'b_features_8_7_running_var'
        'b_features_8_7_num_batches_tracked'
        'b_features_9_1_running_mean'
        'b_features_9_1_running_var'
        'b_features_9_1_num_batches_tracked'
        'b_features_9_4_running_mean'
        'b_features_9_4_running_var'
        'b_features_9_4_num_batches_tracked'
        'b_features_9_7_running_mean'
        'b_features_9_7_running_var'
        'b_features_9_7_num_batches_tracked'
        'b_features_10_1_running_mean'
        'b_features_10_1_running_var'
        'b_features_10_1_num_batches_tracked'
        'b_features_10_4_running_mean'
        'b_features_10_4_running_var'
        'b_features_10_4_num_batches_tracked'
        'b_features_10_7_running_mean'
        'b_features_10_7_running_var'
        'b_features_10_7_num_batches_tracked'
        'b_features_11_1_running_mean'
        'b_features_11_1_running_var'
        'b_features_11_1_num_batches_tracked'
        'b_features_11_4_running_mean'
        'b_features_11_4_running_var'
        'b_features_11_4_num_batches_tracked'
        'b_features_11_7_running_mean'
        'b_features_11_7_running_var'
        'b_features_11_7_num_batches_tracked'
        'b_features_12_1_running_mean'
        'b_features_12_1_running_var'
        'b_features_12_1_num_batches_tracked'
        'b_features_12_4_running_mean'
        'b_features_12_4_running_var'
        'b_features_12_4_num_batches_tracked'
        'b_features_12_7_running_mean'
        'b_features_12_7_running_var'
        'b_features_12_7_num_batches_tracked'
        'b_features_13_1_running_mean'
        'b_features_13_1_running_var'
        'b_features_13_1_num_batches_tracked'
        'b_features_13_4_running_mean'
        'b_features_13_4_running_var'
        'b_features_13_4_num_batches_tracked'
        'b_features_13_7_running_mean'
        'b_features_13_7_running_var'
        'b_features_13_7_num_batches_tracked'
        'b_features_14_1_running_mean'
        'b_features_14_1_running_var'
        'b_features_14_1_num_batches_tracked'
        'b_features_14_4_running_mean'
        'b_features_14_4_running_var'
        'b_features_14_4_num_batches_tracked'
        'b_features_14_7_running_mean'
        'b_features_14_7_running_var'
        'b_features_14_7_num_batches_tracked'
        'b_features_15_1_running_mean'
        'b_features_15_1_running_var'
        'b_features_15_1_num_batches_tracked'
        'b_features_15_4_running_mean'
        'b_features_15_4_running_var'
        'b_features_15_4_num_batches_tracked'
        'b_features_15_7_running_mean'
        'b_features_15_7_running_var'
        'b_features_15_7_num_batches_tracked'
        'b_features_16_1_running_mean'
        'b_features_16_1_running_var'
        'b_features_16_1_num_batches_tracked'
        'b_features_16_4_running_mean'
        'b_features_16_4_running_var'
        'b_features_16_4_num_batches_tracked'
        'b_features_16_7_running_mean'
        'b_features_16_7_running_var'
        'b_features_16_7_num_batches_tracked'
        'b_features_17_1_running_mean'
        'b_features_17_1_running_var'
        'b_features_17_1_num_batches_tracked'
        'b_features_17_4_running_mean'
        'b_features_17_4_running_var'
        'b_features_17_4_num_batches_tracked'
        'b_features_17_7_running_mean'
        'b_features_17_7_running_var'
        'b_features_17_7_num_batches_tracked'
        'b_features_18_1_running_mean'
        'b_features_18_1_running_var'
        'b_features_18_1_num_batches_tracked'
        'b_features_18_4_running_mean'
        'b_features_18_4_running_var'
        'b_features_18_4_num_batches_tracked'
        'b_features_18_7_running_mean'
        'b_features_18_7_running_var'
        'b_features_18_7_num_batches_tracked'
        'b_features_19_1_running_mean'
        'b_features_19_1_running_var'
        'b_features_19_1_num_batches_tracked'
        'b_features_19_4_running_mean'
        'b_features_19_4_running_var'
        'b_features_19_4_num_batches_tracked'
        'b_features_19_7_running_mean'
        'b_features_19_7_running_var'
        'b_features_19_7_num_batches_tracked'
        'b_features_21_running_mean'
        'b_features_21_running_var'
        'b_features_21_num_batches_tracked'
        'x'
    """
    p_features_0_weight = ph['p_features_0_weight']
    p_features_1_weight = ph['p_features_1_weight']
    p_features_1_bias = ph['p_features_1_bias']
    p_features_3_0_weight = ph['p_features_3_0_weight']
    p_features_3_1_weight = ph['p_features_3_1_weight']
    p_features_3_1_bias = ph['p_features_3_1_bias']
    p_features_3_3_weight = ph['p_features_3_3_weight']
    p_features_3_4_weight = ph['p_features_3_4_weight']
    p_features_3_4_bias = ph['p_features_3_4_bias']
    p_features_4_0_weight = ph['p_features_4_0_weight']
    p_features_4_1_weight = ph['p_features_4_1_weight']
    p_features_4_1_bias = ph['p_features_4_1_bias']
    p_features_4_3_weight = ph['p_features_4_3_weight']
    p_features_4_4_weight = ph['p_features_4_4_weight']
    p_features_4_4_bias = ph['p_features_4_4_bias']
    p_features_4_6_weight = ph['p_features_4_6_weight']
    p_features_4_7_weight = ph['p_features_4_7_weight']
    p_features_4_7_bias = ph['p_features_4_7_bias']
    p_features_5_0_weight = ph['p_features_5_0_weight']
    p_features_5_1_weight = ph['p_features_5_1_weight']
    p_features_5_1_bias = ph['p_features_5_1_bias']
    p_features_5_3_weight = ph['p_features_5_3_weight']
    p_features_5_4_weight = ph['p_features_5_4_weight']
    p_features_5_4_bias = ph['p_features_5_4_bias']
    p_features_5_6_weight = ph['p_features_5_6_weight']
    p_features_5_7_weight = ph['p_features_5_7_weight']
    p_features_5_7_bias = ph['p_features_5_7_bias']
    p_features_6_0_weight = ph['p_features_6_0_weight']
    p_features_6_1_weight = ph['p_features_6_1_weight']
    p_features_6_1_bias = ph['p_features_6_1_bias']
    p_features_6_3_weight = ph['p_features_6_3_weight']
    p_features_6_4_weight = ph['p_features_6_4_weight']
    p_features_6_4_bias = ph['p_features_6_4_bias']
    p_features_6_6_weight = ph['p_features_6_6_weight']
    p_features_6_7_weight = ph['p_features_6_7_weight']
    p_features_6_7_bias = ph['p_features_6_7_bias']
    p_features_7_0_weight = ph['p_features_7_0_weight']
    p_features_7_1_weight = ph['p_features_7_1_weight']
    p_features_7_1_bias = ph['p_features_7_1_bias']
    p_features_7_3_weight = ph['p_features_7_3_weight']
    p_features_7_4_weight = ph['p_features_7_4_weight']
    p_features_7_4_bias = ph['p_features_7_4_bias']
    p_features_7_6_weight = ph['p_features_7_6_weight']
    p_features_7_7_weight = ph['p_features_7_7_weight']
    p_features_7_7_bias = ph['p_features_7_7_bias']
    p_features_8_0_weight = ph['p_features_8_0_weight']
    p_features_8_1_weight = ph['p_features_8_1_weight']
    p_features_8_1_bias = ph['p_features_8_1_bias']
    p_features_8_3_weight = ph['p_features_8_3_weight']
    p_features_8_4_weight = ph['p_features_8_4_weight']
    p_features_8_4_bias = ph['p_features_8_4_bias']
    p_features_8_6_weight = ph['p_features_8_6_weight']
    p_features_8_7_weight = ph['p_features_8_7_weight']
    p_features_8_7_bias = ph['p_features_8_7_bias']
    p_features_9_0_weight = ph['p_features_9_0_weight']
    p_features_9_1_weight = ph['p_features_9_1_weight']
    p_features_9_1_bias = ph['p_features_9_1_bias']
    p_features_9_3_weight = ph['p_features_9_3_weight']
    p_features_9_4_weight = ph['p_features_9_4_weight']
    p_features_9_4_bias = ph['p_features_9_4_bias']
    p_features_9_6_weight = ph['p_features_9_6_weight']
    p_features_9_7_weight = ph['p_features_9_7_weight']
    p_features_9_7_bias = ph['p_features_9_7_bias']
    p_features_10_0_weight = ph['p_features_10_0_weight']
    p_features_10_1_weight = ph['p_features_10_1_weight']
    p_features_10_1_bias = ph['p_features_10_1_bias']
    p_features_10_3_weight = ph['p_features_10_3_weight']
    p_features_10_4_weight = ph['p_features_10_4_weight']
    p_features_10_4_bias = ph['p_features_10_4_bias']
    p_features_10_6_weight = ph['p_features_10_6_weight']
    p_features_10_7_weight = ph['p_features_10_7_weight']
    p_features_10_7_bias = ph['p_features_10_7_bias']
    p_features_11_0_weight = ph['p_features_11_0_weight']
    p_features_11_1_weight = ph['p_features_11_1_weight']
    p_features_11_1_bias = ph['p_features_11_1_bias']
    p_features_11_3_weight = ph['p_features_11_3_weight']
    p_features_11_4_weight = ph['p_features_11_4_weight']
    p_features_11_4_bias = ph['p_features_11_4_bias']
    p_features_11_6_weight = ph['p_features_11_6_weight']
    p_features_11_7_weight = ph['p_features_11_7_weight']
    p_features_11_7_bias = ph['p_features_11_7_bias']
    p_features_12_0_weight = ph['p_features_12_0_weight']
    p_features_12_1_weight = ph['p_features_12_1_weight']
    p_features_12_1_bias = ph['p_features_12_1_bias']
    p_features_12_3_weight = ph['p_features_12_3_weight']
    p_features_12_4_weight = ph['p_features_12_4_weight']
    p_features_12_4_bias = ph['p_features_12_4_bias']
    p_features_12_6_weight = ph['p_features_12_6_weight']
    p_features_12_7_weight = ph['p_features_12_7_weight']
    p_features_12_7_bias = ph['p_features_12_7_bias']
    p_features_13_0_weight = ph['p_features_13_0_weight']
    p_features_13_1_weight = ph['p_features_13_1_weight']
    p_features_13_1_bias = ph['p_features_13_1_bias']
    p_features_13_3_weight = ph['p_features_13_3_weight']
    p_features_13_4_weight = ph['p_features_13_4_weight']
    p_features_13_4_bias = ph['p_features_13_4_bias']
    p_features_13_6_weight = ph['p_features_13_6_weight']
    p_features_13_7_weight = ph['p_features_13_7_weight']
    p_features_13_7_bias = ph['p_features_13_7_bias']
    p_features_14_0_weight = ph['p_features_14_0_weight']
    p_features_14_1_weight = ph['p_features_14_1_weight']
    p_features_14_1_bias = ph['p_features_14_1_bias']
    p_features_14_3_weight = ph['p_features_14_3_weight']
    p_features_14_4_weight = ph['p_features_14_4_weight']
    p_features_14_4_bias = ph['p_features_14_4_bias']
    p_features_14_6_weight = ph['p_features_14_6_weight']
    p_features_14_7_weight = ph['p_features_14_7_weight']
    p_features_14_7_bias = ph['p_features_14_7_bias']
    p_features_15_0_weight = ph['p_features_15_0_weight']
    p_features_15_1_weight = ph['p_features_15_1_weight']
    p_features_15_1_bias = ph['p_features_15_1_bias']
    p_features_15_3_weight = ph['p_features_15_3_weight']
    p_features_15_4_weight = ph['p_features_15_4_weight']
    p_features_15_4_bias = ph['p_features_15_4_bias']
    p_features_15_6_weight = ph['p_features_15_6_weight']
    p_features_15_7_weight = ph['p_features_15_7_weight']
    p_features_15_7_bias = ph['p_features_15_7_bias']
    p_features_16_0_weight = ph['p_features_16_0_weight']
    p_features_16_1_weight = ph['p_features_16_1_weight']
    p_features_16_1_bias = ph['p_features_16_1_bias']
    p_features_16_3_weight = ph['p_features_16_3_weight']
    p_features_16_4_weight = ph['p_features_16_4_weight']
    p_features_16_4_bias = ph['p_features_16_4_bias']
    p_features_16_6_weight = ph['p_features_16_6_weight']
    p_features_16_7_weight = ph['p_features_16_7_weight']
    p_features_16_7_bias = ph['p_features_16_7_bias']
    p_features_17_0_weight = ph['p_features_17_0_weight']
    p_features_17_1_weight = ph['p_features_17_1_weight']
    p_features_17_1_bias = ph['p_features_17_1_bias']
    p_features_17_3_weight = ph['p_features_17_3_weight']
    p_features_17_4_weight = ph['p_features_17_4_weight']
    p_features_17_4_bias = ph['p_features_17_4_bias']
    p_features_17_6_weight = ph['p_features_17_6_weight']
    p_features_17_7_weight = ph['p_features_17_7_weight']
    p_features_17_7_bias = ph['p_features_17_7_bias']
    p_features_18_0_weight = ph['p_features_18_0_weight']
    p_features_18_1_weight = ph['p_features_18_1_weight']
    p_features_18_1_bias = ph['p_features_18_1_bias']
    p_features_18_3_weight = ph['p_features_18_3_weight']
    p_features_18_4_weight = ph['p_features_18_4_weight']
    p_features_18_4_bias = ph['p_features_18_4_bias']
    p_features_18_6_weight = ph['p_features_18_6_weight']
    p_features_18_7_weight = ph['p_features_18_7_weight']
    p_features_18_7_bias = ph['p_features_18_7_bias']
    p_features_19_0_weight = ph['p_features_19_0_weight']
    p_features_19_1_weight = ph['p_features_19_1_weight']
    p_features_19_1_bias = ph['p_features_19_1_bias']
    p_features_19_3_weight = ph['p_features_19_3_weight']
    p_features_19_4_weight = ph['p_features_19_4_weight']
    p_features_19_4_bias = ph['p_features_19_4_bias']
    p_features_19_6_weight = ph['p_features_19_6_weight']
    p_features_19_7_weight = ph['p_features_19_7_weight']
    p_features_19_7_bias = ph['p_features_19_7_bias']
    p_features_20_weight = ph['p_features_20_weight']
    p_features_21_weight = ph['p_features_21_weight']
    p_features_21_bias = ph['p_features_21_bias']
    p_classifier_1_weight = ph['p_classifier_1_weight']
    p_classifier_1_bias = ph['p_classifier_1_bias']
    b_features_1_running_mean = ph['b_features_1_running_mean']
    b_features_1_running_var = ph['b_features_1_running_var']
    b_features_1_num_batches_tracked = ph['b_features_1_num_batches_tracked']
    b_features_3_1_running_mean = ph['b_features_3_1_running_mean']
    b_features_3_1_running_var = ph['b_features_3_1_running_var']
    b_features_3_1_num_batches_tracked = ph['b_features_3_1_num_batches_tracked']
    b_features_3_4_running_mean = ph['b_features_3_4_running_mean']
    b_features_3_4_running_var = ph['b_features_3_4_running_var']
    b_features_3_4_num_batches_tracked = ph['b_features_3_4_num_batches_tracked']
    b_features_4_1_running_mean = ph['b_features_4_1_running_mean']
    b_features_4_1_running_var = ph['b_features_4_1_running_var']
    b_features_4_1_num_batches_tracked = ph['b_features_4_1_num_batches_tracked']
    b_features_4_4_running_mean = ph['b_features_4_4_running_mean']
    b_features_4_4_running_var = ph['b_features_4_4_running_var']
    b_features_4_4_num_batches_tracked = ph['b_features_4_4_num_batches_tracked']
    b_features_4_7_running_mean = ph['b_features_4_7_running_mean']
    b_features_4_7_running_var = ph['b_features_4_7_running_var']
    b_features_4_7_num_batches_tracked = ph['b_features_4_7_num_batches_tracked']
    b_features_5_1_running_mean = ph['b_features_5_1_running_mean']
    b_features_5_1_running_var = ph['b_features_5_1_running_var']
    b_features_5_1_num_batches_tracked = ph['b_features_5_1_num_batches_tracked']
    b_features_5_4_running_mean = ph['b_features_5_4_running_mean']
    b_features_5_4_running_var = ph['b_features_5_4_running_var']
    b_features_5_4_num_batches_tracked = ph['b_features_5_4_num_batches_tracked']
    b_features_5_7_running_mean = ph['b_features_5_7_running_mean']
    b_features_5_7_running_var = ph['b_features_5_7_running_var']
    b_features_5_7_num_batches_tracked = ph['b_features_5_7_num_batches_tracked']
    b_features_6_1_running_mean = ph['b_features_6_1_running_mean']
    b_features_6_1_running_var = ph['b_features_6_1_running_var']
    b_features_6_1_num_batches_tracked = ph['b_features_6_1_num_batches_tracked']
    b_features_6_4_running_mean = ph['b_features_6_4_running_mean']
    b_features_6_4_running_var = ph['b_features_6_4_running_var']
    b_features_6_4_num_batches_tracked = ph['b_features_6_4_num_batches_tracked']
    b_features_6_7_running_mean = ph['b_features_6_7_running_mean']
    b_features_6_7_running_var = ph['b_features_6_7_running_var']
    b_features_6_7_num_batches_tracked = ph['b_features_6_7_num_batches_tracked']
    b_features_7_1_running_mean = ph['b_features_7_1_running_mean']
    b_features_7_1_running_var = ph['b_features_7_1_running_var']
    b_features_7_1_num_batches_tracked = ph['b_features_7_1_num_batches_tracked']
    b_features_7_4_running_mean = ph['b_features_7_4_running_mean']
    b_features_7_4_running_var = ph['b_features_7_4_running_var']
    b_features_7_4_num_batches_tracked = ph['b_features_7_4_num_batches_tracked']
    b_features_7_7_running_mean = ph['b_features_7_7_running_mean']
    b_features_7_7_running_var = ph['b_features_7_7_running_var']
    b_features_7_7_num_batches_tracked = ph['b_features_7_7_num_batches_tracked']
    b_features_8_1_running_mean = ph['b_features_8_1_running_mean']
    b_features_8_1_running_var = ph['b_features_8_1_running_var']
    b_features_8_1_num_batches_tracked = ph['b_features_8_1_num_batches_tracked']
    b_features_8_4_running_mean = ph['b_features_8_4_running_mean']
    b_features_8_4_running_var = ph['b_features_8_4_running_var']
    b_features_8_4_num_batches_tracked = ph['b_features_8_4_num_batches_tracked']
    b_features_8_7_running_mean = ph['b_features_8_7_running_mean']
    b_features_8_7_running_var = ph['b_features_8_7_running_var']
    b_features_8_7_num_batches_tracked = ph['b_features_8_7_num_batches_tracked']
    b_features_9_1_running_mean = ph['b_features_9_1_running_mean']
    b_features_9_1_running_var = ph['b_features_9_1_running_var']
    b_features_9_1_num_batches_tracked = ph['b_features_9_1_num_batches_tracked']
    b_features_9_4_running_mean = ph['b_features_9_4_running_mean']
    b_features_9_4_running_var = ph['b_features_9_4_running_var']
    b_features_9_4_num_batches_tracked = ph['b_features_9_4_num_batches_tracked']
    b_features_9_7_running_mean = ph['b_features_9_7_running_mean']
    b_features_9_7_running_var = ph['b_features_9_7_running_var']
    b_features_9_7_num_batches_tracked = ph['b_features_9_7_num_batches_tracked']
    b_features_10_1_running_mean = ph['b_features_10_1_running_mean']
    b_features_10_1_running_var = ph['b_features_10_1_running_var']
    b_features_10_1_num_batches_tracked = ph['b_features_10_1_num_batches_tracked']
    b_features_10_4_running_mean = ph['b_features_10_4_running_mean']
    b_features_10_4_running_var = ph['b_features_10_4_running_var']
    b_features_10_4_num_batches_tracked = ph['b_features_10_4_num_batches_tracked']
    b_features_10_7_running_mean = ph['b_features_10_7_running_mean']
    b_features_10_7_running_var = ph['b_features_10_7_running_var']
    b_features_10_7_num_batches_tracked = ph['b_features_10_7_num_batches_tracked']
    b_features_11_1_running_mean = ph['b_features_11_1_running_mean']
    b_features_11_1_running_var = ph['b_features_11_1_running_var']
    b_features_11_1_num_batches_tracked = ph['b_features_11_1_num_batches_tracked']
    b_features_11_4_running_mean = ph['b_features_11_4_running_mean']
    b_features_11_4_running_var = ph['b_features_11_4_running_var']
    b_features_11_4_num_batches_tracked = ph['b_features_11_4_num_batches_tracked']
    b_features_11_7_running_mean = ph['b_features_11_7_running_mean']
    b_features_11_7_running_var = ph['b_features_11_7_running_var']
    b_features_11_7_num_batches_tracked = ph['b_features_11_7_num_batches_tracked']
    b_features_12_1_running_mean = ph['b_features_12_1_running_mean']
    b_features_12_1_running_var = ph['b_features_12_1_running_var']
    b_features_12_1_num_batches_tracked = ph['b_features_12_1_num_batches_tracked']
    b_features_12_4_running_mean = ph['b_features_12_4_running_mean']
    b_features_12_4_running_var = ph['b_features_12_4_running_var']
    b_features_12_4_num_batches_tracked = ph['b_features_12_4_num_batches_tracked']
    b_features_12_7_running_mean = ph['b_features_12_7_running_mean']
    b_features_12_7_running_var = ph['b_features_12_7_running_var']
    b_features_12_7_num_batches_tracked = ph['b_features_12_7_num_batches_tracked']
    b_features_13_1_running_mean = ph['b_features_13_1_running_mean']
    b_features_13_1_running_var = ph['b_features_13_1_running_var']
    b_features_13_1_num_batches_tracked = ph['b_features_13_1_num_batches_tracked']
    b_features_13_4_running_mean = ph['b_features_13_4_running_mean']
    b_features_13_4_running_var = ph['b_features_13_4_running_var']
    b_features_13_4_num_batches_tracked = ph['b_features_13_4_num_batches_tracked']
    b_features_13_7_running_mean = ph['b_features_13_7_running_mean']
    b_features_13_7_running_var = ph['b_features_13_7_running_var']
    b_features_13_7_num_batches_tracked = ph['b_features_13_7_num_batches_tracked']
    b_features_14_1_running_mean = ph['b_features_14_1_running_mean']
    b_features_14_1_running_var = ph['b_features_14_1_running_var']
    b_features_14_1_num_batches_tracked = ph['b_features_14_1_num_batches_tracked']
    b_features_14_4_running_mean = ph['b_features_14_4_running_mean']
    b_features_14_4_running_var = ph['b_features_14_4_running_var']
    b_features_14_4_num_batches_tracked = ph['b_features_14_4_num_batches_tracked']
    b_features_14_7_running_mean = ph['b_features_14_7_running_mean']
    b_features_14_7_running_var = ph['b_features_14_7_running_var']
    b_features_14_7_num_batches_tracked = ph['b_features_14_7_num_batches_tracked']
    b_features_15_1_running_mean = ph['b_features_15_1_running_mean']
    b_features_15_1_running_var = ph['b_features_15_1_running_var']
    b_features_15_1_num_batches_tracked = ph['b_features_15_1_num_batches_tracked']
    b_features_15_4_running_mean = ph['b_features_15_4_running_mean']
    b_features_15_4_running_var = ph['b_features_15_4_running_var']
    b_features_15_4_num_batches_tracked = ph['b_features_15_4_num_batches_tracked']
    b_features_15_7_running_mean = ph['b_features_15_7_running_mean']
    b_features_15_7_running_var = ph['b_features_15_7_running_var']
    b_features_15_7_num_batches_tracked = ph['b_features_15_7_num_batches_tracked']
    b_features_16_1_running_mean = ph['b_features_16_1_running_mean']
    b_features_16_1_running_var = ph['b_features_16_1_running_var']
    b_features_16_1_num_batches_tracked = ph['b_features_16_1_num_batches_tracked']
    b_features_16_4_running_mean = ph['b_features_16_4_running_mean']
    b_features_16_4_running_var = ph['b_features_16_4_running_var']
    b_features_16_4_num_batches_tracked = ph['b_features_16_4_num_batches_tracked']
    b_features_16_7_running_mean = ph['b_features_16_7_running_mean']
    b_features_16_7_running_var = ph['b_features_16_7_running_var']
    b_features_16_7_num_batches_tracked = ph['b_features_16_7_num_batches_tracked']
    b_features_17_1_running_mean = ph['b_features_17_1_running_mean']
    b_features_17_1_running_var = ph['b_features_17_1_running_var']
    b_features_17_1_num_batches_tracked = ph['b_features_17_1_num_batches_tracked']
    b_features_17_4_running_mean = ph['b_features_17_4_running_mean']
    b_features_17_4_running_var = ph['b_features_17_4_running_var']
    b_features_17_4_num_batches_tracked = ph['b_features_17_4_num_batches_tracked']
    b_features_17_7_running_mean = ph['b_features_17_7_running_mean']
    b_features_17_7_running_var = ph['b_features_17_7_running_var']
    b_features_17_7_num_batches_tracked = ph['b_features_17_7_num_batches_tracked']
    b_features_18_1_running_mean = ph['b_features_18_1_running_mean']
    b_features_18_1_running_var = ph['b_features_18_1_running_var']
    b_features_18_1_num_batches_tracked = ph['b_features_18_1_num_batches_tracked']
    b_features_18_4_running_mean = ph['b_features_18_4_running_mean']
    b_features_18_4_running_var = ph['b_features_18_4_running_var']
    b_features_18_4_num_batches_tracked = ph['b_features_18_4_num_batches_tracked']
    b_features_18_7_running_mean = ph['b_features_18_7_running_mean']
    b_features_18_7_running_var = ph['b_features_18_7_running_var']
    b_features_18_7_num_batches_tracked = ph['b_features_18_7_num_batches_tracked']
    b_features_19_1_running_mean = ph['b_features_19_1_running_mean']
    b_features_19_1_running_var = ph['b_features_19_1_running_var']
    b_features_19_1_num_batches_tracked = ph['b_features_19_1_num_batches_tracked']
    b_features_19_4_running_mean = ph['b_features_19_4_running_mean']
    b_features_19_4_running_var = ph['b_features_19_4_running_var']
    b_features_19_4_num_batches_tracked = ph['b_features_19_4_num_batches_tracked']
    b_features_19_7_running_mean = ph['b_features_19_7_running_mean']
    b_features_19_7_running_var = ph['b_features_19_7_running_var']
    b_features_19_7_num_batches_tracked = ph['b_features_19_7_num_batches_tracked']
    b_features_21_running_mean = ph['b_features_21_running_mean']
    b_features_21_running_var = ph['b_features_21_running_var']
    b_features_21_num_batches_tracked = ph['b_features_21_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_features_0_weight, None, [2, 2], [1, 1])
    add_ = torch.ops.aten.add_.Tensor(b_features_1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_features_1_weight, p_features_1_bias, b_features_1_running_mean, b_features_1_running_var, True, 0.1, 1e-05, True)
    hardtanh_ = torch.ops.aten.hardtanh_.default(batch_norm, 0.0, 6.0)
    conv2d_1 = torch.ops.aten.conv2d.default(hardtanh_, p_features_3_0_weight, None, [1, 1], [1, 1], [1, 1], 32)
    add__1 = torch.ops.aten.add_.Tensor(b_features_3_1_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_features_3_1_weight, p_features_3_1_bias, b_features_3_1_running_mean, b_features_3_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__1 = torch.ops.aten.hardtanh_.default(batch_norm_1, 0.0, 6.0)
    conv2d_2 = torch.ops.aten.conv2d.default(hardtanh__1, p_features_3_3_weight)
    add__2 = torch.ops.aten.add_.Tensor(b_features_3_4_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_features_3_4_weight, p_features_3_4_bias, b_features_3_4_running_mean, b_features_3_4_running_var, True, 0.1, 1e-05, True)
    conv2d_3 = torch.ops.aten.conv2d.default(batch_norm_2, p_features_4_0_weight)
    add__3 = torch.ops.aten.add_.Tensor(b_features_4_1_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(conv2d_3, p_features_4_1_weight, p_features_4_1_bias, b_features_4_1_running_mean, b_features_4_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__2 = torch.ops.aten.hardtanh_.default(batch_norm_3, 0.0, 6.0)
    conv2d_4 = torch.ops.aten.conv2d.default(hardtanh__2, p_features_4_3_weight, None, [2, 2], [1, 1], [1, 1], 96)
    add__4 = torch.ops.aten.add_.Tensor(b_features_4_4_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(conv2d_4, p_features_4_4_weight, p_features_4_4_bias, b_features_4_4_running_mean, b_features_4_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__3 = torch.ops.aten.hardtanh_.default(batch_norm_4, 0.0, 6.0)
    conv2d_5 = torch.ops.aten.conv2d.default(hardtanh__3, p_features_4_6_weight)
    add__5 = torch.ops.aten.add_.Tensor(b_features_4_7_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(conv2d_5, p_features_4_7_weight, p_features_4_7_bias, b_features_4_7_running_mean, b_features_4_7_running_var, True, 0.1, 1e-05, True)
    conv2d_6 = torch.ops.aten.conv2d.default(batch_norm_5, p_features_5_0_weight)
    add__6 = torch.ops.aten.add_.Tensor(b_features_5_1_num_batches_tracked, 1)
    batch_norm_6 = torch.ops.aten.batch_norm.default(conv2d_6, p_features_5_1_weight, p_features_5_1_bias, b_features_5_1_running_mean, b_features_5_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__4 = torch.ops.aten.hardtanh_.default(batch_norm_6, 0.0, 6.0)
    conv2d_7 = torch.ops.aten.conv2d.default(hardtanh__4, p_features_5_3_weight, None, [1, 1], [1, 1], [1, 1], 144)
    add__7 = torch.ops.aten.add_.Tensor(b_features_5_4_num_batches_tracked, 1)
    batch_norm_7 = torch.ops.aten.batch_norm.default(conv2d_7, p_features_5_4_weight, p_features_5_4_bias, b_features_5_4_running_mean, b_features_5_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__5 = torch.ops.aten.hardtanh_.default(batch_norm_7, 0.0, 6.0)
    conv2d_8 = torch.ops.aten.conv2d.default(hardtanh__5, p_features_5_6_weight)
    add__8 = torch.ops.aten.add_.Tensor(b_features_5_7_num_batches_tracked, 1)
    batch_norm_8 = torch.ops.aten.batch_norm.default(conv2d_8, p_features_5_7_weight, p_features_5_7_bias, b_features_5_7_running_mean, b_features_5_7_running_var, True, 0.1, 1e-05, True)
    conv2d_9 = torch.ops.aten.conv2d.default(batch_norm_8, p_features_6_0_weight)
    add__9 = torch.ops.aten.add_.Tensor(b_features_6_1_num_batches_tracked, 1)
    batch_norm_9 = torch.ops.aten.batch_norm.default(conv2d_9, p_features_6_1_weight, p_features_6_1_bias, b_features_6_1_running_mean, b_features_6_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__6 = torch.ops.aten.hardtanh_.default(batch_norm_9, 0.0, 6.0)
    conv2d_10 = torch.ops.aten.conv2d.default(hardtanh__6, p_features_6_3_weight, None, [2, 2], [1, 1], [1, 1], 144)
    add__10 = torch.ops.aten.add_.Tensor(b_features_6_4_num_batches_tracked, 1)
    batch_norm_10 = torch.ops.aten.batch_norm.default(conv2d_10, p_features_6_4_weight, p_features_6_4_bias, b_features_6_4_running_mean, b_features_6_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__7 = torch.ops.aten.hardtanh_.default(batch_norm_10, 0.0, 6.0)
    conv2d_11 = torch.ops.aten.conv2d.default(hardtanh__7, p_features_6_6_weight)
    add__11 = torch.ops.aten.add_.Tensor(b_features_6_7_num_batches_tracked, 1)
    batch_norm_11 = torch.ops.aten.batch_norm.default(conv2d_11, p_features_6_7_weight, p_features_6_7_bias, b_features_6_7_running_mean, b_features_6_7_running_var, True, 0.1, 1e-05, True)
    conv2d_12 = torch.ops.aten.conv2d.default(batch_norm_11, p_features_7_0_weight)
    add__12 = torch.ops.aten.add_.Tensor(b_features_7_1_num_batches_tracked, 1)
    batch_norm_12 = torch.ops.aten.batch_norm.default(conv2d_12, p_features_7_1_weight, p_features_7_1_bias, b_features_7_1_running_mean, b_features_7_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__8 = torch.ops.aten.hardtanh_.default(batch_norm_12, 0.0, 6.0)
    conv2d_13 = torch.ops.aten.conv2d.default(hardtanh__8, p_features_7_3_weight, None, [1, 1], [1, 1], [1, 1], 192)
    add__13 = torch.ops.aten.add_.Tensor(b_features_7_4_num_batches_tracked, 1)
    batch_norm_13 = torch.ops.aten.batch_norm.default(conv2d_13, p_features_7_4_weight, p_features_7_4_bias, b_features_7_4_running_mean, b_features_7_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__9 = torch.ops.aten.hardtanh_.default(batch_norm_13, 0.0, 6.0)
    conv2d_14 = torch.ops.aten.conv2d.default(hardtanh__9, p_features_7_6_weight)
    add__14 = torch.ops.aten.add_.Tensor(b_features_7_7_num_batches_tracked, 1)
    batch_norm_14 = torch.ops.aten.batch_norm.default(conv2d_14, p_features_7_7_weight, p_features_7_7_bias, b_features_7_7_running_mean, b_features_7_7_running_var, True, 0.1, 1e-05, True)
    conv2d_15 = torch.ops.aten.conv2d.default(batch_norm_14, p_features_8_0_weight)
    add__15 = torch.ops.aten.add_.Tensor(b_features_8_1_num_batches_tracked, 1)
    batch_norm_15 = torch.ops.aten.batch_norm.default(conv2d_15, p_features_8_1_weight, p_features_8_1_bias, b_features_8_1_running_mean, b_features_8_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__10 = torch.ops.aten.hardtanh_.default(batch_norm_15, 0.0, 6.0)
    conv2d_16 = torch.ops.aten.conv2d.default(hardtanh__10, p_features_8_3_weight, None, [1, 1], [1, 1], [1, 1], 192)
    add__16 = torch.ops.aten.add_.Tensor(b_features_8_4_num_batches_tracked, 1)
    batch_norm_16 = torch.ops.aten.batch_norm.default(conv2d_16, p_features_8_4_weight, p_features_8_4_bias, b_features_8_4_running_mean, b_features_8_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__11 = torch.ops.aten.hardtanh_.default(batch_norm_16, 0.0, 6.0)
    conv2d_17 = torch.ops.aten.conv2d.default(hardtanh__11, p_features_8_6_weight)
    add__17 = torch.ops.aten.add_.Tensor(b_features_8_7_num_batches_tracked, 1)
    batch_norm_17 = torch.ops.aten.batch_norm.default(conv2d_17, p_features_8_7_weight, p_features_8_7_bias, b_features_8_7_running_mean, b_features_8_7_running_var, True, 0.1, 1e-05, True)
    conv2d_18 = torch.ops.aten.conv2d.default(batch_norm_17, p_features_9_0_weight)
    add__18 = torch.ops.aten.add_.Tensor(b_features_9_1_num_batches_tracked, 1)
    batch_norm_18 = torch.ops.aten.batch_norm.default(conv2d_18, p_features_9_1_weight, p_features_9_1_bias, b_features_9_1_running_mean, b_features_9_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__12 = torch.ops.aten.hardtanh_.default(batch_norm_18, 0.0, 6.0)
    conv2d_19 = torch.ops.aten.conv2d.default(hardtanh__12, p_features_9_3_weight, None, [2, 2], [1, 1], [1, 1], 192)
    add__19 = torch.ops.aten.add_.Tensor(b_features_9_4_num_batches_tracked, 1)
    batch_norm_19 = torch.ops.aten.batch_norm.default(conv2d_19, p_features_9_4_weight, p_features_9_4_bias, b_features_9_4_running_mean, b_features_9_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__13 = torch.ops.aten.hardtanh_.default(batch_norm_19, 0.0, 6.0)
    conv2d_20 = torch.ops.aten.conv2d.default(hardtanh__13, p_features_9_6_weight)
    add__20 = torch.ops.aten.add_.Tensor(b_features_9_7_num_batches_tracked, 1)
    batch_norm_20 = torch.ops.aten.batch_norm.default(conv2d_20, p_features_9_7_weight, p_features_9_7_bias, b_features_9_7_running_mean, b_features_9_7_running_var, True, 0.1, 1e-05, True)
    conv2d_21 = torch.ops.aten.conv2d.default(batch_norm_20, p_features_10_0_weight)
    add__21 = torch.ops.aten.add_.Tensor(b_features_10_1_num_batches_tracked, 1)
    batch_norm_21 = torch.ops.aten.batch_norm.default(conv2d_21, p_features_10_1_weight, p_features_10_1_bias, b_features_10_1_running_mean, b_features_10_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__14 = torch.ops.aten.hardtanh_.default(batch_norm_21, 0.0, 6.0)
    conv2d_22 = torch.ops.aten.conv2d.default(hardtanh__14, p_features_10_3_weight, None, [1, 1], [1, 1], [1, 1], 384)
    add__22 = torch.ops.aten.add_.Tensor(b_features_10_4_num_batches_tracked, 1)
    batch_norm_22 = torch.ops.aten.batch_norm.default(conv2d_22, p_features_10_4_weight, p_features_10_4_bias, b_features_10_4_running_mean, b_features_10_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__15 = torch.ops.aten.hardtanh_.default(batch_norm_22, 0.0, 6.0)
    conv2d_23 = torch.ops.aten.conv2d.default(hardtanh__15, p_features_10_6_weight)
    add__23 = torch.ops.aten.add_.Tensor(b_features_10_7_num_batches_tracked, 1)
    batch_norm_23 = torch.ops.aten.batch_norm.default(conv2d_23, p_features_10_7_weight, p_features_10_7_bias, b_features_10_7_running_mean, b_features_10_7_running_var, True, 0.1, 1e-05, True)
    conv2d_24 = torch.ops.aten.conv2d.default(batch_norm_23, p_features_11_0_weight)
    add__24 = torch.ops.aten.add_.Tensor(b_features_11_1_num_batches_tracked, 1)
    batch_norm_24 = torch.ops.aten.batch_norm.default(conv2d_24, p_features_11_1_weight, p_features_11_1_bias, b_features_11_1_running_mean, b_features_11_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__16 = torch.ops.aten.hardtanh_.default(batch_norm_24, 0.0, 6.0)
    conv2d_25 = torch.ops.aten.conv2d.default(hardtanh__16, p_features_11_3_weight, None, [1, 1], [1, 1], [1, 1], 384)
    add__25 = torch.ops.aten.add_.Tensor(b_features_11_4_num_batches_tracked, 1)
    batch_norm_25 = torch.ops.aten.batch_norm.default(conv2d_25, p_features_11_4_weight, p_features_11_4_bias, b_features_11_4_running_mean, b_features_11_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__17 = torch.ops.aten.hardtanh_.default(batch_norm_25, 0.0, 6.0)
    conv2d_26 = torch.ops.aten.conv2d.default(hardtanh__17, p_features_11_6_weight)
    add__26 = torch.ops.aten.add_.Tensor(b_features_11_7_num_batches_tracked, 1)
    batch_norm_26 = torch.ops.aten.batch_norm.default(conv2d_26, p_features_11_7_weight, p_features_11_7_bias, b_features_11_7_running_mean, b_features_11_7_running_var, True, 0.1, 1e-05, True)
    conv2d_27 = torch.ops.aten.conv2d.default(batch_norm_26, p_features_12_0_weight)
    add__27 = torch.ops.aten.add_.Tensor(b_features_12_1_num_batches_tracked, 1)
    batch_norm_27 = torch.ops.aten.batch_norm.default(conv2d_27, p_features_12_1_weight, p_features_12_1_bias, b_features_12_1_running_mean, b_features_12_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__18 = torch.ops.aten.hardtanh_.default(batch_norm_27, 0.0, 6.0)
    conv2d_28 = torch.ops.aten.conv2d.default(hardtanh__18, p_features_12_3_weight, None, [1, 1], [1, 1], [1, 1], 384)
    add__28 = torch.ops.aten.add_.Tensor(b_features_12_4_num_batches_tracked, 1)
    batch_norm_28 = torch.ops.aten.batch_norm.default(conv2d_28, p_features_12_4_weight, p_features_12_4_bias, b_features_12_4_running_mean, b_features_12_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__19 = torch.ops.aten.hardtanh_.default(batch_norm_28, 0.0, 6.0)
    conv2d_29 = torch.ops.aten.conv2d.default(hardtanh__19, p_features_12_6_weight)
    add__29 = torch.ops.aten.add_.Tensor(b_features_12_7_num_batches_tracked, 1)
    batch_norm_29 = torch.ops.aten.batch_norm.default(conv2d_29, p_features_12_7_weight, p_features_12_7_bias, b_features_12_7_running_mean, b_features_12_7_running_var, True, 0.1, 1e-05, True)
    conv2d_30 = torch.ops.aten.conv2d.default(batch_norm_29, p_features_13_0_weight)
    add__30 = torch.ops.aten.add_.Tensor(b_features_13_1_num_batches_tracked, 1)
    batch_norm_30 = torch.ops.aten.batch_norm.default(conv2d_30, p_features_13_1_weight, p_features_13_1_bias, b_features_13_1_running_mean, b_features_13_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__20 = torch.ops.aten.hardtanh_.default(batch_norm_30, 0.0, 6.0)
    conv2d_31 = torch.ops.aten.conv2d.default(hardtanh__20, p_features_13_3_weight, None, [1, 1], [1, 1], [1, 1], 384)
    add__31 = torch.ops.aten.add_.Tensor(b_features_13_4_num_batches_tracked, 1)
    batch_norm_31 = torch.ops.aten.batch_norm.default(conv2d_31, p_features_13_4_weight, p_features_13_4_bias, b_features_13_4_running_mean, b_features_13_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__21 = torch.ops.aten.hardtanh_.default(batch_norm_31, 0.0, 6.0)
    conv2d_32 = torch.ops.aten.conv2d.default(hardtanh__21, p_features_13_6_weight)
    add__32 = torch.ops.aten.add_.Tensor(b_features_13_7_num_batches_tracked, 1)
    batch_norm_32 = torch.ops.aten.batch_norm.default(conv2d_32, p_features_13_7_weight, p_features_13_7_bias, b_features_13_7_running_mean, b_features_13_7_running_var, True, 0.1, 1e-05, True)
    conv2d_33 = torch.ops.aten.conv2d.default(batch_norm_32, p_features_14_0_weight)
    add__33 = torch.ops.aten.add_.Tensor(b_features_14_1_num_batches_tracked, 1)
    batch_norm_33 = torch.ops.aten.batch_norm.default(conv2d_33, p_features_14_1_weight, p_features_14_1_bias, b_features_14_1_running_mean, b_features_14_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__22 = torch.ops.aten.hardtanh_.default(batch_norm_33, 0.0, 6.0)
    conv2d_34 = torch.ops.aten.conv2d.default(hardtanh__22, p_features_14_3_weight, None, [1, 1], [1, 1], [1, 1], 576)
    add__34 = torch.ops.aten.add_.Tensor(b_features_14_4_num_batches_tracked, 1)
    batch_norm_34 = torch.ops.aten.batch_norm.default(conv2d_34, p_features_14_4_weight, p_features_14_4_bias, b_features_14_4_running_mean, b_features_14_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__23 = torch.ops.aten.hardtanh_.default(batch_norm_34, 0.0, 6.0)
    conv2d_35 = torch.ops.aten.conv2d.default(hardtanh__23, p_features_14_6_weight)
    add__35 = torch.ops.aten.add_.Tensor(b_features_14_7_num_batches_tracked, 1)
    batch_norm_35 = torch.ops.aten.batch_norm.default(conv2d_35, p_features_14_7_weight, p_features_14_7_bias, b_features_14_7_running_mean, b_features_14_7_running_var, True, 0.1, 1e-05, True)
    conv2d_36 = torch.ops.aten.conv2d.default(batch_norm_35, p_features_15_0_weight)
    add__36 = torch.ops.aten.add_.Tensor(b_features_15_1_num_batches_tracked, 1)
    batch_norm_36 = torch.ops.aten.batch_norm.default(conv2d_36, p_features_15_1_weight, p_features_15_1_bias, b_features_15_1_running_mean, b_features_15_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__24 = torch.ops.aten.hardtanh_.default(batch_norm_36, 0.0, 6.0)
    conv2d_37 = torch.ops.aten.conv2d.default(hardtanh__24, p_features_15_3_weight, None, [1, 1], [1, 1], [1, 1], 576)
    add__37 = torch.ops.aten.add_.Tensor(b_features_15_4_num_batches_tracked, 1)
    batch_norm_37 = torch.ops.aten.batch_norm.default(conv2d_37, p_features_15_4_weight, p_features_15_4_bias, b_features_15_4_running_mean, b_features_15_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__25 = torch.ops.aten.hardtanh_.default(batch_norm_37, 0.0, 6.0)
    conv2d_38 = torch.ops.aten.conv2d.default(hardtanh__25, p_features_15_6_weight)
    add__38 = torch.ops.aten.add_.Tensor(b_features_15_7_num_batches_tracked, 1)
    batch_norm_38 = torch.ops.aten.batch_norm.default(conv2d_38, p_features_15_7_weight, p_features_15_7_bias, b_features_15_7_running_mean, b_features_15_7_running_var, True, 0.1, 1e-05, True)
    conv2d_39 = torch.ops.aten.conv2d.default(batch_norm_38, p_features_16_0_weight)
    add__39 = torch.ops.aten.add_.Tensor(b_features_16_1_num_batches_tracked, 1)
    batch_norm_39 = torch.ops.aten.batch_norm.default(conv2d_39, p_features_16_1_weight, p_features_16_1_bias, b_features_16_1_running_mean, b_features_16_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__26 = torch.ops.aten.hardtanh_.default(batch_norm_39, 0.0, 6.0)
    conv2d_40 = torch.ops.aten.conv2d.default(hardtanh__26, p_features_16_3_weight, None, [2, 2], [1, 1], [1, 1], 576)
    add__40 = torch.ops.aten.add_.Tensor(b_features_16_4_num_batches_tracked, 1)
    batch_norm_40 = torch.ops.aten.batch_norm.default(conv2d_40, p_features_16_4_weight, p_features_16_4_bias, b_features_16_4_running_mean, b_features_16_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__27 = torch.ops.aten.hardtanh_.default(batch_norm_40, 0.0, 6.0)
    conv2d_41 = torch.ops.aten.conv2d.default(hardtanh__27, p_features_16_6_weight)
    add__41 = torch.ops.aten.add_.Tensor(b_features_16_7_num_batches_tracked, 1)
    batch_norm_41 = torch.ops.aten.batch_norm.default(conv2d_41, p_features_16_7_weight, p_features_16_7_bias, b_features_16_7_running_mean, b_features_16_7_running_var, True, 0.1, 1e-05, True)
    conv2d_42 = torch.ops.aten.conv2d.default(batch_norm_41, p_features_17_0_weight)
    add__42 = torch.ops.aten.add_.Tensor(b_features_17_1_num_batches_tracked, 1)
    batch_norm_42 = torch.ops.aten.batch_norm.default(conv2d_42, p_features_17_1_weight, p_features_17_1_bias, b_features_17_1_running_mean, b_features_17_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__28 = torch.ops.aten.hardtanh_.default(batch_norm_42, 0.0, 6.0)
    conv2d_43 = torch.ops.aten.conv2d.default(hardtanh__28, p_features_17_3_weight, None, [1, 1], [1, 1], [1, 1], 960)
    add__43 = torch.ops.aten.add_.Tensor(b_features_17_4_num_batches_tracked, 1)
    batch_norm_43 = torch.ops.aten.batch_norm.default(conv2d_43, p_features_17_4_weight, p_features_17_4_bias, b_features_17_4_running_mean, b_features_17_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__29 = torch.ops.aten.hardtanh_.default(batch_norm_43, 0.0, 6.0)
    conv2d_44 = torch.ops.aten.conv2d.default(hardtanh__29, p_features_17_6_weight)
    add__44 = torch.ops.aten.add_.Tensor(b_features_17_7_num_batches_tracked, 1)
    batch_norm_44 = torch.ops.aten.batch_norm.default(conv2d_44, p_features_17_7_weight, p_features_17_7_bias, b_features_17_7_running_mean, b_features_17_7_running_var, True, 0.1, 1e-05, True)
    conv2d_45 = torch.ops.aten.conv2d.default(batch_norm_44, p_features_18_0_weight)
    add__45 = torch.ops.aten.add_.Tensor(b_features_18_1_num_batches_tracked, 1)
    batch_norm_45 = torch.ops.aten.batch_norm.default(conv2d_45, p_features_18_1_weight, p_features_18_1_bias, b_features_18_1_running_mean, b_features_18_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__30 = torch.ops.aten.hardtanh_.default(batch_norm_45, 0.0, 6.0)
    conv2d_46 = torch.ops.aten.conv2d.default(hardtanh__30, p_features_18_3_weight, None, [1, 1], [1, 1], [1, 1], 960)
    add__46 = torch.ops.aten.add_.Tensor(b_features_18_4_num_batches_tracked, 1)
    batch_norm_46 = torch.ops.aten.batch_norm.default(conv2d_46, p_features_18_4_weight, p_features_18_4_bias, b_features_18_4_running_mean, b_features_18_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__31 = torch.ops.aten.hardtanh_.default(batch_norm_46, 0.0, 6.0)
    conv2d_47 = torch.ops.aten.conv2d.default(hardtanh__31, p_features_18_6_weight)
    add__47 = torch.ops.aten.add_.Tensor(b_features_18_7_num_batches_tracked, 1)
    batch_norm_47 = torch.ops.aten.batch_norm.default(conv2d_47, p_features_18_7_weight, p_features_18_7_bias, b_features_18_7_running_mean, b_features_18_7_running_var, True, 0.1, 1e-05, True)
    conv2d_48 = torch.ops.aten.conv2d.default(batch_norm_47, p_features_19_0_weight)
    add__48 = torch.ops.aten.add_.Tensor(b_features_19_1_num_batches_tracked, 1)
    batch_norm_48 = torch.ops.aten.batch_norm.default(conv2d_48, p_features_19_1_weight, p_features_19_1_bias, b_features_19_1_running_mean, b_features_19_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__32 = torch.ops.aten.hardtanh_.default(batch_norm_48, 0.0, 6.0)
    conv2d_49 = torch.ops.aten.conv2d.default(hardtanh__32, p_features_19_3_weight, None, [1, 1], [1, 1], [1, 1], 960)
    add__49 = torch.ops.aten.add_.Tensor(b_features_19_4_num_batches_tracked, 1)
    batch_norm_49 = torch.ops.aten.batch_norm.default(conv2d_49, p_features_19_4_weight, p_features_19_4_bias, b_features_19_4_running_mean, b_features_19_4_running_var, True, 0.1, 1e-05, True)
    hardtanh__33 = torch.ops.aten.hardtanh_.default(batch_norm_49, 0.0, 6.0)
    conv2d_50 = torch.ops.aten.conv2d.default(hardtanh__33, p_features_19_6_weight)
    add__50 = torch.ops.aten.add_.Tensor(b_features_19_7_num_batches_tracked, 1)
    batch_norm_50 = torch.ops.aten.batch_norm.default(conv2d_50, p_features_19_7_weight, p_features_19_7_bias, b_features_19_7_running_mean, b_features_19_7_running_var, True, 0.1, 1e-05, True)
    conv2d_51 = torch.ops.aten.conv2d.default(batch_norm_50, p_features_20_weight)
    add__51 = torch.ops.aten.add_.Tensor(b_features_21_num_batches_tracked, 1)
    batch_norm_51 = torch.ops.aten.batch_norm.default(conv2d_51, p_features_21_weight, p_features_21_bias, b_features_21_running_mean, b_features_21_running_var, True, 0.1, 1e-05, True)
    hardtanh__34 = torch.ops.aten.hardtanh_.default(batch_norm_51, 0.0, 6.0)
    adaptive_avg_pool2d = torch.ops.aten.adaptive_avg_pool2d.default(hardtanh__34, [1, 1])
    view = torch.ops.aten.view.default(adaptive_avg_pool2d, [10, -1])
    dropout = torch.ops.aten.dropout.default(view, 0.0, True)
    linear = torch.ops.aten.linear.default(dropout, p_classifier_1_weight, p_classifier_1_bias)
    return (linear,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, num_classes=1000):
            """
            MobileNetV2 architecture implementation in PyTorch.

            :param num_classes: The number of output classes. Default is 1000.
            """
            super(Model, self).__init__()
        
            def _make_divisible(v, divisor, min_value=None):
                """
                This function ensures that the number of channels is divisible by the divisor.
                """
                if min_value is None:
                    min_value = divisor
                new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
                # Make sure that round down does not go down by more than 10%.
                if new_v < 0.9 * v:
                    new_v += divisor
                return new_v

            def _inverted_residual_block(inp, oup, stride, expand_ratio):
                """
                Inverted Residual Block for MobileNetV2.
                """
                hidden_dim = int(inp * expand_ratio)
                use_res_connect = stride == 1 and inp == oup

                layers = []
                if expand_ratio != 1:
                    # Pointwise convolution
                    layers.append(nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False))
                    layers.append(nn.BatchNorm2d(hidden_dim))
                    layers.append(nn.ReLU6(inplace=True))

                layers.extend([
                    # Depthwise convolution
                    nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                    # Pointwise linear convolution
                    nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(oup),
                ])

                if use_res_connect:
                    return nn.Sequential(*layers), True
                else:
                    return nn.Sequential(*layers), False

            # MobileNetV2 architecture
            input_channel = 32
            last_channel = 1280
            inverted_residual_setting = [
                # t, c, n, s
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                [6, 160, 3, 2],
                [6, 320, 1, 1],
            ]

            # Building first layer
            features = [nn.Conv2d(3, input_channel, 3, 2, 1, bias=False),
                        nn.BatchNorm2d(input_channel),
                        nn.ReLU6(inplace=True)]

            # Building inverted residual blocks
            for t, c, n, s in inverted_residual_setting:
                output_channel = _make_divisible(c, 8)
                for i in range(n):
                    stride = s if i == 0 else 1
                    features.append(_inverted_residual_block(input_channel, output_channel, stride, expand_ratio=t)[0])
                    input_channel = output_channel

            # Building last several layers
            features.append(nn.Conv2d(input_channel, last_channel, 1, 1, 0, bias=False))
            features.append(nn.BatchNorm2d(last_channel))
            features.append(nn.ReLU6(inplace=True))

            # Final layer
            features.append(nn.AdaptiveAvgPool2d((1, 1)))

            self.features = nn.Sequential(*features)

            # Linear layer
            self.classifier = nn.Sequential(
                nn.Dropout(0.0),
                nn.Linear(last_channel, num_classes),
            )

            # Weight initialization
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0, 0.01)
                    nn.init.zeros_(m.bias)

        def forward(self, x):
            """
            Forward pass of the MobileNetV2 model.

            :param x: The input tensor, shape (batch_size, 3, 224, 224)
            :return: The output tensor, shape (batch_size, num_classes)
            """
            x = self.features(x)
            x = x.view(x.size(0), -1)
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