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
    _param_map = {'p_conv1_weight': 'conv1.weight', 'p_conv1_bias': 'conv1.bias', 'p_conv2_weight': 'conv2.weight', 'p_conv2_bias': 'conv2.bias', 'p_conv3_weight': 'conv3.weight', 'p_conv3_bias': 'conv3.bias', 'p_inception3a_branch1x1_weight': 'inception3a.branch1x1.weight', 'p_inception3a_branch1x1_bias': 'inception3a.branch1x1.bias', 'p_inception3a_branch3x3_0_weight': 'inception3a.branch3x3.0.weight', 'p_inception3a_branch3x3_0_bias': 'inception3a.branch3x3.0.bias', 'p_inception3a_branch3x3_1_weight': 'inception3a.branch3x3.1.weight', 'p_inception3a_branch3x3_1_bias': 'inception3a.branch3x3.1.bias', 'p_inception3a_branch5x5_0_weight': 'inception3a.branch5x5.0.weight', 'p_inception3a_branch5x5_0_bias': 'inception3a.branch5x5.0.bias', 'p_inception3a_branch5x5_1_weight': 'inception3a.branch5x5.1.weight', 'p_inception3a_branch5x5_1_bias': 'inception3a.branch5x5.1.bias', 'p_inception3a_branch_pool_1_weight': 'inception3a.branch_pool.1.weight', 'p_inception3a_branch_pool_1_bias': 'inception3a.branch_pool.1.bias', 'p_inception3b_branch1x1_weight': 'inception3b.branch1x1.weight', 'p_inception3b_branch1x1_bias': 'inception3b.branch1x1.bias', 'p_inception3b_branch3x3_0_weight': 'inception3b.branch3x3.0.weight', 'p_inception3b_branch3x3_0_bias': 'inception3b.branch3x3.0.bias', 'p_inception3b_branch3x3_1_weight': 'inception3b.branch3x3.1.weight', 'p_inception3b_branch3x3_1_bias': 'inception3b.branch3x3.1.bias', 'p_inception3b_branch5x5_0_weight': 'inception3b.branch5x5.0.weight', 'p_inception3b_branch5x5_0_bias': 'inception3b.branch5x5.0.bias', 'p_inception3b_branch5x5_1_weight': 'inception3b.branch5x5.1.weight', 'p_inception3b_branch5x5_1_bias': 'inception3b.branch5x5.1.bias', 'p_inception3b_branch_pool_1_weight': 'inception3b.branch_pool.1.weight', 'p_inception3b_branch_pool_1_bias': 'inception3b.branch_pool.1.bias', 'p_inception4a_branch1x1_weight': 'inception4a.branch1x1.weight', 'p_inception4a_branch1x1_bias': 'inception4a.branch1x1.bias', 'p_inception4a_branch3x3_0_weight': 'inception4a.branch3x3.0.weight', 'p_inception4a_branch3x3_0_bias': 'inception4a.branch3x3.0.bias', 'p_inception4a_branch3x3_1_weight': 'inception4a.branch3x3.1.weight', 'p_inception4a_branch3x3_1_bias': 'inception4a.branch3x3.1.bias', 'p_inception4a_branch5x5_0_weight': 'inception4a.branch5x5.0.weight', 'p_inception4a_branch5x5_0_bias': 'inception4a.branch5x5.0.bias', 'p_inception4a_branch5x5_1_weight': 'inception4a.branch5x5.1.weight', 'p_inception4a_branch5x5_1_bias': 'inception4a.branch5x5.1.bias', 'p_inception4a_branch_pool_1_weight': 'inception4a.branch_pool.1.weight', 'p_inception4a_branch_pool_1_bias': 'inception4a.branch_pool.1.bias', 'p_inception4b_branch1x1_weight': 'inception4b.branch1x1.weight', 'p_inception4b_branch1x1_bias': 'inception4b.branch1x1.bias', 'p_inception4b_branch3x3_0_weight': 'inception4b.branch3x3.0.weight', 'p_inception4b_branch3x3_0_bias': 'inception4b.branch3x3.0.bias', 'p_inception4b_branch3x3_1_weight': 'inception4b.branch3x3.1.weight', 'p_inception4b_branch3x3_1_bias': 'inception4b.branch3x3.1.bias', 'p_inception4b_branch5x5_0_weight': 'inception4b.branch5x5.0.weight', 'p_inception4b_branch5x5_0_bias': 'inception4b.branch5x5.0.bias', 'p_inception4b_branch5x5_1_weight': 'inception4b.branch5x5.1.weight', 'p_inception4b_branch5x5_1_bias': 'inception4b.branch5x5.1.bias', 'p_inception4b_branch_pool_1_weight': 'inception4b.branch_pool.1.weight', 'p_inception4b_branch_pool_1_bias': 'inception4b.branch_pool.1.bias', 'p_inception4c_branch1x1_weight': 'inception4c.branch1x1.weight', 'p_inception4c_branch1x1_bias': 'inception4c.branch1x1.bias', 'p_inception4c_branch3x3_0_weight': 'inception4c.branch3x3.0.weight', 'p_inception4c_branch3x3_0_bias': 'inception4c.branch3x3.0.bias', 'p_inception4c_branch3x3_1_weight': 'inception4c.branch3x3.1.weight', 'p_inception4c_branch3x3_1_bias': 'inception4c.branch3x3.1.bias', 'p_inception4c_branch5x5_0_weight': 'inception4c.branch5x5.0.weight', 'p_inception4c_branch5x5_0_bias': 'inception4c.branch5x5.0.bias', 'p_inception4c_branch5x5_1_weight': 'inception4c.branch5x5.1.weight', 'p_inception4c_branch5x5_1_bias': 'inception4c.branch5x5.1.bias', 'p_inception4c_branch_pool_1_weight': 'inception4c.branch_pool.1.weight', 'p_inception4c_branch_pool_1_bias': 'inception4c.branch_pool.1.bias', 'p_inception4d_branch1x1_weight': 'inception4d.branch1x1.weight', 'p_inception4d_branch1x1_bias': 'inception4d.branch1x1.bias', 'p_inception4d_branch3x3_0_weight': 'inception4d.branch3x3.0.weight', 'p_inception4d_branch3x3_0_bias': 'inception4d.branch3x3.0.bias', 'p_inception4d_branch3x3_1_weight': 'inception4d.branch3x3.1.weight', 'p_inception4d_branch3x3_1_bias': 'inception4d.branch3x3.1.bias', 'p_inception4d_branch5x5_0_weight': 'inception4d.branch5x5.0.weight', 'p_inception4d_branch5x5_0_bias': 'inception4d.branch5x5.0.bias', 'p_inception4d_branch5x5_1_weight': 'inception4d.branch5x5.1.weight', 'p_inception4d_branch5x5_1_bias': 'inception4d.branch5x5.1.bias', 'p_inception4d_branch_pool_1_weight': 'inception4d.branch_pool.1.weight', 'p_inception4d_branch_pool_1_bias': 'inception4d.branch_pool.1.bias', 'p_inception4e_branch1x1_weight': 'inception4e.branch1x1.weight', 'p_inception4e_branch1x1_bias': 'inception4e.branch1x1.bias', 'p_inception4e_branch3x3_0_weight': 'inception4e.branch3x3.0.weight', 'p_inception4e_branch3x3_0_bias': 'inception4e.branch3x3.0.bias', 'p_inception4e_branch3x3_1_weight': 'inception4e.branch3x3.1.weight', 'p_inception4e_branch3x3_1_bias': 'inception4e.branch3x3.1.bias', 'p_inception4e_branch5x5_0_weight': 'inception4e.branch5x5.0.weight', 'p_inception4e_branch5x5_0_bias': 'inception4e.branch5x5.0.bias', 'p_inception4e_branch5x5_1_weight': 'inception4e.branch5x5.1.weight', 'p_inception4e_branch5x5_1_bias': 'inception4e.branch5x5.1.bias', 'p_inception4e_branch_pool_1_weight': 'inception4e.branch_pool.1.weight', 'p_inception4e_branch_pool_1_bias': 'inception4e.branch_pool.1.bias', 'p_inception5a_branch1x1_weight': 'inception5a.branch1x1.weight', 'p_inception5a_branch1x1_bias': 'inception5a.branch1x1.bias', 'p_inception5a_branch3x3_0_weight': 'inception5a.branch3x3.0.weight', 'p_inception5a_branch3x3_0_bias': 'inception5a.branch3x3.0.bias', 'p_inception5a_branch3x3_1_weight': 'inception5a.branch3x3.1.weight', 'p_inception5a_branch3x3_1_bias': 'inception5a.branch3x3.1.bias', 'p_inception5a_branch5x5_0_weight': 'inception5a.branch5x5.0.weight', 'p_inception5a_branch5x5_0_bias': 'inception5a.branch5x5.0.bias', 'p_inception5a_branch5x5_1_weight': 'inception5a.branch5x5.1.weight', 'p_inception5a_branch5x5_1_bias': 'inception5a.branch5x5.1.bias', 'p_inception5a_branch_pool_1_weight': 'inception5a.branch_pool.1.weight', 'p_inception5a_branch_pool_1_bias': 'inception5a.branch_pool.1.bias', 'p_inception5b_branch1x1_weight': 'inception5b.branch1x1.weight', 'p_inception5b_branch1x1_bias': 'inception5b.branch1x1.bias', 'p_inception5b_branch3x3_0_weight': 'inception5b.branch3x3.0.weight', 'p_inception5b_branch3x3_0_bias': 'inception5b.branch3x3.0.bias', 'p_inception5b_branch3x3_1_weight': 'inception5b.branch3x3.1.weight', 'p_inception5b_branch3x3_1_bias': 'inception5b.branch3x3.1.bias', 'p_inception5b_branch5x5_0_weight': 'inception5b.branch5x5.0.weight', 'p_inception5b_branch5x5_0_bias': 'inception5b.branch5x5.0.bias', 'p_inception5b_branch5x5_1_weight': 'inception5b.branch5x5.1.weight', 'p_inception5b_branch5x5_1_bias': 'inception5b.branch5x5.1.bias', 'p_inception5b_branch_pool_1_weight': 'inception5b.branch_pool.1.weight', 'p_inception5b_branch_pool_1_bias': 'inception5b.branch_pool.1.bias', 'p_fc_weight': 'fc.weight', 'p_fc_bias': 'fc.bias'}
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
        'p_inception3a_branch1x1_weight'
        'p_inception3a_branch1x1_bias'
        'p_inception3a_branch3x3_0_weight'
        'p_inception3a_branch3x3_0_bias'
        'p_inception3a_branch3x3_1_weight'
        'p_inception3a_branch3x3_1_bias'
        'p_inception3a_branch5x5_0_weight'
        'p_inception3a_branch5x5_0_bias'
        'p_inception3a_branch5x5_1_weight'
        'p_inception3a_branch5x5_1_bias'
        'p_inception3a_branch_pool_1_weight'
        'p_inception3a_branch_pool_1_bias'
        'p_inception3b_branch1x1_weight'
        'p_inception3b_branch1x1_bias'
        'p_inception3b_branch3x3_0_weight'
        'p_inception3b_branch3x3_0_bias'
        'p_inception3b_branch3x3_1_weight'
        'p_inception3b_branch3x3_1_bias'
        'p_inception3b_branch5x5_0_weight'
        'p_inception3b_branch5x5_0_bias'
        'p_inception3b_branch5x5_1_weight'
        'p_inception3b_branch5x5_1_bias'
        'p_inception3b_branch_pool_1_weight'
        'p_inception3b_branch_pool_1_bias'
        'p_inception4a_branch1x1_weight'
        'p_inception4a_branch1x1_bias'
        'p_inception4a_branch3x3_0_weight'
        'p_inception4a_branch3x3_0_bias'
        'p_inception4a_branch3x3_1_weight'
        'p_inception4a_branch3x3_1_bias'
        'p_inception4a_branch5x5_0_weight'
        'p_inception4a_branch5x5_0_bias'
        'p_inception4a_branch5x5_1_weight'
        'p_inception4a_branch5x5_1_bias'
        'p_inception4a_branch_pool_1_weight'
        'p_inception4a_branch_pool_1_bias'
        'p_inception4b_branch1x1_weight'
        'p_inception4b_branch1x1_bias'
        'p_inception4b_branch3x3_0_weight'
        'p_inception4b_branch3x3_0_bias'
        'p_inception4b_branch3x3_1_weight'
        'p_inception4b_branch3x3_1_bias'
        'p_inception4b_branch5x5_0_weight'
        'p_inception4b_branch5x5_0_bias'
        'p_inception4b_branch5x5_1_weight'
        'p_inception4b_branch5x5_1_bias'
        'p_inception4b_branch_pool_1_weight'
        'p_inception4b_branch_pool_1_bias'
        'p_inception4c_branch1x1_weight'
        'p_inception4c_branch1x1_bias'
        'p_inception4c_branch3x3_0_weight'
        'p_inception4c_branch3x3_0_bias'
        'p_inception4c_branch3x3_1_weight'
        'p_inception4c_branch3x3_1_bias'
        'p_inception4c_branch5x5_0_weight'
        'p_inception4c_branch5x5_0_bias'
        'p_inception4c_branch5x5_1_weight'
        'p_inception4c_branch5x5_1_bias'
        'p_inception4c_branch_pool_1_weight'
        'p_inception4c_branch_pool_1_bias'
        'p_inception4d_branch1x1_weight'
        'p_inception4d_branch1x1_bias'
        'p_inception4d_branch3x3_0_weight'
        'p_inception4d_branch3x3_0_bias'
        'p_inception4d_branch3x3_1_weight'
        'p_inception4d_branch3x3_1_bias'
        'p_inception4d_branch5x5_0_weight'
        'p_inception4d_branch5x5_0_bias'
        'p_inception4d_branch5x5_1_weight'
        'p_inception4d_branch5x5_1_bias'
        'p_inception4d_branch_pool_1_weight'
        'p_inception4d_branch_pool_1_bias'
        'p_inception4e_branch1x1_weight'
        'p_inception4e_branch1x1_bias'
        'p_inception4e_branch3x3_0_weight'
        'p_inception4e_branch3x3_0_bias'
        'p_inception4e_branch3x3_1_weight'
        'p_inception4e_branch3x3_1_bias'
        'p_inception4e_branch5x5_0_weight'
        'p_inception4e_branch5x5_0_bias'
        'p_inception4e_branch5x5_1_weight'
        'p_inception4e_branch5x5_1_bias'
        'p_inception4e_branch_pool_1_weight'
        'p_inception4e_branch_pool_1_bias'
        'p_inception5a_branch1x1_weight'
        'p_inception5a_branch1x1_bias'
        'p_inception5a_branch3x3_0_weight'
        'p_inception5a_branch3x3_0_bias'
        'p_inception5a_branch3x3_1_weight'
        'p_inception5a_branch3x3_1_bias'
        'p_inception5a_branch5x5_0_weight'
        'p_inception5a_branch5x5_0_bias'
        'p_inception5a_branch5x5_1_weight'
        'p_inception5a_branch5x5_1_bias'
        'p_inception5a_branch_pool_1_weight'
        'p_inception5a_branch_pool_1_bias'
        'p_inception5b_branch1x1_weight'
        'p_inception5b_branch1x1_bias'
        'p_inception5b_branch3x3_0_weight'
        'p_inception5b_branch3x3_0_bias'
        'p_inception5b_branch3x3_1_weight'
        'p_inception5b_branch3x3_1_bias'
        'p_inception5b_branch5x5_0_weight'
        'p_inception5b_branch5x5_0_bias'
        'p_inception5b_branch5x5_1_weight'
        'p_inception5b_branch5x5_1_bias'
        'p_inception5b_branch_pool_1_weight'
        'p_inception5b_branch_pool_1_bias'
        'p_fc_weight'
        'p_fc_bias'
        'x'
    """
    p_conv1_weight = ph['p_conv1_weight']
    p_conv1_bias = ph['p_conv1_bias']
    p_conv2_weight = ph['p_conv2_weight']
    p_conv2_bias = ph['p_conv2_bias']
    p_conv3_weight = ph['p_conv3_weight']
    p_conv3_bias = ph['p_conv3_bias']
    p_inception3a_branch1x1_weight = ph['p_inception3a_branch1x1_weight']
    p_inception3a_branch1x1_bias = ph['p_inception3a_branch1x1_bias']
    p_inception3a_branch3x3_0_weight = ph['p_inception3a_branch3x3_0_weight']
    p_inception3a_branch3x3_0_bias = ph['p_inception3a_branch3x3_0_bias']
    p_inception3a_branch3x3_1_weight = ph['p_inception3a_branch3x3_1_weight']
    p_inception3a_branch3x3_1_bias = ph['p_inception3a_branch3x3_1_bias']
    p_inception3a_branch5x5_0_weight = ph['p_inception3a_branch5x5_0_weight']
    p_inception3a_branch5x5_0_bias = ph['p_inception3a_branch5x5_0_bias']
    p_inception3a_branch5x5_1_weight = ph['p_inception3a_branch5x5_1_weight']
    p_inception3a_branch5x5_1_bias = ph['p_inception3a_branch5x5_1_bias']
    p_inception3a_branch_pool_1_weight = ph['p_inception3a_branch_pool_1_weight']
    p_inception3a_branch_pool_1_bias = ph['p_inception3a_branch_pool_1_bias']
    p_inception3b_branch1x1_weight = ph['p_inception3b_branch1x1_weight']
    p_inception3b_branch1x1_bias = ph['p_inception3b_branch1x1_bias']
    p_inception3b_branch3x3_0_weight = ph['p_inception3b_branch3x3_0_weight']
    p_inception3b_branch3x3_0_bias = ph['p_inception3b_branch3x3_0_bias']
    p_inception3b_branch3x3_1_weight = ph['p_inception3b_branch3x3_1_weight']
    p_inception3b_branch3x3_1_bias = ph['p_inception3b_branch3x3_1_bias']
    p_inception3b_branch5x5_0_weight = ph['p_inception3b_branch5x5_0_weight']
    p_inception3b_branch5x5_0_bias = ph['p_inception3b_branch5x5_0_bias']
    p_inception3b_branch5x5_1_weight = ph['p_inception3b_branch5x5_1_weight']
    p_inception3b_branch5x5_1_bias = ph['p_inception3b_branch5x5_1_bias']
    p_inception3b_branch_pool_1_weight = ph['p_inception3b_branch_pool_1_weight']
    p_inception3b_branch_pool_1_bias = ph['p_inception3b_branch_pool_1_bias']
    p_inception4a_branch1x1_weight = ph['p_inception4a_branch1x1_weight']
    p_inception4a_branch1x1_bias = ph['p_inception4a_branch1x1_bias']
    p_inception4a_branch3x3_0_weight = ph['p_inception4a_branch3x3_0_weight']
    p_inception4a_branch3x3_0_bias = ph['p_inception4a_branch3x3_0_bias']
    p_inception4a_branch3x3_1_weight = ph['p_inception4a_branch3x3_1_weight']
    p_inception4a_branch3x3_1_bias = ph['p_inception4a_branch3x3_1_bias']
    p_inception4a_branch5x5_0_weight = ph['p_inception4a_branch5x5_0_weight']
    p_inception4a_branch5x5_0_bias = ph['p_inception4a_branch5x5_0_bias']
    p_inception4a_branch5x5_1_weight = ph['p_inception4a_branch5x5_1_weight']
    p_inception4a_branch5x5_1_bias = ph['p_inception4a_branch5x5_1_bias']
    p_inception4a_branch_pool_1_weight = ph['p_inception4a_branch_pool_1_weight']
    p_inception4a_branch_pool_1_bias = ph['p_inception4a_branch_pool_1_bias']
    p_inception4b_branch1x1_weight = ph['p_inception4b_branch1x1_weight']
    p_inception4b_branch1x1_bias = ph['p_inception4b_branch1x1_bias']
    p_inception4b_branch3x3_0_weight = ph['p_inception4b_branch3x3_0_weight']
    p_inception4b_branch3x3_0_bias = ph['p_inception4b_branch3x3_0_bias']
    p_inception4b_branch3x3_1_weight = ph['p_inception4b_branch3x3_1_weight']
    p_inception4b_branch3x3_1_bias = ph['p_inception4b_branch3x3_1_bias']
    p_inception4b_branch5x5_0_weight = ph['p_inception4b_branch5x5_0_weight']
    p_inception4b_branch5x5_0_bias = ph['p_inception4b_branch5x5_0_bias']
    p_inception4b_branch5x5_1_weight = ph['p_inception4b_branch5x5_1_weight']
    p_inception4b_branch5x5_1_bias = ph['p_inception4b_branch5x5_1_bias']
    p_inception4b_branch_pool_1_weight = ph['p_inception4b_branch_pool_1_weight']
    p_inception4b_branch_pool_1_bias = ph['p_inception4b_branch_pool_1_bias']
    p_inception4c_branch1x1_weight = ph['p_inception4c_branch1x1_weight']
    p_inception4c_branch1x1_bias = ph['p_inception4c_branch1x1_bias']
    p_inception4c_branch3x3_0_weight = ph['p_inception4c_branch3x3_0_weight']
    p_inception4c_branch3x3_0_bias = ph['p_inception4c_branch3x3_0_bias']
    p_inception4c_branch3x3_1_weight = ph['p_inception4c_branch3x3_1_weight']
    p_inception4c_branch3x3_1_bias = ph['p_inception4c_branch3x3_1_bias']
    p_inception4c_branch5x5_0_weight = ph['p_inception4c_branch5x5_0_weight']
    p_inception4c_branch5x5_0_bias = ph['p_inception4c_branch5x5_0_bias']
    p_inception4c_branch5x5_1_weight = ph['p_inception4c_branch5x5_1_weight']
    p_inception4c_branch5x5_1_bias = ph['p_inception4c_branch5x5_1_bias']
    p_inception4c_branch_pool_1_weight = ph['p_inception4c_branch_pool_1_weight']
    p_inception4c_branch_pool_1_bias = ph['p_inception4c_branch_pool_1_bias']
    p_inception4d_branch1x1_weight = ph['p_inception4d_branch1x1_weight']
    p_inception4d_branch1x1_bias = ph['p_inception4d_branch1x1_bias']
    p_inception4d_branch3x3_0_weight = ph['p_inception4d_branch3x3_0_weight']
    p_inception4d_branch3x3_0_bias = ph['p_inception4d_branch3x3_0_bias']
    p_inception4d_branch3x3_1_weight = ph['p_inception4d_branch3x3_1_weight']
    p_inception4d_branch3x3_1_bias = ph['p_inception4d_branch3x3_1_bias']
    p_inception4d_branch5x5_0_weight = ph['p_inception4d_branch5x5_0_weight']
    p_inception4d_branch5x5_0_bias = ph['p_inception4d_branch5x5_0_bias']
    p_inception4d_branch5x5_1_weight = ph['p_inception4d_branch5x5_1_weight']
    p_inception4d_branch5x5_1_bias = ph['p_inception4d_branch5x5_1_bias']
    p_inception4d_branch_pool_1_weight = ph['p_inception4d_branch_pool_1_weight']
    p_inception4d_branch_pool_1_bias = ph['p_inception4d_branch_pool_1_bias']
    p_inception4e_branch1x1_weight = ph['p_inception4e_branch1x1_weight']
    p_inception4e_branch1x1_bias = ph['p_inception4e_branch1x1_bias']
    p_inception4e_branch3x3_0_weight = ph['p_inception4e_branch3x3_0_weight']
    p_inception4e_branch3x3_0_bias = ph['p_inception4e_branch3x3_0_bias']
    p_inception4e_branch3x3_1_weight = ph['p_inception4e_branch3x3_1_weight']
    p_inception4e_branch3x3_1_bias = ph['p_inception4e_branch3x3_1_bias']
    p_inception4e_branch5x5_0_weight = ph['p_inception4e_branch5x5_0_weight']
    p_inception4e_branch5x5_0_bias = ph['p_inception4e_branch5x5_0_bias']
    p_inception4e_branch5x5_1_weight = ph['p_inception4e_branch5x5_1_weight']
    p_inception4e_branch5x5_1_bias = ph['p_inception4e_branch5x5_1_bias']
    p_inception4e_branch_pool_1_weight = ph['p_inception4e_branch_pool_1_weight']
    p_inception4e_branch_pool_1_bias = ph['p_inception4e_branch_pool_1_bias']
    p_inception5a_branch1x1_weight = ph['p_inception5a_branch1x1_weight']
    p_inception5a_branch1x1_bias = ph['p_inception5a_branch1x1_bias']
    p_inception5a_branch3x3_0_weight = ph['p_inception5a_branch3x3_0_weight']
    p_inception5a_branch3x3_0_bias = ph['p_inception5a_branch3x3_0_bias']
    p_inception5a_branch3x3_1_weight = ph['p_inception5a_branch3x3_1_weight']
    p_inception5a_branch3x3_1_bias = ph['p_inception5a_branch3x3_1_bias']
    p_inception5a_branch5x5_0_weight = ph['p_inception5a_branch5x5_0_weight']
    p_inception5a_branch5x5_0_bias = ph['p_inception5a_branch5x5_0_bias']
    p_inception5a_branch5x5_1_weight = ph['p_inception5a_branch5x5_1_weight']
    p_inception5a_branch5x5_1_bias = ph['p_inception5a_branch5x5_1_bias']
    p_inception5a_branch_pool_1_weight = ph['p_inception5a_branch_pool_1_weight']
    p_inception5a_branch_pool_1_bias = ph['p_inception5a_branch_pool_1_bias']
    p_inception5b_branch1x1_weight = ph['p_inception5b_branch1x1_weight']
    p_inception5b_branch1x1_bias = ph['p_inception5b_branch1x1_bias']
    p_inception5b_branch3x3_0_weight = ph['p_inception5b_branch3x3_0_weight']
    p_inception5b_branch3x3_0_bias = ph['p_inception5b_branch3x3_0_bias']
    p_inception5b_branch3x3_1_weight = ph['p_inception5b_branch3x3_1_weight']
    p_inception5b_branch3x3_1_bias = ph['p_inception5b_branch3x3_1_bias']
    p_inception5b_branch5x5_0_weight = ph['p_inception5b_branch5x5_0_weight']
    p_inception5b_branch5x5_0_bias = ph['p_inception5b_branch5x5_0_bias']
    p_inception5b_branch5x5_1_weight = ph['p_inception5b_branch5x5_1_weight']
    p_inception5b_branch5x5_1_bias = ph['p_inception5b_branch5x5_1_bias']
    p_inception5b_branch_pool_1_weight = ph['p_inception5b_branch_pool_1_weight']
    p_inception5b_branch_pool_1_bias = ph['p_inception5b_branch_pool_1_bias']
    p_fc_weight = ph['p_fc_weight']
    p_fc_bias = ph['p_fc_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv1_weight, p_conv1_bias, [2, 2], [3, 3])
    relu = torch.ops.aten.relu.default(conv2d)
    max_pool2d = torch.ops.aten.max_pool2d.default(relu, [3, 3], [2, 2], [1, 1])
    conv2d_1 = torch.ops.aten.conv2d.default(max_pool2d, p_conv2_weight, p_conv2_bias)
    relu_1 = torch.ops.aten.relu.default(conv2d_1)
    conv2d_2 = torch.ops.aten.conv2d.default(relu_1, p_conv3_weight, p_conv3_bias, [1, 1], [1, 1])
    relu_2 = torch.ops.aten.relu.default(conv2d_2)
    max_pool2d_1 = torch.ops.aten.max_pool2d.default(relu_2, [3, 3], [2, 2], [1, 1])
    conv2d_3 = torch.ops.aten.conv2d.default(max_pool2d_1, p_inception3a_branch1x1_weight, p_inception3a_branch1x1_bias)
    conv2d_4 = torch.ops.aten.conv2d.default(max_pool2d_1, p_inception3a_branch3x3_0_weight, p_inception3a_branch3x3_0_bias)
    conv2d_5 = torch.ops.aten.conv2d.default(conv2d_4, p_inception3a_branch3x3_1_weight, p_inception3a_branch3x3_1_bias, [1, 1], [1, 1])
    conv2d_6 = torch.ops.aten.conv2d.default(max_pool2d_1, p_inception3a_branch5x5_0_weight, p_inception3a_branch5x5_0_bias)
    conv2d_7 = torch.ops.aten.conv2d.default(conv2d_6, p_inception3a_branch5x5_1_weight, p_inception3a_branch5x5_1_bias, [1, 1], [2, 2])
    max_pool2d_2 = torch.ops.aten.max_pool2d.default(max_pool2d_1, [3, 3], [1, 1], [1, 1])
    conv2d_8 = torch.ops.aten.conv2d.default(max_pool2d_2, p_inception3a_branch_pool_1_weight, p_inception3a_branch_pool_1_bias)
    cat = torch.ops.aten.cat.default([conv2d_3, conv2d_5, conv2d_7, conv2d_8], 1)
    conv2d_9 = torch.ops.aten.conv2d.default(cat, p_inception3b_branch1x1_weight, p_inception3b_branch1x1_bias)
    conv2d_10 = torch.ops.aten.conv2d.default(cat, p_inception3b_branch3x3_0_weight, p_inception3b_branch3x3_0_bias)
    conv2d_11 = torch.ops.aten.conv2d.default(conv2d_10, p_inception3b_branch3x3_1_weight, p_inception3b_branch3x3_1_bias, [1, 1], [1, 1])
    conv2d_12 = torch.ops.aten.conv2d.default(cat, p_inception3b_branch5x5_0_weight, p_inception3b_branch5x5_0_bias)
    conv2d_13 = torch.ops.aten.conv2d.default(conv2d_12, p_inception3b_branch5x5_1_weight, p_inception3b_branch5x5_1_bias, [1, 1], [2, 2])
    max_pool2d_3 = torch.ops.aten.max_pool2d.default(cat, [3, 3], [1, 1], [1, 1])
    conv2d_14 = torch.ops.aten.conv2d.default(max_pool2d_3, p_inception3b_branch_pool_1_weight, p_inception3b_branch_pool_1_bias)
    cat_1 = torch.ops.aten.cat.default([conv2d_9, conv2d_11, conv2d_13, conv2d_14], 1)
    max_pool2d_4 = torch.ops.aten.max_pool2d.default(cat_1, [3, 3], [2, 2], [1, 1])
    conv2d_15 = torch.ops.aten.conv2d.default(max_pool2d_4, p_inception4a_branch1x1_weight, p_inception4a_branch1x1_bias)
    conv2d_16 = torch.ops.aten.conv2d.default(max_pool2d_4, p_inception4a_branch3x3_0_weight, p_inception4a_branch3x3_0_bias)
    conv2d_17 = torch.ops.aten.conv2d.default(conv2d_16, p_inception4a_branch3x3_1_weight, p_inception4a_branch3x3_1_bias, [1, 1], [1, 1])
    conv2d_18 = torch.ops.aten.conv2d.default(max_pool2d_4, p_inception4a_branch5x5_0_weight, p_inception4a_branch5x5_0_bias)
    conv2d_19 = torch.ops.aten.conv2d.default(conv2d_18, p_inception4a_branch5x5_1_weight, p_inception4a_branch5x5_1_bias, [1, 1], [2, 2])
    max_pool2d_5 = torch.ops.aten.max_pool2d.default(max_pool2d_4, [3, 3], [1, 1], [1, 1])
    conv2d_20 = torch.ops.aten.conv2d.default(max_pool2d_5, p_inception4a_branch_pool_1_weight, p_inception4a_branch_pool_1_bias)
    cat_2 = torch.ops.aten.cat.default([conv2d_15, conv2d_17, conv2d_19, conv2d_20], 1)
    conv2d_21 = torch.ops.aten.conv2d.default(cat_2, p_inception4b_branch1x1_weight, p_inception4b_branch1x1_bias)
    conv2d_22 = torch.ops.aten.conv2d.default(cat_2, p_inception4b_branch3x3_0_weight, p_inception4b_branch3x3_0_bias)
    conv2d_23 = torch.ops.aten.conv2d.default(conv2d_22, p_inception4b_branch3x3_1_weight, p_inception4b_branch3x3_1_bias, [1, 1], [1, 1])
    conv2d_24 = torch.ops.aten.conv2d.default(cat_2, p_inception4b_branch5x5_0_weight, p_inception4b_branch5x5_0_bias)
    conv2d_25 = torch.ops.aten.conv2d.default(conv2d_24, p_inception4b_branch5x5_1_weight, p_inception4b_branch5x5_1_bias, [1, 1], [2, 2])
    max_pool2d_6 = torch.ops.aten.max_pool2d.default(cat_2, [3, 3], [1, 1], [1, 1])
    conv2d_26 = torch.ops.aten.conv2d.default(max_pool2d_6, p_inception4b_branch_pool_1_weight, p_inception4b_branch_pool_1_bias)
    cat_3 = torch.ops.aten.cat.default([conv2d_21, conv2d_23, conv2d_25, conv2d_26], 1)
    conv2d_27 = torch.ops.aten.conv2d.default(cat_3, p_inception4c_branch1x1_weight, p_inception4c_branch1x1_bias)
    conv2d_28 = torch.ops.aten.conv2d.default(cat_3, p_inception4c_branch3x3_0_weight, p_inception4c_branch3x3_0_bias)
    conv2d_29 = torch.ops.aten.conv2d.default(conv2d_28, p_inception4c_branch3x3_1_weight, p_inception4c_branch3x3_1_bias, [1, 1], [1, 1])
    conv2d_30 = torch.ops.aten.conv2d.default(cat_3, p_inception4c_branch5x5_0_weight, p_inception4c_branch5x5_0_bias)
    conv2d_31 = torch.ops.aten.conv2d.default(conv2d_30, p_inception4c_branch5x5_1_weight, p_inception4c_branch5x5_1_bias, [1, 1], [2, 2])
    max_pool2d_7 = torch.ops.aten.max_pool2d.default(cat_3, [3, 3], [1, 1], [1, 1])
    conv2d_32 = torch.ops.aten.conv2d.default(max_pool2d_7, p_inception4c_branch_pool_1_weight, p_inception4c_branch_pool_1_bias)
    cat_4 = torch.ops.aten.cat.default([conv2d_27, conv2d_29, conv2d_31, conv2d_32], 1)
    conv2d_33 = torch.ops.aten.conv2d.default(cat_4, p_inception4d_branch1x1_weight, p_inception4d_branch1x1_bias)
    conv2d_34 = torch.ops.aten.conv2d.default(cat_4, p_inception4d_branch3x3_0_weight, p_inception4d_branch3x3_0_bias)
    conv2d_35 = torch.ops.aten.conv2d.default(conv2d_34, p_inception4d_branch3x3_1_weight, p_inception4d_branch3x3_1_bias, [1, 1], [1, 1])
    conv2d_36 = torch.ops.aten.conv2d.default(cat_4, p_inception4d_branch5x5_0_weight, p_inception4d_branch5x5_0_bias)
    conv2d_37 = torch.ops.aten.conv2d.default(conv2d_36, p_inception4d_branch5x5_1_weight, p_inception4d_branch5x5_1_bias, [1, 1], [2, 2])
    max_pool2d_8 = torch.ops.aten.max_pool2d.default(cat_4, [3, 3], [1, 1], [1, 1])
    conv2d_38 = torch.ops.aten.conv2d.default(max_pool2d_8, p_inception4d_branch_pool_1_weight, p_inception4d_branch_pool_1_bias)
    cat_5 = torch.ops.aten.cat.default([conv2d_33, conv2d_35, conv2d_37, conv2d_38], 1)
    conv2d_39 = torch.ops.aten.conv2d.default(cat_5, p_inception4e_branch1x1_weight, p_inception4e_branch1x1_bias)
    conv2d_40 = torch.ops.aten.conv2d.default(cat_5, p_inception4e_branch3x3_0_weight, p_inception4e_branch3x3_0_bias)
    conv2d_41 = torch.ops.aten.conv2d.default(conv2d_40, p_inception4e_branch3x3_1_weight, p_inception4e_branch3x3_1_bias, [1, 1], [1, 1])
    conv2d_42 = torch.ops.aten.conv2d.default(cat_5, p_inception4e_branch5x5_0_weight, p_inception4e_branch5x5_0_bias)
    conv2d_43 = torch.ops.aten.conv2d.default(conv2d_42, p_inception4e_branch5x5_1_weight, p_inception4e_branch5x5_1_bias, [1, 1], [2, 2])
    max_pool2d_9 = torch.ops.aten.max_pool2d.default(cat_5, [3, 3], [1, 1], [1, 1])
    conv2d_44 = torch.ops.aten.conv2d.default(max_pool2d_9, p_inception4e_branch_pool_1_weight, p_inception4e_branch_pool_1_bias)
    cat_6 = torch.ops.aten.cat.default([conv2d_39, conv2d_41, conv2d_43, conv2d_44], 1)
    max_pool2d_10 = torch.ops.aten.max_pool2d.default(cat_6, [3, 3], [2, 2], [1, 1])
    conv2d_45 = torch.ops.aten.conv2d.default(max_pool2d_10, p_inception5a_branch1x1_weight, p_inception5a_branch1x1_bias)
    conv2d_46 = torch.ops.aten.conv2d.default(max_pool2d_10, p_inception5a_branch3x3_0_weight, p_inception5a_branch3x3_0_bias)
    conv2d_47 = torch.ops.aten.conv2d.default(conv2d_46, p_inception5a_branch3x3_1_weight, p_inception5a_branch3x3_1_bias, [1, 1], [1, 1])
    conv2d_48 = torch.ops.aten.conv2d.default(max_pool2d_10, p_inception5a_branch5x5_0_weight, p_inception5a_branch5x5_0_bias)
    conv2d_49 = torch.ops.aten.conv2d.default(conv2d_48, p_inception5a_branch5x5_1_weight, p_inception5a_branch5x5_1_bias, [1, 1], [2, 2])
    max_pool2d_11 = torch.ops.aten.max_pool2d.default(max_pool2d_10, [3, 3], [1, 1], [1, 1])
    conv2d_50 = torch.ops.aten.conv2d.default(max_pool2d_11, p_inception5a_branch_pool_1_weight, p_inception5a_branch_pool_1_bias)
    cat_7 = torch.ops.aten.cat.default([conv2d_45, conv2d_47, conv2d_49, conv2d_50], 1)
    conv2d_51 = torch.ops.aten.conv2d.default(cat_7, p_inception5b_branch1x1_weight, p_inception5b_branch1x1_bias)
    conv2d_52 = torch.ops.aten.conv2d.default(cat_7, p_inception5b_branch3x3_0_weight, p_inception5b_branch3x3_0_bias)
    conv2d_53 = torch.ops.aten.conv2d.default(conv2d_52, p_inception5b_branch3x3_1_weight, p_inception5b_branch3x3_1_bias, [1, 1], [1, 1])
    conv2d_54 = torch.ops.aten.conv2d.default(cat_7, p_inception5b_branch5x5_0_weight, p_inception5b_branch5x5_0_bias)
    conv2d_55 = torch.ops.aten.conv2d.default(conv2d_54, p_inception5b_branch5x5_1_weight, p_inception5b_branch5x5_1_bias, [1, 1], [2, 2])
    max_pool2d_12 = torch.ops.aten.max_pool2d.default(cat_7, [3, 3], [1, 1], [1, 1])
    conv2d_56 = torch.ops.aten.conv2d.default(max_pool2d_12, p_inception5b_branch_pool_1_weight, p_inception5b_branch_pool_1_bias)
    cat_8 = torch.ops.aten.cat.default([conv2d_51, conv2d_53, conv2d_55, conv2d_56], 1)
    adaptive_avg_pool2d = torch.ops.aten.adaptive_avg_pool2d.default(cat_8, [1, 1])
    flatten = torch.ops.aten.flatten.using_ints(adaptive_avg_pool2d, 1)
    dropout = torch.ops.aten.dropout.default(flatten, 0.0, True)
    linear = torch.ops.aten.linear.default(dropout, p_fc_weight, p_fc_bias)
    return (linear,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class InceptionModule(nn.Module):
        def __init__(self, in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj):
            """
            :param in_channels: Number of input channels
            :param out_1x1: Number of output channels for the 1x1 convolution
            :param reduce_3x3: Number of output channels for the 1x1 reduction before 3x3 convolution
            :param out_3x3: Number of output channels for the 3x3 convolution
            :param reduce_5x5: Number of output channels for the 1x1 reduction before 5x5 convolution
            :param out_5x5: Number of output channels for the 5x5 convolution
            :param pool_proj: Number of output channels for the pooling projection
            """
            super(InceptionModule, self).__init__()
        
            # 1x1 convolution branch
            self.branch1x1 = nn.Conv2d(in_channels, out_1x1, kernel_size=1)
        
            # 3x3 convolution branch
            self.branch3x3 = nn.Sequential(
                nn.Conv2d(in_channels, reduce_3x3, kernel_size=1),
                nn.Conv2d(reduce_3x3, out_3x3, kernel_size=3, padding=1)
            )
        
            # 5x5 convolution branch
            self.branch5x5 = nn.Sequential(
                nn.Conv2d(in_channels, reduce_5x5, kernel_size=1),
                nn.Conv2d(reduce_5x5, out_5x5, kernel_size=5, padding=2)
            )
        
            # Max pooling branch
            self.branch_pool = nn.Sequential(
                nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
                nn.Conv2d(in_channels, pool_proj, kernel_size=1)
            )
    
        def forward(self, x):
            """
            :param x: Input tensor, shape (batch_size, in_channels, height, width)
            :return: Output tensor, shape (batch_size, out_channels, height, width)
            """
            branch1x1 = self.branch1x1(x)
            branch3x3 = self.branch3x3(x)
            branch5x5 = self.branch5x5(x)
            branch_pool = self.branch_pool(x)
        
            outputs = [branch1x1, branch3x3, branch5x5, branch_pool]
            return torch.cat(outputs, 1)

    class Model(nn.Module):
        def __init__(self, num_classes=1000):
            """
            :param num_classes: Number of output classes
            """
            super(Model, self).__init__()
        
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
            self.maxpool1 = nn.MaxPool2d(3, stride=2, padding=1)
            self.conv2 = nn.Conv2d(64, 64, kernel_size=1)
            self.conv3 = nn.Conv2d(64, 192, kernel_size=3, padding=1)
            self.maxpool2 = nn.MaxPool2d(3, stride=2, padding=1)
        
            self.inception3a = InceptionModule(192, 64, 96, 128, 16, 32, 32)
            self.inception3b = InceptionModule(256, 128, 128, 192, 32, 96, 64)
            self.maxpool3 = nn.MaxPool2d(3, stride=2, padding=1)
        
            self.inception4a = InceptionModule(480, 192, 96, 208, 16, 48, 64)
            self.inception4b = InceptionModule(512, 160, 112, 224, 24, 64, 64)
            self.inception4c = InceptionModule(512, 128, 128, 256, 24, 64, 64)
            self.inception4d = InceptionModule(512, 112, 144, 288, 32, 64, 64)
            self.inception4e = InceptionModule(528, 256, 160, 320, 32, 128, 128)
            self.maxpool4 = nn.MaxPool2d(3, stride=2, padding=1)
        
            self.inception5a = InceptionModule(832, 256, 160, 320, 32, 128, 128)
            self.inception5b = InceptionModule(832, 384, 192, 384, 48, 128, 128)
        
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.dropout = nn.Dropout(0.0)
            self.fc = nn.Linear(1024, num_classes)
    
        def forward(self, x):
            """
            :param x: Input tensor, shape (batch_size, 3, height, width)
            :return: Output tensor, shape (batch_size, num_classes)
            """
            x = self.maxpool1(F.relu(self.conv1(x)))
            x = F.relu(self.conv2(x))
            x = self.maxpool2(F.relu(self.conv3(x)))
        
            x = self.inception3a(x)
            x = self.inception3b(x)
            x = self.maxpool3(x)
        
            x = self.inception4a(x)
            x = self.inception4b(x)
            x = self.inception4c(x)
            x = self.inception4d(x)
            x = self.inception4e(x)
            x = self.maxpool4(x)
        
            x = self.inception5a(x)
            x = self.inception5b(x)
        
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.dropout(x)
            x = self.fc(x)
        
            return x

    # Test code
    batch_size = 10
    input_channels = 3
    height = 224
    width = 224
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