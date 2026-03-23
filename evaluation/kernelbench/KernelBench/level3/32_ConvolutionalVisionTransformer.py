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
    _param_map = {'p_cls_token': 'cls_token', 'p_conv1_weight': 'conv1.weight', 'p_conv1_bias': 'conv1.bias', 'p_linear_proj_weight': 'linear_proj.weight', 'p_linear_proj_bias': 'linear_proj.bias', 'p_transformer_layers_0_self_attn_in_proj_weight': 'transformer_layers.0.self_attn.in_proj_weight', 'p_transformer_layers_0_self_attn_in_proj_bias': 'transformer_layers.0.self_attn.in_proj_bias', 'p_transformer_layers_0_self_attn_out_proj_weight': 'transformer_layers.0.self_attn.out_proj.weight', 'p_transformer_layers_0_self_attn_out_proj_bias': 'transformer_layers.0.self_attn.out_proj.bias', 'p_transformer_layers_0_linear1_weight': 'transformer_layers.0.linear1.weight', 'p_transformer_layers_0_linear1_bias': 'transformer_layers.0.linear1.bias', 'p_transformer_layers_0_linear2_weight': 'transformer_layers.0.linear2.weight', 'p_transformer_layers_0_linear2_bias': 'transformer_layers.0.linear2.bias', 'p_transformer_layers_0_norm1_weight': 'transformer_layers.0.norm1.weight', 'p_transformer_layers_0_norm1_bias': 'transformer_layers.0.norm1.bias', 'p_transformer_layers_0_norm2_weight': 'transformer_layers.0.norm2.weight', 'p_transformer_layers_0_norm2_bias': 'transformer_layers.0.norm2.bias', 'p_transformer_layers_1_self_attn_in_proj_weight': 'transformer_layers.1.self_attn.in_proj_weight', 'p_transformer_layers_1_self_attn_in_proj_bias': 'transformer_layers.1.self_attn.in_proj_bias', 'p_transformer_layers_1_self_attn_out_proj_weight': 'transformer_layers.1.self_attn.out_proj.weight', 'p_transformer_layers_1_self_attn_out_proj_bias': 'transformer_layers.1.self_attn.out_proj.bias', 'p_transformer_layers_1_linear1_weight': 'transformer_layers.1.linear1.weight', 'p_transformer_layers_1_linear1_bias': 'transformer_layers.1.linear1.bias', 'p_transformer_layers_1_linear2_weight': 'transformer_layers.1.linear2.weight', 'p_transformer_layers_1_linear2_bias': 'transformer_layers.1.linear2.bias', 'p_transformer_layers_1_norm1_weight': 'transformer_layers.1.norm1.weight', 'p_transformer_layers_1_norm1_bias': 'transformer_layers.1.norm1.bias', 'p_transformer_layers_1_norm2_weight': 'transformer_layers.1.norm2.weight', 'p_transformer_layers_1_norm2_bias': 'transformer_layers.1.norm2.bias', 'p_transformer_layers_2_self_attn_in_proj_weight': 'transformer_layers.2.self_attn.in_proj_weight', 'p_transformer_layers_2_self_attn_in_proj_bias': 'transformer_layers.2.self_attn.in_proj_bias', 'p_transformer_layers_2_self_attn_out_proj_weight': 'transformer_layers.2.self_attn.out_proj.weight', 'p_transformer_layers_2_self_attn_out_proj_bias': 'transformer_layers.2.self_attn.out_proj.bias', 'p_transformer_layers_2_linear1_weight': 'transformer_layers.2.linear1.weight', 'p_transformer_layers_2_linear1_bias': 'transformer_layers.2.linear1.bias', 'p_transformer_layers_2_linear2_weight': 'transformer_layers.2.linear2.weight', 'p_transformer_layers_2_linear2_bias': 'transformer_layers.2.linear2.bias', 'p_transformer_layers_2_norm1_weight': 'transformer_layers.2.norm1.weight', 'p_transformer_layers_2_norm1_bias': 'transformer_layers.2.norm1.bias', 'p_transformer_layers_2_norm2_weight': 'transformer_layers.2.norm2.weight', 'p_transformer_layers_2_norm2_bias': 'transformer_layers.2.norm2.bias', 'p_transformer_layers_3_self_attn_in_proj_weight': 'transformer_layers.3.self_attn.in_proj_weight', 'p_transformer_layers_3_self_attn_in_proj_bias': 'transformer_layers.3.self_attn.in_proj_bias', 'p_transformer_layers_3_self_attn_out_proj_weight': 'transformer_layers.3.self_attn.out_proj.weight', 'p_transformer_layers_3_self_attn_out_proj_bias': 'transformer_layers.3.self_attn.out_proj.bias', 'p_transformer_layers_3_linear1_weight': 'transformer_layers.3.linear1.weight', 'p_transformer_layers_3_linear1_bias': 'transformer_layers.3.linear1.bias', 'p_transformer_layers_3_linear2_weight': 'transformer_layers.3.linear2.weight', 'p_transformer_layers_3_linear2_bias': 'transformer_layers.3.linear2.bias', 'p_transformer_layers_3_norm1_weight': 'transformer_layers.3.norm1.weight', 'p_transformer_layers_3_norm1_bias': 'transformer_layers.3.norm1.bias', 'p_transformer_layers_3_norm2_weight': 'transformer_layers.3.norm2.weight', 'p_transformer_layers_3_norm2_bias': 'transformer_layers.3.norm2.bias', 'p_transformer_layers_4_self_attn_in_proj_weight': 'transformer_layers.4.self_attn.in_proj_weight', 'p_transformer_layers_4_self_attn_in_proj_bias': 'transformer_layers.4.self_attn.in_proj_bias', 'p_transformer_layers_4_self_attn_out_proj_weight': 'transformer_layers.4.self_attn.out_proj.weight', 'p_transformer_layers_4_self_attn_out_proj_bias': 'transformer_layers.4.self_attn.out_proj.bias', 'p_transformer_layers_4_linear1_weight': 'transformer_layers.4.linear1.weight', 'p_transformer_layers_4_linear1_bias': 'transformer_layers.4.linear1.bias', 'p_transformer_layers_4_linear2_weight': 'transformer_layers.4.linear2.weight', 'p_transformer_layers_4_linear2_bias': 'transformer_layers.4.linear2.bias', 'p_transformer_layers_4_norm1_weight': 'transformer_layers.4.norm1.weight', 'p_transformer_layers_4_norm1_bias': 'transformer_layers.4.norm1.bias', 'p_transformer_layers_4_norm2_weight': 'transformer_layers.4.norm2.weight', 'p_transformer_layers_4_norm2_bias': 'transformer_layers.4.norm2.bias', 'p_transformer_layers_5_self_attn_in_proj_weight': 'transformer_layers.5.self_attn.in_proj_weight', 'p_transformer_layers_5_self_attn_in_proj_bias': 'transformer_layers.5.self_attn.in_proj_bias', 'p_transformer_layers_5_self_attn_out_proj_weight': 'transformer_layers.5.self_attn.out_proj.weight', 'p_transformer_layers_5_self_attn_out_proj_bias': 'transformer_layers.5.self_attn.out_proj.bias', 'p_transformer_layers_5_linear1_weight': 'transformer_layers.5.linear1.weight', 'p_transformer_layers_5_linear1_bias': 'transformer_layers.5.linear1.bias', 'p_transformer_layers_5_linear2_weight': 'transformer_layers.5.linear2.weight', 'p_transformer_layers_5_linear2_bias': 'transformer_layers.5.linear2.bias', 'p_transformer_layers_5_norm1_weight': 'transformer_layers.5.norm1.weight', 'p_transformer_layers_5_norm1_bias': 'transformer_layers.5.norm1.bias', 'p_transformer_layers_5_norm2_weight': 'transformer_layers.5.norm2.weight', 'p_transformer_layers_5_norm2_bias': 'transformer_layers.5.norm2.bias', 'p_fc_out_weight': 'fc_out.weight', 'p_fc_out_bias': 'fc_out.bias'}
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
        'p_cls_token'
        'p_conv1_weight'
        'p_conv1_bias'
        'p_linear_proj_weight'
        'p_linear_proj_bias'
        'p_transformer_layers_0_self_attn_in_proj_weight'
        'p_transformer_layers_0_self_attn_in_proj_bias'
        'p_transformer_layers_0_self_attn_out_proj_weight'
        'p_transformer_layers_0_self_attn_out_proj_bias'
        'p_transformer_layers_0_linear1_weight'
        'p_transformer_layers_0_linear1_bias'
        'p_transformer_layers_0_linear2_weight'
        'p_transformer_layers_0_linear2_bias'
        'p_transformer_layers_0_norm1_weight'
        'p_transformer_layers_0_norm1_bias'
        'p_transformer_layers_0_norm2_weight'
        'p_transformer_layers_0_norm2_bias'
        'p_transformer_layers_1_self_attn_in_proj_weight'
        'p_transformer_layers_1_self_attn_in_proj_bias'
        'p_transformer_layers_1_self_attn_out_proj_weight'
        'p_transformer_layers_1_self_attn_out_proj_bias'
        'p_transformer_layers_1_linear1_weight'
        'p_transformer_layers_1_linear1_bias'
        'p_transformer_layers_1_linear2_weight'
        'p_transformer_layers_1_linear2_bias'
        'p_transformer_layers_1_norm1_weight'
        'p_transformer_layers_1_norm1_bias'
        'p_transformer_layers_1_norm2_weight'
        'p_transformer_layers_1_norm2_bias'
        'p_transformer_layers_2_self_attn_in_proj_weight'
        'p_transformer_layers_2_self_attn_in_proj_bias'
        'p_transformer_layers_2_self_attn_out_proj_weight'
        'p_transformer_layers_2_self_attn_out_proj_bias'
        'p_transformer_layers_2_linear1_weight'
        'p_transformer_layers_2_linear1_bias'
        'p_transformer_layers_2_linear2_weight'
        'p_transformer_layers_2_linear2_bias'
        'p_transformer_layers_2_norm1_weight'
        'p_transformer_layers_2_norm1_bias'
        'p_transformer_layers_2_norm2_weight'
        'p_transformer_layers_2_norm2_bias'
        'p_transformer_layers_3_self_attn_in_proj_weight'
        'p_transformer_layers_3_self_attn_in_proj_bias'
        'p_transformer_layers_3_self_attn_out_proj_weight'
        'p_transformer_layers_3_self_attn_out_proj_bias'
        'p_transformer_layers_3_linear1_weight'
        'p_transformer_layers_3_linear1_bias'
        'p_transformer_layers_3_linear2_weight'
        'p_transformer_layers_3_linear2_bias'
        'p_transformer_layers_3_norm1_weight'
        'p_transformer_layers_3_norm1_bias'
        'p_transformer_layers_3_norm2_weight'
        'p_transformer_layers_3_norm2_bias'
        'p_transformer_layers_4_self_attn_in_proj_weight'
        'p_transformer_layers_4_self_attn_in_proj_bias'
        'p_transformer_layers_4_self_attn_out_proj_weight'
        'p_transformer_layers_4_self_attn_out_proj_bias'
        'p_transformer_layers_4_linear1_weight'
        'p_transformer_layers_4_linear1_bias'
        'p_transformer_layers_4_linear2_weight'
        'p_transformer_layers_4_linear2_bias'
        'p_transformer_layers_4_norm1_weight'
        'p_transformer_layers_4_norm1_bias'
        'p_transformer_layers_4_norm2_weight'
        'p_transformer_layers_4_norm2_bias'
        'p_transformer_layers_5_self_attn_in_proj_weight'
        'p_transformer_layers_5_self_attn_in_proj_bias'
        'p_transformer_layers_5_self_attn_out_proj_weight'
        'p_transformer_layers_5_self_attn_out_proj_bias'
        'p_transformer_layers_5_linear1_weight'
        'p_transformer_layers_5_linear1_bias'
        'p_transformer_layers_5_linear2_weight'
        'p_transformer_layers_5_linear2_bias'
        'p_transformer_layers_5_norm1_weight'
        'p_transformer_layers_5_norm1_bias'
        'p_transformer_layers_5_norm2_weight'
        'p_transformer_layers_5_norm2_bias'
        'p_fc_out_weight'
        'p_fc_out_bias'
        'x'
    """
    p_cls_token = ph['p_cls_token']
    p_conv1_weight = ph['p_conv1_weight']
    p_conv1_bias = ph['p_conv1_bias']
    p_linear_proj_weight = ph['p_linear_proj_weight']
    p_linear_proj_bias = ph['p_linear_proj_bias']
    p_transformer_layers_0_self_attn_in_proj_weight = ph['p_transformer_layers_0_self_attn_in_proj_weight']
    p_transformer_layers_0_self_attn_in_proj_bias = ph['p_transformer_layers_0_self_attn_in_proj_bias']
    p_transformer_layers_0_self_attn_out_proj_weight = ph['p_transformer_layers_0_self_attn_out_proj_weight']
    p_transformer_layers_0_self_attn_out_proj_bias = ph['p_transformer_layers_0_self_attn_out_proj_bias']
    p_transformer_layers_0_linear1_weight = ph['p_transformer_layers_0_linear1_weight']
    p_transformer_layers_0_linear1_bias = ph['p_transformer_layers_0_linear1_bias']
    p_transformer_layers_0_linear2_weight = ph['p_transformer_layers_0_linear2_weight']
    p_transformer_layers_0_linear2_bias = ph['p_transformer_layers_0_linear2_bias']
    p_transformer_layers_0_norm1_weight = ph['p_transformer_layers_0_norm1_weight']
    p_transformer_layers_0_norm1_bias = ph['p_transformer_layers_0_norm1_bias']
    p_transformer_layers_0_norm2_weight = ph['p_transformer_layers_0_norm2_weight']
    p_transformer_layers_0_norm2_bias = ph['p_transformer_layers_0_norm2_bias']
    p_transformer_layers_1_self_attn_in_proj_weight = ph['p_transformer_layers_1_self_attn_in_proj_weight']
    p_transformer_layers_1_self_attn_in_proj_bias = ph['p_transformer_layers_1_self_attn_in_proj_bias']
    p_transformer_layers_1_self_attn_out_proj_weight = ph['p_transformer_layers_1_self_attn_out_proj_weight']
    p_transformer_layers_1_self_attn_out_proj_bias = ph['p_transformer_layers_1_self_attn_out_proj_bias']
    p_transformer_layers_1_linear1_weight = ph['p_transformer_layers_1_linear1_weight']
    p_transformer_layers_1_linear1_bias = ph['p_transformer_layers_1_linear1_bias']
    p_transformer_layers_1_linear2_weight = ph['p_transformer_layers_1_linear2_weight']
    p_transformer_layers_1_linear2_bias = ph['p_transformer_layers_1_linear2_bias']
    p_transformer_layers_1_norm1_weight = ph['p_transformer_layers_1_norm1_weight']
    p_transformer_layers_1_norm1_bias = ph['p_transformer_layers_1_norm1_bias']
    p_transformer_layers_1_norm2_weight = ph['p_transformer_layers_1_norm2_weight']
    p_transformer_layers_1_norm2_bias = ph['p_transformer_layers_1_norm2_bias']
    p_transformer_layers_2_self_attn_in_proj_weight = ph['p_transformer_layers_2_self_attn_in_proj_weight']
    p_transformer_layers_2_self_attn_in_proj_bias = ph['p_transformer_layers_2_self_attn_in_proj_bias']
    p_transformer_layers_2_self_attn_out_proj_weight = ph['p_transformer_layers_2_self_attn_out_proj_weight']
    p_transformer_layers_2_self_attn_out_proj_bias = ph['p_transformer_layers_2_self_attn_out_proj_bias']
    p_transformer_layers_2_linear1_weight = ph['p_transformer_layers_2_linear1_weight']
    p_transformer_layers_2_linear1_bias = ph['p_transformer_layers_2_linear1_bias']
    p_transformer_layers_2_linear2_weight = ph['p_transformer_layers_2_linear2_weight']
    p_transformer_layers_2_linear2_bias = ph['p_transformer_layers_2_linear2_bias']
    p_transformer_layers_2_norm1_weight = ph['p_transformer_layers_2_norm1_weight']
    p_transformer_layers_2_norm1_bias = ph['p_transformer_layers_2_norm1_bias']
    p_transformer_layers_2_norm2_weight = ph['p_transformer_layers_2_norm2_weight']
    p_transformer_layers_2_norm2_bias = ph['p_transformer_layers_2_norm2_bias']
    p_transformer_layers_3_self_attn_in_proj_weight = ph['p_transformer_layers_3_self_attn_in_proj_weight']
    p_transformer_layers_3_self_attn_in_proj_bias = ph['p_transformer_layers_3_self_attn_in_proj_bias']
    p_transformer_layers_3_self_attn_out_proj_weight = ph['p_transformer_layers_3_self_attn_out_proj_weight']
    p_transformer_layers_3_self_attn_out_proj_bias = ph['p_transformer_layers_3_self_attn_out_proj_bias']
    p_transformer_layers_3_linear1_weight = ph['p_transformer_layers_3_linear1_weight']
    p_transformer_layers_3_linear1_bias = ph['p_transformer_layers_3_linear1_bias']
    p_transformer_layers_3_linear2_weight = ph['p_transformer_layers_3_linear2_weight']
    p_transformer_layers_3_linear2_bias = ph['p_transformer_layers_3_linear2_bias']
    p_transformer_layers_3_norm1_weight = ph['p_transformer_layers_3_norm1_weight']
    p_transformer_layers_3_norm1_bias = ph['p_transformer_layers_3_norm1_bias']
    p_transformer_layers_3_norm2_weight = ph['p_transformer_layers_3_norm2_weight']
    p_transformer_layers_3_norm2_bias = ph['p_transformer_layers_3_norm2_bias']
    p_transformer_layers_4_self_attn_in_proj_weight = ph['p_transformer_layers_4_self_attn_in_proj_weight']
    p_transformer_layers_4_self_attn_in_proj_bias = ph['p_transformer_layers_4_self_attn_in_proj_bias']
    p_transformer_layers_4_self_attn_out_proj_weight = ph['p_transformer_layers_4_self_attn_out_proj_weight']
    p_transformer_layers_4_self_attn_out_proj_bias = ph['p_transformer_layers_4_self_attn_out_proj_bias']
    p_transformer_layers_4_linear1_weight = ph['p_transformer_layers_4_linear1_weight']
    p_transformer_layers_4_linear1_bias = ph['p_transformer_layers_4_linear1_bias']
    p_transformer_layers_4_linear2_weight = ph['p_transformer_layers_4_linear2_weight']
    p_transformer_layers_4_linear2_bias = ph['p_transformer_layers_4_linear2_bias']
    p_transformer_layers_4_norm1_weight = ph['p_transformer_layers_4_norm1_weight']
    p_transformer_layers_4_norm1_bias = ph['p_transformer_layers_4_norm1_bias']
    p_transformer_layers_4_norm2_weight = ph['p_transformer_layers_4_norm2_weight']
    p_transformer_layers_4_norm2_bias = ph['p_transformer_layers_4_norm2_bias']
    p_transformer_layers_5_self_attn_in_proj_weight = ph['p_transformer_layers_5_self_attn_in_proj_weight']
    p_transformer_layers_5_self_attn_in_proj_bias = ph['p_transformer_layers_5_self_attn_in_proj_bias']
    p_transformer_layers_5_self_attn_out_proj_weight = ph['p_transformer_layers_5_self_attn_out_proj_weight']
    p_transformer_layers_5_self_attn_out_proj_bias = ph['p_transformer_layers_5_self_attn_out_proj_bias']
    p_transformer_layers_5_linear1_weight = ph['p_transformer_layers_5_linear1_weight']
    p_transformer_layers_5_linear1_bias = ph['p_transformer_layers_5_linear1_bias']
    p_transformer_layers_5_linear2_weight = ph['p_transformer_layers_5_linear2_weight']
    p_transformer_layers_5_linear2_bias = ph['p_transformer_layers_5_linear2_bias']
    p_transformer_layers_5_norm1_weight = ph['p_transformer_layers_5_norm1_weight']
    p_transformer_layers_5_norm1_bias = ph['p_transformer_layers_5_norm1_bias']
    p_transformer_layers_5_norm2_weight = ph['p_transformer_layers_5_norm2_weight']
    p_transformer_layers_5_norm2_bias = ph['p_transformer_layers_5_norm2_bias']
    p_fc_out_weight = ph['p_fc_out_weight']
    p_fc_out_bias = ph['p_fc_out_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv1_weight, p_conv1_bias, [4, 4])
    flatten = torch.ops.aten.flatten.using_ints(conv2d, 1)
    linear = torch.ops.aten.linear.default(flatten, p_linear_proj_weight, p_linear_proj_bias)
    expand = torch.ops.aten.expand.default(p_cls_token, [10, -1, -1])
    unsqueeze = torch.ops.aten.unsqueeze.default(linear, 1)
    cat = torch.ops.aten.cat.default([expand, unsqueeze], 1)
    transpose = torch.ops.aten.transpose.int(cat, 1, 0)
    linear_1 = torch.ops.aten.linear.default(transpose, p_transformer_layers_0_self_attn_in_proj_weight, p_transformer_layers_0_self_attn_in_proj_bias)
    unflatten = torch.ops.aten.unflatten.int(linear_1, -1, [3, 128])
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(unflatten, 0)
    transpose_1 = torch.ops.aten.transpose.int(unsqueeze_1, 0, -2)
    squeeze = torch.ops.aten.squeeze.dim(transpose_1, -2)
    contiguous = torch.ops.aten.contiguous.default(squeeze)
    select = torch.ops.aten.select.int(contiguous, 0, 0)
    select_1 = torch.ops.aten.select.int(contiguous, 0, 1)
    select_2 = torch.ops.aten.select.int(contiguous, 0, 2)
    view = torch.ops.aten.view.default(select, [2, 40, 32])
    transpose_2 = torch.ops.aten.transpose.int(view, 0, 1)
    view_1 = torch.ops.aten.view.default(select_1, [2, 40, 32])
    transpose_3 = torch.ops.aten.transpose.int(view_1, 0, 1)
    view_2 = torch.ops.aten.view.default(select_2, [2, 40, 32])
    transpose_4 = torch.ops.aten.transpose.int(view_2, 0, 1)
    view_3 = torch.ops.aten.view.default(transpose_2, [10, 4, 2, 32])
    view_4 = torch.ops.aten.view.default(transpose_3, [10, 4, 2, 32])
    view_5 = torch.ops.aten.view.default(transpose_4, [10, 4, 2, 32])
    scaled_dot_product_attention = torch.ops.aten.scaled_dot_product_attention.default(view_3, view_4, view_5)
    permute = torch.ops.aten.permute.default(scaled_dot_product_attention, [2, 0, 1, 3])
    contiguous_1 = torch.ops.aten.contiguous.default(permute)
    view_6 = torch.ops.aten.view.default(contiguous_1, [20, 128])
    linear_2 = torch.ops.aten.linear.default(view_6, p_transformer_layers_0_self_attn_out_proj_weight, p_transformer_layers_0_self_attn_out_proj_bias)
    view_7 = torch.ops.aten.view.default(linear_2, [2, 10, 128])
    transpose_5 = torch.ops.aten.transpose.int(view_7, 1, 0)
    dropout = torch.ops.aten.dropout.default(transpose_5, 0.0, True)
    add = torch.ops.aten.add.Tensor(cat, dropout)
    layer_norm = torch.ops.aten.layer_norm.default(add, [128], p_transformer_layers_0_norm1_weight, p_transformer_layers_0_norm1_bias)
    linear_3 = torch.ops.aten.linear.default(layer_norm, p_transformer_layers_0_linear1_weight, p_transformer_layers_0_linear1_bias)
    relu = torch.ops.aten.relu.default(linear_3)
    dropout_1 = torch.ops.aten.dropout.default(relu, 0.0, True)
    linear_4 = torch.ops.aten.linear.default(dropout_1, p_transformer_layers_0_linear2_weight, p_transformer_layers_0_linear2_bias)
    dropout_2 = torch.ops.aten.dropout.default(linear_4, 0.0, True)
    add_1 = torch.ops.aten.add.Tensor(layer_norm, dropout_2)
    layer_norm_1 = torch.ops.aten.layer_norm.default(add_1, [128], p_transformer_layers_0_norm2_weight, p_transformer_layers_0_norm2_bias)
    transpose_6 = torch.ops.aten.transpose.int(layer_norm_1, 1, 0)
    linear_5 = torch.ops.aten.linear.default(transpose_6, p_transformer_layers_1_self_attn_in_proj_weight, p_transformer_layers_1_self_attn_in_proj_bias)
    unflatten_1 = torch.ops.aten.unflatten.int(linear_5, -1, [3, 128])
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(unflatten_1, 0)
    transpose_7 = torch.ops.aten.transpose.int(unsqueeze_2, 0, -2)
    squeeze_1 = torch.ops.aten.squeeze.dim(transpose_7, -2)
    contiguous_2 = torch.ops.aten.contiguous.default(squeeze_1)
    select_3 = torch.ops.aten.select.int(contiguous_2, 0, 0)
    select_4 = torch.ops.aten.select.int(contiguous_2, 0, 1)
    select_5 = torch.ops.aten.select.int(contiguous_2, 0, 2)
    view_8 = torch.ops.aten.view.default(select_3, [2, 40, 32])
    transpose_8 = torch.ops.aten.transpose.int(view_8, 0, 1)
    view_9 = torch.ops.aten.view.default(select_4, [2, 40, 32])
    transpose_9 = torch.ops.aten.transpose.int(view_9, 0, 1)
    view_10 = torch.ops.aten.view.default(select_5, [2, 40, 32])
    transpose_10 = torch.ops.aten.transpose.int(view_10, 0, 1)
    view_11 = torch.ops.aten.view.default(transpose_8, [10, 4, 2, 32])
    view_12 = torch.ops.aten.view.default(transpose_9, [10, 4, 2, 32])
    view_13 = torch.ops.aten.view.default(transpose_10, [10, 4, 2, 32])
    scaled_dot_product_attention_1 = torch.ops.aten.scaled_dot_product_attention.default(view_11, view_12, view_13)
    permute_1 = torch.ops.aten.permute.default(scaled_dot_product_attention_1, [2, 0, 1, 3])
    contiguous_3 = torch.ops.aten.contiguous.default(permute_1)
    view_14 = torch.ops.aten.view.default(contiguous_3, [20, 128])
    linear_6 = torch.ops.aten.linear.default(view_14, p_transformer_layers_1_self_attn_out_proj_weight, p_transformer_layers_1_self_attn_out_proj_bias)
    view_15 = torch.ops.aten.view.default(linear_6, [2, 10, 128])
    transpose_11 = torch.ops.aten.transpose.int(view_15, 1, 0)
    dropout_3 = torch.ops.aten.dropout.default(transpose_11, 0.0, True)
    add_2 = torch.ops.aten.add.Tensor(layer_norm_1, dropout_3)
    layer_norm_2 = torch.ops.aten.layer_norm.default(add_2, [128], p_transformer_layers_1_norm1_weight, p_transformer_layers_1_norm1_bias)
    linear_7 = torch.ops.aten.linear.default(layer_norm_2, p_transformer_layers_1_linear1_weight, p_transformer_layers_1_linear1_bias)
    relu_1 = torch.ops.aten.relu.default(linear_7)
    dropout_4 = torch.ops.aten.dropout.default(relu_1, 0.0, True)
    linear_8 = torch.ops.aten.linear.default(dropout_4, p_transformer_layers_1_linear2_weight, p_transformer_layers_1_linear2_bias)
    dropout_5 = torch.ops.aten.dropout.default(linear_8, 0.0, True)
    add_3 = torch.ops.aten.add.Tensor(layer_norm_2, dropout_5)
    layer_norm_3 = torch.ops.aten.layer_norm.default(add_3, [128], p_transformer_layers_1_norm2_weight, p_transformer_layers_1_norm2_bias)
    transpose_12 = torch.ops.aten.transpose.int(layer_norm_3, 1, 0)
    linear_9 = torch.ops.aten.linear.default(transpose_12, p_transformer_layers_2_self_attn_in_proj_weight, p_transformer_layers_2_self_attn_in_proj_bias)
    unflatten_2 = torch.ops.aten.unflatten.int(linear_9, -1, [3, 128])
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(unflatten_2, 0)
    transpose_13 = torch.ops.aten.transpose.int(unsqueeze_3, 0, -2)
    squeeze_2 = torch.ops.aten.squeeze.dim(transpose_13, -2)
    contiguous_4 = torch.ops.aten.contiguous.default(squeeze_2)
    select_6 = torch.ops.aten.select.int(contiguous_4, 0, 0)
    select_7 = torch.ops.aten.select.int(contiguous_4, 0, 1)
    select_8 = torch.ops.aten.select.int(contiguous_4, 0, 2)
    view_16 = torch.ops.aten.view.default(select_6, [2, 40, 32])
    transpose_14 = torch.ops.aten.transpose.int(view_16, 0, 1)
    view_17 = torch.ops.aten.view.default(select_7, [2, 40, 32])
    transpose_15 = torch.ops.aten.transpose.int(view_17, 0, 1)
    view_18 = torch.ops.aten.view.default(select_8, [2, 40, 32])
    transpose_16 = torch.ops.aten.transpose.int(view_18, 0, 1)
    view_19 = torch.ops.aten.view.default(transpose_14, [10, 4, 2, 32])
    view_20 = torch.ops.aten.view.default(transpose_15, [10, 4, 2, 32])
    view_21 = torch.ops.aten.view.default(transpose_16, [10, 4, 2, 32])
    scaled_dot_product_attention_2 = torch.ops.aten.scaled_dot_product_attention.default(view_19, view_20, view_21)
    permute_2 = torch.ops.aten.permute.default(scaled_dot_product_attention_2, [2, 0, 1, 3])
    contiguous_5 = torch.ops.aten.contiguous.default(permute_2)
    view_22 = torch.ops.aten.view.default(contiguous_5, [20, 128])
    linear_10 = torch.ops.aten.linear.default(view_22, p_transformer_layers_2_self_attn_out_proj_weight, p_transformer_layers_2_self_attn_out_proj_bias)
    view_23 = torch.ops.aten.view.default(linear_10, [2, 10, 128])
    transpose_17 = torch.ops.aten.transpose.int(view_23, 1, 0)
    dropout_6 = torch.ops.aten.dropout.default(transpose_17, 0.0, True)
    add_4 = torch.ops.aten.add.Tensor(layer_norm_3, dropout_6)
    layer_norm_4 = torch.ops.aten.layer_norm.default(add_4, [128], p_transformer_layers_2_norm1_weight, p_transformer_layers_2_norm1_bias)
    linear_11 = torch.ops.aten.linear.default(layer_norm_4, p_transformer_layers_2_linear1_weight, p_transformer_layers_2_linear1_bias)
    relu_2 = torch.ops.aten.relu.default(linear_11)
    dropout_7 = torch.ops.aten.dropout.default(relu_2, 0.0, True)
    linear_12 = torch.ops.aten.linear.default(dropout_7, p_transformer_layers_2_linear2_weight, p_transformer_layers_2_linear2_bias)
    dropout_8 = torch.ops.aten.dropout.default(linear_12, 0.0, True)
    add_5 = torch.ops.aten.add.Tensor(layer_norm_4, dropout_8)
    layer_norm_5 = torch.ops.aten.layer_norm.default(add_5, [128], p_transformer_layers_2_norm2_weight, p_transformer_layers_2_norm2_bias)
    transpose_18 = torch.ops.aten.transpose.int(layer_norm_5, 1, 0)
    linear_13 = torch.ops.aten.linear.default(transpose_18, p_transformer_layers_3_self_attn_in_proj_weight, p_transformer_layers_3_self_attn_in_proj_bias)
    unflatten_3 = torch.ops.aten.unflatten.int(linear_13, -1, [3, 128])
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(unflatten_3, 0)
    transpose_19 = torch.ops.aten.transpose.int(unsqueeze_4, 0, -2)
    squeeze_3 = torch.ops.aten.squeeze.dim(transpose_19, -2)
    contiguous_6 = torch.ops.aten.contiguous.default(squeeze_3)
    select_9 = torch.ops.aten.select.int(contiguous_6, 0, 0)
    select_10 = torch.ops.aten.select.int(contiguous_6, 0, 1)
    select_11 = torch.ops.aten.select.int(contiguous_6, 0, 2)
    view_24 = torch.ops.aten.view.default(select_9, [2, 40, 32])
    transpose_20 = torch.ops.aten.transpose.int(view_24, 0, 1)
    view_25 = torch.ops.aten.view.default(select_10, [2, 40, 32])
    transpose_21 = torch.ops.aten.transpose.int(view_25, 0, 1)
    view_26 = torch.ops.aten.view.default(select_11, [2, 40, 32])
    transpose_22 = torch.ops.aten.transpose.int(view_26, 0, 1)
    view_27 = torch.ops.aten.view.default(transpose_20, [10, 4, 2, 32])
    view_28 = torch.ops.aten.view.default(transpose_21, [10, 4, 2, 32])
    view_29 = torch.ops.aten.view.default(transpose_22, [10, 4, 2, 32])
    scaled_dot_product_attention_3 = torch.ops.aten.scaled_dot_product_attention.default(view_27, view_28, view_29)
    permute_3 = torch.ops.aten.permute.default(scaled_dot_product_attention_3, [2, 0, 1, 3])
    contiguous_7 = torch.ops.aten.contiguous.default(permute_3)
    view_30 = torch.ops.aten.view.default(contiguous_7, [20, 128])
    linear_14 = torch.ops.aten.linear.default(view_30, p_transformer_layers_3_self_attn_out_proj_weight, p_transformer_layers_3_self_attn_out_proj_bias)
    view_31 = torch.ops.aten.view.default(linear_14, [2, 10, 128])
    transpose_23 = torch.ops.aten.transpose.int(view_31, 1, 0)
    dropout_9 = torch.ops.aten.dropout.default(transpose_23, 0.0, True)
    add_6 = torch.ops.aten.add.Tensor(layer_norm_5, dropout_9)
    layer_norm_6 = torch.ops.aten.layer_norm.default(add_6, [128], p_transformer_layers_3_norm1_weight, p_transformer_layers_3_norm1_bias)
    linear_15 = torch.ops.aten.linear.default(layer_norm_6, p_transformer_layers_3_linear1_weight, p_transformer_layers_3_linear1_bias)
    relu_3 = torch.ops.aten.relu.default(linear_15)
    dropout_10 = torch.ops.aten.dropout.default(relu_3, 0.0, True)
    linear_16 = torch.ops.aten.linear.default(dropout_10, p_transformer_layers_3_linear2_weight, p_transformer_layers_3_linear2_bias)
    dropout_11 = torch.ops.aten.dropout.default(linear_16, 0.0, True)
    add_7 = torch.ops.aten.add.Tensor(layer_norm_6, dropout_11)
    layer_norm_7 = torch.ops.aten.layer_norm.default(add_7, [128], p_transformer_layers_3_norm2_weight, p_transformer_layers_3_norm2_bias)
    transpose_24 = torch.ops.aten.transpose.int(layer_norm_7, 1, 0)
    linear_17 = torch.ops.aten.linear.default(transpose_24, p_transformer_layers_4_self_attn_in_proj_weight, p_transformer_layers_4_self_attn_in_proj_bias)
    unflatten_4 = torch.ops.aten.unflatten.int(linear_17, -1, [3, 128])
    unsqueeze_5 = torch.ops.aten.unsqueeze.default(unflatten_4, 0)
    transpose_25 = torch.ops.aten.transpose.int(unsqueeze_5, 0, -2)
    squeeze_4 = torch.ops.aten.squeeze.dim(transpose_25, -2)
    contiguous_8 = torch.ops.aten.contiguous.default(squeeze_4)
    select_12 = torch.ops.aten.select.int(contiguous_8, 0, 0)
    select_13 = torch.ops.aten.select.int(contiguous_8, 0, 1)
    select_14 = torch.ops.aten.select.int(contiguous_8, 0, 2)
    view_32 = torch.ops.aten.view.default(select_12, [2, 40, 32])
    transpose_26 = torch.ops.aten.transpose.int(view_32, 0, 1)
    view_33 = torch.ops.aten.view.default(select_13, [2, 40, 32])
    transpose_27 = torch.ops.aten.transpose.int(view_33, 0, 1)
    view_34 = torch.ops.aten.view.default(select_14, [2, 40, 32])
    transpose_28 = torch.ops.aten.transpose.int(view_34, 0, 1)
    view_35 = torch.ops.aten.view.default(transpose_26, [10, 4, 2, 32])
    view_36 = torch.ops.aten.view.default(transpose_27, [10, 4, 2, 32])
    view_37 = torch.ops.aten.view.default(transpose_28, [10, 4, 2, 32])
    scaled_dot_product_attention_4 = torch.ops.aten.scaled_dot_product_attention.default(view_35, view_36, view_37)
    permute_4 = torch.ops.aten.permute.default(scaled_dot_product_attention_4, [2, 0, 1, 3])
    contiguous_9 = torch.ops.aten.contiguous.default(permute_4)
    view_38 = torch.ops.aten.view.default(contiguous_9, [20, 128])
    linear_18 = torch.ops.aten.linear.default(view_38, p_transformer_layers_4_self_attn_out_proj_weight, p_transformer_layers_4_self_attn_out_proj_bias)
    view_39 = torch.ops.aten.view.default(linear_18, [2, 10, 128])
    transpose_29 = torch.ops.aten.transpose.int(view_39, 1, 0)
    dropout_12 = torch.ops.aten.dropout.default(transpose_29, 0.0, True)
    add_8 = torch.ops.aten.add.Tensor(layer_norm_7, dropout_12)
    layer_norm_8 = torch.ops.aten.layer_norm.default(add_8, [128], p_transformer_layers_4_norm1_weight, p_transformer_layers_4_norm1_bias)
    linear_19 = torch.ops.aten.linear.default(layer_norm_8, p_transformer_layers_4_linear1_weight, p_transformer_layers_4_linear1_bias)
    relu_4 = torch.ops.aten.relu.default(linear_19)
    dropout_13 = torch.ops.aten.dropout.default(relu_4, 0.0, True)
    linear_20 = torch.ops.aten.linear.default(dropout_13, p_transformer_layers_4_linear2_weight, p_transformer_layers_4_linear2_bias)
    dropout_14 = torch.ops.aten.dropout.default(linear_20, 0.0, True)
    add_9 = torch.ops.aten.add.Tensor(layer_norm_8, dropout_14)
    layer_norm_9 = torch.ops.aten.layer_norm.default(add_9, [128], p_transformer_layers_4_norm2_weight, p_transformer_layers_4_norm2_bias)
    transpose_30 = torch.ops.aten.transpose.int(layer_norm_9, 1, 0)
    linear_21 = torch.ops.aten.linear.default(transpose_30, p_transformer_layers_5_self_attn_in_proj_weight, p_transformer_layers_5_self_attn_in_proj_bias)
    unflatten_5 = torch.ops.aten.unflatten.int(linear_21, -1, [3, 128])
    unsqueeze_6 = torch.ops.aten.unsqueeze.default(unflatten_5, 0)
    transpose_31 = torch.ops.aten.transpose.int(unsqueeze_6, 0, -2)
    squeeze_5 = torch.ops.aten.squeeze.dim(transpose_31, -2)
    contiguous_10 = torch.ops.aten.contiguous.default(squeeze_5)
    select_15 = torch.ops.aten.select.int(contiguous_10, 0, 0)
    select_16 = torch.ops.aten.select.int(contiguous_10, 0, 1)
    select_17 = torch.ops.aten.select.int(contiguous_10, 0, 2)
    view_40 = torch.ops.aten.view.default(select_15, [2, 40, 32])
    transpose_32 = torch.ops.aten.transpose.int(view_40, 0, 1)
    view_41 = torch.ops.aten.view.default(select_16, [2, 40, 32])
    transpose_33 = torch.ops.aten.transpose.int(view_41, 0, 1)
    view_42 = torch.ops.aten.view.default(select_17, [2, 40, 32])
    transpose_34 = torch.ops.aten.transpose.int(view_42, 0, 1)
    view_43 = torch.ops.aten.view.default(transpose_32, [10, 4, 2, 32])
    view_44 = torch.ops.aten.view.default(transpose_33, [10, 4, 2, 32])
    view_45 = torch.ops.aten.view.default(transpose_34, [10, 4, 2, 32])
    scaled_dot_product_attention_5 = torch.ops.aten.scaled_dot_product_attention.default(view_43, view_44, view_45)
    permute_5 = torch.ops.aten.permute.default(scaled_dot_product_attention_5, [2, 0, 1, 3])
    contiguous_11 = torch.ops.aten.contiguous.default(permute_5)
    view_46 = torch.ops.aten.view.default(contiguous_11, [20, 128])
    linear_22 = torch.ops.aten.linear.default(view_46, p_transformer_layers_5_self_attn_out_proj_weight, p_transformer_layers_5_self_attn_out_proj_bias)
    view_47 = torch.ops.aten.view.default(linear_22, [2, 10, 128])
    transpose_35 = torch.ops.aten.transpose.int(view_47, 1, 0)
    dropout_15 = torch.ops.aten.dropout.default(transpose_35, 0.0, True)
    add_10 = torch.ops.aten.add.Tensor(layer_norm_9, dropout_15)
    layer_norm_10 = torch.ops.aten.layer_norm.default(add_10, [128], p_transformer_layers_5_norm1_weight, p_transformer_layers_5_norm1_bias)
    linear_23 = torch.ops.aten.linear.default(layer_norm_10, p_transformer_layers_5_linear1_weight, p_transformer_layers_5_linear1_bias)
    relu_5 = torch.ops.aten.relu.default(linear_23)
    dropout_16 = torch.ops.aten.dropout.default(relu_5, 0.0, True)
    linear_24 = torch.ops.aten.linear.default(dropout_16, p_transformer_layers_5_linear2_weight, p_transformer_layers_5_linear2_bias)
    dropout_17 = torch.ops.aten.dropout.default(linear_24, 0.0, True)
    add_11 = torch.ops.aten.add.Tensor(layer_norm_10, dropout_17)
    layer_norm_11 = torch.ops.aten.layer_norm.default(add_11, [128], p_transformer_layers_5_norm2_weight, p_transformer_layers_5_norm2_bias)
    slice_1 = torch.ops.aten.slice.Tensor(layer_norm_11, 0, 0, 9223372036854775807)
    select_18 = torch.ops.aten.select.int(slice_1, 1, 0)
    linear_25 = torch.ops.aten.linear.default(select_18, p_fc_out_weight, p_fc_out_bias)
    return (linear_25,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        def __init__(self, num_classes, embed_dim=512, num_heads=8, num_layers=6, 
                     mlp_ratio=4.0, patch_size=4, in_channels=3, image_size=32):
            """
            Convolutional Vision Transformer (CViT) implementation.
            :param num_classes: Number of output classes for classification.
            :param embed_dim: Dimensionality of the embedding space.
            :param num_heads: Number of attention heads.
            :param num_layers: Number of transformer layers.
            :param mlp_ratio: Ratio of the MLP hidden dimension to the embedding dimension.
            :param patch_size: Size of the convolutional patches.
            :param in_channels: Number of input channels (e.g., 3 for RGB images).
            :param image_size: Height/width of the square input image.
            """
            super(Model, self).__init__()

            self.patch_size = patch_size
            self.image_size = image_size
            self.embed_dim = embed_dim

            self.conv1 = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
            num_patches = (image_size // patch_size) ** 2  # Total number of patches after conv
            self.linear_proj = nn.Linear(embed_dim * num_patches, embed_dim)

            self.transformer_layers = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=int(embed_dim * mlp_ratio),
                    dropout=0.0,
                    batch_first=True
                ) for _ in range(num_layers)
            ])

            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.fc_out = nn.Linear(embed_dim, num_classes)

        def forward(self, x):
            """
            Forward pass of the CViT model.
            :param x: Input tensor of shape (B, C, H, W)
            :return: Output tensor of shape (B, num_classes)
            """
            B = x.size(0)
            x = self.conv1(x)                  # (B, embed_dim, H/patch_size, W/patch_size)
            x = x.flatten(start_dim=1)         # (B, embed_dim * num_patches)
            x = self.linear_proj(x)            # (B, embed_dim)

            cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
            x = torch.cat((cls_tokens, x.unsqueeze(1)), dim=1)  # (B, 2, embed_dim)

            for layer in self.transformer_layers:
                x = layer(x)

            return self.fc_out(x[:, 0])        # Use [CLS] token for classification

    # === Test config ===
    batch_size = 10
    image_size = 32
    embed_dim = 128
    in_channels = 3
    num_heads = 4
    num_classes = 1000

    def get_inputs():
        return [torch.rand(batch_size, in_channels, image_size, image_size)]

    def get_init_inputs():
        return [num_classes, embed_dim, num_heads]


    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)