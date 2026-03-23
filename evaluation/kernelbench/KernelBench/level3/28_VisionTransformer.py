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
    _param_map = {'p_cls_token': 'cls_token', 'p_pos_embedding': 'pos_embedding', 'p_patch_to_embedding_weight': 'patch_to_embedding.weight', 'p_patch_to_embedding_bias': 'patch_to_embedding.bias', 'p_transformer_layers_0_self_attn_in_proj_weight': 'transformer.layers.0.self_attn.in_proj_weight', 'p_transformer_layers_0_self_attn_in_proj_bias': 'transformer.layers.0.self_attn.in_proj_bias', 'p_transformer_layers_0_self_attn_out_proj_weight': 'transformer.layers.0.self_attn.out_proj.weight', 'p_transformer_layers_0_self_attn_out_proj_bias': 'transformer.layers.0.self_attn.out_proj.bias', 'p_transformer_layers_0_linear1_weight': 'transformer.layers.0.linear1.weight', 'p_transformer_layers_0_linear1_bias': 'transformer.layers.0.linear1.bias', 'p_transformer_layers_0_linear2_weight': 'transformer.layers.0.linear2.weight', 'p_transformer_layers_0_linear2_bias': 'transformer.layers.0.linear2.bias', 'p_transformer_layers_0_norm1_weight': 'transformer.layers.0.norm1.weight', 'p_transformer_layers_0_norm1_bias': 'transformer.layers.0.norm1.bias', 'p_transformer_layers_0_norm2_weight': 'transformer.layers.0.norm2.weight', 'p_transformer_layers_0_norm2_bias': 'transformer.layers.0.norm2.bias', 'p_transformer_layers_1_self_attn_in_proj_weight': 'transformer.layers.1.self_attn.in_proj_weight', 'p_transformer_layers_1_self_attn_in_proj_bias': 'transformer.layers.1.self_attn.in_proj_bias', 'p_transformer_layers_1_self_attn_out_proj_weight': 'transformer.layers.1.self_attn.out_proj.weight', 'p_transformer_layers_1_self_attn_out_proj_bias': 'transformer.layers.1.self_attn.out_proj.bias', 'p_transformer_layers_1_linear1_weight': 'transformer.layers.1.linear1.weight', 'p_transformer_layers_1_linear1_bias': 'transformer.layers.1.linear1.bias', 'p_transformer_layers_1_linear2_weight': 'transformer.layers.1.linear2.weight', 'p_transformer_layers_1_linear2_bias': 'transformer.layers.1.linear2.bias', 'p_transformer_layers_1_norm1_weight': 'transformer.layers.1.norm1.weight', 'p_transformer_layers_1_norm1_bias': 'transformer.layers.1.norm1.bias', 'p_transformer_layers_1_norm2_weight': 'transformer.layers.1.norm2.weight', 'p_transformer_layers_1_norm2_bias': 'transformer.layers.1.norm2.bias', 'p_transformer_layers_2_self_attn_in_proj_weight': 'transformer.layers.2.self_attn.in_proj_weight', 'p_transformer_layers_2_self_attn_in_proj_bias': 'transformer.layers.2.self_attn.in_proj_bias', 'p_transformer_layers_2_self_attn_out_proj_weight': 'transformer.layers.2.self_attn.out_proj.weight', 'p_transformer_layers_2_self_attn_out_proj_bias': 'transformer.layers.2.self_attn.out_proj.bias', 'p_transformer_layers_2_linear1_weight': 'transformer.layers.2.linear1.weight', 'p_transformer_layers_2_linear1_bias': 'transformer.layers.2.linear1.bias', 'p_transformer_layers_2_linear2_weight': 'transformer.layers.2.linear2.weight', 'p_transformer_layers_2_linear2_bias': 'transformer.layers.2.linear2.bias', 'p_transformer_layers_2_norm1_weight': 'transformer.layers.2.norm1.weight', 'p_transformer_layers_2_norm1_bias': 'transformer.layers.2.norm1.bias', 'p_transformer_layers_2_norm2_weight': 'transformer.layers.2.norm2.weight', 'p_transformer_layers_2_norm2_bias': 'transformer.layers.2.norm2.bias', 'p_transformer_layers_3_self_attn_in_proj_weight': 'transformer.layers.3.self_attn.in_proj_weight', 'p_transformer_layers_3_self_attn_in_proj_bias': 'transformer.layers.3.self_attn.in_proj_bias', 'p_transformer_layers_3_self_attn_out_proj_weight': 'transformer.layers.3.self_attn.out_proj.weight', 'p_transformer_layers_3_self_attn_out_proj_bias': 'transformer.layers.3.self_attn.out_proj.bias', 'p_transformer_layers_3_linear1_weight': 'transformer.layers.3.linear1.weight', 'p_transformer_layers_3_linear1_bias': 'transformer.layers.3.linear1.bias', 'p_transformer_layers_3_linear2_weight': 'transformer.layers.3.linear2.weight', 'p_transformer_layers_3_linear2_bias': 'transformer.layers.3.linear2.bias', 'p_transformer_layers_3_norm1_weight': 'transformer.layers.3.norm1.weight', 'p_transformer_layers_3_norm1_bias': 'transformer.layers.3.norm1.bias', 'p_transformer_layers_3_norm2_weight': 'transformer.layers.3.norm2.weight', 'p_transformer_layers_3_norm2_bias': 'transformer.layers.3.norm2.bias', 'p_transformer_layers_4_self_attn_in_proj_weight': 'transformer.layers.4.self_attn.in_proj_weight', 'p_transformer_layers_4_self_attn_in_proj_bias': 'transformer.layers.4.self_attn.in_proj_bias', 'p_transformer_layers_4_self_attn_out_proj_weight': 'transformer.layers.4.self_attn.out_proj.weight', 'p_transformer_layers_4_self_attn_out_proj_bias': 'transformer.layers.4.self_attn.out_proj.bias', 'p_transformer_layers_4_linear1_weight': 'transformer.layers.4.linear1.weight', 'p_transformer_layers_4_linear1_bias': 'transformer.layers.4.linear1.bias', 'p_transformer_layers_4_linear2_weight': 'transformer.layers.4.linear2.weight', 'p_transformer_layers_4_linear2_bias': 'transformer.layers.4.linear2.bias', 'p_transformer_layers_4_norm1_weight': 'transformer.layers.4.norm1.weight', 'p_transformer_layers_4_norm1_bias': 'transformer.layers.4.norm1.bias', 'p_transformer_layers_4_norm2_weight': 'transformer.layers.4.norm2.weight', 'p_transformer_layers_4_norm2_bias': 'transformer.layers.4.norm2.bias', 'p_transformer_layers_5_self_attn_in_proj_weight': 'transformer.layers.5.self_attn.in_proj_weight', 'p_transformer_layers_5_self_attn_in_proj_bias': 'transformer.layers.5.self_attn.in_proj_bias', 'p_transformer_layers_5_self_attn_out_proj_weight': 'transformer.layers.5.self_attn.out_proj.weight', 'p_transformer_layers_5_self_attn_out_proj_bias': 'transformer.layers.5.self_attn.out_proj.bias', 'p_transformer_layers_5_linear1_weight': 'transformer.layers.5.linear1.weight', 'p_transformer_layers_5_linear1_bias': 'transformer.layers.5.linear1.bias', 'p_transformer_layers_5_linear2_weight': 'transformer.layers.5.linear2.weight', 'p_transformer_layers_5_linear2_bias': 'transformer.layers.5.linear2.bias', 'p_transformer_layers_5_norm1_weight': 'transformer.layers.5.norm1.weight', 'p_transformer_layers_5_norm1_bias': 'transformer.layers.5.norm1.bias', 'p_transformer_layers_5_norm2_weight': 'transformer.layers.5.norm2.weight', 'p_transformer_layers_5_norm2_bias': 'transformer.layers.5.norm2.bias', 'p_mlp_head_0_weight': 'mlp_head.0.weight', 'p_mlp_head_0_bias': 'mlp_head.0.bias', 'p_mlp_head_3_weight': 'mlp_head.3.weight', 'p_mlp_head_3_bias': 'mlp_head.3.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {}
    _buffers = dict(model.named_buffers())
    for ph_name, target in _buffer_map.items():
        ph[ph_name] = _buffers[target]

    # ── runtime inputs ───────────────────────────────────────
    ph['img'] = inputs[0]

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
        'p_pos_embedding'
        'p_patch_to_embedding_weight'
        'p_patch_to_embedding_bias'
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
        'p_mlp_head_0_weight'
        'p_mlp_head_0_bias'
        'p_mlp_head_3_weight'
        'p_mlp_head_3_bias'
        'img'
    """
    p_cls_token = ph['p_cls_token']
    p_pos_embedding = ph['p_pos_embedding']
    p_patch_to_embedding_weight = ph['p_patch_to_embedding_weight']
    p_patch_to_embedding_bias = ph['p_patch_to_embedding_bias']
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
    p_mlp_head_0_weight = ph['p_mlp_head_0_weight']
    p_mlp_head_0_bias = ph['p_mlp_head_0_bias']
    p_mlp_head_3_weight = ph['p_mlp_head_3_weight']
    p_mlp_head_3_bias = ph['p_mlp_head_3_bias']
    img = ph['img']
    unfold = torch.ops.aten.unfold.default(img, 2, 16, 16)
    unfold_1 = torch.ops.aten.unfold.default(unfold, 3, 16, 16)
    reshape = torch.ops.aten.reshape.default(unfold_1, [2, -1, 768])
    linear = torch.ops.aten.linear.default(reshape, p_patch_to_embedding_weight, p_patch_to_embedding_bias)
    expand = torch.ops.aten.expand.default(p_cls_token, [2, -1, -1])
    cat = torch.ops.aten.cat.default([expand, linear], 1)
    add_ = torch.ops.aten.add_.Tensor(cat, p_pos_embedding)
    dropout = torch.ops.aten.dropout.default(add_, 0.0, True)
    linear_1 = torch.ops.aten.linear.default(dropout, p_transformer_layers_0_self_attn_in_proj_weight, p_transformer_layers_0_self_attn_in_proj_bias)
    unflatten = torch.ops.aten.unflatten.int(linear_1, -1, [3, 512])
    unsqueeze = torch.ops.aten.unsqueeze.default(unflatten, 0)
    transpose = torch.ops.aten.transpose.int(unsqueeze, 0, -2)
    squeeze = torch.ops.aten.squeeze.dim(transpose, -2)
    contiguous = torch.ops.aten.contiguous.default(squeeze)
    select = torch.ops.aten.select.int(contiguous, 0, 0)
    select_1 = torch.ops.aten.select.int(contiguous, 0, 1)
    select_2 = torch.ops.aten.select.int(contiguous, 0, 2)
    view = torch.ops.aten.view.default(select, [2, 1576, 64])
    transpose_1 = torch.ops.aten.transpose.int(view, 0, 1)
    view_1 = torch.ops.aten.view.default(select_1, [2, 1576, 64])
    transpose_2 = torch.ops.aten.transpose.int(view_1, 0, 1)
    view_2 = torch.ops.aten.view.default(select_2, [2, 1576, 64])
    transpose_3 = torch.ops.aten.transpose.int(view_2, 0, 1)
    view_3 = torch.ops.aten.view.default(transpose_1, [197, 8, 2, 64])
    view_4 = torch.ops.aten.view.default(transpose_2, [197, 8, 2, 64])
    view_5 = torch.ops.aten.view.default(transpose_3, [197, 8, 2, 64])
    scaled_dot_product_attention = torch.ops.aten.scaled_dot_product_attention.default(view_3, view_4, view_5)
    permute = torch.ops.aten.permute.default(scaled_dot_product_attention, [2, 0, 1, 3])
    contiguous_1 = torch.ops.aten.contiguous.default(permute)
    view_6 = torch.ops.aten.view.default(contiguous_1, [394, 512])
    linear_2 = torch.ops.aten.linear.default(view_6, p_transformer_layers_0_self_attn_out_proj_weight, p_transformer_layers_0_self_attn_out_proj_bias)
    view_7 = torch.ops.aten.view.default(linear_2, [2, 197, 512])
    dropout_1 = torch.ops.aten.dropout.default(view_7, 0.0, True)
    add = torch.ops.aten.add.Tensor(dropout, dropout_1)
    layer_norm = torch.ops.aten.layer_norm.default(add, [512], p_transformer_layers_0_norm1_weight, p_transformer_layers_0_norm1_bias)
    linear_3 = torch.ops.aten.linear.default(layer_norm, p_transformer_layers_0_linear1_weight, p_transformer_layers_0_linear1_bias)
    relu = torch.ops.aten.relu.default(linear_3)
    dropout_2 = torch.ops.aten.dropout.default(relu, 0.0, True)
    linear_4 = torch.ops.aten.linear.default(dropout_2, p_transformer_layers_0_linear2_weight, p_transformer_layers_0_linear2_bias)
    dropout_3 = torch.ops.aten.dropout.default(linear_4, 0.0, True)
    add_1 = torch.ops.aten.add.Tensor(layer_norm, dropout_3)
    layer_norm_1 = torch.ops.aten.layer_norm.default(add_1, [512], p_transformer_layers_0_norm2_weight, p_transformer_layers_0_norm2_bias)
    linear_5 = torch.ops.aten.linear.default(layer_norm_1, p_transformer_layers_1_self_attn_in_proj_weight, p_transformer_layers_1_self_attn_in_proj_bias)
    unflatten_1 = torch.ops.aten.unflatten.int(linear_5, -1, [3, 512])
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(unflatten_1, 0)
    transpose_4 = torch.ops.aten.transpose.int(unsqueeze_1, 0, -2)
    squeeze_1 = torch.ops.aten.squeeze.dim(transpose_4, -2)
    contiguous_2 = torch.ops.aten.contiguous.default(squeeze_1)
    select_3 = torch.ops.aten.select.int(contiguous_2, 0, 0)
    select_4 = torch.ops.aten.select.int(contiguous_2, 0, 1)
    select_5 = torch.ops.aten.select.int(contiguous_2, 0, 2)
    view_8 = torch.ops.aten.view.default(select_3, [2, 1576, 64])
    transpose_5 = torch.ops.aten.transpose.int(view_8, 0, 1)
    view_9 = torch.ops.aten.view.default(select_4, [2, 1576, 64])
    transpose_6 = torch.ops.aten.transpose.int(view_9, 0, 1)
    view_10 = torch.ops.aten.view.default(select_5, [2, 1576, 64])
    transpose_7 = torch.ops.aten.transpose.int(view_10, 0, 1)
    view_11 = torch.ops.aten.view.default(transpose_5, [197, 8, 2, 64])
    view_12 = torch.ops.aten.view.default(transpose_6, [197, 8, 2, 64])
    view_13 = torch.ops.aten.view.default(transpose_7, [197, 8, 2, 64])
    scaled_dot_product_attention_1 = torch.ops.aten.scaled_dot_product_attention.default(view_11, view_12, view_13)
    permute_1 = torch.ops.aten.permute.default(scaled_dot_product_attention_1, [2, 0, 1, 3])
    contiguous_3 = torch.ops.aten.contiguous.default(permute_1)
    view_14 = torch.ops.aten.view.default(contiguous_3, [394, 512])
    linear_6 = torch.ops.aten.linear.default(view_14, p_transformer_layers_1_self_attn_out_proj_weight, p_transformer_layers_1_self_attn_out_proj_bias)
    view_15 = torch.ops.aten.view.default(linear_6, [2, 197, 512])
    dropout_4 = torch.ops.aten.dropout.default(view_15, 0.0, True)
    add_2 = torch.ops.aten.add.Tensor(layer_norm_1, dropout_4)
    layer_norm_2 = torch.ops.aten.layer_norm.default(add_2, [512], p_transformer_layers_1_norm1_weight, p_transformer_layers_1_norm1_bias)
    linear_7 = torch.ops.aten.linear.default(layer_norm_2, p_transformer_layers_1_linear1_weight, p_transformer_layers_1_linear1_bias)
    relu_1 = torch.ops.aten.relu.default(linear_7)
    dropout_5 = torch.ops.aten.dropout.default(relu_1, 0.0, True)
    linear_8 = torch.ops.aten.linear.default(dropout_5, p_transformer_layers_1_linear2_weight, p_transformer_layers_1_linear2_bias)
    dropout_6 = torch.ops.aten.dropout.default(linear_8, 0.0, True)
    add_3 = torch.ops.aten.add.Tensor(layer_norm_2, dropout_6)
    layer_norm_3 = torch.ops.aten.layer_norm.default(add_3, [512], p_transformer_layers_1_norm2_weight, p_transformer_layers_1_norm2_bias)
    linear_9 = torch.ops.aten.linear.default(layer_norm_3, p_transformer_layers_2_self_attn_in_proj_weight, p_transformer_layers_2_self_attn_in_proj_bias)
    unflatten_2 = torch.ops.aten.unflatten.int(linear_9, -1, [3, 512])
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(unflatten_2, 0)
    transpose_8 = torch.ops.aten.transpose.int(unsqueeze_2, 0, -2)
    squeeze_2 = torch.ops.aten.squeeze.dim(transpose_8, -2)
    contiguous_4 = torch.ops.aten.contiguous.default(squeeze_2)
    select_6 = torch.ops.aten.select.int(contiguous_4, 0, 0)
    select_7 = torch.ops.aten.select.int(contiguous_4, 0, 1)
    select_8 = torch.ops.aten.select.int(contiguous_4, 0, 2)
    view_16 = torch.ops.aten.view.default(select_6, [2, 1576, 64])
    transpose_9 = torch.ops.aten.transpose.int(view_16, 0, 1)
    view_17 = torch.ops.aten.view.default(select_7, [2, 1576, 64])
    transpose_10 = torch.ops.aten.transpose.int(view_17, 0, 1)
    view_18 = torch.ops.aten.view.default(select_8, [2, 1576, 64])
    transpose_11 = torch.ops.aten.transpose.int(view_18, 0, 1)
    view_19 = torch.ops.aten.view.default(transpose_9, [197, 8, 2, 64])
    view_20 = torch.ops.aten.view.default(transpose_10, [197, 8, 2, 64])
    view_21 = torch.ops.aten.view.default(transpose_11, [197, 8, 2, 64])
    scaled_dot_product_attention_2 = torch.ops.aten.scaled_dot_product_attention.default(view_19, view_20, view_21)
    permute_2 = torch.ops.aten.permute.default(scaled_dot_product_attention_2, [2, 0, 1, 3])
    contiguous_5 = torch.ops.aten.contiguous.default(permute_2)
    view_22 = torch.ops.aten.view.default(contiguous_5, [394, 512])
    linear_10 = torch.ops.aten.linear.default(view_22, p_transformer_layers_2_self_attn_out_proj_weight, p_transformer_layers_2_self_attn_out_proj_bias)
    view_23 = torch.ops.aten.view.default(linear_10, [2, 197, 512])
    dropout_7 = torch.ops.aten.dropout.default(view_23, 0.0, True)
    add_4 = torch.ops.aten.add.Tensor(layer_norm_3, dropout_7)
    layer_norm_4 = torch.ops.aten.layer_norm.default(add_4, [512], p_transformer_layers_2_norm1_weight, p_transformer_layers_2_norm1_bias)
    linear_11 = torch.ops.aten.linear.default(layer_norm_4, p_transformer_layers_2_linear1_weight, p_transformer_layers_2_linear1_bias)
    relu_2 = torch.ops.aten.relu.default(linear_11)
    dropout_8 = torch.ops.aten.dropout.default(relu_2, 0.0, True)
    linear_12 = torch.ops.aten.linear.default(dropout_8, p_transformer_layers_2_linear2_weight, p_transformer_layers_2_linear2_bias)
    dropout_9 = torch.ops.aten.dropout.default(linear_12, 0.0, True)
    add_5 = torch.ops.aten.add.Tensor(layer_norm_4, dropout_9)
    layer_norm_5 = torch.ops.aten.layer_norm.default(add_5, [512], p_transformer_layers_2_norm2_weight, p_transformer_layers_2_norm2_bias)
    linear_13 = torch.ops.aten.linear.default(layer_norm_5, p_transformer_layers_3_self_attn_in_proj_weight, p_transformer_layers_3_self_attn_in_proj_bias)
    unflatten_3 = torch.ops.aten.unflatten.int(linear_13, -1, [3, 512])
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(unflatten_3, 0)
    transpose_12 = torch.ops.aten.transpose.int(unsqueeze_3, 0, -2)
    squeeze_3 = torch.ops.aten.squeeze.dim(transpose_12, -2)
    contiguous_6 = torch.ops.aten.contiguous.default(squeeze_3)
    select_9 = torch.ops.aten.select.int(contiguous_6, 0, 0)
    select_10 = torch.ops.aten.select.int(contiguous_6, 0, 1)
    select_11 = torch.ops.aten.select.int(contiguous_6, 0, 2)
    view_24 = torch.ops.aten.view.default(select_9, [2, 1576, 64])
    transpose_13 = torch.ops.aten.transpose.int(view_24, 0, 1)
    view_25 = torch.ops.aten.view.default(select_10, [2, 1576, 64])
    transpose_14 = torch.ops.aten.transpose.int(view_25, 0, 1)
    view_26 = torch.ops.aten.view.default(select_11, [2, 1576, 64])
    transpose_15 = torch.ops.aten.transpose.int(view_26, 0, 1)
    view_27 = torch.ops.aten.view.default(transpose_13, [197, 8, 2, 64])
    view_28 = torch.ops.aten.view.default(transpose_14, [197, 8, 2, 64])
    view_29 = torch.ops.aten.view.default(transpose_15, [197, 8, 2, 64])
    scaled_dot_product_attention_3 = torch.ops.aten.scaled_dot_product_attention.default(view_27, view_28, view_29)
    permute_3 = torch.ops.aten.permute.default(scaled_dot_product_attention_3, [2, 0, 1, 3])
    contiguous_7 = torch.ops.aten.contiguous.default(permute_3)
    view_30 = torch.ops.aten.view.default(contiguous_7, [394, 512])
    linear_14 = torch.ops.aten.linear.default(view_30, p_transformer_layers_3_self_attn_out_proj_weight, p_transformer_layers_3_self_attn_out_proj_bias)
    view_31 = torch.ops.aten.view.default(linear_14, [2, 197, 512])
    dropout_10 = torch.ops.aten.dropout.default(view_31, 0.0, True)
    add_6 = torch.ops.aten.add.Tensor(layer_norm_5, dropout_10)
    layer_norm_6 = torch.ops.aten.layer_norm.default(add_6, [512], p_transformer_layers_3_norm1_weight, p_transformer_layers_3_norm1_bias)
    linear_15 = torch.ops.aten.linear.default(layer_norm_6, p_transformer_layers_3_linear1_weight, p_transformer_layers_3_linear1_bias)
    relu_3 = torch.ops.aten.relu.default(linear_15)
    dropout_11 = torch.ops.aten.dropout.default(relu_3, 0.0, True)
    linear_16 = torch.ops.aten.linear.default(dropout_11, p_transformer_layers_3_linear2_weight, p_transformer_layers_3_linear2_bias)
    dropout_12 = torch.ops.aten.dropout.default(linear_16, 0.0, True)
    add_7 = torch.ops.aten.add.Tensor(layer_norm_6, dropout_12)
    layer_norm_7 = torch.ops.aten.layer_norm.default(add_7, [512], p_transformer_layers_3_norm2_weight, p_transformer_layers_3_norm2_bias)
    linear_17 = torch.ops.aten.linear.default(layer_norm_7, p_transformer_layers_4_self_attn_in_proj_weight, p_transformer_layers_4_self_attn_in_proj_bias)
    unflatten_4 = torch.ops.aten.unflatten.int(linear_17, -1, [3, 512])
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(unflatten_4, 0)
    transpose_16 = torch.ops.aten.transpose.int(unsqueeze_4, 0, -2)
    squeeze_4 = torch.ops.aten.squeeze.dim(transpose_16, -2)
    contiguous_8 = torch.ops.aten.contiguous.default(squeeze_4)
    select_12 = torch.ops.aten.select.int(contiguous_8, 0, 0)
    select_13 = torch.ops.aten.select.int(contiguous_8, 0, 1)
    select_14 = torch.ops.aten.select.int(contiguous_8, 0, 2)
    view_32 = torch.ops.aten.view.default(select_12, [2, 1576, 64])
    transpose_17 = torch.ops.aten.transpose.int(view_32, 0, 1)
    view_33 = torch.ops.aten.view.default(select_13, [2, 1576, 64])
    transpose_18 = torch.ops.aten.transpose.int(view_33, 0, 1)
    view_34 = torch.ops.aten.view.default(select_14, [2, 1576, 64])
    transpose_19 = torch.ops.aten.transpose.int(view_34, 0, 1)
    view_35 = torch.ops.aten.view.default(transpose_17, [197, 8, 2, 64])
    view_36 = torch.ops.aten.view.default(transpose_18, [197, 8, 2, 64])
    view_37 = torch.ops.aten.view.default(transpose_19, [197, 8, 2, 64])
    scaled_dot_product_attention_4 = torch.ops.aten.scaled_dot_product_attention.default(view_35, view_36, view_37)
    permute_4 = torch.ops.aten.permute.default(scaled_dot_product_attention_4, [2, 0, 1, 3])
    contiguous_9 = torch.ops.aten.contiguous.default(permute_4)
    view_38 = torch.ops.aten.view.default(contiguous_9, [394, 512])
    linear_18 = torch.ops.aten.linear.default(view_38, p_transformer_layers_4_self_attn_out_proj_weight, p_transformer_layers_4_self_attn_out_proj_bias)
    view_39 = torch.ops.aten.view.default(linear_18, [2, 197, 512])
    dropout_13 = torch.ops.aten.dropout.default(view_39, 0.0, True)
    add_8 = torch.ops.aten.add.Tensor(layer_norm_7, dropout_13)
    layer_norm_8 = torch.ops.aten.layer_norm.default(add_8, [512], p_transformer_layers_4_norm1_weight, p_transformer_layers_4_norm1_bias)
    linear_19 = torch.ops.aten.linear.default(layer_norm_8, p_transformer_layers_4_linear1_weight, p_transformer_layers_4_linear1_bias)
    relu_4 = torch.ops.aten.relu.default(linear_19)
    dropout_14 = torch.ops.aten.dropout.default(relu_4, 0.0, True)
    linear_20 = torch.ops.aten.linear.default(dropout_14, p_transformer_layers_4_linear2_weight, p_transformer_layers_4_linear2_bias)
    dropout_15 = torch.ops.aten.dropout.default(linear_20, 0.0, True)
    add_9 = torch.ops.aten.add.Tensor(layer_norm_8, dropout_15)
    layer_norm_9 = torch.ops.aten.layer_norm.default(add_9, [512], p_transformer_layers_4_norm2_weight, p_transformer_layers_4_norm2_bias)
    linear_21 = torch.ops.aten.linear.default(layer_norm_9, p_transformer_layers_5_self_attn_in_proj_weight, p_transformer_layers_5_self_attn_in_proj_bias)
    unflatten_5 = torch.ops.aten.unflatten.int(linear_21, -1, [3, 512])
    unsqueeze_5 = torch.ops.aten.unsqueeze.default(unflatten_5, 0)
    transpose_20 = torch.ops.aten.transpose.int(unsqueeze_5, 0, -2)
    squeeze_5 = torch.ops.aten.squeeze.dim(transpose_20, -2)
    contiguous_10 = torch.ops.aten.contiguous.default(squeeze_5)
    select_15 = torch.ops.aten.select.int(contiguous_10, 0, 0)
    select_16 = torch.ops.aten.select.int(contiguous_10, 0, 1)
    select_17 = torch.ops.aten.select.int(contiguous_10, 0, 2)
    view_40 = torch.ops.aten.view.default(select_15, [2, 1576, 64])
    transpose_21 = torch.ops.aten.transpose.int(view_40, 0, 1)
    view_41 = torch.ops.aten.view.default(select_16, [2, 1576, 64])
    transpose_22 = torch.ops.aten.transpose.int(view_41, 0, 1)
    view_42 = torch.ops.aten.view.default(select_17, [2, 1576, 64])
    transpose_23 = torch.ops.aten.transpose.int(view_42, 0, 1)
    view_43 = torch.ops.aten.view.default(transpose_21, [197, 8, 2, 64])
    view_44 = torch.ops.aten.view.default(transpose_22, [197, 8, 2, 64])
    view_45 = torch.ops.aten.view.default(transpose_23, [197, 8, 2, 64])
    scaled_dot_product_attention_5 = torch.ops.aten.scaled_dot_product_attention.default(view_43, view_44, view_45)
    permute_5 = torch.ops.aten.permute.default(scaled_dot_product_attention_5, [2, 0, 1, 3])
    contiguous_11 = torch.ops.aten.contiguous.default(permute_5)
    view_46 = torch.ops.aten.view.default(contiguous_11, [394, 512])
    linear_22 = torch.ops.aten.linear.default(view_46, p_transformer_layers_5_self_attn_out_proj_weight, p_transformer_layers_5_self_attn_out_proj_bias)
    view_47 = torch.ops.aten.view.default(linear_22, [2, 197, 512])
    dropout_16 = torch.ops.aten.dropout.default(view_47, 0.0, True)
    add_10 = torch.ops.aten.add.Tensor(layer_norm_9, dropout_16)
    layer_norm_10 = torch.ops.aten.layer_norm.default(add_10, [512], p_transformer_layers_5_norm1_weight, p_transformer_layers_5_norm1_bias)
    linear_23 = torch.ops.aten.linear.default(layer_norm_10, p_transformer_layers_5_linear1_weight, p_transformer_layers_5_linear1_bias)
    relu_5 = torch.ops.aten.relu.default(linear_23)
    dropout_17 = torch.ops.aten.dropout.default(relu_5, 0.0, True)
    linear_24 = torch.ops.aten.linear.default(dropout_17, p_transformer_layers_5_linear2_weight, p_transformer_layers_5_linear2_bias)
    dropout_18 = torch.ops.aten.dropout.default(linear_24, 0.0, True)
    add_11 = torch.ops.aten.add.Tensor(layer_norm_10, dropout_18)
    layer_norm_11 = torch.ops.aten.layer_norm.default(add_11, [512], p_transformer_layers_5_norm2_weight, p_transformer_layers_5_norm2_bias)
    slice_1 = torch.ops.aten.slice.Tensor(layer_norm_11, 0, 0, 9223372036854775807)
    select_18 = torch.ops.aten.select.int(slice_1, 1, 0)
    linear_25 = torch.ops.aten.linear.default(select_18, p_mlp_head_0_weight, p_mlp_head_0_bias)
    gelu = torch.ops.aten.gelu.default(linear_25)
    dropout_19 = torch.ops.aten.dropout.default(gelu, 0.0, True)
    linear_26 = torch.ops.aten.linear.default(dropout_19, p_mlp_head_3_weight, p_mlp_head_3_bias)
    return (linear_26,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels=3, dropout=0.1, emb_dropout=0.1):
            """
            Vision Transformer (ViT) model.

            :param image_size: The size of the input image (assumed to be square).
            :param patch_size: The size of each patch (assumed to be square).
            :param num_classes: The number of output classes.
            :param dim: The dimensionality of the embedding space.
            :param depth: The number of transformer layers.
            :param heads: The number of attention heads.
            :param mlp_dim: The dimensionality of the MLP (Multi-Layer Perceptron) in the transformer.
            :param channels: The number of channels in the input image (default is 3 for RGB).
            :param dropout: Dropout rate applied in the MLP.
            :param emb_dropout: Dropout rate applied to the embedded patches.
            """
            super(Model, self).__init__()
        
            assert image_size % patch_size == 0, "Image dimensions must be divisible by the patch size."
            num_patches = (image_size // patch_size) ** 2
            patch_dim = channels * patch_size ** 2
        
            self.patch_size = patch_size
            self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
            self.patch_to_embedding = nn.Linear(patch_dim, dim)
            self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
            self.dropout = nn.Dropout(emb_dropout)
        
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim, dropout=dropout),
                num_layers=depth
            )
        
            self.to_cls_token = nn.Identity()
            self.mlp_head = nn.Sequential(
                nn.Linear(dim, mlp_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_dim, num_classes)
            )
    
        def forward(self, img):
            """
            Forward pass of the Vision Transformer.

            :param img: The input image tensor, shape (batch_size, channels, image_size, image_size).
            :return: The output tensor, shape (batch_size, num_classes).
            """
            p = self.patch_size
        
            x = img.unfold(2, p, p).unfold(3, p, p).reshape(img.shape[0], -1, p*p*img.shape[1])
            x = self.patch_to_embedding(x)
        
            cls_tokens = self.cls_token.expand(img.shape[0], -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
            x += self.pos_embedding
            x = self.dropout(x)
        
            x = self.transformer(x)
        
            x = self.to_cls_token(x[:, 0])
            return self.mlp_head(x)

    # Test code
    image_size = 224
    patch_size = 16
    num_classes = 10
    dim = 512
    depth = 6
    heads = 8
    mlp_dim = 2048
    channels = 3
    dropout = 0.0
    emb_dropout = 0.0

    def get_inputs():
        return [torch.rand(2, channels, image_size, image_size)]

    def get_init_inputs():
        return [image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels, dropout, emb_dropout]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)