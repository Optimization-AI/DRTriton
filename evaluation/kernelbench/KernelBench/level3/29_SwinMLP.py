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
    _param_map = {'p_patch_embed_proj_weight': 'patch_embed.proj.weight', 'p_patch_embed_proj_bias': 'patch_embed.proj.bias', 'p_patch_embed_norm_weight': 'patch_embed.norm.weight', 'p_patch_embed_norm_bias': 'patch_embed.norm.bias', 'p_layers_0_blocks_0_norm1_weight': 'layers.0.blocks.0.norm1.weight', 'p_layers_0_blocks_0_norm1_bias': 'layers.0.blocks.0.norm1.bias', 'p_layers_0_blocks_0_spatial_mlp_weight': 'layers.0.blocks.0.spatial_mlp.weight', 'p_layers_0_blocks_0_spatial_mlp_bias': 'layers.0.blocks.0.spatial_mlp.bias', 'p_layers_0_blocks_0_norm2_weight': 'layers.0.blocks.0.norm2.weight', 'p_layers_0_blocks_0_norm2_bias': 'layers.0.blocks.0.norm2.bias', 'p_layers_0_blocks_0_mlp_fc1_weight': 'layers.0.blocks.0.mlp.fc1.weight', 'p_layers_0_blocks_0_mlp_fc1_bias': 'layers.0.blocks.0.mlp.fc1.bias', 'p_layers_0_blocks_0_mlp_fc2_weight': 'layers.0.blocks.0.mlp.fc2.weight', 'p_layers_0_blocks_0_mlp_fc2_bias': 'layers.0.blocks.0.mlp.fc2.bias', 'p_layers_0_blocks_1_norm1_weight': 'layers.0.blocks.1.norm1.weight', 'p_layers_0_blocks_1_norm1_bias': 'layers.0.blocks.1.norm1.bias', 'p_layers_0_blocks_1_spatial_mlp_weight': 'layers.0.blocks.1.spatial_mlp.weight', 'p_layers_0_blocks_1_spatial_mlp_bias': 'layers.0.blocks.1.spatial_mlp.bias', 'p_layers_0_blocks_1_norm2_weight': 'layers.0.blocks.1.norm2.weight', 'p_layers_0_blocks_1_norm2_bias': 'layers.0.blocks.1.norm2.bias', 'p_layers_0_blocks_1_mlp_fc1_weight': 'layers.0.blocks.1.mlp.fc1.weight', 'p_layers_0_blocks_1_mlp_fc1_bias': 'layers.0.blocks.1.mlp.fc1.bias', 'p_layers_0_blocks_1_mlp_fc2_weight': 'layers.0.blocks.1.mlp.fc2.weight', 'p_layers_0_blocks_1_mlp_fc2_bias': 'layers.0.blocks.1.mlp.fc2.bias', 'p_layers_0_downsample_norm_weight': 'layers.0.downsample.norm.weight', 'p_layers_0_downsample_norm_bias': 'layers.0.downsample.norm.bias', 'p_layers_0_downsample_reduction_weight': 'layers.0.downsample.reduction.weight', 'p_layers_1_blocks_0_norm1_weight': 'layers.1.blocks.0.norm1.weight', 'p_layers_1_blocks_0_norm1_bias': 'layers.1.blocks.0.norm1.bias', 'p_layers_1_blocks_0_spatial_mlp_weight': 'layers.1.blocks.0.spatial_mlp.weight', 'p_layers_1_blocks_0_spatial_mlp_bias': 'layers.1.blocks.0.spatial_mlp.bias', 'p_layers_1_blocks_0_norm2_weight': 'layers.1.blocks.0.norm2.weight', 'p_layers_1_blocks_0_norm2_bias': 'layers.1.blocks.0.norm2.bias', 'p_layers_1_blocks_0_mlp_fc1_weight': 'layers.1.blocks.0.mlp.fc1.weight', 'p_layers_1_blocks_0_mlp_fc1_bias': 'layers.1.blocks.0.mlp.fc1.bias', 'p_layers_1_blocks_0_mlp_fc2_weight': 'layers.1.blocks.0.mlp.fc2.weight', 'p_layers_1_blocks_0_mlp_fc2_bias': 'layers.1.blocks.0.mlp.fc2.bias', 'p_layers_1_blocks_1_norm1_weight': 'layers.1.blocks.1.norm1.weight', 'p_layers_1_blocks_1_norm1_bias': 'layers.1.blocks.1.norm1.bias', 'p_layers_1_blocks_1_spatial_mlp_weight': 'layers.1.blocks.1.spatial_mlp.weight', 'p_layers_1_blocks_1_spatial_mlp_bias': 'layers.1.blocks.1.spatial_mlp.bias', 'p_layers_1_blocks_1_norm2_weight': 'layers.1.blocks.1.norm2.weight', 'p_layers_1_blocks_1_norm2_bias': 'layers.1.blocks.1.norm2.bias', 'p_layers_1_blocks_1_mlp_fc1_weight': 'layers.1.blocks.1.mlp.fc1.weight', 'p_layers_1_blocks_1_mlp_fc1_bias': 'layers.1.blocks.1.mlp.fc1.bias', 'p_layers_1_blocks_1_mlp_fc2_weight': 'layers.1.blocks.1.mlp.fc2.weight', 'p_layers_1_blocks_1_mlp_fc2_bias': 'layers.1.blocks.1.mlp.fc2.bias', 'p_layers_1_downsample_norm_weight': 'layers.1.downsample.norm.weight', 'p_layers_1_downsample_norm_bias': 'layers.1.downsample.norm.bias', 'p_layers_1_downsample_reduction_weight': 'layers.1.downsample.reduction.weight', 'p_layers_2_blocks_0_norm1_weight': 'layers.2.blocks.0.norm1.weight', 'p_layers_2_blocks_0_norm1_bias': 'layers.2.blocks.0.norm1.bias', 'p_layers_2_blocks_0_spatial_mlp_weight': 'layers.2.blocks.0.spatial_mlp.weight', 'p_layers_2_blocks_0_spatial_mlp_bias': 'layers.2.blocks.0.spatial_mlp.bias', 'p_layers_2_blocks_0_norm2_weight': 'layers.2.blocks.0.norm2.weight', 'p_layers_2_blocks_0_norm2_bias': 'layers.2.blocks.0.norm2.bias', 'p_layers_2_blocks_0_mlp_fc1_weight': 'layers.2.blocks.0.mlp.fc1.weight', 'p_layers_2_blocks_0_mlp_fc1_bias': 'layers.2.blocks.0.mlp.fc1.bias', 'p_layers_2_blocks_0_mlp_fc2_weight': 'layers.2.blocks.0.mlp.fc2.weight', 'p_layers_2_blocks_0_mlp_fc2_bias': 'layers.2.blocks.0.mlp.fc2.bias', 'p_layers_2_blocks_1_norm1_weight': 'layers.2.blocks.1.norm1.weight', 'p_layers_2_blocks_1_norm1_bias': 'layers.2.blocks.1.norm1.bias', 'p_layers_2_blocks_1_spatial_mlp_weight': 'layers.2.blocks.1.spatial_mlp.weight', 'p_layers_2_blocks_1_spatial_mlp_bias': 'layers.2.blocks.1.spatial_mlp.bias', 'p_layers_2_blocks_1_norm2_weight': 'layers.2.blocks.1.norm2.weight', 'p_layers_2_blocks_1_norm2_bias': 'layers.2.blocks.1.norm2.bias', 'p_layers_2_blocks_1_mlp_fc1_weight': 'layers.2.blocks.1.mlp.fc1.weight', 'p_layers_2_blocks_1_mlp_fc1_bias': 'layers.2.blocks.1.mlp.fc1.bias', 'p_layers_2_blocks_1_mlp_fc2_weight': 'layers.2.blocks.1.mlp.fc2.weight', 'p_layers_2_blocks_1_mlp_fc2_bias': 'layers.2.blocks.1.mlp.fc2.bias', 'p_layers_2_blocks_2_norm1_weight': 'layers.2.blocks.2.norm1.weight', 'p_layers_2_blocks_2_norm1_bias': 'layers.2.blocks.2.norm1.bias', 'p_layers_2_blocks_2_spatial_mlp_weight': 'layers.2.blocks.2.spatial_mlp.weight', 'p_layers_2_blocks_2_spatial_mlp_bias': 'layers.2.blocks.2.spatial_mlp.bias', 'p_layers_2_blocks_2_norm2_weight': 'layers.2.blocks.2.norm2.weight', 'p_layers_2_blocks_2_norm2_bias': 'layers.2.blocks.2.norm2.bias', 'p_layers_2_blocks_2_mlp_fc1_weight': 'layers.2.blocks.2.mlp.fc1.weight', 'p_layers_2_blocks_2_mlp_fc1_bias': 'layers.2.blocks.2.mlp.fc1.bias', 'p_layers_2_blocks_2_mlp_fc2_weight': 'layers.2.blocks.2.mlp.fc2.weight', 'p_layers_2_blocks_2_mlp_fc2_bias': 'layers.2.blocks.2.mlp.fc2.bias', 'p_layers_2_blocks_3_norm1_weight': 'layers.2.blocks.3.norm1.weight', 'p_layers_2_blocks_3_norm1_bias': 'layers.2.blocks.3.norm1.bias', 'p_layers_2_blocks_3_spatial_mlp_weight': 'layers.2.blocks.3.spatial_mlp.weight', 'p_layers_2_blocks_3_spatial_mlp_bias': 'layers.2.blocks.3.spatial_mlp.bias', 'p_layers_2_blocks_3_norm2_weight': 'layers.2.blocks.3.norm2.weight', 'p_layers_2_blocks_3_norm2_bias': 'layers.2.blocks.3.norm2.bias', 'p_layers_2_blocks_3_mlp_fc1_weight': 'layers.2.blocks.3.mlp.fc1.weight', 'p_layers_2_blocks_3_mlp_fc1_bias': 'layers.2.blocks.3.mlp.fc1.bias', 'p_layers_2_blocks_3_mlp_fc2_weight': 'layers.2.blocks.3.mlp.fc2.weight', 'p_layers_2_blocks_3_mlp_fc2_bias': 'layers.2.blocks.3.mlp.fc2.bias', 'p_layers_2_blocks_4_norm1_weight': 'layers.2.blocks.4.norm1.weight', 'p_layers_2_blocks_4_norm1_bias': 'layers.2.blocks.4.norm1.bias', 'p_layers_2_blocks_4_spatial_mlp_weight': 'layers.2.blocks.4.spatial_mlp.weight', 'p_layers_2_blocks_4_spatial_mlp_bias': 'layers.2.blocks.4.spatial_mlp.bias', 'p_layers_2_blocks_4_norm2_weight': 'layers.2.blocks.4.norm2.weight', 'p_layers_2_blocks_4_norm2_bias': 'layers.2.blocks.4.norm2.bias', 'p_layers_2_blocks_4_mlp_fc1_weight': 'layers.2.blocks.4.mlp.fc1.weight', 'p_layers_2_blocks_4_mlp_fc1_bias': 'layers.2.blocks.4.mlp.fc1.bias', 'p_layers_2_blocks_4_mlp_fc2_weight': 'layers.2.blocks.4.mlp.fc2.weight', 'p_layers_2_blocks_4_mlp_fc2_bias': 'layers.2.blocks.4.mlp.fc2.bias', 'p_layers_2_blocks_5_norm1_weight': 'layers.2.blocks.5.norm1.weight', 'p_layers_2_blocks_5_norm1_bias': 'layers.2.blocks.5.norm1.bias', 'p_layers_2_blocks_5_spatial_mlp_weight': 'layers.2.blocks.5.spatial_mlp.weight', 'p_layers_2_blocks_5_spatial_mlp_bias': 'layers.2.blocks.5.spatial_mlp.bias', 'p_layers_2_blocks_5_norm2_weight': 'layers.2.blocks.5.norm2.weight', 'p_layers_2_blocks_5_norm2_bias': 'layers.2.blocks.5.norm2.bias', 'p_layers_2_blocks_5_mlp_fc1_weight': 'layers.2.blocks.5.mlp.fc1.weight', 'p_layers_2_blocks_5_mlp_fc1_bias': 'layers.2.blocks.5.mlp.fc1.bias', 'p_layers_2_blocks_5_mlp_fc2_weight': 'layers.2.blocks.5.mlp.fc2.weight', 'p_layers_2_blocks_5_mlp_fc2_bias': 'layers.2.blocks.5.mlp.fc2.bias', 'p_layers_2_downsample_norm_weight': 'layers.2.downsample.norm.weight', 'p_layers_2_downsample_norm_bias': 'layers.2.downsample.norm.bias', 'p_layers_2_downsample_reduction_weight': 'layers.2.downsample.reduction.weight', 'p_layers_3_blocks_0_norm1_weight': 'layers.3.blocks.0.norm1.weight', 'p_layers_3_blocks_0_norm1_bias': 'layers.3.blocks.0.norm1.bias', 'p_layers_3_blocks_0_spatial_mlp_weight': 'layers.3.blocks.0.spatial_mlp.weight', 'p_layers_3_blocks_0_spatial_mlp_bias': 'layers.3.blocks.0.spatial_mlp.bias', 'p_layers_3_blocks_0_norm2_weight': 'layers.3.blocks.0.norm2.weight', 'p_layers_3_blocks_0_norm2_bias': 'layers.3.blocks.0.norm2.bias', 'p_layers_3_blocks_0_mlp_fc1_weight': 'layers.3.blocks.0.mlp.fc1.weight', 'p_layers_3_blocks_0_mlp_fc1_bias': 'layers.3.blocks.0.mlp.fc1.bias', 'p_layers_3_blocks_0_mlp_fc2_weight': 'layers.3.blocks.0.mlp.fc2.weight', 'p_layers_3_blocks_0_mlp_fc2_bias': 'layers.3.blocks.0.mlp.fc2.bias', 'p_layers_3_blocks_1_norm1_weight': 'layers.3.blocks.1.norm1.weight', 'p_layers_3_blocks_1_norm1_bias': 'layers.3.blocks.1.norm1.bias', 'p_layers_3_blocks_1_spatial_mlp_weight': 'layers.3.blocks.1.spatial_mlp.weight', 'p_layers_3_blocks_1_spatial_mlp_bias': 'layers.3.blocks.1.spatial_mlp.bias', 'p_layers_3_blocks_1_norm2_weight': 'layers.3.blocks.1.norm2.weight', 'p_layers_3_blocks_1_norm2_bias': 'layers.3.blocks.1.norm2.bias', 'p_layers_3_blocks_1_mlp_fc1_weight': 'layers.3.blocks.1.mlp.fc1.weight', 'p_layers_3_blocks_1_mlp_fc1_bias': 'layers.3.blocks.1.mlp.fc1.bias', 'p_layers_3_blocks_1_mlp_fc2_weight': 'layers.3.blocks.1.mlp.fc2.weight', 'p_layers_3_blocks_1_mlp_fc2_bias': 'layers.3.blocks.1.mlp.fc2.bias', 'p_norm_weight': 'norm.weight', 'p_norm_bias': 'norm.bias', 'p_head_weight': 'head.weight', 'p_head_bias': 'head.bias'}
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
        'p_patch_embed_proj_weight'
        'p_patch_embed_proj_bias'
        'p_patch_embed_norm_weight'
        'p_patch_embed_norm_bias'
        'p_layers_0_blocks_0_norm1_weight'
        'p_layers_0_blocks_0_norm1_bias'
        'p_layers_0_blocks_0_spatial_mlp_weight'
        'p_layers_0_blocks_0_spatial_mlp_bias'
        'p_layers_0_blocks_0_norm2_weight'
        'p_layers_0_blocks_0_norm2_bias'
        'p_layers_0_blocks_0_mlp_fc1_weight'
        'p_layers_0_blocks_0_mlp_fc1_bias'
        'p_layers_0_blocks_0_mlp_fc2_weight'
        'p_layers_0_blocks_0_mlp_fc2_bias'
        'p_layers_0_blocks_1_norm1_weight'
        'p_layers_0_blocks_1_norm1_bias'
        'p_layers_0_blocks_1_spatial_mlp_weight'
        'p_layers_0_blocks_1_spatial_mlp_bias'
        'p_layers_0_blocks_1_norm2_weight'
        'p_layers_0_blocks_1_norm2_bias'
        'p_layers_0_blocks_1_mlp_fc1_weight'
        'p_layers_0_blocks_1_mlp_fc1_bias'
        'p_layers_0_blocks_1_mlp_fc2_weight'
        'p_layers_0_blocks_1_mlp_fc2_bias'
        'p_layers_0_downsample_norm_weight'
        'p_layers_0_downsample_norm_bias'
        'p_layers_0_downsample_reduction_weight'
        'p_layers_1_blocks_0_norm1_weight'
        'p_layers_1_blocks_0_norm1_bias'
        'p_layers_1_blocks_0_spatial_mlp_weight'
        'p_layers_1_blocks_0_spatial_mlp_bias'
        'p_layers_1_blocks_0_norm2_weight'
        'p_layers_1_blocks_0_norm2_bias'
        'p_layers_1_blocks_0_mlp_fc1_weight'
        'p_layers_1_blocks_0_mlp_fc1_bias'
        'p_layers_1_blocks_0_mlp_fc2_weight'
        'p_layers_1_blocks_0_mlp_fc2_bias'
        'p_layers_1_blocks_1_norm1_weight'
        'p_layers_1_blocks_1_norm1_bias'
        'p_layers_1_blocks_1_spatial_mlp_weight'
        'p_layers_1_blocks_1_spatial_mlp_bias'
        'p_layers_1_blocks_1_norm2_weight'
        'p_layers_1_blocks_1_norm2_bias'
        'p_layers_1_blocks_1_mlp_fc1_weight'
        'p_layers_1_blocks_1_mlp_fc1_bias'
        'p_layers_1_blocks_1_mlp_fc2_weight'
        'p_layers_1_blocks_1_mlp_fc2_bias'
        'p_layers_1_downsample_norm_weight'
        'p_layers_1_downsample_norm_bias'
        'p_layers_1_downsample_reduction_weight'
        'p_layers_2_blocks_0_norm1_weight'
        'p_layers_2_blocks_0_norm1_bias'
        'p_layers_2_blocks_0_spatial_mlp_weight'
        'p_layers_2_blocks_0_spatial_mlp_bias'
        'p_layers_2_blocks_0_norm2_weight'
        'p_layers_2_blocks_0_norm2_bias'
        'p_layers_2_blocks_0_mlp_fc1_weight'
        'p_layers_2_blocks_0_mlp_fc1_bias'
        'p_layers_2_blocks_0_mlp_fc2_weight'
        'p_layers_2_blocks_0_mlp_fc2_bias'
        'p_layers_2_blocks_1_norm1_weight'
        'p_layers_2_blocks_1_norm1_bias'
        'p_layers_2_blocks_1_spatial_mlp_weight'
        'p_layers_2_blocks_1_spatial_mlp_bias'
        'p_layers_2_blocks_1_norm2_weight'
        'p_layers_2_blocks_1_norm2_bias'
        'p_layers_2_blocks_1_mlp_fc1_weight'
        'p_layers_2_blocks_1_mlp_fc1_bias'
        'p_layers_2_blocks_1_mlp_fc2_weight'
        'p_layers_2_blocks_1_mlp_fc2_bias'
        'p_layers_2_blocks_2_norm1_weight'
        'p_layers_2_blocks_2_norm1_bias'
        'p_layers_2_blocks_2_spatial_mlp_weight'
        'p_layers_2_blocks_2_spatial_mlp_bias'
        'p_layers_2_blocks_2_norm2_weight'
        'p_layers_2_blocks_2_norm2_bias'
        'p_layers_2_blocks_2_mlp_fc1_weight'
        'p_layers_2_blocks_2_mlp_fc1_bias'
        'p_layers_2_blocks_2_mlp_fc2_weight'
        'p_layers_2_blocks_2_mlp_fc2_bias'
        'p_layers_2_blocks_3_norm1_weight'
        'p_layers_2_blocks_3_norm1_bias'
        'p_layers_2_blocks_3_spatial_mlp_weight'
        'p_layers_2_blocks_3_spatial_mlp_bias'
        'p_layers_2_blocks_3_norm2_weight'
        'p_layers_2_blocks_3_norm2_bias'
        'p_layers_2_blocks_3_mlp_fc1_weight'
        'p_layers_2_blocks_3_mlp_fc1_bias'
        'p_layers_2_blocks_3_mlp_fc2_weight'
        'p_layers_2_blocks_3_mlp_fc2_bias'
        'p_layers_2_blocks_4_norm1_weight'
        'p_layers_2_blocks_4_norm1_bias'
        'p_layers_2_blocks_4_spatial_mlp_weight'
        'p_layers_2_blocks_4_spatial_mlp_bias'
        'p_layers_2_blocks_4_norm2_weight'
        'p_layers_2_blocks_4_norm2_bias'
        'p_layers_2_blocks_4_mlp_fc1_weight'
        'p_layers_2_blocks_4_mlp_fc1_bias'
        'p_layers_2_blocks_4_mlp_fc2_weight'
        'p_layers_2_blocks_4_mlp_fc2_bias'
        'p_layers_2_blocks_5_norm1_weight'
        'p_layers_2_blocks_5_norm1_bias'
        'p_layers_2_blocks_5_spatial_mlp_weight'
        'p_layers_2_blocks_5_spatial_mlp_bias'
        'p_layers_2_blocks_5_norm2_weight'
        'p_layers_2_blocks_5_norm2_bias'
        'p_layers_2_blocks_5_mlp_fc1_weight'
        'p_layers_2_blocks_5_mlp_fc1_bias'
        'p_layers_2_blocks_5_mlp_fc2_weight'
        'p_layers_2_blocks_5_mlp_fc2_bias'
        'p_layers_2_downsample_norm_weight'
        'p_layers_2_downsample_norm_bias'
        'p_layers_2_downsample_reduction_weight'
        'p_layers_3_blocks_0_norm1_weight'
        'p_layers_3_blocks_0_norm1_bias'
        'p_layers_3_blocks_0_spatial_mlp_weight'
        'p_layers_3_blocks_0_spatial_mlp_bias'
        'p_layers_3_blocks_0_norm2_weight'
        'p_layers_3_blocks_0_norm2_bias'
        'p_layers_3_blocks_0_mlp_fc1_weight'
        'p_layers_3_blocks_0_mlp_fc1_bias'
        'p_layers_3_blocks_0_mlp_fc2_weight'
        'p_layers_3_blocks_0_mlp_fc2_bias'
        'p_layers_3_blocks_1_norm1_weight'
        'p_layers_3_blocks_1_norm1_bias'
        'p_layers_3_blocks_1_spatial_mlp_weight'
        'p_layers_3_blocks_1_spatial_mlp_bias'
        'p_layers_3_blocks_1_norm2_weight'
        'p_layers_3_blocks_1_norm2_bias'
        'p_layers_3_blocks_1_mlp_fc1_weight'
        'p_layers_3_blocks_1_mlp_fc1_bias'
        'p_layers_3_blocks_1_mlp_fc2_weight'
        'p_layers_3_blocks_1_mlp_fc2_bias'
        'p_norm_weight'
        'p_norm_bias'
        'p_head_weight'
        'p_head_bias'
        'x'
    """
    p_patch_embed_proj_weight = ph['p_patch_embed_proj_weight']
    p_patch_embed_proj_bias = ph['p_patch_embed_proj_bias']
    p_patch_embed_norm_weight = ph['p_patch_embed_norm_weight']
    p_patch_embed_norm_bias = ph['p_patch_embed_norm_bias']
    p_layers_0_blocks_0_norm1_weight = ph['p_layers_0_blocks_0_norm1_weight']
    p_layers_0_blocks_0_norm1_bias = ph['p_layers_0_blocks_0_norm1_bias']
    p_layers_0_blocks_0_spatial_mlp_weight = ph['p_layers_0_blocks_0_spatial_mlp_weight']
    p_layers_0_blocks_0_spatial_mlp_bias = ph['p_layers_0_blocks_0_spatial_mlp_bias']
    p_layers_0_blocks_0_norm2_weight = ph['p_layers_0_blocks_0_norm2_weight']
    p_layers_0_blocks_0_norm2_bias = ph['p_layers_0_blocks_0_norm2_bias']
    p_layers_0_blocks_0_mlp_fc1_weight = ph['p_layers_0_blocks_0_mlp_fc1_weight']
    p_layers_0_blocks_0_mlp_fc1_bias = ph['p_layers_0_blocks_0_mlp_fc1_bias']
    p_layers_0_blocks_0_mlp_fc2_weight = ph['p_layers_0_blocks_0_mlp_fc2_weight']
    p_layers_0_blocks_0_mlp_fc2_bias = ph['p_layers_0_blocks_0_mlp_fc2_bias']
    p_layers_0_blocks_1_norm1_weight = ph['p_layers_0_blocks_1_norm1_weight']
    p_layers_0_blocks_1_norm1_bias = ph['p_layers_0_blocks_1_norm1_bias']
    p_layers_0_blocks_1_spatial_mlp_weight = ph['p_layers_0_blocks_1_spatial_mlp_weight']
    p_layers_0_blocks_1_spatial_mlp_bias = ph['p_layers_0_blocks_1_spatial_mlp_bias']
    p_layers_0_blocks_1_norm2_weight = ph['p_layers_0_blocks_1_norm2_weight']
    p_layers_0_blocks_1_norm2_bias = ph['p_layers_0_blocks_1_norm2_bias']
    p_layers_0_blocks_1_mlp_fc1_weight = ph['p_layers_0_blocks_1_mlp_fc1_weight']
    p_layers_0_blocks_1_mlp_fc1_bias = ph['p_layers_0_blocks_1_mlp_fc1_bias']
    p_layers_0_blocks_1_mlp_fc2_weight = ph['p_layers_0_blocks_1_mlp_fc2_weight']
    p_layers_0_blocks_1_mlp_fc2_bias = ph['p_layers_0_blocks_1_mlp_fc2_bias']
    p_layers_0_downsample_norm_weight = ph['p_layers_0_downsample_norm_weight']
    p_layers_0_downsample_norm_bias = ph['p_layers_0_downsample_norm_bias']
    p_layers_0_downsample_reduction_weight = ph['p_layers_0_downsample_reduction_weight']
    p_layers_1_blocks_0_norm1_weight = ph['p_layers_1_blocks_0_norm1_weight']
    p_layers_1_blocks_0_norm1_bias = ph['p_layers_1_blocks_0_norm1_bias']
    p_layers_1_blocks_0_spatial_mlp_weight = ph['p_layers_1_blocks_0_spatial_mlp_weight']
    p_layers_1_blocks_0_spatial_mlp_bias = ph['p_layers_1_blocks_0_spatial_mlp_bias']
    p_layers_1_blocks_0_norm2_weight = ph['p_layers_1_blocks_0_norm2_weight']
    p_layers_1_blocks_0_norm2_bias = ph['p_layers_1_blocks_0_norm2_bias']
    p_layers_1_blocks_0_mlp_fc1_weight = ph['p_layers_1_blocks_0_mlp_fc1_weight']
    p_layers_1_blocks_0_mlp_fc1_bias = ph['p_layers_1_blocks_0_mlp_fc1_bias']
    p_layers_1_blocks_0_mlp_fc2_weight = ph['p_layers_1_blocks_0_mlp_fc2_weight']
    p_layers_1_blocks_0_mlp_fc2_bias = ph['p_layers_1_blocks_0_mlp_fc2_bias']
    p_layers_1_blocks_1_norm1_weight = ph['p_layers_1_blocks_1_norm1_weight']
    p_layers_1_blocks_1_norm1_bias = ph['p_layers_1_blocks_1_norm1_bias']
    p_layers_1_blocks_1_spatial_mlp_weight = ph['p_layers_1_blocks_1_spatial_mlp_weight']
    p_layers_1_blocks_1_spatial_mlp_bias = ph['p_layers_1_blocks_1_spatial_mlp_bias']
    p_layers_1_blocks_1_norm2_weight = ph['p_layers_1_blocks_1_norm2_weight']
    p_layers_1_blocks_1_norm2_bias = ph['p_layers_1_blocks_1_norm2_bias']
    p_layers_1_blocks_1_mlp_fc1_weight = ph['p_layers_1_blocks_1_mlp_fc1_weight']
    p_layers_1_blocks_1_mlp_fc1_bias = ph['p_layers_1_blocks_1_mlp_fc1_bias']
    p_layers_1_blocks_1_mlp_fc2_weight = ph['p_layers_1_blocks_1_mlp_fc2_weight']
    p_layers_1_blocks_1_mlp_fc2_bias = ph['p_layers_1_blocks_1_mlp_fc2_bias']
    p_layers_1_downsample_norm_weight = ph['p_layers_1_downsample_norm_weight']
    p_layers_1_downsample_norm_bias = ph['p_layers_1_downsample_norm_bias']
    p_layers_1_downsample_reduction_weight = ph['p_layers_1_downsample_reduction_weight']
    p_layers_2_blocks_0_norm1_weight = ph['p_layers_2_blocks_0_norm1_weight']
    p_layers_2_blocks_0_norm1_bias = ph['p_layers_2_blocks_0_norm1_bias']
    p_layers_2_blocks_0_spatial_mlp_weight = ph['p_layers_2_blocks_0_spatial_mlp_weight']
    p_layers_2_blocks_0_spatial_mlp_bias = ph['p_layers_2_blocks_0_spatial_mlp_bias']
    p_layers_2_blocks_0_norm2_weight = ph['p_layers_2_blocks_0_norm2_weight']
    p_layers_2_blocks_0_norm2_bias = ph['p_layers_2_blocks_0_norm2_bias']
    p_layers_2_blocks_0_mlp_fc1_weight = ph['p_layers_2_blocks_0_mlp_fc1_weight']
    p_layers_2_blocks_0_mlp_fc1_bias = ph['p_layers_2_blocks_0_mlp_fc1_bias']
    p_layers_2_blocks_0_mlp_fc2_weight = ph['p_layers_2_blocks_0_mlp_fc2_weight']
    p_layers_2_blocks_0_mlp_fc2_bias = ph['p_layers_2_blocks_0_mlp_fc2_bias']
    p_layers_2_blocks_1_norm1_weight = ph['p_layers_2_blocks_1_norm1_weight']
    p_layers_2_blocks_1_norm1_bias = ph['p_layers_2_blocks_1_norm1_bias']
    p_layers_2_blocks_1_spatial_mlp_weight = ph['p_layers_2_blocks_1_spatial_mlp_weight']
    p_layers_2_blocks_1_spatial_mlp_bias = ph['p_layers_2_blocks_1_spatial_mlp_bias']
    p_layers_2_blocks_1_norm2_weight = ph['p_layers_2_blocks_1_norm2_weight']
    p_layers_2_blocks_1_norm2_bias = ph['p_layers_2_blocks_1_norm2_bias']
    p_layers_2_blocks_1_mlp_fc1_weight = ph['p_layers_2_blocks_1_mlp_fc1_weight']
    p_layers_2_blocks_1_mlp_fc1_bias = ph['p_layers_2_blocks_1_mlp_fc1_bias']
    p_layers_2_blocks_1_mlp_fc2_weight = ph['p_layers_2_blocks_1_mlp_fc2_weight']
    p_layers_2_blocks_1_mlp_fc2_bias = ph['p_layers_2_blocks_1_mlp_fc2_bias']
    p_layers_2_blocks_2_norm1_weight = ph['p_layers_2_blocks_2_norm1_weight']
    p_layers_2_blocks_2_norm1_bias = ph['p_layers_2_blocks_2_norm1_bias']
    p_layers_2_blocks_2_spatial_mlp_weight = ph['p_layers_2_blocks_2_spatial_mlp_weight']
    p_layers_2_blocks_2_spatial_mlp_bias = ph['p_layers_2_blocks_2_spatial_mlp_bias']
    p_layers_2_blocks_2_norm2_weight = ph['p_layers_2_blocks_2_norm2_weight']
    p_layers_2_blocks_2_norm2_bias = ph['p_layers_2_blocks_2_norm2_bias']
    p_layers_2_blocks_2_mlp_fc1_weight = ph['p_layers_2_blocks_2_mlp_fc1_weight']
    p_layers_2_blocks_2_mlp_fc1_bias = ph['p_layers_2_blocks_2_mlp_fc1_bias']
    p_layers_2_blocks_2_mlp_fc2_weight = ph['p_layers_2_blocks_2_mlp_fc2_weight']
    p_layers_2_blocks_2_mlp_fc2_bias = ph['p_layers_2_blocks_2_mlp_fc2_bias']
    p_layers_2_blocks_3_norm1_weight = ph['p_layers_2_blocks_3_norm1_weight']
    p_layers_2_blocks_3_norm1_bias = ph['p_layers_2_blocks_3_norm1_bias']
    p_layers_2_blocks_3_spatial_mlp_weight = ph['p_layers_2_blocks_3_spatial_mlp_weight']
    p_layers_2_blocks_3_spatial_mlp_bias = ph['p_layers_2_blocks_3_spatial_mlp_bias']
    p_layers_2_blocks_3_norm2_weight = ph['p_layers_2_blocks_3_norm2_weight']
    p_layers_2_blocks_3_norm2_bias = ph['p_layers_2_blocks_3_norm2_bias']
    p_layers_2_blocks_3_mlp_fc1_weight = ph['p_layers_2_blocks_3_mlp_fc1_weight']
    p_layers_2_blocks_3_mlp_fc1_bias = ph['p_layers_2_blocks_3_mlp_fc1_bias']
    p_layers_2_blocks_3_mlp_fc2_weight = ph['p_layers_2_blocks_3_mlp_fc2_weight']
    p_layers_2_blocks_3_mlp_fc2_bias = ph['p_layers_2_blocks_3_mlp_fc2_bias']
    p_layers_2_blocks_4_norm1_weight = ph['p_layers_2_blocks_4_norm1_weight']
    p_layers_2_blocks_4_norm1_bias = ph['p_layers_2_blocks_4_norm1_bias']
    p_layers_2_blocks_4_spatial_mlp_weight = ph['p_layers_2_blocks_4_spatial_mlp_weight']
    p_layers_2_blocks_4_spatial_mlp_bias = ph['p_layers_2_blocks_4_spatial_mlp_bias']
    p_layers_2_blocks_4_norm2_weight = ph['p_layers_2_blocks_4_norm2_weight']
    p_layers_2_blocks_4_norm2_bias = ph['p_layers_2_blocks_4_norm2_bias']
    p_layers_2_blocks_4_mlp_fc1_weight = ph['p_layers_2_blocks_4_mlp_fc1_weight']
    p_layers_2_blocks_4_mlp_fc1_bias = ph['p_layers_2_blocks_4_mlp_fc1_bias']
    p_layers_2_blocks_4_mlp_fc2_weight = ph['p_layers_2_blocks_4_mlp_fc2_weight']
    p_layers_2_blocks_4_mlp_fc2_bias = ph['p_layers_2_blocks_4_mlp_fc2_bias']
    p_layers_2_blocks_5_norm1_weight = ph['p_layers_2_blocks_5_norm1_weight']
    p_layers_2_blocks_5_norm1_bias = ph['p_layers_2_blocks_5_norm1_bias']
    p_layers_2_blocks_5_spatial_mlp_weight = ph['p_layers_2_blocks_5_spatial_mlp_weight']
    p_layers_2_blocks_5_spatial_mlp_bias = ph['p_layers_2_blocks_5_spatial_mlp_bias']
    p_layers_2_blocks_5_norm2_weight = ph['p_layers_2_blocks_5_norm2_weight']
    p_layers_2_blocks_5_norm2_bias = ph['p_layers_2_blocks_5_norm2_bias']
    p_layers_2_blocks_5_mlp_fc1_weight = ph['p_layers_2_blocks_5_mlp_fc1_weight']
    p_layers_2_blocks_5_mlp_fc1_bias = ph['p_layers_2_blocks_5_mlp_fc1_bias']
    p_layers_2_blocks_5_mlp_fc2_weight = ph['p_layers_2_blocks_5_mlp_fc2_weight']
    p_layers_2_blocks_5_mlp_fc2_bias = ph['p_layers_2_blocks_5_mlp_fc2_bias']
    p_layers_2_downsample_norm_weight = ph['p_layers_2_downsample_norm_weight']
    p_layers_2_downsample_norm_bias = ph['p_layers_2_downsample_norm_bias']
    p_layers_2_downsample_reduction_weight = ph['p_layers_2_downsample_reduction_weight']
    p_layers_3_blocks_0_norm1_weight = ph['p_layers_3_blocks_0_norm1_weight']
    p_layers_3_blocks_0_norm1_bias = ph['p_layers_3_blocks_0_norm1_bias']
    p_layers_3_blocks_0_spatial_mlp_weight = ph['p_layers_3_blocks_0_spatial_mlp_weight']
    p_layers_3_blocks_0_spatial_mlp_bias = ph['p_layers_3_blocks_0_spatial_mlp_bias']
    p_layers_3_blocks_0_norm2_weight = ph['p_layers_3_blocks_0_norm2_weight']
    p_layers_3_blocks_0_norm2_bias = ph['p_layers_3_blocks_0_norm2_bias']
    p_layers_3_blocks_0_mlp_fc1_weight = ph['p_layers_3_blocks_0_mlp_fc1_weight']
    p_layers_3_blocks_0_mlp_fc1_bias = ph['p_layers_3_blocks_0_mlp_fc1_bias']
    p_layers_3_blocks_0_mlp_fc2_weight = ph['p_layers_3_blocks_0_mlp_fc2_weight']
    p_layers_3_blocks_0_mlp_fc2_bias = ph['p_layers_3_blocks_0_mlp_fc2_bias']
    p_layers_3_blocks_1_norm1_weight = ph['p_layers_3_blocks_1_norm1_weight']
    p_layers_3_blocks_1_norm1_bias = ph['p_layers_3_blocks_1_norm1_bias']
    p_layers_3_blocks_1_spatial_mlp_weight = ph['p_layers_3_blocks_1_spatial_mlp_weight']
    p_layers_3_blocks_1_spatial_mlp_bias = ph['p_layers_3_blocks_1_spatial_mlp_bias']
    p_layers_3_blocks_1_norm2_weight = ph['p_layers_3_blocks_1_norm2_weight']
    p_layers_3_blocks_1_norm2_bias = ph['p_layers_3_blocks_1_norm2_bias']
    p_layers_3_blocks_1_mlp_fc1_weight = ph['p_layers_3_blocks_1_mlp_fc1_weight']
    p_layers_3_blocks_1_mlp_fc1_bias = ph['p_layers_3_blocks_1_mlp_fc1_bias']
    p_layers_3_blocks_1_mlp_fc2_weight = ph['p_layers_3_blocks_1_mlp_fc2_weight']
    p_layers_3_blocks_1_mlp_fc2_bias = ph['p_layers_3_blocks_1_mlp_fc2_bias']
    p_norm_weight = ph['p_norm_weight']
    p_norm_bias = ph['p_norm_bias']
    p_head_weight = ph['p_head_weight']
    p_head_bias = ph['p_head_bias']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_patch_embed_proj_weight, p_patch_embed_proj_bias, [4, 4])
    flatten = torch.ops.aten.flatten.using_ints(conv2d, 2)
    transpose = torch.ops.aten.transpose.int(flatten, 1, 2)
    layer_norm = torch.ops.aten.layer_norm.default(transpose, [96], p_patch_embed_norm_weight, p_patch_embed_norm_bias)
    dropout = torch.ops.aten.dropout.default(layer_norm, 0.0, True)
    layer_norm_1 = torch.ops.aten.layer_norm.default(dropout, [96], p_layers_0_blocks_0_norm1_weight, p_layers_0_blocks_0_norm1_bias)
    view = torch.ops.aten.view.default(layer_norm_1, [10, 56, 56, 96])
    view_1 = torch.ops.aten.view.default(view, [10, 8, 7, 8, 7, 96])
    permute = torch.ops.aten.permute.default(view_1, [0, 1, 3, 2, 4, 5])
    contiguous = torch.ops.aten.contiguous.default(permute)
    view_2 = torch.ops.aten.view.default(contiguous, [-1, 7, 7, 96])
    view_3 = torch.ops.aten.view.default(view_2, [-1, 49, 96])
    view_4 = torch.ops.aten.view.default(view_3, [-1, 49, 3, 32])
    transpose_1 = torch.ops.aten.transpose.int(view_4, 1, 2)
    reshape = torch.ops.aten.reshape.default(transpose_1, [-1, 147, 32])
    conv1d = torch.ops.aten.conv1d.default(reshape, p_layers_0_blocks_0_spatial_mlp_weight, p_layers_0_blocks_0_spatial_mlp_bias, [1], [0], [1], 3)
    view_5 = torch.ops.aten.view.default(conv1d, [-1, 3, 49, 32])
    transpose_2 = torch.ops.aten.transpose.int(view_5, 1, 2)
    reshape_1 = torch.ops.aten.reshape.default(transpose_2, [-1, 49, 96])
    reshape_2 = torch.ops.aten.reshape.default(reshape_1, [-1, 7, 7, 96])
    view_6 = torch.ops.aten.view.default(reshape_2, [10, 8, 8, 7, 7, -1])
    permute_1 = torch.ops.aten.permute.default(view_6, [0, 1, 3, 2, 4, 5])
    contiguous_1 = torch.ops.aten.contiguous.default(permute_1)
    view_7 = torch.ops.aten.view.default(contiguous_1, [10, 56, 56, -1])
    view_8 = torch.ops.aten.view.default(view_7, [10, 3136, 96])
    add = torch.ops.aten.add.Tensor(dropout, view_8)
    layer_norm_2 = torch.ops.aten.layer_norm.default(add, [96], p_layers_0_blocks_0_norm2_weight, p_layers_0_blocks_0_norm2_bias)
    linear = torch.ops.aten.linear.default(layer_norm_2, p_layers_0_blocks_0_mlp_fc1_weight, p_layers_0_blocks_0_mlp_fc1_bias)
    gelu = torch.ops.aten.gelu.default(linear)
    dropout_1 = torch.ops.aten.dropout.default(gelu, 0.0, True)
    linear_1 = torch.ops.aten.linear.default(dropout_1, p_layers_0_blocks_0_mlp_fc2_weight, p_layers_0_blocks_0_mlp_fc2_bias)
    dropout_2 = torch.ops.aten.dropout.default(linear_1, 0.0, True)
    add_1 = torch.ops.aten.add.Tensor(add, dropout_2)
    layer_norm_3 = torch.ops.aten.layer_norm.default(add_1, [96], p_layers_0_blocks_1_norm1_weight, p_layers_0_blocks_1_norm1_bias)
    view_9 = torch.ops.aten.view.default(layer_norm_3, [10, 56, 56, 96])
    pad = torch.ops.aten.pad.default(view_9, [0, 0, 4, 3, 4, 3], 'constant', 0.0)
    view_10 = torch.ops.aten.view.default(pad, [10, 9, 7, 9, 7, 96])
    permute_2 = torch.ops.aten.permute.default(view_10, [0, 1, 3, 2, 4, 5])
    contiguous_2 = torch.ops.aten.contiguous.default(permute_2)
    view_11 = torch.ops.aten.view.default(contiguous_2, [-1, 7, 7, 96])
    view_12 = torch.ops.aten.view.default(view_11, [-1, 49, 96])
    view_13 = torch.ops.aten.view.default(view_12, [-1, 49, 3, 32])
    transpose_3 = torch.ops.aten.transpose.int(view_13, 1, 2)
    reshape_3 = torch.ops.aten.reshape.default(transpose_3, [-1, 147, 32])
    conv1d_1 = torch.ops.aten.conv1d.default(reshape_3, p_layers_0_blocks_1_spatial_mlp_weight, p_layers_0_blocks_1_spatial_mlp_bias, [1], [0], [1], 3)
    view_14 = torch.ops.aten.view.default(conv1d_1, [-1, 3, 49, 32])
    transpose_4 = torch.ops.aten.transpose.int(view_14, 1, 2)
    reshape_4 = torch.ops.aten.reshape.default(transpose_4, [-1, 49, 96])
    reshape_5 = torch.ops.aten.reshape.default(reshape_4, [-1, 7, 7, 96])
    view_15 = torch.ops.aten.view.default(reshape_5, [10, 9, 9, 7, 7, -1])
    permute_3 = torch.ops.aten.permute.default(view_15, [0, 1, 3, 2, 4, 5])
    contiguous_3 = torch.ops.aten.contiguous.default(permute_3)
    view_16 = torch.ops.aten.view.default(contiguous_3, [10, 63, 63, -1])
    slice_1 = torch.ops.aten.slice.Tensor(view_16, 0, 0, 9223372036854775807)
    slice_2 = torch.ops.aten.slice.Tensor(slice_1, 1, 4, -3)
    slice_3 = torch.ops.aten.slice.Tensor(slice_2, 2, 4, -3)
    slice_4 = torch.ops.aten.slice.Tensor(slice_3, 3, 0, 9223372036854775807)
    contiguous_4 = torch.ops.aten.contiguous.default(slice_4)
    view_17 = torch.ops.aten.view.default(contiguous_4, [10, 3136, 96])
    add_2 = torch.ops.aten.add.Tensor(add_1, view_17)
    layer_norm_4 = torch.ops.aten.layer_norm.default(add_2, [96], p_layers_0_blocks_1_norm2_weight, p_layers_0_blocks_1_norm2_bias)
    linear_2 = torch.ops.aten.linear.default(layer_norm_4, p_layers_0_blocks_1_mlp_fc1_weight, p_layers_0_blocks_1_mlp_fc1_bias)
    gelu_1 = torch.ops.aten.gelu.default(linear_2)
    dropout_3 = torch.ops.aten.dropout.default(gelu_1, 0.0, True)
    linear_3 = torch.ops.aten.linear.default(dropout_3, p_layers_0_blocks_1_mlp_fc2_weight, p_layers_0_blocks_1_mlp_fc2_bias)
    dropout_4 = torch.ops.aten.dropout.default(linear_3, 0.0, True)
    add_3 = torch.ops.aten.add.Tensor(add_2, dropout_4)
    view_18 = torch.ops.aten.view.default(add_3, [10, 56, 56, 96])
    slice_5 = torch.ops.aten.slice.Tensor(view_18, 0, 0, 9223372036854775807)
    slice_6 = torch.ops.aten.slice.Tensor(slice_5, 1, 0, 9223372036854775807, 2)
    slice_7 = torch.ops.aten.slice.Tensor(slice_6, 2, 0, 9223372036854775807, 2)
    slice_8 = torch.ops.aten.slice.Tensor(slice_7, 3, 0, 9223372036854775807)
    slice_9 = torch.ops.aten.slice.Tensor(view_18, 0, 0, 9223372036854775807)
    slice_10 = torch.ops.aten.slice.Tensor(slice_9, 1, 1, 9223372036854775807, 2)
    slice_11 = torch.ops.aten.slice.Tensor(slice_10, 2, 0, 9223372036854775807, 2)
    slice_12 = torch.ops.aten.slice.Tensor(slice_11, 3, 0, 9223372036854775807)
    slice_13 = torch.ops.aten.slice.Tensor(view_18, 0, 0, 9223372036854775807)
    slice_14 = torch.ops.aten.slice.Tensor(slice_13, 1, 0, 9223372036854775807, 2)
    slice_15 = torch.ops.aten.slice.Tensor(slice_14, 2, 1, 9223372036854775807, 2)
    slice_16 = torch.ops.aten.slice.Tensor(slice_15, 3, 0, 9223372036854775807)
    slice_17 = torch.ops.aten.slice.Tensor(view_18, 0, 0, 9223372036854775807)
    slice_18 = torch.ops.aten.slice.Tensor(slice_17, 1, 1, 9223372036854775807, 2)
    slice_19 = torch.ops.aten.slice.Tensor(slice_18, 2, 1, 9223372036854775807, 2)
    slice_20 = torch.ops.aten.slice.Tensor(slice_19, 3, 0, 9223372036854775807)
    cat = torch.ops.aten.cat.default([slice_8, slice_12, slice_16, slice_20], -1)
    view_19 = torch.ops.aten.view.default(cat, [10, -1, 384])
    layer_norm_5 = torch.ops.aten.layer_norm.default(view_19, [384], p_layers_0_downsample_norm_weight, p_layers_0_downsample_norm_bias)
    linear_4 = torch.ops.aten.linear.default(layer_norm_5, p_layers_0_downsample_reduction_weight)
    layer_norm_6 = torch.ops.aten.layer_norm.default(linear_4, [192], p_layers_1_blocks_0_norm1_weight, p_layers_1_blocks_0_norm1_bias)
    view_20 = torch.ops.aten.view.default(layer_norm_6, [10, 28, 28, 192])
    view_21 = torch.ops.aten.view.default(view_20, [10, 4, 7, 4, 7, 192])
    permute_4 = torch.ops.aten.permute.default(view_21, [0, 1, 3, 2, 4, 5])
    contiguous_5 = torch.ops.aten.contiguous.default(permute_4)
    view_22 = torch.ops.aten.view.default(contiguous_5, [-1, 7, 7, 192])
    view_23 = torch.ops.aten.view.default(view_22, [-1, 49, 192])
    view_24 = torch.ops.aten.view.default(view_23, [-1, 49, 6, 32])
    transpose_5 = torch.ops.aten.transpose.int(view_24, 1, 2)
    reshape_6 = torch.ops.aten.reshape.default(transpose_5, [-1, 294, 32])
    conv1d_2 = torch.ops.aten.conv1d.default(reshape_6, p_layers_1_blocks_0_spatial_mlp_weight, p_layers_1_blocks_0_spatial_mlp_bias, [1], [0], [1], 6)
    view_25 = torch.ops.aten.view.default(conv1d_2, [-1, 6, 49, 32])
    transpose_6 = torch.ops.aten.transpose.int(view_25, 1, 2)
    reshape_7 = torch.ops.aten.reshape.default(transpose_6, [-1, 49, 192])
    reshape_8 = torch.ops.aten.reshape.default(reshape_7, [-1, 7, 7, 192])
    view_26 = torch.ops.aten.view.default(reshape_8, [10, 4, 4, 7, 7, -1])
    permute_5 = torch.ops.aten.permute.default(view_26, [0, 1, 3, 2, 4, 5])
    contiguous_6 = torch.ops.aten.contiguous.default(permute_5)
    view_27 = torch.ops.aten.view.default(contiguous_6, [10, 28, 28, -1])
    view_28 = torch.ops.aten.view.default(view_27, [10, 784, 192])
    add_4 = torch.ops.aten.add.Tensor(linear_4, view_28)
    layer_norm_7 = torch.ops.aten.layer_norm.default(add_4, [192], p_layers_1_blocks_0_norm2_weight, p_layers_1_blocks_0_norm2_bias)
    linear_5 = torch.ops.aten.linear.default(layer_norm_7, p_layers_1_blocks_0_mlp_fc1_weight, p_layers_1_blocks_0_mlp_fc1_bias)
    gelu_2 = torch.ops.aten.gelu.default(linear_5)
    dropout_5 = torch.ops.aten.dropout.default(gelu_2, 0.0, True)
    linear_6 = torch.ops.aten.linear.default(dropout_5, p_layers_1_blocks_0_mlp_fc2_weight, p_layers_1_blocks_0_mlp_fc2_bias)
    dropout_6 = torch.ops.aten.dropout.default(linear_6, 0.0, True)
    add_5 = torch.ops.aten.add.Tensor(add_4, dropout_6)
    layer_norm_8 = torch.ops.aten.layer_norm.default(add_5, [192], p_layers_1_blocks_1_norm1_weight, p_layers_1_blocks_1_norm1_bias)
    view_29 = torch.ops.aten.view.default(layer_norm_8, [10, 28, 28, 192])
    pad_1 = torch.ops.aten.pad.default(view_29, [0, 0, 4, 3, 4, 3], 'constant', 0.0)
    view_30 = torch.ops.aten.view.default(pad_1, [10, 5, 7, 5, 7, 192])
    permute_6 = torch.ops.aten.permute.default(view_30, [0, 1, 3, 2, 4, 5])
    contiguous_7 = torch.ops.aten.contiguous.default(permute_6)
    view_31 = torch.ops.aten.view.default(contiguous_7, [-1, 7, 7, 192])
    view_32 = torch.ops.aten.view.default(view_31, [-1, 49, 192])
    view_33 = torch.ops.aten.view.default(view_32, [-1, 49, 6, 32])
    transpose_7 = torch.ops.aten.transpose.int(view_33, 1, 2)
    reshape_9 = torch.ops.aten.reshape.default(transpose_7, [-1, 294, 32])
    conv1d_3 = torch.ops.aten.conv1d.default(reshape_9, p_layers_1_blocks_1_spatial_mlp_weight, p_layers_1_blocks_1_spatial_mlp_bias, [1], [0], [1], 6)
    view_34 = torch.ops.aten.view.default(conv1d_3, [-1, 6, 49, 32])
    transpose_8 = torch.ops.aten.transpose.int(view_34, 1, 2)
    reshape_10 = torch.ops.aten.reshape.default(transpose_8, [-1, 49, 192])
    reshape_11 = torch.ops.aten.reshape.default(reshape_10, [-1, 7, 7, 192])
    view_35 = torch.ops.aten.view.default(reshape_11, [10, 5, 5, 7, 7, -1])
    permute_7 = torch.ops.aten.permute.default(view_35, [0, 1, 3, 2, 4, 5])
    contiguous_8 = torch.ops.aten.contiguous.default(permute_7)
    view_36 = torch.ops.aten.view.default(contiguous_8, [10, 35, 35, -1])
    slice_21 = torch.ops.aten.slice.Tensor(view_36, 0, 0, 9223372036854775807)
    slice_22 = torch.ops.aten.slice.Tensor(slice_21, 1, 4, -3)
    slice_23 = torch.ops.aten.slice.Tensor(slice_22, 2, 4, -3)
    slice_24 = torch.ops.aten.slice.Tensor(slice_23, 3, 0, 9223372036854775807)
    contiguous_9 = torch.ops.aten.contiguous.default(slice_24)
    view_37 = torch.ops.aten.view.default(contiguous_9, [10, 784, 192])
    add_6 = torch.ops.aten.add.Tensor(add_5, view_37)
    layer_norm_9 = torch.ops.aten.layer_norm.default(add_6, [192], p_layers_1_blocks_1_norm2_weight, p_layers_1_blocks_1_norm2_bias)
    linear_7 = torch.ops.aten.linear.default(layer_norm_9, p_layers_1_blocks_1_mlp_fc1_weight, p_layers_1_blocks_1_mlp_fc1_bias)
    gelu_3 = torch.ops.aten.gelu.default(linear_7)
    dropout_7 = torch.ops.aten.dropout.default(gelu_3, 0.0, True)
    linear_8 = torch.ops.aten.linear.default(dropout_7, p_layers_1_blocks_1_mlp_fc2_weight, p_layers_1_blocks_1_mlp_fc2_bias)
    dropout_8 = torch.ops.aten.dropout.default(linear_8, 0.0, True)
    add_7 = torch.ops.aten.add.Tensor(add_6, dropout_8)
    view_38 = torch.ops.aten.view.default(add_7, [10, 28, 28, 192])
    slice_25 = torch.ops.aten.slice.Tensor(view_38, 0, 0, 9223372036854775807)
    slice_26 = torch.ops.aten.slice.Tensor(slice_25, 1, 0, 9223372036854775807, 2)
    slice_27 = torch.ops.aten.slice.Tensor(slice_26, 2, 0, 9223372036854775807, 2)
    slice_28 = torch.ops.aten.slice.Tensor(slice_27, 3, 0, 9223372036854775807)
    slice_29 = torch.ops.aten.slice.Tensor(view_38, 0, 0, 9223372036854775807)
    slice_30 = torch.ops.aten.slice.Tensor(slice_29, 1, 1, 9223372036854775807, 2)
    slice_31 = torch.ops.aten.slice.Tensor(slice_30, 2, 0, 9223372036854775807, 2)
    slice_32 = torch.ops.aten.slice.Tensor(slice_31, 3, 0, 9223372036854775807)
    slice_33 = torch.ops.aten.slice.Tensor(view_38, 0, 0, 9223372036854775807)
    slice_34 = torch.ops.aten.slice.Tensor(slice_33, 1, 0, 9223372036854775807, 2)
    slice_35 = torch.ops.aten.slice.Tensor(slice_34, 2, 1, 9223372036854775807, 2)
    slice_36 = torch.ops.aten.slice.Tensor(slice_35, 3, 0, 9223372036854775807)
    slice_37 = torch.ops.aten.slice.Tensor(view_38, 0, 0, 9223372036854775807)
    slice_38 = torch.ops.aten.slice.Tensor(slice_37, 1, 1, 9223372036854775807, 2)
    slice_39 = torch.ops.aten.slice.Tensor(slice_38, 2, 1, 9223372036854775807, 2)
    slice_40 = torch.ops.aten.slice.Tensor(slice_39, 3, 0, 9223372036854775807)
    cat_1 = torch.ops.aten.cat.default([slice_28, slice_32, slice_36, slice_40], -1)
    view_39 = torch.ops.aten.view.default(cat_1, [10, -1, 768])
    layer_norm_10 = torch.ops.aten.layer_norm.default(view_39, [768], p_layers_1_downsample_norm_weight, p_layers_1_downsample_norm_bias)
    linear_9 = torch.ops.aten.linear.default(layer_norm_10, p_layers_1_downsample_reduction_weight)
    layer_norm_11 = torch.ops.aten.layer_norm.default(linear_9, [384], p_layers_2_blocks_0_norm1_weight, p_layers_2_blocks_0_norm1_bias)
    view_40 = torch.ops.aten.view.default(layer_norm_11, [10, 14, 14, 384])
    view_41 = torch.ops.aten.view.default(view_40, [10, 2, 7, 2, 7, 384])
    permute_8 = torch.ops.aten.permute.default(view_41, [0, 1, 3, 2, 4, 5])
    contiguous_10 = torch.ops.aten.contiguous.default(permute_8)
    view_42 = torch.ops.aten.view.default(contiguous_10, [-1, 7, 7, 384])
    view_43 = torch.ops.aten.view.default(view_42, [-1, 49, 384])
    view_44 = torch.ops.aten.view.default(view_43, [-1, 49, 12, 32])
    transpose_9 = torch.ops.aten.transpose.int(view_44, 1, 2)
    reshape_12 = torch.ops.aten.reshape.default(transpose_9, [-1, 588, 32])
    conv1d_4 = torch.ops.aten.conv1d.default(reshape_12, p_layers_2_blocks_0_spatial_mlp_weight, p_layers_2_blocks_0_spatial_mlp_bias, [1], [0], [1], 12)
    view_45 = torch.ops.aten.view.default(conv1d_4, [-1, 12, 49, 32])
    transpose_10 = torch.ops.aten.transpose.int(view_45, 1, 2)
    reshape_13 = torch.ops.aten.reshape.default(transpose_10, [-1, 49, 384])
    reshape_14 = torch.ops.aten.reshape.default(reshape_13, [-1, 7, 7, 384])
    view_46 = torch.ops.aten.view.default(reshape_14, [10, 2, 2, 7, 7, -1])
    permute_9 = torch.ops.aten.permute.default(view_46, [0, 1, 3, 2, 4, 5])
    contiguous_11 = torch.ops.aten.contiguous.default(permute_9)
    view_47 = torch.ops.aten.view.default(contiguous_11, [10, 14, 14, -1])
    view_48 = torch.ops.aten.view.default(view_47, [10, 196, 384])
    add_8 = torch.ops.aten.add.Tensor(linear_9, view_48)
    layer_norm_12 = torch.ops.aten.layer_norm.default(add_8, [384], p_layers_2_blocks_0_norm2_weight, p_layers_2_blocks_0_norm2_bias)
    linear_10 = torch.ops.aten.linear.default(layer_norm_12, p_layers_2_blocks_0_mlp_fc1_weight, p_layers_2_blocks_0_mlp_fc1_bias)
    gelu_4 = torch.ops.aten.gelu.default(linear_10)
    dropout_9 = torch.ops.aten.dropout.default(gelu_4, 0.0, True)
    linear_11 = torch.ops.aten.linear.default(dropout_9, p_layers_2_blocks_0_mlp_fc2_weight, p_layers_2_blocks_0_mlp_fc2_bias)
    dropout_10 = torch.ops.aten.dropout.default(linear_11, 0.0, True)
    add_9 = torch.ops.aten.add.Tensor(add_8, dropout_10)
    layer_norm_13 = torch.ops.aten.layer_norm.default(add_9, [384], p_layers_2_blocks_1_norm1_weight, p_layers_2_blocks_1_norm1_bias)
    view_49 = torch.ops.aten.view.default(layer_norm_13, [10, 14, 14, 384])
    pad_2 = torch.ops.aten.pad.default(view_49, [0, 0, 4, 3, 4, 3], 'constant', 0.0)
    view_50 = torch.ops.aten.view.default(pad_2, [10, 3, 7, 3, 7, 384])
    permute_10 = torch.ops.aten.permute.default(view_50, [0, 1, 3, 2, 4, 5])
    contiguous_12 = torch.ops.aten.contiguous.default(permute_10)
    view_51 = torch.ops.aten.view.default(contiguous_12, [-1, 7, 7, 384])
    view_52 = torch.ops.aten.view.default(view_51, [-1, 49, 384])
    view_53 = torch.ops.aten.view.default(view_52, [-1, 49, 12, 32])
    transpose_11 = torch.ops.aten.transpose.int(view_53, 1, 2)
    reshape_15 = torch.ops.aten.reshape.default(transpose_11, [-1, 588, 32])
    conv1d_5 = torch.ops.aten.conv1d.default(reshape_15, p_layers_2_blocks_1_spatial_mlp_weight, p_layers_2_blocks_1_spatial_mlp_bias, [1], [0], [1], 12)
    view_54 = torch.ops.aten.view.default(conv1d_5, [-1, 12, 49, 32])
    transpose_12 = torch.ops.aten.transpose.int(view_54, 1, 2)
    reshape_16 = torch.ops.aten.reshape.default(transpose_12, [-1, 49, 384])
    reshape_17 = torch.ops.aten.reshape.default(reshape_16, [-1, 7, 7, 384])
    view_55 = torch.ops.aten.view.default(reshape_17, [10, 3, 3, 7, 7, -1])
    permute_11 = torch.ops.aten.permute.default(view_55, [0, 1, 3, 2, 4, 5])
    contiguous_13 = torch.ops.aten.contiguous.default(permute_11)
    view_56 = torch.ops.aten.view.default(contiguous_13, [10, 21, 21, -1])
    slice_41 = torch.ops.aten.slice.Tensor(view_56, 0, 0, 9223372036854775807)
    slice_42 = torch.ops.aten.slice.Tensor(slice_41, 1, 4, -3)
    slice_43 = torch.ops.aten.slice.Tensor(slice_42, 2, 4, -3)
    slice_44 = torch.ops.aten.slice.Tensor(slice_43, 3, 0, 9223372036854775807)
    contiguous_14 = torch.ops.aten.contiguous.default(slice_44)
    view_57 = torch.ops.aten.view.default(contiguous_14, [10, 196, 384])
    add_10 = torch.ops.aten.add.Tensor(add_9, view_57)
    layer_norm_14 = torch.ops.aten.layer_norm.default(add_10, [384], p_layers_2_blocks_1_norm2_weight, p_layers_2_blocks_1_norm2_bias)
    linear_12 = torch.ops.aten.linear.default(layer_norm_14, p_layers_2_blocks_1_mlp_fc1_weight, p_layers_2_blocks_1_mlp_fc1_bias)
    gelu_5 = torch.ops.aten.gelu.default(linear_12)
    dropout_11 = torch.ops.aten.dropout.default(gelu_5, 0.0, True)
    linear_13 = torch.ops.aten.linear.default(dropout_11, p_layers_2_blocks_1_mlp_fc2_weight, p_layers_2_blocks_1_mlp_fc2_bias)
    dropout_12 = torch.ops.aten.dropout.default(linear_13, 0.0, True)
    add_11 = torch.ops.aten.add.Tensor(add_10, dropout_12)
    layer_norm_15 = torch.ops.aten.layer_norm.default(add_11, [384], p_layers_2_blocks_2_norm1_weight, p_layers_2_blocks_2_norm1_bias)
    view_58 = torch.ops.aten.view.default(layer_norm_15, [10, 14, 14, 384])
    view_59 = torch.ops.aten.view.default(view_58, [10, 2, 7, 2, 7, 384])
    permute_12 = torch.ops.aten.permute.default(view_59, [0, 1, 3, 2, 4, 5])
    contiguous_15 = torch.ops.aten.contiguous.default(permute_12)
    view_60 = torch.ops.aten.view.default(contiguous_15, [-1, 7, 7, 384])
    view_61 = torch.ops.aten.view.default(view_60, [-1, 49, 384])
    view_62 = torch.ops.aten.view.default(view_61, [-1, 49, 12, 32])
    transpose_13 = torch.ops.aten.transpose.int(view_62, 1, 2)
    reshape_18 = torch.ops.aten.reshape.default(transpose_13, [-1, 588, 32])
    conv1d_6 = torch.ops.aten.conv1d.default(reshape_18, p_layers_2_blocks_2_spatial_mlp_weight, p_layers_2_blocks_2_spatial_mlp_bias, [1], [0], [1], 12)
    view_63 = torch.ops.aten.view.default(conv1d_6, [-1, 12, 49, 32])
    transpose_14 = torch.ops.aten.transpose.int(view_63, 1, 2)
    reshape_19 = torch.ops.aten.reshape.default(transpose_14, [-1, 49, 384])
    reshape_20 = torch.ops.aten.reshape.default(reshape_19, [-1, 7, 7, 384])
    view_64 = torch.ops.aten.view.default(reshape_20, [10, 2, 2, 7, 7, -1])
    permute_13 = torch.ops.aten.permute.default(view_64, [0, 1, 3, 2, 4, 5])
    contiguous_16 = torch.ops.aten.contiguous.default(permute_13)
    view_65 = torch.ops.aten.view.default(contiguous_16, [10, 14, 14, -1])
    view_66 = torch.ops.aten.view.default(view_65, [10, 196, 384])
    add_12 = torch.ops.aten.add.Tensor(add_11, view_66)
    layer_norm_16 = torch.ops.aten.layer_norm.default(add_12, [384], p_layers_2_blocks_2_norm2_weight, p_layers_2_blocks_2_norm2_bias)
    linear_14 = torch.ops.aten.linear.default(layer_norm_16, p_layers_2_blocks_2_mlp_fc1_weight, p_layers_2_blocks_2_mlp_fc1_bias)
    gelu_6 = torch.ops.aten.gelu.default(linear_14)
    dropout_13 = torch.ops.aten.dropout.default(gelu_6, 0.0, True)
    linear_15 = torch.ops.aten.linear.default(dropout_13, p_layers_2_blocks_2_mlp_fc2_weight, p_layers_2_blocks_2_mlp_fc2_bias)
    dropout_14 = torch.ops.aten.dropout.default(linear_15, 0.0, True)
    add_13 = torch.ops.aten.add.Tensor(add_12, dropout_14)
    layer_norm_17 = torch.ops.aten.layer_norm.default(add_13, [384], p_layers_2_blocks_3_norm1_weight, p_layers_2_blocks_3_norm1_bias)
    view_67 = torch.ops.aten.view.default(layer_norm_17, [10, 14, 14, 384])
    pad_3 = torch.ops.aten.pad.default(view_67, [0, 0, 4, 3, 4, 3], 'constant', 0.0)
    view_68 = torch.ops.aten.view.default(pad_3, [10, 3, 7, 3, 7, 384])
    permute_14 = torch.ops.aten.permute.default(view_68, [0, 1, 3, 2, 4, 5])
    contiguous_17 = torch.ops.aten.contiguous.default(permute_14)
    view_69 = torch.ops.aten.view.default(contiguous_17, [-1, 7, 7, 384])
    view_70 = torch.ops.aten.view.default(view_69, [-1, 49, 384])
    view_71 = torch.ops.aten.view.default(view_70, [-1, 49, 12, 32])
    transpose_15 = torch.ops.aten.transpose.int(view_71, 1, 2)
    reshape_21 = torch.ops.aten.reshape.default(transpose_15, [-1, 588, 32])
    conv1d_7 = torch.ops.aten.conv1d.default(reshape_21, p_layers_2_blocks_3_spatial_mlp_weight, p_layers_2_blocks_3_spatial_mlp_bias, [1], [0], [1], 12)
    view_72 = torch.ops.aten.view.default(conv1d_7, [-1, 12, 49, 32])
    transpose_16 = torch.ops.aten.transpose.int(view_72, 1, 2)
    reshape_22 = torch.ops.aten.reshape.default(transpose_16, [-1, 49, 384])
    reshape_23 = torch.ops.aten.reshape.default(reshape_22, [-1, 7, 7, 384])
    view_73 = torch.ops.aten.view.default(reshape_23, [10, 3, 3, 7, 7, -1])
    permute_15 = torch.ops.aten.permute.default(view_73, [0, 1, 3, 2, 4, 5])
    contiguous_18 = torch.ops.aten.contiguous.default(permute_15)
    view_74 = torch.ops.aten.view.default(contiguous_18, [10, 21, 21, -1])
    slice_45 = torch.ops.aten.slice.Tensor(view_74, 0, 0, 9223372036854775807)
    slice_46 = torch.ops.aten.slice.Tensor(slice_45, 1, 4, -3)
    slice_47 = torch.ops.aten.slice.Tensor(slice_46, 2, 4, -3)
    slice_48 = torch.ops.aten.slice.Tensor(slice_47, 3, 0, 9223372036854775807)
    contiguous_19 = torch.ops.aten.contiguous.default(slice_48)
    view_75 = torch.ops.aten.view.default(contiguous_19, [10, 196, 384])
    add_14 = torch.ops.aten.add.Tensor(add_13, view_75)
    layer_norm_18 = torch.ops.aten.layer_norm.default(add_14, [384], p_layers_2_blocks_3_norm2_weight, p_layers_2_blocks_3_norm2_bias)
    linear_16 = torch.ops.aten.linear.default(layer_norm_18, p_layers_2_blocks_3_mlp_fc1_weight, p_layers_2_blocks_3_mlp_fc1_bias)
    gelu_7 = torch.ops.aten.gelu.default(linear_16)
    dropout_15 = torch.ops.aten.dropout.default(gelu_7, 0.0, True)
    linear_17 = torch.ops.aten.linear.default(dropout_15, p_layers_2_blocks_3_mlp_fc2_weight, p_layers_2_blocks_3_mlp_fc2_bias)
    dropout_16 = torch.ops.aten.dropout.default(linear_17, 0.0, True)
    add_15 = torch.ops.aten.add.Tensor(add_14, dropout_16)
    layer_norm_19 = torch.ops.aten.layer_norm.default(add_15, [384], p_layers_2_blocks_4_norm1_weight, p_layers_2_blocks_4_norm1_bias)
    view_76 = torch.ops.aten.view.default(layer_norm_19, [10, 14, 14, 384])
    view_77 = torch.ops.aten.view.default(view_76, [10, 2, 7, 2, 7, 384])
    permute_16 = torch.ops.aten.permute.default(view_77, [0, 1, 3, 2, 4, 5])
    contiguous_20 = torch.ops.aten.contiguous.default(permute_16)
    view_78 = torch.ops.aten.view.default(contiguous_20, [-1, 7, 7, 384])
    view_79 = torch.ops.aten.view.default(view_78, [-1, 49, 384])
    view_80 = torch.ops.aten.view.default(view_79, [-1, 49, 12, 32])
    transpose_17 = torch.ops.aten.transpose.int(view_80, 1, 2)
    reshape_24 = torch.ops.aten.reshape.default(transpose_17, [-1, 588, 32])
    conv1d_8 = torch.ops.aten.conv1d.default(reshape_24, p_layers_2_blocks_4_spatial_mlp_weight, p_layers_2_blocks_4_spatial_mlp_bias, [1], [0], [1], 12)
    view_81 = torch.ops.aten.view.default(conv1d_8, [-1, 12, 49, 32])
    transpose_18 = torch.ops.aten.transpose.int(view_81, 1, 2)
    reshape_25 = torch.ops.aten.reshape.default(transpose_18, [-1, 49, 384])
    reshape_26 = torch.ops.aten.reshape.default(reshape_25, [-1, 7, 7, 384])
    view_82 = torch.ops.aten.view.default(reshape_26, [10, 2, 2, 7, 7, -1])
    permute_17 = torch.ops.aten.permute.default(view_82, [0, 1, 3, 2, 4, 5])
    contiguous_21 = torch.ops.aten.contiguous.default(permute_17)
    view_83 = torch.ops.aten.view.default(contiguous_21, [10, 14, 14, -1])
    view_84 = torch.ops.aten.view.default(view_83, [10, 196, 384])
    add_16 = torch.ops.aten.add.Tensor(add_15, view_84)
    layer_norm_20 = torch.ops.aten.layer_norm.default(add_16, [384], p_layers_2_blocks_4_norm2_weight, p_layers_2_blocks_4_norm2_bias)
    linear_18 = torch.ops.aten.linear.default(layer_norm_20, p_layers_2_blocks_4_mlp_fc1_weight, p_layers_2_blocks_4_mlp_fc1_bias)
    gelu_8 = torch.ops.aten.gelu.default(linear_18)
    dropout_17 = torch.ops.aten.dropout.default(gelu_8, 0.0, True)
    linear_19 = torch.ops.aten.linear.default(dropout_17, p_layers_2_blocks_4_mlp_fc2_weight, p_layers_2_blocks_4_mlp_fc2_bias)
    dropout_18 = torch.ops.aten.dropout.default(linear_19, 0.0, True)
    add_17 = torch.ops.aten.add.Tensor(add_16, dropout_18)
    layer_norm_21 = torch.ops.aten.layer_norm.default(add_17, [384], p_layers_2_blocks_5_norm1_weight, p_layers_2_blocks_5_norm1_bias)
    view_85 = torch.ops.aten.view.default(layer_norm_21, [10, 14, 14, 384])
    pad_4 = torch.ops.aten.pad.default(view_85, [0, 0, 4, 3, 4, 3], 'constant', 0.0)
    view_86 = torch.ops.aten.view.default(pad_4, [10, 3, 7, 3, 7, 384])
    permute_18 = torch.ops.aten.permute.default(view_86, [0, 1, 3, 2, 4, 5])
    contiguous_22 = torch.ops.aten.contiguous.default(permute_18)
    view_87 = torch.ops.aten.view.default(contiguous_22, [-1, 7, 7, 384])
    view_88 = torch.ops.aten.view.default(view_87, [-1, 49, 384])
    view_89 = torch.ops.aten.view.default(view_88, [-1, 49, 12, 32])
    transpose_19 = torch.ops.aten.transpose.int(view_89, 1, 2)
    reshape_27 = torch.ops.aten.reshape.default(transpose_19, [-1, 588, 32])
    conv1d_9 = torch.ops.aten.conv1d.default(reshape_27, p_layers_2_blocks_5_spatial_mlp_weight, p_layers_2_blocks_5_spatial_mlp_bias, [1], [0], [1], 12)
    view_90 = torch.ops.aten.view.default(conv1d_9, [-1, 12, 49, 32])
    transpose_20 = torch.ops.aten.transpose.int(view_90, 1, 2)
    reshape_28 = torch.ops.aten.reshape.default(transpose_20, [-1, 49, 384])
    reshape_29 = torch.ops.aten.reshape.default(reshape_28, [-1, 7, 7, 384])
    view_91 = torch.ops.aten.view.default(reshape_29, [10, 3, 3, 7, 7, -1])
    permute_19 = torch.ops.aten.permute.default(view_91, [0, 1, 3, 2, 4, 5])
    contiguous_23 = torch.ops.aten.contiguous.default(permute_19)
    view_92 = torch.ops.aten.view.default(contiguous_23, [10, 21, 21, -1])
    slice_49 = torch.ops.aten.slice.Tensor(view_92, 0, 0, 9223372036854775807)
    slice_50 = torch.ops.aten.slice.Tensor(slice_49, 1, 4, -3)
    slice_51 = torch.ops.aten.slice.Tensor(slice_50, 2, 4, -3)
    slice_52 = torch.ops.aten.slice.Tensor(slice_51, 3, 0, 9223372036854775807)
    contiguous_24 = torch.ops.aten.contiguous.default(slice_52)
    view_93 = torch.ops.aten.view.default(contiguous_24, [10, 196, 384])
    add_18 = torch.ops.aten.add.Tensor(add_17, view_93)
    layer_norm_22 = torch.ops.aten.layer_norm.default(add_18, [384], p_layers_2_blocks_5_norm2_weight, p_layers_2_blocks_5_norm2_bias)
    linear_20 = torch.ops.aten.linear.default(layer_norm_22, p_layers_2_blocks_5_mlp_fc1_weight, p_layers_2_blocks_5_mlp_fc1_bias)
    gelu_9 = torch.ops.aten.gelu.default(linear_20)
    dropout_19 = torch.ops.aten.dropout.default(gelu_9, 0.0, True)
    linear_21 = torch.ops.aten.linear.default(dropout_19, p_layers_2_blocks_5_mlp_fc2_weight, p_layers_2_blocks_5_mlp_fc2_bias)
    dropout_20 = torch.ops.aten.dropout.default(linear_21, 0.0, True)
    add_19 = torch.ops.aten.add.Tensor(add_18, dropout_20)
    view_94 = torch.ops.aten.view.default(add_19, [10, 14, 14, 384])
    slice_53 = torch.ops.aten.slice.Tensor(view_94, 0, 0, 9223372036854775807)
    slice_54 = torch.ops.aten.slice.Tensor(slice_53, 1, 0, 9223372036854775807, 2)
    slice_55 = torch.ops.aten.slice.Tensor(slice_54, 2, 0, 9223372036854775807, 2)
    slice_56 = torch.ops.aten.slice.Tensor(slice_55, 3, 0, 9223372036854775807)
    slice_57 = torch.ops.aten.slice.Tensor(view_94, 0, 0, 9223372036854775807)
    slice_58 = torch.ops.aten.slice.Tensor(slice_57, 1, 1, 9223372036854775807, 2)
    slice_59 = torch.ops.aten.slice.Tensor(slice_58, 2, 0, 9223372036854775807, 2)
    slice_60 = torch.ops.aten.slice.Tensor(slice_59, 3, 0, 9223372036854775807)
    slice_61 = torch.ops.aten.slice.Tensor(view_94, 0, 0, 9223372036854775807)
    slice_62 = torch.ops.aten.slice.Tensor(slice_61, 1, 0, 9223372036854775807, 2)
    slice_63 = torch.ops.aten.slice.Tensor(slice_62, 2, 1, 9223372036854775807, 2)
    slice_64 = torch.ops.aten.slice.Tensor(slice_63, 3, 0, 9223372036854775807)
    slice_65 = torch.ops.aten.slice.Tensor(view_94, 0, 0, 9223372036854775807)
    slice_66 = torch.ops.aten.slice.Tensor(slice_65, 1, 1, 9223372036854775807, 2)
    slice_67 = torch.ops.aten.slice.Tensor(slice_66, 2, 1, 9223372036854775807, 2)
    slice_68 = torch.ops.aten.slice.Tensor(slice_67, 3, 0, 9223372036854775807)
    cat_2 = torch.ops.aten.cat.default([slice_56, slice_60, slice_64, slice_68], -1)
    view_95 = torch.ops.aten.view.default(cat_2, [10, -1, 1536])
    layer_norm_23 = torch.ops.aten.layer_norm.default(view_95, [1536], p_layers_2_downsample_norm_weight, p_layers_2_downsample_norm_bias)
    linear_22 = torch.ops.aten.linear.default(layer_norm_23, p_layers_2_downsample_reduction_weight)
    layer_norm_24 = torch.ops.aten.layer_norm.default(linear_22, [768], p_layers_3_blocks_0_norm1_weight, p_layers_3_blocks_0_norm1_bias)
    view_96 = torch.ops.aten.view.default(layer_norm_24, [10, 7, 7, 768])
    view_97 = torch.ops.aten.view.default(view_96, [10, 1, 7, 1, 7, 768])
    permute_20 = torch.ops.aten.permute.default(view_97, [0, 1, 3, 2, 4, 5])
    view_98 = torch.ops.aten.view.default(permute_20, [-1, 7, 7, 768])
    view_99 = torch.ops.aten.view.default(view_98, [-1, 49, 768])
    view_100 = torch.ops.aten.view.default(view_99, [-1, 49, 24, 32])
    transpose_21 = torch.ops.aten.transpose.int(view_100, 1, 2)
    reshape_30 = torch.ops.aten.reshape.default(transpose_21, [-1, 1176, 32])
    conv1d_10 = torch.ops.aten.conv1d.default(reshape_30, p_layers_3_blocks_0_spatial_mlp_weight, p_layers_3_blocks_0_spatial_mlp_bias, [1], [0], [1], 24)
    view_101 = torch.ops.aten.view.default(conv1d_10, [-1, 24, 49, 32])
    transpose_22 = torch.ops.aten.transpose.int(view_101, 1, 2)
    reshape_31 = torch.ops.aten.reshape.default(transpose_22, [-1, 49, 768])
    reshape_32 = torch.ops.aten.reshape.default(reshape_31, [-1, 7, 7, 768])
    view_102 = torch.ops.aten.view.default(reshape_32, [10, 1, 1, 7, 7, -1])
    permute_21 = torch.ops.aten.permute.default(view_102, [0, 1, 3, 2, 4, 5])
    view_103 = torch.ops.aten.view.default(permute_21, [10, 7, 7, -1])
    view_104 = torch.ops.aten.view.default(view_103, [10, 49, 768])
    add_20 = torch.ops.aten.add.Tensor(linear_22, view_104)
    layer_norm_25 = torch.ops.aten.layer_norm.default(add_20, [768], p_layers_3_blocks_0_norm2_weight, p_layers_3_blocks_0_norm2_bias)
    linear_23 = torch.ops.aten.linear.default(layer_norm_25, p_layers_3_blocks_0_mlp_fc1_weight, p_layers_3_blocks_0_mlp_fc1_bias)
    gelu_10 = torch.ops.aten.gelu.default(linear_23)
    dropout_21 = torch.ops.aten.dropout.default(gelu_10, 0.0, True)
    linear_24 = torch.ops.aten.linear.default(dropout_21, p_layers_3_blocks_0_mlp_fc2_weight, p_layers_3_blocks_0_mlp_fc2_bias)
    dropout_22 = torch.ops.aten.dropout.default(linear_24, 0.0, True)
    add_21 = torch.ops.aten.add.Tensor(add_20, dropout_22)
    layer_norm_26 = torch.ops.aten.layer_norm.default(add_21, [768], p_layers_3_blocks_1_norm1_weight, p_layers_3_blocks_1_norm1_bias)
    view_105 = torch.ops.aten.view.default(layer_norm_26, [10, 7, 7, 768])
    view_106 = torch.ops.aten.view.default(view_105, [10, 1, 7, 1, 7, 768])
    permute_22 = torch.ops.aten.permute.default(view_106, [0, 1, 3, 2, 4, 5])
    view_107 = torch.ops.aten.view.default(permute_22, [-1, 7, 7, 768])
    view_108 = torch.ops.aten.view.default(view_107, [-1, 49, 768])
    view_109 = torch.ops.aten.view.default(view_108, [-1, 49, 24, 32])
    transpose_23 = torch.ops.aten.transpose.int(view_109, 1, 2)
    reshape_33 = torch.ops.aten.reshape.default(transpose_23, [-1, 1176, 32])
    conv1d_11 = torch.ops.aten.conv1d.default(reshape_33, p_layers_3_blocks_1_spatial_mlp_weight, p_layers_3_blocks_1_spatial_mlp_bias, [1], [0], [1], 24)
    view_110 = torch.ops.aten.view.default(conv1d_11, [-1, 24, 49, 32])
    transpose_24 = torch.ops.aten.transpose.int(view_110, 1, 2)
    reshape_34 = torch.ops.aten.reshape.default(transpose_24, [-1, 49, 768])
    reshape_35 = torch.ops.aten.reshape.default(reshape_34, [-1, 7, 7, 768])
    view_111 = torch.ops.aten.view.default(reshape_35, [10, 1, 1, 7, 7, -1])
    permute_23 = torch.ops.aten.permute.default(view_111, [0, 1, 3, 2, 4, 5])
    view_112 = torch.ops.aten.view.default(permute_23, [10, 7, 7, -1])
    view_113 = torch.ops.aten.view.default(view_112, [10, 49, 768])
    add_22 = torch.ops.aten.add.Tensor(add_21, view_113)
    layer_norm_27 = torch.ops.aten.layer_norm.default(add_22, [768], p_layers_3_blocks_1_norm2_weight, p_layers_3_blocks_1_norm2_bias)
    linear_25 = torch.ops.aten.linear.default(layer_norm_27, p_layers_3_blocks_1_mlp_fc1_weight, p_layers_3_blocks_1_mlp_fc1_bias)
    gelu_11 = torch.ops.aten.gelu.default(linear_25)
    dropout_23 = torch.ops.aten.dropout.default(gelu_11, 0.0, True)
    linear_26 = torch.ops.aten.linear.default(dropout_23, p_layers_3_blocks_1_mlp_fc2_weight, p_layers_3_blocks_1_mlp_fc2_bias)
    dropout_24 = torch.ops.aten.dropout.default(linear_26, 0.0, True)
    add_23 = torch.ops.aten.add.Tensor(add_22, dropout_24)
    layer_norm_28 = torch.ops.aten.layer_norm.default(add_23, [768], p_norm_weight, p_norm_bias)
    transpose_25 = torch.ops.aten.transpose.int(layer_norm_28, 1, 2)
    adaptive_avg_pool1d = torch.ops.aten.adaptive_avg_pool1d.default(transpose_25, [1])
    flatten_1 = torch.ops.aten.flatten.using_ints(adaptive_avg_pool1d, 1)
    linear_27 = torch.ops.aten.linear.default(flatten_1, p_head_weight, p_head_bias)
    return (linear_27,)


if __name__ == "__main__":
    # --------------------------------------------------------
    # Swin Transformer
    # Copyright (c) 2021 Microsoft
    # Licensed under The MIT License [see LICENSE for details]
    # Written by Ze Liu
    # --------------------------------------------------------

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from itertools import repeat
    import collections.abc

    class Mlp(nn.Module):
        def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
            super().__init__()
            out_features = out_features or in_features
            hidden_features = hidden_features or in_features
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = act_layer()
            self.fc2 = nn.Linear(hidden_features, out_features)
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            x = self.fc1(x)
            x = self.act(x)
            x = self.drop(x)
            x = self.fc2(x)
            x = self.drop(x)
            return x


    def window_partition(x, window_size):
        """
        Args:
            x: (B, H, W, C)
            window_size (int): window size

        Returns:
            windows: (num_windows*B, window_size, window_size, C)
        """
        B, H, W, C = x.shape
        x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
        return windows


    def window_reverse(windows, window_size, H, W):
        """
        Args:
            windows: (num_windows*B, window_size, window_size, C)
            window_size (int): Window size
            H (int): Height of image
            W (int): Width of image

        Returns:
            x: (B, H, W, C)
        """
        B = int(windows.shape[0] / (H * W / window_size / window_size))
        x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
        return x


    class SwinMLPBlock(nn.Module):
        r""" Swin MLP Block.

        Args:
            dim (int): Number of input channels.
            input_resolution (tuple[int]): Input resulotion.
            num_heads (int): Number of attention heads.
            window_size (int): Window size.
            shift_size (int): Shift size for SW-MSA.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            drop (float, optional): Dropout rate. Default: 0.0
            drop_path (float, optional): Stochastic depth rate. Default: 0.0
            act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
            norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
        """

        def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                     mlp_ratio=4., drop=0., drop_path=0.,
                     act_layer=nn.GELU, norm_layer=nn.LayerNorm):
            super().__init__()
            self.dim = dim
            self.input_resolution = input_resolution
            self.num_heads = num_heads
            self.window_size = window_size
            self.shift_size = shift_size
            self.mlp_ratio = mlp_ratio
            if min(self.input_resolution) <= self.window_size:
                # if window size is larger than input resolution, we don't partition windows
                self.shift_size = 0
                self.window_size = min(self.input_resolution)
            assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

            self.padding = [self.window_size - self.shift_size, self.shift_size,
                            self.window_size - self.shift_size, self.shift_size]  # P_l,P_r,P_t,P_b

            self.norm1 = norm_layer(dim)
            # use group convolution to implement multi-head MLP
            self.spatial_mlp = nn.Conv1d(self.num_heads * self.window_size ** 2,
                                         self.num_heads * self.window_size ** 2,
                                         kernel_size=1,
                                         groups=self.num_heads)

            self.drop_path = nn.Identity()
            self.norm2 = norm_layer(dim)
            mlp_hidden_dim = int(dim * mlp_ratio)
            self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        def forward(self, x):
            H, W = self.input_resolution
            B, L, C = x.shape
            assert L == H * W, "input feature has wrong size"

            shortcut = x
            x = self.norm1(x)
            x = x.view(B, H, W, C)

            # shift
            if self.shift_size > 0:
                P_l, P_r, P_t, P_b = self.padding
                shifted_x = F.pad(x, [0, 0, P_l, P_r, P_t, P_b], "constant", 0)
            else:
                shifted_x = x
            _, _H, _W, _ = shifted_x.shape

            # partition windows
            x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
            x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C

            # Window/Shifted-Window Spatial MLP
            x_windows_heads = x_windows.view(-1, self.window_size * self.window_size, self.num_heads, C // self.num_heads)
            x_windows_heads = x_windows_heads.transpose(1, 2)  # nW*B, nH, window_size*window_size, C//nH
            x_windows_heads = x_windows_heads.reshape(-1, self.num_heads * self.window_size * self.window_size,
                                                      C // self.num_heads)
            spatial_mlp_windows = self.spatial_mlp(x_windows_heads)  # nW*B, nH*window_size*window_size, C//nH
            spatial_mlp_windows = spatial_mlp_windows.view(-1, self.num_heads, self.window_size * self.window_size,
                                                           C // self.num_heads).transpose(1, 2)
            spatial_mlp_windows = spatial_mlp_windows.reshape(-1, self.window_size * self.window_size, C)

            # merge windows
            spatial_mlp_windows = spatial_mlp_windows.reshape(-1, self.window_size, self.window_size, C)
            shifted_x = window_reverse(spatial_mlp_windows, self.window_size, _H, _W)  # B H' W' C

            # reverse shift
            if self.shift_size > 0:
                P_l, P_r, P_t, P_b = self.padding
                x = shifted_x[:, P_t:-P_b, P_l:-P_r, :].contiguous()
            else:
                x = shifted_x
            x = x.view(B, H * W, C)

            # FFN
            x = shortcut + self.drop_path(x)
            x = x + self.drop_path(self.mlp(self.norm2(x)))

            return x


    class PatchMerging(nn.Module):
        r""" Patch Merging Layer.

        Args:
            input_resolution (tuple[int]): Resolution of input feature.
            dim (int): Number of input channels.
            norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
        """

        def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
            super().__init__()
            self.input_resolution = input_resolution
            self.dim = dim
            self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
            self.norm = norm_layer(4 * dim)

        def forward(self, x):
            """
            x: B, H*W, C
            """
            H, W = self.input_resolution
            B, L, C = x.shape
            assert L == H * W, "input feature has wrong size"
            assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

            x = x.view(B, H, W, C)

            x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
            x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
            x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
            x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
            x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
            x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

            x = self.norm(x)
            x = self.reduction(x)

            return x

    class BasicLayer(nn.Module):
        """ A basic Swin MLP layer for one stage.

        Args:
            dim (int): Number of input channels.
            input_resolution (tuple[int]): Input resolution.
            depth (int): Number of blocks.
            num_heads (int): Number of attention heads.
            window_size (int): Local window size.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            drop (float, optional): Dropout rate. Default: 0.0
            drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
            norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
            downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
            use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        """

        def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                     mlp_ratio=4., drop=0., drop_path=0.,
                     norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):

            super().__init__()
            self.dim = dim
            self.input_resolution = input_resolution
            self.depth = depth
            self.use_checkpoint = use_checkpoint

            # build blocks
            self.blocks = nn.ModuleList([
                SwinMLPBlock(dim=dim, input_resolution=input_resolution,
                             num_heads=num_heads, window_size=window_size,
                             shift_size=0 if (i % 2 == 0) else window_size // 2,
                             mlp_ratio=mlp_ratio,
                             drop=drop,
                             drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                             norm_layer=norm_layer)
                for i in range(depth)])

            # patch merging layer
            if downsample is not None:
                self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
            else:
                self.downsample = None

        def forward(self, x):
            for blk in self.blocks:
                if self.use_checkpoint:
                    x = checkpoint.checkpoint(blk, x)
                else:
                    x = blk(x)
            if self.downsample is not None:
                x = self.downsample(x)
            return x

    def _ntuple(n):
        def parse(x):
            if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
                return tuple(x)
            return tuple(repeat(x, n))
        return parse
    to_2tuple = _ntuple(2)

    class PatchEmbed(nn.Module):
        r""" Image to Patch Embedding

        Args:
            img_size (int): Image size.  Default: 224.
            patch_size (int): Patch token size. Default: 4.
            in_chans (int): Number of input image channels. Default: 3.
            embed_dim (int): Number of linear projection output channels. Default: 96.
            norm_layer (nn.Module, optional): Normalization layer. Default: None
        """

        def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
            super().__init__()
            img_size = to_2tuple(img_size)
            patch_size = to_2tuple(patch_size)
            patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
            self.img_size = img_size
            self.patch_size = patch_size
            self.patches_resolution = patches_resolution
            self.num_patches = patches_resolution[0] * patches_resolution[1]

            self.in_chans = in_chans
            self.embed_dim = embed_dim

            self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
            if norm_layer is not None:
                self.norm = norm_layer(embed_dim)
            else:
                self.norm = None

        def forward(self, x):
            B, C, H, W = x.shape
            # FIXME look at relaxing size constraints
            assert H == self.img_size[0] and W == self.img_size[1], \
                f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
            x = self.proj(x).flatten(2).transpose(1, 2)  # B Ph*Pw C
            if self.norm is not None:
                x = self.norm(x)
            return x

        def flops(self):
            Ho, Wo = self.patches_resolution
            flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
            if self.norm is not None:
                flops += Ho * Wo * self.embed_dim
            return flops


    class Model(nn.Module):
        r""" Swin MLP

        Args:
            img_size (int | tuple(int)): Input image size. Default 224
            patch_size (int | tuple(int)): Patch size. Default: 4
            in_chans (int): Number of input image channels. Default: 3
            num_classes (int): Number of classes for classification head. Default: 1000
            embed_dim (int): Patch embedding dimension. Default: 96
            depths (tuple(int)): Depth of each Swin MLP layer.
            num_heads (tuple(int)): Number of attention heads in different layers.
            window_size (int): Window size. Default: 7
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4
            drop_rate (float): Dropout rate. Default: 0
            drop_path_rate (float): Stochastic depth rate. Default: 0.1
            norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
            patch_norm (bool): If True, add normalization after patch embedding. Default: True
            use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
        """

        def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                     embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                     window_size=7, mlp_ratio=4., drop_rate=0., drop_path_rate=0.1,
                     norm_layer=nn.LayerNorm, patch_norm=True,
                     use_checkpoint=False, **kwargs):
            super().__init__()

            self.num_classes = num_classes
            self.num_layers = len(depths)
            self.embed_dim = embed_dim
            self.patch_norm = patch_norm
            self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
            self.mlp_ratio = mlp_ratio

            # split image into non-overlapping patches
            self.patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
                norm_layer=norm_layer if self.patch_norm else None)
            num_patches = self.patch_embed.num_patches
            patches_resolution = self.patch_embed.patches_resolution
            self.patches_resolution = patches_resolution

            self.pos_drop = nn.Dropout(p=drop_rate)

            # stochastic depth
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

            # build layers
            self.layers = nn.ModuleList()
            for i_layer in range(self.num_layers):
                layer = BasicLayer(dim=int(embed_dim * 2 ** i_layer),
                                   input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                                     patches_resolution[1] // (2 ** i_layer)),
                                   depth=depths[i_layer],
                                   num_heads=num_heads[i_layer],
                                   window_size=window_size,
                                   mlp_ratio=self.mlp_ratio,
                                   drop=drop_rate,
                                   drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                                   norm_layer=norm_layer,
                                   downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                                   use_checkpoint=use_checkpoint)
                self.layers.append(layer)

            self.norm = norm_layer(self.num_features)
            self.avgpool = nn.AdaptiveAvgPool1d(1)
            self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        def forward_features(self, x):
            x = self.patch_embed(x)
            x = self.pos_drop(x)

            for layer in self.layers:
                x = layer(x)

            x = self.norm(x)  # B L C
            x = self.avgpool(x.transpose(1, 2))  # B C 1
            x = torch.flatten(x, 1)
            return x

        def forward(self, x):
            x = self.forward_features(x)
            x = self.head(x)
            return x
    
    batch_size = 10
    image_size = 224

    def get_inputs():
        return [torch.rand(batch_size, 3, image_size, image_size)]

    def get_init_inputs():
        return []

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)