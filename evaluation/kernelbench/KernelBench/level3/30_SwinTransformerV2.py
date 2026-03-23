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
    _param_map = {'p_layers_0_blocks_0_attn_q_bias': 'layers.0.blocks.0.attn.q_bias', 'p_layers_0_blocks_0_attn_v_bias': 'layers.0.blocks.0.attn.v_bias', 'p_layers_0_blocks_0_attn_qkv_weight': 'layers.0.blocks.0.attn.qkv.weight', 'p_layers_0_blocks_0_attn_logit_scale': 'layers.0.blocks.0.attn.logit_scale', 'p_layers_0_blocks_1_attn_q_bias': 'layers.0.blocks.1.attn.q_bias', 'p_layers_0_blocks_1_attn_v_bias': 'layers.0.blocks.1.attn.v_bias', 'p_layers_0_blocks_1_attn_qkv_weight': 'layers.0.blocks.1.attn.qkv.weight', 'p_layers_0_blocks_1_attn_logit_scale': 'layers.0.blocks.1.attn.logit_scale', 'p_layers_1_blocks_0_attn_q_bias': 'layers.1.blocks.0.attn.q_bias', 'p_layers_1_blocks_0_attn_v_bias': 'layers.1.blocks.0.attn.v_bias', 'p_layers_1_blocks_0_attn_qkv_weight': 'layers.1.blocks.0.attn.qkv.weight', 'p_layers_1_blocks_0_attn_logit_scale': 'layers.1.blocks.0.attn.logit_scale', 'p_layers_1_blocks_1_attn_q_bias': 'layers.1.blocks.1.attn.q_bias', 'p_layers_1_blocks_1_attn_v_bias': 'layers.1.blocks.1.attn.v_bias', 'p_layers_1_blocks_1_attn_qkv_weight': 'layers.1.blocks.1.attn.qkv.weight', 'p_layers_1_blocks_1_attn_logit_scale': 'layers.1.blocks.1.attn.logit_scale', 'p_layers_2_blocks_0_attn_q_bias': 'layers.2.blocks.0.attn.q_bias', 'p_layers_2_blocks_0_attn_v_bias': 'layers.2.blocks.0.attn.v_bias', 'p_layers_2_blocks_0_attn_qkv_weight': 'layers.2.blocks.0.attn.qkv.weight', 'p_layers_2_blocks_0_attn_logit_scale': 'layers.2.blocks.0.attn.logit_scale', 'p_layers_2_blocks_1_attn_q_bias': 'layers.2.blocks.1.attn.q_bias', 'p_layers_2_blocks_1_attn_v_bias': 'layers.2.blocks.1.attn.v_bias', 'p_layers_2_blocks_1_attn_qkv_weight': 'layers.2.blocks.1.attn.qkv.weight', 'p_layers_2_blocks_1_attn_logit_scale': 'layers.2.blocks.1.attn.logit_scale', 'p_layers_2_blocks_2_attn_q_bias': 'layers.2.blocks.2.attn.q_bias', 'p_layers_2_blocks_2_attn_v_bias': 'layers.2.blocks.2.attn.v_bias', 'p_layers_2_blocks_2_attn_qkv_weight': 'layers.2.blocks.2.attn.qkv.weight', 'p_layers_2_blocks_2_attn_logit_scale': 'layers.2.blocks.2.attn.logit_scale', 'p_layers_2_blocks_3_attn_q_bias': 'layers.2.blocks.3.attn.q_bias', 'p_layers_2_blocks_3_attn_v_bias': 'layers.2.blocks.3.attn.v_bias', 'p_layers_2_blocks_3_attn_qkv_weight': 'layers.2.blocks.3.attn.qkv.weight', 'p_layers_2_blocks_3_attn_logit_scale': 'layers.2.blocks.3.attn.logit_scale', 'p_layers_2_blocks_4_attn_q_bias': 'layers.2.blocks.4.attn.q_bias', 'p_layers_2_blocks_4_attn_v_bias': 'layers.2.blocks.4.attn.v_bias', 'p_layers_2_blocks_4_attn_qkv_weight': 'layers.2.blocks.4.attn.qkv.weight', 'p_layers_2_blocks_4_attn_logit_scale': 'layers.2.blocks.4.attn.logit_scale', 'p_layers_2_blocks_5_attn_q_bias': 'layers.2.blocks.5.attn.q_bias', 'p_layers_2_blocks_5_attn_v_bias': 'layers.2.blocks.5.attn.v_bias', 'p_layers_2_blocks_5_attn_qkv_weight': 'layers.2.blocks.5.attn.qkv.weight', 'p_layers_2_blocks_5_attn_logit_scale': 'layers.2.blocks.5.attn.logit_scale', 'p_layers_3_blocks_0_attn_q_bias': 'layers.3.blocks.0.attn.q_bias', 'p_layers_3_blocks_0_attn_v_bias': 'layers.3.blocks.0.attn.v_bias', 'p_layers_3_blocks_0_attn_qkv_weight': 'layers.3.blocks.0.attn.qkv.weight', 'p_layers_3_blocks_0_attn_logit_scale': 'layers.3.blocks.0.attn.logit_scale', 'p_layers_3_blocks_1_attn_q_bias': 'layers.3.blocks.1.attn.q_bias', 'p_layers_3_blocks_1_attn_v_bias': 'layers.3.blocks.1.attn.v_bias', 'p_layers_3_blocks_1_attn_qkv_weight': 'layers.3.blocks.1.attn.qkv.weight', 'p_layers_3_blocks_1_attn_logit_scale': 'layers.3.blocks.1.attn.logit_scale', 'p_patch_embed_proj_weight': 'patch_embed.proj.weight', 'p_patch_embed_proj_bias': 'patch_embed.proj.bias', 'p_patch_embed_norm_weight': 'patch_embed.norm.weight', 'p_patch_embed_norm_bias': 'patch_embed.norm.bias', 'p_layers_0_blocks_0_attn_cpb_mlp_0_weight': 'layers.0.blocks.0.attn.cpb_mlp.0.weight', 'p_layers_0_blocks_0_attn_cpb_mlp_0_bias': 'layers.0.blocks.0.attn.cpb_mlp.0.bias', 'p_layers_0_blocks_0_attn_cpb_mlp_2_weight': 'layers.0.blocks.0.attn.cpb_mlp.2.weight', 'p_layers_0_blocks_0_attn_proj_weight': 'layers.0.blocks.0.attn.proj.weight', 'p_layers_0_blocks_0_attn_proj_bias': 'layers.0.blocks.0.attn.proj.bias', 'p_layers_0_blocks_0_norm1_weight': 'layers.0.blocks.0.norm1.weight', 'p_layers_0_blocks_0_norm1_bias': 'layers.0.blocks.0.norm1.bias', 'p_layers_0_blocks_0_mlp_fc1_weight': 'layers.0.blocks.0.mlp.fc1.weight', 'p_layers_0_blocks_0_mlp_fc1_bias': 'layers.0.blocks.0.mlp.fc1.bias', 'p_layers_0_blocks_0_mlp_fc2_weight': 'layers.0.blocks.0.mlp.fc2.weight', 'p_layers_0_blocks_0_mlp_fc2_bias': 'layers.0.blocks.0.mlp.fc2.bias', 'p_layers_0_blocks_0_norm2_weight': 'layers.0.blocks.0.norm2.weight', 'p_layers_0_blocks_0_norm2_bias': 'layers.0.blocks.0.norm2.bias', 'p_layers_0_blocks_1_attn_cpb_mlp_0_weight': 'layers.0.blocks.1.attn.cpb_mlp.0.weight', 'p_layers_0_blocks_1_attn_cpb_mlp_0_bias': 'layers.0.blocks.1.attn.cpb_mlp.0.bias', 'p_layers_0_blocks_1_attn_cpb_mlp_2_weight': 'layers.0.blocks.1.attn.cpb_mlp.2.weight', 'p_layers_0_blocks_1_attn_proj_weight': 'layers.0.blocks.1.attn.proj.weight', 'p_layers_0_blocks_1_attn_proj_bias': 'layers.0.blocks.1.attn.proj.bias', 'p_layers_0_blocks_1_norm1_weight': 'layers.0.blocks.1.norm1.weight', 'p_layers_0_blocks_1_norm1_bias': 'layers.0.blocks.1.norm1.bias', 'p_layers_0_blocks_1_mlp_fc1_weight': 'layers.0.blocks.1.mlp.fc1.weight', 'p_layers_0_blocks_1_mlp_fc1_bias': 'layers.0.blocks.1.mlp.fc1.bias', 'p_layers_0_blocks_1_mlp_fc2_weight': 'layers.0.blocks.1.mlp.fc2.weight', 'p_layers_0_blocks_1_mlp_fc2_bias': 'layers.0.blocks.1.mlp.fc2.bias', 'p_layers_0_blocks_1_norm2_weight': 'layers.0.blocks.1.norm2.weight', 'p_layers_0_blocks_1_norm2_bias': 'layers.0.blocks.1.norm2.bias', 'p_layers_0_downsample_reduction_weight': 'layers.0.downsample.reduction.weight', 'p_layers_0_downsample_norm_weight': 'layers.0.downsample.norm.weight', 'p_layers_0_downsample_norm_bias': 'layers.0.downsample.norm.bias', 'p_layers_1_blocks_0_attn_cpb_mlp_0_weight': 'layers.1.blocks.0.attn.cpb_mlp.0.weight', 'p_layers_1_blocks_0_attn_cpb_mlp_0_bias': 'layers.1.blocks.0.attn.cpb_mlp.0.bias', 'p_layers_1_blocks_0_attn_cpb_mlp_2_weight': 'layers.1.blocks.0.attn.cpb_mlp.2.weight', 'p_layers_1_blocks_0_attn_proj_weight': 'layers.1.blocks.0.attn.proj.weight', 'p_layers_1_blocks_0_attn_proj_bias': 'layers.1.blocks.0.attn.proj.bias', 'p_layers_1_blocks_0_norm1_weight': 'layers.1.blocks.0.norm1.weight', 'p_layers_1_blocks_0_norm1_bias': 'layers.1.blocks.0.norm1.bias', 'p_layers_1_blocks_0_mlp_fc1_weight': 'layers.1.blocks.0.mlp.fc1.weight', 'p_layers_1_blocks_0_mlp_fc1_bias': 'layers.1.blocks.0.mlp.fc1.bias', 'p_layers_1_blocks_0_mlp_fc2_weight': 'layers.1.blocks.0.mlp.fc2.weight', 'p_layers_1_blocks_0_mlp_fc2_bias': 'layers.1.blocks.0.mlp.fc2.bias', 'p_layers_1_blocks_0_norm2_weight': 'layers.1.blocks.0.norm2.weight', 'p_layers_1_blocks_0_norm2_bias': 'layers.1.blocks.0.norm2.bias', 'p_layers_1_blocks_1_attn_cpb_mlp_0_weight': 'layers.1.blocks.1.attn.cpb_mlp.0.weight', 'p_layers_1_blocks_1_attn_cpb_mlp_0_bias': 'layers.1.blocks.1.attn.cpb_mlp.0.bias', 'p_layers_1_blocks_1_attn_cpb_mlp_2_weight': 'layers.1.blocks.1.attn.cpb_mlp.2.weight', 'p_layers_1_blocks_1_attn_proj_weight': 'layers.1.blocks.1.attn.proj.weight', 'p_layers_1_blocks_1_attn_proj_bias': 'layers.1.blocks.1.attn.proj.bias', 'p_layers_1_blocks_1_norm1_weight': 'layers.1.blocks.1.norm1.weight', 'p_layers_1_blocks_1_norm1_bias': 'layers.1.blocks.1.norm1.bias', 'p_layers_1_blocks_1_mlp_fc1_weight': 'layers.1.blocks.1.mlp.fc1.weight', 'p_layers_1_blocks_1_mlp_fc1_bias': 'layers.1.blocks.1.mlp.fc1.bias', 'p_layers_1_blocks_1_mlp_fc2_weight': 'layers.1.blocks.1.mlp.fc2.weight', 'p_layers_1_blocks_1_mlp_fc2_bias': 'layers.1.blocks.1.mlp.fc2.bias', 'p_layers_1_blocks_1_norm2_weight': 'layers.1.blocks.1.norm2.weight', 'p_layers_1_blocks_1_norm2_bias': 'layers.1.blocks.1.norm2.bias', 'p_layers_1_downsample_reduction_weight': 'layers.1.downsample.reduction.weight', 'p_layers_1_downsample_norm_weight': 'layers.1.downsample.norm.weight', 'p_layers_1_downsample_norm_bias': 'layers.1.downsample.norm.bias', 'p_layers_2_blocks_0_attn_cpb_mlp_0_weight': 'layers.2.blocks.0.attn.cpb_mlp.0.weight', 'p_layers_2_blocks_0_attn_cpb_mlp_0_bias': 'layers.2.blocks.0.attn.cpb_mlp.0.bias', 'p_layers_2_blocks_0_attn_cpb_mlp_2_weight': 'layers.2.blocks.0.attn.cpb_mlp.2.weight', 'p_layers_2_blocks_0_attn_proj_weight': 'layers.2.blocks.0.attn.proj.weight', 'p_layers_2_blocks_0_attn_proj_bias': 'layers.2.blocks.0.attn.proj.bias', 'p_layers_2_blocks_0_norm1_weight': 'layers.2.blocks.0.norm1.weight', 'p_layers_2_blocks_0_norm1_bias': 'layers.2.blocks.0.norm1.bias', 'p_layers_2_blocks_0_mlp_fc1_weight': 'layers.2.blocks.0.mlp.fc1.weight', 'p_layers_2_blocks_0_mlp_fc1_bias': 'layers.2.blocks.0.mlp.fc1.bias', 'p_layers_2_blocks_0_mlp_fc2_weight': 'layers.2.blocks.0.mlp.fc2.weight', 'p_layers_2_blocks_0_mlp_fc2_bias': 'layers.2.blocks.0.mlp.fc2.bias', 'p_layers_2_blocks_0_norm2_weight': 'layers.2.blocks.0.norm2.weight', 'p_layers_2_blocks_0_norm2_bias': 'layers.2.blocks.0.norm2.bias', 'p_layers_2_blocks_1_attn_cpb_mlp_0_weight': 'layers.2.blocks.1.attn.cpb_mlp.0.weight', 'p_layers_2_blocks_1_attn_cpb_mlp_0_bias': 'layers.2.blocks.1.attn.cpb_mlp.0.bias', 'p_layers_2_blocks_1_attn_cpb_mlp_2_weight': 'layers.2.blocks.1.attn.cpb_mlp.2.weight', 'p_layers_2_blocks_1_attn_proj_weight': 'layers.2.blocks.1.attn.proj.weight', 'p_layers_2_blocks_1_attn_proj_bias': 'layers.2.blocks.1.attn.proj.bias', 'p_layers_2_blocks_1_norm1_weight': 'layers.2.blocks.1.norm1.weight', 'p_layers_2_blocks_1_norm1_bias': 'layers.2.blocks.1.norm1.bias', 'p_layers_2_blocks_1_mlp_fc1_weight': 'layers.2.blocks.1.mlp.fc1.weight', 'p_layers_2_blocks_1_mlp_fc1_bias': 'layers.2.blocks.1.mlp.fc1.bias', 'p_layers_2_blocks_1_mlp_fc2_weight': 'layers.2.blocks.1.mlp.fc2.weight', 'p_layers_2_blocks_1_mlp_fc2_bias': 'layers.2.blocks.1.mlp.fc2.bias', 'p_layers_2_blocks_1_norm2_weight': 'layers.2.blocks.1.norm2.weight', 'p_layers_2_blocks_1_norm2_bias': 'layers.2.blocks.1.norm2.bias', 'p_layers_2_blocks_2_attn_cpb_mlp_0_weight': 'layers.2.blocks.2.attn.cpb_mlp.0.weight', 'p_layers_2_blocks_2_attn_cpb_mlp_0_bias': 'layers.2.blocks.2.attn.cpb_mlp.0.bias', 'p_layers_2_blocks_2_attn_cpb_mlp_2_weight': 'layers.2.blocks.2.attn.cpb_mlp.2.weight', 'p_layers_2_blocks_2_attn_proj_weight': 'layers.2.blocks.2.attn.proj.weight', 'p_layers_2_blocks_2_attn_proj_bias': 'layers.2.blocks.2.attn.proj.bias', 'p_layers_2_blocks_2_norm1_weight': 'layers.2.blocks.2.norm1.weight', 'p_layers_2_blocks_2_norm1_bias': 'layers.2.blocks.2.norm1.bias', 'p_layers_2_blocks_2_mlp_fc1_weight': 'layers.2.blocks.2.mlp.fc1.weight', 'p_layers_2_blocks_2_mlp_fc1_bias': 'layers.2.blocks.2.mlp.fc1.bias', 'p_layers_2_blocks_2_mlp_fc2_weight': 'layers.2.blocks.2.mlp.fc2.weight', 'p_layers_2_blocks_2_mlp_fc2_bias': 'layers.2.blocks.2.mlp.fc2.bias', 'p_layers_2_blocks_2_norm2_weight': 'layers.2.blocks.2.norm2.weight', 'p_layers_2_blocks_2_norm2_bias': 'layers.2.blocks.2.norm2.bias', 'p_layers_2_blocks_3_attn_cpb_mlp_0_weight': 'layers.2.blocks.3.attn.cpb_mlp.0.weight', 'p_layers_2_blocks_3_attn_cpb_mlp_0_bias': 'layers.2.blocks.3.attn.cpb_mlp.0.bias', 'p_layers_2_blocks_3_attn_cpb_mlp_2_weight': 'layers.2.blocks.3.attn.cpb_mlp.2.weight', 'p_layers_2_blocks_3_attn_proj_weight': 'layers.2.blocks.3.attn.proj.weight', 'p_layers_2_blocks_3_attn_proj_bias': 'layers.2.blocks.3.attn.proj.bias', 'p_layers_2_blocks_3_norm1_weight': 'layers.2.blocks.3.norm1.weight', 'p_layers_2_blocks_3_norm1_bias': 'layers.2.blocks.3.norm1.bias', 'p_layers_2_blocks_3_mlp_fc1_weight': 'layers.2.blocks.3.mlp.fc1.weight', 'p_layers_2_blocks_3_mlp_fc1_bias': 'layers.2.blocks.3.mlp.fc1.bias', 'p_layers_2_blocks_3_mlp_fc2_weight': 'layers.2.blocks.3.mlp.fc2.weight', 'p_layers_2_blocks_3_mlp_fc2_bias': 'layers.2.blocks.3.mlp.fc2.bias', 'p_layers_2_blocks_3_norm2_weight': 'layers.2.blocks.3.norm2.weight', 'p_layers_2_blocks_3_norm2_bias': 'layers.2.blocks.3.norm2.bias', 'p_layers_2_blocks_4_attn_cpb_mlp_0_weight': 'layers.2.blocks.4.attn.cpb_mlp.0.weight', 'p_layers_2_blocks_4_attn_cpb_mlp_0_bias': 'layers.2.blocks.4.attn.cpb_mlp.0.bias', 'p_layers_2_blocks_4_attn_cpb_mlp_2_weight': 'layers.2.blocks.4.attn.cpb_mlp.2.weight', 'p_layers_2_blocks_4_attn_proj_weight': 'layers.2.blocks.4.attn.proj.weight', 'p_layers_2_blocks_4_attn_proj_bias': 'layers.2.blocks.4.attn.proj.bias', 'p_layers_2_blocks_4_norm1_weight': 'layers.2.blocks.4.norm1.weight', 'p_layers_2_blocks_4_norm1_bias': 'layers.2.blocks.4.norm1.bias', 'p_layers_2_blocks_4_mlp_fc1_weight': 'layers.2.blocks.4.mlp.fc1.weight', 'p_layers_2_blocks_4_mlp_fc1_bias': 'layers.2.blocks.4.mlp.fc1.bias', 'p_layers_2_blocks_4_mlp_fc2_weight': 'layers.2.blocks.4.mlp.fc2.weight', 'p_layers_2_blocks_4_mlp_fc2_bias': 'layers.2.blocks.4.mlp.fc2.bias', 'p_layers_2_blocks_4_norm2_weight': 'layers.2.blocks.4.norm2.weight', 'p_layers_2_blocks_4_norm2_bias': 'layers.2.blocks.4.norm2.bias', 'p_layers_2_blocks_5_attn_cpb_mlp_0_weight': 'layers.2.blocks.5.attn.cpb_mlp.0.weight', 'p_layers_2_blocks_5_attn_cpb_mlp_0_bias': 'layers.2.blocks.5.attn.cpb_mlp.0.bias', 'p_layers_2_blocks_5_attn_cpb_mlp_2_weight': 'layers.2.blocks.5.attn.cpb_mlp.2.weight', 'p_layers_2_blocks_5_attn_proj_weight': 'layers.2.blocks.5.attn.proj.weight', 'p_layers_2_blocks_5_attn_proj_bias': 'layers.2.blocks.5.attn.proj.bias', 'p_layers_2_blocks_5_norm1_weight': 'layers.2.blocks.5.norm1.weight', 'p_layers_2_blocks_5_norm1_bias': 'layers.2.blocks.5.norm1.bias', 'p_layers_2_blocks_5_mlp_fc1_weight': 'layers.2.blocks.5.mlp.fc1.weight', 'p_layers_2_blocks_5_mlp_fc1_bias': 'layers.2.blocks.5.mlp.fc1.bias', 'p_layers_2_blocks_5_mlp_fc2_weight': 'layers.2.blocks.5.mlp.fc2.weight', 'p_layers_2_blocks_5_mlp_fc2_bias': 'layers.2.blocks.5.mlp.fc2.bias', 'p_layers_2_blocks_5_norm2_weight': 'layers.2.blocks.5.norm2.weight', 'p_layers_2_blocks_5_norm2_bias': 'layers.2.blocks.5.norm2.bias', 'p_layers_2_downsample_reduction_weight': 'layers.2.downsample.reduction.weight', 'p_layers_2_downsample_norm_weight': 'layers.2.downsample.norm.weight', 'p_layers_2_downsample_norm_bias': 'layers.2.downsample.norm.bias', 'p_layers_3_blocks_0_attn_cpb_mlp_0_weight': 'layers.3.blocks.0.attn.cpb_mlp.0.weight', 'p_layers_3_blocks_0_attn_cpb_mlp_0_bias': 'layers.3.blocks.0.attn.cpb_mlp.0.bias', 'p_layers_3_blocks_0_attn_cpb_mlp_2_weight': 'layers.3.blocks.0.attn.cpb_mlp.2.weight', 'p_layers_3_blocks_0_attn_proj_weight': 'layers.3.blocks.0.attn.proj.weight', 'p_layers_3_blocks_0_attn_proj_bias': 'layers.3.blocks.0.attn.proj.bias', 'p_layers_3_blocks_0_norm1_weight': 'layers.3.blocks.0.norm1.weight', 'p_layers_3_blocks_0_norm1_bias': 'layers.3.blocks.0.norm1.bias', 'p_layers_3_blocks_0_mlp_fc1_weight': 'layers.3.blocks.0.mlp.fc1.weight', 'p_layers_3_blocks_0_mlp_fc1_bias': 'layers.3.blocks.0.mlp.fc1.bias', 'p_layers_3_blocks_0_mlp_fc2_weight': 'layers.3.blocks.0.mlp.fc2.weight', 'p_layers_3_blocks_0_mlp_fc2_bias': 'layers.3.blocks.0.mlp.fc2.bias', 'p_layers_3_blocks_0_norm2_weight': 'layers.3.blocks.0.norm2.weight', 'p_layers_3_blocks_0_norm2_bias': 'layers.3.blocks.0.norm2.bias', 'p_layers_3_blocks_1_attn_cpb_mlp_0_weight': 'layers.3.blocks.1.attn.cpb_mlp.0.weight', 'p_layers_3_blocks_1_attn_cpb_mlp_0_bias': 'layers.3.blocks.1.attn.cpb_mlp.0.bias', 'p_layers_3_blocks_1_attn_cpb_mlp_2_weight': 'layers.3.blocks.1.attn.cpb_mlp.2.weight', 'p_layers_3_blocks_1_attn_proj_weight': 'layers.3.blocks.1.attn.proj.weight', 'p_layers_3_blocks_1_attn_proj_bias': 'layers.3.blocks.1.attn.proj.bias', 'p_layers_3_blocks_1_norm1_weight': 'layers.3.blocks.1.norm1.weight', 'p_layers_3_blocks_1_norm1_bias': 'layers.3.blocks.1.norm1.bias', 'p_layers_3_blocks_1_mlp_fc1_weight': 'layers.3.blocks.1.mlp.fc1.weight', 'p_layers_3_blocks_1_mlp_fc1_bias': 'layers.3.blocks.1.mlp.fc1.bias', 'p_layers_3_blocks_1_mlp_fc2_weight': 'layers.3.blocks.1.mlp.fc2.weight', 'p_layers_3_blocks_1_mlp_fc2_bias': 'layers.3.blocks.1.mlp.fc2.bias', 'p_layers_3_blocks_1_norm2_weight': 'layers.3.blocks.1.norm2.weight', 'p_layers_3_blocks_1_norm2_bias': 'layers.3.blocks.1.norm2.bias', 'p_norm_weight': 'norm.weight', 'p_norm_bias': 'norm.bias', 'p_head_weight': 'head.weight', 'p_head_bias': 'head.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_layers_0_blocks_0_attn_relative_coords_table': 'layers.0.blocks.0.attn.relative_coords_table', 'b_layers_0_blocks_0_attn_relative_position_index': 'layers.0.blocks.0.attn.relative_position_index', 'b_layers_0_blocks_1_attn_mask': 'layers.0.blocks.1.attn_mask', 'b_layers_0_blocks_1_attn_relative_coords_table': 'layers.0.blocks.1.attn.relative_coords_table', 'b_layers_0_blocks_1_attn_relative_position_index': 'layers.0.blocks.1.attn.relative_position_index', 'b_layers_1_blocks_0_attn_relative_coords_table': 'layers.1.blocks.0.attn.relative_coords_table', 'b_layers_1_blocks_0_attn_relative_position_index': 'layers.1.blocks.0.attn.relative_position_index', 'b_layers_1_blocks_1_attn_mask': 'layers.1.blocks.1.attn_mask', 'b_layers_1_blocks_1_attn_relative_coords_table': 'layers.1.blocks.1.attn.relative_coords_table', 'b_layers_1_blocks_1_attn_relative_position_index': 'layers.1.blocks.1.attn.relative_position_index', 'b_layers_2_blocks_0_attn_relative_coords_table': 'layers.2.blocks.0.attn.relative_coords_table', 'b_layers_2_blocks_0_attn_relative_position_index': 'layers.2.blocks.0.attn.relative_position_index', 'b_layers_2_blocks_1_attn_mask': 'layers.2.blocks.1.attn_mask', 'b_layers_2_blocks_1_attn_relative_coords_table': 'layers.2.blocks.1.attn.relative_coords_table', 'b_layers_2_blocks_1_attn_relative_position_index': 'layers.2.blocks.1.attn.relative_position_index', 'b_layers_2_blocks_2_attn_relative_coords_table': 'layers.2.blocks.2.attn.relative_coords_table', 'b_layers_2_blocks_2_attn_relative_position_index': 'layers.2.blocks.2.attn.relative_position_index', 'b_layers_2_blocks_3_attn_mask': 'layers.2.blocks.3.attn_mask', 'b_layers_2_blocks_3_attn_relative_coords_table': 'layers.2.blocks.3.attn.relative_coords_table', 'b_layers_2_blocks_3_attn_relative_position_index': 'layers.2.blocks.3.attn.relative_position_index', 'b_layers_2_blocks_4_attn_relative_coords_table': 'layers.2.blocks.4.attn.relative_coords_table', 'b_layers_2_blocks_4_attn_relative_position_index': 'layers.2.blocks.4.attn.relative_position_index', 'b_layers_2_blocks_5_attn_mask': 'layers.2.blocks.5.attn_mask', 'b_layers_2_blocks_5_attn_relative_coords_table': 'layers.2.blocks.5.attn.relative_coords_table', 'b_layers_2_blocks_5_attn_relative_position_index': 'layers.2.blocks.5.attn.relative_position_index', 'b_layers_3_blocks_0_attn_relative_coords_table': 'layers.3.blocks.0.attn.relative_coords_table', 'b_layers_3_blocks_0_attn_relative_position_index': 'layers.3.blocks.0.attn.relative_position_index', 'b_layers_3_blocks_1_attn_relative_coords_table': 'layers.3.blocks.1.attn.relative_coords_table', 'b_layers_3_blocks_1_attn_relative_position_index': 'layers.3.blocks.1.attn.relative_position_index'}
    _buffers = dict(model.named_buffers())
    for ph_name, target in _buffer_map.items():
        ph[ph_name] = _buffers[target]

    ph['c_layers_0_blocks_0_attn_lifted_tensor_0'] = torch.tensor(100.0, dtype=torch.float32)
    ph['c_layers_0_blocks_1_attn_lifted_tensor_1'] = torch.tensor(100.0, dtype=torch.float32)
    ph['c_layers_1_blocks_0_attn_lifted_tensor_2'] = torch.tensor(100.0, dtype=torch.float32)
    ph['c_layers_1_blocks_1_attn_lifted_tensor_3'] = torch.tensor(100.0, dtype=torch.float32)
    ph['c_layers_2_blocks_0_attn_lifted_tensor_4'] = torch.tensor(100.0, dtype=torch.float32)
    ph['c_layers_2_blocks_1_attn_lifted_tensor_5'] = torch.tensor(100.0, dtype=torch.float32)
    ph['c_layers_2_blocks_2_attn_lifted_tensor_6'] = torch.tensor(100.0, dtype=torch.float32)
    ph['c_layers_2_blocks_3_attn_lifted_tensor_7'] = torch.tensor(100.0, dtype=torch.float32)
    ph['c_layers_2_blocks_4_attn_lifted_tensor_8'] = torch.tensor(100.0, dtype=torch.float32)
    ph['c_layers_2_blocks_5_attn_lifted_tensor_9'] = torch.tensor(100.0, dtype=torch.float32)
    ph['c_layers_3_blocks_0_attn_lifted_tensor_10'] = torch.tensor(100.0, dtype=torch.float32)
    ph['c_layers_3_blocks_1_attn_lifted_tensor_11'] = torch.tensor(100.0, dtype=torch.float32)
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
        'p_layers_0_blocks_0_attn_q_bias'
        'p_layers_0_blocks_0_attn_v_bias'
        'p_layers_0_blocks_0_attn_qkv_weight'
        'p_layers_0_blocks_0_attn_logit_scale'
        'p_layers_0_blocks_1_attn_q_bias'
        'p_layers_0_blocks_1_attn_v_bias'
        'p_layers_0_blocks_1_attn_qkv_weight'
        'p_layers_0_blocks_1_attn_logit_scale'
        'p_layers_1_blocks_0_attn_q_bias'
        'p_layers_1_blocks_0_attn_v_bias'
        'p_layers_1_blocks_0_attn_qkv_weight'
        'p_layers_1_blocks_0_attn_logit_scale'
        'p_layers_1_blocks_1_attn_q_bias'
        'p_layers_1_blocks_1_attn_v_bias'
        'p_layers_1_blocks_1_attn_qkv_weight'
        'p_layers_1_blocks_1_attn_logit_scale'
        'p_layers_2_blocks_0_attn_q_bias'
        'p_layers_2_blocks_0_attn_v_bias'
        'p_layers_2_blocks_0_attn_qkv_weight'
        'p_layers_2_blocks_0_attn_logit_scale'
        'p_layers_2_blocks_1_attn_q_bias'
        'p_layers_2_blocks_1_attn_v_bias'
        'p_layers_2_blocks_1_attn_qkv_weight'
        'p_layers_2_blocks_1_attn_logit_scale'
        'p_layers_2_blocks_2_attn_q_bias'
        'p_layers_2_blocks_2_attn_v_bias'
        'p_layers_2_blocks_2_attn_qkv_weight'
        'p_layers_2_blocks_2_attn_logit_scale'
        'p_layers_2_blocks_3_attn_q_bias'
        'p_layers_2_blocks_3_attn_v_bias'
        'p_layers_2_blocks_3_attn_qkv_weight'
        'p_layers_2_blocks_3_attn_logit_scale'
        'p_layers_2_blocks_4_attn_q_bias'
        'p_layers_2_blocks_4_attn_v_bias'
        'p_layers_2_blocks_4_attn_qkv_weight'
        'p_layers_2_blocks_4_attn_logit_scale'
        'p_layers_2_blocks_5_attn_q_bias'
        'p_layers_2_blocks_5_attn_v_bias'
        'p_layers_2_blocks_5_attn_qkv_weight'
        'p_layers_2_blocks_5_attn_logit_scale'
        'p_layers_3_blocks_0_attn_q_bias'
        'p_layers_3_blocks_0_attn_v_bias'
        'p_layers_3_blocks_0_attn_qkv_weight'
        'p_layers_3_blocks_0_attn_logit_scale'
        'p_layers_3_blocks_1_attn_q_bias'
        'p_layers_3_blocks_1_attn_v_bias'
        'p_layers_3_blocks_1_attn_qkv_weight'
        'p_layers_3_blocks_1_attn_logit_scale'
        'p_patch_embed_proj_weight'
        'p_patch_embed_proj_bias'
        'p_patch_embed_norm_weight'
        'p_patch_embed_norm_bias'
        'p_layers_0_blocks_0_attn_cpb_mlp_0_weight'
        'p_layers_0_blocks_0_attn_cpb_mlp_0_bias'
        'p_layers_0_blocks_0_attn_cpb_mlp_2_weight'
        'p_layers_0_blocks_0_attn_proj_weight'
        'p_layers_0_blocks_0_attn_proj_bias'
        'p_layers_0_blocks_0_norm1_weight'
        'p_layers_0_blocks_0_norm1_bias'
        'p_layers_0_blocks_0_mlp_fc1_weight'
        'p_layers_0_blocks_0_mlp_fc1_bias'
        'p_layers_0_blocks_0_mlp_fc2_weight'
        'p_layers_0_blocks_0_mlp_fc2_bias'
        'p_layers_0_blocks_0_norm2_weight'
        'p_layers_0_blocks_0_norm2_bias'
        'p_layers_0_blocks_1_attn_cpb_mlp_0_weight'
        'p_layers_0_blocks_1_attn_cpb_mlp_0_bias'
        'p_layers_0_blocks_1_attn_cpb_mlp_2_weight'
        'p_layers_0_blocks_1_attn_proj_weight'
        'p_layers_0_blocks_1_attn_proj_bias'
        'p_layers_0_blocks_1_norm1_weight'
        'p_layers_0_blocks_1_norm1_bias'
        'p_layers_0_blocks_1_mlp_fc1_weight'
        'p_layers_0_blocks_1_mlp_fc1_bias'
        'p_layers_0_blocks_1_mlp_fc2_weight'
        'p_layers_0_blocks_1_mlp_fc2_bias'
        'p_layers_0_blocks_1_norm2_weight'
        'p_layers_0_blocks_1_norm2_bias'
        'p_layers_0_downsample_reduction_weight'
        'p_layers_0_downsample_norm_weight'
        'p_layers_0_downsample_norm_bias'
        'p_layers_1_blocks_0_attn_cpb_mlp_0_weight'
        'p_layers_1_blocks_0_attn_cpb_mlp_0_bias'
        'p_layers_1_blocks_0_attn_cpb_mlp_2_weight'
        'p_layers_1_blocks_0_attn_proj_weight'
        'p_layers_1_blocks_0_attn_proj_bias'
        'p_layers_1_blocks_0_norm1_weight'
        'p_layers_1_blocks_0_norm1_bias'
        'p_layers_1_blocks_0_mlp_fc1_weight'
        'p_layers_1_blocks_0_mlp_fc1_bias'
        'p_layers_1_blocks_0_mlp_fc2_weight'
        'p_layers_1_blocks_0_mlp_fc2_bias'
        'p_layers_1_blocks_0_norm2_weight'
        'p_layers_1_blocks_0_norm2_bias'
        'p_layers_1_blocks_1_attn_cpb_mlp_0_weight'
        'p_layers_1_blocks_1_attn_cpb_mlp_0_bias'
        'p_layers_1_blocks_1_attn_cpb_mlp_2_weight'
        'p_layers_1_blocks_1_attn_proj_weight'
        'p_layers_1_blocks_1_attn_proj_bias'
        'p_layers_1_blocks_1_norm1_weight'
        'p_layers_1_blocks_1_norm1_bias'
        'p_layers_1_blocks_1_mlp_fc1_weight'
        'p_layers_1_blocks_1_mlp_fc1_bias'
        'p_layers_1_blocks_1_mlp_fc2_weight'
        'p_layers_1_blocks_1_mlp_fc2_bias'
        'p_layers_1_blocks_1_norm2_weight'
        'p_layers_1_blocks_1_norm2_bias'
        'p_layers_1_downsample_reduction_weight'
        'p_layers_1_downsample_norm_weight'
        'p_layers_1_downsample_norm_bias'
        'p_layers_2_blocks_0_attn_cpb_mlp_0_weight'
        'p_layers_2_blocks_0_attn_cpb_mlp_0_bias'
        'p_layers_2_blocks_0_attn_cpb_mlp_2_weight'
        'p_layers_2_blocks_0_attn_proj_weight'
        'p_layers_2_blocks_0_attn_proj_bias'
        'p_layers_2_blocks_0_norm1_weight'
        'p_layers_2_blocks_0_norm1_bias'
        'p_layers_2_blocks_0_mlp_fc1_weight'
        'p_layers_2_blocks_0_mlp_fc1_bias'
        'p_layers_2_blocks_0_mlp_fc2_weight'
        'p_layers_2_blocks_0_mlp_fc2_bias'
        'p_layers_2_blocks_0_norm2_weight'
        'p_layers_2_blocks_0_norm2_bias'
        'p_layers_2_blocks_1_attn_cpb_mlp_0_weight'
        'p_layers_2_blocks_1_attn_cpb_mlp_0_bias'
        'p_layers_2_blocks_1_attn_cpb_mlp_2_weight'
        'p_layers_2_blocks_1_attn_proj_weight'
        'p_layers_2_blocks_1_attn_proj_bias'
        'p_layers_2_blocks_1_norm1_weight'
        'p_layers_2_blocks_1_norm1_bias'
        'p_layers_2_blocks_1_mlp_fc1_weight'
        'p_layers_2_blocks_1_mlp_fc1_bias'
        'p_layers_2_blocks_1_mlp_fc2_weight'
        'p_layers_2_blocks_1_mlp_fc2_bias'
        'p_layers_2_blocks_1_norm2_weight'
        'p_layers_2_blocks_1_norm2_bias'
        'p_layers_2_blocks_2_attn_cpb_mlp_0_weight'
        'p_layers_2_blocks_2_attn_cpb_mlp_0_bias'
        'p_layers_2_blocks_2_attn_cpb_mlp_2_weight'
        'p_layers_2_blocks_2_attn_proj_weight'
        'p_layers_2_blocks_2_attn_proj_bias'
        'p_layers_2_blocks_2_norm1_weight'
        'p_layers_2_blocks_2_norm1_bias'
        'p_layers_2_blocks_2_mlp_fc1_weight'
        'p_layers_2_blocks_2_mlp_fc1_bias'
        'p_layers_2_blocks_2_mlp_fc2_weight'
        'p_layers_2_blocks_2_mlp_fc2_bias'
        'p_layers_2_blocks_2_norm2_weight'
        'p_layers_2_blocks_2_norm2_bias'
        'p_layers_2_blocks_3_attn_cpb_mlp_0_weight'
        'p_layers_2_blocks_3_attn_cpb_mlp_0_bias'
        'p_layers_2_blocks_3_attn_cpb_mlp_2_weight'
        'p_layers_2_blocks_3_attn_proj_weight'
        'p_layers_2_blocks_3_attn_proj_bias'
        'p_layers_2_blocks_3_norm1_weight'
        'p_layers_2_blocks_3_norm1_bias'
        'p_layers_2_blocks_3_mlp_fc1_weight'
        'p_layers_2_blocks_3_mlp_fc1_bias'
        'p_layers_2_blocks_3_mlp_fc2_weight'
        'p_layers_2_blocks_3_mlp_fc2_bias'
        'p_layers_2_blocks_3_norm2_weight'
        'p_layers_2_blocks_3_norm2_bias'
        'p_layers_2_blocks_4_attn_cpb_mlp_0_weight'
        'p_layers_2_blocks_4_attn_cpb_mlp_0_bias'
        'p_layers_2_blocks_4_attn_cpb_mlp_2_weight'
        'p_layers_2_blocks_4_attn_proj_weight'
        'p_layers_2_blocks_4_attn_proj_bias'
        'p_layers_2_blocks_4_norm1_weight'
        'p_layers_2_blocks_4_norm1_bias'
        'p_layers_2_blocks_4_mlp_fc1_weight'
        'p_layers_2_blocks_4_mlp_fc1_bias'
        'p_layers_2_blocks_4_mlp_fc2_weight'
        'p_layers_2_blocks_4_mlp_fc2_bias'
        'p_layers_2_blocks_4_norm2_weight'
        'p_layers_2_blocks_4_norm2_bias'
        'p_layers_2_blocks_5_attn_cpb_mlp_0_weight'
        'p_layers_2_blocks_5_attn_cpb_mlp_0_bias'
        'p_layers_2_blocks_5_attn_cpb_mlp_2_weight'
        'p_layers_2_blocks_5_attn_proj_weight'
        'p_layers_2_blocks_5_attn_proj_bias'
        'p_layers_2_blocks_5_norm1_weight'
        'p_layers_2_blocks_5_norm1_bias'
        'p_layers_2_blocks_5_mlp_fc1_weight'
        'p_layers_2_blocks_5_mlp_fc1_bias'
        'p_layers_2_blocks_5_mlp_fc2_weight'
        'p_layers_2_blocks_5_mlp_fc2_bias'
        'p_layers_2_blocks_5_norm2_weight'
        'p_layers_2_blocks_5_norm2_bias'
        'p_layers_2_downsample_reduction_weight'
        'p_layers_2_downsample_norm_weight'
        'p_layers_2_downsample_norm_bias'
        'p_layers_3_blocks_0_attn_cpb_mlp_0_weight'
        'p_layers_3_blocks_0_attn_cpb_mlp_0_bias'
        'p_layers_3_blocks_0_attn_cpb_mlp_2_weight'
        'p_layers_3_blocks_0_attn_proj_weight'
        'p_layers_3_blocks_0_attn_proj_bias'
        'p_layers_3_blocks_0_norm1_weight'
        'p_layers_3_blocks_0_norm1_bias'
        'p_layers_3_blocks_0_mlp_fc1_weight'
        'p_layers_3_blocks_0_mlp_fc1_bias'
        'p_layers_3_blocks_0_mlp_fc2_weight'
        'p_layers_3_blocks_0_mlp_fc2_bias'
        'p_layers_3_blocks_0_norm2_weight'
        'p_layers_3_blocks_0_norm2_bias'
        'p_layers_3_blocks_1_attn_cpb_mlp_0_weight'
        'p_layers_3_blocks_1_attn_cpb_mlp_0_bias'
        'p_layers_3_blocks_1_attn_cpb_mlp_2_weight'
        'p_layers_3_blocks_1_attn_proj_weight'
        'p_layers_3_blocks_1_attn_proj_bias'
        'p_layers_3_blocks_1_norm1_weight'
        'p_layers_3_blocks_1_norm1_bias'
        'p_layers_3_blocks_1_mlp_fc1_weight'
        'p_layers_3_blocks_1_mlp_fc1_bias'
        'p_layers_3_blocks_1_mlp_fc2_weight'
        'p_layers_3_blocks_1_mlp_fc2_bias'
        'p_layers_3_blocks_1_norm2_weight'
        'p_layers_3_blocks_1_norm2_bias'
        'p_norm_weight'
        'p_norm_bias'
        'p_head_weight'
        'p_head_bias'
        'b_layers_0_blocks_0_attn_relative_coords_table'
        'b_layers_0_blocks_0_attn_relative_position_index'
        'b_layers_0_blocks_1_attn_mask'
        'b_layers_0_blocks_1_attn_relative_coords_table'
        'b_layers_0_blocks_1_attn_relative_position_index'
        'b_layers_1_blocks_0_attn_relative_coords_table'
        'b_layers_1_blocks_0_attn_relative_position_index'
        'b_layers_1_blocks_1_attn_mask'
        'b_layers_1_blocks_1_attn_relative_coords_table'
        'b_layers_1_blocks_1_attn_relative_position_index'
        'b_layers_2_blocks_0_attn_relative_coords_table'
        'b_layers_2_blocks_0_attn_relative_position_index'
        'b_layers_2_blocks_1_attn_mask'
        'b_layers_2_blocks_1_attn_relative_coords_table'
        'b_layers_2_blocks_1_attn_relative_position_index'
        'b_layers_2_blocks_2_attn_relative_coords_table'
        'b_layers_2_blocks_2_attn_relative_position_index'
        'b_layers_2_blocks_3_attn_mask'
        'b_layers_2_blocks_3_attn_relative_coords_table'
        'b_layers_2_blocks_3_attn_relative_position_index'
        'b_layers_2_blocks_4_attn_relative_coords_table'
        'b_layers_2_blocks_4_attn_relative_position_index'
        'b_layers_2_blocks_5_attn_mask'
        'b_layers_2_blocks_5_attn_relative_coords_table'
        'b_layers_2_blocks_5_attn_relative_position_index'
        'b_layers_3_blocks_0_attn_relative_coords_table'
        'b_layers_3_blocks_0_attn_relative_position_index'
        'b_layers_3_blocks_1_attn_relative_coords_table'
        'b_layers_3_blocks_1_attn_relative_position_index'
        'c_layers_0_blocks_0_attn_lifted_tensor_0'
        'c_layers_0_blocks_1_attn_lifted_tensor_1'
        'c_layers_1_blocks_0_attn_lifted_tensor_2'
        'c_layers_1_blocks_1_attn_lifted_tensor_3'
        'c_layers_2_blocks_0_attn_lifted_tensor_4'
        'c_layers_2_blocks_1_attn_lifted_tensor_5'
        'c_layers_2_blocks_2_attn_lifted_tensor_6'
        'c_layers_2_blocks_3_attn_lifted_tensor_7'
        'c_layers_2_blocks_4_attn_lifted_tensor_8'
        'c_layers_2_blocks_5_attn_lifted_tensor_9'
        'c_layers_3_blocks_0_attn_lifted_tensor_10'
        'c_layers_3_blocks_1_attn_lifted_tensor_11'
        'x'
    """
    p_layers_0_blocks_0_attn_q_bias = ph['p_layers_0_blocks_0_attn_q_bias']
    p_layers_0_blocks_0_attn_v_bias = ph['p_layers_0_blocks_0_attn_v_bias']
    p_layers_0_blocks_0_attn_qkv_weight = ph['p_layers_0_blocks_0_attn_qkv_weight']
    p_layers_0_blocks_0_attn_logit_scale = ph['p_layers_0_blocks_0_attn_logit_scale']
    p_layers_0_blocks_1_attn_q_bias = ph['p_layers_0_blocks_1_attn_q_bias']
    p_layers_0_blocks_1_attn_v_bias = ph['p_layers_0_blocks_1_attn_v_bias']
    p_layers_0_blocks_1_attn_qkv_weight = ph['p_layers_0_blocks_1_attn_qkv_weight']
    p_layers_0_blocks_1_attn_logit_scale = ph['p_layers_0_blocks_1_attn_logit_scale']
    p_layers_1_blocks_0_attn_q_bias = ph['p_layers_1_blocks_0_attn_q_bias']
    p_layers_1_blocks_0_attn_v_bias = ph['p_layers_1_blocks_0_attn_v_bias']
    p_layers_1_blocks_0_attn_qkv_weight = ph['p_layers_1_blocks_0_attn_qkv_weight']
    p_layers_1_blocks_0_attn_logit_scale = ph['p_layers_1_blocks_0_attn_logit_scale']
    p_layers_1_blocks_1_attn_q_bias = ph['p_layers_1_blocks_1_attn_q_bias']
    p_layers_1_blocks_1_attn_v_bias = ph['p_layers_1_blocks_1_attn_v_bias']
    p_layers_1_blocks_1_attn_qkv_weight = ph['p_layers_1_blocks_1_attn_qkv_weight']
    p_layers_1_blocks_1_attn_logit_scale = ph['p_layers_1_blocks_1_attn_logit_scale']
    p_layers_2_blocks_0_attn_q_bias = ph['p_layers_2_blocks_0_attn_q_bias']
    p_layers_2_blocks_0_attn_v_bias = ph['p_layers_2_blocks_0_attn_v_bias']
    p_layers_2_blocks_0_attn_qkv_weight = ph['p_layers_2_blocks_0_attn_qkv_weight']
    p_layers_2_blocks_0_attn_logit_scale = ph['p_layers_2_blocks_0_attn_logit_scale']
    p_layers_2_blocks_1_attn_q_bias = ph['p_layers_2_blocks_1_attn_q_bias']
    p_layers_2_blocks_1_attn_v_bias = ph['p_layers_2_blocks_1_attn_v_bias']
    p_layers_2_blocks_1_attn_qkv_weight = ph['p_layers_2_blocks_1_attn_qkv_weight']
    p_layers_2_blocks_1_attn_logit_scale = ph['p_layers_2_blocks_1_attn_logit_scale']
    p_layers_2_blocks_2_attn_q_bias = ph['p_layers_2_blocks_2_attn_q_bias']
    p_layers_2_blocks_2_attn_v_bias = ph['p_layers_2_blocks_2_attn_v_bias']
    p_layers_2_blocks_2_attn_qkv_weight = ph['p_layers_2_blocks_2_attn_qkv_weight']
    p_layers_2_blocks_2_attn_logit_scale = ph['p_layers_2_blocks_2_attn_logit_scale']
    p_layers_2_blocks_3_attn_q_bias = ph['p_layers_2_blocks_3_attn_q_bias']
    p_layers_2_blocks_3_attn_v_bias = ph['p_layers_2_blocks_3_attn_v_bias']
    p_layers_2_blocks_3_attn_qkv_weight = ph['p_layers_2_blocks_3_attn_qkv_weight']
    p_layers_2_blocks_3_attn_logit_scale = ph['p_layers_2_blocks_3_attn_logit_scale']
    p_layers_2_blocks_4_attn_q_bias = ph['p_layers_2_blocks_4_attn_q_bias']
    p_layers_2_blocks_4_attn_v_bias = ph['p_layers_2_blocks_4_attn_v_bias']
    p_layers_2_blocks_4_attn_qkv_weight = ph['p_layers_2_blocks_4_attn_qkv_weight']
    p_layers_2_blocks_4_attn_logit_scale = ph['p_layers_2_blocks_4_attn_logit_scale']
    p_layers_2_blocks_5_attn_q_bias = ph['p_layers_2_blocks_5_attn_q_bias']
    p_layers_2_blocks_5_attn_v_bias = ph['p_layers_2_blocks_5_attn_v_bias']
    p_layers_2_blocks_5_attn_qkv_weight = ph['p_layers_2_blocks_5_attn_qkv_weight']
    p_layers_2_blocks_5_attn_logit_scale = ph['p_layers_2_blocks_5_attn_logit_scale']
    p_layers_3_blocks_0_attn_q_bias = ph['p_layers_3_blocks_0_attn_q_bias']
    p_layers_3_blocks_0_attn_v_bias = ph['p_layers_3_blocks_0_attn_v_bias']
    p_layers_3_blocks_0_attn_qkv_weight = ph['p_layers_3_blocks_0_attn_qkv_weight']
    p_layers_3_blocks_0_attn_logit_scale = ph['p_layers_3_blocks_0_attn_logit_scale']
    p_layers_3_blocks_1_attn_q_bias = ph['p_layers_3_blocks_1_attn_q_bias']
    p_layers_3_blocks_1_attn_v_bias = ph['p_layers_3_blocks_1_attn_v_bias']
    p_layers_3_blocks_1_attn_qkv_weight = ph['p_layers_3_blocks_1_attn_qkv_weight']
    p_layers_3_blocks_1_attn_logit_scale = ph['p_layers_3_blocks_1_attn_logit_scale']
    p_patch_embed_proj_weight = ph['p_patch_embed_proj_weight']
    p_patch_embed_proj_bias = ph['p_patch_embed_proj_bias']
    p_patch_embed_norm_weight = ph['p_patch_embed_norm_weight']
    p_patch_embed_norm_bias = ph['p_patch_embed_norm_bias']
    p_layers_0_blocks_0_attn_cpb_mlp_0_weight = ph['p_layers_0_blocks_0_attn_cpb_mlp_0_weight']
    p_layers_0_blocks_0_attn_cpb_mlp_0_bias = ph['p_layers_0_blocks_0_attn_cpb_mlp_0_bias']
    p_layers_0_blocks_0_attn_cpb_mlp_2_weight = ph['p_layers_0_blocks_0_attn_cpb_mlp_2_weight']
    p_layers_0_blocks_0_attn_proj_weight = ph['p_layers_0_blocks_0_attn_proj_weight']
    p_layers_0_blocks_0_attn_proj_bias = ph['p_layers_0_blocks_0_attn_proj_bias']
    p_layers_0_blocks_0_norm1_weight = ph['p_layers_0_blocks_0_norm1_weight']
    p_layers_0_blocks_0_norm1_bias = ph['p_layers_0_blocks_0_norm1_bias']
    p_layers_0_blocks_0_mlp_fc1_weight = ph['p_layers_0_blocks_0_mlp_fc1_weight']
    p_layers_0_blocks_0_mlp_fc1_bias = ph['p_layers_0_blocks_0_mlp_fc1_bias']
    p_layers_0_blocks_0_mlp_fc2_weight = ph['p_layers_0_blocks_0_mlp_fc2_weight']
    p_layers_0_blocks_0_mlp_fc2_bias = ph['p_layers_0_blocks_0_mlp_fc2_bias']
    p_layers_0_blocks_0_norm2_weight = ph['p_layers_0_blocks_0_norm2_weight']
    p_layers_0_blocks_0_norm2_bias = ph['p_layers_0_blocks_0_norm2_bias']
    p_layers_0_blocks_1_attn_cpb_mlp_0_weight = ph['p_layers_0_blocks_1_attn_cpb_mlp_0_weight']
    p_layers_0_blocks_1_attn_cpb_mlp_0_bias = ph['p_layers_0_blocks_1_attn_cpb_mlp_0_bias']
    p_layers_0_blocks_1_attn_cpb_mlp_2_weight = ph['p_layers_0_blocks_1_attn_cpb_mlp_2_weight']
    p_layers_0_blocks_1_attn_proj_weight = ph['p_layers_0_blocks_1_attn_proj_weight']
    p_layers_0_blocks_1_attn_proj_bias = ph['p_layers_0_blocks_1_attn_proj_bias']
    p_layers_0_blocks_1_norm1_weight = ph['p_layers_0_blocks_1_norm1_weight']
    p_layers_0_blocks_1_norm1_bias = ph['p_layers_0_blocks_1_norm1_bias']
    p_layers_0_blocks_1_mlp_fc1_weight = ph['p_layers_0_blocks_1_mlp_fc1_weight']
    p_layers_0_blocks_1_mlp_fc1_bias = ph['p_layers_0_blocks_1_mlp_fc1_bias']
    p_layers_0_blocks_1_mlp_fc2_weight = ph['p_layers_0_blocks_1_mlp_fc2_weight']
    p_layers_0_blocks_1_mlp_fc2_bias = ph['p_layers_0_blocks_1_mlp_fc2_bias']
    p_layers_0_blocks_1_norm2_weight = ph['p_layers_0_blocks_1_norm2_weight']
    p_layers_0_blocks_1_norm2_bias = ph['p_layers_0_blocks_1_norm2_bias']
    p_layers_0_downsample_reduction_weight = ph['p_layers_0_downsample_reduction_weight']
    p_layers_0_downsample_norm_weight = ph['p_layers_0_downsample_norm_weight']
    p_layers_0_downsample_norm_bias = ph['p_layers_0_downsample_norm_bias']
    p_layers_1_blocks_0_attn_cpb_mlp_0_weight = ph['p_layers_1_blocks_0_attn_cpb_mlp_0_weight']
    p_layers_1_blocks_0_attn_cpb_mlp_0_bias = ph['p_layers_1_blocks_0_attn_cpb_mlp_0_bias']
    p_layers_1_blocks_0_attn_cpb_mlp_2_weight = ph['p_layers_1_blocks_0_attn_cpb_mlp_2_weight']
    p_layers_1_blocks_0_attn_proj_weight = ph['p_layers_1_blocks_0_attn_proj_weight']
    p_layers_1_blocks_0_attn_proj_bias = ph['p_layers_1_blocks_0_attn_proj_bias']
    p_layers_1_blocks_0_norm1_weight = ph['p_layers_1_blocks_0_norm1_weight']
    p_layers_1_blocks_0_norm1_bias = ph['p_layers_1_blocks_0_norm1_bias']
    p_layers_1_blocks_0_mlp_fc1_weight = ph['p_layers_1_blocks_0_mlp_fc1_weight']
    p_layers_1_blocks_0_mlp_fc1_bias = ph['p_layers_1_blocks_0_mlp_fc1_bias']
    p_layers_1_blocks_0_mlp_fc2_weight = ph['p_layers_1_blocks_0_mlp_fc2_weight']
    p_layers_1_blocks_0_mlp_fc2_bias = ph['p_layers_1_blocks_0_mlp_fc2_bias']
    p_layers_1_blocks_0_norm2_weight = ph['p_layers_1_blocks_0_norm2_weight']
    p_layers_1_blocks_0_norm2_bias = ph['p_layers_1_blocks_0_norm2_bias']
    p_layers_1_blocks_1_attn_cpb_mlp_0_weight = ph['p_layers_1_blocks_1_attn_cpb_mlp_0_weight']
    p_layers_1_blocks_1_attn_cpb_mlp_0_bias = ph['p_layers_1_blocks_1_attn_cpb_mlp_0_bias']
    p_layers_1_blocks_1_attn_cpb_mlp_2_weight = ph['p_layers_1_blocks_1_attn_cpb_mlp_2_weight']
    p_layers_1_blocks_1_attn_proj_weight = ph['p_layers_1_blocks_1_attn_proj_weight']
    p_layers_1_blocks_1_attn_proj_bias = ph['p_layers_1_blocks_1_attn_proj_bias']
    p_layers_1_blocks_1_norm1_weight = ph['p_layers_1_blocks_1_norm1_weight']
    p_layers_1_blocks_1_norm1_bias = ph['p_layers_1_blocks_1_norm1_bias']
    p_layers_1_blocks_1_mlp_fc1_weight = ph['p_layers_1_blocks_1_mlp_fc1_weight']
    p_layers_1_blocks_1_mlp_fc1_bias = ph['p_layers_1_blocks_1_mlp_fc1_bias']
    p_layers_1_blocks_1_mlp_fc2_weight = ph['p_layers_1_blocks_1_mlp_fc2_weight']
    p_layers_1_blocks_1_mlp_fc2_bias = ph['p_layers_1_blocks_1_mlp_fc2_bias']
    p_layers_1_blocks_1_norm2_weight = ph['p_layers_1_blocks_1_norm2_weight']
    p_layers_1_blocks_1_norm2_bias = ph['p_layers_1_blocks_1_norm2_bias']
    p_layers_1_downsample_reduction_weight = ph['p_layers_1_downsample_reduction_weight']
    p_layers_1_downsample_norm_weight = ph['p_layers_1_downsample_norm_weight']
    p_layers_1_downsample_norm_bias = ph['p_layers_1_downsample_norm_bias']
    p_layers_2_blocks_0_attn_cpb_mlp_0_weight = ph['p_layers_2_blocks_0_attn_cpb_mlp_0_weight']
    p_layers_2_blocks_0_attn_cpb_mlp_0_bias = ph['p_layers_2_blocks_0_attn_cpb_mlp_0_bias']
    p_layers_2_blocks_0_attn_cpb_mlp_2_weight = ph['p_layers_2_blocks_0_attn_cpb_mlp_2_weight']
    p_layers_2_blocks_0_attn_proj_weight = ph['p_layers_2_blocks_0_attn_proj_weight']
    p_layers_2_blocks_0_attn_proj_bias = ph['p_layers_2_blocks_0_attn_proj_bias']
    p_layers_2_blocks_0_norm1_weight = ph['p_layers_2_blocks_0_norm1_weight']
    p_layers_2_blocks_0_norm1_bias = ph['p_layers_2_blocks_0_norm1_bias']
    p_layers_2_blocks_0_mlp_fc1_weight = ph['p_layers_2_blocks_0_mlp_fc1_weight']
    p_layers_2_blocks_0_mlp_fc1_bias = ph['p_layers_2_blocks_0_mlp_fc1_bias']
    p_layers_2_blocks_0_mlp_fc2_weight = ph['p_layers_2_blocks_0_mlp_fc2_weight']
    p_layers_2_blocks_0_mlp_fc2_bias = ph['p_layers_2_blocks_0_mlp_fc2_bias']
    p_layers_2_blocks_0_norm2_weight = ph['p_layers_2_blocks_0_norm2_weight']
    p_layers_2_blocks_0_norm2_bias = ph['p_layers_2_blocks_0_norm2_bias']
    p_layers_2_blocks_1_attn_cpb_mlp_0_weight = ph['p_layers_2_blocks_1_attn_cpb_mlp_0_weight']
    p_layers_2_blocks_1_attn_cpb_mlp_0_bias = ph['p_layers_2_blocks_1_attn_cpb_mlp_0_bias']
    p_layers_2_blocks_1_attn_cpb_mlp_2_weight = ph['p_layers_2_blocks_1_attn_cpb_mlp_2_weight']
    p_layers_2_blocks_1_attn_proj_weight = ph['p_layers_2_blocks_1_attn_proj_weight']
    p_layers_2_blocks_1_attn_proj_bias = ph['p_layers_2_blocks_1_attn_proj_bias']
    p_layers_2_blocks_1_norm1_weight = ph['p_layers_2_blocks_1_norm1_weight']
    p_layers_2_blocks_1_norm1_bias = ph['p_layers_2_blocks_1_norm1_bias']
    p_layers_2_blocks_1_mlp_fc1_weight = ph['p_layers_2_blocks_1_mlp_fc1_weight']
    p_layers_2_blocks_1_mlp_fc1_bias = ph['p_layers_2_blocks_1_mlp_fc1_bias']
    p_layers_2_blocks_1_mlp_fc2_weight = ph['p_layers_2_blocks_1_mlp_fc2_weight']
    p_layers_2_blocks_1_mlp_fc2_bias = ph['p_layers_2_blocks_1_mlp_fc2_bias']
    p_layers_2_blocks_1_norm2_weight = ph['p_layers_2_blocks_1_norm2_weight']
    p_layers_2_blocks_1_norm2_bias = ph['p_layers_2_blocks_1_norm2_bias']
    p_layers_2_blocks_2_attn_cpb_mlp_0_weight = ph['p_layers_2_blocks_2_attn_cpb_mlp_0_weight']
    p_layers_2_blocks_2_attn_cpb_mlp_0_bias = ph['p_layers_2_blocks_2_attn_cpb_mlp_0_bias']
    p_layers_2_blocks_2_attn_cpb_mlp_2_weight = ph['p_layers_2_blocks_2_attn_cpb_mlp_2_weight']
    p_layers_2_blocks_2_attn_proj_weight = ph['p_layers_2_blocks_2_attn_proj_weight']
    p_layers_2_blocks_2_attn_proj_bias = ph['p_layers_2_blocks_2_attn_proj_bias']
    p_layers_2_blocks_2_norm1_weight = ph['p_layers_2_blocks_2_norm1_weight']
    p_layers_2_blocks_2_norm1_bias = ph['p_layers_2_blocks_2_norm1_bias']
    p_layers_2_blocks_2_mlp_fc1_weight = ph['p_layers_2_blocks_2_mlp_fc1_weight']
    p_layers_2_blocks_2_mlp_fc1_bias = ph['p_layers_2_blocks_2_mlp_fc1_bias']
    p_layers_2_blocks_2_mlp_fc2_weight = ph['p_layers_2_blocks_2_mlp_fc2_weight']
    p_layers_2_blocks_2_mlp_fc2_bias = ph['p_layers_2_blocks_2_mlp_fc2_bias']
    p_layers_2_blocks_2_norm2_weight = ph['p_layers_2_blocks_2_norm2_weight']
    p_layers_2_blocks_2_norm2_bias = ph['p_layers_2_blocks_2_norm2_bias']
    p_layers_2_blocks_3_attn_cpb_mlp_0_weight = ph['p_layers_2_blocks_3_attn_cpb_mlp_0_weight']
    p_layers_2_blocks_3_attn_cpb_mlp_0_bias = ph['p_layers_2_blocks_3_attn_cpb_mlp_0_bias']
    p_layers_2_blocks_3_attn_cpb_mlp_2_weight = ph['p_layers_2_blocks_3_attn_cpb_mlp_2_weight']
    p_layers_2_blocks_3_attn_proj_weight = ph['p_layers_2_blocks_3_attn_proj_weight']
    p_layers_2_blocks_3_attn_proj_bias = ph['p_layers_2_blocks_3_attn_proj_bias']
    p_layers_2_blocks_3_norm1_weight = ph['p_layers_2_blocks_3_norm1_weight']
    p_layers_2_blocks_3_norm1_bias = ph['p_layers_2_blocks_3_norm1_bias']
    p_layers_2_blocks_3_mlp_fc1_weight = ph['p_layers_2_blocks_3_mlp_fc1_weight']
    p_layers_2_blocks_3_mlp_fc1_bias = ph['p_layers_2_blocks_3_mlp_fc1_bias']
    p_layers_2_blocks_3_mlp_fc2_weight = ph['p_layers_2_blocks_3_mlp_fc2_weight']
    p_layers_2_blocks_3_mlp_fc2_bias = ph['p_layers_2_blocks_3_mlp_fc2_bias']
    p_layers_2_blocks_3_norm2_weight = ph['p_layers_2_blocks_3_norm2_weight']
    p_layers_2_blocks_3_norm2_bias = ph['p_layers_2_blocks_3_norm2_bias']
    p_layers_2_blocks_4_attn_cpb_mlp_0_weight = ph['p_layers_2_blocks_4_attn_cpb_mlp_0_weight']
    p_layers_2_blocks_4_attn_cpb_mlp_0_bias = ph['p_layers_2_blocks_4_attn_cpb_mlp_0_bias']
    p_layers_2_blocks_4_attn_cpb_mlp_2_weight = ph['p_layers_2_blocks_4_attn_cpb_mlp_2_weight']
    p_layers_2_blocks_4_attn_proj_weight = ph['p_layers_2_blocks_4_attn_proj_weight']
    p_layers_2_blocks_4_attn_proj_bias = ph['p_layers_2_blocks_4_attn_proj_bias']
    p_layers_2_blocks_4_norm1_weight = ph['p_layers_2_blocks_4_norm1_weight']
    p_layers_2_blocks_4_norm1_bias = ph['p_layers_2_blocks_4_norm1_bias']
    p_layers_2_blocks_4_mlp_fc1_weight = ph['p_layers_2_blocks_4_mlp_fc1_weight']
    p_layers_2_blocks_4_mlp_fc1_bias = ph['p_layers_2_blocks_4_mlp_fc1_bias']
    p_layers_2_blocks_4_mlp_fc2_weight = ph['p_layers_2_blocks_4_mlp_fc2_weight']
    p_layers_2_blocks_4_mlp_fc2_bias = ph['p_layers_2_blocks_4_mlp_fc2_bias']
    p_layers_2_blocks_4_norm2_weight = ph['p_layers_2_blocks_4_norm2_weight']
    p_layers_2_blocks_4_norm2_bias = ph['p_layers_2_blocks_4_norm2_bias']
    p_layers_2_blocks_5_attn_cpb_mlp_0_weight = ph['p_layers_2_blocks_5_attn_cpb_mlp_0_weight']
    p_layers_2_blocks_5_attn_cpb_mlp_0_bias = ph['p_layers_2_blocks_5_attn_cpb_mlp_0_bias']
    p_layers_2_blocks_5_attn_cpb_mlp_2_weight = ph['p_layers_2_blocks_5_attn_cpb_mlp_2_weight']
    p_layers_2_blocks_5_attn_proj_weight = ph['p_layers_2_blocks_5_attn_proj_weight']
    p_layers_2_blocks_5_attn_proj_bias = ph['p_layers_2_blocks_5_attn_proj_bias']
    p_layers_2_blocks_5_norm1_weight = ph['p_layers_2_blocks_5_norm1_weight']
    p_layers_2_blocks_5_norm1_bias = ph['p_layers_2_blocks_5_norm1_bias']
    p_layers_2_blocks_5_mlp_fc1_weight = ph['p_layers_2_blocks_5_mlp_fc1_weight']
    p_layers_2_blocks_5_mlp_fc1_bias = ph['p_layers_2_blocks_5_mlp_fc1_bias']
    p_layers_2_blocks_5_mlp_fc2_weight = ph['p_layers_2_blocks_5_mlp_fc2_weight']
    p_layers_2_blocks_5_mlp_fc2_bias = ph['p_layers_2_blocks_5_mlp_fc2_bias']
    p_layers_2_blocks_5_norm2_weight = ph['p_layers_2_blocks_5_norm2_weight']
    p_layers_2_blocks_5_norm2_bias = ph['p_layers_2_blocks_5_norm2_bias']
    p_layers_2_downsample_reduction_weight = ph['p_layers_2_downsample_reduction_weight']
    p_layers_2_downsample_norm_weight = ph['p_layers_2_downsample_norm_weight']
    p_layers_2_downsample_norm_bias = ph['p_layers_2_downsample_norm_bias']
    p_layers_3_blocks_0_attn_cpb_mlp_0_weight = ph['p_layers_3_blocks_0_attn_cpb_mlp_0_weight']
    p_layers_3_blocks_0_attn_cpb_mlp_0_bias = ph['p_layers_3_blocks_0_attn_cpb_mlp_0_bias']
    p_layers_3_blocks_0_attn_cpb_mlp_2_weight = ph['p_layers_3_blocks_0_attn_cpb_mlp_2_weight']
    p_layers_3_blocks_0_attn_proj_weight = ph['p_layers_3_blocks_0_attn_proj_weight']
    p_layers_3_blocks_0_attn_proj_bias = ph['p_layers_3_blocks_0_attn_proj_bias']
    p_layers_3_blocks_0_norm1_weight = ph['p_layers_3_blocks_0_norm1_weight']
    p_layers_3_blocks_0_norm1_bias = ph['p_layers_3_blocks_0_norm1_bias']
    p_layers_3_blocks_0_mlp_fc1_weight = ph['p_layers_3_blocks_0_mlp_fc1_weight']
    p_layers_3_blocks_0_mlp_fc1_bias = ph['p_layers_3_blocks_0_mlp_fc1_bias']
    p_layers_3_blocks_0_mlp_fc2_weight = ph['p_layers_3_blocks_0_mlp_fc2_weight']
    p_layers_3_blocks_0_mlp_fc2_bias = ph['p_layers_3_blocks_0_mlp_fc2_bias']
    p_layers_3_blocks_0_norm2_weight = ph['p_layers_3_blocks_0_norm2_weight']
    p_layers_3_blocks_0_norm2_bias = ph['p_layers_3_blocks_0_norm2_bias']
    p_layers_3_blocks_1_attn_cpb_mlp_0_weight = ph['p_layers_3_blocks_1_attn_cpb_mlp_0_weight']
    p_layers_3_blocks_1_attn_cpb_mlp_0_bias = ph['p_layers_3_blocks_1_attn_cpb_mlp_0_bias']
    p_layers_3_blocks_1_attn_cpb_mlp_2_weight = ph['p_layers_3_blocks_1_attn_cpb_mlp_2_weight']
    p_layers_3_blocks_1_attn_proj_weight = ph['p_layers_3_blocks_1_attn_proj_weight']
    p_layers_3_blocks_1_attn_proj_bias = ph['p_layers_3_blocks_1_attn_proj_bias']
    p_layers_3_blocks_1_norm1_weight = ph['p_layers_3_blocks_1_norm1_weight']
    p_layers_3_blocks_1_norm1_bias = ph['p_layers_3_blocks_1_norm1_bias']
    p_layers_3_blocks_1_mlp_fc1_weight = ph['p_layers_3_blocks_1_mlp_fc1_weight']
    p_layers_3_blocks_1_mlp_fc1_bias = ph['p_layers_3_blocks_1_mlp_fc1_bias']
    p_layers_3_blocks_1_mlp_fc2_weight = ph['p_layers_3_blocks_1_mlp_fc2_weight']
    p_layers_3_blocks_1_mlp_fc2_bias = ph['p_layers_3_blocks_1_mlp_fc2_bias']
    p_layers_3_blocks_1_norm2_weight = ph['p_layers_3_blocks_1_norm2_weight']
    p_layers_3_blocks_1_norm2_bias = ph['p_layers_3_blocks_1_norm2_bias']
    p_norm_weight = ph['p_norm_weight']
    p_norm_bias = ph['p_norm_bias']
    p_head_weight = ph['p_head_weight']
    p_head_bias = ph['p_head_bias']
    b_layers_0_blocks_0_attn_relative_coords_table = ph['b_layers_0_blocks_0_attn_relative_coords_table']
    b_layers_0_blocks_0_attn_relative_position_index = ph['b_layers_0_blocks_0_attn_relative_position_index']
    b_layers_0_blocks_1_attn_mask = ph['b_layers_0_blocks_1_attn_mask']
    b_layers_0_blocks_1_attn_relative_coords_table = ph['b_layers_0_blocks_1_attn_relative_coords_table']
    b_layers_0_blocks_1_attn_relative_position_index = ph['b_layers_0_blocks_1_attn_relative_position_index']
    b_layers_1_blocks_0_attn_relative_coords_table = ph['b_layers_1_blocks_0_attn_relative_coords_table']
    b_layers_1_blocks_0_attn_relative_position_index = ph['b_layers_1_blocks_0_attn_relative_position_index']
    b_layers_1_blocks_1_attn_mask = ph['b_layers_1_blocks_1_attn_mask']
    b_layers_1_blocks_1_attn_relative_coords_table = ph['b_layers_1_blocks_1_attn_relative_coords_table']
    b_layers_1_blocks_1_attn_relative_position_index = ph['b_layers_1_blocks_1_attn_relative_position_index']
    b_layers_2_blocks_0_attn_relative_coords_table = ph['b_layers_2_blocks_0_attn_relative_coords_table']
    b_layers_2_blocks_0_attn_relative_position_index = ph['b_layers_2_blocks_0_attn_relative_position_index']
    b_layers_2_blocks_1_attn_mask = ph['b_layers_2_blocks_1_attn_mask']
    b_layers_2_blocks_1_attn_relative_coords_table = ph['b_layers_2_blocks_1_attn_relative_coords_table']
    b_layers_2_blocks_1_attn_relative_position_index = ph['b_layers_2_blocks_1_attn_relative_position_index']
    b_layers_2_blocks_2_attn_relative_coords_table = ph['b_layers_2_blocks_2_attn_relative_coords_table']
    b_layers_2_blocks_2_attn_relative_position_index = ph['b_layers_2_blocks_2_attn_relative_position_index']
    b_layers_2_blocks_3_attn_mask = ph['b_layers_2_blocks_3_attn_mask']
    b_layers_2_blocks_3_attn_relative_coords_table = ph['b_layers_2_blocks_3_attn_relative_coords_table']
    b_layers_2_blocks_3_attn_relative_position_index = ph['b_layers_2_blocks_3_attn_relative_position_index']
    b_layers_2_blocks_4_attn_relative_coords_table = ph['b_layers_2_blocks_4_attn_relative_coords_table']
    b_layers_2_blocks_4_attn_relative_position_index = ph['b_layers_2_blocks_4_attn_relative_position_index']
    b_layers_2_blocks_5_attn_mask = ph['b_layers_2_blocks_5_attn_mask']
    b_layers_2_blocks_5_attn_relative_coords_table = ph['b_layers_2_blocks_5_attn_relative_coords_table']
    b_layers_2_blocks_5_attn_relative_position_index = ph['b_layers_2_blocks_5_attn_relative_position_index']
    b_layers_3_blocks_0_attn_relative_coords_table = ph['b_layers_3_blocks_0_attn_relative_coords_table']
    b_layers_3_blocks_0_attn_relative_position_index = ph['b_layers_3_blocks_0_attn_relative_position_index']
    b_layers_3_blocks_1_attn_relative_coords_table = ph['b_layers_3_blocks_1_attn_relative_coords_table']
    b_layers_3_blocks_1_attn_relative_position_index = ph['b_layers_3_blocks_1_attn_relative_position_index']
    c_layers_0_blocks_0_attn_lifted_tensor_0 = ph['c_layers_0_blocks_0_attn_lifted_tensor_0']
    c_layers_0_blocks_1_attn_lifted_tensor_1 = ph['c_layers_0_blocks_1_attn_lifted_tensor_1']
    c_layers_1_blocks_0_attn_lifted_tensor_2 = ph['c_layers_1_blocks_0_attn_lifted_tensor_2']
    c_layers_1_blocks_1_attn_lifted_tensor_3 = ph['c_layers_1_blocks_1_attn_lifted_tensor_3']
    c_layers_2_blocks_0_attn_lifted_tensor_4 = ph['c_layers_2_blocks_0_attn_lifted_tensor_4']
    c_layers_2_blocks_1_attn_lifted_tensor_5 = ph['c_layers_2_blocks_1_attn_lifted_tensor_5']
    c_layers_2_blocks_2_attn_lifted_tensor_6 = ph['c_layers_2_blocks_2_attn_lifted_tensor_6']
    c_layers_2_blocks_3_attn_lifted_tensor_7 = ph['c_layers_2_blocks_3_attn_lifted_tensor_7']
    c_layers_2_blocks_4_attn_lifted_tensor_8 = ph['c_layers_2_blocks_4_attn_lifted_tensor_8']
    c_layers_2_blocks_5_attn_lifted_tensor_9 = ph['c_layers_2_blocks_5_attn_lifted_tensor_9']
    c_layers_3_blocks_0_attn_lifted_tensor_10 = ph['c_layers_3_blocks_0_attn_lifted_tensor_10']
    c_layers_3_blocks_1_attn_lifted_tensor_11 = ph['c_layers_3_blocks_1_attn_lifted_tensor_11']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_patch_embed_proj_weight, p_patch_embed_proj_bias, [4, 4])
    flatten = torch.ops.aten.flatten.using_ints(conv2d, 2)
    transpose = torch.ops.aten.transpose.int(flatten, 1, 2)
    layer_norm = torch.ops.aten.layer_norm.default(transpose, [96], p_patch_embed_norm_weight, p_patch_embed_norm_bias)
    dropout = torch.ops.aten.dropout.default(layer_norm, 0.0, True)
    view = torch.ops.aten.view.default(dropout, [10, 56, 56, 96])
    view_1 = torch.ops.aten.view.default(view, [10, 8, 7, 8, 7, 96])
    permute = torch.ops.aten.permute.default(view_1, [0, 1, 3, 2, 4, 5])
    contiguous = torch.ops.aten.contiguous.default(permute)
    view_2 = torch.ops.aten.view.default(contiguous, [-1, 7, 7, 96])
    view_3 = torch.ops.aten.view.default(view_2, [-1, 49, 96])
    zeros_like = torch.ops.aten.zeros_like.default(p_layers_0_blocks_0_attn_v_bias, pin_memory=False)
    cat = torch.ops.aten.cat.default([p_layers_0_blocks_0_attn_q_bias, zeros_like, p_layers_0_blocks_0_attn_v_bias])
    linear = torch.ops.aten.linear.default(view_3, p_layers_0_blocks_0_attn_qkv_weight, cat)
    reshape = torch.ops.aten.reshape.default(linear, [640, 49, 3, 3, -1])
    permute_1 = torch.ops.aten.permute.default(reshape, [2, 0, 3, 1, 4])
    select = torch.ops.aten.select.int(permute_1, 0, 0)
    select_1 = torch.ops.aten.select.int(permute_1, 0, 1)
    select_2 = torch.ops.aten.select.int(permute_1, 0, 2)
    linalg_vector_norm = torch.ops.aten.linalg_vector_norm.default(select, 2.0, [-1], True)
    clamp_min = torch.ops.aten.clamp_min.default(linalg_vector_norm, 1e-12)
    expand_as = torch.ops.aten.expand_as.default(clamp_min, select)
    div = torch.ops.aten.div.Tensor(select, expand_as)
    linalg_vector_norm_1 = torch.ops.aten.linalg_vector_norm.default(select_1, 2.0, [-1], True)
    clamp_min_1 = torch.ops.aten.clamp_min.default(linalg_vector_norm_1, 1e-12)
    expand_as_1 = torch.ops.aten.expand_as.default(clamp_min_1, select_1)
    div_1 = torch.ops.aten.div.Tensor(select_1, expand_as_1)
    transpose_1 = torch.ops.aten.transpose.int(div_1, -2, -1)
    matmul = torch.ops.aten.matmul.default(div, transpose_1)
    to = torch.ops.aten.to.dtype_layout(p_layers_0_blocks_0_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy = torch.ops.aten.lift_fresh_copy.default(c_layers_0_blocks_0_attn_lifted_tensor_0)
    detach_ = torch.ops.aten.detach_.default(lift_fresh_copy)
    log = torch.ops.aten.log.default(detach_)
    clamp = torch.ops.aten.clamp.Tensor(to, None, log)
    exp = torch.ops.aten.exp.default(clamp)
    mul = torch.ops.aten.mul.Tensor(matmul, exp)
    linear_1 = torch.ops.aten.linear.default(b_layers_0_blocks_0_attn_relative_coords_table, p_layers_0_blocks_0_attn_cpb_mlp_0_weight, p_layers_0_blocks_0_attn_cpb_mlp_0_bias)
    relu_ = torch.ops.aten.relu_.default(linear_1)
    linear_2 = torch.ops.aten.linear.default(relu_, p_layers_0_blocks_0_attn_cpb_mlp_2_weight)
    view_4 = torch.ops.aten.view.default(linear_2, [-1, 3])
    view_5 = torch.ops.aten.view.default(b_layers_0_blocks_0_attn_relative_position_index, [-1])
    index = torch.ops.aten.index.Tensor(view_4, [view_5])
    view_6 = torch.ops.aten.view.default(index, [49, 49, -1])
    permute_2 = torch.ops.aten.permute.default(view_6, [2, 0, 1])
    contiguous_1 = torch.ops.aten.contiguous.default(permute_2)
    sigmoid = torch.ops.aten.sigmoid.default(contiguous_1)
    mul_1 = torch.ops.aten.mul.Tensor(sigmoid, 16)
    unsqueeze = torch.ops.aten.unsqueeze.default(mul_1, 0)
    add = torch.ops.aten.add.Tensor(mul, unsqueeze)
    softmax = torch.ops.aten.softmax.int(add, -1)
    dropout_1 = torch.ops.aten.dropout.default(softmax, 0.0, True)
    matmul_1 = torch.ops.aten.matmul.default(dropout_1, select_2)
    transpose_2 = torch.ops.aten.transpose.int(matmul_1, 1, 2)
    reshape_1 = torch.ops.aten.reshape.default(transpose_2, [640, 49, 96])
    linear_3 = torch.ops.aten.linear.default(reshape_1, p_layers_0_blocks_0_attn_proj_weight, p_layers_0_blocks_0_attn_proj_bias)
    dropout_2 = torch.ops.aten.dropout.default(linear_3, 0.0, True)
    view_7 = torch.ops.aten.view.default(dropout_2, [-1, 7, 7, 96])
    view_8 = torch.ops.aten.view.default(view_7, [10, 8, 8, 7, 7, -1])
    permute_3 = torch.ops.aten.permute.default(view_8, [0, 1, 3, 2, 4, 5])
    contiguous_2 = torch.ops.aten.contiguous.default(permute_3)
    view_9 = torch.ops.aten.view.default(contiguous_2, [10, 56, 56, -1])
    view_10 = torch.ops.aten.view.default(view_9, [10, 3136, 96])
    layer_norm_1 = torch.ops.aten.layer_norm.default(view_10, [96], p_layers_0_blocks_0_norm1_weight, p_layers_0_blocks_0_norm1_bias)
    add_1 = torch.ops.aten.add.Tensor(dropout, layer_norm_1)
    linear_4 = torch.ops.aten.linear.default(add_1, p_layers_0_blocks_0_mlp_fc1_weight, p_layers_0_blocks_0_mlp_fc1_bias)
    gelu = torch.ops.aten.gelu.default(linear_4)
    dropout_3 = torch.ops.aten.dropout.default(gelu, 0.0, True)
    linear_5 = torch.ops.aten.linear.default(dropout_3, p_layers_0_blocks_0_mlp_fc2_weight, p_layers_0_blocks_0_mlp_fc2_bias)
    dropout_4 = torch.ops.aten.dropout.default(linear_5, 0.0, True)
    layer_norm_2 = torch.ops.aten.layer_norm.default(dropout_4, [96], p_layers_0_blocks_0_norm2_weight, p_layers_0_blocks_0_norm2_bias)
    add_2 = torch.ops.aten.add.Tensor(add_1, layer_norm_2)
    view_11 = torch.ops.aten.view.default(add_2, [10, 56, 56, 96])
    roll = torch.ops.aten.roll.default(view_11, [-3, -3], [1, 2])
    view_12 = torch.ops.aten.view.default(roll, [10, 8, 7, 8, 7, 96])
    permute_4 = torch.ops.aten.permute.default(view_12, [0, 1, 3, 2, 4, 5])
    contiguous_3 = torch.ops.aten.contiguous.default(permute_4)
    view_13 = torch.ops.aten.view.default(contiguous_3, [-1, 7, 7, 96])
    view_14 = torch.ops.aten.view.default(view_13, [-1, 49, 96])
    zeros_like_1 = torch.ops.aten.zeros_like.default(p_layers_0_blocks_1_attn_v_bias, pin_memory=False)
    cat_1 = torch.ops.aten.cat.default([p_layers_0_blocks_1_attn_q_bias, zeros_like_1, p_layers_0_blocks_1_attn_v_bias])
    linear_6 = torch.ops.aten.linear.default(view_14, p_layers_0_blocks_1_attn_qkv_weight, cat_1)
    reshape_2 = torch.ops.aten.reshape.default(linear_6, [640, 49, 3, 3, -1])
    permute_5 = torch.ops.aten.permute.default(reshape_2, [2, 0, 3, 1, 4])
    select_3 = torch.ops.aten.select.int(permute_5, 0, 0)
    select_4 = torch.ops.aten.select.int(permute_5, 0, 1)
    select_5 = torch.ops.aten.select.int(permute_5, 0, 2)
    linalg_vector_norm_2 = torch.ops.aten.linalg_vector_norm.default(select_3, 2.0, [-1], True)
    clamp_min_2 = torch.ops.aten.clamp_min.default(linalg_vector_norm_2, 1e-12)
    expand_as_2 = torch.ops.aten.expand_as.default(clamp_min_2, select_3)
    div_2 = torch.ops.aten.div.Tensor(select_3, expand_as_2)
    linalg_vector_norm_3 = torch.ops.aten.linalg_vector_norm.default(select_4, 2.0, [-1], True)
    clamp_min_3 = torch.ops.aten.clamp_min.default(linalg_vector_norm_3, 1e-12)
    expand_as_3 = torch.ops.aten.expand_as.default(clamp_min_3, select_4)
    div_3 = torch.ops.aten.div.Tensor(select_4, expand_as_3)
    transpose_3 = torch.ops.aten.transpose.int(div_3, -2, -1)
    matmul_2 = torch.ops.aten.matmul.default(div_2, transpose_3)
    to_1 = torch.ops.aten.to.dtype_layout(p_layers_0_blocks_1_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy_1 = torch.ops.aten.lift_fresh_copy.default(c_layers_0_blocks_1_attn_lifted_tensor_1)
    detach__1 = torch.ops.aten.detach_.default(lift_fresh_copy_1)
    log_1 = torch.ops.aten.log.default(detach__1)
    clamp_1 = torch.ops.aten.clamp.Tensor(to_1, None, log_1)
    exp_1 = torch.ops.aten.exp.default(clamp_1)
    mul_2 = torch.ops.aten.mul.Tensor(matmul_2, exp_1)
    linear_7 = torch.ops.aten.linear.default(b_layers_0_blocks_1_attn_relative_coords_table, p_layers_0_blocks_1_attn_cpb_mlp_0_weight, p_layers_0_blocks_1_attn_cpb_mlp_0_bias)
    relu__1 = torch.ops.aten.relu_.default(linear_7)
    linear_8 = torch.ops.aten.linear.default(relu__1, p_layers_0_blocks_1_attn_cpb_mlp_2_weight)
    view_15 = torch.ops.aten.view.default(linear_8, [-1, 3])
    view_16 = torch.ops.aten.view.default(b_layers_0_blocks_1_attn_relative_position_index, [-1])
    index_1 = torch.ops.aten.index.Tensor(view_15, [view_16])
    view_17 = torch.ops.aten.view.default(index_1, [49, 49, -1])
    permute_6 = torch.ops.aten.permute.default(view_17, [2, 0, 1])
    contiguous_4 = torch.ops.aten.contiguous.default(permute_6)
    sigmoid_1 = torch.ops.aten.sigmoid.default(contiguous_4)
    mul_3 = torch.ops.aten.mul.Tensor(sigmoid_1, 16)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(mul_3, 0)
    add_3 = torch.ops.aten.add.Tensor(mul_2, unsqueeze_1)
    view_18 = torch.ops.aten.view.default(add_3, [10, 64, 3, 49, 49])
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(b_layers_0_blocks_1_attn_mask, 1)
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(unsqueeze_2, 0)
    add_4 = torch.ops.aten.add.Tensor(view_18, unsqueeze_3)
    view_19 = torch.ops.aten.view.default(add_4, [-1, 3, 49, 49])
    softmax_1 = torch.ops.aten.softmax.int(view_19, -1)
    dropout_5 = torch.ops.aten.dropout.default(softmax_1, 0.0, True)
    matmul_3 = torch.ops.aten.matmul.default(dropout_5, select_5)
    transpose_4 = torch.ops.aten.transpose.int(matmul_3, 1, 2)
    reshape_3 = torch.ops.aten.reshape.default(transpose_4, [640, 49, 96])
    linear_9 = torch.ops.aten.linear.default(reshape_3, p_layers_0_blocks_1_attn_proj_weight, p_layers_0_blocks_1_attn_proj_bias)
    dropout_6 = torch.ops.aten.dropout.default(linear_9, 0.0, True)
    view_20 = torch.ops.aten.view.default(dropout_6, [-1, 7, 7, 96])
    view_21 = torch.ops.aten.view.default(view_20, [10, 8, 8, 7, 7, -1])
    permute_7 = torch.ops.aten.permute.default(view_21, [0, 1, 3, 2, 4, 5])
    contiguous_5 = torch.ops.aten.contiguous.default(permute_7)
    view_22 = torch.ops.aten.view.default(contiguous_5, [10, 56, 56, -1])
    roll_1 = torch.ops.aten.roll.default(view_22, [3, 3], [1, 2])
    view_23 = torch.ops.aten.view.default(roll_1, [10, 3136, 96])
    layer_norm_3 = torch.ops.aten.layer_norm.default(view_23, [96], p_layers_0_blocks_1_norm1_weight, p_layers_0_blocks_1_norm1_bias)
    add_5 = torch.ops.aten.add.Tensor(add_2, layer_norm_3)
    linear_10 = torch.ops.aten.linear.default(add_5, p_layers_0_blocks_1_mlp_fc1_weight, p_layers_0_blocks_1_mlp_fc1_bias)
    gelu_1 = torch.ops.aten.gelu.default(linear_10)
    dropout_7 = torch.ops.aten.dropout.default(gelu_1, 0.0, True)
    linear_11 = torch.ops.aten.linear.default(dropout_7, p_layers_0_blocks_1_mlp_fc2_weight, p_layers_0_blocks_1_mlp_fc2_bias)
    dropout_8 = torch.ops.aten.dropout.default(linear_11, 0.0, True)
    layer_norm_4 = torch.ops.aten.layer_norm.default(dropout_8, [96], p_layers_0_blocks_1_norm2_weight, p_layers_0_blocks_1_norm2_bias)
    add_6 = torch.ops.aten.add.Tensor(add_5, layer_norm_4)
    view_24 = torch.ops.aten.view.default(add_6, [10, 56, 56, 96])
    slice_1 = torch.ops.aten.slice.Tensor(view_24, 0, 0, 9223372036854775807)
    slice_2 = torch.ops.aten.slice.Tensor(slice_1, 1, 0, 9223372036854775807, 2)
    slice_3 = torch.ops.aten.slice.Tensor(slice_2, 2, 0, 9223372036854775807, 2)
    slice_4 = torch.ops.aten.slice.Tensor(slice_3, 3, 0, 9223372036854775807)
    slice_5 = torch.ops.aten.slice.Tensor(view_24, 0, 0, 9223372036854775807)
    slice_6 = torch.ops.aten.slice.Tensor(slice_5, 1, 1, 9223372036854775807, 2)
    slice_7 = torch.ops.aten.slice.Tensor(slice_6, 2, 0, 9223372036854775807, 2)
    slice_8 = torch.ops.aten.slice.Tensor(slice_7, 3, 0, 9223372036854775807)
    slice_9 = torch.ops.aten.slice.Tensor(view_24, 0, 0, 9223372036854775807)
    slice_10 = torch.ops.aten.slice.Tensor(slice_9, 1, 0, 9223372036854775807, 2)
    slice_11 = torch.ops.aten.slice.Tensor(slice_10, 2, 1, 9223372036854775807, 2)
    slice_12 = torch.ops.aten.slice.Tensor(slice_11, 3, 0, 9223372036854775807)
    slice_13 = torch.ops.aten.slice.Tensor(view_24, 0, 0, 9223372036854775807)
    slice_14 = torch.ops.aten.slice.Tensor(slice_13, 1, 1, 9223372036854775807, 2)
    slice_15 = torch.ops.aten.slice.Tensor(slice_14, 2, 1, 9223372036854775807, 2)
    slice_16 = torch.ops.aten.slice.Tensor(slice_15, 3, 0, 9223372036854775807)
    cat_2 = torch.ops.aten.cat.default([slice_4, slice_8, slice_12, slice_16], -1)
    view_25 = torch.ops.aten.view.default(cat_2, [10, -1, 384])
    linear_12 = torch.ops.aten.linear.default(view_25, p_layers_0_downsample_reduction_weight)
    layer_norm_5 = torch.ops.aten.layer_norm.default(linear_12, [192], p_layers_0_downsample_norm_weight, p_layers_0_downsample_norm_bias)
    view_26 = torch.ops.aten.view.default(layer_norm_5, [10, 28, 28, 192])
    view_27 = torch.ops.aten.view.default(view_26, [10, 4, 7, 4, 7, 192])
    permute_8 = torch.ops.aten.permute.default(view_27, [0, 1, 3, 2, 4, 5])
    contiguous_6 = torch.ops.aten.contiguous.default(permute_8)
    view_28 = torch.ops.aten.view.default(contiguous_6, [-1, 7, 7, 192])
    view_29 = torch.ops.aten.view.default(view_28, [-1, 49, 192])
    zeros_like_2 = torch.ops.aten.zeros_like.default(p_layers_1_blocks_0_attn_v_bias, pin_memory=False)
    cat_3 = torch.ops.aten.cat.default([p_layers_1_blocks_0_attn_q_bias, zeros_like_2, p_layers_1_blocks_0_attn_v_bias])
    linear_13 = torch.ops.aten.linear.default(view_29, p_layers_1_blocks_0_attn_qkv_weight, cat_3)
    reshape_4 = torch.ops.aten.reshape.default(linear_13, [160, 49, 3, 6, -1])
    permute_9 = torch.ops.aten.permute.default(reshape_4, [2, 0, 3, 1, 4])
    select_6 = torch.ops.aten.select.int(permute_9, 0, 0)
    select_7 = torch.ops.aten.select.int(permute_9, 0, 1)
    select_8 = torch.ops.aten.select.int(permute_9, 0, 2)
    linalg_vector_norm_4 = torch.ops.aten.linalg_vector_norm.default(select_6, 2.0, [-1], True)
    clamp_min_4 = torch.ops.aten.clamp_min.default(linalg_vector_norm_4, 1e-12)
    expand_as_4 = torch.ops.aten.expand_as.default(clamp_min_4, select_6)
    div_4 = torch.ops.aten.div.Tensor(select_6, expand_as_4)
    linalg_vector_norm_5 = torch.ops.aten.linalg_vector_norm.default(select_7, 2.0, [-1], True)
    clamp_min_5 = torch.ops.aten.clamp_min.default(linalg_vector_norm_5, 1e-12)
    expand_as_5 = torch.ops.aten.expand_as.default(clamp_min_5, select_7)
    div_5 = torch.ops.aten.div.Tensor(select_7, expand_as_5)
    transpose_5 = torch.ops.aten.transpose.int(div_5, -2, -1)
    matmul_4 = torch.ops.aten.matmul.default(div_4, transpose_5)
    to_2 = torch.ops.aten.to.dtype_layout(p_layers_1_blocks_0_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy_2 = torch.ops.aten.lift_fresh_copy.default(c_layers_1_blocks_0_attn_lifted_tensor_2)
    detach__2 = torch.ops.aten.detach_.default(lift_fresh_copy_2)
    log_2 = torch.ops.aten.log.default(detach__2)
    clamp_2 = torch.ops.aten.clamp.Tensor(to_2, None, log_2)
    exp_2 = torch.ops.aten.exp.default(clamp_2)
    mul_4 = torch.ops.aten.mul.Tensor(matmul_4, exp_2)
    linear_14 = torch.ops.aten.linear.default(b_layers_1_blocks_0_attn_relative_coords_table, p_layers_1_blocks_0_attn_cpb_mlp_0_weight, p_layers_1_blocks_0_attn_cpb_mlp_0_bias)
    relu__2 = torch.ops.aten.relu_.default(linear_14)
    linear_15 = torch.ops.aten.linear.default(relu__2, p_layers_1_blocks_0_attn_cpb_mlp_2_weight)
    view_30 = torch.ops.aten.view.default(linear_15, [-1, 6])
    view_31 = torch.ops.aten.view.default(b_layers_1_blocks_0_attn_relative_position_index, [-1])
    index_2 = torch.ops.aten.index.Tensor(view_30, [view_31])
    view_32 = torch.ops.aten.view.default(index_2, [49, 49, -1])
    permute_10 = torch.ops.aten.permute.default(view_32, [2, 0, 1])
    contiguous_7 = torch.ops.aten.contiguous.default(permute_10)
    sigmoid_2 = torch.ops.aten.sigmoid.default(contiguous_7)
    mul_5 = torch.ops.aten.mul.Tensor(sigmoid_2, 16)
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(mul_5, 0)
    add_7 = torch.ops.aten.add.Tensor(mul_4, unsqueeze_4)
    softmax_2 = torch.ops.aten.softmax.int(add_7, -1)
    dropout_9 = torch.ops.aten.dropout.default(softmax_2, 0.0, True)
    matmul_5 = torch.ops.aten.matmul.default(dropout_9, select_8)
    transpose_6 = torch.ops.aten.transpose.int(matmul_5, 1, 2)
    reshape_5 = torch.ops.aten.reshape.default(transpose_6, [160, 49, 192])
    linear_16 = torch.ops.aten.linear.default(reshape_5, p_layers_1_blocks_0_attn_proj_weight, p_layers_1_blocks_0_attn_proj_bias)
    dropout_10 = torch.ops.aten.dropout.default(linear_16, 0.0, True)
    view_33 = torch.ops.aten.view.default(dropout_10, [-1, 7, 7, 192])
    view_34 = torch.ops.aten.view.default(view_33, [10, 4, 4, 7, 7, -1])
    permute_11 = torch.ops.aten.permute.default(view_34, [0, 1, 3, 2, 4, 5])
    contiguous_8 = torch.ops.aten.contiguous.default(permute_11)
    view_35 = torch.ops.aten.view.default(contiguous_8, [10, 28, 28, -1])
    view_36 = torch.ops.aten.view.default(view_35, [10, 784, 192])
    layer_norm_6 = torch.ops.aten.layer_norm.default(view_36, [192], p_layers_1_blocks_0_norm1_weight, p_layers_1_blocks_0_norm1_bias)
    add_8 = torch.ops.aten.add.Tensor(layer_norm_5, layer_norm_6)
    linear_17 = torch.ops.aten.linear.default(add_8, p_layers_1_blocks_0_mlp_fc1_weight, p_layers_1_blocks_0_mlp_fc1_bias)
    gelu_2 = torch.ops.aten.gelu.default(linear_17)
    dropout_11 = torch.ops.aten.dropout.default(gelu_2, 0.0, True)
    linear_18 = torch.ops.aten.linear.default(dropout_11, p_layers_1_blocks_0_mlp_fc2_weight, p_layers_1_blocks_0_mlp_fc2_bias)
    dropout_12 = torch.ops.aten.dropout.default(linear_18, 0.0, True)
    layer_norm_7 = torch.ops.aten.layer_norm.default(dropout_12, [192], p_layers_1_blocks_0_norm2_weight, p_layers_1_blocks_0_norm2_bias)
    add_9 = torch.ops.aten.add.Tensor(add_8, layer_norm_7)
    view_37 = torch.ops.aten.view.default(add_9, [10, 28, 28, 192])
    roll_2 = torch.ops.aten.roll.default(view_37, [-3, -3], [1, 2])
    view_38 = torch.ops.aten.view.default(roll_2, [10, 4, 7, 4, 7, 192])
    permute_12 = torch.ops.aten.permute.default(view_38, [0, 1, 3, 2, 4, 5])
    contiguous_9 = torch.ops.aten.contiguous.default(permute_12)
    view_39 = torch.ops.aten.view.default(contiguous_9, [-1, 7, 7, 192])
    view_40 = torch.ops.aten.view.default(view_39, [-1, 49, 192])
    zeros_like_3 = torch.ops.aten.zeros_like.default(p_layers_1_blocks_1_attn_v_bias, pin_memory=False)
    cat_4 = torch.ops.aten.cat.default([p_layers_1_blocks_1_attn_q_bias, zeros_like_3, p_layers_1_blocks_1_attn_v_bias])
    linear_19 = torch.ops.aten.linear.default(view_40, p_layers_1_blocks_1_attn_qkv_weight, cat_4)
    reshape_6 = torch.ops.aten.reshape.default(linear_19, [160, 49, 3, 6, -1])
    permute_13 = torch.ops.aten.permute.default(reshape_6, [2, 0, 3, 1, 4])
    select_9 = torch.ops.aten.select.int(permute_13, 0, 0)
    select_10 = torch.ops.aten.select.int(permute_13, 0, 1)
    select_11 = torch.ops.aten.select.int(permute_13, 0, 2)
    linalg_vector_norm_6 = torch.ops.aten.linalg_vector_norm.default(select_9, 2.0, [-1], True)
    clamp_min_6 = torch.ops.aten.clamp_min.default(linalg_vector_norm_6, 1e-12)
    expand_as_6 = torch.ops.aten.expand_as.default(clamp_min_6, select_9)
    div_6 = torch.ops.aten.div.Tensor(select_9, expand_as_6)
    linalg_vector_norm_7 = torch.ops.aten.linalg_vector_norm.default(select_10, 2.0, [-1], True)
    clamp_min_7 = torch.ops.aten.clamp_min.default(linalg_vector_norm_7, 1e-12)
    expand_as_7 = torch.ops.aten.expand_as.default(clamp_min_7, select_10)
    div_7 = torch.ops.aten.div.Tensor(select_10, expand_as_7)
    transpose_7 = torch.ops.aten.transpose.int(div_7, -2, -1)
    matmul_6 = torch.ops.aten.matmul.default(div_6, transpose_7)
    to_3 = torch.ops.aten.to.dtype_layout(p_layers_1_blocks_1_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy_3 = torch.ops.aten.lift_fresh_copy.default(c_layers_1_blocks_1_attn_lifted_tensor_3)
    detach__3 = torch.ops.aten.detach_.default(lift_fresh_copy_3)
    log_3 = torch.ops.aten.log.default(detach__3)
    clamp_3 = torch.ops.aten.clamp.Tensor(to_3, None, log_3)
    exp_3 = torch.ops.aten.exp.default(clamp_3)
    mul_6 = torch.ops.aten.mul.Tensor(matmul_6, exp_3)
    linear_20 = torch.ops.aten.linear.default(b_layers_1_blocks_1_attn_relative_coords_table, p_layers_1_blocks_1_attn_cpb_mlp_0_weight, p_layers_1_blocks_1_attn_cpb_mlp_0_bias)
    relu__3 = torch.ops.aten.relu_.default(linear_20)
    linear_21 = torch.ops.aten.linear.default(relu__3, p_layers_1_blocks_1_attn_cpb_mlp_2_weight)
    view_41 = torch.ops.aten.view.default(linear_21, [-1, 6])
    view_42 = torch.ops.aten.view.default(b_layers_1_blocks_1_attn_relative_position_index, [-1])
    index_3 = torch.ops.aten.index.Tensor(view_41, [view_42])
    view_43 = torch.ops.aten.view.default(index_3, [49, 49, -1])
    permute_14 = torch.ops.aten.permute.default(view_43, [2, 0, 1])
    contiguous_10 = torch.ops.aten.contiguous.default(permute_14)
    sigmoid_3 = torch.ops.aten.sigmoid.default(contiguous_10)
    mul_7 = torch.ops.aten.mul.Tensor(sigmoid_3, 16)
    unsqueeze_5 = torch.ops.aten.unsqueeze.default(mul_7, 0)
    add_10 = torch.ops.aten.add.Tensor(mul_6, unsqueeze_5)
    view_44 = torch.ops.aten.view.default(add_10, [10, 16, 6, 49, 49])
    unsqueeze_6 = torch.ops.aten.unsqueeze.default(b_layers_1_blocks_1_attn_mask, 1)
    unsqueeze_7 = torch.ops.aten.unsqueeze.default(unsqueeze_6, 0)
    add_11 = torch.ops.aten.add.Tensor(view_44, unsqueeze_7)
    view_45 = torch.ops.aten.view.default(add_11, [-1, 6, 49, 49])
    softmax_3 = torch.ops.aten.softmax.int(view_45, -1)
    dropout_13 = torch.ops.aten.dropout.default(softmax_3, 0.0, True)
    matmul_7 = torch.ops.aten.matmul.default(dropout_13, select_11)
    transpose_8 = torch.ops.aten.transpose.int(matmul_7, 1, 2)
    reshape_7 = torch.ops.aten.reshape.default(transpose_8, [160, 49, 192])
    linear_22 = torch.ops.aten.linear.default(reshape_7, p_layers_1_blocks_1_attn_proj_weight, p_layers_1_blocks_1_attn_proj_bias)
    dropout_14 = torch.ops.aten.dropout.default(linear_22, 0.0, True)
    view_46 = torch.ops.aten.view.default(dropout_14, [-1, 7, 7, 192])
    view_47 = torch.ops.aten.view.default(view_46, [10, 4, 4, 7, 7, -1])
    permute_15 = torch.ops.aten.permute.default(view_47, [0, 1, 3, 2, 4, 5])
    contiguous_11 = torch.ops.aten.contiguous.default(permute_15)
    view_48 = torch.ops.aten.view.default(contiguous_11, [10, 28, 28, -1])
    roll_3 = torch.ops.aten.roll.default(view_48, [3, 3], [1, 2])
    view_49 = torch.ops.aten.view.default(roll_3, [10, 784, 192])
    layer_norm_8 = torch.ops.aten.layer_norm.default(view_49, [192], p_layers_1_blocks_1_norm1_weight, p_layers_1_blocks_1_norm1_bias)
    add_12 = torch.ops.aten.add.Tensor(add_9, layer_norm_8)
    linear_23 = torch.ops.aten.linear.default(add_12, p_layers_1_blocks_1_mlp_fc1_weight, p_layers_1_blocks_1_mlp_fc1_bias)
    gelu_3 = torch.ops.aten.gelu.default(linear_23)
    dropout_15 = torch.ops.aten.dropout.default(gelu_3, 0.0, True)
    linear_24 = torch.ops.aten.linear.default(dropout_15, p_layers_1_blocks_1_mlp_fc2_weight, p_layers_1_blocks_1_mlp_fc2_bias)
    dropout_16 = torch.ops.aten.dropout.default(linear_24, 0.0, True)
    layer_norm_9 = torch.ops.aten.layer_norm.default(dropout_16, [192], p_layers_1_blocks_1_norm2_weight, p_layers_1_blocks_1_norm2_bias)
    add_13 = torch.ops.aten.add.Tensor(add_12, layer_norm_9)
    view_50 = torch.ops.aten.view.default(add_13, [10, 28, 28, 192])
    slice_17 = torch.ops.aten.slice.Tensor(view_50, 0, 0, 9223372036854775807)
    slice_18 = torch.ops.aten.slice.Tensor(slice_17, 1, 0, 9223372036854775807, 2)
    slice_19 = torch.ops.aten.slice.Tensor(slice_18, 2, 0, 9223372036854775807, 2)
    slice_20 = torch.ops.aten.slice.Tensor(slice_19, 3, 0, 9223372036854775807)
    slice_21 = torch.ops.aten.slice.Tensor(view_50, 0, 0, 9223372036854775807)
    slice_22 = torch.ops.aten.slice.Tensor(slice_21, 1, 1, 9223372036854775807, 2)
    slice_23 = torch.ops.aten.slice.Tensor(slice_22, 2, 0, 9223372036854775807, 2)
    slice_24 = torch.ops.aten.slice.Tensor(slice_23, 3, 0, 9223372036854775807)
    slice_25 = torch.ops.aten.slice.Tensor(view_50, 0, 0, 9223372036854775807)
    slice_26 = torch.ops.aten.slice.Tensor(slice_25, 1, 0, 9223372036854775807, 2)
    slice_27 = torch.ops.aten.slice.Tensor(slice_26, 2, 1, 9223372036854775807, 2)
    slice_28 = torch.ops.aten.slice.Tensor(slice_27, 3, 0, 9223372036854775807)
    slice_29 = torch.ops.aten.slice.Tensor(view_50, 0, 0, 9223372036854775807)
    slice_30 = torch.ops.aten.slice.Tensor(slice_29, 1, 1, 9223372036854775807, 2)
    slice_31 = torch.ops.aten.slice.Tensor(slice_30, 2, 1, 9223372036854775807, 2)
    slice_32 = torch.ops.aten.slice.Tensor(slice_31, 3, 0, 9223372036854775807)
    cat_5 = torch.ops.aten.cat.default([slice_20, slice_24, slice_28, slice_32], -1)
    view_51 = torch.ops.aten.view.default(cat_5, [10, -1, 768])
    linear_25 = torch.ops.aten.linear.default(view_51, p_layers_1_downsample_reduction_weight)
    layer_norm_10 = torch.ops.aten.layer_norm.default(linear_25, [384], p_layers_1_downsample_norm_weight, p_layers_1_downsample_norm_bias)
    view_52 = torch.ops.aten.view.default(layer_norm_10, [10, 14, 14, 384])
    view_53 = torch.ops.aten.view.default(view_52, [10, 2, 7, 2, 7, 384])
    permute_16 = torch.ops.aten.permute.default(view_53, [0, 1, 3, 2, 4, 5])
    contiguous_12 = torch.ops.aten.contiguous.default(permute_16)
    view_54 = torch.ops.aten.view.default(contiguous_12, [-1, 7, 7, 384])
    view_55 = torch.ops.aten.view.default(view_54, [-1, 49, 384])
    zeros_like_4 = torch.ops.aten.zeros_like.default(p_layers_2_blocks_0_attn_v_bias, pin_memory=False)
    cat_6 = torch.ops.aten.cat.default([p_layers_2_blocks_0_attn_q_bias, zeros_like_4, p_layers_2_blocks_0_attn_v_bias])
    linear_26 = torch.ops.aten.linear.default(view_55, p_layers_2_blocks_0_attn_qkv_weight, cat_6)
    reshape_8 = torch.ops.aten.reshape.default(linear_26, [40, 49, 3, 12, -1])
    permute_17 = torch.ops.aten.permute.default(reshape_8, [2, 0, 3, 1, 4])
    select_12 = torch.ops.aten.select.int(permute_17, 0, 0)
    select_13 = torch.ops.aten.select.int(permute_17, 0, 1)
    select_14 = torch.ops.aten.select.int(permute_17, 0, 2)
    linalg_vector_norm_8 = torch.ops.aten.linalg_vector_norm.default(select_12, 2.0, [-1], True)
    clamp_min_8 = torch.ops.aten.clamp_min.default(linalg_vector_norm_8, 1e-12)
    expand_as_8 = torch.ops.aten.expand_as.default(clamp_min_8, select_12)
    div_8 = torch.ops.aten.div.Tensor(select_12, expand_as_8)
    linalg_vector_norm_9 = torch.ops.aten.linalg_vector_norm.default(select_13, 2.0, [-1], True)
    clamp_min_9 = torch.ops.aten.clamp_min.default(linalg_vector_norm_9, 1e-12)
    expand_as_9 = torch.ops.aten.expand_as.default(clamp_min_9, select_13)
    div_9 = torch.ops.aten.div.Tensor(select_13, expand_as_9)
    transpose_9 = torch.ops.aten.transpose.int(div_9, -2, -1)
    matmul_8 = torch.ops.aten.matmul.default(div_8, transpose_9)
    to_4 = torch.ops.aten.to.dtype_layout(p_layers_2_blocks_0_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy_4 = torch.ops.aten.lift_fresh_copy.default(c_layers_2_blocks_0_attn_lifted_tensor_4)
    detach__4 = torch.ops.aten.detach_.default(lift_fresh_copy_4)
    log_4 = torch.ops.aten.log.default(detach__4)
    clamp_4 = torch.ops.aten.clamp.Tensor(to_4, None, log_4)
    exp_4 = torch.ops.aten.exp.default(clamp_4)
    mul_8 = torch.ops.aten.mul.Tensor(matmul_8, exp_4)
    linear_27 = torch.ops.aten.linear.default(b_layers_2_blocks_0_attn_relative_coords_table, p_layers_2_blocks_0_attn_cpb_mlp_0_weight, p_layers_2_blocks_0_attn_cpb_mlp_0_bias)
    relu__4 = torch.ops.aten.relu_.default(linear_27)
    linear_28 = torch.ops.aten.linear.default(relu__4, p_layers_2_blocks_0_attn_cpb_mlp_2_weight)
    view_56 = torch.ops.aten.view.default(linear_28, [-1, 12])
    view_57 = torch.ops.aten.view.default(b_layers_2_blocks_0_attn_relative_position_index, [-1])
    index_4 = torch.ops.aten.index.Tensor(view_56, [view_57])
    view_58 = torch.ops.aten.view.default(index_4, [49, 49, -1])
    permute_18 = torch.ops.aten.permute.default(view_58, [2, 0, 1])
    contiguous_13 = torch.ops.aten.contiguous.default(permute_18)
    sigmoid_4 = torch.ops.aten.sigmoid.default(contiguous_13)
    mul_9 = torch.ops.aten.mul.Tensor(sigmoid_4, 16)
    unsqueeze_8 = torch.ops.aten.unsqueeze.default(mul_9, 0)
    add_14 = torch.ops.aten.add.Tensor(mul_8, unsqueeze_8)
    softmax_4 = torch.ops.aten.softmax.int(add_14, -1)
    dropout_17 = torch.ops.aten.dropout.default(softmax_4, 0.0, True)
    matmul_9 = torch.ops.aten.matmul.default(dropout_17, select_14)
    transpose_10 = torch.ops.aten.transpose.int(matmul_9, 1, 2)
    reshape_9 = torch.ops.aten.reshape.default(transpose_10, [40, 49, 384])
    linear_29 = torch.ops.aten.linear.default(reshape_9, p_layers_2_blocks_0_attn_proj_weight, p_layers_2_blocks_0_attn_proj_bias)
    dropout_18 = torch.ops.aten.dropout.default(linear_29, 0.0, True)
    view_59 = torch.ops.aten.view.default(dropout_18, [-1, 7, 7, 384])
    view_60 = torch.ops.aten.view.default(view_59, [10, 2, 2, 7, 7, -1])
    permute_19 = torch.ops.aten.permute.default(view_60, [0, 1, 3, 2, 4, 5])
    contiguous_14 = torch.ops.aten.contiguous.default(permute_19)
    view_61 = torch.ops.aten.view.default(contiguous_14, [10, 14, 14, -1])
    view_62 = torch.ops.aten.view.default(view_61, [10, 196, 384])
    layer_norm_11 = torch.ops.aten.layer_norm.default(view_62, [384], p_layers_2_blocks_0_norm1_weight, p_layers_2_blocks_0_norm1_bias)
    add_15 = torch.ops.aten.add.Tensor(layer_norm_10, layer_norm_11)
    linear_30 = torch.ops.aten.linear.default(add_15, p_layers_2_blocks_0_mlp_fc1_weight, p_layers_2_blocks_0_mlp_fc1_bias)
    gelu_4 = torch.ops.aten.gelu.default(linear_30)
    dropout_19 = torch.ops.aten.dropout.default(gelu_4, 0.0, True)
    linear_31 = torch.ops.aten.linear.default(dropout_19, p_layers_2_blocks_0_mlp_fc2_weight, p_layers_2_blocks_0_mlp_fc2_bias)
    dropout_20 = torch.ops.aten.dropout.default(linear_31, 0.0, True)
    layer_norm_12 = torch.ops.aten.layer_norm.default(dropout_20, [384], p_layers_2_blocks_0_norm2_weight, p_layers_2_blocks_0_norm2_bias)
    add_16 = torch.ops.aten.add.Tensor(add_15, layer_norm_12)
    view_63 = torch.ops.aten.view.default(add_16, [10, 14, 14, 384])
    roll_4 = torch.ops.aten.roll.default(view_63, [-3, -3], [1, 2])
    view_64 = torch.ops.aten.view.default(roll_4, [10, 2, 7, 2, 7, 384])
    permute_20 = torch.ops.aten.permute.default(view_64, [0, 1, 3, 2, 4, 5])
    contiguous_15 = torch.ops.aten.contiguous.default(permute_20)
    view_65 = torch.ops.aten.view.default(contiguous_15, [-1, 7, 7, 384])
    view_66 = torch.ops.aten.view.default(view_65, [-1, 49, 384])
    zeros_like_5 = torch.ops.aten.zeros_like.default(p_layers_2_blocks_1_attn_v_bias, pin_memory=False)
    cat_7 = torch.ops.aten.cat.default([p_layers_2_blocks_1_attn_q_bias, zeros_like_5, p_layers_2_blocks_1_attn_v_bias])
    linear_32 = torch.ops.aten.linear.default(view_66, p_layers_2_blocks_1_attn_qkv_weight, cat_7)
    reshape_10 = torch.ops.aten.reshape.default(linear_32, [40, 49, 3, 12, -1])
    permute_21 = torch.ops.aten.permute.default(reshape_10, [2, 0, 3, 1, 4])
    select_15 = torch.ops.aten.select.int(permute_21, 0, 0)
    select_16 = torch.ops.aten.select.int(permute_21, 0, 1)
    select_17 = torch.ops.aten.select.int(permute_21, 0, 2)
    linalg_vector_norm_10 = torch.ops.aten.linalg_vector_norm.default(select_15, 2.0, [-1], True)
    clamp_min_10 = torch.ops.aten.clamp_min.default(linalg_vector_norm_10, 1e-12)
    expand_as_10 = torch.ops.aten.expand_as.default(clamp_min_10, select_15)
    div_10 = torch.ops.aten.div.Tensor(select_15, expand_as_10)
    linalg_vector_norm_11 = torch.ops.aten.linalg_vector_norm.default(select_16, 2.0, [-1], True)
    clamp_min_11 = torch.ops.aten.clamp_min.default(linalg_vector_norm_11, 1e-12)
    expand_as_11 = torch.ops.aten.expand_as.default(clamp_min_11, select_16)
    div_11 = torch.ops.aten.div.Tensor(select_16, expand_as_11)
    transpose_11 = torch.ops.aten.transpose.int(div_11, -2, -1)
    matmul_10 = torch.ops.aten.matmul.default(div_10, transpose_11)
    to_5 = torch.ops.aten.to.dtype_layout(p_layers_2_blocks_1_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy_5 = torch.ops.aten.lift_fresh_copy.default(c_layers_2_blocks_1_attn_lifted_tensor_5)
    detach__5 = torch.ops.aten.detach_.default(lift_fresh_copy_5)
    log_5 = torch.ops.aten.log.default(detach__5)
    clamp_5 = torch.ops.aten.clamp.Tensor(to_5, None, log_5)
    exp_5 = torch.ops.aten.exp.default(clamp_5)
    mul_10 = torch.ops.aten.mul.Tensor(matmul_10, exp_5)
    linear_33 = torch.ops.aten.linear.default(b_layers_2_blocks_1_attn_relative_coords_table, p_layers_2_blocks_1_attn_cpb_mlp_0_weight, p_layers_2_blocks_1_attn_cpb_mlp_0_bias)
    relu__5 = torch.ops.aten.relu_.default(linear_33)
    linear_34 = torch.ops.aten.linear.default(relu__5, p_layers_2_blocks_1_attn_cpb_mlp_2_weight)
    view_67 = torch.ops.aten.view.default(linear_34, [-1, 12])
    view_68 = torch.ops.aten.view.default(b_layers_2_blocks_1_attn_relative_position_index, [-1])
    index_5 = torch.ops.aten.index.Tensor(view_67, [view_68])
    view_69 = torch.ops.aten.view.default(index_5, [49, 49, -1])
    permute_22 = torch.ops.aten.permute.default(view_69, [2, 0, 1])
    contiguous_16 = torch.ops.aten.contiguous.default(permute_22)
    sigmoid_5 = torch.ops.aten.sigmoid.default(contiguous_16)
    mul_11 = torch.ops.aten.mul.Tensor(sigmoid_5, 16)
    unsqueeze_9 = torch.ops.aten.unsqueeze.default(mul_11, 0)
    add_17 = torch.ops.aten.add.Tensor(mul_10, unsqueeze_9)
    view_70 = torch.ops.aten.view.default(add_17, [10, 4, 12, 49, 49])
    unsqueeze_10 = torch.ops.aten.unsqueeze.default(b_layers_2_blocks_1_attn_mask, 1)
    unsqueeze_11 = torch.ops.aten.unsqueeze.default(unsqueeze_10, 0)
    add_18 = torch.ops.aten.add.Tensor(view_70, unsqueeze_11)
    view_71 = torch.ops.aten.view.default(add_18, [-1, 12, 49, 49])
    softmax_5 = torch.ops.aten.softmax.int(view_71, -1)
    dropout_21 = torch.ops.aten.dropout.default(softmax_5, 0.0, True)
    matmul_11 = torch.ops.aten.matmul.default(dropout_21, select_17)
    transpose_12 = torch.ops.aten.transpose.int(matmul_11, 1, 2)
    reshape_11 = torch.ops.aten.reshape.default(transpose_12, [40, 49, 384])
    linear_35 = torch.ops.aten.linear.default(reshape_11, p_layers_2_blocks_1_attn_proj_weight, p_layers_2_blocks_1_attn_proj_bias)
    dropout_22 = torch.ops.aten.dropout.default(linear_35, 0.0, True)
    view_72 = torch.ops.aten.view.default(dropout_22, [-1, 7, 7, 384])
    view_73 = torch.ops.aten.view.default(view_72, [10, 2, 2, 7, 7, -1])
    permute_23 = torch.ops.aten.permute.default(view_73, [0, 1, 3, 2, 4, 5])
    contiguous_17 = torch.ops.aten.contiguous.default(permute_23)
    view_74 = torch.ops.aten.view.default(contiguous_17, [10, 14, 14, -1])
    roll_5 = torch.ops.aten.roll.default(view_74, [3, 3], [1, 2])
    view_75 = torch.ops.aten.view.default(roll_5, [10, 196, 384])
    layer_norm_13 = torch.ops.aten.layer_norm.default(view_75, [384], p_layers_2_blocks_1_norm1_weight, p_layers_2_blocks_1_norm1_bias)
    add_19 = torch.ops.aten.add.Tensor(add_16, layer_norm_13)
    linear_36 = torch.ops.aten.linear.default(add_19, p_layers_2_blocks_1_mlp_fc1_weight, p_layers_2_blocks_1_mlp_fc1_bias)
    gelu_5 = torch.ops.aten.gelu.default(linear_36)
    dropout_23 = torch.ops.aten.dropout.default(gelu_5, 0.0, True)
    linear_37 = torch.ops.aten.linear.default(dropout_23, p_layers_2_blocks_1_mlp_fc2_weight, p_layers_2_blocks_1_mlp_fc2_bias)
    dropout_24 = torch.ops.aten.dropout.default(linear_37, 0.0, True)
    layer_norm_14 = torch.ops.aten.layer_norm.default(dropout_24, [384], p_layers_2_blocks_1_norm2_weight, p_layers_2_blocks_1_norm2_bias)
    add_20 = torch.ops.aten.add.Tensor(add_19, layer_norm_14)
    view_76 = torch.ops.aten.view.default(add_20, [10, 14, 14, 384])
    view_77 = torch.ops.aten.view.default(view_76, [10, 2, 7, 2, 7, 384])
    permute_24 = torch.ops.aten.permute.default(view_77, [0, 1, 3, 2, 4, 5])
    contiguous_18 = torch.ops.aten.contiguous.default(permute_24)
    view_78 = torch.ops.aten.view.default(contiguous_18, [-1, 7, 7, 384])
    view_79 = torch.ops.aten.view.default(view_78, [-1, 49, 384])
    zeros_like_6 = torch.ops.aten.zeros_like.default(p_layers_2_blocks_2_attn_v_bias, pin_memory=False)
    cat_8 = torch.ops.aten.cat.default([p_layers_2_blocks_2_attn_q_bias, zeros_like_6, p_layers_2_blocks_2_attn_v_bias])
    linear_38 = torch.ops.aten.linear.default(view_79, p_layers_2_blocks_2_attn_qkv_weight, cat_8)
    reshape_12 = torch.ops.aten.reshape.default(linear_38, [40, 49, 3, 12, -1])
    permute_25 = torch.ops.aten.permute.default(reshape_12, [2, 0, 3, 1, 4])
    select_18 = torch.ops.aten.select.int(permute_25, 0, 0)
    select_19 = torch.ops.aten.select.int(permute_25, 0, 1)
    select_20 = torch.ops.aten.select.int(permute_25, 0, 2)
    linalg_vector_norm_12 = torch.ops.aten.linalg_vector_norm.default(select_18, 2.0, [-1], True)
    clamp_min_12 = torch.ops.aten.clamp_min.default(linalg_vector_norm_12, 1e-12)
    expand_as_12 = torch.ops.aten.expand_as.default(clamp_min_12, select_18)
    div_12 = torch.ops.aten.div.Tensor(select_18, expand_as_12)
    linalg_vector_norm_13 = torch.ops.aten.linalg_vector_norm.default(select_19, 2.0, [-1], True)
    clamp_min_13 = torch.ops.aten.clamp_min.default(linalg_vector_norm_13, 1e-12)
    expand_as_13 = torch.ops.aten.expand_as.default(clamp_min_13, select_19)
    div_13 = torch.ops.aten.div.Tensor(select_19, expand_as_13)
    transpose_13 = torch.ops.aten.transpose.int(div_13, -2, -1)
    matmul_12 = torch.ops.aten.matmul.default(div_12, transpose_13)
    to_6 = torch.ops.aten.to.dtype_layout(p_layers_2_blocks_2_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy_6 = torch.ops.aten.lift_fresh_copy.default(c_layers_2_blocks_2_attn_lifted_tensor_6)
    detach__6 = torch.ops.aten.detach_.default(lift_fresh_copy_6)
    log_6 = torch.ops.aten.log.default(detach__6)
    clamp_6 = torch.ops.aten.clamp.Tensor(to_6, None, log_6)
    exp_6 = torch.ops.aten.exp.default(clamp_6)
    mul_12 = torch.ops.aten.mul.Tensor(matmul_12, exp_6)
    linear_39 = torch.ops.aten.linear.default(b_layers_2_blocks_2_attn_relative_coords_table, p_layers_2_blocks_2_attn_cpb_mlp_0_weight, p_layers_2_blocks_2_attn_cpb_mlp_0_bias)
    relu__6 = torch.ops.aten.relu_.default(linear_39)
    linear_40 = torch.ops.aten.linear.default(relu__6, p_layers_2_blocks_2_attn_cpb_mlp_2_weight)
    view_80 = torch.ops.aten.view.default(linear_40, [-1, 12])
    view_81 = torch.ops.aten.view.default(b_layers_2_blocks_2_attn_relative_position_index, [-1])
    index_6 = torch.ops.aten.index.Tensor(view_80, [view_81])
    view_82 = torch.ops.aten.view.default(index_6, [49, 49, -1])
    permute_26 = torch.ops.aten.permute.default(view_82, [2, 0, 1])
    contiguous_19 = torch.ops.aten.contiguous.default(permute_26)
    sigmoid_6 = torch.ops.aten.sigmoid.default(contiguous_19)
    mul_13 = torch.ops.aten.mul.Tensor(sigmoid_6, 16)
    unsqueeze_12 = torch.ops.aten.unsqueeze.default(mul_13, 0)
    add_21 = torch.ops.aten.add.Tensor(mul_12, unsqueeze_12)
    softmax_6 = torch.ops.aten.softmax.int(add_21, -1)
    dropout_25 = torch.ops.aten.dropout.default(softmax_6, 0.0, True)
    matmul_13 = torch.ops.aten.matmul.default(dropout_25, select_20)
    transpose_14 = torch.ops.aten.transpose.int(matmul_13, 1, 2)
    reshape_13 = torch.ops.aten.reshape.default(transpose_14, [40, 49, 384])
    linear_41 = torch.ops.aten.linear.default(reshape_13, p_layers_2_blocks_2_attn_proj_weight, p_layers_2_blocks_2_attn_proj_bias)
    dropout_26 = torch.ops.aten.dropout.default(linear_41, 0.0, True)
    view_83 = torch.ops.aten.view.default(dropout_26, [-1, 7, 7, 384])
    view_84 = torch.ops.aten.view.default(view_83, [10, 2, 2, 7, 7, -1])
    permute_27 = torch.ops.aten.permute.default(view_84, [0, 1, 3, 2, 4, 5])
    contiguous_20 = torch.ops.aten.contiguous.default(permute_27)
    view_85 = torch.ops.aten.view.default(contiguous_20, [10, 14, 14, -1])
    view_86 = torch.ops.aten.view.default(view_85, [10, 196, 384])
    layer_norm_15 = torch.ops.aten.layer_norm.default(view_86, [384], p_layers_2_blocks_2_norm1_weight, p_layers_2_blocks_2_norm1_bias)
    add_22 = torch.ops.aten.add.Tensor(add_20, layer_norm_15)
    linear_42 = torch.ops.aten.linear.default(add_22, p_layers_2_blocks_2_mlp_fc1_weight, p_layers_2_blocks_2_mlp_fc1_bias)
    gelu_6 = torch.ops.aten.gelu.default(linear_42)
    dropout_27 = torch.ops.aten.dropout.default(gelu_6, 0.0, True)
    linear_43 = torch.ops.aten.linear.default(dropout_27, p_layers_2_blocks_2_mlp_fc2_weight, p_layers_2_blocks_2_mlp_fc2_bias)
    dropout_28 = torch.ops.aten.dropout.default(linear_43, 0.0, True)
    layer_norm_16 = torch.ops.aten.layer_norm.default(dropout_28, [384], p_layers_2_blocks_2_norm2_weight, p_layers_2_blocks_2_norm2_bias)
    add_23 = torch.ops.aten.add.Tensor(add_22, layer_norm_16)
    view_87 = torch.ops.aten.view.default(add_23, [10, 14, 14, 384])
    roll_6 = torch.ops.aten.roll.default(view_87, [-3, -3], [1, 2])
    view_88 = torch.ops.aten.view.default(roll_6, [10, 2, 7, 2, 7, 384])
    permute_28 = torch.ops.aten.permute.default(view_88, [0, 1, 3, 2, 4, 5])
    contiguous_21 = torch.ops.aten.contiguous.default(permute_28)
    view_89 = torch.ops.aten.view.default(contiguous_21, [-1, 7, 7, 384])
    view_90 = torch.ops.aten.view.default(view_89, [-1, 49, 384])
    zeros_like_7 = torch.ops.aten.zeros_like.default(p_layers_2_blocks_3_attn_v_bias, pin_memory=False)
    cat_9 = torch.ops.aten.cat.default([p_layers_2_blocks_3_attn_q_bias, zeros_like_7, p_layers_2_blocks_3_attn_v_bias])
    linear_44 = torch.ops.aten.linear.default(view_90, p_layers_2_blocks_3_attn_qkv_weight, cat_9)
    reshape_14 = torch.ops.aten.reshape.default(linear_44, [40, 49, 3, 12, -1])
    permute_29 = torch.ops.aten.permute.default(reshape_14, [2, 0, 3, 1, 4])
    select_21 = torch.ops.aten.select.int(permute_29, 0, 0)
    select_22 = torch.ops.aten.select.int(permute_29, 0, 1)
    select_23 = torch.ops.aten.select.int(permute_29, 0, 2)
    linalg_vector_norm_14 = torch.ops.aten.linalg_vector_norm.default(select_21, 2.0, [-1], True)
    clamp_min_14 = torch.ops.aten.clamp_min.default(linalg_vector_norm_14, 1e-12)
    expand_as_14 = torch.ops.aten.expand_as.default(clamp_min_14, select_21)
    div_14 = torch.ops.aten.div.Tensor(select_21, expand_as_14)
    linalg_vector_norm_15 = torch.ops.aten.linalg_vector_norm.default(select_22, 2.0, [-1], True)
    clamp_min_15 = torch.ops.aten.clamp_min.default(linalg_vector_norm_15, 1e-12)
    expand_as_15 = torch.ops.aten.expand_as.default(clamp_min_15, select_22)
    div_15 = torch.ops.aten.div.Tensor(select_22, expand_as_15)
    transpose_15 = torch.ops.aten.transpose.int(div_15, -2, -1)
    matmul_14 = torch.ops.aten.matmul.default(div_14, transpose_15)
    to_7 = torch.ops.aten.to.dtype_layout(p_layers_2_blocks_3_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy_7 = torch.ops.aten.lift_fresh_copy.default(c_layers_2_blocks_3_attn_lifted_tensor_7)
    detach__7 = torch.ops.aten.detach_.default(lift_fresh_copy_7)
    log_7 = torch.ops.aten.log.default(detach__7)
    clamp_7 = torch.ops.aten.clamp.Tensor(to_7, None, log_7)
    exp_7 = torch.ops.aten.exp.default(clamp_7)
    mul_14 = torch.ops.aten.mul.Tensor(matmul_14, exp_7)
    linear_45 = torch.ops.aten.linear.default(b_layers_2_blocks_3_attn_relative_coords_table, p_layers_2_blocks_3_attn_cpb_mlp_0_weight, p_layers_2_blocks_3_attn_cpb_mlp_0_bias)
    relu__7 = torch.ops.aten.relu_.default(linear_45)
    linear_46 = torch.ops.aten.linear.default(relu__7, p_layers_2_blocks_3_attn_cpb_mlp_2_weight)
    view_91 = torch.ops.aten.view.default(linear_46, [-1, 12])
    view_92 = torch.ops.aten.view.default(b_layers_2_blocks_3_attn_relative_position_index, [-1])
    index_7 = torch.ops.aten.index.Tensor(view_91, [view_92])
    view_93 = torch.ops.aten.view.default(index_7, [49, 49, -1])
    permute_30 = torch.ops.aten.permute.default(view_93, [2, 0, 1])
    contiguous_22 = torch.ops.aten.contiguous.default(permute_30)
    sigmoid_7 = torch.ops.aten.sigmoid.default(contiguous_22)
    mul_15 = torch.ops.aten.mul.Tensor(sigmoid_7, 16)
    unsqueeze_13 = torch.ops.aten.unsqueeze.default(mul_15, 0)
    add_24 = torch.ops.aten.add.Tensor(mul_14, unsqueeze_13)
    view_94 = torch.ops.aten.view.default(add_24, [10, 4, 12, 49, 49])
    unsqueeze_14 = torch.ops.aten.unsqueeze.default(b_layers_2_blocks_3_attn_mask, 1)
    unsqueeze_15 = torch.ops.aten.unsqueeze.default(unsqueeze_14, 0)
    add_25 = torch.ops.aten.add.Tensor(view_94, unsqueeze_15)
    view_95 = torch.ops.aten.view.default(add_25, [-1, 12, 49, 49])
    softmax_7 = torch.ops.aten.softmax.int(view_95, -1)
    dropout_29 = torch.ops.aten.dropout.default(softmax_7, 0.0, True)
    matmul_15 = torch.ops.aten.matmul.default(dropout_29, select_23)
    transpose_16 = torch.ops.aten.transpose.int(matmul_15, 1, 2)
    reshape_15 = torch.ops.aten.reshape.default(transpose_16, [40, 49, 384])
    linear_47 = torch.ops.aten.linear.default(reshape_15, p_layers_2_blocks_3_attn_proj_weight, p_layers_2_blocks_3_attn_proj_bias)
    dropout_30 = torch.ops.aten.dropout.default(linear_47, 0.0, True)
    view_96 = torch.ops.aten.view.default(dropout_30, [-1, 7, 7, 384])
    view_97 = torch.ops.aten.view.default(view_96, [10, 2, 2, 7, 7, -1])
    permute_31 = torch.ops.aten.permute.default(view_97, [0, 1, 3, 2, 4, 5])
    contiguous_23 = torch.ops.aten.contiguous.default(permute_31)
    view_98 = torch.ops.aten.view.default(contiguous_23, [10, 14, 14, -1])
    roll_7 = torch.ops.aten.roll.default(view_98, [3, 3], [1, 2])
    view_99 = torch.ops.aten.view.default(roll_7, [10, 196, 384])
    layer_norm_17 = torch.ops.aten.layer_norm.default(view_99, [384], p_layers_2_blocks_3_norm1_weight, p_layers_2_blocks_3_norm1_bias)
    add_26 = torch.ops.aten.add.Tensor(add_23, layer_norm_17)
    linear_48 = torch.ops.aten.linear.default(add_26, p_layers_2_blocks_3_mlp_fc1_weight, p_layers_2_blocks_3_mlp_fc1_bias)
    gelu_7 = torch.ops.aten.gelu.default(linear_48)
    dropout_31 = torch.ops.aten.dropout.default(gelu_7, 0.0, True)
    linear_49 = torch.ops.aten.linear.default(dropout_31, p_layers_2_blocks_3_mlp_fc2_weight, p_layers_2_blocks_3_mlp_fc2_bias)
    dropout_32 = torch.ops.aten.dropout.default(linear_49, 0.0, True)
    layer_norm_18 = torch.ops.aten.layer_norm.default(dropout_32, [384], p_layers_2_blocks_3_norm2_weight, p_layers_2_blocks_3_norm2_bias)
    add_27 = torch.ops.aten.add.Tensor(add_26, layer_norm_18)
    view_100 = torch.ops.aten.view.default(add_27, [10, 14, 14, 384])
    view_101 = torch.ops.aten.view.default(view_100, [10, 2, 7, 2, 7, 384])
    permute_32 = torch.ops.aten.permute.default(view_101, [0, 1, 3, 2, 4, 5])
    contiguous_24 = torch.ops.aten.contiguous.default(permute_32)
    view_102 = torch.ops.aten.view.default(contiguous_24, [-1, 7, 7, 384])
    view_103 = torch.ops.aten.view.default(view_102, [-1, 49, 384])
    zeros_like_8 = torch.ops.aten.zeros_like.default(p_layers_2_blocks_4_attn_v_bias, pin_memory=False)
    cat_10 = torch.ops.aten.cat.default([p_layers_2_blocks_4_attn_q_bias, zeros_like_8, p_layers_2_blocks_4_attn_v_bias])
    linear_50 = torch.ops.aten.linear.default(view_103, p_layers_2_blocks_4_attn_qkv_weight, cat_10)
    reshape_16 = torch.ops.aten.reshape.default(linear_50, [40, 49, 3, 12, -1])
    permute_33 = torch.ops.aten.permute.default(reshape_16, [2, 0, 3, 1, 4])
    select_24 = torch.ops.aten.select.int(permute_33, 0, 0)
    select_25 = torch.ops.aten.select.int(permute_33, 0, 1)
    select_26 = torch.ops.aten.select.int(permute_33, 0, 2)
    linalg_vector_norm_16 = torch.ops.aten.linalg_vector_norm.default(select_24, 2.0, [-1], True)
    clamp_min_16 = torch.ops.aten.clamp_min.default(linalg_vector_norm_16, 1e-12)
    expand_as_16 = torch.ops.aten.expand_as.default(clamp_min_16, select_24)
    div_16 = torch.ops.aten.div.Tensor(select_24, expand_as_16)
    linalg_vector_norm_17 = torch.ops.aten.linalg_vector_norm.default(select_25, 2.0, [-1], True)
    clamp_min_17 = torch.ops.aten.clamp_min.default(linalg_vector_norm_17, 1e-12)
    expand_as_17 = torch.ops.aten.expand_as.default(clamp_min_17, select_25)
    div_17 = torch.ops.aten.div.Tensor(select_25, expand_as_17)
    transpose_17 = torch.ops.aten.transpose.int(div_17, -2, -1)
    matmul_16 = torch.ops.aten.matmul.default(div_16, transpose_17)
    to_8 = torch.ops.aten.to.dtype_layout(p_layers_2_blocks_4_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy_8 = torch.ops.aten.lift_fresh_copy.default(c_layers_2_blocks_4_attn_lifted_tensor_8)
    detach__8 = torch.ops.aten.detach_.default(lift_fresh_copy_8)
    log_8 = torch.ops.aten.log.default(detach__8)
    clamp_8 = torch.ops.aten.clamp.Tensor(to_8, None, log_8)
    exp_8 = torch.ops.aten.exp.default(clamp_8)
    mul_16 = torch.ops.aten.mul.Tensor(matmul_16, exp_8)
    linear_51 = torch.ops.aten.linear.default(b_layers_2_blocks_4_attn_relative_coords_table, p_layers_2_blocks_4_attn_cpb_mlp_0_weight, p_layers_2_blocks_4_attn_cpb_mlp_0_bias)
    relu__8 = torch.ops.aten.relu_.default(linear_51)
    linear_52 = torch.ops.aten.linear.default(relu__8, p_layers_2_blocks_4_attn_cpb_mlp_2_weight)
    view_104 = torch.ops.aten.view.default(linear_52, [-1, 12])
    view_105 = torch.ops.aten.view.default(b_layers_2_blocks_4_attn_relative_position_index, [-1])
    index_8 = torch.ops.aten.index.Tensor(view_104, [view_105])
    view_106 = torch.ops.aten.view.default(index_8, [49, 49, -1])
    permute_34 = torch.ops.aten.permute.default(view_106, [2, 0, 1])
    contiguous_25 = torch.ops.aten.contiguous.default(permute_34)
    sigmoid_8 = torch.ops.aten.sigmoid.default(contiguous_25)
    mul_17 = torch.ops.aten.mul.Tensor(sigmoid_8, 16)
    unsqueeze_16 = torch.ops.aten.unsqueeze.default(mul_17, 0)
    add_28 = torch.ops.aten.add.Tensor(mul_16, unsqueeze_16)
    softmax_8 = torch.ops.aten.softmax.int(add_28, -1)
    dropout_33 = torch.ops.aten.dropout.default(softmax_8, 0.0, True)
    matmul_17 = torch.ops.aten.matmul.default(dropout_33, select_26)
    transpose_18 = torch.ops.aten.transpose.int(matmul_17, 1, 2)
    reshape_17 = torch.ops.aten.reshape.default(transpose_18, [40, 49, 384])
    linear_53 = torch.ops.aten.linear.default(reshape_17, p_layers_2_blocks_4_attn_proj_weight, p_layers_2_blocks_4_attn_proj_bias)
    dropout_34 = torch.ops.aten.dropout.default(linear_53, 0.0, True)
    view_107 = torch.ops.aten.view.default(dropout_34, [-1, 7, 7, 384])
    view_108 = torch.ops.aten.view.default(view_107, [10, 2, 2, 7, 7, -1])
    permute_35 = torch.ops.aten.permute.default(view_108, [0, 1, 3, 2, 4, 5])
    contiguous_26 = torch.ops.aten.contiguous.default(permute_35)
    view_109 = torch.ops.aten.view.default(contiguous_26, [10, 14, 14, -1])
    view_110 = torch.ops.aten.view.default(view_109, [10, 196, 384])
    layer_norm_19 = torch.ops.aten.layer_norm.default(view_110, [384], p_layers_2_blocks_4_norm1_weight, p_layers_2_blocks_4_norm1_bias)
    add_29 = torch.ops.aten.add.Tensor(add_27, layer_norm_19)
    linear_54 = torch.ops.aten.linear.default(add_29, p_layers_2_blocks_4_mlp_fc1_weight, p_layers_2_blocks_4_mlp_fc1_bias)
    gelu_8 = torch.ops.aten.gelu.default(linear_54)
    dropout_35 = torch.ops.aten.dropout.default(gelu_8, 0.0, True)
    linear_55 = torch.ops.aten.linear.default(dropout_35, p_layers_2_blocks_4_mlp_fc2_weight, p_layers_2_blocks_4_mlp_fc2_bias)
    dropout_36 = torch.ops.aten.dropout.default(linear_55, 0.0, True)
    layer_norm_20 = torch.ops.aten.layer_norm.default(dropout_36, [384], p_layers_2_blocks_4_norm2_weight, p_layers_2_blocks_4_norm2_bias)
    add_30 = torch.ops.aten.add.Tensor(add_29, layer_norm_20)
    view_111 = torch.ops.aten.view.default(add_30, [10, 14, 14, 384])
    roll_8 = torch.ops.aten.roll.default(view_111, [-3, -3], [1, 2])
    view_112 = torch.ops.aten.view.default(roll_8, [10, 2, 7, 2, 7, 384])
    permute_36 = torch.ops.aten.permute.default(view_112, [0, 1, 3, 2, 4, 5])
    contiguous_27 = torch.ops.aten.contiguous.default(permute_36)
    view_113 = torch.ops.aten.view.default(contiguous_27, [-1, 7, 7, 384])
    view_114 = torch.ops.aten.view.default(view_113, [-1, 49, 384])
    zeros_like_9 = torch.ops.aten.zeros_like.default(p_layers_2_blocks_5_attn_v_bias, pin_memory=False)
    cat_11 = torch.ops.aten.cat.default([p_layers_2_blocks_5_attn_q_bias, zeros_like_9, p_layers_2_blocks_5_attn_v_bias])
    linear_56 = torch.ops.aten.linear.default(view_114, p_layers_2_blocks_5_attn_qkv_weight, cat_11)
    reshape_18 = torch.ops.aten.reshape.default(linear_56, [40, 49, 3, 12, -1])
    permute_37 = torch.ops.aten.permute.default(reshape_18, [2, 0, 3, 1, 4])
    select_27 = torch.ops.aten.select.int(permute_37, 0, 0)
    select_28 = torch.ops.aten.select.int(permute_37, 0, 1)
    select_29 = torch.ops.aten.select.int(permute_37, 0, 2)
    linalg_vector_norm_18 = torch.ops.aten.linalg_vector_norm.default(select_27, 2.0, [-1], True)
    clamp_min_18 = torch.ops.aten.clamp_min.default(linalg_vector_norm_18, 1e-12)
    expand_as_18 = torch.ops.aten.expand_as.default(clamp_min_18, select_27)
    div_18 = torch.ops.aten.div.Tensor(select_27, expand_as_18)
    linalg_vector_norm_19 = torch.ops.aten.linalg_vector_norm.default(select_28, 2.0, [-1], True)
    clamp_min_19 = torch.ops.aten.clamp_min.default(linalg_vector_norm_19, 1e-12)
    expand_as_19 = torch.ops.aten.expand_as.default(clamp_min_19, select_28)
    div_19 = torch.ops.aten.div.Tensor(select_28, expand_as_19)
    transpose_19 = torch.ops.aten.transpose.int(div_19, -2, -1)
    matmul_18 = torch.ops.aten.matmul.default(div_18, transpose_19)
    to_9 = torch.ops.aten.to.dtype_layout(p_layers_2_blocks_5_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy_9 = torch.ops.aten.lift_fresh_copy.default(c_layers_2_blocks_5_attn_lifted_tensor_9)
    detach__9 = torch.ops.aten.detach_.default(lift_fresh_copy_9)
    log_9 = torch.ops.aten.log.default(detach__9)
    clamp_9 = torch.ops.aten.clamp.Tensor(to_9, None, log_9)
    exp_9 = torch.ops.aten.exp.default(clamp_9)
    mul_18 = torch.ops.aten.mul.Tensor(matmul_18, exp_9)
    linear_57 = torch.ops.aten.linear.default(b_layers_2_blocks_5_attn_relative_coords_table, p_layers_2_blocks_5_attn_cpb_mlp_0_weight, p_layers_2_blocks_5_attn_cpb_mlp_0_bias)
    relu__9 = torch.ops.aten.relu_.default(linear_57)
    linear_58 = torch.ops.aten.linear.default(relu__9, p_layers_2_blocks_5_attn_cpb_mlp_2_weight)
    view_115 = torch.ops.aten.view.default(linear_58, [-1, 12])
    view_116 = torch.ops.aten.view.default(b_layers_2_blocks_5_attn_relative_position_index, [-1])
    index_9 = torch.ops.aten.index.Tensor(view_115, [view_116])
    view_117 = torch.ops.aten.view.default(index_9, [49, 49, -1])
    permute_38 = torch.ops.aten.permute.default(view_117, [2, 0, 1])
    contiguous_28 = torch.ops.aten.contiguous.default(permute_38)
    sigmoid_9 = torch.ops.aten.sigmoid.default(contiguous_28)
    mul_19 = torch.ops.aten.mul.Tensor(sigmoid_9, 16)
    unsqueeze_17 = torch.ops.aten.unsqueeze.default(mul_19, 0)
    add_31 = torch.ops.aten.add.Tensor(mul_18, unsqueeze_17)
    view_118 = torch.ops.aten.view.default(add_31, [10, 4, 12, 49, 49])
    unsqueeze_18 = torch.ops.aten.unsqueeze.default(b_layers_2_blocks_5_attn_mask, 1)
    unsqueeze_19 = torch.ops.aten.unsqueeze.default(unsqueeze_18, 0)
    add_32 = torch.ops.aten.add.Tensor(view_118, unsqueeze_19)
    view_119 = torch.ops.aten.view.default(add_32, [-1, 12, 49, 49])
    softmax_9 = torch.ops.aten.softmax.int(view_119, -1)
    dropout_37 = torch.ops.aten.dropout.default(softmax_9, 0.0, True)
    matmul_19 = torch.ops.aten.matmul.default(dropout_37, select_29)
    transpose_20 = torch.ops.aten.transpose.int(matmul_19, 1, 2)
    reshape_19 = torch.ops.aten.reshape.default(transpose_20, [40, 49, 384])
    linear_59 = torch.ops.aten.linear.default(reshape_19, p_layers_2_blocks_5_attn_proj_weight, p_layers_2_blocks_5_attn_proj_bias)
    dropout_38 = torch.ops.aten.dropout.default(linear_59, 0.0, True)
    view_120 = torch.ops.aten.view.default(dropout_38, [-1, 7, 7, 384])
    view_121 = torch.ops.aten.view.default(view_120, [10, 2, 2, 7, 7, -1])
    permute_39 = torch.ops.aten.permute.default(view_121, [0, 1, 3, 2, 4, 5])
    contiguous_29 = torch.ops.aten.contiguous.default(permute_39)
    view_122 = torch.ops.aten.view.default(contiguous_29, [10, 14, 14, -1])
    roll_9 = torch.ops.aten.roll.default(view_122, [3, 3], [1, 2])
    view_123 = torch.ops.aten.view.default(roll_9, [10, 196, 384])
    layer_norm_21 = torch.ops.aten.layer_norm.default(view_123, [384], p_layers_2_blocks_5_norm1_weight, p_layers_2_blocks_5_norm1_bias)
    add_33 = torch.ops.aten.add.Tensor(add_30, layer_norm_21)
    linear_60 = torch.ops.aten.linear.default(add_33, p_layers_2_blocks_5_mlp_fc1_weight, p_layers_2_blocks_5_mlp_fc1_bias)
    gelu_9 = torch.ops.aten.gelu.default(linear_60)
    dropout_39 = torch.ops.aten.dropout.default(gelu_9, 0.0, True)
    linear_61 = torch.ops.aten.linear.default(dropout_39, p_layers_2_blocks_5_mlp_fc2_weight, p_layers_2_blocks_5_mlp_fc2_bias)
    dropout_40 = torch.ops.aten.dropout.default(linear_61, 0.0, True)
    layer_norm_22 = torch.ops.aten.layer_norm.default(dropout_40, [384], p_layers_2_blocks_5_norm2_weight, p_layers_2_blocks_5_norm2_bias)
    add_34 = torch.ops.aten.add.Tensor(add_33, layer_norm_22)
    view_124 = torch.ops.aten.view.default(add_34, [10, 14, 14, 384])
    slice_33 = torch.ops.aten.slice.Tensor(view_124, 0, 0, 9223372036854775807)
    slice_34 = torch.ops.aten.slice.Tensor(slice_33, 1, 0, 9223372036854775807, 2)
    slice_35 = torch.ops.aten.slice.Tensor(slice_34, 2, 0, 9223372036854775807, 2)
    slice_36 = torch.ops.aten.slice.Tensor(slice_35, 3, 0, 9223372036854775807)
    slice_37 = torch.ops.aten.slice.Tensor(view_124, 0, 0, 9223372036854775807)
    slice_38 = torch.ops.aten.slice.Tensor(slice_37, 1, 1, 9223372036854775807, 2)
    slice_39 = torch.ops.aten.slice.Tensor(slice_38, 2, 0, 9223372036854775807, 2)
    slice_40 = torch.ops.aten.slice.Tensor(slice_39, 3, 0, 9223372036854775807)
    slice_41 = torch.ops.aten.slice.Tensor(view_124, 0, 0, 9223372036854775807)
    slice_42 = torch.ops.aten.slice.Tensor(slice_41, 1, 0, 9223372036854775807, 2)
    slice_43 = torch.ops.aten.slice.Tensor(slice_42, 2, 1, 9223372036854775807, 2)
    slice_44 = torch.ops.aten.slice.Tensor(slice_43, 3, 0, 9223372036854775807)
    slice_45 = torch.ops.aten.slice.Tensor(view_124, 0, 0, 9223372036854775807)
    slice_46 = torch.ops.aten.slice.Tensor(slice_45, 1, 1, 9223372036854775807, 2)
    slice_47 = torch.ops.aten.slice.Tensor(slice_46, 2, 1, 9223372036854775807, 2)
    slice_48 = torch.ops.aten.slice.Tensor(slice_47, 3, 0, 9223372036854775807)
    cat_12 = torch.ops.aten.cat.default([slice_36, slice_40, slice_44, slice_48], -1)
    view_125 = torch.ops.aten.view.default(cat_12, [10, -1, 1536])
    linear_62 = torch.ops.aten.linear.default(view_125, p_layers_2_downsample_reduction_weight)
    layer_norm_23 = torch.ops.aten.layer_norm.default(linear_62, [768], p_layers_2_downsample_norm_weight, p_layers_2_downsample_norm_bias)
    view_126 = torch.ops.aten.view.default(layer_norm_23, [10, 7, 7, 768])
    view_127 = torch.ops.aten.view.default(view_126, [10, 1, 7, 1, 7, 768])
    permute_40 = torch.ops.aten.permute.default(view_127, [0, 1, 3, 2, 4, 5])
    view_128 = torch.ops.aten.view.default(permute_40, [-1, 7, 7, 768])
    view_129 = torch.ops.aten.view.default(view_128, [-1, 49, 768])
    zeros_like_10 = torch.ops.aten.zeros_like.default(p_layers_3_blocks_0_attn_v_bias, pin_memory=False)
    cat_13 = torch.ops.aten.cat.default([p_layers_3_blocks_0_attn_q_bias, zeros_like_10, p_layers_3_blocks_0_attn_v_bias])
    linear_63 = torch.ops.aten.linear.default(view_129, p_layers_3_blocks_0_attn_qkv_weight, cat_13)
    reshape_20 = torch.ops.aten.reshape.default(linear_63, [10, 49, 3, 24, -1])
    permute_41 = torch.ops.aten.permute.default(reshape_20, [2, 0, 3, 1, 4])
    select_30 = torch.ops.aten.select.int(permute_41, 0, 0)
    select_31 = torch.ops.aten.select.int(permute_41, 0, 1)
    select_32 = torch.ops.aten.select.int(permute_41, 0, 2)
    linalg_vector_norm_20 = torch.ops.aten.linalg_vector_norm.default(select_30, 2.0, [-1], True)
    clamp_min_20 = torch.ops.aten.clamp_min.default(linalg_vector_norm_20, 1e-12)
    expand_as_20 = torch.ops.aten.expand_as.default(clamp_min_20, select_30)
    div_20 = torch.ops.aten.div.Tensor(select_30, expand_as_20)
    linalg_vector_norm_21 = torch.ops.aten.linalg_vector_norm.default(select_31, 2.0, [-1], True)
    clamp_min_21 = torch.ops.aten.clamp_min.default(linalg_vector_norm_21, 1e-12)
    expand_as_21 = torch.ops.aten.expand_as.default(clamp_min_21, select_31)
    div_21 = torch.ops.aten.div.Tensor(select_31, expand_as_21)
    transpose_21 = torch.ops.aten.transpose.int(div_21, -2, -1)
    matmul_20 = torch.ops.aten.matmul.default(div_20, transpose_21)
    to_10 = torch.ops.aten.to.dtype_layout(p_layers_3_blocks_0_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy_10 = torch.ops.aten.lift_fresh_copy.default(c_layers_3_blocks_0_attn_lifted_tensor_10)
    detach__10 = torch.ops.aten.detach_.default(lift_fresh_copy_10)
    log_10 = torch.ops.aten.log.default(detach__10)
    clamp_10 = torch.ops.aten.clamp.Tensor(to_10, None, log_10)
    exp_10 = torch.ops.aten.exp.default(clamp_10)
    mul_20 = torch.ops.aten.mul.Tensor(matmul_20, exp_10)
    linear_64 = torch.ops.aten.linear.default(b_layers_3_blocks_0_attn_relative_coords_table, p_layers_3_blocks_0_attn_cpb_mlp_0_weight, p_layers_3_blocks_0_attn_cpb_mlp_0_bias)
    relu__10 = torch.ops.aten.relu_.default(linear_64)
    linear_65 = torch.ops.aten.linear.default(relu__10, p_layers_3_blocks_0_attn_cpb_mlp_2_weight)
    view_130 = torch.ops.aten.view.default(linear_65, [-1, 24])
    view_131 = torch.ops.aten.view.default(b_layers_3_blocks_0_attn_relative_position_index, [-1])
    index_10 = torch.ops.aten.index.Tensor(view_130, [view_131])
    view_132 = torch.ops.aten.view.default(index_10, [49, 49, -1])
    permute_42 = torch.ops.aten.permute.default(view_132, [2, 0, 1])
    contiguous_30 = torch.ops.aten.contiguous.default(permute_42)
    sigmoid_10 = torch.ops.aten.sigmoid.default(contiguous_30)
    mul_21 = torch.ops.aten.mul.Tensor(sigmoid_10, 16)
    unsqueeze_20 = torch.ops.aten.unsqueeze.default(mul_21, 0)
    add_35 = torch.ops.aten.add.Tensor(mul_20, unsqueeze_20)
    softmax_10 = torch.ops.aten.softmax.int(add_35, -1)
    dropout_41 = torch.ops.aten.dropout.default(softmax_10, 0.0, True)
    matmul_21 = torch.ops.aten.matmul.default(dropout_41, select_32)
    transpose_22 = torch.ops.aten.transpose.int(matmul_21, 1, 2)
    reshape_21 = torch.ops.aten.reshape.default(transpose_22, [10, 49, 768])
    linear_66 = torch.ops.aten.linear.default(reshape_21, p_layers_3_blocks_0_attn_proj_weight, p_layers_3_blocks_0_attn_proj_bias)
    dropout_42 = torch.ops.aten.dropout.default(linear_66, 0.0, True)
    view_133 = torch.ops.aten.view.default(dropout_42, [-1, 7, 7, 768])
    view_134 = torch.ops.aten.view.default(view_133, [10, 1, 1, 7, 7, -1])
    permute_43 = torch.ops.aten.permute.default(view_134, [0, 1, 3, 2, 4, 5])
    view_135 = torch.ops.aten.view.default(permute_43, [10, 7, 7, -1])
    view_136 = torch.ops.aten.view.default(view_135, [10, 49, 768])
    layer_norm_24 = torch.ops.aten.layer_norm.default(view_136, [768], p_layers_3_blocks_0_norm1_weight, p_layers_3_blocks_0_norm1_bias)
    add_36 = torch.ops.aten.add.Tensor(layer_norm_23, layer_norm_24)
    linear_67 = torch.ops.aten.linear.default(add_36, p_layers_3_blocks_0_mlp_fc1_weight, p_layers_3_blocks_0_mlp_fc1_bias)
    gelu_10 = torch.ops.aten.gelu.default(linear_67)
    dropout_43 = torch.ops.aten.dropout.default(gelu_10, 0.0, True)
    linear_68 = torch.ops.aten.linear.default(dropout_43, p_layers_3_blocks_0_mlp_fc2_weight, p_layers_3_blocks_0_mlp_fc2_bias)
    dropout_44 = torch.ops.aten.dropout.default(linear_68, 0.0, True)
    layer_norm_25 = torch.ops.aten.layer_norm.default(dropout_44, [768], p_layers_3_blocks_0_norm2_weight, p_layers_3_blocks_0_norm2_bias)
    add_37 = torch.ops.aten.add.Tensor(add_36, layer_norm_25)
    view_137 = torch.ops.aten.view.default(add_37, [10, 7, 7, 768])
    view_138 = torch.ops.aten.view.default(view_137, [10, 1, 7, 1, 7, 768])
    permute_44 = torch.ops.aten.permute.default(view_138, [0, 1, 3, 2, 4, 5])
    view_139 = torch.ops.aten.view.default(permute_44, [-1, 7, 7, 768])
    view_140 = torch.ops.aten.view.default(view_139, [-1, 49, 768])
    zeros_like_11 = torch.ops.aten.zeros_like.default(p_layers_3_blocks_1_attn_v_bias, pin_memory=False)
    cat_14 = torch.ops.aten.cat.default([p_layers_3_blocks_1_attn_q_bias, zeros_like_11, p_layers_3_blocks_1_attn_v_bias])
    linear_69 = torch.ops.aten.linear.default(view_140, p_layers_3_blocks_1_attn_qkv_weight, cat_14)
    reshape_22 = torch.ops.aten.reshape.default(linear_69, [10, 49, 3, 24, -1])
    permute_45 = torch.ops.aten.permute.default(reshape_22, [2, 0, 3, 1, 4])
    select_33 = torch.ops.aten.select.int(permute_45, 0, 0)
    select_34 = torch.ops.aten.select.int(permute_45, 0, 1)
    select_35 = torch.ops.aten.select.int(permute_45, 0, 2)
    linalg_vector_norm_22 = torch.ops.aten.linalg_vector_norm.default(select_33, 2.0, [-1], True)
    clamp_min_22 = torch.ops.aten.clamp_min.default(linalg_vector_norm_22, 1e-12)
    expand_as_22 = torch.ops.aten.expand_as.default(clamp_min_22, select_33)
    div_22 = torch.ops.aten.div.Tensor(select_33, expand_as_22)
    linalg_vector_norm_23 = torch.ops.aten.linalg_vector_norm.default(select_34, 2.0, [-1], True)
    clamp_min_23 = torch.ops.aten.clamp_min.default(linalg_vector_norm_23, 1e-12)
    expand_as_23 = torch.ops.aten.expand_as.default(clamp_min_23, select_34)
    div_23 = torch.ops.aten.div.Tensor(select_34, expand_as_23)
    transpose_23 = torch.ops.aten.transpose.int(div_23, -2, -1)
    matmul_22 = torch.ops.aten.matmul.default(div_22, transpose_23)
    to_11 = torch.ops.aten.to.dtype_layout(p_layers_3_blocks_1_attn_logit_scale, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    lift_fresh_copy_11 = torch.ops.aten.lift_fresh_copy.default(c_layers_3_blocks_1_attn_lifted_tensor_11)
    detach__11 = torch.ops.aten.detach_.default(lift_fresh_copy_11)
    log_11 = torch.ops.aten.log.default(detach__11)
    clamp_11 = torch.ops.aten.clamp.Tensor(to_11, None, log_11)
    exp_11 = torch.ops.aten.exp.default(clamp_11)
    mul_22 = torch.ops.aten.mul.Tensor(matmul_22, exp_11)
    linear_70 = torch.ops.aten.linear.default(b_layers_3_blocks_1_attn_relative_coords_table, p_layers_3_blocks_1_attn_cpb_mlp_0_weight, p_layers_3_blocks_1_attn_cpb_mlp_0_bias)
    relu__11 = torch.ops.aten.relu_.default(linear_70)
    linear_71 = torch.ops.aten.linear.default(relu__11, p_layers_3_blocks_1_attn_cpb_mlp_2_weight)
    view_141 = torch.ops.aten.view.default(linear_71, [-1, 24])
    view_142 = torch.ops.aten.view.default(b_layers_3_blocks_1_attn_relative_position_index, [-1])
    index_11 = torch.ops.aten.index.Tensor(view_141, [view_142])
    view_143 = torch.ops.aten.view.default(index_11, [49, 49, -1])
    permute_46 = torch.ops.aten.permute.default(view_143, [2, 0, 1])
    contiguous_31 = torch.ops.aten.contiguous.default(permute_46)
    sigmoid_11 = torch.ops.aten.sigmoid.default(contiguous_31)
    mul_23 = torch.ops.aten.mul.Tensor(sigmoid_11, 16)
    unsqueeze_21 = torch.ops.aten.unsqueeze.default(mul_23, 0)
    add_38 = torch.ops.aten.add.Tensor(mul_22, unsqueeze_21)
    softmax_11 = torch.ops.aten.softmax.int(add_38, -1)
    dropout_45 = torch.ops.aten.dropout.default(softmax_11, 0.0, True)
    matmul_23 = torch.ops.aten.matmul.default(dropout_45, select_35)
    transpose_24 = torch.ops.aten.transpose.int(matmul_23, 1, 2)
    reshape_23 = torch.ops.aten.reshape.default(transpose_24, [10, 49, 768])
    linear_72 = torch.ops.aten.linear.default(reshape_23, p_layers_3_blocks_1_attn_proj_weight, p_layers_3_blocks_1_attn_proj_bias)
    dropout_46 = torch.ops.aten.dropout.default(linear_72, 0.0, True)
    view_144 = torch.ops.aten.view.default(dropout_46, [-1, 7, 7, 768])
    view_145 = torch.ops.aten.view.default(view_144, [10, 1, 1, 7, 7, -1])
    permute_47 = torch.ops.aten.permute.default(view_145, [0, 1, 3, 2, 4, 5])
    view_146 = torch.ops.aten.view.default(permute_47, [10, 7, 7, -1])
    view_147 = torch.ops.aten.view.default(view_146, [10, 49, 768])
    layer_norm_26 = torch.ops.aten.layer_norm.default(view_147, [768], p_layers_3_blocks_1_norm1_weight, p_layers_3_blocks_1_norm1_bias)
    add_39 = torch.ops.aten.add.Tensor(add_37, layer_norm_26)
    linear_73 = torch.ops.aten.linear.default(add_39, p_layers_3_blocks_1_mlp_fc1_weight, p_layers_3_blocks_1_mlp_fc1_bias)
    gelu_11 = torch.ops.aten.gelu.default(linear_73)
    dropout_47 = torch.ops.aten.dropout.default(gelu_11, 0.0, True)
    linear_74 = torch.ops.aten.linear.default(dropout_47, p_layers_3_blocks_1_mlp_fc2_weight, p_layers_3_blocks_1_mlp_fc2_bias)
    dropout_48 = torch.ops.aten.dropout.default(linear_74, 0.0, True)
    layer_norm_27 = torch.ops.aten.layer_norm.default(dropout_48, [768], p_layers_3_blocks_1_norm2_weight, p_layers_3_blocks_1_norm2_bias)
    add_40 = torch.ops.aten.add.Tensor(add_39, layer_norm_27)
    layer_norm_28 = torch.ops.aten.layer_norm.default(add_40, [768], p_norm_weight, p_norm_bias)
    transpose_25 = torch.ops.aten.transpose.int(layer_norm_28, 1, 2)
    adaptive_avg_pool1d = torch.ops.aten.adaptive_avg_pool1d.default(transpose_25, [1])
    flatten_1 = torch.ops.aten.flatten.using_ints(adaptive_avg_pool1d, 1)
    linear_75 = torch.ops.aten.linear.default(flatten_1, p_head_weight, p_head_bias)
    return (linear_75,)


if __name__ == "__main__":
    # --------------------------------------------------------
    # Swin Transformer V2
    # Copyright (c) 2022 Microsoft
    # Licensed under The MIT License [see LICENSE for details]
    # Written by Ze Liu
    # --------------------------------------------------------

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    import collections
    from itertools import repeat

    def _ntuple(n):
        def parse(x):
            if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
                return tuple(x)
            return tuple(repeat(x, n))
        return parse
    to_2tuple = _ntuple(2)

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


    class WindowAttention(nn.Module):
        r""" Window based multi-head self attention (W-MSA) module with relative position bias.
        It supports both of shifted and non-shifted window.

        Args:
            dim (int): Number of input channels.
            window_size (tuple[int]): The height and width of the window.
            num_heads (int): Number of attention heads.
            qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
            attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
            proj_drop (float, optional): Dropout ratio of output. Default: 0.0
            pretrained_window_size (tuple[int]): The height and width of the window in pre-training.
        """

        def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.,
                     pretrained_window_size=[0, 0]):

            super().__init__()
            self.dim = dim
            self.window_size = window_size  # Wh, Ww
            self.pretrained_window_size = pretrained_window_size
            self.num_heads = num_heads

            self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)

            # mlp to generate continuous relative position bias
            self.cpb_mlp = nn.Sequential(nn.Linear(2, 512, bias=True),
                                         nn.ReLU(inplace=True),
                                         nn.Linear(512, num_heads, bias=False))

            # get relative_coords_table
            relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
            relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
            relative_coords_table = torch.stack(
                torch.meshgrid([relative_coords_h,
                                relative_coords_w])).permute(1, 2, 0).contiguous().unsqueeze(0)  # 1, 2*Wh-1, 2*Ww-1, 2
            if pretrained_window_size[0] > 0:
                relative_coords_table[:, :, :, 0] /= (pretrained_window_size[0] - 1)
                relative_coords_table[:, :, :, 1] /= (pretrained_window_size[1] - 1)
            else:
                relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
                relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)
            relative_coords_table *= 8  # normalize to -8, 8
            relative_coords_table = torch.sign(relative_coords_table) * torch.log2(
                torch.abs(relative_coords_table) + 1.0) / np.log2(8)

            self.register_buffer("relative_coords_table", relative_coords_table)

            # get pair-wise relative position index for each token inside the window
            coords_h = torch.arange(self.window_size[0])
            coords_w = torch.arange(self.window_size[1])
            coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
            coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
            relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
            relative_coords[:, :, 1] += self.window_size[1] - 1
            relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
            relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
            self.register_buffer("relative_position_index", relative_position_index)

            self.qkv = nn.Linear(dim, dim * 3, bias=False)
            if qkv_bias:
                self.q_bias = nn.Parameter(torch.zeros(dim))
                self.v_bias = nn.Parameter(torch.zeros(dim))
            else:
                self.q_bias = None
                self.v_bias = None
            self.attn_drop = nn.Dropout(attn_drop)
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)
            self.softmax = nn.Softmax(dim=-1)

        def forward(self, x, mask=None):
            """
            Args:
                x: input features with shape of (num_windows*B, N, C)
                mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
            """
            B_, N, C = x.shape
            qkv_bias = None
            if self.q_bias is not None:
                qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
            qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
            qkv = qkv.reshape(B_, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

            # cosine attention
            attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1))
            logit_scale = torch.clamp(self.logit_scale.to(x.device), max=torch.log(torch.tensor(1. / 0.01, device=x.device))).exp()
            attn = attn * logit_scale

            relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
            relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
            relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
            relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
            attn = attn + relative_position_bias.unsqueeze(0)

            if mask is not None:
                nW = mask.shape[0]
                attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
                attn = attn.view(-1, self.num_heads, N, N)
                attn = self.softmax(attn)
            else:
                attn = self.softmax(attn)

            attn = self.attn_drop(attn)

            x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
            x = self.proj(x)
            x = self.proj_drop(x)
            return x

    class SwinTransformerBlock(nn.Module):
        r""" Swin Transformer Block.

        Args:
            dim (int): Number of input channels.
            input_resolution (tuple[int]): Input resulotion.
            num_heads (int): Number of attention heads.
            window_size (int): Window size.
            shift_size (int): Shift size for SW-MSA.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
            drop (float, optional): Dropout rate. Default: 0.0
            attn_drop (float, optional): Attention dropout rate. Default: 0.0
            drop_path (float, optional): Stochastic depth rate. Default: 0.0
            act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
            norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
            pretrained_window_size (int): Window size in pre-training.
        """

        def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                     mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.,
                     act_layer=nn.GELU, norm_layer=nn.LayerNorm, pretrained_window_size=0):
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

            self.norm1 = norm_layer(dim)
            self.attn = WindowAttention(
                dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
                qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,
                pretrained_window_size=to_2tuple(pretrained_window_size))

            self.drop_path = nn.Identity()
            self.norm2 = norm_layer(dim)
            mlp_hidden_dim = int(dim * mlp_ratio)
            self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

            if self.shift_size > 0:
                # calculate attention mask for SW-MSA
                H, W = self.input_resolution
                img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
                h_slices = (slice(0, -self.window_size),
                            slice(-self.window_size, -self.shift_size),
                            slice(-self.shift_size, None))
                w_slices = (slice(0, -self.window_size),
                            slice(-self.window_size, -self.shift_size),
                            slice(-self.shift_size, None))
                cnt = 0
                for h in h_slices:
                    for w in w_slices:
                        img_mask[:, h, w, :] = cnt
                        cnt += 1

                mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
                mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
                attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
                attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
            else:
                attn_mask = None

            self.register_buffer("attn_mask", attn_mask)

        def forward(self, x):
            H, W = self.input_resolution
            B, L, C = x.shape
            assert L == H * W, "input feature has wrong size"

            shortcut = x
            x = x.view(B, H, W, C)

            # cyclic shift
            if self.shift_size > 0:
                shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            else:
                shifted_x = x

            # partition windows
            x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
            x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C

            # W-MSA/SW-MSA
            attn_windows = self.attn(x_windows, mask=self.attn_mask)  # nW*B, window_size*window_size, C

            # merge windows
            attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
            shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C

            # reverse cyclic shift
            if self.shift_size > 0:
                x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
            else:
                x = shifted_x
            x = x.view(B, H * W, C)
            x = shortcut + self.drop_path(self.norm1(x))

            # FFN
            x = x + self.drop_path(self.norm2(self.mlp(x)))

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
            self.norm = norm_layer(2 * dim)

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

            x = self.reduction(x)
            x = self.norm(x)

            return x

    class BasicLayer(nn.Module):
        """ A basic Swin Transformer layer for one stage.

        Args:
            dim (int): Number of input channels.
            input_resolution (tuple[int]): Input resolution.
            depth (int): Number of blocks.
            num_heads (int): Number of attention heads.
            window_size (int): Local window size.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
            drop (float, optional): Dropout rate. Default: 0.0
            attn_drop (float, optional): Attention dropout rate. Default: 0.0
            drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
            norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
            downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
            use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
            pretrained_window_size (int): Local window size in pre-training.
        """

        def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                     mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                     drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                     pretrained_window_size=0):

            super().__init__()
            self.dim = dim
            self.input_resolution = input_resolution
            self.depth = depth
            self.use_checkpoint = use_checkpoint

            # build blocks
            self.blocks = nn.ModuleList([
                SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                     num_heads=num_heads, window_size=window_size,
                                     shift_size=0 if (i % 2 == 0) else window_size // 2,
                                     mlp_ratio=mlp_ratio,
                                     qkv_bias=qkv_bias,
                                     drop=drop, attn_drop=attn_drop,
                                     drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                     norm_layer=norm_layer,
                                     pretrained_window_size=pretrained_window_size)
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


    class Model(nn.Module):
        r""" Swin Transformer
            A PyTorch impl of : `Swin Transformer: Hierarchical Vision Transformer using Shifted Windows`  -
              https://arxiv.org/pdf/2103.14030

        Args:
            img_size (int | tuple(int)): Input image size. Default 224
            patch_size (int | tuple(int)): Patch size. Default: 4
            in_chans (int): Number of input image channels. Default: 3
            num_classes (int): Number of classes for classification head. Default: 1000
            embed_dim (int): Patch embedding dimension. Default: 96
            depths (tuple(int)): Depth of each Swin Transformer layer.
            num_heads (tuple(int)): Number of attention heads in different layers.
            window_size (int): Window size. Default: 7
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4
            qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
            drop_rate (float): Dropout rate. Default: 0
            attn_drop_rate (float): Attention dropout rate. Default: 0
            drop_path_rate (float): Stochastic depth rate. Default: 0.1
            norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
            patch_norm (bool): If True, add normalization after patch embedding. Default: True
            use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
            pretrained_window_sizes (tuple(int)): Pretrained window sizes of each layer.
        """

        def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                     embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                     window_size=7, mlp_ratio=4., qkv_bias=True,
                     drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                     norm_layer=nn.LayerNorm, patch_norm=True,
                     use_checkpoint=False, pretrained_window_sizes=[0, 0, 0, 0], **kwargs):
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
                                   qkv_bias=qkv_bias,
                                   drop=drop_rate, attn_drop=attn_drop_rate,
                                   drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                                   norm_layer=norm_layer,
                                   downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                                   use_checkpoint=use_checkpoint,
                                   pretrained_window_size=pretrained_window_sizes[i_layer])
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