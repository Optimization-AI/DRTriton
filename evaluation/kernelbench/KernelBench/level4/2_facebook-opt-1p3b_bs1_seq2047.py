"""Auto-generated from torch.export graph."""

import torch
from torch import device

def get_placeholders(model, *inputs):
    """
    Collect all placeholder tensors needed by graph_forward().

    Parameters
    ----------
    model : torch.nn.Module
    *inputs : torch.Tensor
        Positional inputs in order: ['x']
    """
    ph = {}

    # ── parameters ──────────────────────────────────────────────
    _params = dict(model.named_parameters(remove_duplicate=False))
    for name, tensor in _params.items():
        ph['p_' + name.replace('.', '_').lower()] = tensor

    # ── buffers ─────────────────────────────────────────────────
    _buffers = dict(model.named_buffers())
    for name, tensor in _buffers.items():
        ph['b_' + name.replace('.', '_').lower()] = tensor

    # ── runtime inputs ───────────────────────────────────────
    ph['x'] = inputs[0]

    return ph


"""
Auto-generated forward pass from torch.export graph.
Call graph_forward(ph) where ph is a dict of placeholder tensors.
"""

import torch


def graph_forward(ph: dict):
    """
    ph: dict mapping placeholder names to tensors.
    Expected keys:
        'p_model_model_decoder_embed_positions_weight'
        'p_model_model_decoder_embed_tokens_weight'
        'p_model_model_decoder_layers_0_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_0_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_0_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_0_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_0_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_0_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_0_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_0_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_0_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_0_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_0_final_layer_norm_weight'
        'p_model_model_decoder_layers_0_final_layer_norm_bias'
        'p_model_model_decoder_layers_0_fc1_weight'
        'p_model_model_decoder_layers_0_fc1_bias'
        'p_model_model_decoder_layers_0_fc2_weight'
        'p_model_model_decoder_layers_0_fc2_bias'
        'p_model_model_decoder_layers_1_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_1_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_1_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_1_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_1_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_1_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_1_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_1_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_1_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_1_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_1_final_layer_norm_weight'
        'p_model_model_decoder_layers_1_final_layer_norm_bias'
        'p_model_model_decoder_layers_1_fc1_weight'
        'p_model_model_decoder_layers_1_fc1_bias'
        'p_model_model_decoder_layers_1_fc2_weight'
        'p_model_model_decoder_layers_1_fc2_bias'
        'p_model_model_decoder_layers_2_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_2_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_2_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_2_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_2_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_2_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_2_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_2_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_2_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_2_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_2_final_layer_norm_weight'
        'p_model_model_decoder_layers_2_final_layer_norm_bias'
        'p_model_model_decoder_layers_2_fc1_weight'
        'p_model_model_decoder_layers_2_fc1_bias'
        'p_model_model_decoder_layers_2_fc2_weight'
        'p_model_model_decoder_layers_2_fc2_bias'
        'p_model_model_decoder_layers_3_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_3_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_3_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_3_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_3_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_3_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_3_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_3_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_3_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_3_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_3_final_layer_norm_weight'
        'p_model_model_decoder_layers_3_final_layer_norm_bias'
        'p_model_model_decoder_layers_3_fc1_weight'
        'p_model_model_decoder_layers_3_fc1_bias'
        'p_model_model_decoder_layers_3_fc2_weight'
        'p_model_model_decoder_layers_3_fc2_bias'
        'p_model_model_decoder_layers_4_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_4_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_4_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_4_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_4_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_4_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_4_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_4_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_4_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_4_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_4_final_layer_norm_weight'
        'p_model_model_decoder_layers_4_final_layer_norm_bias'
        'p_model_model_decoder_layers_4_fc1_weight'
        'p_model_model_decoder_layers_4_fc1_bias'
        'p_model_model_decoder_layers_4_fc2_weight'
        'p_model_model_decoder_layers_4_fc2_bias'
        'p_model_model_decoder_layers_5_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_5_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_5_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_5_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_5_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_5_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_5_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_5_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_5_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_5_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_5_final_layer_norm_weight'
        'p_model_model_decoder_layers_5_final_layer_norm_bias'
        'p_model_model_decoder_layers_5_fc1_weight'
        'p_model_model_decoder_layers_5_fc1_bias'
        'p_model_model_decoder_layers_5_fc2_weight'
        'p_model_model_decoder_layers_5_fc2_bias'
        'p_model_model_decoder_layers_6_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_6_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_6_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_6_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_6_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_6_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_6_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_6_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_6_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_6_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_6_final_layer_norm_weight'
        'p_model_model_decoder_layers_6_final_layer_norm_bias'
        'p_model_model_decoder_layers_6_fc1_weight'
        'p_model_model_decoder_layers_6_fc1_bias'
        'p_model_model_decoder_layers_6_fc2_weight'
        'p_model_model_decoder_layers_6_fc2_bias'
        'p_model_model_decoder_layers_7_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_7_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_7_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_7_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_7_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_7_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_7_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_7_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_7_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_7_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_7_final_layer_norm_weight'
        'p_model_model_decoder_layers_7_final_layer_norm_bias'
        'p_model_model_decoder_layers_7_fc1_weight'
        'p_model_model_decoder_layers_7_fc1_bias'
        'p_model_model_decoder_layers_7_fc2_weight'
        'p_model_model_decoder_layers_7_fc2_bias'
        'p_model_model_decoder_layers_8_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_8_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_8_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_8_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_8_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_8_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_8_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_8_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_8_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_8_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_8_final_layer_norm_weight'
        'p_model_model_decoder_layers_8_final_layer_norm_bias'
        'p_model_model_decoder_layers_8_fc1_weight'
        'p_model_model_decoder_layers_8_fc1_bias'
        'p_model_model_decoder_layers_8_fc2_weight'
        'p_model_model_decoder_layers_8_fc2_bias'
        'p_model_model_decoder_layers_9_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_9_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_9_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_9_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_9_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_9_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_9_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_9_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_9_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_9_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_9_final_layer_norm_weight'
        'p_model_model_decoder_layers_9_final_layer_norm_bias'
        'p_model_model_decoder_layers_9_fc1_weight'
        'p_model_model_decoder_layers_9_fc1_bias'
        'p_model_model_decoder_layers_9_fc2_weight'
        'p_model_model_decoder_layers_9_fc2_bias'
        'p_model_model_decoder_layers_10_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_10_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_10_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_10_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_10_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_10_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_10_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_10_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_10_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_10_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_10_final_layer_norm_weight'
        'p_model_model_decoder_layers_10_final_layer_norm_bias'
        'p_model_model_decoder_layers_10_fc1_weight'
        'p_model_model_decoder_layers_10_fc1_bias'
        'p_model_model_decoder_layers_10_fc2_weight'
        'p_model_model_decoder_layers_10_fc2_bias'
        'p_model_model_decoder_layers_11_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_11_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_11_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_11_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_11_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_11_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_11_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_11_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_11_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_11_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_11_final_layer_norm_weight'
        'p_model_model_decoder_layers_11_final_layer_norm_bias'
        'p_model_model_decoder_layers_11_fc1_weight'
        'p_model_model_decoder_layers_11_fc1_bias'
        'p_model_model_decoder_layers_11_fc2_weight'
        'p_model_model_decoder_layers_11_fc2_bias'
        'p_model_model_decoder_layers_12_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_12_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_12_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_12_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_12_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_12_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_12_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_12_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_12_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_12_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_12_final_layer_norm_weight'
        'p_model_model_decoder_layers_12_final_layer_norm_bias'
        'p_model_model_decoder_layers_12_fc1_weight'
        'p_model_model_decoder_layers_12_fc1_bias'
        'p_model_model_decoder_layers_12_fc2_weight'
        'p_model_model_decoder_layers_12_fc2_bias'
        'p_model_model_decoder_layers_13_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_13_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_13_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_13_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_13_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_13_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_13_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_13_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_13_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_13_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_13_final_layer_norm_weight'
        'p_model_model_decoder_layers_13_final_layer_norm_bias'
        'p_model_model_decoder_layers_13_fc1_weight'
        'p_model_model_decoder_layers_13_fc1_bias'
        'p_model_model_decoder_layers_13_fc2_weight'
        'p_model_model_decoder_layers_13_fc2_bias'
        'p_model_model_decoder_layers_14_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_14_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_14_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_14_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_14_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_14_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_14_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_14_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_14_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_14_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_14_final_layer_norm_weight'
        'p_model_model_decoder_layers_14_final_layer_norm_bias'
        'p_model_model_decoder_layers_14_fc1_weight'
        'p_model_model_decoder_layers_14_fc1_bias'
        'p_model_model_decoder_layers_14_fc2_weight'
        'p_model_model_decoder_layers_14_fc2_bias'
        'p_model_model_decoder_layers_15_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_15_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_15_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_15_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_15_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_15_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_15_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_15_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_15_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_15_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_15_final_layer_norm_weight'
        'p_model_model_decoder_layers_15_final_layer_norm_bias'
        'p_model_model_decoder_layers_15_fc1_weight'
        'p_model_model_decoder_layers_15_fc1_bias'
        'p_model_model_decoder_layers_15_fc2_weight'
        'p_model_model_decoder_layers_15_fc2_bias'
        'p_model_model_decoder_layers_16_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_16_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_16_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_16_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_16_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_16_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_16_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_16_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_16_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_16_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_16_final_layer_norm_weight'
        'p_model_model_decoder_layers_16_final_layer_norm_bias'
        'p_model_model_decoder_layers_16_fc1_weight'
        'p_model_model_decoder_layers_16_fc1_bias'
        'p_model_model_decoder_layers_16_fc2_weight'
        'p_model_model_decoder_layers_16_fc2_bias'
        'p_model_model_decoder_layers_17_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_17_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_17_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_17_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_17_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_17_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_17_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_17_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_17_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_17_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_17_final_layer_norm_weight'
        'p_model_model_decoder_layers_17_final_layer_norm_bias'
        'p_model_model_decoder_layers_17_fc1_weight'
        'p_model_model_decoder_layers_17_fc1_bias'
        'p_model_model_decoder_layers_17_fc2_weight'
        'p_model_model_decoder_layers_17_fc2_bias'
        'p_model_model_decoder_layers_18_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_18_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_18_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_18_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_18_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_18_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_18_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_18_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_18_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_18_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_18_final_layer_norm_weight'
        'p_model_model_decoder_layers_18_final_layer_norm_bias'
        'p_model_model_decoder_layers_18_fc1_weight'
        'p_model_model_decoder_layers_18_fc1_bias'
        'p_model_model_decoder_layers_18_fc2_weight'
        'p_model_model_decoder_layers_18_fc2_bias'
        'p_model_model_decoder_layers_19_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_19_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_19_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_19_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_19_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_19_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_19_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_19_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_19_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_19_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_19_final_layer_norm_weight'
        'p_model_model_decoder_layers_19_final_layer_norm_bias'
        'p_model_model_decoder_layers_19_fc1_weight'
        'p_model_model_decoder_layers_19_fc1_bias'
        'p_model_model_decoder_layers_19_fc2_weight'
        'p_model_model_decoder_layers_19_fc2_bias'
        'p_model_model_decoder_layers_20_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_20_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_20_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_20_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_20_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_20_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_20_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_20_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_20_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_20_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_20_final_layer_norm_weight'
        'p_model_model_decoder_layers_20_final_layer_norm_bias'
        'p_model_model_decoder_layers_20_fc1_weight'
        'p_model_model_decoder_layers_20_fc1_bias'
        'p_model_model_decoder_layers_20_fc2_weight'
        'p_model_model_decoder_layers_20_fc2_bias'
        'p_model_model_decoder_layers_21_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_21_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_21_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_21_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_21_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_21_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_21_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_21_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_21_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_21_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_21_final_layer_norm_weight'
        'p_model_model_decoder_layers_21_final_layer_norm_bias'
        'p_model_model_decoder_layers_21_fc1_weight'
        'p_model_model_decoder_layers_21_fc1_bias'
        'p_model_model_decoder_layers_21_fc2_weight'
        'p_model_model_decoder_layers_21_fc2_bias'
        'p_model_model_decoder_layers_22_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_22_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_22_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_22_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_22_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_22_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_22_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_22_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_22_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_22_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_22_final_layer_norm_weight'
        'p_model_model_decoder_layers_22_final_layer_norm_bias'
        'p_model_model_decoder_layers_22_fc1_weight'
        'p_model_model_decoder_layers_22_fc1_bias'
        'p_model_model_decoder_layers_22_fc2_weight'
        'p_model_model_decoder_layers_22_fc2_bias'
        'p_model_model_decoder_layers_23_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_23_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_23_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_23_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_23_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_23_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_23_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_23_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_23_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_23_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_23_final_layer_norm_weight'
        'p_model_model_decoder_layers_23_final_layer_norm_bias'
        'p_model_model_decoder_layers_23_fc1_weight'
        'p_model_model_decoder_layers_23_fc1_bias'
        'p_model_model_decoder_layers_23_fc2_weight'
        'p_model_model_decoder_layers_23_fc2_bias'
        'p_model_model_decoder_final_layer_norm_weight'
        'p_model_model_decoder_final_layer_norm_bias'
        'p_model_lm_head_weight'
        'x'
    """
    p_model_model_decoder_embed_positions_weight = ph['p_model_model_decoder_embed_positions_weight']
    p_model_model_decoder_embed_tokens_weight = ph['p_model_model_decoder_embed_tokens_weight']
    p_model_model_decoder_layers_0_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_0_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_0_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_0_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_0_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_0_self_attn_q_proj_weight']
    p_model_model_decoder_layers_0_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_0_self_attn_q_proj_bias']
    p_model_model_decoder_layers_0_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_0_self_attn_k_proj_weight']
    p_model_model_decoder_layers_0_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_0_self_attn_k_proj_bias']
    p_model_model_decoder_layers_0_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_0_self_attn_v_proj_weight']
    p_model_model_decoder_layers_0_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_0_self_attn_v_proj_bias']
    p_model_model_decoder_layers_0_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_0_self_attn_out_proj_weight']
    p_model_model_decoder_layers_0_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_0_self_attn_out_proj_bias']
    p_model_model_decoder_layers_0_final_layer_norm_weight = ph['p_model_model_decoder_layers_0_final_layer_norm_weight']
    p_model_model_decoder_layers_0_final_layer_norm_bias = ph['p_model_model_decoder_layers_0_final_layer_norm_bias']
    p_model_model_decoder_layers_0_fc1_weight = ph['p_model_model_decoder_layers_0_fc1_weight']
    p_model_model_decoder_layers_0_fc1_bias = ph['p_model_model_decoder_layers_0_fc1_bias']
    p_model_model_decoder_layers_0_fc2_weight = ph['p_model_model_decoder_layers_0_fc2_weight']
    p_model_model_decoder_layers_0_fc2_bias = ph['p_model_model_decoder_layers_0_fc2_bias']
    p_model_model_decoder_layers_1_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_1_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_1_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_1_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_1_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_1_self_attn_q_proj_weight']
    p_model_model_decoder_layers_1_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_1_self_attn_q_proj_bias']
    p_model_model_decoder_layers_1_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_1_self_attn_k_proj_weight']
    p_model_model_decoder_layers_1_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_1_self_attn_k_proj_bias']
    p_model_model_decoder_layers_1_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_1_self_attn_v_proj_weight']
    p_model_model_decoder_layers_1_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_1_self_attn_v_proj_bias']
    p_model_model_decoder_layers_1_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_1_self_attn_out_proj_weight']
    p_model_model_decoder_layers_1_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_1_self_attn_out_proj_bias']
    p_model_model_decoder_layers_1_final_layer_norm_weight = ph['p_model_model_decoder_layers_1_final_layer_norm_weight']
    p_model_model_decoder_layers_1_final_layer_norm_bias = ph['p_model_model_decoder_layers_1_final_layer_norm_bias']
    p_model_model_decoder_layers_1_fc1_weight = ph['p_model_model_decoder_layers_1_fc1_weight']
    p_model_model_decoder_layers_1_fc1_bias = ph['p_model_model_decoder_layers_1_fc1_bias']
    p_model_model_decoder_layers_1_fc2_weight = ph['p_model_model_decoder_layers_1_fc2_weight']
    p_model_model_decoder_layers_1_fc2_bias = ph['p_model_model_decoder_layers_1_fc2_bias']
    p_model_model_decoder_layers_2_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_2_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_2_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_2_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_2_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_2_self_attn_q_proj_weight']
    p_model_model_decoder_layers_2_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_2_self_attn_q_proj_bias']
    p_model_model_decoder_layers_2_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_2_self_attn_k_proj_weight']
    p_model_model_decoder_layers_2_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_2_self_attn_k_proj_bias']
    p_model_model_decoder_layers_2_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_2_self_attn_v_proj_weight']
    p_model_model_decoder_layers_2_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_2_self_attn_v_proj_bias']
    p_model_model_decoder_layers_2_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_2_self_attn_out_proj_weight']
    p_model_model_decoder_layers_2_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_2_self_attn_out_proj_bias']
    p_model_model_decoder_layers_2_final_layer_norm_weight = ph['p_model_model_decoder_layers_2_final_layer_norm_weight']
    p_model_model_decoder_layers_2_final_layer_norm_bias = ph['p_model_model_decoder_layers_2_final_layer_norm_bias']
    p_model_model_decoder_layers_2_fc1_weight = ph['p_model_model_decoder_layers_2_fc1_weight']
    p_model_model_decoder_layers_2_fc1_bias = ph['p_model_model_decoder_layers_2_fc1_bias']
    p_model_model_decoder_layers_2_fc2_weight = ph['p_model_model_decoder_layers_2_fc2_weight']
    p_model_model_decoder_layers_2_fc2_bias = ph['p_model_model_decoder_layers_2_fc2_bias']
    p_model_model_decoder_layers_3_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_3_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_3_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_3_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_3_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_3_self_attn_q_proj_weight']
    p_model_model_decoder_layers_3_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_3_self_attn_q_proj_bias']
    p_model_model_decoder_layers_3_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_3_self_attn_k_proj_weight']
    p_model_model_decoder_layers_3_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_3_self_attn_k_proj_bias']
    p_model_model_decoder_layers_3_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_3_self_attn_v_proj_weight']
    p_model_model_decoder_layers_3_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_3_self_attn_v_proj_bias']
    p_model_model_decoder_layers_3_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_3_self_attn_out_proj_weight']
    p_model_model_decoder_layers_3_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_3_self_attn_out_proj_bias']
    p_model_model_decoder_layers_3_final_layer_norm_weight = ph['p_model_model_decoder_layers_3_final_layer_norm_weight']
    p_model_model_decoder_layers_3_final_layer_norm_bias = ph['p_model_model_decoder_layers_3_final_layer_norm_bias']
    p_model_model_decoder_layers_3_fc1_weight = ph['p_model_model_decoder_layers_3_fc1_weight']
    p_model_model_decoder_layers_3_fc1_bias = ph['p_model_model_decoder_layers_3_fc1_bias']
    p_model_model_decoder_layers_3_fc2_weight = ph['p_model_model_decoder_layers_3_fc2_weight']
    p_model_model_decoder_layers_3_fc2_bias = ph['p_model_model_decoder_layers_3_fc2_bias']
    p_model_model_decoder_layers_4_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_4_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_4_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_4_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_4_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_4_self_attn_q_proj_weight']
    p_model_model_decoder_layers_4_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_4_self_attn_q_proj_bias']
    p_model_model_decoder_layers_4_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_4_self_attn_k_proj_weight']
    p_model_model_decoder_layers_4_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_4_self_attn_k_proj_bias']
    p_model_model_decoder_layers_4_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_4_self_attn_v_proj_weight']
    p_model_model_decoder_layers_4_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_4_self_attn_v_proj_bias']
    p_model_model_decoder_layers_4_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_4_self_attn_out_proj_weight']
    p_model_model_decoder_layers_4_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_4_self_attn_out_proj_bias']
    p_model_model_decoder_layers_4_final_layer_norm_weight = ph['p_model_model_decoder_layers_4_final_layer_norm_weight']
    p_model_model_decoder_layers_4_final_layer_norm_bias = ph['p_model_model_decoder_layers_4_final_layer_norm_bias']
    p_model_model_decoder_layers_4_fc1_weight = ph['p_model_model_decoder_layers_4_fc1_weight']
    p_model_model_decoder_layers_4_fc1_bias = ph['p_model_model_decoder_layers_4_fc1_bias']
    p_model_model_decoder_layers_4_fc2_weight = ph['p_model_model_decoder_layers_4_fc2_weight']
    p_model_model_decoder_layers_4_fc2_bias = ph['p_model_model_decoder_layers_4_fc2_bias']
    p_model_model_decoder_layers_5_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_5_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_5_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_5_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_5_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_5_self_attn_q_proj_weight']
    p_model_model_decoder_layers_5_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_5_self_attn_q_proj_bias']
    p_model_model_decoder_layers_5_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_5_self_attn_k_proj_weight']
    p_model_model_decoder_layers_5_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_5_self_attn_k_proj_bias']
    p_model_model_decoder_layers_5_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_5_self_attn_v_proj_weight']
    p_model_model_decoder_layers_5_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_5_self_attn_v_proj_bias']
    p_model_model_decoder_layers_5_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_5_self_attn_out_proj_weight']
    p_model_model_decoder_layers_5_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_5_self_attn_out_proj_bias']
    p_model_model_decoder_layers_5_final_layer_norm_weight = ph['p_model_model_decoder_layers_5_final_layer_norm_weight']
    p_model_model_decoder_layers_5_final_layer_norm_bias = ph['p_model_model_decoder_layers_5_final_layer_norm_bias']
    p_model_model_decoder_layers_5_fc1_weight = ph['p_model_model_decoder_layers_5_fc1_weight']
    p_model_model_decoder_layers_5_fc1_bias = ph['p_model_model_decoder_layers_5_fc1_bias']
    p_model_model_decoder_layers_5_fc2_weight = ph['p_model_model_decoder_layers_5_fc2_weight']
    p_model_model_decoder_layers_5_fc2_bias = ph['p_model_model_decoder_layers_5_fc2_bias']
    p_model_model_decoder_layers_6_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_6_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_6_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_6_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_6_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_6_self_attn_q_proj_weight']
    p_model_model_decoder_layers_6_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_6_self_attn_q_proj_bias']
    p_model_model_decoder_layers_6_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_6_self_attn_k_proj_weight']
    p_model_model_decoder_layers_6_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_6_self_attn_k_proj_bias']
    p_model_model_decoder_layers_6_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_6_self_attn_v_proj_weight']
    p_model_model_decoder_layers_6_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_6_self_attn_v_proj_bias']
    p_model_model_decoder_layers_6_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_6_self_attn_out_proj_weight']
    p_model_model_decoder_layers_6_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_6_self_attn_out_proj_bias']
    p_model_model_decoder_layers_6_final_layer_norm_weight = ph['p_model_model_decoder_layers_6_final_layer_norm_weight']
    p_model_model_decoder_layers_6_final_layer_norm_bias = ph['p_model_model_decoder_layers_6_final_layer_norm_bias']
    p_model_model_decoder_layers_6_fc1_weight = ph['p_model_model_decoder_layers_6_fc1_weight']
    p_model_model_decoder_layers_6_fc1_bias = ph['p_model_model_decoder_layers_6_fc1_bias']
    p_model_model_decoder_layers_6_fc2_weight = ph['p_model_model_decoder_layers_6_fc2_weight']
    p_model_model_decoder_layers_6_fc2_bias = ph['p_model_model_decoder_layers_6_fc2_bias']
    p_model_model_decoder_layers_7_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_7_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_7_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_7_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_7_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_7_self_attn_q_proj_weight']
    p_model_model_decoder_layers_7_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_7_self_attn_q_proj_bias']
    p_model_model_decoder_layers_7_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_7_self_attn_k_proj_weight']
    p_model_model_decoder_layers_7_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_7_self_attn_k_proj_bias']
    p_model_model_decoder_layers_7_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_7_self_attn_v_proj_weight']
    p_model_model_decoder_layers_7_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_7_self_attn_v_proj_bias']
    p_model_model_decoder_layers_7_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_7_self_attn_out_proj_weight']
    p_model_model_decoder_layers_7_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_7_self_attn_out_proj_bias']
    p_model_model_decoder_layers_7_final_layer_norm_weight = ph['p_model_model_decoder_layers_7_final_layer_norm_weight']
    p_model_model_decoder_layers_7_final_layer_norm_bias = ph['p_model_model_decoder_layers_7_final_layer_norm_bias']
    p_model_model_decoder_layers_7_fc1_weight = ph['p_model_model_decoder_layers_7_fc1_weight']
    p_model_model_decoder_layers_7_fc1_bias = ph['p_model_model_decoder_layers_7_fc1_bias']
    p_model_model_decoder_layers_7_fc2_weight = ph['p_model_model_decoder_layers_7_fc2_weight']
    p_model_model_decoder_layers_7_fc2_bias = ph['p_model_model_decoder_layers_7_fc2_bias']
    p_model_model_decoder_layers_8_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_8_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_8_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_8_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_8_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_8_self_attn_q_proj_weight']
    p_model_model_decoder_layers_8_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_8_self_attn_q_proj_bias']
    p_model_model_decoder_layers_8_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_8_self_attn_k_proj_weight']
    p_model_model_decoder_layers_8_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_8_self_attn_k_proj_bias']
    p_model_model_decoder_layers_8_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_8_self_attn_v_proj_weight']
    p_model_model_decoder_layers_8_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_8_self_attn_v_proj_bias']
    p_model_model_decoder_layers_8_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_8_self_attn_out_proj_weight']
    p_model_model_decoder_layers_8_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_8_self_attn_out_proj_bias']
    p_model_model_decoder_layers_8_final_layer_norm_weight = ph['p_model_model_decoder_layers_8_final_layer_norm_weight']
    p_model_model_decoder_layers_8_final_layer_norm_bias = ph['p_model_model_decoder_layers_8_final_layer_norm_bias']
    p_model_model_decoder_layers_8_fc1_weight = ph['p_model_model_decoder_layers_8_fc1_weight']
    p_model_model_decoder_layers_8_fc1_bias = ph['p_model_model_decoder_layers_8_fc1_bias']
    p_model_model_decoder_layers_8_fc2_weight = ph['p_model_model_decoder_layers_8_fc2_weight']
    p_model_model_decoder_layers_8_fc2_bias = ph['p_model_model_decoder_layers_8_fc2_bias']
    p_model_model_decoder_layers_9_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_9_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_9_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_9_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_9_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_9_self_attn_q_proj_weight']
    p_model_model_decoder_layers_9_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_9_self_attn_q_proj_bias']
    p_model_model_decoder_layers_9_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_9_self_attn_k_proj_weight']
    p_model_model_decoder_layers_9_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_9_self_attn_k_proj_bias']
    p_model_model_decoder_layers_9_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_9_self_attn_v_proj_weight']
    p_model_model_decoder_layers_9_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_9_self_attn_v_proj_bias']
    p_model_model_decoder_layers_9_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_9_self_attn_out_proj_weight']
    p_model_model_decoder_layers_9_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_9_self_attn_out_proj_bias']
    p_model_model_decoder_layers_9_final_layer_norm_weight = ph['p_model_model_decoder_layers_9_final_layer_norm_weight']
    p_model_model_decoder_layers_9_final_layer_norm_bias = ph['p_model_model_decoder_layers_9_final_layer_norm_bias']
    p_model_model_decoder_layers_9_fc1_weight = ph['p_model_model_decoder_layers_9_fc1_weight']
    p_model_model_decoder_layers_9_fc1_bias = ph['p_model_model_decoder_layers_9_fc1_bias']
    p_model_model_decoder_layers_9_fc2_weight = ph['p_model_model_decoder_layers_9_fc2_weight']
    p_model_model_decoder_layers_9_fc2_bias = ph['p_model_model_decoder_layers_9_fc2_bias']
    p_model_model_decoder_layers_10_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_10_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_10_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_10_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_10_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_10_self_attn_q_proj_weight']
    p_model_model_decoder_layers_10_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_10_self_attn_q_proj_bias']
    p_model_model_decoder_layers_10_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_10_self_attn_k_proj_weight']
    p_model_model_decoder_layers_10_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_10_self_attn_k_proj_bias']
    p_model_model_decoder_layers_10_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_10_self_attn_v_proj_weight']
    p_model_model_decoder_layers_10_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_10_self_attn_v_proj_bias']
    p_model_model_decoder_layers_10_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_10_self_attn_out_proj_weight']
    p_model_model_decoder_layers_10_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_10_self_attn_out_proj_bias']
    p_model_model_decoder_layers_10_final_layer_norm_weight = ph['p_model_model_decoder_layers_10_final_layer_norm_weight']
    p_model_model_decoder_layers_10_final_layer_norm_bias = ph['p_model_model_decoder_layers_10_final_layer_norm_bias']
    p_model_model_decoder_layers_10_fc1_weight = ph['p_model_model_decoder_layers_10_fc1_weight']
    p_model_model_decoder_layers_10_fc1_bias = ph['p_model_model_decoder_layers_10_fc1_bias']
    p_model_model_decoder_layers_10_fc2_weight = ph['p_model_model_decoder_layers_10_fc2_weight']
    p_model_model_decoder_layers_10_fc2_bias = ph['p_model_model_decoder_layers_10_fc2_bias']
    p_model_model_decoder_layers_11_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_11_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_11_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_11_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_11_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_11_self_attn_q_proj_weight']
    p_model_model_decoder_layers_11_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_11_self_attn_q_proj_bias']
    p_model_model_decoder_layers_11_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_11_self_attn_k_proj_weight']
    p_model_model_decoder_layers_11_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_11_self_attn_k_proj_bias']
    p_model_model_decoder_layers_11_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_11_self_attn_v_proj_weight']
    p_model_model_decoder_layers_11_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_11_self_attn_v_proj_bias']
    p_model_model_decoder_layers_11_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_11_self_attn_out_proj_weight']
    p_model_model_decoder_layers_11_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_11_self_attn_out_proj_bias']
    p_model_model_decoder_layers_11_final_layer_norm_weight = ph['p_model_model_decoder_layers_11_final_layer_norm_weight']
    p_model_model_decoder_layers_11_final_layer_norm_bias = ph['p_model_model_decoder_layers_11_final_layer_norm_bias']
    p_model_model_decoder_layers_11_fc1_weight = ph['p_model_model_decoder_layers_11_fc1_weight']
    p_model_model_decoder_layers_11_fc1_bias = ph['p_model_model_decoder_layers_11_fc1_bias']
    p_model_model_decoder_layers_11_fc2_weight = ph['p_model_model_decoder_layers_11_fc2_weight']
    p_model_model_decoder_layers_11_fc2_bias = ph['p_model_model_decoder_layers_11_fc2_bias']
    p_model_model_decoder_layers_12_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_12_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_12_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_12_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_12_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_12_self_attn_q_proj_weight']
    p_model_model_decoder_layers_12_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_12_self_attn_q_proj_bias']
    p_model_model_decoder_layers_12_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_12_self_attn_k_proj_weight']
    p_model_model_decoder_layers_12_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_12_self_attn_k_proj_bias']
    p_model_model_decoder_layers_12_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_12_self_attn_v_proj_weight']
    p_model_model_decoder_layers_12_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_12_self_attn_v_proj_bias']
    p_model_model_decoder_layers_12_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_12_self_attn_out_proj_weight']
    p_model_model_decoder_layers_12_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_12_self_attn_out_proj_bias']
    p_model_model_decoder_layers_12_final_layer_norm_weight = ph['p_model_model_decoder_layers_12_final_layer_norm_weight']
    p_model_model_decoder_layers_12_final_layer_norm_bias = ph['p_model_model_decoder_layers_12_final_layer_norm_bias']
    p_model_model_decoder_layers_12_fc1_weight = ph['p_model_model_decoder_layers_12_fc1_weight']
    p_model_model_decoder_layers_12_fc1_bias = ph['p_model_model_decoder_layers_12_fc1_bias']
    p_model_model_decoder_layers_12_fc2_weight = ph['p_model_model_decoder_layers_12_fc2_weight']
    p_model_model_decoder_layers_12_fc2_bias = ph['p_model_model_decoder_layers_12_fc2_bias']
    p_model_model_decoder_layers_13_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_13_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_13_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_13_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_13_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_13_self_attn_q_proj_weight']
    p_model_model_decoder_layers_13_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_13_self_attn_q_proj_bias']
    p_model_model_decoder_layers_13_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_13_self_attn_k_proj_weight']
    p_model_model_decoder_layers_13_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_13_self_attn_k_proj_bias']
    p_model_model_decoder_layers_13_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_13_self_attn_v_proj_weight']
    p_model_model_decoder_layers_13_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_13_self_attn_v_proj_bias']
    p_model_model_decoder_layers_13_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_13_self_attn_out_proj_weight']
    p_model_model_decoder_layers_13_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_13_self_attn_out_proj_bias']
    p_model_model_decoder_layers_13_final_layer_norm_weight = ph['p_model_model_decoder_layers_13_final_layer_norm_weight']
    p_model_model_decoder_layers_13_final_layer_norm_bias = ph['p_model_model_decoder_layers_13_final_layer_norm_bias']
    p_model_model_decoder_layers_13_fc1_weight = ph['p_model_model_decoder_layers_13_fc1_weight']
    p_model_model_decoder_layers_13_fc1_bias = ph['p_model_model_decoder_layers_13_fc1_bias']
    p_model_model_decoder_layers_13_fc2_weight = ph['p_model_model_decoder_layers_13_fc2_weight']
    p_model_model_decoder_layers_13_fc2_bias = ph['p_model_model_decoder_layers_13_fc2_bias']
    p_model_model_decoder_layers_14_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_14_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_14_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_14_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_14_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_14_self_attn_q_proj_weight']
    p_model_model_decoder_layers_14_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_14_self_attn_q_proj_bias']
    p_model_model_decoder_layers_14_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_14_self_attn_k_proj_weight']
    p_model_model_decoder_layers_14_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_14_self_attn_k_proj_bias']
    p_model_model_decoder_layers_14_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_14_self_attn_v_proj_weight']
    p_model_model_decoder_layers_14_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_14_self_attn_v_proj_bias']
    p_model_model_decoder_layers_14_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_14_self_attn_out_proj_weight']
    p_model_model_decoder_layers_14_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_14_self_attn_out_proj_bias']
    p_model_model_decoder_layers_14_final_layer_norm_weight = ph['p_model_model_decoder_layers_14_final_layer_norm_weight']
    p_model_model_decoder_layers_14_final_layer_norm_bias = ph['p_model_model_decoder_layers_14_final_layer_norm_bias']
    p_model_model_decoder_layers_14_fc1_weight = ph['p_model_model_decoder_layers_14_fc1_weight']
    p_model_model_decoder_layers_14_fc1_bias = ph['p_model_model_decoder_layers_14_fc1_bias']
    p_model_model_decoder_layers_14_fc2_weight = ph['p_model_model_decoder_layers_14_fc2_weight']
    p_model_model_decoder_layers_14_fc2_bias = ph['p_model_model_decoder_layers_14_fc2_bias']
    p_model_model_decoder_layers_15_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_15_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_15_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_15_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_15_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_15_self_attn_q_proj_weight']
    p_model_model_decoder_layers_15_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_15_self_attn_q_proj_bias']
    p_model_model_decoder_layers_15_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_15_self_attn_k_proj_weight']
    p_model_model_decoder_layers_15_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_15_self_attn_k_proj_bias']
    p_model_model_decoder_layers_15_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_15_self_attn_v_proj_weight']
    p_model_model_decoder_layers_15_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_15_self_attn_v_proj_bias']
    p_model_model_decoder_layers_15_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_15_self_attn_out_proj_weight']
    p_model_model_decoder_layers_15_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_15_self_attn_out_proj_bias']
    p_model_model_decoder_layers_15_final_layer_norm_weight = ph['p_model_model_decoder_layers_15_final_layer_norm_weight']
    p_model_model_decoder_layers_15_final_layer_norm_bias = ph['p_model_model_decoder_layers_15_final_layer_norm_bias']
    p_model_model_decoder_layers_15_fc1_weight = ph['p_model_model_decoder_layers_15_fc1_weight']
    p_model_model_decoder_layers_15_fc1_bias = ph['p_model_model_decoder_layers_15_fc1_bias']
    p_model_model_decoder_layers_15_fc2_weight = ph['p_model_model_decoder_layers_15_fc2_weight']
    p_model_model_decoder_layers_15_fc2_bias = ph['p_model_model_decoder_layers_15_fc2_bias']
    p_model_model_decoder_layers_16_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_16_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_16_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_16_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_16_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_16_self_attn_q_proj_weight']
    p_model_model_decoder_layers_16_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_16_self_attn_q_proj_bias']
    p_model_model_decoder_layers_16_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_16_self_attn_k_proj_weight']
    p_model_model_decoder_layers_16_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_16_self_attn_k_proj_bias']
    p_model_model_decoder_layers_16_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_16_self_attn_v_proj_weight']
    p_model_model_decoder_layers_16_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_16_self_attn_v_proj_bias']
    p_model_model_decoder_layers_16_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_16_self_attn_out_proj_weight']
    p_model_model_decoder_layers_16_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_16_self_attn_out_proj_bias']
    p_model_model_decoder_layers_16_final_layer_norm_weight = ph['p_model_model_decoder_layers_16_final_layer_norm_weight']
    p_model_model_decoder_layers_16_final_layer_norm_bias = ph['p_model_model_decoder_layers_16_final_layer_norm_bias']
    p_model_model_decoder_layers_16_fc1_weight = ph['p_model_model_decoder_layers_16_fc1_weight']
    p_model_model_decoder_layers_16_fc1_bias = ph['p_model_model_decoder_layers_16_fc1_bias']
    p_model_model_decoder_layers_16_fc2_weight = ph['p_model_model_decoder_layers_16_fc2_weight']
    p_model_model_decoder_layers_16_fc2_bias = ph['p_model_model_decoder_layers_16_fc2_bias']
    p_model_model_decoder_layers_17_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_17_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_17_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_17_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_17_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_17_self_attn_q_proj_weight']
    p_model_model_decoder_layers_17_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_17_self_attn_q_proj_bias']
    p_model_model_decoder_layers_17_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_17_self_attn_k_proj_weight']
    p_model_model_decoder_layers_17_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_17_self_attn_k_proj_bias']
    p_model_model_decoder_layers_17_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_17_self_attn_v_proj_weight']
    p_model_model_decoder_layers_17_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_17_self_attn_v_proj_bias']
    p_model_model_decoder_layers_17_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_17_self_attn_out_proj_weight']
    p_model_model_decoder_layers_17_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_17_self_attn_out_proj_bias']
    p_model_model_decoder_layers_17_final_layer_norm_weight = ph['p_model_model_decoder_layers_17_final_layer_norm_weight']
    p_model_model_decoder_layers_17_final_layer_norm_bias = ph['p_model_model_decoder_layers_17_final_layer_norm_bias']
    p_model_model_decoder_layers_17_fc1_weight = ph['p_model_model_decoder_layers_17_fc1_weight']
    p_model_model_decoder_layers_17_fc1_bias = ph['p_model_model_decoder_layers_17_fc1_bias']
    p_model_model_decoder_layers_17_fc2_weight = ph['p_model_model_decoder_layers_17_fc2_weight']
    p_model_model_decoder_layers_17_fc2_bias = ph['p_model_model_decoder_layers_17_fc2_bias']
    p_model_model_decoder_layers_18_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_18_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_18_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_18_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_18_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_18_self_attn_q_proj_weight']
    p_model_model_decoder_layers_18_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_18_self_attn_q_proj_bias']
    p_model_model_decoder_layers_18_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_18_self_attn_k_proj_weight']
    p_model_model_decoder_layers_18_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_18_self_attn_k_proj_bias']
    p_model_model_decoder_layers_18_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_18_self_attn_v_proj_weight']
    p_model_model_decoder_layers_18_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_18_self_attn_v_proj_bias']
    p_model_model_decoder_layers_18_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_18_self_attn_out_proj_weight']
    p_model_model_decoder_layers_18_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_18_self_attn_out_proj_bias']
    p_model_model_decoder_layers_18_final_layer_norm_weight = ph['p_model_model_decoder_layers_18_final_layer_norm_weight']
    p_model_model_decoder_layers_18_final_layer_norm_bias = ph['p_model_model_decoder_layers_18_final_layer_norm_bias']
    p_model_model_decoder_layers_18_fc1_weight = ph['p_model_model_decoder_layers_18_fc1_weight']
    p_model_model_decoder_layers_18_fc1_bias = ph['p_model_model_decoder_layers_18_fc1_bias']
    p_model_model_decoder_layers_18_fc2_weight = ph['p_model_model_decoder_layers_18_fc2_weight']
    p_model_model_decoder_layers_18_fc2_bias = ph['p_model_model_decoder_layers_18_fc2_bias']
    p_model_model_decoder_layers_19_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_19_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_19_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_19_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_19_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_19_self_attn_q_proj_weight']
    p_model_model_decoder_layers_19_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_19_self_attn_q_proj_bias']
    p_model_model_decoder_layers_19_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_19_self_attn_k_proj_weight']
    p_model_model_decoder_layers_19_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_19_self_attn_k_proj_bias']
    p_model_model_decoder_layers_19_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_19_self_attn_v_proj_weight']
    p_model_model_decoder_layers_19_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_19_self_attn_v_proj_bias']
    p_model_model_decoder_layers_19_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_19_self_attn_out_proj_weight']
    p_model_model_decoder_layers_19_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_19_self_attn_out_proj_bias']
    p_model_model_decoder_layers_19_final_layer_norm_weight = ph['p_model_model_decoder_layers_19_final_layer_norm_weight']
    p_model_model_decoder_layers_19_final_layer_norm_bias = ph['p_model_model_decoder_layers_19_final_layer_norm_bias']
    p_model_model_decoder_layers_19_fc1_weight = ph['p_model_model_decoder_layers_19_fc1_weight']
    p_model_model_decoder_layers_19_fc1_bias = ph['p_model_model_decoder_layers_19_fc1_bias']
    p_model_model_decoder_layers_19_fc2_weight = ph['p_model_model_decoder_layers_19_fc2_weight']
    p_model_model_decoder_layers_19_fc2_bias = ph['p_model_model_decoder_layers_19_fc2_bias']
    p_model_model_decoder_layers_20_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_20_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_20_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_20_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_20_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_20_self_attn_q_proj_weight']
    p_model_model_decoder_layers_20_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_20_self_attn_q_proj_bias']
    p_model_model_decoder_layers_20_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_20_self_attn_k_proj_weight']
    p_model_model_decoder_layers_20_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_20_self_attn_k_proj_bias']
    p_model_model_decoder_layers_20_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_20_self_attn_v_proj_weight']
    p_model_model_decoder_layers_20_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_20_self_attn_v_proj_bias']
    p_model_model_decoder_layers_20_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_20_self_attn_out_proj_weight']
    p_model_model_decoder_layers_20_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_20_self_attn_out_proj_bias']
    p_model_model_decoder_layers_20_final_layer_norm_weight = ph['p_model_model_decoder_layers_20_final_layer_norm_weight']
    p_model_model_decoder_layers_20_final_layer_norm_bias = ph['p_model_model_decoder_layers_20_final_layer_norm_bias']
    p_model_model_decoder_layers_20_fc1_weight = ph['p_model_model_decoder_layers_20_fc1_weight']
    p_model_model_decoder_layers_20_fc1_bias = ph['p_model_model_decoder_layers_20_fc1_bias']
    p_model_model_decoder_layers_20_fc2_weight = ph['p_model_model_decoder_layers_20_fc2_weight']
    p_model_model_decoder_layers_20_fc2_bias = ph['p_model_model_decoder_layers_20_fc2_bias']
    p_model_model_decoder_layers_21_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_21_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_21_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_21_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_21_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_21_self_attn_q_proj_weight']
    p_model_model_decoder_layers_21_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_21_self_attn_q_proj_bias']
    p_model_model_decoder_layers_21_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_21_self_attn_k_proj_weight']
    p_model_model_decoder_layers_21_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_21_self_attn_k_proj_bias']
    p_model_model_decoder_layers_21_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_21_self_attn_v_proj_weight']
    p_model_model_decoder_layers_21_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_21_self_attn_v_proj_bias']
    p_model_model_decoder_layers_21_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_21_self_attn_out_proj_weight']
    p_model_model_decoder_layers_21_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_21_self_attn_out_proj_bias']
    p_model_model_decoder_layers_21_final_layer_norm_weight = ph['p_model_model_decoder_layers_21_final_layer_norm_weight']
    p_model_model_decoder_layers_21_final_layer_norm_bias = ph['p_model_model_decoder_layers_21_final_layer_norm_bias']
    p_model_model_decoder_layers_21_fc1_weight = ph['p_model_model_decoder_layers_21_fc1_weight']
    p_model_model_decoder_layers_21_fc1_bias = ph['p_model_model_decoder_layers_21_fc1_bias']
    p_model_model_decoder_layers_21_fc2_weight = ph['p_model_model_decoder_layers_21_fc2_weight']
    p_model_model_decoder_layers_21_fc2_bias = ph['p_model_model_decoder_layers_21_fc2_bias']
    p_model_model_decoder_layers_22_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_22_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_22_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_22_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_22_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_22_self_attn_q_proj_weight']
    p_model_model_decoder_layers_22_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_22_self_attn_q_proj_bias']
    p_model_model_decoder_layers_22_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_22_self_attn_k_proj_weight']
    p_model_model_decoder_layers_22_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_22_self_attn_k_proj_bias']
    p_model_model_decoder_layers_22_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_22_self_attn_v_proj_weight']
    p_model_model_decoder_layers_22_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_22_self_attn_v_proj_bias']
    p_model_model_decoder_layers_22_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_22_self_attn_out_proj_weight']
    p_model_model_decoder_layers_22_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_22_self_attn_out_proj_bias']
    p_model_model_decoder_layers_22_final_layer_norm_weight = ph['p_model_model_decoder_layers_22_final_layer_norm_weight']
    p_model_model_decoder_layers_22_final_layer_norm_bias = ph['p_model_model_decoder_layers_22_final_layer_norm_bias']
    p_model_model_decoder_layers_22_fc1_weight = ph['p_model_model_decoder_layers_22_fc1_weight']
    p_model_model_decoder_layers_22_fc1_bias = ph['p_model_model_decoder_layers_22_fc1_bias']
    p_model_model_decoder_layers_22_fc2_weight = ph['p_model_model_decoder_layers_22_fc2_weight']
    p_model_model_decoder_layers_22_fc2_bias = ph['p_model_model_decoder_layers_22_fc2_bias']
    p_model_model_decoder_layers_23_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_23_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_23_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_23_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_23_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_23_self_attn_q_proj_weight']
    p_model_model_decoder_layers_23_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_23_self_attn_q_proj_bias']
    p_model_model_decoder_layers_23_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_23_self_attn_k_proj_weight']
    p_model_model_decoder_layers_23_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_23_self_attn_k_proj_bias']
    p_model_model_decoder_layers_23_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_23_self_attn_v_proj_weight']
    p_model_model_decoder_layers_23_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_23_self_attn_v_proj_bias']
    p_model_model_decoder_layers_23_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_23_self_attn_out_proj_weight']
    p_model_model_decoder_layers_23_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_23_self_attn_out_proj_bias']
    p_model_model_decoder_layers_23_final_layer_norm_weight = ph['p_model_model_decoder_layers_23_final_layer_norm_weight']
    p_model_model_decoder_layers_23_final_layer_norm_bias = ph['p_model_model_decoder_layers_23_final_layer_norm_bias']
    p_model_model_decoder_layers_23_fc1_weight = ph['p_model_model_decoder_layers_23_fc1_weight']
    p_model_model_decoder_layers_23_fc1_bias = ph['p_model_model_decoder_layers_23_fc1_bias']
    p_model_model_decoder_layers_23_fc2_weight = ph['p_model_model_decoder_layers_23_fc2_weight']
    p_model_model_decoder_layers_23_fc2_bias = ph['p_model_model_decoder_layers_23_fc2_bias']
    p_model_model_decoder_final_layer_norm_weight = ph['p_model_model_decoder_final_layer_norm_weight']
    p_model_model_decoder_final_layer_norm_bias = ph['p_model_model_decoder_final_layer_norm_bias']
    p_model_lm_head_weight = ph['p_model_lm_head_weight']
    x = ph['x']
    view = torch.ops.aten.view.default(x, [-1, 2047])
    embedding = torch.ops.aten.embedding.default(p_model_lm_head_weight, view, 1)
    arange = torch.ops.aten.arange.start(0, 2047, device=device(type='cuda', index=0), pin_memory=False)
    ones = torch.ops.aten.ones.default([1, 2047], device=device(type='cuda', index=0), pin_memory=False)
    full = torch.ops.aten.full.default([2047, 2047], -3.4028234663852886e+38, dtype=torch.float32, device=device(type='cuda', index=0), pin_memory=False)
    triu = torch.ops.aten.triu.default(full, 1)
    arange_1 = torch.ops.aten.arange.default(2047, device=device(type='cuda', index=0), pin_memory=False)
    reshape = torch.ops.aten.reshape.default(arange, [-1, 1])
    gt = torch.ops.aten.gt.Tensor(arange_1, reshape)
    mul_ = torch.ops.aten.mul_.Tensor(triu, gt)
    unsqueeze = torch.ops.aten.unsqueeze.default(mul_, 0)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, 1)
    slice_1 = torch.ops.aten.slice.Tensor(unsqueeze_1, 2, 0, 9223372036854775807)
    slice_2 = torch.ops.aten.slice.Tensor(slice_1, 3, 0, 9223372036854775807)
    expand = torch.ops.aten.expand.default(slice_2, [1, 1, -1, -1])
    clone = torch.ops.aten.clone.default(expand)
    slice_3 = torch.ops.aten.slice.Tensor(clone, 0, 0, 9223372036854775807)
    slice_4 = torch.ops.aten.slice.Tensor(slice_3, 1, 0, 9223372036854775807)
    slice_5 = torch.ops.aten.slice.Tensor(slice_4, 2, 0, 9223372036854775807)
    slice_6 = torch.ops.aten.slice.Tensor(ones, 0, 0, 9223372036854775807)
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(slice_6, 1)
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(unsqueeze_2, 2)
    slice_7 = torch.ops.aten.slice.Tensor(unsqueeze_3, 3, 0, 9223372036854775807)
    to = torch.ops.aten.to.dtype_layout(slice_7, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    add = torch.ops.aten.add.Tensor(slice_5, to)
    eq = torch.ops.aten.eq.Scalar(add, 0)
    slice_8 = torch.ops.aten.slice.Tensor(clone, 0, 0, 9223372036854775807)
    slice_9 = torch.ops.aten.slice.Tensor(slice_8, 1, 0, 9223372036854775807)
    slice_10 = torch.ops.aten.slice.Tensor(slice_9, 2, 0, 9223372036854775807)
    masked_fill = torch.ops.aten.masked_fill.Scalar(slice_10, eq, -3.4028234663852886e+38)
    slice_11 = torch.ops.aten.slice.Tensor(clone, 0, 0, 9223372036854775807)
    slice_12 = torch.ops.aten.slice.Tensor(slice_11, 1, 0, 9223372036854775807)
    slice_13 = torch.ops.aten.slice.Tensor(slice_12, 2, 0, 9223372036854775807)
    copy_ = torch.ops.aten.copy_.default(slice_13, masked_fill)
    eq_1 = torch.ops.aten.eq.Scalar(clone, -3.4028234663852886e+38)
    all_1 = torch.ops.aten.all.dim(eq_1, -1, True)
    bitwise_not = torch.ops.aten.bitwise_not.default(all_1)
    mul = torch.ops.aten.mul.Tensor(clone, bitwise_not)
    cumsum = torch.ops.aten.cumsum.default(ones, 1)
    mul_1 = torch.ops.aten.mul.Tensor(cumsum, ones)
    sub = torch.ops.aten.sub.Tensor(mul_1, 1)
    to_1 = torch.ops.aten.to.dtype(sub, torch.int64)
    slice_14 = torch.ops.aten.slice.Tensor(to_1, 0, 0, 9223372036854775807)
    slice_15 = torch.ops.aten.slice.Tensor(slice_14, 1, 0, 9223372036854775807)
    add_1 = torch.ops.aten.add.Tensor(slice_15, 2)
    embedding_1 = torch.ops.aten.embedding.default(p_model_model_decoder_embed_positions_weight, add_1)
    to_2 = torch.ops.aten.to.dtype_layout(embedding_1, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    add_2 = torch.ops.aten.add.Tensor(embedding, to_2)
    layer_norm = torch.ops.aten.layer_norm.default(add_2, [2048], p_model_model_decoder_layers_0_self_attn_layer_norm_weight, p_model_model_decoder_layers_0_self_attn_layer_norm_bias)
    linear = torch.ops.aten.linear.default(layer_norm, p_model_model_decoder_layers_0_self_attn_q_proj_weight, p_model_model_decoder_layers_0_self_attn_q_proj_bias)
    mul_2 = torch.ops.aten.mul.Tensor(linear, 0.125)
    view_1 = torch.ops.aten.view.default(mul_2, [1, -1, 32, 64])
    transpose = torch.ops.aten.transpose.int(view_1, 1, 2)
    linear_1 = torch.ops.aten.linear.default(layer_norm, p_model_model_decoder_layers_0_self_attn_k_proj_weight, p_model_model_decoder_layers_0_self_attn_k_proj_bias)
    linear_2 = torch.ops.aten.linear.default(layer_norm, p_model_model_decoder_layers_0_self_attn_v_proj_weight, p_model_model_decoder_layers_0_self_attn_v_proj_bias)
    view_2 = torch.ops.aten.view.default(linear_1, [1, -1, 32, 64])
    transpose_1 = torch.ops.aten.transpose.int(view_2, 1, 2)
    view_3 = torch.ops.aten.view.default(linear_2, [1, -1, 32, 64])
    transpose_2 = torch.ops.aten.transpose.int(view_3, 1, 2)
    slice_16 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_17 = torch.ops.aten.slice.Tensor(slice_16, 1, 0, 9223372036854775807)
    slice_18 = torch.ops.aten.slice.Tensor(slice_17, 2, 0, 9223372036854775807)
    contiguous = torch.ops.aten.contiguous.default(transpose)
    contiguous_1 = torch.ops.aten.contiguous.default(transpose_1)
    contiguous_2 = torch.ops.aten.contiguous.default(transpose_2)
    scaled_dot_product_attention = torch.ops.aten.scaled_dot_product_attention.default(contiguous, contiguous_1, contiguous_2, slice_18, scale=1.0)
    transpose_3 = torch.ops.aten.transpose.int(scaled_dot_product_attention, 1, 2)
    reshape_1 = torch.ops.aten.reshape.default(transpose_3, [1, 2047, -1])
    linear_3 = torch.ops.aten.linear.default(reshape_1, p_model_model_decoder_layers_0_self_attn_out_proj_weight, p_model_model_decoder_layers_0_self_attn_out_proj_bias)
    dropout = torch.ops.aten.dropout.default(linear_3, 0.1, False)
    add_3 = torch.ops.aten.add.Tensor(add_2, dropout)
    reshape_2 = torch.ops.aten.reshape.default(add_3, [-1, 2048])
    layer_norm_1 = torch.ops.aten.layer_norm.default(reshape_2, [2048], p_model_model_decoder_layers_0_final_layer_norm_weight, p_model_model_decoder_layers_0_final_layer_norm_bias)
    linear_4 = torch.ops.aten.linear.default(layer_norm_1, p_model_model_decoder_layers_0_fc1_weight, p_model_model_decoder_layers_0_fc1_bias)
    relu = torch.ops.aten.relu.default(linear_4)
    linear_5 = torch.ops.aten.linear.default(relu, p_model_model_decoder_layers_0_fc2_weight, p_model_model_decoder_layers_0_fc2_bias)
    dropout_1 = torch.ops.aten.dropout.default(linear_5, 0.1, False)
    add_4 = torch.ops.aten.add.Tensor(reshape_2, dropout_1)
    view_4 = torch.ops.aten.view.default(add_4, [1, 2047, 2048])
    layer_norm_2 = torch.ops.aten.layer_norm.default(view_4, [2048], p_model_model_decoder_layers_1_self_attn_layer_norm_weight, p_model_model_decoder_layers_1_self_attn_layer_norm_bias)
    linear_6 = torch.ops.aten.linear.default(layer_norm_2, p_model_model_decoder_layers_1_self_attn_q_proj_weight, p_model_model_decoder_layers_1_self_attn_q_proj_bias)
    mul_3 = torch.ops.aten.mul.Tensor(linear_6, 0.125)
    view_5 = torch.ops.aten.view.default(mul_3, [1, -1, 32, 64])
    transpose_4 = torch.ops.aten.transpose.int(view_5, 1, 2)
    linear_7 = torch.ops.aten.linear.default(layer_norm_2, p_model_model_decoder_layers_1_self_attn_k_proj_weight, p_model_model_decoder_layers_1_self_attn_k_proj_bias)
    linear_8 = torch.ops.aten.linear.default(layer_norm_2, p_model_model_decoder_layers_1_self_attn_v_proj_weight, p_model_model_decoder_layers_1_self_attn_v_proj_bias)
    view_6 = torch.ops.aten.view.default(linear_7, [1, -1, 32, 64])
    transpose_5 = torch.ops.aten.transpose.int(view_6, 1, 2)
    view_7 = torch.ops.aten.view.default(linear_8, [1, -1, 32, 64])
    transpose_6 = torch.ops.aten.transpose.int(view_7, 1, 2)
    slice_19 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_20 = torch.ops.aten.slice.Tensor(slice_19, 1, 0, 9223372036854775807)
    slice_21 = torch.ops.aten.slice.Tensor(slice_20, 2, 0, 9223372036854775807)
    contiguous_3 = torch.ops.aten.contiguous.default(transpose_4)
    contiguous_4 = torch.ops.aten.contiguous.default(transpose_5)
    contiguous_5 = torch.ops.aten.contiguous.default(transpose_6)
    scaled_dot_product_attention_1 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_3, contiguous_4, contiguous_5, slice_21, scale=1.0)
    transpose_7 = torch.ops.aten.transpose.int(scaled_dot_product_attention_1, 1, 2)
    reshape_3 = torch.ops.aten.reshape.default(transpose_7, [1, 2047, -1])
    linear_9 = torch.ops.aten.linear.default(reshape_3, p_model_model_decoder_layers_1_self_attn_out_proj_weight, p_model_model_decoder_layers_1_self_attn_out_proj_bias)
    dropout_2 = torch.ops.aten.dropout.default(linear_9, 0.1, False)
    add_5 = torch.ops.aten.add.Tensor(view_4, dropout_2)
    reshape_4 = torch.ops.aten.reshape.default(add_5, [-1, 2048])
    layer_norm_3 = torch.ops.aten.layer_norm.default(reshape_4, [2048], p_model_model_decoder_layers_1_final_layer_norm_weight, p_model_model_decoder_layers_1_final_layer_norm_bias)
    linear_10 = torch.ops.aten.linear.default(layer_norm_3, p_model_model_decoder_layers_1_fc1_weight, p_model_model_decoder_layers_1_fc1_bias)
    relu_1 = torch.ops.aten.relu.default(linear_10)
    linear_11 = torch.ops.aten.linear.default(relu_1, p_model_model_decoder_layers_1_fc2_weight, p_model_model_decoder_layers_1_fc2_bias)
    dropout_3 = torch.ops.aten.dropout.default(linear_11, 0.1, False)
    add_6 = torch.ops.aten.add.Tensor(reshape_4, dropout_3)
    view_8 = torch.ops.aten.view.default(add_6, [1, 2047, 2048])
    layer_norm_4 = torch.ops.aten.layer_norm.default(view_8, [2048], p_model_model_decoder_layers_2_self_attn_layer_norm_weight, p_model_model_decoder_layers_2_self_attn_layer_norm_bias)
    linear_12 = torch.ops.aten.linear.default(layer_norm_4, p_model_model_decoder_layers_2_self_attn_q_proj_weight, p_model_model_decoder_layers_2_self_attn_q_proj_bias)
    mul_4 = torch.ops.aten.mul.Tensor(linear_12, 0.125)
    view_9 = torch.ops.aten.view.default(mul_4, [1, -1, 32, 64])
    transpose_8 = torch.ops.aten.transpose.int(view_9, 1, 2)
    linear_13 = torch.ops.aten.linear.default(layer_norm_4, p_model_model_decoder_layers_2_self_attn_k_proj_weight, p_model_model_decoder_layers_2_self_attn_k_proj_bias)
    linear_14 = torch.ops.aten.linear.default(layer_norm_4, p_model_model_decoder_layers_2_self_attn_v_proj_weight, p_model_model_decoder_layers_2_self_attn_v_proj_bias)
    view_10 = torch.ops.aten.view.default(linear_13, [1, -1, 32, 64])
    transpose_9 = torch.ops.aten.transpose.int(view_10, 1, 2)
    view_11 = torch.ops.aten.view.default(linear_14, [1, -1, 32, 64])
    transpose_10 = torch.ops.aten.transpose.int(view_11, 1, 2)
    slice_22 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_23 = torch.ops.aten.slice.Tensor(slice_22, 1, 0, 9223372036854775807)
    slice_24 = torch.ops.aten.slice.Tensor(slice_23, 2, 0, 9223372036854775807)
    contiguous_6 = torch.ops.aten.contiguous.default(transpose_8)
    contiguous_7 = torch.ops.aten.contiguous.default(transpose_9)
    contiguous_8 = torch.ops.aten.contiguous.default(transpose_10)
    scaled_dot_product_attention_2 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_6, contiguous_7, contiguous_8, slice_24, scale=1.0)
    transpose_11 = torch.ops.aten.transpose.int(scaled_dot_product_attention_2, 1, 2)
    reshape_5 = torch.ops.aten.reshape.default(transpose_11, [1, 2047, -1])
    linear_15 = torch.ops.aten.linear.default(reshape_5, p_model_model_decoder_layers_2_self_attn_out_proj_weight, p_model_model_decoder_layers_2_self_attn_out_proj_bias)
    dropout_4 = torch.ops.aten.dropout.default(linear_15, 0.1, False)
    add_7 = torch.ops.aten.add.Tensor(view_8, dropout_4)
    reshape_6 = torch.ops.aten.reshape.default(add_7, [-1, 2048])
    layer_norm_5 = torch.ops.aten.layer_norm.default(reshape_6, [2048], p_model_model_decoder_layers_2_final_layer_norm_weight, p_model_model_decoder_layers_2_final_layer_norm_bias)
    linear_16 = torch.ops.aten.linear.default(layer_norm_5, p_model_model_decoder_layers_2_fc1_weight, p_model_model_decoder_layers_2_fc1_bias)
    relu_2 = torch.ops.aten.relu.default(linear_16)
    linear_17 = torch.ops.aten.linear.default(relu_2, p_model_model_decoder_layers_2_fc2_weight, p_model_model_decoder_layers_2_fc2_bias)
    dropout_5 = torch.ops.aten.dropout.default(linear_17, 0.1, False)
    add_8 = torch.ops.aten.add.Tensor(reshape_6, dropout_5)
    view_12 = torch.ops.aten.view.default(add_8, [1, 2047, 2048])
    layer_norm_6 = torch.ops.aten.layer_norm.default(view_12, [2048], p_model_model_decoder_layers_3_self_attn_layer_norm_weight, p_model_model_decoder_layers_3_self_attn_layer_norm_bias)
    linear_18 = torch.ops.aten.linear.default(layer_norm_6, p_model_model_decoder_layers_3_self_attn_q_proj_weight, p_model_model_decoder_layers_3_self_attn_q_proj_bias)
    mul_5 = torch.ops.aten.mul.Tensor(linear_18, 0.125)
    view_13 = torch.ops.aten.view.default(mul_5, [1, -1, 32, 64])
    transpose_12 = torch.ops.aten.transpose.int(view_13, 1, 2)
    linear_19 = torch.ops.aten.linear.default(layer_norm_6, p_model_model_decoder_layers_3_self_attn_k_proj_weight, p_model_model_decoder_layers_3_self_attn_k_proj_bias)
    linear_20 = torch.ops.aten.linear.default(layer_norm_6, p_model_model_decoder_layers_3_self_attn_v_proj_weight, p_model_model_decoder_layers_3_self_attn_v_proj_bias)
    view_14 = torch.ops.aten.view.default(linear_19, [1, -1, 32, 64])
    transpose_13 = torch.ops.aten.transpose.int(view_14, 1, 2)
    view_15 = torch.ops.aten.view.default(linear_20, [1, -1, 32, 64])
    transpose_14 = torch.ops.aten.transpose.int(view_15, 1, 2)
    slice_25 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_26 = torch.ops.aten.slice.Tensor(slice_25, 1, 0, 9223372036854775807)
    slice_27 = torch.ops.aten.slice.Tensor(slice_26, 2, 0, 9223372036854775807)
    contiguous_9 = torch.ops.aten.contiguous.default(transpose_12)
    contiguous_10 = torch.ops.aten.contiguous.default(transpose_13)
    contiguous_11 = torch.ops.aten.contiguous.default(transpose_14)
    scaled_dot_product_attention_3 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_9, contiguous_10, contiguous_11, slice_27, scale=1.0)
    transpose_15 = torch.ops.aten.transpose.int(scaled_dot_product_attention_3, 1, 2)
    reshape_7 = torch.ops.aten.reshape.default(transpose_15, [1, 2047, -1])
    linear_21 = torch.ops.aten.linear.default(reshape_7, p_model_model_decoder_layers_3_self_attn_out_proj_weight, p_model_model_decoder_layers_3_self_attn_out_proj_bias)
    dropout_6 = torch.ops.aten.dropout.default(linear_21, 0.1, False)
    add_9 = torch.ops.aten.add.Tensor(view_12, dropout_6)
    reshape_8 = torch.ops.aten.reshape.default(add_9, [-1, 2048])
    layer_norm_7 = torch.ops.aten.layer_norm.default(reshape_8, [2048], p_model_model_decoder_layers_3_final_layer_norm_weight, p_model_model_decoder_layers_3_final_layer_norm_bias)
    linear_22 = torch.ops.aten.linear.default(layer_norm_7, p_model_model_decoder_layers_3_fc1_weight, p_model_model_decoder_layers_3_fc1_bias)
    relu_3 = torch.ops.aten.relu.default(linear_22)
    linear_23 = torch.ops.aten.linear.default(relu_3, p_model_model_decoder_layers_3_fc2_weight, p_model_model_decoder_layers_3_fc2_bias)
    dropout_7 = torch.ops.aten.dropout.default(linear_23, 0.1, False)
    add_10 = torch.ops.aten.add.Tensor(reshape_8, dropout_7)
    view_16 = torch.ops.aten.view.default(add_10, [1, 2047, 2048])
    layer_norm_8 = torch.ops.aten.layer_norm.default(view_16, [2048], p_model_model_decoder_layers_4_self_attn_layer_norm_weight, p_model_model_decoder_layers_4_self_attn_layer_norm_bias)
    linear_24 = torch.ops.aten.linear.default(layer_norm_8, p_model_model_decoder_layers_4_self_attn_q_proj_weight, p_model_model_decoder_layers_4_self_attn_q_proj_bias)
    mul_6 = torch.ops.aten.mul.Tensor(linear_24, 0.125)
    view_17 = torch.ops.aten.view.default(mul_6, [1, -1, 32, 64])
    transpose_16 = torch.ops.aten.transpose.int(view_17, 1, 2)
    linear_25 = torch.ops.aten.linear.default(layer_norm_8, p_model_model_decoder_layers_4_self_attn_k_proj_weight, p_model_model_decoder_layers_4_self_attn_k_proj_bias)
    linear_26 = torch.ops.aten.linear.default(layer_norm_8, p_model_model_decoder_layers_4_self_attn_v_proj_weight, p_model_model_decoder_layers_4_self_attn_v_proj_bias)
    view_18 = torch.ops.aten.view.default(linear_25, [1, -1, 32, 64])
    transpose_17 = torch.ops.aten.transpose.int(view_18, 1, 2)
    view_19 = torch.ops.aten.view.default(linear_26, [1, -1, 32, 64])
    transpose_18 = torch.ops.aten.transpose.int(view_19, 1, 2)
    slice_28 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_29 = torch.ops.aten.slice.Tensor(slice_28, 1, 0, 9223372036854775807)
    slice_30 = torch.ops.aten.slice.Tensor(slice_29, 2, 0, 9223372036854775807)
    contiguous_12 = torch.ops.aten.contiguous.default(transpose_16)
    contiguous_13 = torch.ops.aten.contiguous.default(transpose_17)
    contiguous_14 = torch.ops.aten.contiguous.default(transpose_18)
    scaled_dot_product_attention_4 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_12, contiguous_13, contiguous_14, slice_30, scale=1.0)
    transpose_19 = torch.ops.aten.transpose.int(scaled_dot_product_attention_4, 1, 2)
    reshape_9 = torch.ops.aten.reshape.default(transpose_19, [1, 2047, -1])
    linear_27 = torch.ops.aten.linear.default(reshape_9, p_model_model_decoder_layers_4_self_attn_out_proj_weight, p_model_model_decoder_layers_4_self_attn_out_proj_bias)
    dropout_8 = torch.ops.aten.dropout.default(linear_27, 0.1, False)
    add_11 = torch.ops.aten.add.Tensor(view_16, dropout_8)
    reshape_10 = torch.ops.aten.reshape.default(add_11, [-1, 2048])
    layer_norm_9 = torch.ops.aten.layer_norm.default(reshape_10, [2048], p_model_model_decoder_layers_4_final_layer_norm_weight, p_model_model_decoder_layers_4_final_layer_norm_bias)
    linear_28 = torch.ops.aten.linear.default(layer_norm_9, p_model_model_decoder_layers_4_fc1_weight, p_model_model_decoder_layers_4_fc1_bias)
    relu_4 = torch.ops.aten.relu.default(linear_28)
    linear_29 = torch.ops.aten.linear.default(relu_4, p_model_model_decoder_layers_4_fc2_weight, p_model_model_decoder_layers_4_fc2_bias)
    dropout_9 = torch.ops.aten.dropout.default(linear_29, 0.1, False)
    add_12 = torch.ops.aten.add.Tensor(reshape_10, dropout_9)
    view_20 = torch.ops.aten.view.default(add_12, [1, 2047, 2048])
    layer_norm_10 = torch.ops.aten.layer_norm.default(view_20, [2048], p_model_model_decoder_layers_5_self_attn_layer_norm_weight, p_model_model_decoder_layers_5_self_attn_layer_norm_bias)
    linear_30 = torch.ops.aten.linear.default(layer_norm_10, p_model_model_decoder_layers_5_self_attn_q_proj_weight, p_model_model_decoder_layers_5_self_attn_q_proj_bias)
    mul_7 = torch.ops.aten.mul.Tensor(linear_30, 0.125)
    view_21 = torch.ops.aten.view.default(mul_7, [1, -1, 32, 64])
    transpose_20 = torch.ops.aten.transpose.int(view_21, 1, 2)
    linear_31 = torch.ops.aten.linear.default(layer_norm_10, p_model_model_decoder_layers_5_self_attn_k_proj_weight, p_model_model_decoder_layers_5_self_attn_k_proj_bias)
    linear_32 = torch.ops.aten.linear.default(layer_norm_10, p_model_model_decoder_layers_5_self_attn_v_proj_weight, p_model_model_decoder_layers_5_self_attn_v_proj_bias)
    view_22 = torch.ops.aten.view.default(linear_31, [1, -1, 32, 64])
    transpose_21 = torch.ops.aten.transpose.int(view_22, 1, 2)
    view_23 = torch.ops.aten.view.default(linear_32, [1, -1, 32, 64])
    transpose_22 = torch.ops.aten.transpose.int(view_23, 1, 2)
    slice_31 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_32 = torch.ops.aten.slice.Tensor(slice_31, 1, 0, 9223372036854775807)
    slice_33 = torch.ops.aten.slice.Tensor(slice_32, 2, 0, 9223372036854775807)
    contiguous_15 = torch.ops.aten.contiguous.default(transpose_20)
    contiguous_16 = torch.ops.aten.contiguous.default(transpose_21)
    contiguous_17 = torch.ops.aten.contiguous.default(transpose_22)
    scaled_dot_product_attention_5 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_15, contiguous_16, contiguous_17, slice_33, scale=1.0)
    transpose_23 = torch.ops.aten.transpose.int(scaled_dot_product_attention_5, 1, 2)
    reshape_11 = torch.ops.aten.reshape.default(transpose_23, [1, 2047, -1])
    linear_33 = torch.ops.aten.linear.default(reshape_11, p_model_model_decoder_layers_5_self_attn_out_proj_weight, p_model_model_decoder_layers_5_self_attn_out_proj_bias)
    dropout_10 = torch.ops.aten.dropout.default(linear_33, 0.1, False)
    add_13 = torch.ops.aten.add.Tensor(view_20, dropout_10)
    reshape_12 = torch.ops.aten.reshape.default(add_13, [-1, 2048])
    layer_norm_11 = torch.ops.aten.layer_norm.default(reshape_12, [2048], p_model_model_decoder_layers_5_final_layer_norm_weight, p_model_model_decoder_layers_5_final_layer_norm_bias)
    linear_34 = torch.ops.aten.linear.default(layer_norm_11, p_model_model_decoder_layers_5_fc1_weight, p_model_model_decoder_layers_5_fc1_bias)
    relu_5 = torch.ops.aten.relu.default(linear_34)
    linear_35 = torch.ops.aten.linear.default(relu_5, p_model_model_decoder_layers_5_fc2_weight, p_model_model_decoder_layers_5_fc2_bias)
    dropout_11 = torch.ops.aten.dropout.default(linear_35, 0.1, False)
    add_14 = torch.ops.aten.add.Tensor(reshape_12, dropout_11)
    view_24 = torch.ops.aten.view.default(add_14, [1, 2047, 2048])
    layer_norm_12 = torch.ops.aten.layer_norm.default(view_24, [2048], p_model_model_decoder_layers_6_self_attn_layer_norm_weight, p_model_model_decoder_layers_6_self_attn_layer_norm_bias)
    linear_36 = torch.ops.aten.linear.default(layer_norm_12, p_model_model_decoder_layers_6_self_attn_q_proj_weight, p_model_model_decoder_layers_6_self_attn_q_proj_bias)
    mul_8 = torch.ops.aten.mul.Tensor(linear_36, 0.125)
    view_25 = torch.ops.aten.view.default(mul_8, [1, -1, 32, 64])
    transpose_24 = torch.ops.aten.transpose.int(view_25, 1, 2)
    linear_37 = torch.ops.aten.linear.default(layer_norm_12, p_model_model_decoder_layers_6_self_attn_k_proj_weight, p_model_model_decoder_layers_6_self_attn_k_proj_bias)
    linear_38 = torch.ops.aten.linear.default(layer_norm_12, p_model_model_decoder_layers_6_self_attn_v_proj_weight, p_model_model_decoder_layers_6_self_attn_v_proj_bias)
    view_26 = torch.ops.aten.view.default(linear_37, [1, -1, 32, 64])
    transpose_25 = torch.ops.aten.transpose.int(view_26, 1, 2)
    view_27 = torch.ops.aten.view.default(linear_38, [1, -1, 32, 64])
    transpose_26 = torch.ops.aten.transpose.int(view_27, 1, 2)
    slice_34 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_35 = torch.ops.aten.slice.Tensor(slice_34, 1, 0, 9223372036854775807)
    slice_36 = torch.ops.aten.slice.Tensor(slice_35, 2, 0, 9223372036854775807)
    contiguous_18 = torch.ops.aten.contiguous.default(transpose_24)
    contiguous_19 = torch.ops.aten.contiguous.default(transpose_25)
    contiguous_20 = torch.ops.aten.contiguous.default(transpose_26)
    scaled_dot_product_attention_6 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_18, contiguous_19, contiguous_20, slice_36, scale=1.0)
    transpose_27 = torch.ops.aten.transpose.int(scaled_dot_product_attention_6, 1, 2)
    reshape_13 = torch.ops.aten.reshape.default(transpose_27, [1, 2047, -1])
    linear_39 = torch.ops.aten.linear.default(reshape_13, p_model_model_decoder_layers_6_self_attn_out_proj_weight, p_model_model_decoder_layers_6_self_attn_out_proj_bias)
    dropout_12 = torch.ops.aten.dropout.default(linear_39, 0.1, False)
    add_15 = torch.ops.aten.add.Tensor(view_24, dropout_12)
    reshape_14 = torch.ops.aten.reshape.default(add_15, [-1, 2048])
    layer_norm_13 = torch.ops.aten.layer_norm.default(reshape_14, [2048], p_model_model_decoder_layers_6_final_layer_norm_weight, p_model_model_decoder_layers_6_final_layer_norm_bias)
    linear_40 = torch.ops.aten.linear.default(layer_norm_13, p_model_model_decoder_layers_6_fc1_weight, p_model_model_decoder_layers_6_fc1_bias)
    relu_6 = torch.ops.aten.relu.default(linear_40)
    linear_41 = torch.ops.aten.linear.default(relu_6, p_model_model_decoder_layers_6_fc2_weight, p_model_model_decoder_layers_6_fc2_bias)
    dropout_13 = torch.ops.aten.dropout.default(linear_41, 0.1, False)
    add_16 = torch.ops.aten.add.Tensor(reshape_14, dropout_13)
    view_28 = torch.ops.aten.view.default(add_16, [1, 2047, 2048])
    layer_norm_14 = torch.ops.aten.layer_norm.default(view_28, [2048], p_model_model_decoder_layers_7_self_attn_layer_norm_weight, p_model_model_decoder_layers_7_self_attn_layer_norm_bias)
    linear_42 = torch.ops.aten.linear.default(layer_norm_14, p_model_model_decoder_layers_7_self_attn_q_proj_weight, p_model_model_decoder_layers_7_self_attn_q_proj_bias)
    mul_9 = torch.ops.aten.mul.Tensor(linear_42, 0.125)
    view_29 = torch.ops.aten.view.default(mul_9, [1, -1, 32, 64])
    transpose_28 = torch.ops.aten.transpose.int(view_29, 1, 2)
    linear_43 = torch.ops.aten.linear.default(layer_norm_14, p_model_model_decoder_layers_7_self_attn_k_proj_weight, p_model_model_decoder_layers_7_self_attn_k_proj_bias)
    linear_44 = torch.ops.aten.linear.default(layer_norm_14, p_model_model_decoder_layers_7_self_attn_v_proj_weight, p_model_model_decoder_layers_7_self_attn_v_proj_bias)
    view_30 = torch.ops.aten.view.default(linear_43, [1, -1, 32, 64])
    transpose_29 = torch.ops.aten.transpose.int(view_30, 1, 2)
    view_31 = torch.ops.aten.view.default(linear_44, [1, -1, 32, 64])
    transpose_30 = torch.ops.aten.transpose.int(view_31, 1, 2)
    slice_37 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_38 = torch.ops.aten.slice.Tensor(slice_37, 1, 0, 9223372036854775807)
    slice_39 = torch.ops.aten.slice.Tensor(slice_38, 2, 0, 9223372036854775807)
    contiguous_21 = torch.ops.aten.contiguous.default(transpose_28)
    contiguous_22 = torch.ops.aten.contiguous.default(transpose_29)
    contiguous_23 = torch.ops.aten.contiguous.default(transpose_30)
    scaled_dot_product_attention_7 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_21, contiguous_22, contiguous_23, slice_39, scale=1.0)
    transpose_31 = torch.ops.aten.transpose.int(scaled_dot_product_attention_7, 1, 2)
    reshape_15 = torch.ops.aten.reshape.default(transpose_31, [1, 2047, -1])
    linear_45 = torch.ops.aten.linear.default(reshape_15, p_model_model_decoder_layers_7_self_attn_out_proj_weight, p_model_model_decoder_layers_7_self_attn_out_proj_bias)
    dropout_14 = torch.ops.aten.dropout.default(linear_45, 0.1, False)
    add_17 = torch.ops.aten.add.Tensor(view_28, dropout_14)
    reshape_16 = torch.ops.aten.reshape.default(add_17, [-1, 2048])
    layer_norm_15 = torch.ops.aten.layer_norm.default(reshape_16, [2048], p_model_model_decoder_layers_7_final_layer_norm_weight, p_model_model_decoder_layers_7_final_layer_norm_bias)
    linear_46 = torch.ops.aten.linear.default(layer_norm_15, p_model_model_decoder_layers_7_fc1_weight, p_model_model_decoder_layers_7_fc1_bias)
    relu_7 = torch.ops.aten.relu.default(linear_46)
    linear_47 = torch.ops.aten.linear.default(relu_7, p_model_model_decoder_layers_7_fc2_weight, p_model_model_decoder_layers_7_fc2_bias)
    dropout_15 = torch.ops.aten.dropout.default(linear_47, 0.1, False)
    add_18 = torch.ops.aten.add.Tensor(reshape_16, dropout_15)
    view_32 = torch.ops.aten.view.default(add_18, [1, 2047, 2048])
    layer_norm_16 = torch.ops.aten.layer_norm.default(view_32, [2048], p_model_model_decoder_layers_8_self_attn_layer_norm_weight, p_model_model_decoder_layers_8_self_attn_layer_norm_bias)
    linear_48 = torch.ops.aten.linear.default(layer_norm_16, p_model_model_decoder_layers_8_self_attn_q_proj_weight, p_model_model_decoder_layers_8_self_attn_q_proj_bias)
    mul_10 = torch.ops.aten.mul.Tensor(linear_48, 0.125)
    view_33 = torch.ops.aten.view.default(mul_10, [1, -1, 32, 64])
    transpose_32 = torch.ops.aten.transpose.int(view_33, 1, 2)
    linear_49 = torch.ops.aten.linear.default(layer_norm_16, p_model_model_decoder_layers_8_self_attn_k_proj_weight, p_model_model_decoder_layers_8_self_attn_k_proj_bias)
    linear_50 = torch.ops.aten.linear.default(layer_norm_16, p_model_model_decoder_layers_8_self_attn_v_proj_weight, p_model_model_decoder_layers_8_self_attn_v_proj_bias)
    view_34 = torch.ops.aten.view.default(linear_49, [1, -1, 32, 64])
    transpose_33 = torch.ops.aten.transpose.int(view_34, 1, 2)
    view_35 = torch.ops.aten.view.default(linear_50, [1, -1, 32, 64])
    transpose_34 = torch.ops.aten.transpose.int(view_35, 1, 2)
    slice_40 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_41 = torch.ops.aten.slice.Tensor(slice_40, 1, 0, 9223372036854775807)
    slice_42 = torch.ops.aten.slice.Tensor(slice_41, 2, 0, 9223372036854775807)
    contiguous_24 = torch.ops.aten.contiguous.default(transpose_32)
    contiguous_25 = torch.ops.aten.contiguous.default(transpose_33)
    contiguous_26 = torch.ops.aten.contiguous.default(transpose_34)
    scaled_dot_product_attention_8 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_24, contiguous_25, contiguous_26, slice_42, scale=1.0)
    transpose_35 = torch.ops.aten.transpose.int(scaled_dot_product_attention_8, 1, 2)
    reshape_17 = torch.ops.aten.reshape.default(transpose_35, [1, 2047, -1])
    linear_51 = torch.ops.aten.linear.default(reshape_17, p_model_model_decoder_layers_8_self_attn_out_proj_weight, p_model_model_decoder_layers_8_self_attn_out_proj_bias)
    dropout_16 = torch.ops.aten.dropout.default(linear_51, 0.1, False)
    add_19 = torch.ops.aten.add.Tensor(view_32, dropout_16)
    reshape_18 = torch.ops.aten.reshape.default(add_19, [-1, 2048])
    layer_norm_17 = torch.ops.aten.layer_norm.default(reshape_18, [2048], p_model_model_decoder_layers_8_final_layer_norm_weight, p_model_model_decoder_layers_8_final_layer_norm_bias)
    linear_52 = torch.ops.aten.linear.default(layer_norm_17, p_model_model_decoder_layers_8_fc1_weight, p_model_model_decoder_layers_8_fc1_bias)
    relu_8 = torch.ops.aten.relu.default(linear_52)
    linear_53 = torch.ops.aten.linear.default(relu_8, p_model_model_decoder_layers_8_fc2_weight, p_model_model_decoder_layers_8_fc2_bias)
    dropout_17 = torch.ops.aten.dropout.default(linear_53, 0.1, False)
    add_20 = torch.ops.aten.add.Tensor(reshape_18, dropout_17)
    view_36 = torch.ops.aten.view.default(add_20, [1, 2047, 2048])
    layer_norm_18 = torch.ops.aten.layer_norm.default(view_36, [2048], p_model_model_decoder_layers_9_self_attn_layer_norm_weight, p_model_model_decoder_layers_9_self_attn_layer_norm_bias)
    linear_54 = torch.ops.aten.linear.default(layer_norm_18, p_model_model_decoder_layers_9_self_attn_q_proj_weight, p_model_model_decoder_layers_9_self_attn_q_proj_bias)
    mul_11 = torch.ops.aten.mul.Tensor(linear_54, 0.125)
    view_37 = torch.ops.aten.view.default(mul_11, [1, -1, 32, 64])
    transpose_36 = torch.ops.aten.transpose.int(view_37, 1, 2)
    linear_55 = torch.ops.aten.linear.default(layer_norm_18, p_model_model_decoder_layers_9_self_attn_k_proj_weight, p_model_model_decoder_layers_9_self_attn_k_proj_bias)
    linear_56 = torch.ops.aten.linear.default(layer_norm_18, p_model_model_decoder_layers_9_self_attn_v_proj_weight, p_model_model_decoder_layers_9_self_attn_v_proj_bias)
    view_38 = torch.ops.aten.view.default(linear_55, [1, -1, 32, 64])
    transpose_37 = torch.ops.aten.transpose.int(view_38, 1, 2)
    view_39 = torch.ops.aten.view.default(linear_56, [1, -1, 32, 64])
    transpose_38 = torch.ops.aten.transpose.int(view_39, 1, 2)
    slice_43 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_44 = torch.ops.aten.slice.Tensor(slice_43, 1, 0, 9223372036854775807)
    slice_45 = torch.ops.aten.slice.Tensor(slice_44, 2, 0, 9223372036854775807)
    contiguous_27 = torch.ops.aten.contiguous.default(transpose_36)
    contiguous_28 = torch.ops.aten.contiguous.default(transpose_37)
    contiguous_29 = torch.ops.aten.contiguous.default(transpose_38)
    scaled_dot_product_attention_9 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_27, contiguous_28, contiguous_29, slice_45, scale=1.0)
    transpose_39 = torch.ops.aten.transpose.int(scaled_dot_product_attention_9, 1, 2)
    reshape_19 = torch.ops.aten.reshape.default(transpose_39, [1, 2047, -1])
    linear_57 = torch.ops.aten.linear.default(reshape_19, p_model_model_decoder_layers_9_self_attn_out_proj_weight, p_model_model_decoder_layers_9_self_attn_out_proj_bias)
    dropout_18 = torch.ops.aten.dropout.default(linear_57, 0.1, False)
    add_21 = torch.ops.aten.add.Tensor(view_36, dropout_18)
    reshape_20 = torch.ops.aten.reshape.default(add_21, [-1, 2048])
    layer_norm_19 = torch.ops.aten.layer_norm.default(reshape_20, [2048], p_model_model_decoder_layers_9_final_layer_norm_weight, p_model_model_decoder_layers_9_final_layer_norm_bias)
    linear_58 = torch.ops.aten.linear.default(layer_norm_19, p_model_model_decoder_layers_9_fc1_weight, p_model_model_decoder_layers_9_fc1_bias)
    relu_9 = torch.ops.aten.relu.default(linear_58)
    linear_59 = torch.ops.aten.linear.default(relu_9, p_model_model_decoder_layers_9_fc2_weight, p_model_model_decoder_layers_9_fc2_bias)
    dropout_19 = torch.ops.aten.dropout.default(linear_59, 0.1, False)
    add_22 = torch.ops.aten.add.Tensor(reshape_20, dropout_19)
    view_40 = torch.ops.aten.view.default(add_22, [1, 2047, 2048])
    layer_norm_20 = torch.ops.aten.layer_norm.default(view_40, [2048], p_model_model_decoder_layers_10_self_attn_layer_norm_weight, p_model_model_decoder_layers_10_self_attn_layer_norm_bias)
    linear_60 = torch.ops.aten.linear.default(layer_norm_20, p_model_model_decoder_layers_10_self_attn_q_proj_weight, p_model_model_decoder_layers_10_self_attn_q_proj_bias)
    mul_12 = torch.ops.aten.mul.Tensor(linear_60, 0.125)
    view_41 = torch.ops.aten.view.default(mul_12, [1, -1, 32, 64])
    transpose_40 = torch.ops.aten.transpose.int(view_41, 1, 2)
    linear_61 = torch.ops.aten.linear.default(layer_norm_20, p_model_model_decoder_layers_10_self_attn_k_proj_weight, p_model_model_decoder_layers_10_self_attn_k_proj_bias)
    linear_62 = torch.ops.aten.linear.default(layer_norm_20, p_model_model_decoder_layers_10_self_attn_v_proj_weight, p_model_model_decoder_layers_10_self_attn_v_proj_bias)
    view_42 = torch.ops.aten.view.default(linear_61, [1, -1, 32, 64])
    transpose_41 = torch.ops.aten.transpose.int(view_42, 1, 2)
    view_43 = torch.ops.aten.view.default(linear_62, [1, -1, 32, 64])
    transpose_42 = torch.ops.aten.transpose.int(view_43, 1, 2)
    slice_46 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_47 = torch.ops.aten.slice.Tensor(slice_46, 1, 0, 9223372036854775807)
    slice_48 = torch.ops.aten.slice.Tensor(slice_47, 2, 0, 9223372036854775807)
    contiguous_30 = torch.ops.aten.contiguous.default(transpose_40)
    contiguous_31 = torch.ops.aten.contiguous.default(transpose_41)
    contiguous_32 = torch.ops.aten.contiguous.default(transpose_42)
    scaled_dot_product_attention_10 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_30, contiguous_31, contiguous_32, slice_48, scale=1.0)
    transpose_43 = torch.ops.aten.transpose.int(scaled_dot_product_attention_10, 1, 2)
    reshape_21 = torch.ops.aten.reshape.default(transpose_43, [1, 2047, -1])
    linear_63 = torch.ops.aten.linear.default(reshape_21, p_model_model_decoder_layers_10_self_attn_out_proj_weight, p_model_model_decoder_layers_10_self_attn_out_proj_bias)
    dropout_20 = torch.ops.aten.dropout.default(linear_63, 0.1, False)
    add_23 = torch.ops.aten.add.Tensor(view_40, dropout_20)
    reshape_22 = torch.ops.aten.reshape.default(add_23, [-1, 2048])
    layer_norm_21 = torch.ops.aten.layer_norm.default(reshape_22, [2048], p_model_model_decoder_layers_10_final_layer_norm_weight, p_model_model_decoder_layers_10_final_layer_norm_bias)
    linear_64 = torch.ops.aten.linear.default(layer_norm_21, p_model_model_decoder_layers_10_fc1_weight, p_model_model_decoder_layers_10_fc1_bias)
    relu_10 = torch.ops.aten.relu.default(linear_64)
    linear_65 = torch.ops.aten.linear.default(relu_10, p_model_model_decoder_layers_10_fc2_weight, p_model_model_decoder_layers_10_fc2_bias)
    dropout_21 = torch.ops.aten.dropout.default(linear_65, 0.1, False)
    add_24 = torch.ops.aten.add.Tensor(reshape_22, dropout_21)
    view_44 = torch.ops.aten.view.default(add_24, [1, 2047, 2048])
    layer_norm_22 = torch.ops.aten.layer_norm.default(view_44, [2048], p_model_model_decoder_layers_11_self_attn_layer_norm_weight, p_model_model_decoder_layers_11_self_attn_layer_norm_bias)
    linear_66 = torch.ops.aten.linear.default(layer_norm_22, p_model_model_decoder_layers_11_self_attn_q_proj_weight, p_model_model_decoder_layers_11_self_attn_q_proj_bias)
    mul_13 = torch.ops.aten.mul.Tensor(linear_66, 0.125)
    view_45 = torch.ops.aten.view.default(mul_13, [1, -1, 32, 64])
    transpose_44 = torch.ops.aten.transpose.int(view_45, 1, 2)
    linear_67 = torch.ops.aten.linear.default(layer_norm_22, p_model_model_decoder_layers_11_self_attn_k_proj_weight, p_model_model_decoder_layers_11_self_attn_k_proj_bias)
    linear_68 = torch.ops.aten.linear.default(layer_norm_22, p_model_model_decoder_layers_11_self_attn_v_proj_weight, p_model_model_decoder_layers_11_self_attn_v_proj_bias)
    view_46 = torch.ops.aten.view.default(linear_67, [1, -1, 32, 64])
    transpose_45 = torch.ops.aten.transpose.int(view_46, 1, 2)
    view_47 = torch.ops.aten.view.default(linear_68, [1, -1, 32, 64])
    transpose_46 = torch.ops.aten.transpose.int(view_47, 1, 2)
    slice_49 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_50 = torch.ops.aten.slice.Tensor(slice_49, 1, 0, 9223372036854775807)
    slice_51 = torch.ops.aten.slice.Tensor(slice_50, 2, 0, 9223372036854775807)
    contiguous_33 = torch.ops.aten.contiguous.default(transpose_44)
    contiguous_34 = torch.ops.aten.contiguous.default(transpose_45)
    contiguous_35 = torch.ops.aten.contiguous.default(transpose_46)
    scaled_dot_product_attention_11 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_33, contiguous_34, contiguous_35, slice_51, scale=1.0)
    transpose_47 = torch.ops.aten.transpose.int(scaled_dot_product_attention_11, 1, 2)
    reshape_23 = torch.ops.aten.reshape.default(transpose_47, [1, 2047, -1])
    linear_69 = torch.ops.aten.linear.default(reshape_23, p_model_model_decoder_layers_11_self_attn_out_proj_weight, p_model_model_decoder_layers_11_self_attn_out_proj_bias)
    dropout_22 = torch.ops.aten.dropout.default(linear_69, 0.1, False)
    add_25 = torch.ops.aten.add.Tensor(view_44, dropout_22)
    reshape_24 = torch.ops.aten.reshape.default(add_25, [-1, 2048])
    layer_norm_23 = torch.ops.aten.layer_norm.default(reshape_24, [2048], p_model_model_decoder_layers_11_final_layer_norm_weight, p_model_model_decoder_layers_11_final_layer_norm_bias)
    linear_70 = torch.ops.aten.linear.default(layer_norm_23, p_model_model_decoder_layers_11_fc1_weight, p_model_model_decoder_layers_11_fc1_bias)
    relu_11 = torch.ops.aten.relu.default(linear_70)
    linear_71 = torch.ops.aten.linear.default(relu_11, p_model_model_decoder_layers_11_fc2_weight, p_model_model_decoder_layers_11_fc2_bias)
    dropout_23 = torch.ops.aten.dropout.default(linear_71, 0.1, False)
    add_26 = torch.ops.aten.add.Tensor(reshape_24, dropout_23)
    view_48 = torch.ops.aten.view.default(add_26, [1, 2047, 2048])
    layer_norm_24 = torch.ops.aten.layer_norm.default(view_48, [2048], p_model_model_decoder_layers_12_self_attn_layer_norm_weight, p_model_model_decoder_layers_12_self_attn_layer_norm_bias)
    linear_72 = torch.ops.aten.linear.default(layer_norm_24, p_model_model_decoder_layers_12_self_attn_q_proj_weight, p_model_model_decoder_layers_12_self_attn_q_proj_bias)
    mul_14 = torch.ops.aten.mul.Tensor(linear_72, 0.125)
    view_49 = torch.ops.aten.view.default(mul_14, [1, -1, 32, 64])
    transpose_48 = torch.ops.aten.transpose.int(view_49, 1, 2)
    linear_73 = torch.ops.aten.linear.default(layer_norm_24, p_model_model_decoder_layers_12_self_attn_k_proj_weight, p_model_model_decoder_layers_12_self_attn_k_proj_bias)
    linear_74 = torch.ops.aten.linear.default(layer_norm_24, p_model_model_decoder_layers_12_self_attn_v_proj_weight, p_model_model_decoder_layers_12_self_attn_v_proj_bias)
    view_50 = torch.ops.aten.view.default(linear_73, [1, -1, 32, 64])
    transpose_49 = torch.ops.aten.transpose.int(view_50, 1, 2)
    view_51 = torch.ops.aten.view.default(linear_74, [1, -1, 32, 64])
    transpose_50 = torch.ops.aten.transpose.int(view_51, 1, 2)
    slice_52 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_53 = torch.ops.aten.slice.Tensor(slice_52, 1, 0, 9223372036854775807)
    slice_54 = torch.ops.aten.slice.Tensor(slice_53, 2, 0, 9223372036854775807)
    contiguous_36 = torch.ops.aten.contiguous.default(transpose_48)
    contiguous_37 = torch.ops.aten.contiguous.default(transpose_49)
    contiguous_38 = torch.ops.aten.contiguous.default(transpose_50)
    scaled_dot_product_attention_12 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_36, contiguous_37, contiguous_38, slice_54, scale=1.0)
    transpose_51 = torch.ops.aten.transpose.int(scaled_dot_product_attention_12, 1, 2)
    reshape_25 = torch.ops.aten.reshape.default(transpose_51, [1, 2047, -1])
    linear_75 = torch.ops.aten.linear.default(reshape_25, p_model_model_decoder_layers_12_self_attn_out_proj_weight, p_model_model_decoder_layers_12_self_attn_out_proj_bias)
    dropout_24 = torch.ops.aten.dropout.default(linear_75, 0.1, False)
    add_27 = torch.ops.aten.add.Tensor(view_48, dropout_24)
    reshape_26 = torch.ops.aten.reshape.default(add_27, [-1, 2048])
    layer_norm_25 = torch.ops.aten.layer_norm.default(reshape_26, [2048], p_model_model_decoder_layers_12_final_layer_norm_weight, p_model_model_decoder_layers_12_final_layer_norm_bias)
    linear_76 = torch.ops.aten.linear.default(layer_norm_25, p_model_model_decoder_layers_12_fc1_weight, p_model_model_decoder_layers_12_fc1_bias)
    relu_12 = torch.ops.aten.relu.default(linear_76)
    linear_77 = torch.ops.aten.linear.default(relu_12, p_model_model_decoder_layers_12_fc2_weight, p_model_model_decoder_layers_12_fc2_bias)
    dropout_25 = torch.ops.aten.dropout.default(linear_77, 0.1, False)
    add_28 = torch.ops.aten.add.Tensor(reshape_26, dropout_25)
    view_52 = torch.ops.aten.view.default(add_28, [1, 2047, 2048])
    layer_norm_26 = torch.ops.aten.layer_norm.default(view_52, [2048], p_model_model_decoder_layers_13_self_attn_layer_norm_weight, p_model_model_decoder_layers_13_self_attn_layer_norm_bias)
    linear_78 = torch.ops.aten.linear.default(layer_norm_26, p_model_model_decoder_layers_13_self_attn_q_proj_weight, p_model_model_decoder_layers_13_self_attn_q_proj_bias)
    mul_15 = torch.ops.aten.mul.Tensor(linear_78, 0.125)
    view_53 = torch.ops.aten.view.default(mul_15, [1, -1, 32, 64])
    transpose_52 = torch.ops.aten.transpose.int(view_53, 1, 2)
    linear_79 = torch.ops.aten.linear.default(layer_norm_26, p_model_model_decoder_layers_13_self_attn_k_proj_weight, p_model_model_decoder_layers_13_self_attn_k_proj_bias)
    linear_80 = torch.ops.aten.linear.default(layer_norm_26, p_model_model_decoder_layers_13_self_attn_v_proj_weight, p_model_model_decoder_layers_13_self_attn_v_proj_bias)
    view_54 = torch.ops.aten.view.default(linear_79, [1, -1, 32, 64])
    transpose_53 = torch.ops.aten.transpose.int(view_54, 1, 2)
    view_55 = torch.ops.aten.view.default(linear_80, [1, -1, 32, 64])
    transpose_54 = torch.ops.aten.transpose.int(view_55, 1, 2)
    slice_55 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_56 = torch.ops.aten.slice.Tensor(slice_55, 1, 0, 9223372036854775807)
    slice_57 = torch.ops.aten.slice.Tensor(slice_56, 2, 0, 9223372036854775807)
    contiguous_39 = torch.ops.aten.contiguous.default(transpose_52)
    contiguous_40 = torch.ops.aten.contiguous.default(transpose_53)
    contiguous_41 = torch.ops.aten.contiguous.default(transpose_54)
    scaled_dot_product_attention_13 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_39, contiguous_40, contiguous_41, slice_57, scale=1.0)
    transpose_55 = torch.ops.aten.transpose.int(scaled_dot_product_attention_13, 1, 2)
    reshape_27 = torch.ops.aten.reshape.default(transpose_55, [1, 2047, -1])
    linear_81 = torch.ops.aten.linear.default(reshape_27, p_model_model_decoder_layers_13_self_attn_out_proj_weight, p_model_model_decoder_layers_13_self_attn_out_proj_bias)
    dropout_26 = torch.ops.aten.dropout.default(linear_81, 0.1, False)
    add_29 = torch.ops.aten.add.Tensor(view_52, dropout_26)
    reshape_28 = torch.ops.aten.reshape.default(add_29, [-1, 2048])
    layer_norm_27 = torch.ops.aten.layer_norm.default(reshape_28, [2048], p_model_model_decoder_layers_13_final_layer_norm_weight, p_model_model_decoder_layers_13_final_layer_norm_bias)
    linear_82 = torch.ops.aten.linear.default(layer_norm_27, p_model_model_decoder_layers_13_fc1_weight, p_model_model_decoder_layers_13_fc1_bias)
    relu_13 = torch.ops.aten.relu.default(linear_82)
    linear_83 = torch.ops.aten.linear.default(relu_13, p_model_model_decoder_layers_13_fc2_weight, p_model_model_decoder_layers_13_fc2_bias)
    dropout_27 = torch.ops.aten.dropout.default(linear_83, 0.1, False)
    add_30 = torch.ops.aten.add.Tensor(reshape_28, dropout_27)
    view_56 = torch.ops.aten.view.default(add_30, [1, 2047, 2048])
    layer_norm_28 = torch.ops.aten.layer_norm.default(view_56, [2048], p_model_model_decoder_layers_14_self_attn_layer_norm_weight, p_model_model_decoder_layers_14_self_attn_layer_norm_bias)
    linear_84 = torch.ops.aten.linear.default(layer_norm_28, p_model_model_decoder_layers_14_self_attn_q_proj_weight, p_model_model_decoder_layers_14_self_attn_q_proj_bias)
    mul_16 = torch.ops.aten.mul.Tensor(linear_84, 0.125)
    view_57 = torch.ops.aten.view.default(mul_16, [1, -1, 32, 64])
    transpose_56 = torch.ops.aten.transpose.int(view_57, 1, 2)
    linear_85 = torch.ops.aten.linear.default(layer_norm_28, p_model_model_decoder_layers_14_self_attn_k_proj_weight, p_model_model_decoder_layers_14_self_attn_k_proj_bias)
    linear_86 = torch.ops.aten.linear.default(layer_norm_28, p_model_model_decoder_layers_14_self_attn_v_proj_weight, p_model_model_decoder_layers_14_self_attn_v_proj_bias)
    view_58 = torch.ops.aten.view.default(linear_85, [1, -1, 32, 64])
    transpose_57 = torch.ops.aten.transpose.int(view_58, 1, 2)
    view_59 = torch.ops.aten.view.default(linear_86, [1, -1, 32, 64])
    transpose_58 = torch.ops.aten.transpose.int(view_59, 1, 2)
    slice_58 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_59 = torch.ops.aten.slice.Tensor(slice_58, 1, 0, 9223372036854775807)
    slice_60 = torch.ops.aten.slice.Tensor(slice_59, 2, 0, 9223372036854775807)
    contiguous_42 = torch.ops.aten.contiguous.default(transpose_56)
    contiguous_43 = torch.ops.aten.contiguous.default(transpose_57)
    contiguous_44 = torch.ops.aten.contiguous.default(transpose_58)
    scaled_dot_product_attention_14 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_42, contiguous_43, contiguous_44, slice_60, scale=1.0)
    transpose_59 = torch.ops.aten.transpose.int(scaled_dot_product_attention_14, 1, 2)
    reshape_29 = torch.ops.aten.reshape.default(transpose_59, [1, 2047, -1])
    linear_87 = torch.ops.aten.linear.default(reshape_29, p_model_model_decoder_layers_14_self_attn_out_proj_weight, p_model_model_decoder_layers_14_self_attn_out_proj_bias)
    dropout_28 = torch.ops.aten.dropout.default(linear_87, 0.1, False)
    add_31 = torch.ops.aten.add.Tensor(view_56, dropout_28)
    reshape_30 = torch.ops.aten.reshape.default(add_31, [-1, 2048])
    layer_norm_29 = torch.ops.aten.layer_norm.default(reshape_30, [2048], p_model_model_decoder_layers_14_final_layer_norm_weight, p_model_model_decoder_layers_14_final_layer_norm_bias)
    linear_88 = torch.ops.aten.linear.default(layer_norm_29, p_model_model_decoder_layers_14_fc1_weight, p_model_model_decoder_layers_14_fc1_bias)
    relu_14 = torch.ops.aten.relu.default(linear_88)
    linear_89 = torch.ops.aten.linear.default(relu_14, p_model_model_decoder_layers_14_fc2_weight, p_model_model_decoder_layers_14_fc2_bias)
    dropout_29 = torch.ops.aten.dropout.default(linear_89, 0.1, False)
    add_32 = torch.ops.aten.add.Tensor(reshape_30, dropout_29)
    view_60 = torch.ops.aten.view.default(add_32, [1, 2047, 2048])
    layer_norm_30 = torch.ops.aten.layer_norm.default(view_60, [2048], p_model_model_decoder_layers_15_self_attn_layer_norm_weight, p_model_model_decoder_layers_15_self_attn_layer_norm_bias)
    linear_90 = torch.ops.aten.linear.default(layer_norm_30, p_model_model_decoder_layers_15_self_attn_q_proj_weight, p_model_model_decoder_layers_15_self_attn_q_proj_bias)
    mul_17 = torch.ops.aten.mul.Tensor(linear_90, 0.125)
    view_61 = torch.ops.aten.view.default(mul_17, [1, -1, 32, 64])
    transpose_60 = torch.ops.aten.transpose.int(view_61, 1, 2)
    linear_91 = torch.ops.aten.linear.default(layer_norm_30, p_model_model_decoder_layers_15_self_attn_k_proj_weight, p_model_model_decoder_layers_15_self_attn_k_proj_bias)
    linear_92 = torch.ops.aten.linear.default(layer_norm_30, p_model_model_decoder_layers_15_self_attn_v_proj_weight, p_model_model_decoder_layers_15_self_attn_v_proj_bias)
    view_62 = torch.ops.aten.view.default(linear_91, [1, -1, 32, 64])
    transpose_61 = torch.ops.aten.transpose.int(view_62, 1, 2)
    view_63 = torch.ops.aten.view.default(linear_92, [1, -1, 32, 64])
    transpose_62 = torch.ops.aten.transpose.int(view_63, 1, 2)
    slice_61 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_62 = torch.ops.aten.slice.Tensor(slice_61, 1, 0, 9223372036854775807)
    slice_63 = torch.ops.aten.slice.Tensor(slice_62, 2, 0, 9223372036854775807)
    contiguous_45 = torch.ops.aten.contiguous.default(transpose_60)
    contiguous_46 = torch.ops.aten.contiguous.default(transpose_61)
    contiguous_47 = torch.ops.aten.contiguous.default(transpose_62)
    scaled_dot_product_attention_15 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_45, contiguous_46, contiguous_47, slice_63, scale=1.0)
    transpose_63 = torch.ops.aten.transpose.int(scaled_dot_product_attention_15, 1, 2)
    reshape_31 = torch.ops.aten.reshape.default(transpose_63, [1, 2047, -1])
    linear_93 = torch.ops.aten.linear.default(reshape_31, p_model_model_decoder_layers_15_self_attn_out_proj_weight, p_model_model_decoder_layers_15_self_attn_out_proj_bias)
    dropout_30 = torch.ops.aten.dropout.default(linear_93, 0.1, False)
    add_33 = torch.ops.aten.add.Tensor(view_60, dropout_30)
    reshape_32 = torch.ops.aten.reshape.default(add_33, [-1, 2048])
    layer_norm_31 = torch.ops.aten.layer_norm.default(reshape_32, [2048], p_model_model_decoder_layers_15_final_layer_norm_weight, p_model_model_decoder_layers_15_final_layer_norm_bias)
    linear_94 = torch.ops.aten.linear.default(layer_norm_31, p_model_model_decoder_layers_15_fc1_weight, p_model_model_decoder_layers_15_fc1_bias)
    relu_15 = torch.ops.aten.relu.default(linear_94)
    linear_95 = torch.ops.aten.linear.default(relu_15, p_model_model_decoder_layers_15_fc2_weight, p_model_model_decoder_layers_15_fc2_bias)
    dropout_31 = torch.ops.aten.dropout.default(linear_95, 0.1, False)
    add_34 = torch.ops.aten.add.Tensor(reshape_32, dropout_31)
    view_64 = torch.ops.aten.view.default(add_34, [1, 2047, 2048])
    layer_norm_32 = torch.ops.aten.layer_norm.default(view_64, [2048], p_model_model_decoder_layers_16_self_attn_layer_norm_weight, p_model_model_decoder_layers_16_self_attn_layer_norm_bias)
    linear_96 = torch.ops.aten.linear.default(layer_norm_32, p_model_model_decoder_layers_16_self_attn_q_proj_weight, p_model_model_decoder_layers_16_self_attn_q_proj_bias)
    mul_18 = torch.ops.aten.mul.Tensor(linear_96, 0.125)
    view_65 = torch.ops.aten.view.default(mul_18, [1, -1, 32, 64])
    transpose_64 = torch.ops.aten.transpose.int(view_65, 1, 2)
    linear_97 = torch.ops.aten.linear.default(layer_norm_32, p_model_model_decoder_layers_16_self_attn_k_proj_weight, p_model_model_decoder_layers_16_self_attn_k_proj_bias)
    linear_98 = torch.ops.aten.linear.default(layer_norm_32, p_model_model_decoder_layers_16_self_attn_v_proj_weight, p_model_model_decoder_layers_16_self_attn_v_proj_bias)
    view_66 = torch.ops.aten.view.default(linear_97, [1, -1, 32, 64])
    transpose_65 = torch.ops.aten.transpose.int(view_66, 1, 2)
    view_67 = torch.ops.aten.view.default(linear_98, [1, -1, 32, 64])
    transpose_66 = torch.ops.aten.transpose.int(view_67, 1, 2)
    slice_64 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_65 = torch.ops.aten.slice.Tensor(slice_64, 1, 0, 9223372036854775807)
    slice_66 = torch.ops.aten.slice.Tensor(slice_65, 2, 0, 9223372036854775807)
    contiguous_48 = torch.ops.aten.contiguous.default(transpose_64)
    contiguous_49 = torch.ops.aten.contiguous.default(transpose_65)
    contiguous_50 = torch.ops.aten.contiguous.default(transpose_66)
    scaled_dot_product_attention_16 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_48, contiguous_49, contiguous_50, slice_66, scale=1.0)
    transpose_67 = torch.ops.aten.transpose.int(scaled_dot_product_attention_16, 1, 2)
    reshape_33 = torch.ops.aten.reshape.default(transpose_67, [1, 2047, -1])
    linear_99 = torch.ops.aten.linear.default(reshape_33, p_model_model_decoder_layers_16_self_attn_out_proj_weight, p_model_model_decoder_layers_16_self_attn_out_proj_bias)
    dropout_32 = torch.ops.aten.dropout.default(linear_99, 0.1, False)
    add_35 = torch.ops.aten.add.Tensor(view_64, dropout_32)
    reshape_34 = torch.ops.aten.reshape.default(add_35, [-1, 2048])
    layer_norm_33 = torch.ops.aten.layer_norm.default(reshape_34, [2048], p_model_model_decoder_layers_16_final_layer_norm_weight, p_model_model_decoder_layers_16_final_layer_norm_bias)
    linear_100 = torch.ops.aten.linear.default(layer_norm_33, p_model_model_decoder_layers_16_fc1_weight, p_model_model_decoder_layers_16_fc1_bias)
    relu_16 = torch.ops.aten.relu.default(linear_100)
    linear_101 = torch.ops.aten.linear.default(relu_16, p_model_model_decoder_layers_16_fc2_weight, p_model_model_decoder_layers_16_fc2_bias)
    dropout_33 = torch.ops.aten.dropout.default(linear_101, 0.1, False)
    add_36 = torch.ops.aten.add.Tensor(reshape_34, dropout_33)
    view_68 = torch.ops.aten.view.default(add_36, [1, 2047, 2048])
    layer_norm_34 = torch.ops.aten.layer_norm.default(view_68, [2048], p_model_model_decoder_layers_17_self_attn_layer_norm_weight, p_model_model_decoder_layers_17_self_attn_layer_norm_bias)
    linear_102 = torch.ops.aten.linear.default(layer_norm_34, p_model_model_decoder_layers_17_self_attn_q_proj_weight, p_model_model_decoder_layers_17_self_attn_q_proj_bias)
    mul_19 = torch.ops.aten.mul.Tensor(linear_102, 0.125)
    view_69 = torch.ops.aten.view.default(mul_19, [1, -1, 32, 64])
    transpose_68 = torch.ops.aten.transpose.int(view_69, 1, 2)
    linear_103 = torch.ops.aten.linear.default(layer_norm_34, p_model_model_decoder_layers_17_self_attn_k_proj_weight, p_model_model_decoder_layers_17_self_attn_k_proj_bias)
    linear_104 = torch.ops.aten.linear.default(layer_norm_34, p_model_model_decoder_layers_17_self_attn_v_proj_weight, p_model_model_decoder_layers_17_self_attn_v_proj_bias)
    view_70 = torch.ops.aten.view.default(linear_103, [1, -1, 32, 64])
    transpose_69 = torch.ops.aten.transpose.int(view_70, 1, 2)
    view_71 = torch.ops.aten.view.default(linear_104, [1, -1, 32, 64])
    transpose_70 = torch.ops.aten.transpose.int(view_71, 1, 2)
    slice_67 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_68 = torch.ops.aten.slice.Tensor(slice_67, 1, 0, 9223372036854775807)
    slice_69 = torch.ops.aten.slice.Tensor(slice_68, 2, 0, 9223372036854775807)
    contiguous_51 = torch.ops.aten.contiguous.default(transpose_68)
    contiguous_52 = torch.ops.aten.contiguous.default(transpose_69)
    contiguous_53 = torch.ops.aten.contiguous.default(transpose_70)
    scaled_dot_product_attention_17 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_51, contiguous_52, contiguous_53, slice_69, scale=1.0)
    transpose_71 = torch.ops.aten.transpose.int(scaled_dot_product_attention_17, 1, 2)
    reshape_35 = torch.ops.aten.reshape.default(transpose_71, [1, 2047, -1])
    linear_105 = torch.ops.aten.linear.default(reshape_35, p_model_model_decoder_layers_17_self_attn_out_proj_weight, p_model_model_decoder_layers_17_self_attn_out_proj_bias)
    dropout_34 = torch.ops.aten.dropout.default(linear_105, 0.1, False)
    add_37 = torch.ops.aten.add.Tensor(view_68, dropout_34)
    reshape_36 = torch.ops.aten.reshape.default(add_37, [-1, 2048])
    layer_norm_35 = torch.ops.aten.layer_norm.default(reshape_36, [2048], p_model_model_decoder_layers_17_final_layer_norm_weight, p_model_model_decoder_layers_17_final_layer_norm_bias)
    linear_106 = torch.ops.aten.linear.default(layer_norm_35, p_model_model_decoder_layers_17_fc1_weight, p_model_model_decoder_layers_17_fc1_bias)
    relu_17 = torch.ops.aten.relu.default(linear_106)
    linear_107 = torch.ops.aten.linear.default(relu_17, p_model_model_decoder_layers_17_fc2_weight, p_model_model_decoder_layers_17_fc2_bias)
    dropout_35 = torch.ops.aten.dropout.default(linear_107, 0.1, False)
    add_38 = torch.ops.aten.add.Tensor(reshape_36, dropout_35)
    view_72 = torch.ops.aten.view.default(add_38, [1, 2047, 2048])
    layer_norm_36 = torch.ops.aten.layer_norm.default(view_72, [2048], p_model_model_decoder_layers_18_self_attn_layer_norm_weight, p_model_model_decoder_layers_18_self_attn_layer_norm_bias)
    linear_108 = torch.ops.aten.linear.default(layer_norm_36, p_model_model_decoder_layers_18_self_attn_q_proj_weight, p_model_model_decoder_layers_18_self_attn_q_proj_bias)
    mul_20 = torch.ops.aten.mul.Tensor(linear_108, 0.125)
    view_73 = torch.ops.aten.view.default(mul_20, [1, -1, 32, 64])
    transpose_72 = torch.ops.aten.transpose.int(view_73, 1, 2)
    linear_109 = torch.ops.aten.linear.default(layer_norm_36, p_model_model_decoder_layers_18_self_attn_k_proj_weight, p_model_model_decoder_layers_18_self_attn_k_proj_bias)
    linear_110 = torch.ops.aten.linear.default(layer_norm_36, p_model_model_decoder_layers_18_self_attn_v_proj_weight, p_model_model_decoder_layers_18_self_attn_v_proj_bias)
    view_74 = torch.ops.aten.view.default(linear_109, [1, -1, 32, 64])
    transpose_73 = torch.ops.aten.transpose.int(view_74, 1, 2)
    view_75 = torch.ops.aten.view.default(linear_110, [1, -1, 32, 64])
    transpose_74 = torch.ops.aten.transpose.int(view_75, 1, 2)
    slice_70 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_71 = torch.ops.aten.slice.Tensor(slice_70, 1, 0, 9223372036854775807)
    slice_72 = torch.ops.aten.slice.Tensor(slice_71, 2, 0, 9223372036854775807)
    contiguous_54 = torch.ops.aten.contiguous.default(transpose_72)
    contiguous_55 = torch.ops.aten.contiguous.default(transpose_73)
    contiguous_56 = torch.ops.aten.contiguous.default(transpose_74)
    scaled_dot_product_attention_18 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_54, contiguous_55, contiguous_56, slice_72, scale=1.0)
    transpose_75 = torch.ops.aten.transpose.int(scaled_dot_product_attention_18, 1, 2)
    reshape_37 = torch.ops.aten.reshape.default(transpose_75, [1, 2047, -1])
    linear_111 = torch.ops.aten.linear.default(reshape_37, p_model_model_decoder_layers_18_self_attn_out_proj_weight, p_model_model_decoder_layers_18_self_attn_out_proj_bias)
    dropout_36 = torch.ops.aten.dropout.default(linear_111, 0.1, False)
    add_39 = torch.ops.aten.add.Tensor(view_72, dropout_36)
    reshape_38 = torch.ops.aten.reshape.default(add_39, [-1, 2048])
    layer_norm_37 = torch.ops.aten.layer_norm.default(reshape_38, [2048], p_model_model_decoder_layers_18_final_layer_norm_weight, p_model_model_decoder_layers_18_final_layer_norm_bias)
    linear_112 = torch.ops.aten.linear.default(layer_norm_37, p_model_model_decoder_layers_18_fc1_weight, p_model_model_decoder_layers_18_fc1_bias)
    relu_18 = torch.ops.aten.relu.default(linear_112)
    linear_113 = torch.ops.aten.linear.default(relu_18, p_model_model_decoder_layers_18_fc2_weight, p_model_model_decoder_layers_18_fc2_bias)
    dropout_37 = torch.ops.aten.dropout.default(linear_113, 0.1, False)
    add_40 = torch.ops.aten.add.Tensor(reshape_38, dropout_37)
    view_76 = torch.ops.aten.view.default(add_40, [1, 2047, 2048])
    layer_norm_38 = torch.ops.aten.layer_norm.default(view_76, [2048], p_model_model_decoder_layers_19_self_attn_layer_norm_weight, p_model_model_decoder_layers_19_self_attn_layer_norm_bias)
    linear_114 = torch.ops.aten.linear.default(layer_norm_38, p_model_model_decoder_layers_19_self_attn_q_proj_weight, p_model_model_decoder_layers_19_self_attn_q_proj_bias)
    mul_21 = torch.ops.aten.mul.Tensor(linear_114, 0.125)
    view_77 = torch.ops.aten.view.default(mul_21, [1, -1, 32, 64])
    transpose_76 = torch.ops.aten.transpose.int(view_77, 1, 2)
    linear_115 = torch.ops.aten.linear.default(layer_norm_38, p_model_model_decoder_layers_19_self_attn_k_proj_weight, p_model_model_decoder_layers_19_self_attn_k_proj_bias)
    linear_116 = torch.ops.aten.linear.default(layer_norm_38, p_model_model_decoder_layers_19_self_attn_v_proj_weight, p_model_model_decoder_layers_19_self_attn_v_proj_bias)
    view_78 = torch.ops.aten.view.default(linear_115, [1, -1, 32, 64])
    transpose_77 = torch.ops.aten.transpose.int(view_78, 1, 2)
    view_79 = torch.ops.aten.view.default(linear_116, [1, -1, 32, 64])
    transpose_78 = torch.ops.aten.transpose.int(view_79, 1, 2)
    slice_73 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_74 = torch.ops.aten.slice.Tensor(slice_73, 1, 0, 9223372036854775807)
    slice_75 = torch.ops.aten.slice.Tensor(slice_74, 2, 0, 9223372036854775807)
    contiguous_57 = torch.ops.aten.contiguous.default(transpose_76)
    contiguous_58 = torch.ops.aten.contiguous.default(transpose_77)
    contiguous_59 = torch.ops.aten.contiguous.default(transpose_78)
    scaled_dot_product_attention_19 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_57, contiguous_58, contiguous_59, slice_75, scale=1.0)
    transpose_79 = torch.ops.aten.transpose.int(scaled_dot_product_attention_19, 1, 2)
    reshape_39 = torch.ops.aten.reshape.default(transpose_79, [1, 2047, -1])
    linear_117 = torch.ops.aten.linear.default(reshape_39, p_model_model_decoder_layers_19_self_attn_out_proj_weight, p_model_model_decoder_layers_19_self_attn_out_proj_bias)
    dropout_38 = torch.ops.aten.dropout.default(linear_117, 0.1, False)
    add_41 = torch.ops.aten.add.Tensor(view_76, dropout_38)
    reshape_40 = torch.ops.aten.reshape.default(add_41, [-1, 2048])
    layer_norm_39 = torch.ops.aten.layer_norm.default(reshape_40, [2048], p_model_model_decoder_layers_19_final_layer_norm_weight, p_model_model_decoder_layers_19_final_layer_norm_bias)
    linear_118 = torch.ops.aten.linear.default(layer_norm_39, p_model_model_decoder_layers_19_fc1_weight, p_model_model_decoder_layers_19_fc1_bias)
    relu_19 = torch.ops.aten.relu.default(linear_118)
    linear_119 = torch.ops.aten.linear.default(relu_19, p_model_model_decoder_layers_19_fc2_weight, p_model_model_decoder_layers_19_fc2_bias)
    dropout_39 = torch.ops.aten.dropout.default(linear_119, 0.1, False)
    add_42 = torch.ops.aten.add.Tensor(reshape_40, dropout_39)
    view_80 = torch.ops.aten.view.default(add_42, [1, 2047, 2048])
    layer_norm_40 = torch.ops.aten.layer_norm.default(view_80, [2048], p_model_model_decoder_layers_20_self_attn_layer_norm_weight, p_model_model_decoder_layers_20_self_attn_layer_norm_bias)
    linear_120 = torch.ops.aten.linear.default(layer_norm_40, p_model_model_decoder_layers_20_self_attn_q_proj_weight, p_model_model_decoder_layers_20_self_attn_q_proj_bias)
    mul_22 = torch.ops.aten.mul.Tensor(linear_120, 0.125)
    view_81 = torch.ops.aten.view.default(mul_22, [1, -1, 32, 64])
    transpose_80 = torch.ops.aten.transpose.int(view_81, 1, 2)
    linear_121 = torch.ops.aten.linear.default(layer_norm_40, p_model_model_decoder_layers_20_self_attn_k_proj_weight, p_model_model_decoder_layers_20_self_attn_k_proj_bias)
    linear_122 = torch.ops.aten.linear.default(layer_norm_40, p_model_model_decoder_layers_20_self_attn_v_proj_weight, p_model_model_decoder_layers_20_self_attn_v_proj_bias)
    view_82 = torch.ops.aten.view.default(linear_121, [1, -1, 32, 64])
    transpose_81 = torch.ops.aten.transpose.int(view_82, 1, 2)
    view_83 = torch.ops.aten.view.default(linear_122, [1, -1, 32, 64])
    transpose_82 = torch.ops.aten.transpose.int(view_83, 1, 2)
    slice_76 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_77 = torch.ops.aten.slice.Tensor(slice_76, 1, 0, 9223372036854775807)
    slice_78 = torch.ops.aten.slice.Tensor(slice_77, 2, 0, 9223372036854775807)
    contiguous_60 = torch.ops.aten.contiguous.default(transpose_80)
    contiguous_61 = torch.ops.aten.contiguous.default(transpose_81)
    contiguous_62 = torch.ops.aten.contiguous.default(transpose_82)
    scaled_dot_product_attention_20 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_60, contiguous_61, contiguous_62, slice_78, scale=1.0)
    transpose_83 = torch.ops.aten.transpose.int(scaled_dot_product_attention_20, 1, 2)
    reshape_41 = torch.ops.aten.reshape.default(transpose_83, [1, 2047, -1])
    linear_123 = torch.ops.aten.linear.default(reshape_41, p_model_model_decoder_layers_20_self_attn_out_proj_weight, p_model_model_decoder_layers_20_self_attn_out_proj_bias)
    dropout_40 = torch.ops.aten.dropout.default(linear_123, 0.1, False)
    add_43 = torch.ops.aten.add.Tensor(view_80, dropout_40)
    reshape_42 = torch.ops.aten.reshape.default(add_43, [-1, 2048])
    layer_norm_41 = torch.ops.aten.layer_norm.default(reshape_42, [2048], p_model_model_decoder_layers_20_final_layer_norm_weight, p_model_model_decoder_layers_20_final_layer_norm_bias)
    linear_124 = torch.ops.aten.linear.default(layer_norm_41, p_model_model_decoder_layers_20_fc1_weight, p_model_model_decoder_layers_20_fc1_bias)
    relu_20 = torch.ops.aten.relu.default(linear_124)
    linear_125 = torch.ops.aten.linear.default(relu_20, p_model_model_decoder_layers_20_fc2_weight, p_model_model_decoder_layers_20_fc2_bias)
    dropout_41 = torch.ops.aten.dropout.default(linear_125, 0.1, False)
    add_44 = torch.ops.aten.add.Tensor(reshape_42, dropout_41)
    view_84 = torch.ops.aten.view.default(add_44, [1, 2047, 2048])
    layer_norm_42 = torch.ops.aten.layer_norm.default(view_84, [2048], p_model_model_decoder_layers_21_self_attn_layer_norm_weight, p_model_model_decoder_layers_21_self_attn_layer_norm_bias)
    linear_126 = torch.ops.aten.linear.default(layer_norm_42, p_model_model_decoder_layers_21_self_attn_q_proj_weight, p_model_model_decoder_layers_21_self_attn_q_proj_bias)
    mul_23 = torch.ops.aten.mul.Tensor(linear_126, 0.125)
    view_85 = torch.ops.aten.view.default(mul_23, [1, -1, 32, 64])
    transpose_84 = torch.ops.aten.transpose.int(view_85, 1, 2)
    linear_127 = torch.ops.aten.linear.default(layer_norm_42, p_model_model_decoder_layers_21_self_attn_k_proj_weight, p_model_model_decoder_layers_21_self_attn_k_proj_bias)
    linear_128 = torch.ops.aten.linear.default(layer_norm_42, p_model_model_decoder_layers_21_self_attn_v_proj_weight, p_model_model_decoder_layers_21_self_attn_v_proj_bias)
    view_86 = torch.ops.aten.view.default(linear_127, [1, -1, 32, 64])
    transpose_85 = torch.ops.aten.transpose.int(view_86, 1, 2)
    view_87 = torch.ops.aten.view.default(linear_128, [1, -1, 32, 64])
    transpose_86 = torch.ops.aten.transpose.int(view_87, 1, 2)
    slice_79 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_80 = torch.ops.aten.slice.Tensor(slice_79, 1, 0, 9223372036854775807)
    slice_81 = torch.ops.aten.slice.Tensor(slice_80, 2, 0, 9223372036854775807)
    contiguous_63 = torch.ops.aten.contiguous.default(transpose_84)
    contiguous_64 = torch.ops.aten.contiguous.default(transpose_85)
    contiguous_65 = torch.ops.aten.contiguous.default(transpose_86)
    scaled_dot_product_attention_21 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_63, contiguous_64, contiguous_65, slice_81, scale=1.0)
    transpose_87 = torch.ops.aten.transpose.int(scaled_dot_product_attention_21, 1, 2)
    reshape_43 = torch.ops.aten.reshape.default(transpose_87, [1, 2047, -1])
    linear_129 = torch.ops.aten.linear.default(reshape_43, p_model_model_decoder_layers_21_self_attn_out_proj_weight, p_model_model_decoder_layers_21_self_attn_out_proj_bias)
    dropout_42 = torch.ops.aten.dropout.default(linear_129, 0.1, False)
    add_45 = torch.ops.aten.add.Tensor(view_84, dropout_42)
    reshape_44 = torch.ops.aten.reshape.default(add_45, [-1, 2048])
    layer_norm_43 = torch.ops.aten.layer_norm.default(reshape_44, [2048], p_model_model_decoder_layers_21_final_layer_norm_weight, p_model_model_decoder_layers_21_final_layer_norm_bias)
    linear_130 = torch.ops.aten.linear.default(layer_norm_43, p_model_model_decoder_layers_21_fc1_weight, p_model_model_decoder_layers_21_fc1_bias)
    relu_21 = torch.ops.aten.relu.default(linear_130)
    linear_131 = torch.ops.aten.linear.default(relu_21, p_model_model_decoder_layers_21_fc2_weight, p_model_model_decoder_layers_21_fc2_bias)
    dropout_43 = torch.ops.aten.dropout.default(linear_131, 0.1, False)
    add_46 = torch.ops.aten.add.Tensor(reshape_44, dropout_43)
    view_88 = torch.ops.aten.view.default(add_46, [1, 2047, 2048])
    layer_norm_44 = torch.ops.aten.layer_norm.default(view_88, [2048], p_model_model_decoder_layers_22_self_attn_layer_norm_weight, p_model_model_decoder_layers_22_self_attn_layer_norm_bias)
    linear_132 = torch.ops.aten.linear.default(layer_norm_44, p_model_model_decoder_layers_22_self_attn_q_proj_weight, p_model_model_decoder_layers_22_self_attn_q_proj_bias)
    mul_24 = torch.ops.aten.mul.Tensor(linear_132, 0.125)
    view_89 = torch.ops.aten.view.default(mul_24, [1, -1, 32, 64])
    transpose_88 = torch.ops.aten.transpose.int(view_89, 1, 2)
    linear_133 = torch.ops.aten.linear.default(layer_norm_44, p_model_model_decoder_layers_22_self_attn_k_proj_weight, p_model_model_decoder_layers_22_self_attn_k_proj_bias)
    linear_134 = torch.ops.aten.linear.default(layer_norm_44, p_model_model_decoder_layers_22_self_attn_v_proj_weight, p_model_model_decoder_layers_22_self_attn_v_proj_bias)
    view_90 = torch.ops.aten.view.default(linear_133, [1, -1, 32, 64])
    transpose_89 = torch.ops.aten.transpose.int(view_90, 1, 2)
    view_91 = torch.ops.aten.view.default(linear_134, [1, -1, 32, 64])
    transpose_90 = torch.ops.aten.transpose.int(view_91, 1, 2)
    slice_82 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_83 = torch.ops.aten.slice.Tensor(slice_82, 1, 0, 9223372036854775807)
    slice_84 = torch.ops.aten.slice.Tensor(slice_83, 2, 0, 9223372036854775807)
    contiguous_66 = torch.ops.aten.contiguous.default(transpose_88)
    contiguous_67 = torch.ops.aten.contiguous.default(transpose_89)
    contiguous_68 = torch.ops.aten.contiguous.default(transpose_90)
    scaled_dot_product_attention_22 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_66, contiguous_67, contiguous_68, slice_84, scale=1.0)
    transpose_91 = torch.ops.aten.transpose.int(scaled_dot_product_attention_22, 1, 2)
    reshape_45 = torch.ops.aten.reshape.default(transpose_91, [1, 2047, -1])
    linear_135 = torch.ops.aten.linear.default(reshape_45, p_model_model_decoder_layers_22_self_attn_out_proj_weight, p_model_model_decoder_layers_22_self_attn_out_proj_bias)
    dropout_44 = torch.ops.aten.dropout.default(linear_135, 0.1, False)
    add_47 = torch.ops.aten.add.Tensor(view_88, dropout_44)
    reshape_46 = torch.ops.aten.reshape.default(add_47, [-1, 2048])
    layer_norm_45 = torch.ops.aten.layer_norm.default(reshape_46, [2048], p_model_model_decoder_layers_22_final_layer_norm_weight, p_model_model_decoder_layers_22_final_layer_norm_bias)
    linear_136 = torch.ops.aten.linear.default(layer_norm_45, p_model_model_decoder_layers_22_fc1_weight, p_model_model_decoder_layers_22_fc1_bias)
    relu_22 = torch.ops.aten.relu.default(linear_136)
    linear_137 = torch.ops.aten.linear.default(relu_22, p_model_model_decoder_layers_22_fc2_weight, p_model_model_decoder_layers_22_fc2_bias)
    dropout_45 = torch.ops.aten.dropout.default(linear_137, 0.1, False)
    add_48 = torch.ops.aten.add.Tensor(reshape_46, dropout_45)
    view_92 = torch.ops.aten.view.default(add_48, [1, 2047, 2048])
    layer_norm_46 = torch.ops.aten.layer_norm.default(view_92, [2048], p_model_model_decoder_layers_23_self_attn_layer_norm_weight, p_model_model_decoder_layers_23_self_attn_layer_norm_bias)
    linear_138 = torch.ops.aten.linear.default(layer_norm_46, p_model_model_decoder_layers_23_self_attn_q_proj_weight, p_model_model_decoder_layers_23_self_attn_q_proj_bias)
    mul_25 = torch.ops.aten.mul.Tensor(linear_138, 0.125)
    view_93 = torch.ops.aten.view.default(mul_25, [1, -1, 32, 64])
    transpose_92 = torch.ops.aten.transpose.int(view_93, 1, 2)
    linear_139 = torch.ops.aten.linear.default(layer_norm_46, p_model_model_decoder_layers_23_self_attn_k_proj_weight, p_model_model_decoder_layers_23_self_attn_k_proj_bias)
    linear_140 = torch.ops.aten.linear.default(layer_norm_46, p_model_model_decoder_layers_23_self_attn_v_proj_weight, p_model_model_decoder_layers_23_self_attn_v_proj_bias)
    view_94 = torch.ops.aten.view.default(linear_139, [1, -1, 32, 64])
    transpose_93 = torch.ops.aten.transpose.int(view_94, 1, 2)
    view_95 = torch.ops.aten.view.default(linear_140, [1, -1, 32, 64])
    transpose_94 = torch.ops.aten.transpose.int(view_95, 1, 2)
    slice_85 = torch.ops.aten.slice.Tensor(mul, 0, 0, 9223372036854775807)
    slice_86 = torch.ops.aten.slice.Tensor(slice_85, 1, 0, 9223372036854775807)
    slice_87 = torch.ops.aten.slice.Tensor(slice_86, 2, 0, 9223372036854775807)
    contiguous_69 = torch.ops.aten.contiguous.default(transpose_92)
    contiguous_70 = torch.ops.aten.contiguous.default(transpose_93)
    contiguous_71 = torch.ops.aten.contiguous.default(transpose_94)
    scaled_dot_product_attention_23 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_69, contiguous_70, contiguous_71, slice_87, scale=1.0)
    transpose_95 = torch.ops.aten.transpose.int(scaled_dot_product_attention_23, 1, 2)
    reshape_47 = torch.ops.aten.reshape.default(transpose_95, [1, 2047, -1])
    linear_141 = torch.ops.aten.linear.default(reshape_47, p_model_model_decoder_layers_23_self_attn_out_proj_weight, p_model_model_decoder_layers_23_self_attn_out_proj_bias)
    dropout_46 = torch.ops.aten.dropout.default(linear_141, 0.1, False)
    add_49 = torch.ops.aten.add.Tensor(view_92, dropout_46)
    reshape_48 = torch.ops.aten.reshape.default(add_49, [-1, 2048])
    layer_norm_47 = torch.ops.aten.layer_norm.default(reshape_48, [2048], p_model_model_decoder_layers_23_final_layer_norm_weight, p_model_model_decoder_layers_23_final_layer_norm_bias)
    linear_142 = torch.ops.aten.linear.default(layer_norm_47, p_model_model_decoder_layers_23_fc1_weight, p_model_model_decoder_layers_23_fc1_bias)
    relu_23 = torch.ops.aten.relu.default(linear_142)
    linear_143 = torch.ops.aten.linear.default(relu_23, p_model_model_decoder_layers_23_fc2_weight, p_model_model_decoder_layers_23_fc2_bias)
    dropout_47 = torch.ops.aten.dropout.default(linear_143, 0.1, False)
    add_50 = torch.ops.aten.add.Tensor(reshape_48, dropout_47)
    view_96 = torch.ops.aten.view.default(add_50, [1, 2047, 2048])
    layer_norm_48 = torch.ops.aten.layer_norm.default(view_96, [2048], p_model_model_decoder_final_layer_norm_weight, p_model_model_decoder_final_layer_norm_bias)
    linear_144 = torch.ops.aten.linear.default(layer_norm_48, p_model_lm_head_weight)
    return (linear_144,)


if __name__ == "__main__":

    import torch
    from transformers import AutoModelForCausalLM, AutoConfig

    class Model(torch.nn.Module):
        def __init__(self, model_name, config):
            super().__init__()
            self.model_name = model_name
            self.config = config
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, config=self.config)

        def forward(self, x):
            return self.model(x).logits

    model_name = "facebook/opt-1.3b"
    config = AutoConfig.from_pretrained(model_name)
    vocab_size = config.vocab_size
    sequence_length = 2047
    batch_size = 1

    def get_inputs():
        inputs = torch.randint(0, vocab_size, (batch_size, sequence_length))
        return [inputs]

    def get_init_inputs():
        return [model_name, config]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)