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
import operator


def graph_forward(ph: dict):
    """
    ph: dict mapping placeholder names to tensors.
    Expected keys:
        'p_model_model_decoder_embed_tokens_weight'
        'p_model_model_decoder_embed_positions_weight'
        'p_model_model_decoder_layernorm_embedding_weight'
        'p_model_model_decoder_layernorm_embedding_bias'
        'p_model_model_decoder_layers_0_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_0_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_0_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_0_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_0_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_0_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_0_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_0_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_0_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_0_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_0_fc1_weight'
        'p_model_model_decoder_layers_0_fc1_bias'
        'p_model_model_decoder_layers_0_fc2_weight'
        'p_model_model_decoder_layers_0_fc2_bias'
        'p_model_model_decoder_layers_0_final_layer_norm_weight'
        'p_model_model_decoder_layers_0_final_layer_norm_bias'
        'p_model_model_decoder_layers_1_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_1_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_1_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_1_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_1_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_1_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_1_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_1_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_1_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_1_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_1_fc1_weight'
        'p_model_model_decoder_layers_1_fc1_bias'
        'p_model_model_decoder_layers_1_fc2_weight'
        'p_model_model_decoder_layers_1_fc2_bias'
        'p_model_model_decoder_layers_1_final_layer_norm_weight'
        'p_model_model_decoder_layers_1_final_layer_norm_bias'
        'p_model_model_decoder_layers_2_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_2_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_2_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_2_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_2_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_2_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_2_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_2_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_2_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_2_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_2_fc1_weight'
        'p_model_model_decoder_layers_2_fc1_bias'
        'p_model_model_decoder_layers_2_fc2_weight'
        'p_model_model_decoder_layers_2_fc2_bias'
        'p_model_model_decoder_layers_2_final_layer_norm_weight'
        'p_model_model_decoder_layers_2_final_layer_norm_bias'
        'p_model_model_decoder_layers_3_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_3_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_3_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_3_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_3_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_3_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_3_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_3_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_3_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_3_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_3_fc1_weight'
        'p_model_model_decoder_layers_3_fc1_bias'
        'p_model_model_decoder_layers_3_fc2_weight'
        'p_model_model_decoder_layers_3_fc2_bias'
        'p_model_model_decoder_layers_3_final_layer_norm_weight'
        'p_model_model_decoder_layers_3_final_layer_norm_bias'
        'p_model_model_decoder_layers_4_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_4_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_4_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_4_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_4_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_4_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_4_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_4_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_4_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_4_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_4_fc1_weight'
        'p_model_model_decoder_layers_4_fc1_bias'
        'p_model_model_decoder_layers_4_fc2_weight'
        'p_model_model_decoder_layers_4_fc2_bias'
        'p_model_model_decoder_layers_4_final_layer_norm_weight'
        'p_model_model_decoder_layers_4_final_layer_norm_bias'
        'p_model_model_decoder_layers_5_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_5_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_5_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_5_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_5_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_5_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_5_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_5_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_5_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_5_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_5_fc1_weight'
        'p_model_model_decoder_layers_5_fc1_bias'
        'p_model_model_decoder_layers_5_fc2_weight'
        'p_model_model_decoder_layers_5_fc2_bias'
        'p_model_model_decoder_layers_5_final_layer_norm_weight'
        'p_model_model_decoder_layers_5_final_layer_norm_bias'
        'p_model_model_decoder_layers_6_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_6_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_6_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_6_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_6_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_6_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_6_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_6_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_6_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_6_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_6_fc1_weight'
        'p_model_model_decoder_layers_6_fc1_bias'
        'p_model_model_decoder_layers_6_fc2_weight'
        'p_model_model_decoder_layers_6_fc2_bias'
        'p_model_model_decoder_layers_6_final_layer_norm_weight'
        'p_model_model_decoder_layers_6_final_layer_norm_bias'
        'p_model_model_decoder_layers_7_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_7_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_7_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_7_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_7_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_7_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_7_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_7_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_7_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_7_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_7_fc1_weight'
        'p_model_model_decoder_layers_7_fc1_bias'
        'p_model_model_decoder_layers_7_fc2_weight'
        'p_model_model_decoder_layers_7_fc2_bias'
        'p_model_model_decoder_layers_7_final_layer_norm_weight'
        'p_model_model_decoder_layers_7_final_layer_norm_bias'
        'p_model_model_decoder_layers_8_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_8_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_8_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_8_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_8_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_8_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_8_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_8_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_8_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_8_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_8_fc1_weight'
        'p_model_model_decoder_layers_8_fc1_bias'
        'p_model_model_decoder_layers_8_fc2_weight'
        'p_model_model_decoder_layers_8_fc2_bias'
        'p_model_model_decoder_layers_8_final_layer_norm_weight'
        'p_model_model_decoder_layers_8_final_layer_norm_bias'
        'p_model_model_decoder_layers_9_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_9_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_9_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_9_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_9_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_9_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_9_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_9_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_9_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_9_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_9_fc1_weight'
        'p_model_model_decoder_layers_9_fc1_bias'
        'p_model_model_decoder_layers_9_fc2_weight'
        'p_model_model_decoder_layers_9_fc2_bias'
        'p_model_model_decoder_layers_9_final_layer_norm_weight'
        'p_model_model_decoder_layers_9_final_layer_norm_bias'
        'p_model_model_decoder_layers_10_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_10_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_10_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_10_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_10_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_10_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_10_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_10_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_10_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_10_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_10_fc1_weight'
        'p_model_model_decoder_layers_10_fc1_bias'
        'p_model_model_decoder_layers_10_fc2_weight'
        'p_model_model_decoder_layers_10_fc2_bias'
        'p_model_model_decoder_layers_10_final_layer_norm_weight'
        'p_model_model_decoder_layers_10_final_layer_norm_bias'
        'p_model_model_decoder_layers_11_self_attn_q_proj_weight'
        'p_model_model_decoder_layers_11_self_attn_q_proj_bias'
        'p_model_model_decoder_layers_11_self_attn_k_proj_weight'
        'p_model_model_decoder_layers_11_self_attn_k_proj_bias'
        'p_model_model_decoder_layers_11_self_attn_v_proj_weight'
        'p_model_model_decoder_layers_11_self_attn_v_proj_bias'
        'p_model_model_decoder_layers_11_self_attn_out_proj_weight'
        'p_model_model_decoder_layers_11_self_attn_out_proj_bias'
        'p_model_model_decoder_layers_11_self_attn_layer_norm_weight'
        'p_model_model_decoder_layers_11_self_attn_layer_norm_bias'
        'p_model_model_decoder_layers_11_fc1_weight'
        'p_model_model_decoder_layers_11_fc1_bias'
        'p_model_model_decoder_layers_11_fc2_weight'
        'p_model_model_decoder_layers_11_fc2_bias'
        'p_model_model_decoder_layers_11_final_layer_norm_weight'
        'p_model_model_decoder_layers_11_final_layer_norm_bias'
        'p_model_lm_head_weight'
        'x'
    """
    p_model_model_decoder_embed_tokens_weight = ph['p_model_model_decoder_embed_tokens_weight']
    p_model_model_decoder_embed_positions_weight = ph['p_model_model_decoder_embed_positions_weight']
    p_model_model_decoder_layernorm_embedding_weight = ph['p_model_model_decoder_layernorm_embedding_weight']
    p_model_model_decoder_layernorm_embedding_bias = ph['p_model_model_decoder_layernorm_embedding_bias']
    p_model_model_decoder_layers_0_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_0_self_attn_q_proj_weight']
    p_model_model_decoder_layers_0_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_0_self_attn_q_proj_bias']
    p_model_model_decoder_layers_0_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_0_self_attn_k_proj_weight']
    p_model_model_decoder_layers_0_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_0_self_attn_k_proj_bias']
    p_model_model_decoder_layers_0_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_0_self_attn_v_proj_weight']
    p_model_model_decoder_layers_0_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_0_self_attn_v_proj_bias']
    p_model_model_decoder_layers_0_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_0_self_attn_out_proj_weight']
    p_model_model_decoder_layers_0_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_0_self_attn_out_proj_bias']
    p_model_model_decoder_layers_0_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_0_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_0_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_0_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_0_fc1_weight = ph['p_model_model_decoder_layers_0_fc1_weight']
    p_model_model_decoder_layers_0_fc1_bias = ph['p_model_model_decoder_layers_0_fc1_bias']
    p_model_model_decoder_layers_0_fc2_weight = ph['p_model_model_decoder_layers_0_fc2_weight']
    p_model_model_decoder_layers_0_fc2_bias = ph['p_model_model_decoder_layers_0_fc2_bias']
    p_model_model_decoder_layers_0_final_layer_norm_weight = ph['p_model_model_decoder_layers_0_final_layer_norm_weight']
    p_model_model_decoder_layers_0_final_layer_norm_bias = ph['p_model_model_decoder_layers_0_final_layer_norm_bias']
    p_model_model_decoder_layers_1_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_1_self_attn_q_proj_weight']
    p_model_model_decoder_layers_1_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_1_self_attn_q_proj_bias']
    p_model_model_decoder_layers_1_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_1_self_attn_k_proj_weight']
    p_model_model_decoder_layers_1_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_1_self_attn_k_proj_bias']
    p_model_model_decoder_layers_1_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_1_self_attn_v_proj_weight']
    p_model_model_decoder_layers_1_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_1_self_attn_v_proj_bias']
    p_model_model_decoder_layers_1_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_1_self_attn_out_proj_weight']
    p_model_model_decoder_layers_1_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_1_self_attn_out_proj_bias']
    p_model_model_decoder_layers_1_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_1_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_1_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_1_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_1_fc1_weight = ph['p_model_model_decoder_layers_1_fc1_weight']
    p_model_model_decoder_layers_1_fc1_bias = ph['p_model_model_decoder_layers_1_fc1_bias']
    p_model_model_decoder_layers_1_fc2_weight = ph['p_model_model_decoder_layers_1_fc2_weight']
    p_model_model_decoder_layers_1_fc2_bias = ph['p_model_model_decoder_layers_1_fc2_bias']
    p_model_model_decoder_layers_1_final_layer_norm_weight = ph['p_model_model_decoder_layers_1_final_layer_norm_weight']
    p_model_model_decoder_layers_1_final_layer_norm_bias = ph['p_model_model_decoder_layers_1_final_layer_norm_bias']
    p_model_model_decoder_layers_2_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_2_self_attn_q_proj_weight']
    p_model_model_decoder_layers_2_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_2_self_attn_q_proj_bias']
    p_model_model_decoder_layers_2_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_2_self_attn_k_proj_weight']
    p_model_model_decoder_layers_2_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_2_self_attn_k_proj_bias']
    p_model_model_decoder_layers_2_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_2_self_attn_v_proj_weight']
    p_model_model_decoder_layers_2_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_2_self_attn_v_proj_bias']
    p_model_model_decoder_layers_2_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_2_self_attn_out_proj_weight']
    p_model_model_decoder_layers_2_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_2_self_attn_out_proj_bias']
    p_model_model_decoder_layers_2_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_2_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_2_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_2_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_2_fc1_weight = ph['p_model_model_decoder_layers_2_fc1_weight']
    p_model_model_decoder_layers_2_fc1_bias = ph['p_model_model_decoder_layers_2_fc1_bias']
    p_model_model_decoder_layers_2_fc2_weight = ph['p_model_model_decoder_layers_2_fc2_weight']
    p_model_model_decoder_layers_2_fc2_bias = ph['p_model_model_decoder_layers_2_fc2_bias']
    p_model_model_decoder_layers_2_final_layer_norm_weight = ph['p_model_model_decoder_layers_2_final_layer_norm_weight']
    p_model_model_decoder_layers_2_final_layer_norm_bias = ph['p_model_model_decoder_layers_2_final_layer_norm_bias']
    p_model_model_decoder_layers_3_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_3_self_attn_q_proj_weight']
    p_model_model_decoder_layers_3_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_3_self_attn_q_proj_bias']
    p_model_model_decoder_layers_3_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_3_self_attn_k_proj_weight']
    p_model_model_decoder_layers_3_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_3_self_attn_k_proj_bias']
    p_model_model_decoder_layers_3_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_3_self_attn_v_proj_weight']
    p_model_model_decoder_layers_3_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_3_self_attn_v_proj_bias']
    p_model_model_decoder_layers_3_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_3_self_attn_out_proj_weight']
    p_model_model_decoder_layers_3_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_3_self_attn_out_proj_bias']
    p_model_model_decoder_layers_3_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_3_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_3_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_3_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_3_fc1_weight = ph['p_model_model_decoder_layers_3_fc1_weight']
    p_model_model_decoder_layers_3_fc1_bias = ph['p_model_model_decoder_layers_3_fc1_bias']
    p_model_model_decoder_layers_3_fc2_weight = ph['p_model_model_decoder_layers_3_fc2_weight']
    p_model_model_decoder_layers_3_fc2_bias = ph['p_model_model_decoder_layers_3_fc2_bias']
    p_model_model_decoder_layers_3_final_layer_norm_weight = ph['p_model_model_decoder_layers_3_final_layer_norm_weight']
    p_model_model_decoder_layers_3_final_layer_norm_bias = ph['p_model_model_decoder_layers_3_final_layer_norm_bias']
    p_model_model_decoder_layers_4_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_4_self_attn_q_proj_weight']
    p_model_model_decoder_layers_4_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_4_self_attn_q_proj_bias']
    p_model_model_decoder_layers_4_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_4_self_attn_k_proj_weight']
    p_model_model_decoder_layers_4_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_4_self_attn_k_proj_bias']
    p_model_model_decoder_layers_4_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_4_self_attn_v_proj_weight']
    p_model_model_decoder_layers_4_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_4_self_attn_v_proj_bias']
    p_model_model_decoder_layers_4_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_4_self_attn_out_proj_weight']
    p_model_model_decoder_layers_4_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_4_self_attn_out_proj_bias']
    p_model_model_decoder_layers_4_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_4_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_4_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_4_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_4_fc1_weight = ph['p_model_model_decoder_layers_4_fc1_weight']
    p_model_model_decoder_layers_4_fc1_bias = ph['p_model_model_decoder_layers_4_fc1_bias']
    p_model_model_decoder_layers_4_fc2_weight = ph['p_model_model_decoder_layers_4_fc2_weight']
    p_model_model_decoder_layers_4_fc2_bias = ph['p_model_model_decoder_layers_4_fc2_bias']
    p_model_model_decoder_layers_4_final_layer_norm_weight = ph['p_model_model_decoder_layers_4_final_layer_norm_weight']
    p_model_model_decoder_layers_4_final_layer_norm_bias = ph['p_model_model_decoder_layers_4_final_layer_norm_bias']
    p_model_model_decoder_layers_5_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_5_self_attn_q_proj_weight']
    p_model_model_decoder_layers_5_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_5_self_attn_q_proj_bias']
    p_model_model_decoder_layers_5_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_5_self_attn_k_proj_weight']
    p_model_model_decoder_layers_5_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_5_self_attn_k_proj_bias']
    p_model_model_decoder_layers_5_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_5_self_attn_v_proj_weight']
    p_model_model_decoder_layers_5_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_5_self_attn_v_proj_bias']
    p_model_model_decoder_layers_5_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_5_self_attn_out_proj_weight']
    p_model_model_decoder_layers_5_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_5_self_attn_out_proj_bias']
    p_model_model_decoder_layers_5_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_5_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_5_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_5_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_5_fc1_weight = ph['p_model_model_decoder_layers_5_fc1_weight']
    p_model_model_decoder_layers_5_fc1_bias = ph['p_model_model_decoder_layers_5_fc1_bias']
    p_model_model_decoder_layers_5_fc2_weight = ph['p_model_model_decoder_layers_5_fc2_weight']
    p_model_model_decoder_layers_5_fc2_bias = ph['p_model_model_decoder_layers_5_fc2_bias']
    p_model_model_decoder_layers_5_final_layer_norm_weight = ph['p_model_model_decoder_layers_5_final_layer_norm_weight']
    p_model_model_decoder_layers_5_final_layer_norm_bias = ph['p_model_model_decoder_layers_5_final_layer_norm_bias']
    p_model_model_decoder_layers_6_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_6_self_attn_q_proj_weight']
    p_model_model_decoder_layers_6_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_6_self_attn_q_proj_bias']
    p_model_model_decoder_layers_6_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_6_self_attn_k_proj_weight']
    p_model_model_decoder_layers_6_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_6_self_attn_k_proj_bias']
    p_model_model_decoder_layers_6_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_6_self_attn_v_proj_weight']
    p_model_model_decoder_layers_6_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_6_self_attn_v_proj_bias']
    p_model_model_decoder_layers_6_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_6_self_attn_out_proj_weight']
    p_model_model_decoder_layers_6_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_6_self_attn_out_proj_bias']
    p_model_model_decoder_layers_6_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_6_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_6_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_6_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_6_fc1_weight = ph['p_model_model_decoder_layers_6_fc1_weight']
    p_model_model_decoder_layers_6_fc1_bias = ph['p_model_model_decoder_layers_6_fc1_bias']
    p_model_model_decoder_layers_6_fc2_weight = ph['p_model_model_decoder_layers_6_fc2_weight']
    p_model_model_decoder_layers_6_fc2_bias = ph['p_model_model_decoder_layers_6_fc2_bias']
    p_model_model_decoder_layers_6_final_layer_norm_weight = ph['p_model_model_decoder_layers_6_final_layer_norm_weight']
    p_model_model_decoder_layers_6_final_layer_norm_bias = ph['p_model_model_decoder_layers_6_final_layer_norm_bias']
    p_model_model_decoder_layers_7_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_7_self_attn_q_proj_weight']
    p_model_model_decoder_layers_7_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_7_self_attn_q_proj_bias']
    p_model_model_decoder_layers_7_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_7_self_attn_k_proj_weight']
    p_model_model_decoder_layers_7_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_7_self_attn_k_proj_bias']
    p_model_model_decoder_layers_7_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_7_self_attn_v_proj_weight']
    p_model_model_decoder_layers_7_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_7_self_attn_v_proj_bias']
    p_model_model_decoder_layers_7_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_7_self_attn_out_proj_weight']
    p_model_model_decoder_layers_7_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_7_self_attn_out_proj_bias']
    p_model_model_decoder_layers_7_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_7_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_7_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_7_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_7_fc1_weight = ph['p_model_model_decoder_layers_7_fc1_weight']
    p_model_model_decoder_layers_7_fc1_bias = ph['p_model_model_decoder_layers_7_fc1_bias']
    p_model_model_decoder_layers_7_fc2_weight = ph['p_model_model_decoder_layers_7_fc2_weight']
    p_model_model_decoder_layers_7_fc2_bias = ph['p_model_model_decoder_layers_7_fc2_bias']
    p_model_model_decoder_layers_7_final_layer_norm_weight = ph['p_model_model_decoder_layers_7_final_layer_norm_weight']
    p_model_model_decoder_layers_7_final_layer_norm_bias = ph['p_model_model_decoder_layers_7_final_layer_norm_bias']
    p_model_model_decoder_layers_8_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_8_self_attn_q_proj_weight']
    p_model_model_decoder_layers_8_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_8_self_attn_q_proj_bias']
    p_model_model_decoder_layers_8_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_8_self_attn_k_proj_weight']
    p_model_model_decoder_layers_8_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_8_self_attn_k_proj_bias']
    p_model_model_decoder_layers_8_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_8_self_attn_v_proj_weight']
    p_model_model_decoder_layers_8_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_8_self_attn_v_proj_bias']
    p_model_model_decoder_layers_8_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_8_self_attn_out_proj_weight']
    p_model_model_decoder_layers_8_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_8_self_attn_out_proj_bias']
    p_model_model_decoder_layers_8_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_8_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_8_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_8_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_8_fc1_weight = ph['p_model_model_decoder_layers_8_fc1_weight']
    p_model_model_decoder_layers_8_fc1_bias = ph['p_model_model_decoder_layers_8_fc1_bias']
    p_model_model_decoder_layers_8_fc2_weight = ph['p_model_model_decoder_layers_8_fc2_weight']
    p_model_model_decoder_layers_8_fc2_bias = ph['p_model_model_decoder_layers_8_fc2_bias']
    p_model_model_decoder_layers_8_final_layer_norm_weight = ph['p_model_model_decoder_layers_8_final_layer_norm_weight']
    p_model_model_decoder_layers_8_final_layer_norm_bias = ph['p_model_model_decoder_layers_8_final_layer_norm_bias']
    p_model_model_decoder_layers_9_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_9_self_attn_q_proj_weight']
    p_model_model_decoder_layers_9_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_9_self_attn_q_proj_bias']
    p_model_model_decoder_layers_9_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_9_self_attn_k_proj_weight']
    p_model_model_decoder_layers_9_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_9_self_attn_k_proj_bias']
    p_model_model_decoder_layers_9_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_9_self_attn_v_proj_weight']
    p_model_model_decoder_layers_9_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_9_self_attn_v_proj_bias']
    p_model_model_decoder_layers_9_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_9_self_attn_out_proj_weight']
    p_model_model_decoder_layers_9_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_9_self_attn_out_proj_bias']
    p_model_model_decoder_layers_9_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_9_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_9_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_9_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_9_fc1_weight = ph['p_model_model_decoder_layers_9_fc1_weight']
    p_model_model_decoder_layers_9_fc1_bias = ph['p_model_model_decoder_layers_9_fc1_bias']
    p_model_model_decoder_layers_9_fc2_weight = ph['p_model_model_decoder_layers_9_fc2_weight']
    p_model_model_decoder_layers_9_fc2_bias = ph['p_model_model_decoder_layers_9_fc2_bias']
    p_model_model_decoder_layers_9_final_layer_norm_weight = ph['p_model_model_decoder_layers_9_final_layer_norm_weight']
    p_model_model_decoder_layers_9_final_layer_norm_bias = ph['p_model_model_decoder_layers_9_final_layer_norm_bias']
    p_model_model_decoder_layers_10_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_10_self_attn_q_proj_weight']
    p_model_model_decoder_layers_10_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_10_self_attn_q_proj_bias']
    p_model_model_decoder_layers_10_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_10_self_attn_k_proj_weight']
    p_model_model_decoder_layers_10_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_10_self_attn_k_proj_bias']
    p_model_model_decoder_layers_10_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_10_self_attn_v_proj_weight']
    p_model_model_decoder_layers_10_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_10_self_attn_v_proj_bias']
    p_model_model_decoder_layers_10_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_10_self_attn_out_proj_weight']
    p_model_model_decoder_layers_10_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_10_self_attn_out_proj_bias']
    p_model_model_decoder_layers_10_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_10_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_10_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_10_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_10_fc1_weight = ph['p_model_model_decoder_layers_10_fc1_weight']
    p_model_model_decoder_layers_10_fc1_bias = ph['p_model_model_decoder_layers_10_fc1_bias']
    p_model_model_decoder_layers_10_fc2_weight = ph['p_model_model_decoder_layers_10_fc2_weight']
    p_model_model_decoder_layers_10_fc2_bias = ph['p_model_model_decoder_layers_10_fc2_bias']
    p_model_model_decoder_layers_10_final_layer_norm_weight = ph['p_model_model_decoder_layers_10_final_layer_norm_weight']
    p_model_model_decoder_layers_10_final_layer_norm_bias = ph['p_model_model_decoder_layers_10_final_layer_norm_bias']
    p_model_model_decoder_layers_11_self_attn_q_proj_weight = ph['p_model_model_decoder_layers_11_self_attn_q_proj_weight']
    p_model_model_decoder_layers_11_self_attn_q_proj_bias = ph['p_model_model_decoder_layers_11_self_attn_q_proj_bias']
    p_model_model_decoder_layers_11_self_attn_k_proj_weight = ph['p_model_model_decoder_layers_11_self_attn_k_proj_weight']
    p_model_model_decoder_layers_11_self_attn_k_proj_bias = ph['p_model_model_decoder_layers_11_self_attn_k_proj_bias']
    p_model_model_decoder_layers_11_self_attn_v_proj_weight = ph['p_model_model_decoder_layers_11_self_attn_v_proj_weight']
    p_model_model_decoder_layers_11_self_attn_v_proj_bias = ph['p_model_model_decoder_layers_11_self_attn_v_proj_bias']
    p_model_model_decoder_layers_11_self_attn_out_proj_weight = ph['p_model_model_decoder_layers_11_self_attn_out_proj_weight']
    p_model_model_decoder_layers_11_self_attn_out_proj_bias = ph['p_model_model_decoder_layers_11_self_attn_out_proj_bias']
    p_model_model_decoder_layers_11_self_attn_layer_norm_weight = ph['p_model_model_decoder_layers_11_self_attn_layer_norm_weight']
    p_model_model_decoder_layers_11_self_attn_layer_norm_bias = ph['p_model_model_decoder_layers_11_self_attn_layer_norm_bias']
    p_model_model_decoder_layers_11_fc1_weight = ph['p_model_model_decoder_layers_11_fc1_weight']
    p_model_model_decoder_layers_11_fc1_bias = ph['p_model_model_decoder_layers_11_fc1_bias']
    p_model_model_decoder_layers_11_fc2_weight = ph['p_model_model_decoder_layers_11_fc2_weight']
    p_model_model_decoder_layers_11_fc2_bias = ph['p_model_model_decoder_layers_11_fc2_bias']
    p_model_model_decoder_layers_11_final_layer_norm_weight = ph['p_model_model_decoder_layers_11_final_layer_norm_weight']
    p_model_model_decoder_layers_11_final_layer_norm_bias = ph['p_model_model_decoder_layers_11_final_layer_norm_bias']
    p_model_lm_head_weight = ph['p_model_lm_head_weight']
    x = ph['x']
    view = torch.ops.aten.view.default(x, [-1, 1023])
    embedding = torch.ops.aten.embedding.default(p_model_lm_head_weight, view, 1)
    mul = torch.ops.aten.mul.Tensor(embedding, 1.0)
    arange = torch.ops.aten.arange.start(0, 1023, device=device(type='cuda', index=0), pin_memory=False)
    full = torch.ops.aten.full.default([1023, 1024], -3.4028234663852886e+38, dtype=torch.float32, device=device(type='cuda', index=0), pin_memory=False)
    triu = torch.ops.aten.triu.default(full, 1)
    arange_1 = torch.ops.aten.arange.default(1024, device=device(type='cuda', index=0), pin_memory=False)
    reshape = torch.ops.aten.reshape.default(arange, [-1, 1])
    gt = torch.ops.aten.gt.Tensor(arange_1, reshape)
    mul_ = torch.ops.aten.mul_.Tensor(triu, gt)
    unsqueeze = torch.ops.aten.unsqueeze.default(mul_, 0)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, 1)
    slice_1 = torch.ops.aten.slice.Tensor(unsqueeze_1, 2, 0, 9223372036854775807)
    slice_2 = torch.ops.aten.slice.Tensor(slice_1, 3, 0, 9223372036854775807)
    expand = torch.ops.aten.expand.default(slice_2, [1, 1, -1, -1])
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(arange, 0)
    add = torch.ops.aten.add.Tensor(unsqueeze_2, 2)
    embedding_1 = torch.ops.aten.embedding.default(p_model_model_decoder_embed_positions_weight, add)
    to = torch.ops.aten.to.dtype_layout(embedding_1, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    add_1 = torch.ops.aten.add.Tensor(mul, to)
    layer_norm = torch.ops.aten.layer_norm.default(add_1, [1024], p_model_model_decoder_layernorm_embedding_weight, p_model_model_decoder_layernorm_embedding_bias)
    dropout = torch.ops.aten.dropout.default(layer_norm, 0.1, False)
    linear = torch.ops.aten.linear.default(dropout, p_model_model_decoder_layers_0_self_attn_q_proj_weight, p_model_model_decoder_layers_0_self_attn_q_proj_bias)
    view_1 = torch.ops.aten.view.default(linear, [1, -1, 16, 64])
    transpose = torch.ops.aten.transpose.int(view_1, 1, 2)
    linear_1 = torch.ops.aten.linear.default(dropout, p_model_model_decoder_layers_0_self_attn_k_proj_weight, p_model_model_decoder_layers_0_self_attn_k_proj_bias)
    linear_2 = torch.ops.aten.linear.default(dropout, p_model_model_decoder_layers_0_self_attn_v_proj_weight, p_model_model_decoder_layers_0_self_attn_v_proj_bias)
    view_2 = torch.ops.aten.view.default(linear_1, [1, -1, 16, 64])
    transpose_1 = torch.ops.aten.transpose.int(view_2, 1, 2)
    view_3 = torch.ops.aten.view.default(linear_2, [1, -1, 16, 64])
    transpose_2 = torch.ops.aten.transpose.int(view_3, 1, 2)
    slice_3 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_4 = torch.ops.aten.slice.Tensor(slice_3, 1, 0, 9223372036854775807)
    slice_5 = torch.ops.aten.slice.Tensor(slice_4, 2, 0, 9223372036854775807)
    slice_6 = torch.ops.aten.slice.Tensor(slice_5, 3, 0, 1023)
    contiguous = torch.ops.aten.contiguous.default(transpose)
    contiguous_1 = torch.ops.aten.contiguous.default(transpose_1)
    contiguous_2 = torch.ops.aten.contiguous.default(transpose_2)
    scaled_dot_product_attention = torch.ops.aten.scaled_dot_product_attention.default(contiguous, contiguous_1, contiguous_2, slice_6)
    transpose_3 = torch.ops.aten.transpose.int(scaled_dot_product_attention, 1, 2)
    view_4 = torch.ops.aten.view.default(transpose_3, [1, 1023, 1024])
    linear_3 = torch.ops.aten.linear.default(view_4, p_model_model_decoder_layers_0_self_attn_out_proj_weight, p_model_model_decoder_layers_0_self_attn_out_proj_bias)
    dropout_1 = torch.ops.aten.dropout.default(linear_3, 0.1, False)
    add_2 = torch.ops.aten.add.Tensor(dropout, dropout_1)
    layer_norm_1 = torch.ops.aten.layer_norm.default(add_2, [1024], p_model_model_decoder_layers_0_self_attn_layer_norm_weight, p_model_model_decoder_layers_0_self_attn_layer_norm_bias)
    linear_4 = torch.ops.aten.linear.default(layer_norm_1, p_model_model_decoder_layers_0_fc1_weight, p_model_model_decoder_layers_0_fc1_bias)
    gelu = torch.ops.aten.gelu.default(linear_4)
    dropout_2 = torch.ops.aten.dropout.default(gelu, 0.1, False)
    linear_5 = torch.ops.aten.linear.default(dropout_2, p_model_model_decoder_layers_0_fc2_weight, p_model_model_decoder_layers_0_fc2_bias)
    dropout_3 = torch.ops.aten.dropout.default(linear_5, 0.1, False)
    add_3 = torch.ops.aten.add.Tensor(layer_norm_1, dropout_3)
    layer_norm_2 = torch.ops.aten.layer_norm.default(add_3, [1024], p_model_model_decoder_layers_0_final_layer_norm_weight, p_model_model_decoder_layers_0_final_layer_norm_bias)
    linear_6 = torch.ops.aten.linear.default(layer_norm_2, p_model_model_decoder_layers_1_self_attn_q_proj_weight, p_model_model_decoder_layers_1_self_attn_q_proj_bias)
    view_5 = torch.ops.aten.view.default(linear_6, [1, -1, 16, 64])
    transpose_4 = torch.ops.aten.transpose.int(view_5, 1, 2)
    linear_7 = torch.ops.aten.linear.default(layer_norm_2, p_model_model_decoder_layers_1_self_attn_k_proj_weight, p_model_model_decoder_layers_1_self_attn_k_proj_bias)
    linear_8 = torch.ops.aten.linear.default(layer_norm_2, p_model_model_decoder_layers_1_self_attn_v_proj_weight, p_model_model_decoder_layers_1_self_attn_v_proj_bias)
    view_6 = torch.ops.aten.view.default(linear_7, [1, -1, 16, 64])
    transpose_5 = torch.ops.aten.transpose.int(view_6, 1, 2)
    view_7 = torch.ops.aten.view.default(linear_8, [1, -1, 16, 64])
    transpose_6 = torch.ops.aten.transpose.int(view_7, 1, 2)
    slice_7 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_8 = torch.ops.aten.slice.Tensor(slice_7, 1, 0, 9223372036854775807)
    slice_9 = torch.ops.aten.slice.Tensor(slice_8, 2, 0, 9223372036854775807)
    slice_10 = torch.ops.aten.slice.Tensor(slice_9, 3, 0, 1023)
    contiguous_3 = torch.ops.aten.contiguous.default(transpose_4)
    contiguous_4 = torch.ops.aten.contiguous.default(transpose_5)
    contiguous_5 = torch.ops.aten.contiguous.default(transpose_6)
    scaled_dot_product_attention_1 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_3, contiguous_4, contiguous_5, slice_10)
    transpose_7 = torch.ops.aten.transpose.int(scaled_dot_product_attention_1, 1, 2)
    view_8 = torch.ops.aten.view.default(transpose_7, [1, 1023, 1024])
    linear_9 = torch.ops.aten.linear.default(view_8, p_model_model_decoder_layers_1_self_attn_out_proj_weight, p_model_model_decoder_layers_1_self_attn_out_proj_bias)
    dropout_4 = torch.ops.aten.dropout.default(linear_9, 0.1, False)
    add_4 = torch.ops.aten.add.Tensor(layer_norm_2, dropout_4)
    layer_norm_3 = torch.ops.aten.layer_norm.default(add_4, [1024], p_model_model_decoder_layers_1_self_attn_layer_norm_weight, p_model_model_decoder_layers_1_self_attn_layer_norm_bias)
    linear_10 = torch.ops.aten.linear.default(layer_norm_3, p_model_model_decoder_layers_1_fc1_weight, p_model_model_decoder_layers_1_fc1_bias)
    gelu_1 = torch.ops.aten.gelu.default(linear_10)
    dropout_5 = torch.ops.aten.dropout.default(gelu_1, 0.1, False)
    linear_11 = torch.ops.aten.linear.default(dropout_5, p_model_model_decoder_layers_1_fc2_weight, p_model_model_decoder_layers_1_fc2_bias)
    dropout_6 = torch.ops.aten.dropout.default(linear_11, 0.1, False)
    add_5 = torch.ops.aten.add.Tensor(layer_norm_3, dropout_6)
    layer_norm_4 = torch.ops.aten.layer_norm.default(add_5, [1024], p_model_model_decoder_layers_1_final_layer_norm_weight, p_model_model_decoder_layers_1_final_layer_norm_bias)
    linear_12 = torch.ops.aten.linear.default(layer_norm_4, p_model_model_decoder_layers_2_self_attn_q_proj_weight, p_model_model_decoder_layers_2_self_attn_q_proj_bias)
    view_9 = torch.ops.aten.view.default(linear_12, [1, -1, 16, 64])
    transpose_8 = torch.ops.aten.transpose.int(view_9, 1, 2)
    linear_13 = torch.ops.aten.linear.default(layer_norm_4, p_model_model_decoder_layers_2_self_attn_k_proj_weight, p_model_model_decoder_layers_2_self_attn_k_proj_bias)
    linear_14 = torch.ops.aten.linear.default(layer_norm_4, p_model_model_decoder_layers_2_self_attn_v_proj_weight, p_model_model_decoder_layers_2_self_attn_v_proj_bias)
    view_10 = torch.ops.aten.view.default(linear_13, [1, -1, 16, 64])
    transpose_9 = torch.ops.aten.transpose.int(view_10, 1, 2)
    view_11 = torch.ops.aten.view.default(linear_14, [1, -1, 16, 64])
    transpose_10 = torch.ops.aten.transpose.int(view_11, 1, 2)
    slice_11 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_12 = torch.ops.aten.slice.Tensor(slice_11, 1, 0, 9223372036854775807)
    slice_13 = torch.ops.aten.slice.Tensor(slice_12, 2, 0, 9223372036854775807)
    slice_14 = torch.ops.aten.slice.Tensor(slice_13, 3, 0, 1023)
    contiguous_6 = torch.ops.aten.contiguous.default(transpose_8)
    contiguous_7 = torch.ops.aten.contiguous.default(transpose_9)
    contiguous_8 = torch.ops.aten.contiguous.default(transpose_10)
    scaled_dot_product_attention_2 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_6, contiguous_7, contiguous_8, slice_14)
    transpose_11 = torch.ops.aten.transpose.int(scaled_dot_product_attention_2, 1, 2)
    view_12 = torch.ops.aten.view.default(transpose_11, [1, 1023, 1024])
    linear_15 = torch.ops.aten.linear.default(view_12, p_model_model_decoder_layers_2_self_attn_out_proj_weight, p_model_model_decoder_layers_2_self_attn_out_proj_bias)
    dropout_7 = torch.ops.aten.dropout.default(linear_15, 0.1, False)
    add_6 = torch.ops.aten.add.Tensor(layer_norm_4, dropout_7)
    layer_norm_5 = torch.ops.aten.layer_norm.default(add_6, [1024], p_model_model_decoder_layers_2_self_attn_layer_norm_weight, p_model_model_decoder_layers_2_self_attn_layer_norm_bias)
    linear_16 = torch.ops.aten.linear.default(layer_norm_5, p_model_model_decoder_layers_2_fc1_weight, p_model_model_decoder_layers_2_fc1_bias)
    gelu_2 = torch.ops.aten.gelu.default(linear_16)
    dropout_8 = torch.ops.aten.dropout.default(gelu_2, 0.1, False)
    linear_17 = torch.ops.aten.linear.default(dropout_8, p_model_model_decoder_layers_2_fc2_weight, p_model_model_decoder_layers_2_fc2_bias)
    dropout_9 = torch.ops.aten.dropout.default(linear_17, 0.1, False)
    add_7 = torch.ops.aten.add.Tensor(layer_norm_5, dropout_9)
    layer_norm_6 = torch.ops.aten.layer_norm.default(add_7, [1024], p_model_model_decoder_layers_2_final_layer_norm_weight, p_model_model_decoder_layers_2_final_layer_norm_bias)
    linear_18 = torch.ops.aten.linear.default(layer_norm_6, p_model_model_decoder_layers_3_self_attn_q_proj_weight, p_model_model_decoder_layers_3_self_attn_q_proj_bias)
    view_13 = torch.ops.aten.view.default(linear_18, [1, -1, 16, 64])
    transpose_12 = torch.ops.aten.transpose.int(view_13, 1, 2)
    linear_19 = torch.ops.aten.linear.default(layer_norm_6, p_model_model_decoder_layers_3_self_attn_k_proj_weight, p_model_model_decoder_layers_3_self_attn_k_proj_bias)
    linear_20 = torch.ops.aten.linear.default(layer_norm_6, p_model_model_decoder_layers_3_self_attn_v_proj_weight, p_model_model_decoder_layers_3_self_attn_v_proj_bias)
    view_14 = torch.ops.aten.view.default(linear_19, [1, -1, 16, 64])
    transpose_13 = torch.ops.aten.transpose.int(view_14, 1, 2)
    view_15 = torch.ops.aten.view.default(linear_20, [1, -1, 16, 64])
    transpose_14 = torch.ops.aten.transpose.int(view_15, 1, 2)
    slice_15 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_16 = torch.ops.aten.slice.Tensor(slice_15, 1, 0, 9223372036854775807)
    slice_17 = torch.ops.aten.slice.Tensor(slice_16, 2, 0, 9223372036854775807)
    slice_18 = torch.ops.aten.slice.Tensor(slice_17, 3, 0, 1023)
    contiguous_9 = torch.ops.aten.contiguous.default(transpose_12)
    contiguous_10 = torch.ops.aten.contiguous.default(transpose_13)
    contiguous_11 = torch.ops.aten.contiguous.default(transpose_14)
    scaled_dot_product_attention_3 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_9, contiguous_10, contiguous_11, slice_18)
    transpose_15 = torch.ops.aten.transpose.int(scaled_dot_product_attention_3, 1, 2)
    view_16 = torch.ops.aten.view.default(transpose_15, [1, 1023, 1024])
    linear_21 = torch.ops.aten.linear.default(view_16, p_model_model_decoder_layers_3_self_attn_out_proj_weight, p_model_model_decoder_layers_3_self_attn_out_proj_bias)
    dropout_10 = torch.ops.aten.dropout.default(linear_21, 0.1, False)
    add_8 = torch.ops.aten.add.Tensor(layer_norm_6, dropout_10)
    layer_norm_7 = torch.ops.aten.layer_norm.default(add_8, [1024], p_model_model_decoder_layers_3_self_attn_layer_norm_weight, p_model_model_decoder_layers_3_self_attn_layer_norm_bias)
    linear_22 = torch.ops.aten.linear.default(layer_norm_7, p_model_model_decoder_layers_3_fc1_weight, p_model_model_decoder_layers_3_fc1_bias)
    gelu_3 = torch.ops.aten.gelu.default(linear_22)
    dropout_11 = torch.ops.aten.dropout.default(gelu_3, 0.1, False)
    linear_23 = torch.ops.aten.linear.default(dropout_11, p_model_model_decoder_layers_3_fc2_weight, p_model_model_decoder_layers_3_fc2_bias)
    dropout_12 = torch.ops.aten.dropout.default(linear_23, 0.1, False)
    add_9 = torch.ops.aten.add.Tensor(layer_norm_7, dropout_12)
    layer_norm_8 = torch.ops.aten.layer_norm.default(add_9, [1024], p_model_model_decoder_layers_3_final_layer_norm_weight, p_model_model_decoder_layers_3_final_layer_norm_bias)
    linear_24 = torch.ops.aten.linear.default(layer_norm_8, p_model_model_decoder_layers_4_self_attn_q_proj_weight, p_model_model_decoder_layers_4_self_attn_q_proj_bias)
    view_17 = torch.ops.aten.view.default(linear_24, [1, -1, 16, 64])
    transpose_16 = torch.ops.aten.transpose.int(view_17, 1, 2)
    linear_25 = torch.ops.aten.linear.default(layer_norm_8, p_model_model_decoder_layers_4_self_attn_k_proj_weight, p_model_model_decoder_layers_4_self_attn_k_proj_bias)
    linear_26 = torch.ops.aten.linear.default(layer_norm_8, p_model_model_decoder_layers_4_self_attn_v_proj_weight, p_model_model_decoder_layers_4_self_attn_v_proj_bias)
    view_18 = torch.ops.aten.view.default(linear_25, [1, -1, 16, 64])
    transpose_17 = torch.ops.aten.transpose.int(view_18, 1, 2)
    view_19 = torch.ops.aten.view.default(linear_26, [1, -1, 16, 64])
    transpose_18 = torch.ops.aten.transpose.int(view_19, 1, 2)
    slice_19 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_20 = torch.ops.aten.slice.Tensor(slice_19, 1, 0, 9223372036854775807)
    slice_21 = torch.ops.aten.slice.Tensor(slice_20, 2, 0, 9223372036854775807)
    slice_22 = torch.ops.aten.slice.Tensor(slice_21, 3, 0, 1023)
    contiguous_12 = torch.ops.aten.contiguous.default(transpose_16)
    contiguous_13 = torch.ops.aten.contiguous.default(transpose_17)
    contiguous_14 = torch.ops.aten.contiguous.default(transpose_18)
    scaled_dot_product_attention_4 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_12, contiguous_13, contiguous_14, slice_22)
    transpose_19 = torch.ops.aten.transpose.int(scaled_dot_product_attention_4, 1, 2)
    view_20 = torch.ops.aten.view.default(transpose_19, [1, 1023, 1024])
    linear_27 = torch.ops.aten.linear.default(view_20, p_model_model_decoder_layers_4_self_attn_out_proj_weight, p_model_model_decoder_layers_4_self_attn_out_proj_bias)
    dropout_13 = torch.ops.aten.dropout.default(linear_27, 0.1, False)
    add_10 = torch.ops.aten.add.Tensor(layer_norm_8, dropout_13)
    layer_norm_9 = torch.ops.aten.layer_norm.default(add_10, [1024], p_model_model_decoder_layers_4_self_attn_layer_norm_weight, p_model_model_decoder_layers_4_self_attn_layer_norm_bias)
    linear_28 = torch.ops.aten.linear.default(layer_norm_9, p_model_model_decoder_layers_4_fc1_weight, p_model_model_decoder_layers_4_fc1_bias)
    gelu_4 = torch.ops.aten.gelu.default(linear_28)
    dropout_14 = torch.ops.aten.dropout.default(gelu_4, 0.1, False)
    linear_29 = torch.ops.aten.linear.default(dropout_14, p_model_model_decoder_layers_4_fc2_weight, p_model_model_decoder_layers_4_fc2_bias)
    dropout_15 = torch.ops.aten.dropout.default(linear_29, 0.1, False)
    add_11 = torch.ops.aten.add.Tensor(layer_norm_9, dropout_15)
    layer_norm_10 = torch.ops.aten.layer_norm.default(add_11, [1024], p_model_model_decoder_layers_4_final_layer_norm_weight, p_model_model_decoder_layers_4_final_layer_norm_bias)
    linear_30 = torch.ops.aten.linear.default(layer_norm_10, p_model_model_decoder_layers_5_self_attn_q_proj_weight, p_model_model_decoder_layers_5_self_attn_q_proj_bias)
    view_21 = torch.ops.aten.view.default(linear_30, [1, -1, 16, 64])
    transpose_20 = torch.ops.aten.transpose.int(view_21, 1, 2)
    linear_31 = torch.ops.aten.linear.default(layer_norm_10, p_model_model_decoder_layers_5_self_attn_k_proj_weight, p_model_model_decoder_layers_5_self_attn_k_proj_bias)
    linear_32 = torch.ops.aten.linear.default(layer_norm_10, p_model_model_decoder_layers_5_self_attn_v_proj_weight, p_model_model_decoder_layers_5_self_attn_v_proj_bias)
    view_22 = torch.ops.aten.view.default(linear_31, [1, -1, 16, 64])
    transpose_21 = torch.ops.aten.transpose.int(view_22, 1, 2)
    view_23 = torch.ops.aten.view.default(linear_32, [1, -1, 16, 64])
    transpose_22 = torch.ops.aten.transpose.int(view_23, 1, 2)
    slice_23 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_24 = torch.ops.aten.slice.Tensor(slice_23, 1, 0, 9223372036854775807)
    slice_25 = torch.ops.aten.slice.Tensor(slice_24, 2, 0, 9223372036854775807)
    slice_26 = torch.ops.aten.slice.Tensor(slice_25, 3, 0, 1023)
    contiguous_15 = torch.ops.aten.contiguous.default(transpose_20)
    contiguous_16 = torch.ops.aten.contiguous.default(transpose_21)
    contiguous_17 = torch.ops.aten.contiguous.default(transpose_22)
    scaled_dot_product_attention_5 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_15, contiguous_16, contiguous_17, slice_26)
    transpose_23 = torch.ops.aten.transpose.int(scaled_dot_product_attention_5, 1, 2)
    view_24 = torch.ops.aten.view.default(transpose_23, [1, 1023, 1024])
    linear_33 = torch.ops.aten.linear.default(view_24, p_model_model_decoder_layers_5_self_attn_out_proj_weight, p_model_model_decoder_layers_5_self_attn_out_proj_bias)
    dropout_16 = torch.ops.aten.dropout.default(linear_33, 0.1, False)
    add_12 = torch.ops.aten.add.Tensor(layer_norm_10, dropout_16)
    layer_norm_11 = torch.ops.aten.layer_norm.default(add_12, [1024], p_model_model_decoder_layers_5_self_attn_layer_norm_weight, p_model_model_decoder_layers_5_self_attn_layer_norm_bias)
    linear_34 = torch.ops.aten.linear.default(layer_norm_11, p_model_model_decoder_layers_5_fc1_weight, p_model_model_decoder_layers_5_fc1_bias)
    gelu_5 = torch.ops.aten.gelu.default(linear_34)
    dropout_17 = torch.ops.aten.dropout.default(gelu_5, 0.1, False)
    linear_35 = torch.ops.aten.linear.default(dropout_17, p_model_model_decoder_layers_5_fc2_weight, p_model_model_decoder_layers_5_fc2_bias)
    dropout_18 = torch.ops.aten.dropout.default(linear_35, 0.1, False)
    add_13 = torch.ops.aten.add.Tensor(layer_norm_11, dropout_18)
    layer_norm_12 = torch.ops.aten.layer_norm.default(add_13, [1024], p_model_model_decoder_layers_5_final_layer_norm_weight, p_model_model_decoder_layers_5_final_layer_norm_bias)
    linear_36 = torch.ops.aten.linear.default(layer_norm_12, p_model_model_decoder_layers_6_self_attn_q_proj_weight, p_model_model_decoder_layers_6_self_attn_q_proj_bias)
    view_25 = torch.ops.aten.view.default(linear_36, [1, -1, 16, 64])
    transpose_24 = torch.ops.aten.transpose.int(view_25, 1, 2)
    linear_37 = torch.ops.aten.linear.default(layer_norm_12, p_model_model_decoder_layers_6_self_attn_k_proj_weight, p_model_model_decoder_layers_6_self_attn_k_proj_bias)
    linear_38 = torch.ops.aten.linear.default(layer_norm_12, p_model_model_decoder_layers_6_self_attn_v_proj_weight, p_model_model_decoder_layers_6_self_attn_v_proj_bias)
    view_26 = torch.ops.aten.view.default(linear_37, [1, -1, 16, 64])
    transpose_25 = torch.ops.aten.transpose.int(view_26, 1, 2)
    view_27 = torch.ops.aten.view.default(linear_38, [1, -1, 16, 64])
    transpose_26 = torch.ops.aten.transpose.int(view_27, 1, 2)
    slice_27 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_28 = torch.ops.aten.slice.Tensor(slice_27, 1, 0, 9223372036854775807)
    slice_29 = torch.ops.aten.slice.Tensor(slice_28, 2, 0, 9223372036854775807)
    slice_30 = torch.ops.aten.slice.Tensor(slice_29, 3, 0, 1023)
    contiguous_18 = torch.ops.aten.contiguous.default(transpose_24)
    contiguous_19 = torch.ops.aten.contiguous.default(transpose_25)
    contiguous_20 = torch.ops.aten.contiguous.default(transpose_26)
    scaled_dot_product_attention_6 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_18, contiguous_19, contiguous_20, slice_30)
    transpose_27 = torch.ops.aten.transpose.int(scaled_dot_product_attention_6, 1, 2)
    view_28 = torch.ops.aten.view.default(transpose_27, [1, 1023, 1024])
    linear_39 = torch.ops.aten.linear.default(view_28, p_model_model_decoder_layers_6_self_attn_out_proj_weight, p_model_model_decoder_layers_6_self_attn_out_proj_bias)
    dropout_19 = torch.ops.aten.dropout.default(linear_39, 0.1, False)
    add_14 = torch.ops.aten.add.Tensor(layer_norm_12, dropout_19)
    layer_norm_13 = torch.ops.aten.layer_norm.default(add_14, [1024], p_model_model_decoder_layers_6_self_attn_layer_norm_weight, p_model_model_decoder_layers_6_self_attn_layer_norm_bias)
    linear_40 = torch.ops.aten.linear.default(layer_norm_13, p_model_model_decoder_layers_6_fc1_weight, p_model_model_decoder_layers_6_fc1_bias)
    gelu_6 = torch.ops.aten.gelu.default(linear_40)
    dropout_20 = torch.ops.aten.dropout.default(gelu_6, 0.1, False)
    linear_41 = torch.ops.aten.linear.default(dropout_20, p_model_model_decoder_layers_6_fc2_weight, p_model_model_decoder_layers_6_fc2_bias)
    dropout_21 = torch.ops.aten.dropout.default(linear_41, 0.1, False)
    add_15 = torch.ops.aten.add.Tensor(layer_norm_13, dropout_21)
    layer_norm_14 = torch.ops.aten.layer_norm.default(add_15, [1024], p_model_model_decoder_layers_6_final_layer_norm_weight, p_model_model_decoder_layers_6_final_layer_norm_bias)
    linear_42 = torch.ops.aten.linear.default(layer_norm_14, p_model_model_decoder_layers_7_self_attn_q_proj_weight, p_model_model_decoder_layers_7_self_attn_q_proj_bias)
    view_29 = torch.ops.aten.view.default(linear_42, [1, -1, 16, 64])
    transpose_28 = torch.ops.aten.transpose.int(view_29, 1, 2)
    linear_43 = torch.ops.aten.linear.default(layer_norm_14, p_model_model_decoder_layers_7_self_attn_k_proj_weight, p_model_model_decoder_layers_7_self_attn_k_proj_bias)
    linear_44 = torch.ops.aten.linear.default(layer_norm_14, p_model_model_decoder_layers_7_self_attn_v_proj_weight, p_model_model_decoder_layers_7_self_attn_v_proj_bias)
    view_30 = torch.ops.aten.view.default(linear_43, [1, -1, 16, 64])
    transpose_29 = torch.ops.aten.transpose.int(view_30, 1, 2)
    view_31 = torch.ops.aten.view.default(linear_44, [1, -1, 16, 64])
    transpose_30 = torch.ops.aten.transpose.int(view_31, 1, 2)
    slice_31 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_32 = torch.ops.aten.slice.Tensor(slice_31, 1, 0, 9223372036854775807)
    slice_33 = torch.ops.aten.slice.Tensor(slice_32, 2, 0, 9223372036854775807)
    slice_34 = torch.ops.aten.slice.Tensor(slice_33, 3, 0, 1023)
    contiguous_21 = torch.ops.aten.contiguous.default(transpose_28)
    contiguous_22 = torch.ops.aten.contiguous.default(transpose_29)
    contiguous_23 = torch.ops.aten.contiguous.default(transpose_30)
    scaled_dot_product_attention_7 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_21, contiguous_22, contiguous_23, slice_34)
    transpose_31 = torch.ops.aten.transpose.int(scaled_dot_product_attention_7, 1, 2)
    view_32 = torch.ops.aten.view.default(transpose_31, [1, 1023, 1024])
    linear_45 = torch.ops.aten.linear.default(view_32, p_model_model_decoder_layers_7_self_attn_out_proj_weight, p_model_model_decoder_layers_7_self_attn_out_proj_bias)
    dropout_22 = torch.ops.aten.dropout.default(linear_45, 0.1, False)
    add_16 = torch.ops.aten.add.Tensor(layer_norm_14, dropout_22)
    layer_norm_15 = torch.ops.aten.layer_norm.default(add_16, [1024], p_model_model_decoder_layers_7_self_attn_layer_norm_weight, p_model_model_decoder_layers_7_self_attn_layer_norm_bias)
    linear_46 = torch.ops.aten.linear.default(layer_norm_15, p_model_model_decoder_layers_7_fc1_weight, p_model_model_decoder_layers_7_fc1_bias)
    gelu_7 = torch.ops.aten.gelu.default(linear_46)
    dropout_23 = torch.ops.aten.dropout.default(gelu_7, 0.1, False)
    linear_47 = torch.ops.aten.linear.default(dropout_23, p_model_model_decoder_layers_7_fc2_weight, p_model_model_decoder_layers_7_fc2_bias)
    dropout_24 = torch.ops.aten.dropout.default(linear_47, 0.1, False)
    add_17 = torch.ops.aten.add.Tensor(layer_norm_15, dropout_24)
    layer_norm_16 = torch.ops.aten.layer_norm.default(add_17, [1024], p_model_model_decoder_layers_7_final_layer_norm_weight, p_model_model_decoder_layers_7_final_layer_norm_bias)
    linear_48 = torch.ops.aten.linear.default(layer_norm_16, p_model_model_decoder_layers_8_self_attn_q_proj_weight, p_model_model_decoder_layers_8_self_attn_q_proj_bias)
    view_33 = torch.ops.aten.view.default(linear_48, [1, -1, 16, 64])
    transpose_32 = torch.ops.aten.transpose.int(view_33, 1, 2)
    linear_49 = torch.ops.aten.linear.default(layer_norm_16, p_model_model_decoder_layers_8_self_attn_k_proj_weight, p_model_model_decoder_layers_8_self_attn_k_proj_bias)
    linear_50 = torch.ops.aten.linear.default(layer_norm_16, p_model_model_decoder_layers_8_self_attn_v_proj_weight, p_model_model_decoder_layers_8_self_attn_v_proj_bias)
    view_34 = torch.ops.aten.view.default(linear_49, [1, -1, 16, 64])
    transpose_33 = torch.ops.aten.transpose.int(view_34, 1, 2)
    view_35 = torch.ops.aten.view.default(linear_50, [1, -1, 16, 64])
    transpose_34 = torch.ops.aten.transpose.int(view_35, 1, 2)
    slice_35 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_36 = torch.ops.aten.slice.Tensor(slice_35, 1, 0, 9223372036854775807)
    slice_37 = torch.ops.aten.slice.Tensor(slice_36, 2, 0, 9223372036854775807)
    slice_38 = torch.ops.aten.slice.Tensor(slice_37, 3, 0, 1023)
    contiguous_24 = torch.ops.aten.contiguous.default(transpose_32)
    contiguous_25 = torch.ops.aten.contiguous.default(transpose_33)
    contiguous_26 = torch.ops.aten.contiguous.default(transpose_34)
    scaled_dot_product_attention_8 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_24, contiguous_25, contiguous_26, slice_38)
    transpose_35 = torch.ops.aten.transpose.int(scaled_dot_product_attention_8, 1, 2)
    view_36 = torch.ops.aten.view.default(transpose_35, [1, 1023, 1024])
    linear_51 = torch.ops.aten.linear.default(view_36, p_model_model_decoder_layers_8_self_attn_out_proj_weight, p_model_model_decoder_layers_8_self_attn_out_proj_bias)
    dropout_25 = torch.ops.aten.dropout.default(linear_51, 0.1, False)
    add_18 = torch.ops.aten.add.Tensor(layer_norm_16, dropout_25)
    layer_norm_17 = torch.ops.aten.layer_norm.default(add_18, [1024], p_model_model_decoder_layers_8_self_attn_layer_norm_weight, p_model_model_decoder_layers_8_self_attn_layer_norm_bias)
    linear_52 = torch.ops.aten.linear.default(layer_norm_17, p_model_model_decoder_layers_8_fc1_weight, p_model_model_decoder_layers_8_fc1_bias)
    gelu_8 = torch.ops.aten.gelu.default(linear_52)
    dropout_26 = torch.ops.aten.dropout.default(gelu_8, 0.1, False)
    linear_53 = torch.ops.aten.linear.default(dropout_26, p_model_model_decoder_layers_8_fc2_weight, p_model_model_decoder_layers_8_fc2_bias)
    dropout_27 = torch.ops.aten.dropout.default(linear_53, 0.1, False)
    add_19 = torch.ops.aten.add.Tensor(layer_norm_17, dropout_27)
    layer_norm_18 = torch.ops.aten.layer_norm.default(add_19, [1024], p_model_model_decoder_layers_8_final_layer_norm_weight, p_model_model_decoder_layers_8_final_layer_norm_bias)
    linear_54 = torch.ops.aten.linear.default(layer_norm_18, p_model_model_decoder_layers_9_self_attn_q_proj_weight, p_model_model_decoder_layers_9_self_attn_q_proj_bias)
    view_37 = torch.ops.aten.view.default(linear_54, [1, -1, 16, 64])
    transpose_36 = torch.ops.aten.transpose.int(view_37, 1, 2)
    linear_55 = torch.ops.aten.linear.default(layer_norm_18, p_model_model_decoder_layers_9_self_attn_k_proj_weight, p_model_model_decoder_layers_9_self_attn_k_proj_bias)
    linear_56 = torch.ops.aten.linear.default(layer_norm_18, p_model_model_decoder_layers_9_self_attn_v_proj_weight, p_model_model_decoder_layers_9_self_attn_v_proj_bias)
    view_38 = torch.ops.aten.view.default(linear_55, [1, -1, 16, 64])
    transpose_37 = torch.ops.aten.transpose.int(view_38, 1, 2)
    view_39 = torch.ops.aten.view.default(linear_56, [1, -1, 16, 64])
    transpose_38 = torch.ops.aten.transpose.int(view_39, 1, 2)
    slice_39 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_40 = torch.ops.aten.slice.Tensor(slice_39, 1, 0, 9223372036854775807)
    slice_41 = torch.ops.aten.slice.Tensor(slice_40, 2, 0, 9223372036854775807)
    slice_42 = torch.ops.aten.slice.Tensor(slice_41, 3, 0, 1023)
    contiguous_27 = torch.ops.aten.contiguous.default(transpose_36)
    contiguous_28 = torch.ops.aten.contiguous.default(transpose_37)
    contiguous_29 = torch.ops.aten.contiguous.default(transpose_38)
    scaled_dot_product_attention_9 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_27, contiguous_28, contiguous_29, slice_42)
    transpose_39 = torch.ops.aten.transpose.int(scaled_dot_product_attention_9, 1, 2)
    view_40 = torch.ops.aten.view.default(transpose_39, [1, 1023, 1024])
    linear_57 = torch.ops.aten.linear.default(view_40, p_model_model_decoder_layers_9_self_attn_out_proj_weight, p_model_model_decoder_layers_9_self_attn_out_proj_bias)
    dropout_28 = torch.ops.aten.dropout.default(linear_57, 0.1, False)
    add_20 = torch.ops.aten.add.Tensor(layer_norm_18, dropout_28)
    layer_norm_19 = torch.ops.aten.layer_norm.default(add_20, [1024], p_model_model_decoder_layers_9_self_attn_layer_norm_weight, p_model_model_decoder_layers_9_self_attn_layer_norm_bias)
    linear_58 = torch.ops.aten.linear.default(layer_norm_19, p_model_model_decoder_layers_9_fc1_weight, p_model_model_decoder_layers_9_fc1_bias)
    gelu_9 = torch.ops.aten.gelu.default(linear_58)
    dropout_29 = torch.ops.aten.dropout.default(gelu_9, 0.1, False)
    linear_59 = torch.ops.aten.linear.default(dropout_29, p_model_model_decoder_layers_9_fc2_weight, p_model_model_decoder_layers_9_fc2_bias)
    dropout_30 = torch.ops.aten.dropout.default(linear_59, 0.1, False)
    add_21 = torch.ops.aten.add.Tensor(layer_norm_19, dropout_30)
    layer_norm_20 = torch.ops.aten.layer_norm.default(add_21, [1024], p_model_model_decoder_layers_9_final_layer_norm_weight, p_model_model_decoder_layers_9_final_layer_norm_bias)
    linear_60 = torch.ops.aten.linear.default(layer_norm_20, p_model_model_decoder_layers_10_self_attn_q_proj_weight, p_model_model_decoder_layers_10_self_attn_q_proj_bias)
    view_41 = torch.ops.aten.view.default(linear_60, [1, -1, 16, 64])
    transpose_40 = torch.ops.aten.transpose.int(view_41, 1, 2)
    linear_61 = torch.ops.aten.linear.default(layer_norm_20, p_model_model_decoder_layers_10_self_attn_k_proj_weight, p_model_model_decoder_layers_10_self_attn_k_proj_bias)
    linear_62 = torch.ops.aten.linear.default(layer_norm_20, p_model_model_decoder_layers_10_self_attn_v_proj_weight, p_model_model_decoder_layers_10_self_attn_v_proj_bias)
    view_42 = torch.ops.aten.view.default(linear_61, [1, -1, 16, 64])
    transpose_41 = torch.ops.aten.transpose.int(view_42, 1, 2)
    view_43 = torch.ops.aten.view.default(linear_62, [1, -1, 16, 64])
    transpose_42 = torch.ops.aten.transpose.int(view_43, 1, 2)
    slice_43 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_44 = torch.ops.aten.slice.Tensor(slice_43, 1, 0, 9223372036854775807)
    slice_45 = torch.ops.aten.slice.Tensor(slice_44, 2, 0, 9223372036854775807)
    slice_46 = torch.ops.aten.slice.Tensor(slice_45, 3, 0, 1023)
    contiguous_30 = torch.ops.aten.contiguous.default(transpose_40)
    contiguous_31 = torch.ops.aten.contiguous.default(transpose_41)
    contiguous_32 = torch.ops.aten.contiguous.default(transpose_42)
    scaled_dot_product_attention_10 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_30, contiguous_31, contiguous_32, slice_46)
    transpose_43 = torch.ops.aten.transpose.int(scaled_dot_product_attention_10, 1, 2)
    view_44 = torch.ops.aten.view.default(transpose_43, [1, 1023, 1024])
    linear_63 = torch.ops.aten.linear.default(view_44, p_model_model_decoder_layers_10_self_attn_out_proj_weight, p_model_model_decoder_layers_10_self_attn_out_proj_bias)
    dropout_31 = torch.ops.aten.dropout.default(linear_63, 0.1, False)
    add_22 = torch.ops.aten.add.Tensor(layer_norm_20, dropout_31)
    layer_norm_21 = torch.ops.aten.layer_norm.default(add_22, [1024], p_model_model_decoder_layers_10_self_attn_layer_norm_weight, p_model_model_decoder_layers_10_self_attn_layer_norm_bias)
    linear_64 = torch.ops.aten.linear.default(layer_norm_21, p_model_model_decoder_layers_10_fc1_weight, p_model_model_decoder_layers_10_fc1_bias)
    gelu_10 = torch.ops.aten.gelu.default(linear_64)
    dropout_32 = torch.ops.aten.dropout.default(gelu_10, 0.1, False)
    linear_65 = torch.ops.aten.linear.default(dropout_32, p_model_model_decoder_layers_10_fc2_weight, p_model_model_decoder_layers_10_fc2_bias)
    dropout_33 = torch.ops.aten.dropout.default(linear_65, 0.1, False)
    add_23 = torch.ops.aten.add.Tensor(layer_norm_21, dropout_33)
    layer_norm_22 = torch.ops.aten.layer_norm.default(add_23, [1024], p_model_model_decoder_layers_10_final_layer_norm_weight, p_model_model_decoder_layers_10_final_layer_norm_bias)
    linear_66 = torch.ops.aten.linear.default(layer_norm_22, p_model_model_decoder_layers_11_self_attn_q_proj_weight, p_model_model_decoder_layers_11_self_attn_q_proj_bias)
    view_45 = torch.ops.aten.view.default(linear_66, [1, -1, 16, 64])
    transpose_44 = torch.ops.aten.transpose.int(view_45, 1, 2)
    linear_67 = torch.ops.aten.linear.default(layer_norm_22, p_model_model_decoder_layers_11_self_attn_k_proj_weight, p_model_model_decoder_layers_11_self_attn_k_proj_bias)
    linear_68 = torch.ops.aten.linear.default(layer_norm_22, p_model_model_decoder_layers_11_self_attn_v_proj_weight, p_model_model_decoder_layers_11_self_attn_v_proj_bias)
    view_46 = torch.ops.aten.view.default(linear_67, [1, -1, 16, 64])
    transpose_45 = torch.ops.aten.transpose.int(view_46, 1, 2)
    view_47 = torch.ops.aten.view.default(linear_68, [1, -1, 16, 64])
    transpose_46 = torch.ops.aten.transpose.int(view_47, 1, 2)
    slice_47 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_48 = torch.ops.aten.slice.Tensor(slice_47, 1, 0, 9223372036854775807)
    slice_49 = torch.ops.aten.slice.Tensor(slice_48, 2, 0, 9223372036854775807)
    slice_50 = torch.ops.aten.slice.Tensor(slice_49, 3, 0, 1023)
    contiguous_33 = torch.ops.aten.contiguous.default(transpose_44)
    contiguous_34 = torch.ops.aten.contiguous.default(transpose_45)
    contiguous_35 = torch.ops.aten.contiguous.default(transpose_46)
    scaled_dot_product_attention_11 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_33, contiguous_34, contiguous_35, slice_50)
    transpose_47 = torch.ops.aten.transpose.int(scaled_dot_product_attention_11, 1, 2)
    view_48 = torch.ops.aten.view.default(transpose_47, [1, 1023, 1024])
    linear_69 = torch.ops.aten.linear.default(view_48, p_model_model_decoder_layers_11_self_attn_out_proj_weight, p_model_model_decoder_layers_11_self_attn_out_proj_bias)
    dropout_34 = torch.ops.aten.dropout.default(linear_69, 0.1, False)
    add_24 = torch.ops.aten.add.Tensor(layer_norm_22, dropout_34)
    layer_norm_23 = torch.ops.aten.layer_norm.default(add_24, [1024], p_model_model_decoder_layers_11_self_attn_layer_norm_weight, p_model_model_decoder_layers_11_self_attn_layer_norm_bias)
    linear_70 = torch.ops.aten.linear.default(layer_norm_23, p_model_model_decoder_layers_11_fc1_weight, p_model_model_decoder_layers_11_fc1_bias)
    gelu_11 = torch.ops.aten.gelu.default(linear_70)
    dropout_35 = torch.ops.aten.dropout.default(gelu_11, 0.1, False)
    linear_71 = torch.ops.aten.linear.default(dropout_35, p_model_model_decoder_layers_11_fc2_weight, p_model_model_decoder_layers_11_fc2_bias)
    dropout_36 = torch.ops.aten.dropout.default(linear_71, 0.1, False)
    add_25 = torch.ops.aten.add.Tensor(layer_norm_23, dropout_36)
    layer_norm_24 = torch.ops.aten.layer_norm.default(add_25, [1024], p_model_model_decoder_layers_11_final_layer_norm_weight, p_model_model_decoder_layers_11_final_layer_norm_bias)
    linear_72 = torch.ops.aten.linear.default(layer_norm_24, p_model_lm_head_weight)
    return (linear_72,)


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

    model_name = "facebook/bart-large"
    config = AutoConfig.from_pretrained(model_name)
    vocab_size = config.vocab_size
    sequence_length = 1023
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