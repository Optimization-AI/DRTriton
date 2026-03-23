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
        'p_model_transformer_h_0_attn_c_attn_bias'
        'p_model_transformer_h_0_attn_c_attn_weight'
        'p_model_transformer_h_0_attn_c_proj_bias'
        'p_model_transformer_h_0_attn_c_proj_weight'
        'p_model_transformer_h_0_mlp_c_fc_bias'
        'p_model_transformer_h_0_mlp_c_fc_weight'
        'p_model_transformer_h_0_mlp_c_proj_bias'
        'p_model_transformer_h_0_mlp_c_proj_weight'
        'p_model_transformer_h_1_attn_c_attn_bias'
        'p_model_transformer_h_1_attn_c_attn_weight'
        'p_model_transformer_h_1_attn_c_proj_bias'
        'p_model_transformer_h_1_attn_c_proj_weight'
        'p_model_transformer_h_1_mlp_c_fc_bias'
        'p_model_transformer_h_1_mlp_c_fc_weight'
        'p_model_transformer_h_1_mlp_c_proj_bias'
        'p_model_transformer_h_1_mlp_c_proj_weight'
        'p_model_transformer_h_2_attn_c_attn_bias'
        'p_model_transformer_h_2_attn_c_attn_weight'
        'p_model_transformer_h_2_attn_c_proj_bias'
        'p_model_transformer_h_2_attn_c_proj_weight'
        'p_model_transformer_h_2_mlp_c_fc_bias'
        'p_model_transformer_h_2_mlp_c_fc_weight'
        'p_model_transformer_h_2_mlp_c_proj_bias'
        'p_model_transformer_h_2_mlp_c_proj_weight'
        'p_model_transformer_h_3_attn_c_attn_bias'
        'p_model_transformer_h_3_attn_c_attn_weight'
        'p_model_transformer_h_3_attn_c_proj_bias'
        'p_model_transformer_h_3_attn_c_proj_weight'
        'p_model_transformer_h_3_mlp_c_fc_bias'
        'p_model_transformer_h_3_mlp_c_fc_weight'
        'p_model_transformer_h_3_mlp_c_proj_bias'
        'p_model_transformer_h_3_mlp_c_proj_weight'
        'p_model_transformer_h_4_attn_c_attn_bias'
        'p_model_transformer_h_4_attn_c_attn_weight'
        'p_model_transformer_h_4_attn_c_proj_bias'
        'p_model_transformer_h_4_attn_c_proj_weight'
        'p_model_transformer_h_4_mlp_c_fc_bias'
        'p_model_transformer_h_4_mlp_c_fc_weight'
        'p_model_transformer_h_4_mlp_c_proj_bias'
        'p_model_transformer_h_4_mlp_c_proj_weight'
        'p_model_transformer_h_5_attn_c_attn_bias'
        'p_model_transformer_h_5_attn_c_attn_weight'
        'p_model_transformer_h_5_attn_c_proj_bias'
        'p_model_transformer_h_5_attn_c_proj_weight'
        'p_model_transformer_h_5_mlp_c_fc_bias'
        'p_model_transformer_h_5_mlp_c_fc_weight'
        'p_model_transformer_h_5_mlp_c_proj_bias'
        'p_model_transformer_h_5_mlp_c_proj_weight'
        'p_model_transformer_h_6_attn_c_attn_bias'
        'p_model_transformer_h_6_attn_c_attn_weight'
        'p_model_transformer_h_6_attn_c_proj_bias'
        'p_model_transformer_h_6_attn_c_proj_weight'
        'p_model_transformer_h_6_mlp_c_fc_bias'
        'p_model_transformer_h_6_mlp_c_fc_weight'
        'p_model_transformer_h_6_mlp_c_proj_bias'
        'p_model_transformer_h_6_mlp_c_proj_weight'
        'p_model_transformer_h_7_attn_c_attn_bias'
        'p_model_transformer_h_7_attn_c_attn_weight'
        'p_model_transformer_h_7_attn_c_proj_bias'
        'p_model_transformer_h_7_attn_c_proj_weight'
        'p_model_transformer_h_7_mlp_c_fc_bias'
        'p_model_transformer_h_7_mlp_c_fc_weight'
        'p_model_transformer_h_7_mlp_c_proj_bias'
        'p_model_transformer_h_7_mlp_c_proj_weight'
        'p_model_transformer_h_8_attn_c_attn_bias'
        'p_model_transformer_h_8_attn_c_attn_weight'
        'p_model_transformer_h_8_attn_c_proj_bias'
        'p_model_transformer_h_8_attn_c_proj_weight'
        'p_model_transformer_h_8_mlp_c_fc_bias'
        'p_model_transformer_h_8_mlp_c_fc_weight'
        'p_model_transformer_h_8_mlp_c_proj_bias'
        'p_model_transformer_h_8_mlp_c_proj_weight'
        'p_model_transformer_h_9_attn_c_attn_bias'
        'p_model_transformer_h_9_attn_c_attn_weight'
        'p_model_transformer_h_9_attn_c_proj_bias'
        'p_model_transformer_h_9_attn_c_proj_weight'
        'p_model_transformer_h_9_mlp_c_fc_bias'
        'p_model_transformer_h_9_mlp_c_fc_weight'
        'p_model_transformer_h_9_mlp_c_proj_bias'
        'p_model_transformer_h_9_mlp_c_proj_weight'
        'p_model_transformer_h_10_attn_c_attn_bias'
        'p_model_transformer_h_10_attn_c_attn_weight'
        'p_model_transformer_h_10_attn_c_proj_bias'
        'p_model_transformer_h_10_attn_c_proj_weight'
        'p_model_transformer_h_10_mlp_c_fc_bias'
        'p_model_transformer_h_10_mlp_c_fc_weight'
        'p_model_transformer_h_10_mlp_c_proj_bias'
        'p_model_transformer_h_10_mlp_c_proj_weight'
        'p_model_transformer_h_11_attn_c_attn_bias'
        'p_model_transformer_h_11_attn_c_attn_weight'
        'p_model_transformer_h_11_attn_c_proj_bias'
        'p_model_transformer_h_11_attn_c_proj_weight'
        'p_model_transformer_h_11_mlp_c_fc_bias'
        'p_model_transformer_h_11_mlp_c_fc_weight'
        'p_model_transformer_h_11_mlp_c_proj_bias'
        'p_model_transformer_h_11_mlp_c_proj_weight'
        'p_model_transformer_wte_weight'
        'p_model_transformer_wpe_weight'
        'p_model_transformer_h_0_ln_1_weight'
        'p_model_transformer_h_0_ln_1_bias'
        'p_model_transformer_h_0_ln_2_weight'
        'p_model_transformer_h_0_ln_2_bias'
        'p_model_transformer_h_1_ln_1_weight'
        'p_model_transformer_h_1_ln_1_bias'
        'p_model_transformer_h_1_ln_2_weight'
        'p_model_transformer_h_1_ln_2_bias'
        'p_model_transformer_h_2_ln_1_weight'
        'p_model_transformer_h_2_ln_1_bias'
        'p_model_transformer_h_2_ln_2_weight'
        'p_model_transformer_h_2_ln_2_bias'
        'p_model_transformer_h_3_ln_1_weight'
        'p_model_transformer_h_3_ln_1_bias'
        'p_model_transformer_h_3_ln_2_weight'
        'p_model_transformer_h_3_ln_2_bias'
        'p_model_transformer_h_4_ln_1_weight'
        'p_model_transformer_h_4_ln_1_bias'
        'p_model_transformer_h_4_ln_2_weight'
        'p_model_transformer_h_4_ln_2_bias'
        'p_model_transformer_h_5_ln_1_weight'
        'p_model_transformer_h_5_ln_1_bias'
        'p_model_transformer_h_5_ln_2_weight'
        'p_model_transformer_h_5_ln_2_bias'
        'p_model_transformer_h_6_ln_1_weight'
        'p_model_transformer_h_6_ln_1_bias'
        'p_model_transformer_h_6_ln_2_weight'
        'p_model_transformer_h_6_ln_2_bias'
        'p_model_transformer_h_7_ln_1_weight'
        'p_model_transformer_h_7_ln_1_bias'
        'p_model_transformer_h_7_ln_2_weight'
        'p_model_transformer_h_7_ln_2_bias'
        'p_model_transformer_h_8_ln_1_weight'
        'p_model_transformer_h_8_ln_1_bias'
        'p_model_transformer_h_8_ln_2_weight'
        'p_model_transformer_h_8_ln_2_bias'
        'p_model_transformer_h_9_ln_1_weight'
        'p_model_transformer_h_9_ln_1_bias'
        'p_model_transformer_h_9_ln_2_weight'
        'p_model_transformer_h_9_ln_2_bias'
        'p_model_transformer_h_10_ln_1_weight'
        'p_model_transformer_h_10_ln_1_bias'
        'p_model_transformer_h_10_ln_2_weight'
        'p_model_transformer_h_10_ln_2_bias'
        'p_model_transformer_h_11_ln_1_weight'
        'p_model_transformer_h_11_ln_1_bias'
        'p_model_transformer_h_11_ln_2_weight'
        'p_model_transformer_h_11_ln_2_bias'
        'p_model_transformer_ln_f_weight'
        'p_model_transformer_ln_f_bias'
        'p_model_lm_head_weight'
        'x'
    """
    p_model_transformer_h_0_attn_c_attn_bias = ph['p_model_transformer_h_0_attn_c_attn_bias']
    p_model_transformer_h_0_attn_c_attn_weight = ph['p_model_transformer_h_0_attn_c_attn_weight']
    p_model_transformer_h_0_attn_c_proj_bias = ph['p_model_transformer_h_0_attn_c_proj_bias']
    p_model_transformer_h_0_attn_c_proj_weight = ph['p_model_transformer_h_0_attn_c_proj_weight']
    p_model_transformer_h_0_mlp_c_fc_bias = ph['p_model_transformer_h_0_mlp_c_fc_bias']
    p_model_transformer_h_0_mlp_c_fc_weight = ph['p_model_transformer_h_0_mlp_c_fc_weight']
    p_model_transformer_h_0_mlp_c_proj_bias = ph['p_model_transformer_h_0_mlp_c_proj_bias']
    p_model_transformer_h_0_mlp_c_proj_weight = ph['p_model_transformer_h_0_mlp_c_proj_weight']
    p_model_transformer_h_1_attn_c_attn_bias = ph['p_model_transformer_h_1_attn_c_attn_bias']
    p_model_transformer_h_1_attn_c_attn_weight = ph['p_model_transformer_h_1_attn_c_attn_weight']
    p_model_transformer_h_1_attn_c_proj_bias = ph['p_model_transformer_h_1_attn_c_proj_bias']
    p_model_transformer_h_1_attn_c_proj_weight = ph['p_model_transformer_h_1_attn_c_proj_weight']
    p_model_transformer_h_1_mlp_c_fc_bias = ph['p_model_transformer_h_1_mlp_c_fc_bias']
    p_model_transformer_h_1_mlp_c_fc_weight = ph['p_model_transformer_h_1_mlp_c_fc_weight']
    p_model_transformer_h_1_mlp_c_proj_bias = ph['p_model_transformer_h_1_mlp_c_proj_bias']
    p_model_transformer_h_1_mlp_c_proj_weight = ph['p_model_transformer_h_1_mlp_c_proj_weight']
    p_model_transformer_h_2_attn_c_attn_bias = ph['p_model_transformer_h_2_attn_c_attn_bias']
    p_model_transformer_h_2_attn_c_attn_weight = ph['p_model_transformer_h_2_attn_c_attn_weight']
    p_model_transformer_h_2_attn_c_proj_bias = ph['p_model_transformer_h_2_attn_c_proj_bias']
    p_model_transformer_h_2_attn_c_proj_weight = ph['p_model_transformer_h_2_attn_c_proj_weight']
    p_model_transformer_h_2_mlp_c_fc_bias = ph['p_model_transformer_h_2_mlp_c_fc_bias']
    p_model_transformer_h_2_mlp_c_fc_weight = ph['p_model_transformer_h_2_mlp_c_fc_weight']
    p_model_transformer_h_2_mlp_c_proj_bias = ph['p_model_transformer_h_2_mlp_c_proj_bias']
    p_model_transformer_h_2_mlp_c_proj_weight = ph['p_model_transformer_h_2_mlp_c_proj_weight']
    p_model_transformer_h_3_attn_c_attn_bias = ph['p_model_transformer_h_3_attn_c_attn_bias']
    p_model_transformer_h_3_attn_c_attn_weight = ph['p_model_transformer_h_3_attn_c_attn_weight']
    p_model_transformer_h_3_attn_c_proj_bias = ph['p_model_transformer_h_3_attn_c_proj_bias']
    p_model_transformer_h_3_attn_c_proj_weight = ph['p_model_transformer_h_3_attn_c_proj_weight']
    p_model_transformer_h_3_mlp_c_fc_bias = ph['p_model_transformer_h_3_mlp_c_fc_bias']
    p_model_transformer_h_3_mlp_c_fc_weight = ph['p_model_transformer_h_3_mlp_c_fc_weight']
    p_model_transformer_h_3_mlp_c_proj_bias = ph['p_model_transformer_h_3_mlp_c_proj_bias']
    p_model_transformer_h_3_mlp_c_proj_weight = ph['p_model_transformer_h_3_mlp_c_proj_weight']
    p_model_transformer_h_4_attn_c_attn_bias = ph['p_model_transformer_h_4_attn_c_attn_bias']
    p_model_transformer_h_4_attn_c_attn_weight = ph['p_model_transformer_h_4_attn_c_attn_weight']
    p_model_transformer_h_4_attn_c_proj_bias = ph['p_model_transformer_h_4_attn_c_proj_bias']
    p_model_transformer_h_4_attn_c_proj_weight = ph['p_model_transformer_h_4_attn_c_proj_weight']
    p_model_transformer_h_4_mlp_c_fc_bias = ph['p_model_transformer_h_4_mlp_c_fc_bias']
    p_model_transformer_h_4_mlp_c_fc_weight = ph['p_model_transformer_h_4_mlp_c_fc_weight']
    p_model_transformer_h_4_mlp_c_proj_bias = ph['p_model_transformer_h_4_mlp_c_proj_bias']
    p_model_transformer_h_4_mlp_c_proj_weight = ph['p_model_transformer_h_4_mlp_c_proj_weight']
    p_model_transformer_h_5_attn_c_attn_bias = ph['p_model_transformer_h_5_attn_c_attn_bias']
    p_model_transformer_h_5_attn_c_attn_weight = ph['p_model_transformer_h_5_attn_c_attn_weight']
    p_model_transformer_h_5_attn_c_proj_bias = ph['p_model_transformer_h_5_attn_c_proj_bias']
    p_model_transformer_h_5_attn_c_proj_weight = ph['p_model_transformer_h_5_attn_c_proj_weight']
    p_model_transformer_h_5_mlp_c_fc_bias = ph['p_model_transformer_h_5_mlp_c_fc_bias']
    p_model_transformer_h_5_mlp_c_fc_weight = ph['p_model_transformer_h_5_mlp_c_fc_weight']
    p_model_transformer_h_5_mlp_c_proj_bias = ph['p_model_transformer_h_5_mlp_c_proj_bias']
    p_model_transformer_h_5_mlp_c_proj_weight = ph['p_model_transformer_h_5_mlp_c_proj_weight']
    p_model_transformer_h_6_attn_c_attn_bias = ph['p_model_transformer_h_6_attn_c_attn_bias']
    p_model_transformer_h_6_attn_c_attn_weight = ph['p_model_transformer_h_6_attn_c_attn_weight']
    p_model_transformer_h_6_attn_c_proj_bias = ph['p_model_transformer_h_6_attn_c_proj_bias']
    p_model_transformer_h_6_attn_c_proj_weight = ph['p_model_transformer_h_6_attn_c_proj_weight']
    p_model_transformer_h_6_mlp_c_fc_bias = ph['p_model_transformer_h_6_mlp_c_fc_bias']
    p_model_transformer_h_6_mlp_c_fc_weight = ph['p_model_transformer_h_6_mlp_c_fc_weight']
    p_model_transformer_h_6_mlp_c_proj_bias = ph['p_model_transformer_h_6_mlp_c_proj_bias']
    p_model_transformer_h_6_mlp_c_proj_weight = ph['p_model_transformer_h_6_mlp_c_proj_weight']
    p_model_transformer_h_7_attn_c_attn_bias = ph['p_model_transformer_h_7_attn_c_attn_bias']
    p_model_transformer_h_7_attn_c_attn_weight = ph['p_model_transformer_h_7_attn_c_attn_weight']
    p_model_transformer_h_7_attn_c_proj_bias = ph['p_model_transformer_h_7_attn_c_proj_bias']
    p_model_transformer_h_7_attn_c_proj_weight = ph['p_model_transformer_h_7_attn_c_proj_weight']
    p_model_transformer_h_7_mlp_c_fc_bias = ph['p_model_transformer_h_7_mlp_c_fc_bias']
    p_model_transformer_h_7_mlp_c_fc_weight = ph['p_model_transformer_h_7_mlp_c_fc_weight']
    p_model_transformer_h_7_mlp_c_proj_bias = ph['p_model_transformer_h_7_mlp_c_proj_bias']
    p_model_transformer_h_7_mlp_c_proj_weight = ph['p_model_transformer_h_7_mlp_c_proj_weight']
    p_model_transformer_h_8_attn_c_attn_bias = ph['p_model_transformer_h_8_attn_c_attn_bias']
    p_model_transformer_h_8_attn_c_attn_weight = ph['p_model_transformer_h_8_attn_c_attn_weight']
    p_model_transformer_h_8_attn_c_proj_bias = ph['p_model_transformer_h_8_attn_c_proj_bias']
    p_model_transformer_h_8_attn_c_proj_weight = ph['p_model_transformer_h_8_attn_c_proj_weight']
    p_model_transformer_h_8_mlp_c_fc_bias = ph['p_model_transformer_h_8_mlp_c_fc_bias']
    p_model_transformer_h_8_mlp_c_fc_weight = ph['p_model_transformer_h_8_mlp_c_fc_weight']
    p_model_transformer_h_8_mlp_c_proj_bias = ph['p_model_transformer_h_8_mlp_c_proj_bias']
    p_model_transformer_h_8_mlp_c_proj_weight = ph['p_model_transformer_h_8_mlp_c_proj_weight']
    p_model_transformer_h_9_attn_c_attn_bias = ph['p_model_transformer_h_9_attn_c_attn_bias']
    p_model_transformer_h_9_attn_c_attn_weight = ph['p_model_transformer_h_9_attn_c_attn_weight']
    p_model_transformer_h_9_attn_c_proj_bias = ph['p_model_transformer_h_9_attn_c_proj_bias']
    p_model_transformer_h_9_attn_c_proj_weight = ph['p_model_transformer_h_9_attn_c_proj_weight']
    p_model_transformer_h_9_mlp_c_fc_bias = ph['p_model_transformer_h_9_mlp_c_fc_bias']
    p_model_transformer_h_9_mlp_c_fc_weight = ph['p_model_transformer_h_9_mlp_c_fc_weight']
    p_model_transformer_h_9_mlp_c_proj_bias = ph['p_model_transformer_h_9_mlp_c_proj_bias']
    p_model_transformer_h_9_mlp_c_proj_weight = ph['p_model_transformer_h_9_mlp_c_proj_weight']
    p_model_transformer_h_10_attn_c_attn_bias = ph['p_model_transformer_h_10_attn_c_attn_bias']
    p_model_transformer_h_10_attn_c_attn_weight = ph['p_model_transformer_h_10_attn_c_attn_weight']
    p_model_transformer_h_10_attn_c_proj_bias = ph['p_model_transformer_h_10_attn_c_proj_bias']
    p_model_transformer_h_10_attn_c_proj_weight = ph['p_model_transformer_h_10_attn_c_proj_weight']
    p_model_transformer_h_10_mlp_c_fc_bias = ph['p_model_transformer_h_10_mlp_c_fc_bias']
    p_model_transformer_h_10_mlp_c_fc_weight = ph['p_model_transformer_h_10_mlp_c_fc_weight']
    p_model_transformer_h_10_mlp_c_proj_bias = ph['p_model_transformer_h_10_mlp_c_proj_bias']
    p_model_transformer_h_10_mlp_c_proj_weight = ph['p_model_transformer_h_10_mlp_c_proj_weight']
    p_model_transformer_h_11_attn_c_attn_bias = ph['p_model_transformer_h_11_attn_c_attn_bias']
    p_model_transformer_h_11_attn_c_attn_weight = ph['p_model_transformer_h_11_attn_c_attn_weight']
    p_model_transformer_h_11_attn_c_proj_bias = ph['p_model_transformer_h_11_attn_c_proj_bias']
    p_model_transformer_h_11_attn_c_proj_weight = ph['p_model_transformer_h_11_attn_c_proj_weight']
    p_model_transformer_h_11_mlp_c_fc_bias = ph['p_model_transformer_h_11_mlp_c_fc_bias']
    p_model_transformer_h_11_mlp_c_fc_weight = ph['p_model_transformer_h_11_mlp_c_fc_weight']
    p_model_transformer_h_11_mlp_c_proj_bias = ph['p_model_transformer_h_11_mlp_c_proj_bias']
    p_model_transformer_h_11_mlp_c_proj_weight = ph['p_model_transformer_h_11_mlp_c_proj_weight']
    p_model_transformer_wte_weight = ph['p_model_transformer_wte_weight']
    p_model_transformer_wpe_weight = ph['p_model_transformer_wpe_weight']
    p_model_transformer_h_0_ln_1_weight = ph['p_model_transformer_h_0_ln_1_weight']
    p_model_transformer_h_0_ln_1_bias = ph['p_model_transformer_h_0_ln_1_bias']
    p_model_transformer_h_0_ln_2_weight = ph['p_model_transformer_h_0_ln_2_weight']
    p_model_transformer_h_0_ln_2_bias = ph['p_model_transformer_h_0_ln_2_bias']
    p_model_transformer_h_1_ln_1_weight = ph['p_model_transformer_h_1_ln_1_weight']
    p_model_transformer_h_1_ln_1_bias = ph['p_model_transformer_h_1_ln_1_bias']
    p_model_transformer_h_1_ln_2_weight = ph['p_model_transformer_h_1_ln_2_weight']
    p_model_transformer_h_1_ln_2_bias = ph['p_model_transformer_h_1_ln_2_bias']
    p_model_transformer_h_2_ln_1_weight = ph['p_model_transformer_h_2_ln_1_weight']
    p_model_transformer_h_2_ln_1_bias = ph['p_model_transformer_h_2_ln_1_bias']
    p_model_transformer_h_2_ln_2_weight = ph['p_model_transformer_h_2_ln_2_weight']
    p_model_transformer_h_2_ln_2_bias = ph['p_model_transformer_h_2_ln_2_bias']
    p_model_transformer_h_3_ln_1_weight = ph['p_model_transformer_h_3_ln_1_weight']
    p_model_transformer_h_3_ln_1_bias = ph['p_model_transformer_h_3_ln_1_bias']
    p_model_transformer_h_3_ln_2_weight = ph['p_model_transformer_h_3_ln_2_weight']
    p_model_transformer_h_3_ln_2_bias = ph['p_model_transformer_h_3_ln_2_bias']
    p_model_transformer_h_4_ln_1_weight = ph['p_model_transformer_h_4_ln_1_weight']
    p_model_transformer_h_4_ln_1_bias = ph['p_model_transformer_h_4_ln_1_bias']
    p_model_transformer_h_4_ln_2_weight = ph['p_model_transformer_h_4_ln_2_weight']
    p_model_transformer_h_4_ln_2_bias = ph['p_model_transformer_h_4_ln_2_bias']
    p_model_transformer_h_5_ln_1_weight = ph['p_model_transformer_h_5_ln_1_weight']
    p_model_transformer_h_5_ln_1_bias = ph['p_model_transformer_h_5_ln_1_bias']
    p_model_transformer_h_5_ln_2_weight = ph['p_model_transformer_h_5_ln_2_weight']
    p_model_transformer_h_5_ln_2_bias = ph['p_model_transformer_h_5_ln_2_bias']
    p_model_transformer_h_6_ln_1_weight = ph['p_model_transformer_h_6_ln_1_weight']
    p_model_transformer_h_6_ln_1_bias = ph['p_model_transformer_h_6_ln_1_bias']
    p_model_transformer_h_6_ln_2_weight = ph['p_model_transformer_h_6_ln_2_weight']
    p_model_transformer_h_6_ln_2_bias = ph['p_model_transformer_h_6_ln_2_bias']
    p_model_transformer_h_7_ln_1_weight = ph['p_model_transformer_h_7_ln_1_weight']
    p_model_transformer_h_7_ln_1_bias = ph['p_model_transformer_h_7_ln_1_bias']
    p_model_transformer_h_7_ln_2_weight = ph['p_model_transformer_h_7_ln_2_weight']
    p_model_transformer_h_7_ln_2_bias = ph['p_model_transformer_h_7_ln_2_bias']
    p_model_transformer_h_8_ln_1_weight = ph['p_model_transformer_h_8_ln_1_weight']
    p_model_transformer_h_8_ln_1_bias = ph['p_model_transformer_h_8_ln_1_bias']
    p_model_transformer_h_8_ln_2_weight = ph['p_model_transformer_h_8_ln_2_weight']
    p_model_transformer_h_8_ln_2_bias = ph['p_model_transformer_h_8_ln_2_bias']
    p_model_transformer_h_9_ln_1_weight = ph['p_model_transformer_h_9_ln_1_weight']
    p_model_transformer_h_9_ln_1_bias = ph['p_model_transformer_h_9_ln_1_bias']
    p_model_transformer_h_9_ln_2_weight = ph['p_model_transformer_h_9_ln_2_weight']
    p_model_transformer_h_9_ln_2_bias = ph['p_model_transformer_h_9_ln_2_bias']
    p_model_transformer_h_10_ln_1_weight = ph['p_model_transformer_h_10_ln_1_weight']
    p_model_transformer_h_10_ln_1_bias = ph['p_model_transformer_h_10_ln_1_bias']
    p_model_transformer_h_10_ln_2_weight = ph['p_model_transformer_h_10_ln_2_weight']
    p_model_transformer_h_10_ln_2_bias = ph['p_model_transformer_h_10_ln_2_bias']
    p_model_transformer_h_11_ln_1_weight = ph['p_model_transformer_h_11_ln_1_weight']
    p_model_transformer_h_11_ln_1_bias = ph['p_model_transformer_h_11_ln_1_bias']
    p_model_transformer_h_11_ln_2_weight = ph['p_model_transformer_h_11_ln_2_weight']
    p_model_transformer_h_11_ln_2_bias = ph['p_model_transformer_h_11_ln_2_bias']
    p_model_transformer_ln_f_weight = ph['p_model_transformer_ln_f_weight']
    p_model_transformer_ln_f_bias = ph['p_model_transformer_ln_f_bias']
    p_model_lm_head_weight = ph['p_model_lm_head_weight']
    x = ph['x']
    view = torch.ops.aten.view.default(x, [-1, 1023])
    embedding = torch.ops.aten.embedding.default(p_model_lm_head_weight, view)
    arange = torch.ops.aten.arange.start(0, 1023, device=device(type='cuda', index=0), pin_memory=False)
    unsqueeze = torch.ops.aten.unsqueeze.default(arange, 0)
    embedding_1 = torch.ops.aten.embedding.default(p_model_transformer_wpe_weight, unsqueeze)
    to = torch.ops.aten.to.dtype_layout(embedding_1, dtype=torch.float32, layout=torch.strided, device=device(type='cuda', index=0))
    add = torch.ops.aten.add.Tensor(embedding, to)
    full = torch.ops.aten.full.default([1023, 1024], -3.4028234663852886e+38, dtype=torch.float32, device=device(type='cuda', index=0), pin_memory=False)
    triu = torch.ops.aten.triu.default(full, 1)
    arange_1 = torch.ops.aten.arange.default(1024, device=device(type='cuda', index=0), pin_memory=False)
    reshape = torch.ops.aten.reshape.default(arange, [-1, 1])
    gt = torch.ops.aten.gt.Tensor(arange_1, reshape)
    mul_ = torch.ops.aten.mul_.Tensor(triu, gt)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(mul_, 0)
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(unsqueeze_1, 1)
    slice_1 = torch.ops.aten.slice.Tensor(unsqueeze_2, 2, 0, 9223372036854775807)
    slice_2 = torch.ops.aten.slice.Tensor(slice_1, 3, 0, 9223372036854775807)
    expand = torch.ops.aten.expand.default(slice_2, [1, 1, -1, -1])
    dropout = torch.ops.aten.dropout.default(add, 0.1, False)
    layer_norm = torch.ops.aten.layer_norm.default(dropout, [768], p_model_transformer_h_0_ln_1_weight, p_model_transformer_h_0_ln_1_bias)
    view_1 = torch.ops.aten.view.default(layer_norm, [-1, 768])
    addmm = torch.ops.aten.addmm.default(p_model_transformer_h_0_attn_c_attn_bias, view_1, p_model_transformer_h_0_attn_c_attn_weight)
    view_2 = torch.ops.aten.view.default(addmm, [1, 1023, 2304])
    split = torch.ops.aten.split.Tensor(view_2, 768, 2)
    getitem = operator.getitem(split, 0)
    getitem_1 = operator.getitem(split, 1)
    getitem_2 = operator.getitem(split, 2)
    view_3 = torch.ops.aten.view.default(getitem, [1, 1023, -1, 64])
    transpose = torch.ops.aten.transpose.int(view_3, 1, 2)
    view_4 = torch.ops.aten.view.default(getitem_1, [1, 1023, -1, 64])
    transpose_1 = torch.ops.aten.transpose.int(view_4, 1, 2)
    view_5 = torch.ops.aten.view.default(getitem_2, [1, 1023, -1, 64])
    transpose_2 = torch.ops.aten.transpose.int(view_5, 1, 2)
    slice_3 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_4 = torch.ops.aten.slice.Tensor(slice_3, 1, 0, 9223372036854775807)
    slice_5 = torch.ops.aten.slice.Tensor(slice_4, 2, 0, 9223372036854775807)
    slice_6 = torch.ops.aten.slice.Tensor(slice_5, 3, 0, 1023)
    contiguous = torch.ops.aten.contiguous.default(transpose)
    contiguous_1 = torch.ops.aten.contiguous.default(transpose_1)
    contiguous_2 = torch.ops.aten.contiguous.default(transpose_2)
    scaled_dot_product_attention = torch.ops.aten.scaled_dot_product_attention.default(contiguous, contiguous_1, contiguous_2, slice_6)
    transpose_3 = torch.ops.aten.transpose.int(scaled_dot_product_attention, 1, 2)
    reshape_1 = torch.ops.aten.reshape.default(transpose_3, [1, 1023, -1])
    view_6 = torch.ops.aten.view.default(reshape_1, [-1, 768])
    addmm_1 = torch.ops.aten.addmm.default(p_model_transformer_h_0_attn_c_proj_bias, view_6, p_model_transformer_h_0_attn_c_proj_weight)
    view_7 = torch.ops.aten.view.default(addmm_1, [1, 1023, 768])
    dropout_1 = torch.ops.aten.dropout.default(view_7, 0.1, False)
    add_1 = torch.ops.aten.add.Tensor(dropout_1, dropout)
    layer_norm_1 = torch.ops.aten.layer_norm.default(add_1, [768], p_model_transformer_h_0_ln_2_weight, p_model_transformer_h_0_ln_2_bias)
    view_8 = torch.ops.aten.view.default(layer_norm_1, [-1, 768])
    addmm_2 = torch.ops.aten.addmm.default(p_model_transformer_h_0_mlp_c_fc_bias, view_8, p_model_transformer_h_0_mlp_c_fc_weight)
    view_9 = torch.ops.aten.view.default(addmm_2, [1, 1023, 3072])
    mul = torch.ops.aten.mul.Tensor(view_9, 0.5)
    pow_1 = torch.ops.aten.pow.Tensor_Scalar(view_9, 3.0)
    mul_1 = torch.ops.aten.mul.Tensor(pow_1, 0.044715)
    add_2 = torch.ops.aten.add.Tensor(view_9, mul_1)
    mul_2 = torch.ops.aten.mul.Tensor(add_2, 0.7978845608028654)
    tanh = torch.ops.aten.tanh.default(mul_2)
    add_3 = torch.ops.aten.add.Tensor(tanh, 1.0)
    mul_3 = torch.ops.aten.mul.Tensor(mul, add_3)
    view_10 = torch.ops.aten.view.default(mul_3, [-1, 3072])
    addmm_3 = torch.ops.aten.addmm.default(p_model_transformer_h_0_mlp_c_proj_bias, view_10, p_model_transformer_h_0_mlp_c_proj_weight)
    view_11 = torch.ops.aten.view.default(addmm_3, [1, 1023, 768])
    dropout_2 = torch.ops.aten.dropout.default(view_11, 0.1, False)
    add_4 = torch.ops.aten.add.Tensor(add_1, dropout_2)
    layer_norm_2 = torch.ops.aten.layer_norm.default(add_4, [768], p_model_transformer_h_1_ln_1_weight, p_model_transformer_h_1_ln_1_bias)
    view_12 = torch.ops.aten.view.default(layer_norm_2, [-1, 768])
    addmm_4 = torch.ops.aten.addmm.default(p_model_transformer_h_1_attn_c_attn_bias, view_12, p_model_transformer_h_1_attn_c_attn_weight)
    view_13 = torch.ops.aten.view.default(addmm_4, [1, 1023, 2304])
    split_1 = torch.ops.aten.split.Tensor(view_13, 768, 2)
    getitem_3 = operator.getitem(split_1, 0)
    getitem_4 = operator.getitem(split_1, 1)
    getitem_5 = operator.getitem(split_1, 2)
    view_14 = torch.ops.aten.view.default(getitem_3, [1, 1023, -1, 64])
    transpose_4 = torch.ops.aten.transpose.int(view_14, 1, 2)
    view_15 = torch.ops.aten.view.default(getitem_4, [1, 1023, -1, 64])
    transpose_5 = torch.ops.aten.transpose.int(view_15, 1, 2)
    view_16 = torch.ops.aten.view.default(getitem_5, [1, 1023, -1, 64])
    transpose_6 = torch.ops.aten.transpose.int(view_16, 1, 2)
    slice_7 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_8 = torch.ops.aten.slice.Tensor(slice_7, 1, 0, 9223372036854775807)
    slice_9 = torch.ops.aten.slice.Tensor(slice_8, 2, 0, 9223372036854775807)
    slice_10 = torch.ops.aten.slice.Tensor(slice_9, 3, 0, 1023)
    contiguous_3 = torch.ops.aten.contiguous.default(transpose_4)
    contiguous_4 = torch.ops.aten.contiguous.default(transpose_5)
    contiguous_5 = torch.ops.aten.contiguous.default(transpose_6)
    scaled_dot_product_attention_1 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_3, contiguous_4, contiguous_5, slice_10)
    transpose_7 = torch.ops.aten.transpose.int(scaled_dot_product_attention_1, 1, 2)
    reshape_2 = torch.ops.aten.reshape.default(transpose_7, [1, 1023, -1])
    view_17 = torch.ops.aten.view.default(reshape_2, [-1, 768])
    addmm_5 = torch.ops.aten.addmm.default(p_model_transformer_h_1_attn_c_proj_bias, view_17, p_model_transformer_h_1_attn_c_proj_weight)
    view_18 = torch.ops.aten.view.default(addmm_5, [1, 1023, 768])
    dropout_3 = torch.ops.aten.dropout.default(view_18, 0.1, False)
    add_5 = torch.ops.aten.add.Tensor(dropout_3, add_4)
    layer_norm_3 = torch.ops.aten.layer_norm.default(add_5, [768], p_model_transformer_h_1_ln_2_weight, p_model_transformer_h_1_ln_2_bias)
    view_19 = torch.ops.aten.view.default(layer_norm_3, [-1, 768])
    addmm_6 = torch.ops.aten.addmm.default(p_model_transformer_h_1_mlp_c_fc_bias, view_19, p_model_transformer_h_1_mlp_c_fc_weight)
    view_20 = torch.ops.aten.view.default(addmm_6, [1, 1023, 3072])
    mul_4 = torch.ops.aten.mul.Tensor(view_20, 0.5)
    pow_2 = torch.ops.aten.pow.Tensor_Scalar(view_20, 3.0)
    mul_5 = torch.ops.aten.mul.Tensor(pow_2, 0.044715)
    add_6 = torch.ops.aten.add.Tensor(view_20, mul_5)
    mul_6 = torch.ops.aten.mul.Tensor(add_6, 0.7978845608028654)
    tanh_1 = torch.ops.aten.tanh.default(mul_6)
    add_7 = torch.ops.aten.add.Tensor(tanh_1, 1.0)
    mul_7 = torch.ops.aten.mul.Tensor(mul_4, add_7)
    view_21 = torch.ops.aten.view.default(mul_7, [-1, 3072])
    addmm_7 = torch.ops.aten.addmm.default(p_model_transformer_h_1_mlp_c_proj_bias, view_21, p_model_transformer_h_1_mlp_c_proj_weight)
    view_22 = torch.ops.aten.view.default(addmm_7, [1, 1023, 768])
    dropout_4 = torch.ops.aten.dropout.default(view_22, 0.1, False)
    add_8 = torch.ops.aten.add.Tensor(add_5, dropout_4)
    layer_norm_4 = torch.ops.aten.layer_norm.default(add_8, [768], p_model_transformer_h_2_ln_1_weight, p_model_transformer_h_2_ln_1_bias)
    view_23 = torch.ops.aten.view.default(layer_norm_4, [-1, 768])
    addmm_8 = torch.ops.aten.addmm.default(p_model_transformer_h_2_attn_c_attn_bias, view_23, p_model_transformer_h_2_attn_c_attn_weight)
    view_24 = torch.ops.aten.view.default(addmm_8, [1, 1023, 2304])
    split_2 = torch.ops.aten.split.Tensor(view_24, 768, 2)
    getitem_6 = operator.getitem(split_2, 0)
    getitem_7 = operator.getitem(split_2, 1)
    getitem_8 = operator.getitem(split_2, 2)
    view_25 = torch.ops.aten.view.default(getitem_6, [1, 1023, -1, 64])
    transpose_8 = torch.ops.aten.transpose.int(view_25, 1, 2)
    view_26 = torch.ops.aten.view.default(getitem_7, [1, 1023, -1, 64])
    transpose_9 = torch.ops.aten.transpose.int(view_26, 1, 2)
    view_27 = torch.ops.aten.view.default(getitem_8, [1, 1023, -1, 64])
    transpose_10 = torch.ops.aten.transpose.int(view_27, 1, 2)
    slice_11 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_12 = torch.ops.aten.slice.Tensor(slice_11, 1, 0, 9223372036854775807)
    slice_13 = torch.ops.aten.slice.Tensor(slice_12, 2, 0, 9223372036854775807)
    slice_14 = torch.ops.aten.slice.Tensor(slice_13, 3, 0, 1023)
    contiguous_6 = torch.ops.aten.contiguous.default(transpose_8)
    contiguous_7 = torch.ops.aten.contiguous.default(transpose_9)
    contiguous_8 = torch.ops.aten.contiguous.default(transpose_10)
    scaled_dot_product_attention_2 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_6, contiguous_7, contiguous_8, slice_14)
    transpose_11 = torch.ops.aten.transpose.int(scaled_dot_product_attention_2, 1, 2)
    reshape_3 = torch.ops.aten.reshape.default(transpose_11, [1, 1023, -1])
    view_28 = torch.ops.aten.view.default(reshape_3, [-1, 768])
    addmm_9 = torch.ops.aten.addmm.default(p_model_transformer_h_2_attn_c_proj_bias, view_28, p_model_transformer_h_2_attn_c_proj_weight)
    view_29 = torch.ops.aten.view.default(addmm_9, [1, 1023, 768])
    dropout_5 = torch.ops.aten.dropout.default(view_29, 0.1, False)
    add_9 = torch.ops.aten.add.Tensor(dropout_5, add_8)
    layer_norm_5 = torch.ops.aten.layer_norm.default(add_9, [768], p_model_transformer_h_2_ln_2_weight, p_model_transformer_h_2_ln_2_bias)
    view_30 = torch.ops.aten.view.default(layer_norm_5, [-1, 768])
    addmm_10 = torch.ops.aten.addmm.default(p_model_transformer_h_2_mlp_c_fc_bias, view_30, p_model_transformer_h_2_mlp_c_fc_weight)
    view_31 = torch.ops.aten.view.default(addmm_10, [1, 1023, 3072])
    mul_8 = torch.ops.aten.mul.Tensor(view_31, 0.5)
    pow_3 = torch.ops.aten.pow.Tensor_Scalar(view_31, 3.0)
    mul_9 = torch.ops.aten.mul.Tensor(pow_3, 0.044715)
    add_10 = torch.ops.aten.add.Tensor(view_31, mul_9)
    mul_10 = torch.ops.aten.mul.Tensor(add_10, 0.7978845608028654)
    tanh_2 = torch.ops.aten.tanh.default(mul_10)
    add_11 = torch.ops.aten.add.Tensor(tanh_2, 1.0)
    mul_11 = torch.ops.aten.mul.Tensor(mul_8, add_11)
    view_32 = torch.ops.aten.view.default(mul_11, [-1, 3072])
    addmm_11 = torch.ops.aten.addmm.default(p_model_transformer_h_2_mlp_c_proj_bias, view_32, p_model_transformer_h_2_mlp_c_proj_weight)
    view_33 = torch.ops.aten.view.default(addmm_11, [1, 1023, 768])
    dropout_6 = torch.ops.aten.dropout.default(view_33, 0.1, False)
    add_12 = torch.ops.aten.add.Tensor(add_9, dropout_6)
    layer_norm_6 = torch.ops.aten.layer_norm.default(add_12, [768], p_model_transformer_h_3_ln_1_weight, p_model_transformer_h_3_ln_1_bias)
    view_34 = torch.ops.aten.view.default(layer_norm_6, [-1, 768])
    addmm_12 = torch.ops.aten.addmm.default(p_model_transformer_h_3_attn_c_attn_bias, view_34, p_model_transformer_h_3_attn_c_attn_weight)
    view_35 = torch.ops.aten.view.default(addmm_12, [1, 1023, 2304])
    split_3 = torch.ops.aten.split.Tensor(view_35, 768, 2)
    getitem_9 = operator.getitem(split_3, 0)
    getitem_10 = operator.getitem(split_3, 1)
    getitem_11 = operator.getitem(split_3, 2)
    view_36 = torch.ops.aten.view.default(getitem_9, [1, 1023, -1, 64])
    transpose_12 = torch.ops.aten.transpose.int(view_36, 1, 2)
    view_37 = torch.ops.aten.view.default(getitem_10, [1, 1023, -1, 64])
    transpose_13 = torch.ops.aten.transpose.int(view_37, 1, 2)
    view_38 = torch.ops.aten.view.default(getitem_11, [1, 1023, -1, 64])
    transpose_14 = torch.ops.aten.transpose.int(view_38, 1, 2)
    slice_15 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_16 = torch.ops.aten.slice.Tensor(slice_15, 1, 0, 9223372036854775807)
    slice_17 = torch.ops.aten.slice.Tensor(slice_16, 2, 0, 9223372036854775807)
    slice_18 = torch.ops.aten.slice.Tensor(slice_17, 3, 0, 1023)
    contiguous_9 = torch.ops.aten.contiguous.default(transpose_12)
    contiguous_10 = torch.ops.aten.contiguous.default(transpose_13)
    contiguous_11 = torch.ops.aten.contiguous.default(transpose_14)
    scaled_dot_product_attention_3 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_9, contiguous_10, contiguous_11, slice_18)
    transpose_15 = torch.ops.aten.transpose.int(scaled_dot_product_attention_3, 1, 2)
    reshape_4 = torch.ops.aten.reshape.default(transpose_15, [1, 1023, -1])
    view_39 = torch.ops.aten.view.default(reshape_4, [-1, 768])
    addmm_13 = torch.ops.aten.addmm.default(p_model_transformer_h_3_attn_c_proj_bias, view_39, p_model_transformer_h_3_attn_c_proj_weight)
    view_40 = torch.ops.aten.view.default(addmm_13, [1, 1023, 768])
    dropout_7 = torch.ops.aten.dropout.default(view_40, 0.1, False)
    add_13 = torch.ops.aten.add.Tensor(dropout_7, add_12)
    layer_norm_7 = torch.ops.aten.layer_norm.default(add_13, [768], p_model_transformer_h_3_ln_2_weight, p_model_transformer_h_3_ln_2_bias)
    view_41 = torch.ops.aten.view.default(layer_norm_7, [-1, 768])
    addmm_14 = torch.ops.aten.addmm.default(p_model_transformer_h_3_mlp_c_fc_bias, view_41, p_model_transformer_h_3_mlp_c_fc_weight)
    view_42 = torch.ops.aten.view.default(addmm_14, [1, 1023, 3072])
    mul_12 = torch.ops.aten.mul.Tensor(view_42, 0.5)
    pow_4 = torch.ops.aten.pow.Tensor_Scalar(view_42, 3.0)
    mul_13 = torch.ops.aten.mul.Tensor(pow_4, 0.044715)
    add_14 = torch.ops.aten.add.Tensor(view_42, mul_13)
    mul_14 = torch.ops.aten.mul.Tensor(add_14, 0.7978845608028654)
    tanh_3 = torch.ops.aten.tanh.default(mul_14)
    add_15 = torch.ops.aten.add.Tensor(tanh_3, 1.0)
    mul_15 = torch.ops.aten.mul.Tensor(mul_12, add_15)
    view_43 = torch.ops.aten.view.default(mul_15, [-1, 3072])
    addmm_15 = torch.ops.aten.addmm.default(p_model_transformer_h_3_mlp_c_proj_bias, view_43, p_model_transformer_h_3_mlp_c_proj_weight)
    view_44 = torch.ops.aten.view.default(addmm_15, [1, 1023, 768])
    dropout_8 = torch.ops.aten.dropout.default(view_44, 0.1, False)
    add_16 = torch.ops.aten.add.Tensor(add_13, dropout_8)
    layer_norm_8 = torch.ops.aten.layer_norm.default(add_16, [768], p_model_transformer_h_4_ln_1_weight, p_model_transformer_h_4_ln_1_bias)
    view_45 = torch.ops.aten.view.default(layer_norm_8, [-1, 768])
    addmm_16 = torch.ops.aten.addmm.default(p_model_transformer_h_4_attn_c_attn_bias, view_45, p_model_transformer_h_4_attn_c_attn_weight)
    view_46 = torch.ops.aten.view.default(addmm_16, [1, 1023, 2304])
    split_4 = torch.ops.aten.split.Tensor(view_46, 768, 2)
    getitem_12 = operator.getitem(split_4, 0)
    getitem_13 = operator.getitem(split_4, 1)
    getitem_14 = operator.getitem(split_4, 2)
    view_47 = torch.ops.aten.view.default(getitem_12, [1, 1023, -1, 64])
    transpose_16 = torch.ops.aten.transpose.int(view_47, 1, 2)
    view_48 = torch.ops.aten.view.default(getitem_13, [1, 1023, -1, 64])
    transpose_17 = torch.ops.aten.transpose.int(view_48, 1, 2)
    view_49 = torch.ops.aten.view.default(getitem_14, [1, 1023, -1, 64])
    transpose_18 = torch.ops.aten.transpose.int(view_49, 1, 2)
    slice_19 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_20 = torch.ops.aten.slice.Tensor(slice_19, 1, 0, 9223372036854775807)
    slice_21 = torch.ops.aten.slice.Tensor(slice_20, 2, 0, 9223372036854775807)
    slice_22 = torch.ops.aten.slice.Tensor(slice_21, 3, 0, 1023)
    contiguous_12 = torch.ops.aten.contiguous.default(transpose_16)
    contiguous_13 = torch.ops.aten.contiguous.default(transpose_17)
    contiguous_14 = torch.ops.aten.contiguous.default(transpose_18)
    scaled_dot_product_attention_4 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_12, contiguous_13, contiguous_14, slice_22)
    transpose_19 = torch.ops.aten.transpose.int(scaled_dot_product_attention_4, 1, 2)
    reshape_5 = torch.ops.aten.reshape.default(transpose_19, [1, 1023, -1])
    view_50 = torch.ops.aten.view.default(reshape_5, [-1, 768])
    addmm_17 = torch.ops.aten.addmm.default(p_model_transformer_h_4_attn_c_proj_bias, view_50, p_model_transformer_h_4_attn_c_proj_weight)
    view_51 = torch.ops.aten.view.default(addmm_17, [1, 1023, 768])
    dropout_9 = torch.ops.aten.dropout.default(view_51, 0.1, False)
    add_17 = torch.ops.aten.add.Tensor(dropout_9, add_16)
    layer_norm_9 = torch.ops.aten.layer_norm.default(add_17, [768], p_model_transformer_h_4_ln_2_weight, p_model_transformer_h_4_ln_2_bias)
    view_52 = torch.ops.aten.view.default(layer_norm_9, [-1, 768])
    addmm_18 = torch.ops.aten.addmm.default(p_model_transformer_h_4_mlp_c_fc_bias, view_52, p_model_transformer_h_4_mlp_c_fc_weight)
    view_53 = torch.ops.aten.view.default(addmm_18, [1, 1023, 3072])
    mul_16 = torch.ops.aten.mul.Tensor(view_53, 0.5)
    pow_5 = torch.ops.aten.pow.Tensor_Scalar(view_53, 3.0)
    mul_17 = torch.ops.aten.mul.Tensor(pow_5, 0.044715)
    add_18 = torch.ops.aten.add.Tensor(view_53, mul_17)
    mul_18 = torch.ops.aten.mul.Tensor(add_18, 0.7978845608028654)
    tanh_4 = torch.ops.aten.tanh.default(mul_18)
    add_19 = torch.ops.aten.add.Tensor(tanh_4, 1.0)
    mul_19 = torch.ops.aten.mul.Tensor(mul_16, add_19)
    view_54 = torch.ops.aten.view.default(mul_19, [-1, 3072])
    addmm_19 = torch.ops.aten.addmm.default(p_model_transformer_h_4_mlp_c_proj_bias, view_54, p_model_transformer_h_4_mlp_c_proj_weight)
    view_55 = torch.ops.aten.view.default(addmm_19, [1, 1023, 768])
    dropout_10 = torch.ops.aten.dropout.default(view_55, 0.1, False)
    add_20 = torch.ops.aten.add.Tensor(add_17, dropout_10)
    layer_norm_10 = torch.ops.aten.layer_norm.default(add_20, [768], p_model_transformer_h_5_ln_1_weight, p_model_transformer_h_5_ln_1_bias)
    view_56 = torch.ops.aten.view.default(layer_norm_10, [-1, 768])
    addmm_20 = torch.ops.aten.addmm.default(p_model_transformer_h_5_attn_c_attn_bias, view_56, p_model_transformer_h_5_attn_c_attn_weight)
    view_57 = torch.ops.aten.view.default(addmm_20, [1, 1023, 2304])
    split_5 = torch.ops.aten.split.Tensor(view_57, 768, 2)
    getitem_15 = operator.getitem(split_5, 0)
    getitem_16 = operator.getitem(split_5, 1)
    getitem_17 = operator.getitem(split_5, 2)
    view_58 = torch.ops.aten.view.default(getitem_15, [1, 1023, -1, 64])
    transpose_20 = torch.ops.aten.transpose.int(view_58, 1, 2)
    view_59 = torch.ops.aten.view.default(getitem_16, [1, 1023, -1, 64])
    transpose_21 = torch.ops.aten.transpose.int(view_59, 1, 2)
    view_60 = torch.ops.aten.view.default(getitem_17, [1, 1023, -1, 64])
    transpose_22 = torch.ops.aten.transpose.int(view_60, 1, 2)
    slice_23 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_24 = torch.ops.aten.slice.Tensor(slice_23, 1, 0, 9223372036854775807)
    slice_25 = torch.ops.aten.slice.Tensor(slice_24, 2, 0, 9223372036854775807)
    slice_26 = torch.ops.aten.slice.Tensor(slice_25, 3, 0, 1023)
    contiguous_15 = torch.ops.aten.contiguous.default(transpose_20)
    contiguous_16 = torch.ops.aten.contiguous.default(transpose_21)
    contiguous_17 = torch.ops.aten.contiguous.default(transpose_22)
    scaled_dot_product_attention_5 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_15, contiguous_16, contiguous_17, slice_26)
    transpose_23 = torch.ops.aten.transpose.int(scaled_dot_product_attention_5, 1, 2)
    reshape_6 = torch.ops.aten.reshape.default(transpose_23, [1, 1023, -1])
    view_61 = torch.ops.aten.view.default(reshape_6, [-1, 768])
    addmm_21 = torch.ops.aten.addmm.default(p_model_transformer_h_5_attn_c_proj_bias, view_61, p_model_transformer_h_5_attn_c_proj_weight)
    view_62 = torch.ops.aten.view.default(addmm_21, [1, 1023, 768])
    dropout_11 = torch.ops.aten.dropout.default(view_62, 0.1, False)
    add_21 = torch.ops.aten.add.Tensor(dropout_11, add_20)
    layer_norm_11 = torch.ops.aten.layer_norm.default(add_21, [768], p_model_transformer_h_5_ln_2_weight, p_model_transformer_h_5_ln_2_bias)
    view_63 = torch.ops.aten.view.default(layer_norm_11, [-1, 768])
    addmm_22 = torch.ops.aten.addmm.default(p_model_transformer_h_5_mlp_c_fc_bias, view_63, p_model_transformer_h_5_mlp_c_fc_weight)
    view_64 = torch.ops.aten.view.default(addmm_22, [1, 1023, 3072])
    mul_20 = torch.ops.aten.mul.Tensor(view_64, 0.5)
    pow_6 = torch.ops.aten.pow.Tensor_Scalar(view_64, 3.0)
    mul_21 = torch.ops.aten.mul.Tensor(pow_6, 0.044715)
    add_22 = torch.ops.aten.add.Tensor(view_64, mul_21)
    mul_22 = torch.ops.aten.mul.Tensor(add_22, 0.7978845608028654)
    tanh_5 = torch.ops.aten.tanh.default(mul_22)
    add_23 = torch.ops.aten.add.Tensor(tanh_5, 1.0)
    mul_23 = torch.ops.aten.mul.Tensor(mul_20, add_23)
    view_65 = torch.ops.aten.view.default(mul_23, [-1, 3072])
    addmm_23 = torch.ops.aten.addmm.default(p_model_transformer_h_5_mlp_c_proj_bias, view_65, p_model_transformer_h_5_mlp_c_proj_weight)
    view_66 = torch.ops.aten.view.default(addmm_23, [1, 1023, 768])
    dropout_12 = torch.ops.aten.dropout.default(view_66, 0.1, False)
    add_24 = torch.ops.aten.add.Tensor(add_21, dropout_12)
    layer_norm_12 = torch.ops.aten.layer_norm.default(add_24, [768], p_model_transformer_h_6_ln_1_weight, p_model_transformer_h_6_ln_1_bias)
    view_67 = torch.ops.aten.view.default(layer_norm_12, [-1, 768])
    addmm_24 = torch.ops.aten.addmm.default(p_model_transformer_h_6_attn_c_attn_bias, view_67, p_model_transformer_h_6_attn_c_attn_weight)
    view_68 = torch.ops.aten.view.default(addmm_24, [1, 1023, 2304])
    split_6 = torch.ops.aten.split.Tensor(view_68, 768, 2)
    getitem_18 = operator.getitem(split_6, 0)
    getitem_19 = operator.getitem(split_6, 1)
    getitem_20 = operator.getitem(split_6, 2)
    view_69 = torch.ops.aten.view.default(getitem_18, [1, 1023, -1, 64])
    transpose_24 = torch.ops.aten.transpose.int(view_69, 1, 2)
    view_70 = torch.ops.aten.view.default(getitem_19, [1, 1023, -1, 64])
    transpose_25 = torch.ops.aten.transpose.int(view_70, 1, 2)
    view_71 = torch.ops.aten.view.default(getitem_20, [1, 1023, -1, 64])
    transpose_26 = torch.ops.aten.transpose.int(view_71, 1, 2)
    slice_27 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_28 = torch.ops.aten.slice.Tensor(slice_27, 1, 0, 9223372036854775807)
    slice_29 = torch.ops.aten.slice.Tensor(slice_28, 2, 0, 9223372036854775807)
    slice_30 = torch.ops.aten.slice.Tensor(slice_29, 3, 0, 1023)
    contiguous_18 = torch.ops.aten.contiguous.default(transpose_24)
    contiguous_19 = torch.ops.aten.contiguous.default(transpose_25)
    contiguous_20 = torch.ops.aten.contiguous.default(transpose_26)
    scaled_dot_product_attention_6 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_18, contiguous_19, contiguous_20, slice_30)
    transpose_27 = torch.ops.aten.transpose.int(scaled_dot_product_attention_6, 1, 2)
    reshape_7 = torch.ops.aten.reshape.default(transpose_27, [1, 1023, -1])
    view_72 = torch.ops.aten.view.default(reshape_7, [-1, 768])
    addmm_25 = torch.ops.aten.addmm.default(p_model_transformer_h_6_attn_c_proj_bias, view_72, p_model_transformer_h_6_attn_c_proj_weight)
    view_73 = torch.ops.aten.view.default(addmm_25, [1, 1023, 768])
    dropout_13 = torch.ops.aten.dropout.default(view_73, 0.1, False)
    add_25 = torch.ops.aten.add.Tensor(dropout_13, add_24)
    layer_norm_13 = torch.ops.aten.layer_norm.default(add_25, [768], p_model_transformer_h_6_ln_2_weight, p_model_transformer_h_6_ln_2_bias)
    view_74 = torch.ops.aten.view.default(layer_norm_13, [-1, 768])
    addmm_26 = torch.ops.aten.addmm.default(p_model_transformer_h_6_mlp_c_fc_bias, view_74, p_model_transformer_h_6_mlp_c_fc_weight)
    view_75 = torch.ops.aten.view.default(addmm_26, [1, 1023, 3072])
    mul_24 = torch.ops.aten.mul.Tensor(view_75, 0.5)
    pow_7 = torch.ops.aten.pow.Tensor_Scalar(view_75, 3.0)
    mul_25 = torch.ops.aten.mul.Tensor(pow_7, 0.044715)
    add_26 = torch.ops.aten.add.Tensor(view_75, mul_25)
    mul_26 = torch.ops.aten.mul.Tensor(add_26, 0.7978845608028654)
    tanh_6 = torch.ops.aten.tanh.default(mul_26)
    add_27 = torch.ops.aten.add.Tensor(tanh_6, 1.0)
    mul_27 = torch.ops.aten.mul.Tensor(mul_24, add_27)
    view_76 = torch.ops.aten.view.default(mul_27, [-1, 3072])
    addmm_27 = torch.ops.aten.addmm.default(p_model_transformer_h_6_mlp_c_proj_bias, view_76, p_model_transformer_h_6_mlp_c_proj_weight)
    view_77 = torch.ops.aten.view.default(addmm_27, [1, 1023, 768])
    dropout_14 = torch.ops.aten.dropout.default(view_77, 0.1, False)
    add_28 = torch.ops.aten.add.Tensor(add_25, dropout_14)
    layer_norm_14 = torch.ops.aten.layer_norm.default(add_28, [768], p_model_transformer_h_7_ln_1_weight, p_model_transformer_h_7_ln_1_bias)
    view_78 = torch.ops.aten.view.default(layer_norm_14, [-1, 768])
    addmm_28 = torch.ops.aten.addmm.default(p_model_transformer_h_7_attn_c_attn_bias, view_78, p_model_transformer_h_7_attn_c_attn_weight)
    view_79 = torch.ops.aten.view.default(addmm_28, [1, 1023, 2304])
    split_7 = torch.ops.aten.split.Tensor(view_79, 768, 2)
    getitem_21 = operator.getitem(split_7, 0)
    getitem_22 = operator.getitem(split_7, 1)
    getitem_23 = operator.getitem(split_7, 2)
    view_80 = torch.ops.aten.view.default(getitem_21, [1, 1023, -1, 64])
    transpose_28 = torch.ops.aten.transpose.int(view_80, 1, 2)
    view_81 = torch.ops.aten.view.default(getitem_22, [1, 1023, -1, 64])
    transpose_29 = torch.ops.aten.transpose.int(view_81, 1, 2)
    view_82 = torch.ops.aten.view.default(getitem_23, [1, 1023, -1, 64])
    transpose_30 = torch.ops.aten.transpose.int(view_82, 1, 2)
    slice_31 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_32 = torch.ops.aten.slice.Tensor(slice_31, 1, 0, 9223372036854775807)
    slice_33 = torch.ops.aten.slice.Tensor(slice_32, 2, 0, 9223372036854775807)
    slice_34 = torch.ops.aten.slice.Tensor(slice_33, 3, 0, 1023)
    contiguous_21 = torch.ops.aten.contiguous.default(transpose_28)
    contiguous_22 = torch.ops.aten.contiguous.default(transpose_29)
    contiguous_23 = torch.ops.aten.contiguous.default(transpose_30)
    scaled_dot_product_attention_7 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_21, contiguous_22, contiguous_23, slice_34)
    transpose_31 = torch.ops.aten.transpose.int(scaled_dot_product_attention_7, 1, 2)
    reshape_8 = torch.ops.aten.reshape.default(transpose_31, [1, 1023, -1])
    view_83 = torch.ops.aten.view.default(reshape_8, [-1, 768])
    addmm_29 = torch.ops.aten.addmm.default(p_model_transformer_h_7_attn_c_proj_bias, view_83, p_model_transformer_h_7_attn_c_proj_weight)
    view_84 = torch.ops.aten.view.default(addmm_29, [1, 1023, 768])
    dropout_15 = torch.ops.aten.dropout.default(view_84, 0.1, False)
    add_29 = torch.ops.aten.add.Tensor(dropout_15, add_28)
    layer_norm_15 = torch.ops.aten.layer_norm.default(add_29, [768], p_model_transformer_h_7_ln_2_weight, p_model_transformer_h_7_ln_2_bias)
    view_85 = torch.ops.aten.view.default(layer_norm_15, [-1, 768])
    addmm_30 = torch.ops.aten.addmm.default(p_model_transformer_h_7_mlp_c_fc_bias, view_85, p_model_transformer_h_7_mlp_c_fc_weight)
    view_86 = torch.ops.aten.view.default(addmm_30, [1, 1023, 3072])
    mul_28 = torch.ops.aten.mul.Tensor(view_86, 0.5)
    pow_8 = torch.ops.aten.pow.Tensor_Scalar(view_86, 3.0)
    mul_29 = torch.ops.aten.mul.Tensor(pow_8, 0.044715)
    add_30 = torch.ops.aten.add.Tensor(view_86, mul_29)
    mul_30 = torch.ops.aten.mul.Tensor(add_30, 0.7978845608028654)
    tanh_7 = torch.ops.aten.tanh.default(mul_30)
    add_31 = torch.ops.aten.add.Tensor(tanh_7, 1.0)
    mul_31 = torch.ops.aten.mul.Tensor(mul_28, add_31)
    view_87 = torch.ops.aten.view.default(mul_31, [-1, 3072])
    addmm_31 = torch.ops.aten.addmm.default(p_model_transformer_h_7_mlp_c_proj_bias, view_87, p_model_transformer_h_7_mlp_c_proj_weight)
    view_88 = torch.ops.aten.view.default(addmm_31, [1, 1023, 768])
    dropout_16 = torch.ops.aten.dropout.default(view_88, 0.1, False)
    add_32 = torch.ops.aten.add.Tensor(add_29, dropout_16)
    layer_norm_16 = torch.ops.aten.layer_norm.default(add_32, [768], p_model_transformer_h_8_ln_1_weight, p_model_transformer_h_8_ln_1_bias)
    view_89 = torch.ops.aten.view.default(layer_norm_16, [-1, 768])
    addmm_32 = torch.ops.aten.addmm.default(p_model_transformer_h_8_attn_c_attn_bias, view_89, p_model_transformer_h_8_attn_c_attn_weight)
    view_90 = torch.ops.aten.view.default(addmm_32, [1, 1023, 2304])
    split_8 = torch.ops.aten.split.Tensor(view_90, 768, 2)
    getitem_24 = operator.getitem(split_8, 0)
    getitem_25 = operator.getitem(split_8, 1)
    getitem_26 = operator.getitem(split_8, 2)
    view_91 = torch.ops.aten.view.default(getitem_24, [1, 1023, -1, 64])
    transpose_32 = torch.ops.aten.transpose.int(view_91, 1, 2)
    view_92 = torch.ops.aten.view.default(getitem_25, [1, 1023, -1, 64])
    transpose_33 = torch.ops.aten.transpose.int(view_92, 1, 2)
    view_93 = torch.ops.aten.view.default(getitem_26, [1, 1023, -1, 64])
    transpose_34 = torch.ops.aten.transpose.int(view_93, 1, 2)
    slice_35 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_36 = torch.ops.aten.slice.Tensor(slice_35, 1, 0, 9223372036854775807)
    slice_37 = torch.ops.aten.slice.Tensor(slice_36, 2, 0, 9223372036854775807)
    slice_38 = torch.ops.aten.slice.Tensor(slice_37, 3, 0, 1023)
    contiguous_24 = torch.ops.aten.contiguous.default(transpose_32)
    contiguous_25 = torch.ops.aten.contiguous.default(transpose_33)
    contiguous_26 = torch.ops.aten.contiguous.default(transpose_34)
    scaled_dot_product_attention_8 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_24, contiguous_25, contiguous_26, slice_38)
    transpose_35 = torch.ops.aten.transpose.int(scaled_dot_product_attention_8, 1, 2)
    reshape_9 = torch.ops.aten.reshape.default(transpose_35, [1, 1023, -1])
    view_94 = torch.ops.aten.view.default(reshape_9, [-1, 768])
    addmm_33 = torch.ops.aten.addmm.default(p_model_transformer_h_8_attn_c_proj_bias, view_94, p_model_transformer_h_8_attn_c_proj_weight)
    view_95 = torch.ops.aten.view.default(addmm_33, [1, 1023, 768])
    dropout_17 = torch.ops.aten.dropout.default(view_95, 0.1, False)
    add_33 = torch.ops.aten.add.Tensor(dropout_17, add_32)
    layer_norm_17 = torch.ops.aten.layer_norm.default(add_33, [768], p_model_transformer_h_8_ln_2_weight, p_model_transformer_h_8_ln_2_bias)
    view_96 = torch.ops.aten.view.default(layer_norm_17, [-1, 768])
    addmm_34 = torch.ops.aten.addmm.default(p_model_transformer_h_8_mlp_c_fc_bias, view_96, p_model_transformer_h_8_mlp_c_fc_weight)
    view_97 = torch.ops.aten.view.default(addmm_34, [1, 1023, 3072])
    mul_32 = torch.ops.aten.mul.Tensor(view_97, 0.5)
    pow_9 = torch.ops.aten.pow.Tensor_Scalar(view_97, 3.0)
    mul_33 = torch.ops.aten.mul.Tensor(pow_9, 0.044715)
    add_34 = torch.ops.aten.add.Tensor(view_97, mul_33)
    mul_34 = torch.ops.aten.mul.Tensor(add_34, 0.7978845608028654)
    tanh_8 = torch.ops.aten.tanh.default(mul_34)
    add_35 = torch.ops.aten.add.Tensor(tanh_8, 1.0)
    mul_35 = torch.ops.aten.mul.Tensor(mul_32, add_35)
    view_98 = torch.ops.aten.view.default(mul_35, [-1, 3072])
    addmm_35 = torch.ops.aten.addmm.default(p_model_transformer_h_8_mlp_c_proj_bias, view_98, p_model_transformer_h_8_mlp_c_proj_weight)
    view_99 = torch.ops.aten.view.default(addmm_35, [1, 1023, 768])
    dropout_18 = torch.ops.aten.dropout.default(view_99, 0.1, False)
    add_36 = torch.ops.aten.add.Tensor(add_33, dropout_18)
    layer_norm_18 = torch.ops.aten.layer_norm.default(add_36, [768], p_model_transformer_h_9_ln_1_weight, p_model_transformer_h_9_ln_1_bias)
    view_100 = torch.ops.aten.view.default(layer_norm_18, [-1, 768])
    addmm_36 = torch.ops.aten.addmm.default(p_model_transformer_h_9_attn_c_attn_bias, view_100, p_model_transformer_h_9_attn_c_attn_weight)
    view_101 = torch.ops.aten.view.default(addmm_36, [1, 1023, 2304])
    split_9 = torch.ops.aten.split.Tensor(view_101, 768, 2)
    getitem_27 = operator.getitem(split_9, 0)
    getitem_28 = operator.getitem(split_9, 1)
    getitem_29 = operator.getitem(split_9, 2)
    view_102 = torch.ops.aten.view.default(getitem_27, [1, 1023, -1, 64])
    transpose_36 = torch.ops.aten.transpose.int(view_102, 1, 2)
    view_103 = torch.ops.aten.view.default(getitem_28, [1, 1023, -1, 64])
    transpose_37 = torch.ops.aten.transpose.int(view_103, 1, 2)
    view_104 = torch.ops.aten.view.default(getitem_29, [1, 1023, -1, 64])
    transpose_38 = torch.ops.aten.transpose.int(view_104, 1, 2)
    slice_39 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_40 = torch.ops.aten.slice.Tensor(slice_39, 1, 0, 9223372036854775807)
    slice_41 = torch.ops.aten.slice.Tensor(slice_40, 2, 0, 9223372036854775807)
    slice_42 = torch.ops.aten.slice.Tensor(slice_41, 3, 0, 1023)
    contiguous_27 = torch.ops.aten.contiguous.default(transpose_36)
    contiguous_28 = torch.ops.aten.contiguous.default(transpose_37)
    contiguous_29 = torch.ops.aten.contiguous.default(transpose_38)
    scaled_dot_product_attention_9 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_27, contiguous_28, contiguous_29, slice_42)
    transpose_39 = torch.ops.aten.transpose.int(scaled_dot_product_attention_9, 1, 2)
    reshape_10 = torch.ops.aten.reshape.default(transpose_39, [1, 1023, -1])
    view_105 = torch.ops.aten.view.default(reshape_10, [-1, 768])
    addmm_37 = torch.ops.aten.addmm.default(p_model_transformer_h_9_attn_c_proj_bias, view_105, p_model_transformer_h_9_attn_c_proj_weight)
    view_106 = torch.ops.aten.view.default(addmm_37, [1, 1023, 768])
    dropout_19 = torch.ops.aten.dropout.default(view_106, 0.1, False)
    add_37 = torch.ops.aten.add.Tensor(dropout_19, add_36)
    layer_norm_19 = torch.ops.aten.layer_norm.default(add_37, [768], p_model_transformer_h_9_ln_2_weight, p_model_transformer_h_9_ln_2_bias)
    view_107 = torch.ops.aten.view.default(layer_norm_19, [-1, 768])
    addmm_38 = torch.ops.aten.addmm.default(p_model_transformer_h_9_mlp_c_fc_bias, view_107, p_model_transformer_h_9_mlp_c_fc_weight)
    view_108 = torch.ops.aten.view.default(addmm_38, [1, 1023, 3072])
    mul_36 = torch.ops.aten.mul.Tensor(view_108, 0.5)
    pow_10 = torch.ops.aten.pow.Tensor_Scalar(view_108, 3.0)
    mul_37 = torch.ops.aten.mul.Tensor(pow_10, 0.044715)
    add_38 = torch.ops.aten.add.Tensor(view_108, mul_37)
    mul_38 = torch.ops.aten.mul.Tensor(add_38, 0.7978845608028654)
    tanh_9 = torch.ops.aten.tanh.default(mul_38)
    add_39 = torch.ops.aten.add.Tensor(tanh_9, 1.0)
    mul_39 = torch.ops.aten.mul.Tensor(mul_36, add_39)
    view_109 = torch.ops.aten.view.default(mul_39, [-1, 3072])
    addmm_39 = torch.ops.aten.addmm.default(p_model_transformer_h_9_mlp_c_proj_bias, view_109, p_model_transformer_h_9_mlp_c_proj_weight)
    view_110 = torch.ops.aten.view.default(addmm_39, [1, 1023, 768])
    dropout_20 = torch.ops.aten.dropout.default(view_110, 0.1, False)
    add_40 = torch.ops.aten.add.Tensor(add_37, dropout_20)
    layer_norm_20 = torch.ops.aten.layer_norm.default(add_40, [768], p_model_transformer_h_10_ln_1_weight, p_model_transformer_h_10_ln_1_bias)
    view_111 = torch.ops.aten.view.default(layer_norm_20, [-1, 768])
    addmm_40 = torch.ops.aten.addmm.default(p_model_transformer_h_10_attn_c_attn_bias, view_111, p_model_transformer_h_10_attn_c_attn_weight)
    view_112 = torch.ops.aten.view.default(addmm_40, [1, 1023, 2304])
    split_10 = torch.ops.aten.split.Tensor(view_112, 768, 2)
    getitem_30 = operator.getitem(split_10, 0)
    getitem_31 = operator.getitem(split_10, 1)
    getitem_32 = operator.getitem(split_10, 2)
    view_113 = torch.ops.aten.view.default(getitem_30, [1, 1023, -1, 64])
    transpose_40 = torch.ops.aten.transpose.int(view_113, 1, 2)
    view_114 = torch.ops.aten.view.default(getitem_31, [1, 1023, -1, 64])
    transpose_41 = torch.ops.aten.transpose.int(view_114, 1, 2)
    view_115 = torch.ops.aten.view.default(getitem_32, [1, 1023, -1, 64])
    transpose_42 = torch.ops.aten.transpose.int(view_115, 1, 2)
    slice_43 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_44 = torch.ops.aten.slice.Tensor(slice_43, 1, 0, 9223372036854775807)
    slice_45 = torch.ops.aten.slice.Tensor(slice_44, 2, 0, 9223372036854775807)
    slice_46 = torch.ops.aten.slice.Tensor(slice_45, 3, 0, 1023)
    contiguous_30 = torch.ops.aten.contiguous.default(transpose_40)
    contiguous_31 = torch.ops.aten.contiguous.default(transpose_41)
    contiguous_32 = torch.ops.aten.contiguous.default(transpose_42)
    scaled_dot_product_attention_10 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_30, contiguous_31, contiguous_32, slice_46)
    transpose_43 = torch.ops.aten.transpose.int(scaled_dot_product_attention_10, 1, 2)
    reshape_11 = torch.ops.aten.reshape.default(transpose_43, [1, 1023, -1])
    view_116 = torch.ops.aten.view.default(reshape_11, [-1, 768])
    addmm_41 = torch.ops.aten.addmm.default(p_model_transformer_h_10_attn_c_proj_bias, view_116, p_model_transformer_h_10_attn_c_proj_weight)
    view_117 = torch.ops.aten.view.default(addmm_41, [1, 1023, 768])
    dropout_21 = torch.ops.aten.dropout.default(view_117, 0.1, False)
    add_41 = torch.ops.aten.add.Tensor(dropout_21, add_40)
    layer_norm_21 = torch.ops.aten.layer_norm.default(add_41, [768], p_model_transformer_h_10_ln_2_weight, p_model_transformer_h_10_ln_2_bias)
    view_118 = torch.ops.aten.view.default(layer_norm_21, [-1, 768])
    addmm_42 = torch.ops.aten.addmm.default(p_model_transformer_h_10_mlp_c_fc_bias, view_118, p_model_transformer_h_10_mlp_c_fc_weight)
    view_119 = torch.ops.aten.view.default(addmm_42, [1, 1023, 3072])
    mul_40 = torch.ops.aten.mul.Tensor(view_119, 0.5)
    pow_11 = torch.ops.aten.pow.Tensor_Scalar(view_119, 3.0)
    mul_41 = torch.ops.aten.mul.Tensor(pow_11, 0.044715)
    add_42 = torch.ops.aten.add.Tensor(view_119, mul_41)
    mul_42 = torch.ops.aten.mul.Tensor(add_42, 0.7978845608028654)
    tanh_10 = torch.ops.aten.tanh.default(mul_42)
    add_43 = torch.ops.aten.add.Tensor(tanh_10, 1.0)
    mul_43 = torch.ops.aten.mul.Tensor(mul_40, add_43)
    view_120 = torch.ops.aten.view.default(mul_43, [-1, 3072])
    addmm_43 = torch.ops.aten.addmm.default(p_model_transformer_h_10_mlp_c_proj_bias, view_120, p_model_transformer_h_10_mlp_c_proj_weight)
    view_121 = torch.ops.aten.view.default(addmm_43, [1, 1023, 768])
    dropout_22 = torch.ops.aten.dropout.default(view_121, 0.1, False)
    add_44 = torch.ops.aten.add.Tensor(add_41, dropout_22)
    layer_norm_22 = torch.ops.aten.layer_norm.default(add_44, [768], p_model_transformer_h_11_ln_1_weight, p_model_transformer_h_11_ln_1_bias)
    view_122 = torch.ops.aten.view.default(layer_norm_22, [-1, 768])
    addmm_44 = torch.ops.aten.addmm.default(p_model_transformer_h_11_attn_c_attn_bias, view_122, p_model_transformer_h_11_attn_c_attn_weight)
    view_123 = torch.ops.aten.view.default(addmm_44, [1, 1023, 2304])
    split_11 = torch.ops.aten.split.Tensor(view_123, 768, 2)
    getitem_33 = operator.getitem(split_11, 0)
    getitem_34 = operator.getitem(split_11, 1)
    getitem_35 = operator.getitem(split_11, 2)
    view_124 = torch.ops.aten.view.default(getitem_33, [1, 1023, -1, 64])
    transpose_44 = torch.ops.aten.transpose.int(view_124, 1, 2)
    view_125 = torch.ops.aten.view.default(getitem_34, [1, 1023, -1, 64])
    transpose_45 = torch.ops.aten.transpose.int(view_125, 1, 2)
    view_126 = torch.ops.aten.view.default(getitem_35, [1, 1023, -1, 64])
    transpose_46 = torch.ops.aten.transpose.int(view_126, 1, 2)
    slice_47 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_48 = torch.ops.aten.slice.Tensor(slice_47, 1, 0, 9223372036854775807)
    slice_49 = torch.ops.aten.slice.Tensor(slice_48, 2, 0, 9223372036854775807)
    slice_50 = torch.ops.aten.slice.Tensor(slice_49, 3, 0, 1023)
    contiguous_33 = torch.ops.aten.contiguous.default(transpose_44)
    contiguous_34 = torch.ops.aten.contiguous.default(transpose_45)
    contiguous_35 = torch.ops.aten.contiguous.default(transpose_46)
    scaled_dot_product_attention_11 = torch.ops.aten.scaled_dot_product_attention.default(contiguous_33, contiguous_34, contiguous_35, slice_50)
    transpose_47 = torch.ops.aten.transpose.int(scaled_dot_product_attention_11, 1, 2)
    reshape_12 = torch.ops.aten.reshape.default(transpose_47, [1, 1023, -1])
    view_127 = torch.ops.aten.view.default(reshape_12, [-1, 768])
    addmm_45 = torch.ops.aten.addmm.default(p_model_transformer_h_11_attn_c_proj_bias, view_127, p_model_transformer_h_11_attn_c_proj_weight)
    view_128 = torch.ops.aten.view.default(addmm_45, [1, 1023, 768])
    dropout_23 = torch.ops.aten.dropout.default(view_128, 0.1, False)
    add_45 = torch.ops.aten.add.Tensor(dropout_23, add_44)
    layer_norm_23 = torch.ops.aten.layer_norm.default(add_45, [768], p_model_transformer_h_11_ln_2_weight, p_model_transformer_h_11_ln_2_bias)
    view_129 = torch.ops.aten.view.default(layer_norm_23, [-1, 768])
    addmm_46 = torch.ops.aten.addmm.default(p_model_transformer_h_11_mlp_c_fc_bias, view_129, p_model_transformer_h_11_mlp_c_fc_weight)
    view_130 = torch.ops.aten.view.default(addmm_46, [1, 1023, 3072])
    mul_44 = torch.ops.aten.mul.Tensor(view_130, 0.5)
    pow_12 = torch.ops.aten.pow.Tensor_Scalar(view_130, 3.0)
    mul_45 = torch.ops.aten.mul.Tensor(pow_12, 0.044715)
    add_46 = torch.ops.aten.add.Tensor(view_130, mul_45)
    mul_46 = torch.ops.aten.mul.Tensor(add_46, 0.7978845608028654)
    tanh_11 = torch.ops.aten.tanh.default(mul_46)
    add_47 = torch.ops.aten.add.Tensor(tanh_11, 1.0)
    mul_47 = torch.ops.aten.mul.Tensor(mul_44, add_47)
    view_131 = torch.ops.aten.view.default(mul_47, [-1, 3072])
    addmm_47 = torch.ops.aten.addmm.default(p_model_transformer_h_11_mlp_c_proj_bias, view_131, p_model_transformer_h_11_mlp_c_proj_weight)
    view_132 = torch.ops.aten.view.default(addmm_47, [1, 1023, 768])
    dropout_24 = torch.ops.aten.dropout.default(view_132, 0.1, False)
    add_48 = torch.ops.aten.add.Tensor(add_45, dropout_24)
    layer_norm_24 = torch.ops.aten.layer_norm.default(add_48, [768], p_model_transformer_ln_f_weight, p_model_transformer_ln_f_bias)
    view_133 = torch.ops.aten.view.default(layer_norm_24, [-1, 1023, 768])
    linear = torch.ops.aten.linear.default(view_133, p_model_lm_head_weight)
    return (linear,)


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

    model_name = "gpt2"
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