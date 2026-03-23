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

    ph['c_model_transformer_h_0_attn_attention_lifted_tensor_0'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_1_attn_attention_lifted_tensor_1'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_2_attn_attention_lifted_tensor_2'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_3_attn_attention_lifted_tensor_3'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_4_attn_attention_lifted_tensor_4'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_5_attn_attention_lifted_tensor_5'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_6_attn_attention_lifted_tensor_6'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_7_attn_attention_lifted_tensor_7'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_8_attn_attention_lifted_tensor_8'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_9_attn_attention_lifted_tensor_9'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_10_attn_attention_lifted_tensor_10'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_11_attn_attention_lifted_tensor_11'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_12_attn_attention_lifted_tensor_12'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_13_attn_attention_lifted_tensor_13'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_14_attn_attention_lifted_tensor_14'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_15_attn_attention_lifted_tensor_15'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_16_attn_attention_lifted_tensor_16'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_17_attn_attention_lifted_tensor_17'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_18_attn_attention_lifted_tensor_18'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_19_attn_attention_lifted_tensor_19'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_20_attn_attention_lifted_tensor_20'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_21_attn_attention_lifted_tensor_21'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_22_attn_attention_lifted_tensor_22'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_23_attn_attention_lifted_tensor_23'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_24_attn_attention_lifted_tensor_24'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_25_attn_attention_lifted_tensor_25'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_26_attn_attention_lifted_tensor_26'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_27_attn_attention_lifted_tensor_27'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_28_attn_attention_lifted_tensor_28'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_29_attn_attention_lifted_tensor_29'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_30_attn_attention_lifted_tensor_30'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
    ph['c_model_transformer_h_31_attn_attention_lifted_tensor_31'] = torch.tensor(-3.4028234663852886e+38, dtype=torch.float32)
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
        'p_model_transformer_wte_weight'
        'p_model_transformer_wpe_weight'
        'p_model_transformer_h_0_ln_1_weight'
        'p_model_transformer_h_0_ln_1_bias'
        'p_model_transformer_h_0_attn_attention_q_proj_weight'
        'p_model_transformer_h_0_attn_attention_k_proj_weight'
        'p_model_transformer_h_0_attn_attention_v_proj_weight'
        'p_model_transformer_h_0_attn_attention_out_proj_weight'
        'p_model_transformer_h_0_attn_attention_out_proj_bias'
        'p_model_transformer_h_0_ln_2_weight'
        'p_model_transformer_h_0_ln_2_bias'
        'p_model_transformer_h_0_mlp_c_fc_weight'
        'p_model_transformer_h_0_mlp_c_fc_bias'
        'p_model_transformer_h_0_mlp_c_proj_weight'
        'p_model_transformer_h_0_mlp_c_proj_bias'
        'p_model_transformer_h_1_ln_1_weight'
        'p_model_transformer_h_1_ln_1_bias'
        'p_model_transformer_h_1_attn_attention_q_proj_weight'
        'p_model_transformer_h_1_attn_attention_k_proj_weight'
        'p_model_transformer_h_1_attn_attention_v_proj_weight'
        'p_model_transformer_h_1_attn_attention_out_proj_weight'
        'p_model_transformer_h_1_attn_attention_out_proj_bias'
        'p_model_transformer_h_1_ln_2_weight'
        'p_model_transformer_h_1_ln_2_bias'
        'p_model_transformer_h_1_mlp_c_fc_weight'
        'p_model_transformer_h_1_mlp_c_fc_bias'
        'p_model_transformer_h_1_mlp_c_proj_weight'
        'p_model_transformer_h_1_mlp_c_proj_bias'
        'p_model_transformer_h_2_ln_1_weight'
        'p_model_transformer_h_2_ln_1_bias'
        'p_model_transformer_h_2_attn_attention_q_proj_weight'
        'p_model_transformer_h_2_attn_attention_k_proj_weight'
        'p_model_transformer_h_2_attn_attention_v_proj_weight'
        'p_model_transformer_h_2_attn_attention_out_proj_weight'
        'p_model_transformer_h_2_attn_attention_out_proj_bias'
        'p_model_transformer_h_2_ln_2_weight'
        'p_model_transformer_h_2_ln_2_bias'
        'p_model_transformer_h_2_mlp_c_fc_weight'
        'p_model_transformer_h_2_mlp_c_fc_bias'
        'p_model_transformer_h_2_mlp_c_proj_weight'
        'p_model_transformer_h_2_mlp_c_proj_bias'
        'p_model_transformer_h_3_ln_1_weight'
        'p_model_transformer_h_3_ln_1_bias'
        'p_model_transformer_h_3_attn_attention_q_proj_weight'
        'p_model_transformer_h_3_attn_attention_k_proj_weight'
        'p_model_transformer_h_3_attn_attention_v_proj_weight'
        'p_model_transformer_h_3_attn_attention_out_proj_weight'
        'p_model_transformer_h_3_attn_attention_out_proj_bias'
        'p_model_transformer_h_3_ln_2_weight'
        'p_model_transformer_h_3_ln_2_bias'
        'p_model_transformer_h_3_mlp_c_fc_weight'
        'p_model_transformer_h_3_mlp_c_fc_bias'
        'p_model_transformer_h_3_mlp_c_proj_weight'
        'p_model_transformer_h_3_mlp_c_proj_bias'
        'p_model_transformer_h_4_ln_1_weight'
        'p_model_transformer_h_4_ln_1_bias'
        'p_model_transformer_h_4_attn_attention_q_proj_weight'
        'p_model_transformer_h_4_attn_attention_k_proj_weight'
        'p_model_transformer_h_4_attn_attention_v_proj_weight'
        'p_model_transformer_h_4_attn_attention_out_proj_weight'
        'p_model_transformer_h_4_attn_attention_out_proj_bias'
        'p_model_transformer_h_4_ln_2_weight'
        'p_model_transformer_h_4_ln_2_bias'
        'p_model_transformer_h_4_mlp_c_fc_weight'
        'p_model_transformer_h_4_mlp_c_fc_bias'
        'p_model_transformer_h_4_mlp_c_proj_weight'
        'p_model_transformer_h_4_mlp_c_proj_bias'
        'p_model_transformer_h_5_ln_1_weight'
        'p_model_transformer_h_5_ln_1_bias'
        'p_model_transformer_h_5_attn_attention_q_proj_weight'
        'p_model_transformer_h_5_attn_attention_k_proj_weight'
        'p_model_transformer_h_5_attn_attention_v_proj_weight'
        'p_model_transformer_h_5_attn_attention_out_proj_weight'
        'p_model_transformer_h_5_attn_attention_out_proj_bias'
        'p_model_transformer_h_5_ln_2_weight'
        'p_model_transformer_h_5_ln_2_bias'
        'p_model_transformer_h_5_mlp_c_fc_weight'
        'p_model_transformer_h_5_mlp_c_fc_bias'
        'p_model_transformer_h_5_mlp_c_proj_weight'
        'p_model_transformer_h_5_mlp_c_proj_bias'
        'p_model_transformer_h_6_ln_1_weight'
        'p_model_transformer_h_6_ln_1_bias'
        'p_model_transformer_h_6_attn_attention_q_proj_weight'
        'p_model_transformer_h_6_attn_attention_k_proj_weight'
        'p_model_transformer_h_6_attn_attention_v_proj_weight'
        'p_model_transformer_h_6_attn_attention_out_proj_weight'
        'p_model_transformer_h_6_attn_attention_out_proj_bias'
        'p_model_transformer_h_6_ln_2_weight'
        'p_model_transformer_h_6_ln_2_bias'
        'p_model_transformer_h_6_mlp_c_fc_weight'
        'p_model_transformer_h_6_mlp_c_fc_bias'
        'p_model_transformer_h_6_mlp_c_proj_weight'
        'p_model_transformer_h_6_mlp_c_proj_bias'
        'p_model_transformer_h_7_ln_1_weight'
        'p_model_transformer_h_7_ln_1_bias'
        'p_model_transformer_h_7_attn_attention_q_proj_weight'
        'p_model_transformer_h_7_attn_attention_k_proj_weight'
        'p_model_transformer_h_7_attn_attention_v_proj_weight'
        'p_model_transformer_h_7_attn_attention_out_proj_weight'
        'p_model_transformer_h_7_attn_attention_out_proj_bias'
        'p_model_transformer_h_7_ln_2_weight'
        'p_model_transformer_h_7_ln_2_bias'
        'p_model_transformer_h_7_mlp_c_fc_weight'
        'p_model_transformer_h_7_mlp_c_fc_bias'
        'p_model_transformer_h_7_mlp_c_proj_weight'
        'p_model_transformer_h_7_mlp_c_proj_bias'
        'p_model_transformer_h_8_ln_1_weight'
        'p_model_transformer_h_8_ln_1_bias'
        'p_model_transformer_h_8_attn_attention_q_proj_weight'
        'p_model_transformer_h_8_attn_attention_k_proj_weight'
        'p_model_transformer_h_8_attn_attention_v_proj_weight'
        'p_model_transformer_h_8_attn_attention_out_proj_weight'
        'p_model_transformer_h_8_attn_attention_out_proj_bias'
        'p_model_transformer_h_8_ln_2_weight'
        'p_model_transformer_h_8_ln_2_bias'
        'p_model_transformer_h_8_mlp_c_fc_weight'
        'p_model_transformer_h_8_mlp_c_fc_bias'
        'p_model_transformer_h_8_mlp_c_proj_weight'
        'p_model_transformer_h_8_mlp_c_proj_bias'
        'p_model_transformer_h_9_ln_1_weight'
        'p_model_transformer_h_9_ln_1_bias'
        'p_model_transformer_h_9_attn_attention_q_proj_weight'
        'p_model_transformer_h_9_attn_attention_k_proj_weight'
        'p_model_transformer_h_9_attn_attention_v_proj_weight'
        'p_model_transformer_h_9_attn_attention_out_proj_weight'
        'p_model_transformer_h_9_attn_attention_out_proj_bias'
        'p_model_transformer_h_9_ln_2_weight'
        'p_model_transformer_h_9_ln_2_bias'
        'p_model_transformer_h_9_mlp_c_fc_weight'
        'p_model_transformer_h_9_mlp_c_fc_bias'
        'p_model_transformer_h_9_mlp_c_proj_weight'
        'p_model_transformer_h_9_mlp_c_proj_bias'
        'p_model_transformer_h_10_ln_1_weight'
        'p_model_transformer_h_10_ln_1_bias'
        'p_model_transformer_h_10_attn_attention_q_proj_weight'
        'p_model_transformer_h_10_attn_attention_k_proj_weight'
        'p_model_transformer_h_10_attn_attention_v_proj_weight'
        'p_model_transformer_h_10_attn_attention_out_proj_weight'
        'p_model_transformer_h_10_attn_attention_out_proj_bias'
        'p_model_transformer_h_10_ln_2_weight'
        'p_model_transformer_h_10_ln_2_bias'
        'p_model_transformer_h_10_mlp_c_fc_weight'
        'p_model_transformer_h_10_mlp_c_fc_bias'
        'p_model_transformer_h_10_mlp_c_proj_weight'
        'p_model_transformer_h_10_mlp_c_proj_bias'
        'p_model_transformer_h_11_ln_1_weight'
        'p_model_transformer_h_11_ln_1_bias'
        'p_model_transformer_h_11_attn_attention_q_proj_weight'
        'p_model_transformer_h_11_attn_attention_k_proj_weight'
        'p_model_transformer_h_11_attn_attention_v_proj_weight'
        'p_model_transformer_h_11_attn_attention_out_proj_weight'
        'p_model_transformer_h_11_attn_attention_out_proj_bias'
        'p_model_transformer_h_11_ln_2_weight'
        'p_model_transformer_h_11_ln_2_bias'
        'p_model_transformer_h_11_mlp_c_fc_weight'
        'p_model_transformer_h_11_mlp_c_fc_bias'
        'p_model_transformer_h_11_mlp_c_proj_weight'
        'p_model_transformer_h_11_mlp_c_proj_bias'
        'p_model_transformer_h_12_ln_1_weight'
        'p_model_transformer_h_12_ln_1_bias'
        'p_model_transformer_h_12_attn_attention_q_proj_weight'
        'p_model_transformer_h_12_attn_attention_k_proj_weight'
        'p_model_transformer_h_12_attn_attention_v_proj_weight'
        'p_model_transformer_h_12_attn_attention_out_proj_weight'
        'p_model_transformer_h_12_attn_attention_out_proj_bias'
        'p_model_transformer_h_12_ln_2_weight'
        'p_model_transformer_h_12_ln_2_bias'
        'p_model_transformer_h_12_mlp_c_fc_weight'
        'p_model_transformer_h_12_mlp_c_fc_bias'
        'p_model_transformer_h_12_mlp_c_proj_weight'
        'p_model_transformer_h_12_mlp_c_proj_bias'
        'p_model_transformer_h_13_ln_1_weight'
        'p_model_transformer_h_13_ln_1_bias'
        'p_model_transformer_h_13_attn_attention_q_proj_weight'
        'p_model_transformer_h_13_attn_attention_k_proj_weight'
        'p_model_transformer_h_13_attn_attention_v_proj_weight'
        'p_model_transformer_h_13_attn_attention_out_proj_weight'
        'p_model_transformer_h_13_attn_attention_out_proj_bias'
        'p_model_transformer_h_13_ln_2_weight'
        'p_model_transformer_h_13_ln_2_bias'
        'p_model_transformer_h_13_mlp_c_fc_weight'
        'p_model_transformer_h_13_mlp_c_fc_bias'
        'p_model_transformer_h_13_mlp_c_proj_weight'
        'p_model_transformer_h_13_mlp_c_proj_bias'
        'p_model_transformer_h_14_ln_1_weight'
        'p_model_transformer_h_14_ln_1_bias'
        'p_model_transformer_h_14_attn_attention_q_proj_weight'
        'p_model_transformer_h_14_attn_attention_k_proj_weight'
        'p_model_transformer_h_14_attn_attention_v_proj_weight'
        'p_model_transformer_h_14_attn_attention_out_proj_weight'
        'p_model_transformer_h_14_attn_attention_out_proj_bias'
        'p_model_transformer_h_14_ln_2_weight'
        'p_model_transformer_h_14_ln_2_bias'
        'p_model_transformer_h_14_mlp_c_fc_weight'
        'p_model_transformer_h_14_mlp_c_fc_bias'
        'p_model_transformer_h_14_mlp_c_proj_weight'
        'p_model_transformer_h_14_mlp_c_proj_bias'
        'p_model_transformer_h_15_ln_1_weight'
        'p_model_transformer_h_15_ln_1_bias'
        'p_model_transformer_h_15_attn_attention_q_proj_weight'
        'p_model_transformer_h_15_attn_attention_k_proj_weight'
        'p_model_transformer_h_15_attn_attention_v_proj_weight'
        'p_model_transformer_h_15_attn_attention_out_proj_weight'
        'p_model_transformer_h_15_attn_attention_out_proj_bias'
        'p_model_transformer_h_15_ln_2_weight'
        'p_model_transformer_h_15_ln_2_bias'
        'p_model_transformer_h_15_mlp_c_fc_weight'
        'p_model_transformer_h_15_mlp_c_fc_bias'
        'p_model_transformer_h_15_mlp_c_proj_weight'
        'p_model_transformer_h_15_mlp_c_proj_bias'
        'p_model_transformer_h_16_ln_1_weight'
        'p_model_transformer_h_16_ln_1_bias'
        'p_model_transformer_h_16_attn_attention_q_proj_weight'
        'p_model_transformer_h_16_attn_attention_k_proj_weight'
        'p_model_transformer_h_16_attn_attention_v_proj_weight'
        'p_model_transformer_h_16_attn_attention_out_proj_weight'
        'p_model_transformer_h_16_attn_attention_out_proj_bias'
        'p_model_transformer_h_16_ln_2_weight'
        'p_model_transformer_h_16_ln_2_bias'
        'p_model_transformer_h_16_mlp_c_fc_weight'
        'p_model_transformer_h_16_mlp_c_fc_bias'
        'p_model_transformer_h_16_mlp_c_proj_weight'
        'p_model_transformer_h_16_mlp_c_proj_bias'
        'p_model_transformer_h_17_ln_1_weight'
        'p_model_transformer_h_17_ln_1_bias'
        'p_model_transformer_h_17_attn_attention_q_proj_weight'
        'p_model_transformer_h_17_attn_attention_k_proj_weight'
        'p_model_transformer_h_17_attn_attention_v_proj_weight'
        'p_model_transformer_h_17_attn_attention_out_proj_weight'
        'p_model_transformer_h_17_attn_attention_out_proj_bias'
        'p_model_transformer_h_17_ln_2_weight'
        'p_model_transformer_h_17_ln_2_bias'
        'p_model_transformer_h_17_mlp_c_fc_weight'
        'p_model_transformer_h_17_mlp_c_fc_bias'
        'p_model_transformer_h_17_mlp_c_proj_weight'
        'p_model_transformer_h_17_mlp_c_proj_bias'
        'p_model_transformer_h_18_ln_1_weight'
        'p_model_transformer_h_18_ln_1_bias'
        'p_model_transformer_h_18_attn_attention_q_proj_weight'
        'p_model_transformer_h_18_attn_attention_k_proj_weight'
        'p_model_transformer_h_18_attn_attention_v_proj_weight'
        'p_model_transformer_h_18_attn_attention_out_proj_weight'
        'p_model_transformer_h_18_attn_attention_out_proj_bias'
        'p_model_transformer_h_18_ln_2_weight'
        'p_model_transformer_h_18_ln_2_bias'
        'p_model_transformer_h_18_mlp_c_fc_weight'
        'p_model_transformer_h_18_mlp_c_fc_bias'
        'p_model_transformer_h_18_mlp_c_proj_weight'
        'p_model_transformer_h_18_mlp_c_proj_bias'
        'p_model_transformer_h_19_ln_1_weight'
        'p_model_transformer_h_19_ln_1_bias'
        'p_model_transformer_h_19_attn_attention_q_proj_weight'
        'p_model_transformer_h_19_attn_attention_k_proj_weight'
        'p_model_transformer_h_19_attn_attention_v_proj_weight'
        'p_model_transformer_h_19_attn_attention_out_proj_weight'
        'p_model_transformer_h_19_attn_attention_out_proj_bias'
        'p_model_transformer_h_19_ln_2_weight'
        'p_model_transformer_h_19_ln_2_bias'
        'p_model_transformer_h_19_mlp_c_fc_weight'
        'p_model_transformer_h_19_mlp_c_fc_bias'
        'p_model_transformer_h_19_mlp_c_proj_weight'
        'p_model_transformer_h_19_mlp_c_proj_bias'
        'p_model_transformer_h_20_ln_1_weight'
        'p_model_transformer_h_20_ln_1_bias'
        'p_model_transformer_h_20_attn_attention_q_proj_weight'
        'p_model_transformer_h_20_attn_attention_k_proj_weight'
        'p_model_transformer_h_20_attn_attention_v_proj_weight'
        'p_model_transformer_h_20_attn_attention_out_proj_weight'
        'p_model_transformer_h_20_attn_attention_out_proj_bias'
        'p_model_transformer_h_20_ln_2_weight'
        'p_model_transformer_h_20_ln_2_bias'
        'p_model_transformer_h_20_mlp_c_fc_weight'
        'p_model_transformer_h_20_mlp_c_fc_bias'
        'p_model_transformer_h_20_mlp_c_proj_weight'
        'p_model_transformer_h_20_mlp_c_proj_bias'
        'p_model_transformer_h_21_ln_1_weight'
        'p_model_transformer_h_21_ln_1_bias'
        'p_model_transformer_h_21_attn_attention_q_proj_weight'
        'p_model_transformer_h_21_attn_attention_k_proj_weight'
        'p_model_transformer_h_21_attn_attention_v_proj_weight'
        'p_model_transformer_h_21_attn_attention_out_proj_weight'
        'p_model_transformer_h_21_attn_attention_out_proj_bias'
        'p_model_transformer_h_21_ln_2_weight'
        'p_model_transformer_h_21_ln_2_bias'
        'p_model_transformer_h_21_mlp_c_fc_weight'
        'p_model_transformer_h_21_mlp_c_fc_bias'
        'p_model_transformer_h_21_mlp_c_proj_weight'
        'p_model_transformer_h_21_mlp_c_proj_bias'
        'p_model_transformer_h_22_ln_1_weight'
        'p_model_transformer_h_22_ln_1_bias'
        'p_model_transformer_h_22_attn_attention_q_proj_weight'
        'p_model_transformer_h_22_attn_attention_k_proj_weight'
        'p_model_transformer_h_22_attn_attention_v_proj_weight'
        'p_model_transformer_h_22_attn_attention_out_proj_weight'
        'p_model_transformer_h_22_attn_attention_out_proj_bias'
        'p_model_transformer_h_22_ln_2_weight'
        'p_model_transformer_h_22_ln_2_bias'
        'p_model_transformer_h_22_mlp_c_fc_weight'
        'p_model_transformer_h_22_mlp_c_fc_bias'
        'p_model_transformer_h_22_mlp_c_proj_weight'
        'p_model_transformer_h_22_mlp_c_proj_bias'
        'p_model_transformer_h_23_ln_1_weight'
        'p_model_transformer_h_23_ln_1_bias'
        'p_model_transformer_h_23_attn_attention_q_proj_weight'
        'p_model_transformer_h_23_attn_attention_k_proj_weight'
        'p_model_transformer_h_23_attn_attention_v_proj_weight'
        'p_model_transformer_h_23_attn_attention_out_proj_weight'
        'p_model_transformer_h_23_attn_attention_out_proj_bias'
        'p_model_transformer_h_23_ln_2_weight'
        'p_model_transformer_h_23_ln_2_bias'
        'p_model_transformer_h_23_mlp_c_fc_weight'
        'p_model_transformer_h_23_mlp_c_fc_bias'
        'p_model_transformer_h_23_mlp_c_proj_weight'
        'p_model_transformer_h_23_mlp_c_proj_bias'
        'p_model_transformer_h_24_ln_1_weight'
        'p_model_transformer_h_24_ln_1_bias'
        'p_model_transformer_h_24_attn_attention_q_proj_weight'
        'p_model_transformer_h_24_attn_attention_k_proj_weight'
        'p_model_transformer_h_24_attn_attention_v_proj_weight'
        'p_model_transformer_h_24_attn_attention_out_proj_weight'
        'p_model_transformer_h_24_attn_attention_out_proj_bias'
        'p_model_transformer_h_24_ln_2_weight'
        'p_model_transformer_h_24_ln_2_bias'
        'p_model_transformer_h_24_mlp_c_fc_weight'
        'p_model_transformer_h_24_mlp_c_fc_bias'
        'p_model_transformer_h_24_mlp_c_proj_weight'
        'p_model_transformer_h_24_mlp_c_proj_bias'
        'p_model_transformer_h_25_ln_1_weight'
        'p_model_transformer_h_25_ln_1_bias'
        'p_model_transformer_h_25_attn_attention_q_proj_weight'
        'p_model_transformer_h_25_attn_attention_k_proj_weight'
        'p_model_transformer_h_25_attn_attention_v_proj_weight'
        'p_model_transformer_h_25_attn_attention_out_proj_weight'
        'p_model_transformer_h_25_attn_attention_out_proj_bias'
        'p_model_transformer_h_25_ln_2_weight'
        'p_model_transformer_h_25_ln_2_bias'
        'p_model_transformer_h_25_mlp_c_fc_weight'
        'p_model_transformer_h_25_mlp_c_fc_bias'
        'p_model_transformer_h_25_mlp_c_proj_weight'
        'p_model_transformer_h_25_mlp_c_proj_bias'
        'p_model_transformer_h_26_ln_1_weight'
        'p_model_transformer_h_26_ln_1_bias'
        'p_model_transformer_h_26_attn_attention_q_proj_weight'
        'p_model_transformer_h_26_attn_attention_k_proj_weight'
        'p_model_transformer_h_26_attn_attention_v_proj_weight'
        'p_model_transformer_h_26_attn_attention_out_proj_weight'
        'p_model_transformer_h_26_attn_attention_out_proj_bias'
        'p_model_transformer_h_26_ln_2_weight'
        'p_model_transformer_h_26_ln_2_bias'
        'p_model_transformer_h_26_mlp_c_fc_weight'
        'p_model_transformer_h_26_mlp_c_fc_bias'
        'p_model_transformer_h_26_mlp_c_proj_weight'
        'p_model_transformer_h_26_mlp_c_proj_bias'
        'p_model_transformer_h_27_ln_1_weight'
        'p_model_transformer_h_27_ln_1_bias'
        'p_model_transformer_h_27_attn_attention_q_proj_weight'
        'p_model_transformer_h_27_attn_attention_k_proj_weight'
        'p_model_transformer_h_27_attn_attention_v_proj_weight'
        'p_model_transformer_h_27_attn_attention_out_proj_weight'
        'p_model_transformer_h_27_attn_attention_out_proj_bias'
        'p_model_transformer_h_27_ln_2_weight'
        'p_model_transformer_h_27_ln_2_bias'
        'p_model_transformer_h_27_mlp_c_fc_weight'
        'p_model_transformer_h_27_mlp_c_fc_bias'
        'p_model_transformer_h_27_mlp_c_proj_weight'
        'p_model_transformer_h_27_mlp_c_proj_bias'
        'p_model_transformer_h_28_ln_1_weight'
        'p_model_transformer_h_28_ln_1_bias'
        'p_model_transformer_h_28_attn_attention_q_proj_weight'
        'p_model_transformer_h_28_attn_attention_k_proj_weight'
        'p_model_transformer_h_28_attn_attention_v_proj_weight'
        'p_model_transformer_h_28_attn_attention_out_proj_weight'
        'p_model_transformer_h_28_attn_attention_out_proj_bias'
        'p_model_transformer_h_28_ln_2_weight'
        'p_model_transformer_h_28_ln_2_bias'
        'p_model_transformer_h_28_mlp_c_fc_weight'
        'p_model_transformer_h_28_mlp_c_fc_bias'
        'p_model_transformer_h_28_mlp_c_proj_weight'
        'p_model_transformer_h_28_mlp_c_proj_bias'
        'p_model_transformer_h_29_ln_1_weight'
        'p_model_transformer_h_29_ln_1_bias'
        'p_model_transformer_h_29_attn_attention_q_proj_weight'
        'p_model_transformer_h_29_attn_attention_k_proj_weight'
        'p_model_transformer_h_29_attn_attention_v_proj_weight'
        'p_model_transformer_h_29_attn_attention_out_proj_weight'
        'p_model_transformer_h_29_attn_attention_out_proj_bias'
        'p_model_transformer_h_29_ln_2_weight'
        'p_model_transformer_h_29_ln_2_bias'
        'p_model_transformer_h_29_mlp_c_fc_weight'
        'p_model_transformer_h_29_mlp_c_fc_bias'
        'p_model_transformer_h_29_mlp_c_proj_weight'
        'p_model_transformer_h_29_mlp_c_proj_bias'
        'p_model_transformer_h_30_ln_1_weight'
        'p_model_transformer_h_30_ln_1_bias'
        'p_model_transformer_h_30_attn_attention_q_proj_weight'
        'p_model_transformer_h_30_attn_attention_k_proj_weight'
        'p_model_transformer_h_30_attn_attention_v_proj_weight'
        'p_model_transformer_h_30_attn_attention_out_proj_weight'
        'p_model_transformer_h_30_attn_attention_out_proj_bias'
        'p_model_transformer_h_30_ln_2_weight'
        'p_model_transformer_h_30_ln_2_bias'
        'p_model_transformer_h_30_mlp_c_fc_weight'
        'p_model_transformer_h_30_mlp_c_fc_bias'
        'p_model_transformer_h_30_mlp_c_proj_weight'
        'p_model_transformer_h_30_mlp_c_proj_bias'
        'p_model_transformer_h_31_ln_1_weight'
        'p_model_transformer_h_31_ln_1_bias'
        'p_model_transformer_h_31_attn_attention_q_proj_weight'
        'p_model_transformer_h_31_attn_attention_k_proj_weight'
        'p_model_transformer_h_31_attn_attention_v_proj_weight'
        'p_model_transformer_h_31_attn_attention_out_proj_weight'
        'p_model_transformer_h_31_attn_attention_out_proj_bias'
        'p_model_transformer_h_31_ln_2_weight'
        'p_model_transformer_h_31_ln_2_bias'
        'p_model_transformer_h_31_mlp_c_fc_weight'
        'p_model_transformer_h_31_mlp_c_fc_bias'
        'p_model_transformer_h_31_mlp_c_proj_weight'
        'p_model_transformer_h_31_mlp_c_proj_bias'
        'p_model_transformer_ln_f_weight'
        'p_model_transformer_ln_f_bias'
        'p_model_lm_head_weight'
        'b_model_transformer_h_0_attn_attention_bias'
        'b_model_transformer_h_1_attn_attention_bias'
        'b_model_transformer_h_2_attn_attention_bias'
        'b_model_transformer_h_3_attn_attention_bias'
        'b_model_transformer_h_4_attn_attention_bias'
        'b_model_transformer_h_5_attn_attention_bias'
        'b_model_transformer_h_6_attn_attention_bias'
        'b_model_transformer_h_7_attn_attention_bias'
        'b_model_transformer_h_8_attn_attention_bias'
        'b_model_transformer_h_9_attn_attention_bias'
        'b_model_transformer_h_10_attn_attention_bias'
        'b_model_transformer_h_11_attn_attention_bias'
        'b_model_transformer_h_12_attn_attention_bias'
        'b_model_transformer_h_13_attn_attention_bias'
        'b_model_transformer_h_14_attn_attention_bias'
        'b_model_transformer_h_15_attn_attention_bias'
        'b_model_transformer_h_16_attn_attention_bias'
        'b_model_transformer_h_17_attn_attention_bias'
        'b_model_transformer_h_18_attn_attention_bias'
        'b_model_transformer_h_19_attn_attention_bias'
        'b_model_transformer_h_20_attn_attention_bias'
        'b_model_transformer_h_21_attn_attention_bias'
        'b_model_transformer_h_22_attn_attention_bias'
        'b_model_transformer_h_23_attn_attention_bias'
        'b_model_transformer_h_24_attn_attention_bias'
        'b_model_transformer_h_25_attn_attention_bias'
        'b_model_transformer_h_26_attn_attention_bias'
        'b_model_transformer_h_27_attn_attention_bias'
        'b_model_transformer_h_28_attn_attention_bias'
        'b_model_transformer_h_29_attn_attention_bias'
        'b_model_transformer_h_30_attn_attention_bias'
        'b_model_transformer_h_31_attn_attention_bias'
        'c_model_transformer_h_0_attn_attention_lifted_tensor_0'
        'c_model_transformer_h_1_attn_attention_lifted_tensor_1'
        'c_model_transformer_h_2_attn_attention_lifted_tensor_2'
        'c_model_transformer_h_3_attn_attention_lifted_tensor_3'
        'c_model_transformer_h_4_attn_attention_lifted_tensor_4'
        'c_model_transformer_h_5_attn_attention_lifted_tensor_5'
        'c_model_transformer_h_6_attn_attention_lifted_tensor_6'
        'c_model_transformer_h_7_attn_attention_lifted_tensor_7'
        'c_model_transformer_h_8_attn_attention_lifted_tensor_8'
        'c_model_transformer_h_9_attn_attention_lifted_tensor_9'
        'c_model_transformer_h_10_attn_attention_lifted_tensor_10'
        'c_model_transformer_h_11_attn_attention_lifted_tensor_11'
        'c_model_transformer_h_12_attn_attention_lifted_tensor_12'
        'c_model_transformer_h_13_attn_attention_lifted_tensor_13'
        'c_model_transformer_h_14_attn_attention_lifted_tensor_14'
        'c_model_transformer_h_15_attn_attention_lifted_tensor_15'
        'c_model_transformer_h_16_attn_attention_lifted_tensor_16'
        'c_model_transformer_h_17_attn_attention_lifted_tensor_17'
        'c_model_transformer_h_18_attn_attention_lifted_tensor_18'
        'c_model_transformer_h_19_attn_attention_lifted_tensor_19'
        'c_model_transformer_h_20_attn_attention_lifted_tensor_20'
        'c_model_transformer_h_21_attn_attention_lifted_tensor_21'
        'c_model_transformer_h_22_attn_attention_lifted_tensor_22'
        'c_model_transformer_h_23_attn_attention_lifted_tensor_23'
        'c_model_transformer_h_24_attn_attention_lifted_tensor_24'
        'c_model_transformer_h_25_attn_attention_lifted_tensor_25'
        'c_model_transformer_h_26_attn_attention_lifted_tensor_26'
        'c_model_transformer_h_27_attn_attention_lifted_tensor_27'
        'c_model_transformer_h_28_attn_attention_lifted_tensor_28'
        'c_model_transformer_h_29_attn_attention_lifted_tensor_29'
        'c_model_transformer_h_30_attn_attention_lifted_tensor_30'
        'c_model_transformer_h_31_attn_attention_lifted_tensor_31'
        'x'
    """
    p_model_transformer_wte_weight = ph['p_model_transformer_wte_weight']
    p_model_transformer_wpe_weight = ph['p_model_transformer_wpe_weight']
    p_model_transformer_h_0_ln_1_weight = ph['p_model_transformer_h_0_ln_1_weight']
    p_model_transformer_h_0_ln_1_bias = ph['p_model_transformer_h_0_ln_1_bias']
    p_model_transformer_h_0_attn_attention_q_proj_weight = ph['p_model_transformer_h_0_attn_attention_q_proj_weight']
    p_model_transformer_h_0_attn_attention_k_proj_weight = ph['p_model_transformer_h_0_attn_attention_k_proj_weight']
    p_model_transformer_h_0_attn_attention_v_proj_weight = ph['p_model_transformer_h_0_attn_attention_v_proj_weight']
    p_model_transformer_h_0_attn_attention_out_proj_weight = ph['p_model_transformer_h_0_attn_attention_out_proj_weight']
    p_model_transformer_h_0_attn_attention_out_proj_bias = ph['p_model_transformer_h_0_attn_attention_out_proj_bias']
    p_model_transformer_h_0_ln_2_weight = ph['p_model_transformer_h_0_ln_2_weight']
    p_model_transformer_h_0_ln_2_bias = ph['p_model_transformer_h_0_ln_2_bias']
    p_model_transformer_h_0_mlp_c_fc_weight = ph['p_model_transformer_h_0_mlp_c_fc_weight']
    p_model_transformer_h_0_mlp_c_fc_bias = ph['p_model_transformer_h_0_mlp_c_fc_bias']
    p_model_transformer_h_0_mlp_c_proj_weight = ph['p_model_transformer_h_0_mlp_c_proj_weight']
    p_model_transformer_h_0_mlp_c_proj_bias = ph['p_model_transformer_h_0_mlp_c_proj_bias']
    p_model_transformer_h_1_ln_1_weight = ph['p_model_transformer_h_1_ln_1_weight']
    p_model_transformer_h_1_ln_1_bias = ph['p_model_transformer_h_1_ln_1_bias']
    p_model_transformer_h_1_attn_attention_q_proj_weight = ph['p_model_transformer_h_1_attn_attention_q_proj_weight']
    p_model_transformer_h_1_attn_attention_k_proj_weight = ph['p_model_transformer_h_1_attn_attention_k_proj_weight']
    p_model_transformer_h_1_attn_attention_v_proj_weight = ph['p_model_transformer_h_1_attn_attention_v_proj_weight']
    p_model_transformer_h_1_attn_attention_out_proj_weight = ph['p_model_transformer_h_1_attn_attention_out_proj_weight']
    p_model_transformer_h_1_attn_attention_out_proj_bias = ph['p_model_transformer_h_1_attn_attention_out_proj_bias']
    p_model_transformer_h_1_ln_2_weight = ph['p_model_transformer_h_1_ln_2_weight']
    p_model_transformer_h_1_ln_2_bias = ph['p_model_transformer_h_1_ln_2_bias']
    p_model_transformer_h_1_mlp_c_fc_weight = ph['p_model_transformer_h_1_mlp_c_fc_weight']
    p_model_transformer_h_1_mlp_c_fc_bias = ph['p_model_transformer_h_1_mlp_c_fc_bias']
    p_model_transformer_h_1_mlp_c_proj_weight = ph['p_model_transformer_h_1_mlp_c_proj_weight']
    p_model_transformer_h_1_mlp_c_proj_bias = ph['p_model_transformer_h_1_mlp_c_proj_bias']
    p_model_transformer_h_2_ln_1_weight = ph['p_model_transformer_h_2_ln_1_weight']
    p_model_transformer_h_2_ln_1_bias = ph['p_model_transformer_h_2_ln_1_bias']
    p_model_transformer_h_2_attn_attention_q_proj_weight = ph['p_model_transformer_h_2_attn_attention_q_proj_weight']
    p_model_transformer_h_2_attn_attention_k_proj_weight = ph['p_model_transformer_h_2_attn_attention_k_proj_weight']
    p_model_transformer_h_2_attn_attention_v_proj_weight = ph['p_model_transformer_h_2_attn_attention_v_proj_weight']
    p_model_transformer_h_2_attn_attention_out_proj_weight = ph['p_model_transformer_h_2_attn_attention_out_proj_weight']
    p_model_transformer_h_2_attn_attention_out_proj_bias = ph['p_model_transformer_h_2_attn_attention_out_proj_bias']
    p_model_transformer_h_2_ln_2_weight = ph['p_model_transformer_h_2_ln_2_weight']
    p_model_transformer_h_2_ln_2_bias = ph['p_model_transformer_h_2_ln_2_bias']
    p_model_transformer_h_2_mlp_c_fc_weight = ph['p_model_transformer_h_2_mlp_c_fc_weight']
    p_model_transformer_h_2_mlp_c_fc_bias = ph['p_model_transformer_h_2_mlp_c_fc_bias']
    p_model_transformer_h_2_mlp_c_proj_weight = ph['p_model_transformer_h_2_mlp_c_proj_weight']
    p_model_transformer_h_2_mlp_c_proj_bias = ph['p_model_transformer_h_2_mlp_c_proj_bias']
    p_model_transformer_h_3_ln_1_weight = ph['p_model_transformer_h_3_ln_1_weight']
    p_model_transformer_h_3_ln_1_bias = ph['p_model_transformer_h_3_ln_1_bias']
    p_model_transformer_h_3_attn_attention_q_proj_weight = ph['p_model_transformer_h_3_attn_attention_q_proj_weight']
    p_model_transformer_h_3_attn_attention_k_proj_weight = ph['p_model_transformer_h_3_attn_attention_k_proj_weight']
    p_model_transformer_h_3_attn_attention_v_proj_weight = ph['p_model_transformer_h_3_attn_attention_v_proj_weight']
    p_model_transformer_h_3_attn_attention_out_proj_weight = ph['p_model_transformer_h_3_attn_attention_out_proj_weight']
    p_model_transformer_h_3_attn_attention_out_proj_bias = ph['p_model_transformer_h_3_attn_attention_out_proj_bias']
    p_model_transformer_h_3_ln_2_weight = ph['p_model_transformer_h_3_ln_2_weight']
    p_model_transformer_h_3_ln_2_bias = ph['p_model_transformer_h_3_ln_2_bias']
    p_model_transformer_h_3_mlp_c_fc_weight = ph['p_model_transformer_h_3_mlp_c_fc_weight']
    p_model_transformer_h_3_mlp_c_fc_bias = ph['p_model_transformer_h_3_mlp_c_fc_bias']
    p_model_transformer_h_3_mlp_c_proj_weight = ph['p_model_transformer_h_3_mlp_c_proj_weight']
    p_model_transformer_h_3_mlp_c_proj_bias = ph['p_model_transformer_h_3_mlp_c_proj_bias']
    p_model_transformer_h_4_ln_1_weight = ph['p_model_transformer_h_4_ln_1_weight']
    p_model_transformer_h_4_ln_1_bias = ph['p_model_transformer_h_4_ln_1_bias']
    p_model_transformer_h_4_attn_attention_q_proj_weight = ph['p_model_transformer_h_4_attn_attention_q_proj_weight']
    p_model_transformer_h_4_attn_attention_k_proj_weight = ph['p_model_transformer_h_4_attn_attention_k_proj_weight']
    p_model_transformer_h_4_attn_attention_v_proj_weight = ph['p_model_transformer_h_4_attn_attention_v_proj_weight']
    p_model_transformer_h_4_attn_attention_out_proj_weight = ph['p_model_transformer_h_4_attn_attention_out_proj_weight']
    p_model_transformer_h_4_attn_attention_out_proj_bias = ph['p_model_transformer_h_4_attn_attention_out_proj_bias']
    p_model_transformer_h_4_ln_2_weight = ph['p_model_transformer_h_4_ln_2_weight']
    p_model_transformer_h_4_ln_2_bias = ph['p_model_transformer_h_4_ln_2_bias']
    p_model_transformer_h_4_mlp_c_fc_weight = ph['p_model_transformer_h_4_mlp_c_fc_weight']
    p_model_transformer_h_4_mlp_c_fc_bias = ph['p_model_transformer_h_4_mlp_c_fc_bias']
    p_model_transformer_h_4_mlp_c_proj_weight = ph['p_model_transformer_h_4_mlp_c_proj_weight']
    p_model_transformer_h_4_mlp_c_proj_bias = ph['p_model_transformer_h_4_mlp_c_proj_bias']
    p_model_transformer_h_5_ln_1_weight = ph['p_model_transformer_h_5_ln_1_weight']
    p_model_transformer_h_5_ln_1_bias = ph['p_model_transformer_h_5_ln_1_bias']
    p_model_transformer_h_5_attn_attention_q_proj_weight = ph['p_model_transformer_h_5_attn_attention_q_proj_weight']
    p_model_transformer_h_5_attn_attention_k_proj_weight = ph['p_model_transformer_h_5_attn_attention_k_proj_weight']
    p_model_transformer_h_5_attn_attention_v_proj_weight = ph['p_model_transformer_h_5_attn_attention_v_proj_weight']
    p_model_transformer_h_5_attn_attention_out_proj_weight = ph['p_model_transformer_h_5_attn_attention_out_proj_weight']
    p_model_transformer_h_5_attn_attention_out_proj_bias = ph['p_model_transformer_h_5_attn_attention_out_proj_bias']
    p_model_transformer_h_5_ln_2_weight = ph['p_model_transformer_h_5_ln_2_weight']
    p_model_transformer_h_5_ln_2_bias = ph['p_model_transformer_h_5_ln_2_bias']
    p_model_transformer_h_5_mlp_c_fc_weight = ph['p_model_transformer_h_5_mlp_c_fc_weight']
    p_model_transformer_h_5_mlp_c_fc_bias = ph['p_model_transformer_h_5_mlp_c_fc_bias']
    p_model_transformer_h_5_mlp_c_proj_weight = ph['p_model_transformer_h_5_mlp_c_proj_weight']
    p_model_transformer_h_5_mlp_c_proj_bias = ph['p_model_transformer_h_5_mlp_c_proj_bias']
    p_model_transformer_h_6_ln_1_weight = ph['p_model_transformer_h_6_ln_1_weight']
    p_model_transformer_h_6_ln_1_bias = ph['p_model_transformer_h_6_ln_1_bias']
    p_model_transformer_h_6_attn_attention_q_proj_weight = ph['p_model_transformer_h_6_attn_attention_q_proj_weight']
    p_model_transformer_h_6_attn_attention_k_proj_weight = ph['p_model_transformer_h_6_attn_attention_k_proj_weight']
    p_model_transformer_h_6_attn_attention_v_proj_weight = ph['p_model_transformer_h_6_attn_attention_v_proj_weight']
    p_model_transformer_h_6_attn_attention_out_proj_weight = ph['p_model_transformer_h_6_attn_attention_out_proj_weight']
    p_model_transformer_h_6_attn_attention_out_proj_bias = ph['p_model_transformer_h_6_attn_attention_out_proj_bias']
    p_model_transformer_h_6_ln_2_weight = ph['p_model_transformer_h_6_ln_2_weight']
    p_model_transformer_h_6_ln_2_bias = ph['p_model_transformer_h_6_ln_2_bias']
    p_model_transformer_h_6_mlp_c_fc_weight = ph['p_model_transformer_h_6_mlp_c_fc_weight']
    p_model_transformer_h_6_mlp_c_fc_bias = ph['p_model_transformer_h_6_mlp_c_fc_bias']
    p_model_transformer_h_6_mlp_c_proj_weight = ph['p_model_transformer_h_6_mlp_c_proj_weight']
    p_model_transformer_h_6_mlp_c_proj_bias = ph['p_model_transformer_h_6_mlp_c_proj_bias']
    p_model_transformer_h_7_ln_1_weight = ph['p_model_transformer_h_7_ln_1_weight']
    p_model_transformer_h_7_ln_1_bias = ph['p_model_transformer_h_7_ln_1_bias']
    p_model_transformer_h_7_attn_attention_q_proj_weight = ph['p_model_transformer_h_7_attn_attention_q_proj_weight']
    p_model_transformer_h_7_attn_attention_k_proj_weight = ph['p_model_transformer_h_7_attn_attention_k_proj_weight']
    p_model_transformer_h_7_attn_attention_v_proj_weight = ph['p_model_transformer_h_7_attn_attention_v_proj_weight']
    p_model_transformer_h_7_attn_attention_out_proj_weight = ph['p_model_transformer_h_7_attn_attention_out_proj_weight']
    p_model_transformer_h_7_attn_attention_out_proj_bias = ph['p_model_transformer_h_7_attn_attention_out_proj_bias']
    p_model_transformer_h_7_ln_2_weight = ph['p_model_transformer_h_7_ln_2_weight']
    p_model_transformer_h_7_ln_2_bias = ph['p_model_transformer_h_7_ln_2_bias']
    p_model_transformer_h_7_mlp_c_fc_weight = ph['p_model_transformer_h_7_mlp_c_fc_weight']
    p_model_transformer_h_7_mlp_c_fc_bias = ph['p_model_transformer_h_7_mlp_c_fc_bias']
    p_model_transformer_h_7_mlp_c_proj_weight = ph['p_model_transformer_h_7_mlp_c_proj_weight']
    p_model_transformer_h_7_mlp_c_proj_bias = ph['p_model_transformer_h_7_mlp_c_proj_bias']
    p_model_transformer_h_8_ln_1_weight = ph['p_model_transformer_h_8_ln_1_weight']
    p_model_transformer_h_8_ln_1_bias = ph['p_model_transformer_h_8_ln_1_bias']
    p_model_transformer_h_8_attn_attention_q_proj_weight = ph['p_model_transformer_h_8_attn_attention_q_proj_weight']
    p_model_transformer_h_8_attn_attention_k_proj_weight = ph['p_model_transformer_h_8_attn_attention_k_proj_weight']
    p_model_transformer_h_8_attn_attention_v_proj_weight = ph['p_model_transformer_h_8_attn_attention_v_proj_weight']
    p_model_transformer_h_8_attn_attention_out_proj_weight = ph['p_model_transformer_h_8_attn_attention_out_proj_weight']
    p_model_transformer_h_8_attn_attention_out_proj_bias = ph['p_model_transformer_h_8_attn_attention_out_proj_bias']
    p_model_transformer_h_8_ln_2_weight = ph['p_model_transformer_h_8_ln_2_weight']
    p_model_transformer_h_8_ln_2_bias = ph['p_model_transformer_h_8_ln_2_bias']
    p_model_transformer_h_8_mlp_c_fc_weight = ph['p_model_transformer_h_8_mlp_c_fc_weight']
    p_model_transformer_h_8_mlp_c_fc_bias = ph['p_model_transformer_h_8_mlp_c_fc_bias']
    p_model_transformer_h_8_mlp_c_proj_weight = ph['p_model_transformer_h_8_mlp_c_proj_weight']
    p_model_transformer_h_8_mlp_c_proj_bias = ph['p_model_transformer_h_8_mlp_c_proj_bias']
    p_model_transformer_h_9_ln_1_weight = ph['p_model_transformer_h_9_ln_1_weight']
    p_model_transformer_h_9_ln_1_bias = ph['p_model_transformer_h_9_ln_1_bias']
    p_model_transformer_h_9_attn_attention_q_proj_weight = ph['p_model_transformer_h_9_attn_attention_q_proj_weight']
    p_model_transformer_h_9_attn_attention_k_proj_weight = ph['p_model_transformer_h_9_attn_attention_k_proj_weight']
    p_model_transformer_h_9_attn_attention_v_proj_weight = ph['p_model_transformer_h_9_attn_attention_v_proj_weight']
    p_model_transformer_h_9_attn_attention_out_proj_weight = ph['p_model_transformer_h_9_attn_attention_out_proj_weight']
    p_model_transformer_h_9_attn_attention_out_proj_bias = ph['p_model_transformer_h_9_attn_attention_out_proj_bias']
    p_model_transformer_h_9_ln_2_weight = ph['p_model_transformer_h_9_ln_2_weight']
    p_model_transformer_h_9_ln_2_bias = ph['p_model_transformer_h_9_ln_2_bias']
    p_model_transformer_h_9_mlp_c_fc_weight = ph['p_model_transformer_h_9_mlp_c_fc_weight']
    p_model_transformer_h_9_mlp_c_fc_bias = ph['p_model_transformer_h_9_mlp_c_fc_bias']
    p_model_transformer_h_9_mlp_c_proj_weight = ph['p_model_transformer_h_9_mlp_c_proj_weight']
    p_model_transformer_h_9_mlp_c_proj_bias = ph['p_model_transformer_h_9_mlp_c_proj_bias']
    p_model_transformer_h_10_ln_1_weight = ph['p_model_transformer_h_10_ln_1_weight']
    p_model_transformer_h_10_ln_1_bias = ph['p_model_transformer_h_10_ln_1_bias']
    p_model_transformer_h_10_attn_attention_q_proj_weight = ph['p_model_transformer_h_10_attn_attention_q_proj_weight']
    p_model_transformer_h_10_attn_attention_k_proj_weight = ph['p_model_transformer_h_10_attn_attention_k_proj_weight']
    p_model_transformer_h_10_attn_attention_v_proj_weight = ph['p_model_transformer_h_10_attn_attention_v_proj_weight']
    p_model_transformer_h_10_attn_attention_out_proj_weight = ph['p_model_transformer_h_10_attn_attention_out_proj_weight']
    p_model_transformer_h_10_attn_attention_out_proj_bias = ph['p_model_transformer_h_10_attn_attention_out_proj_bias']
    p_model_transformer_h_10_ln_2_weight = ph['p_model_transformer_h_10_ln_2_weight']
    p_model_transformer_h_10_ln_2_bias = ph['p_model_transformer_h_10_ln_2_bias']
    p_model_transformer_h_10_mlp_c_fc_weight = ph['p_model_transformer_h_10_mlp_c_fc_weight']
    p_model_transformer_h_10_mlp_c_fc_bias = ph['p_model_transformer_h_10_mlp_c_fc_bias']
    p_model_transformer_h_10_mlp_c_proj_weight = ph['p_model_transformer_h_10_mlp_c_proj_weight']
    p_model_transformer_h_10_mlp_c_proj_bias = ph['p_model_transformer_h_10_mlp_c_proj_bias']
    p_model_transformer_h_11_ln_1_weight = ph['p_model_transformer_h_11_ln_1_weight']
    p_model_transformer_h_11_ln_1_bias = ph['p_model_transformer_h_11_ln_1_bias']
    p_model_transformer_h_11_attn_attention_q_proj_weight = ph['p_model_transformer_h_11_attn_attention_q_proj_weight']
    p_model_transformer_h_11_attn_attention_k_proj_weight = ph['p_model_transformer_h_11_attn_attention_k_proj_weight']
    p_model_transformer_h_11_attn_attention_v_proj_weight = ph['p_model_transformer_h_11_attn_attention_v_proj_weight']
    p_model_transformer_h_11_attn_attention_out_proj_weight = ph['p_model_transformer_h_11_attn_attention_out_proj_weight']
    p_model_transformer_h_11_attn_attention_out_proj_bias = ph['p_model_transformer_h_11_attn_attention_out_proj_bias']
    p_model_transformer_h_11_ln_2_weight = ph['p_model_transformer_h_11_ln_2_weight']
    p_model_transformer_h_11_ln_2_bias = ph['p_model_transformer_h_11_ln_2_bias']
    p_model_transformer_h_11_mlp_c_fc_weight = ph['p_model_transformer_h_11_mlp_c_fc_weight']
    p_model_transformer_h_11_mlp_c_fc_bias = ph['p_model_transformer_h_11_mlp_c_fc_bias']
    p_model_transformer_h_11_mlp_c_proj_weight = ph['p_model_transformer_h_11_mlp_c_proj_weight']
    p_model_transformer_h_11_mlp_c_proj_bias = ph['p_model_transformer_h_11_mlp_c_proj_bias']
    p_model_transformer_h_12_ln_1_weight = ph['p_model_transformer_h_12_ln_1_weight']
    p_model_transformer_h_12_ln_1_bias = ph['p_model_transformer_h_12_ln_1_bias']
    p_model_transformer_h_12_attn_attention_q_proj_weight = ph['p_model_transformer_h_12_attn_attention_q_proj_weight']
    p_model_transformer_h_12_attn_attention_k_proj_weight = ph['p_model_transformer_h_12_attn_attention_k_proj_weight']
    p_model_transformer_h_12_attn_attention_v_proj_weight = ph['p_model_transformer_h_12_attn_attention_v_proj_weight']
    p_model_transformer_h_12_attn_attention_out_proj_weight = ph['p_model_transformer_h_12_attn_attention_out_proj_weight']
    p_model_transformer_h_12_attn_attention_out_proj_bias = ph['p_model_transformer_h_12_attn_attention_out_proj_bias']
    p_model_transformer_h_12_ln_2_weight = ph['p_model_transformer_h_12_ln_2_weight']
    p_model_transformer_h_12_ln_2_bias = ph['p_model_transformer_h_12_ln_2_bias']
    p_model_transformer_h_12_mlp_c_fc_weight = ph['p_model_transformer_h_12_mlp_c_fc_weight']
    p_model_transformer_h_12_mlp_c_fc_bias = ph['p_model_transformer_h_12_mlp_c_fc_bias']
    p_model_transformer_h_12_mlp_c_proj_weight = ph['p_model_transformer_h_12_mlp_c_proj_weight']
    p_model_transformer_h_12_mlp_c_proj_bias = ph['p_model_transformer_h_12_mlp_c_proj_bias']
    p_model_transformer_h_13_ln_1_weight = ph['p_model_transformer_h_13_ln_1_weight']
    p_model_transformer_h_13_ln_1_bias = ph['p_model_transformer_h_13_ln_1_bias']
    p_model_transformer_h_13_attn_attention_q_proj_weight = ph['p_model_transformer_h_13_attn_attention_q_proj_weight']
    p_model_transformer_h_13_attn_attention_k_proj_weight = ph['p_model_transformer_h_13_attn_attention_k_proj_weight']
    p_model_transformer_h_13_attn_attention_v_proj_weight = ph['p_model_transformer_h_13_attn_attention_v_proj_weight']
    p_model_transformer_h_13_attn_attention_out_proj_weight = ph['p_model_transformer_h_13_attn_attention_out_proj_weight']
    p_model_transformer_h_13_attn_attention_out_proj_bias = ph['p_model_transformer_h_13_attn_attention_out_proj_bias']
    p_model_transformer_h_13_ln_2_weight = ph['p_model_transformer_h_13_ln_2_weight']
    p_model_transformer_h_13_ln_2_bias = ph['p_model_transformer_h_13_ln_2_bias']
    p_model_transformer_h_13_mlp_c_fc_weight = ph['p_model_transformer_h_13_mlp_c_fc_weight']
    p_model_transformer_h_13_mlp_c_fc_bias = ph['p_model_transformer_h_13_mlp_c_fc_bias']
    p_model_transformer_h_13_mlp_c_proj_weight = ph['p_model_transformer_h_13_mlp_c_proj_weight']
    p_model_transformer_h_13_mlp_c_proj_bias = ph['p_model_transformer_h_13_mlp_c_proj_bias']
    p_model_transformer_h_14_ln_1_weight = ph['p_model_transformer_h_14_ln_1_weight']
    p_model_transformer_h_14_ln_1_bias = ph['p_model_transformer_h_14_ln_1_bias']
    p_model_transformer_h_14_attn_attention_q_proj_weight = ph['p_model_transformer_h_14_attn_attention_q_proj_weight']
    p_model_transformer_h_14_attn_attention_k_proj_weight = ph['p_model_transformer_h_14_attn_attention_k_proj_weight']
    p_model_transformer_h_14_attn_attention_v_proj_weight = ph['p_model_transformer_h_14_attn_attention_v_proj_weight']
    p_model_transformer_h_14_attn_attention_out_proj_weight = ph['p_model_transformer_h_14_attn_attention_out_proj_weight']
    p_model_transformer_h_14_attn_attention_out_proj_bias = ph['p_model_transformer_h_14_attn_attention_out_proj_bias']
    p_model_transformer_h_14_ln_2_weight = ph['p_model_transformer_h_14_ln_2_weight']
    p_model_transformer_h_14_ln_2_bias = ph['p_model_transformer_h_14_ln_2_bias']
    p_model_transformer_h_14_mlp_c_fc_weight = ph['p_model_transformer_h_14_mlp_c_fc_weight']
    p_model_transformer_h_14_mlp_c_fc_bias = ph['p_model_transformer_h_14_mlp_c_fc_bias']
    p_model_transformer_h_14_mlp_c_proj_weight = ph['p_model_transformer_h_14_mlp_c_proj_weight']
    p_model_transformer_h_14_mlp_c_proj_bias = ph['p_model_transformer_h_14_mlp_c_proj_bias']
    p_model_transformer_h_15_ln_1_weight = ph['p_model_transformer_h_15_ln_1_weight']
    p_model_transformer_h_15_ln_1_bias = ph['p_model_transformer_h_15_ln_1_bias']
    p_model_transformer_h_15_attn_attention_q_proj_weight = ph['p_model_transformer_h_15_attn_attention_q_proj_weight']
    p_model_transformer_h_15_attn_attention_k_proj_weight = ph['p_model_transformer_h_15_attn_attention_k_proj_weight']
    p_model_transformer_h_15_attn_attention_v_proj_weight = ph['p_model_transformer_h_15_attn_attention_v_proj_weight']
    p_model_transformer_h_15_attn_attention_out_proj_weight = ph['p_model_transformer_h_15_attn_attention_out_proj_weight']
    p_model_transformer_h_15_attn_attention_out_proj_bias = ph['p_model_transformer_h_15_attn_attention_out_proj_bias']
    p_model_transformer_h_15_ln_2_weight = ph['p_model_transformer_h_15_ln_2_weight']
    p_model_transformer_h_15_ln_2_bias = ph['p_model_transformer_h_15_ln_2_bias']
    p_model_transformer_h_15_mlp_c_fc_weight = ph['p_model_transformer_h_15_mlp_c_fc_weight']
    p_model_transformer_h_15_mlp_c_fc_bias = ph['p_model_transformer_h_15_mlp_c_fc_bias']
    p_model_transformer_h_15_mlp_c_proj_weight = ph['p_model_transformer_h_15_mlp_c_proj_weight']
    p_model_transformer_h_15_mlp_c_proj_bias = ph['p_model_transformer_h_15_mlp_c_proj_bias']
    p_model_transformer_h_16_ln_1_weight = ph['p_model_transformer_h_16_ln_1_weight']
    p_model_transformer_h_16_ln_1_bias = ph['p_model_transformer_h_16_ln_1_bias']
    p_model_transformer_h_16_attn_attention_q_proj_weight = ph['p_model_transformer_h_16_attn_attention_q_proj_weight']
    p_model_transformer_h_16_attn_attention_k_proj_weight = ph['p_model_transformer_h_16_attn_attention_k_proj_weight']
    p_model_transformer_h_16_attn_attention_v_proj_weight = ph['p_model_transformer_h_16_attn_attention_v_proj_weight']
    p_model_transformer_h_16_attn_attention_out_proj_weight = ph['p_model_transformer_h_16_attn_attention_out_proj_weight']
    p_model_transformer_h_16_attn_attention_out_proj_bias = ph['p_model_transformer_h_16_attn_attention_out_proj_bias']
    p_model_transformer_h_16_ln_2_weight = ph['p_model_transformer_h_16_ln_2_weight']
    p_model_transformer_h_16_ln_2_bias = ph['p_model_transformer_h_16_ln_2_bias']
    p_model_transformer_h_16_mlp_c_fc_weight = ph['p_model_transformer_h_16_mlp_c_fc_weight']
    p_model_transformer_h_16_mlp_c_fc_bias = ph['p_model_transformer_h_16_mlp_c_fc_bias']
    p_model_transformer_h_16_mlp_c_proj_weight = ph['p_model_transformer_h_16_mlp_c_proj_weight']
    p_model_transformer_h_16_mlp_c_proj_bias = ph['p_model_transformer_h_16_mlp_c_proj_bias']
    p_model_transformer_h_17_ln_1_weight = ph['p_model_transformer_h_17_ln_1_weight']
    p_model_transformer_h_17_ln_1_bias = ph['p_model_transformer_h_17_ln_1_bias']
    p_model_transformer_h_17_attn_attention_q_proj_weight = ph['p_model_transformer_h_17_attn_attention_q_proj_weight']
    p_model_transformer_h_17_attn_attention_k_proj_weight = ph['p_model_transformer_h_17_attn_attention_k_proj_weight']
    p_model_transformer_h_17_attn_attention_v_proj_weight = ph['p_model_transformer_h_17_attn_attention_v_proj_weight']
    p_model_transformer_h_17_attn_attention_out_proj_weight = ph['p_model_transformer_h_17_attn_attention_out_proj_weight']
    p_model_transformer_h_17_attn_attention_out_proj_bias = ph['p_model_transformer_h_17_attn_attention_out_proj_bias']
    p_model_transformer_h_17_ln_2_weight = ph['p_model_transformer_h_17_ln_2_weight']
    p_model_transformer_h_17_ln_2_bias = ph['p_model_transformer_h_17_ln_2_bias']
    p_model_transformer_h_17_mlp_c_fc_weight = ph['p_model_transformer_h_17_mlp_c_fc_weight']
    p_model_transformer_h_17_mlp_c_fc_bias = ph['p_model_transformer_h_17_mlp_c_fc_bias']
    p_model_transformer_h_17_mlp_c_proj_weight = ph['p_model_transformer_h_17_mlp_c_proj_weight']
    p_model_transformer_h_17_mlp_c_proj_bias = ph['p_model_transformer_h_17_mlp_c_proj_bias']
    p_model_transformer_h_18_ln_1_weight = ph['p_model_transformer_h_18_ln_1_weight']
    p_model_transformer_h_18_ln_1_bias = ph['p_model_transformer_h_18_ln_1_bias']
    p_model_transformer_h_18_attn_attention_q_proj_weight = ph['p_model_transformer_h_18_attn_attention_q_proj_weight']
    p_model_transformer_h_18_attn_attention_k_proj_weight = ph['p_model_transformer_h_18_attn_attention_k_proj_weight']
    p_model_transformer_h_18_attn_attention_v_proj_weight = ph['p_model_transformer_h_18_attn_attention_v_proj_weight']
    p_model_transformer_h_18_attn_attention_out_proj_weight = ph['p_model_transformer_h_18_attn_attention_out_proj_weight']
    p_model_transformer_h_18_attn_attention_out_proj_bias = ph['p_model_transformer_h_18_attn_attention_out_proj_bias']
    p_model_transformer_h_18_ln_2_weight = ph['p_model_transformer_h_18_ln_2_weight']
    p_model_transformer_h_18_ln_2_bias = ph['p_model_transformer_h_18_ln_2_bias']
    p_model_transformer_h_18_mlp_c_fc_weight = ph['p_model_transformer_h_18_mlp_c_fc_weight']
    p_model_transformer_h_18_mlp_c_fc_bias = ph['p_model_transformer_h_18_mlp_c_fc_bias']
    p_model_transformer_h_18_mlp_c_proj_weight = ph['p_model_transformer_h_18_mlp_c_proj_weight']
    p_model_transformer_h_18_mlp_c_proj_bias = ph['p_model_transformer_h_18_mlp_c_proj_bias']
    p_model_transformer_h_19_ln_1_weight = ph['p_model_transformer_h_19_ln_1_weight']
    p_model_transformer_h_19_ln_1_bias = ph['p_model_transformer_h_19_ln_1_bias']
    p_model_transformer_h_19_attn_attention_q_proj_weight = ph['p_model_transformer_h_19_attn_attention_q_proj_weight']
    p_model_transformer_h_19_attn_attention_k_proj_weight = ph['p_model_transformer_h_19_attn_attention_k_proj_weight']
    p_model_transformer_h_19_attn_attention_v_proj_weight = ph['p_model_transformer_h_19_attn_attention_v_proj_weight']
    p_model_transformer_h_19_attn_attention_out_proj_weight = ph['p_model_transformer_h_19_attn_attention_out_proj_weight']
    p_model_transformer_h_19_attn_attention_out_proj_bias = ph['p_model_transformer_h_19_attn_attention_out_proj_bias']
    p_model_transformer_h_19_ln_2_weight = ph['p_model_transformer_h_19_ln_2_weight']
    p_model_transformer_h_19_ln_2_bias = ph['p_model_transformer_h_19_ln_2_bias']
    p_model_transformer_h_19_mlp_c_fc_weight = ph['p_model_transformer_h_19_mlp_c_fc_weight']
    p_model_transformer_h_19_mlp_c_fc_bias = ph['p_model_transformer_h_19_mlp_c_fc_bias']
    p_model_transformer_h_19_mlp_c_proj_weight = ph['p_model_transformer_h_19_mlp_c_proj_weight']
    p_model_transformer_h_19_mlp_c_proj_bias = ph['p_model_transformer_h_19_mlp_c_proj_bias']
    p_model_transformer_h_20_ln_1_weight = ph['p_model_transformer_h_20_ln_1_weight']
    p_model_transformer_h_20_ln_1_bias = ph['p_model_transformer_h_20_ln_1_bias']
    p_model_transformer_h_20_attn_attention_q_proj_weight = ph['p_model_transformer_h_20_attn_attention_q_proj_weight']
    p_model_transformer_h_20_attn_attention_k_proj_weight = ph['p_model_transformer_h_20_attn_attention_k_proj_weight']
    p_model_transformer_h_20_attn_attention_v_proj_weight = ph['p_model_transformer_h_20_attn_attention_v_proj_weight']
    p_model_transformer_h_20_attn_attention_out_proj_weight = ph['p_model_transformer_h_20_attn_attention_out_proj_weight']
    p_model_transformer_h_20_attn_attention_out_proj_bias = ph['p_model_transformer_h_20_attn_attention_out_proj_bias']
    p_model_transformer_h_20_ln_2_weight = ph['p_model_transformer_h_20_ln_2_weight']
    p_model_transformer_h_20_ln_2_bias = ph['p_model_transformer_h_20_ln_2_bias']
    p_model_transformer_h_20_mlp_c_fc_weight = ph['p_model_transformer_h_20_mlp_c_fc_weight']
    p_model_transformer_h_20_mlp_c_fc_bias = ph['p_model_transformer_h_20_mlp_c_fc_bias']
    p_model_transformer_h_20_mlp_c_proj_weight = ph['p_model_transformer_h_20_mlp_c_proj_weight']
    p_model_transformer_h_20_mlp_c_proj_bias = ph['p_model_transformer_h_20_mlp_c_proj_bias']
    p_model_transformer_h_21_ln_1_weight = ph['p_model_transformer_h_21_ln_1_weight']
    p_model_transformer_h_21_ln_1_bias = ph['p_model_transformer_h_21_ln_1_bias']
    p_model_transformer_h_21_attn_attention_q_proj_weight = ph['p_model_transformer_h_21_attn_attention_q_proj_weight']
    p_model_transformer_h_21_attn_attention_k_proj_weight = ph['p_model_transformer_h_21_attn_attention_k_proj_weight']
    p_model_transformer_h_21_attn_attention_v_proj_weight = ph['p_model_transformer_h_21_attn_attention_v_proj_weight']
    p_model_transformer_h_21_attn_attention_out_proj_weight = ph['p_model_transformer_h_21_attn_attention_out_proj_weight']
    p_model_transformer_h_21_attn_attention_out_proj_bias = ph['p_model_transformer_h_21_attn_attention_out_proj_bias']
    p_model_transformer_h_21_ln_2_weight = ph['p_model_transformer_h_21_ln_2_weight']
    p_model_transformer_h_21_ln_2_bias = ph['p_model_transformer_h_21_ln_2_bias']
    p_model_transformer_h_21_mlp_c_fc_weight = ph['p_model_transformer_h_21_mlp_c_fc_weight']
    p_model_transformer_h_21_mlp_c_fc_bias = ph['p_model_transformer_h_21_mlp_c_fc_bias']
    p_model_transformer_h_21_mlp_c_proj_weight = ph['p_model_transformer_h_21_mlp_c_proj_weight']
    p_model_transformer_h_21_mlp_c_proj_bias = ph['p_model_transformer_h_21_mlp_c_proj_bias']
    p_model_transformer_h_22_ln_1_weight = ph['p_model_transformer_h_22_ln_1_weight']
    p_model_transformer_h_22_ln_1_bias = ph['p_model_transformer_h_22_ln_1_bias']
    p_model_transformer_h_22_attn_attention_q_proj_weight = ph['p_model_transformer_h_22_attn_attention_q_proj_weight']
    p_model_transformer_h_22_attn_attention_k_proj_weight = ph['p_model_transformer_h_22_attn_attention_k_proj_weight']
    p_model_transformer_h_22_attn_attention_v_proj_weight = ph['p_model_transformer_h_22_attn_attention_v_proj_weight']
    p_model_transformer_h_22_attn_attention_out_proj_weight = ph['p_model_transformer_h_22_attn_attention_out_proj_weight']
    p_model_transformer_h_22_attn_attention_out_proj_bias = ph['p_model_transformer_h_22_attn_attention_out_proj_bias']
    p_model_transformer_h_22_ln_2_weight = ph['p_model_transformer_h_22_ln_2_weight']
    p_model_transformer_h_22_ln_2_bias = ph['p_model_transformer_h_22_ln_2_bias']
    p_model_transformer_h_22_mlp_c_fc_weight = ph['p_model_transformer_h_22_mlp_c_fc_weight']
    p_model_transformer_h_22_mlp_c_fc_bias = ph['p_model_transformer_h_22_mlp_c_fc_bias']
    p_model_transformer_h_22_mlp_c_proj_weight = ph['p_model_transformer_h_22_mlp_c_proj_weight']
    p_model_transformer_h_22_mlp_c_proj_bias = ph['p_model_transformer_h_22_mlp_c_proj_bias']
    p_model_transformer_h_23_ln_1_weight = ph['p_model_transformer_h_23_ln_1_weight']
    p_model_transformer_h_23_ln_1_bias = ph['p_model_transformer_h_23_ln_1_bias']
    p_model_transformer_h_23_attn_attention_q_proj_weight = ph['p_model_transformer_h_23_attn_attention_q_proj_weight']
    p_model_transformer_h_23_attn_attention_k_proj_weight = ph['p_model_transformer_h_23_attn_attention_k_proj_weight']
    p_model_transformer_h_23_attn_attention_v_proj_weight = ph['p_model_transformer_h_23_attn_attention_v_proj_weight']
    p_model_transformer_h_23_attn_attention_out_proj_weight = ph['p_model_transformer_h_23_attn_attention_out_proj_weight']
    p_model_transformer_h_23_attn_attention_out_proj_bias = ph['p_model_transformer_h_23_attn_attention_out_proj_bias']
    p_model_transformer_h_23_ln_2_weight = ph['p_model_transformer_h_23_ln_2_weight']
    p_model_transformer_h_23_ln_2_bias = ph['p_model_transformer_h_23_ln_2_bias']
    p_model_transformer_h_23_mlp_c_fc_weight = ph['p_model_transformer_h_23_mlp_c_fc_weight']
    p_model_transformer_h_23_mlp_c_fc_bias = ph['p_model_transformer_h_23_mlp_c_fc_bias']
    p_model_transformer_h_23_mlp_c_proj_weight = ph['p_model_transformer_h_23_mlp_c_proj_weight']
    p_model_transformer_h_23_mlp_c_proj_bias = ph['p_model_transformer_h_23_mlp_c_proj_bias']
    p_model_transformer_h_24_ln_1_weight = ph['p_model_transformer_h_24_ln_1_weight']
    p_model_transformer_h_24_ln_1_bias = ph['p_model_transformer_h_24_ln_1_bias']
    p_model_transformer_h_24_attn_attention_q_proj_weight = ph['p_model_transformer_h_24_attn_attention_q_proj_weight']
    p_model_transformer_h_24_attn_attention_k_proj_weight = ph['p_model_transformer_h_24_attn_attention_k_proj_weight']
    p_model_transformer_h_24_attn_attention_v_proj_weight = ph['p_model_transformer_h_24_attn_attention_v_proj_weight']
    p_model_transformer_h_24_attn_attention_out_proj_weight = ph['p_model_transformer_h_24_attn_attention_out_proj_weight']
    p_model_transformer_h_24_attn_attention_out_proj_bias = ph['p_model_transformer_h_24_attn_attention_out_proj_bias']
    p_model_transformer_h_24_ln_2_weight = ph['p_model_transformer_h_24_ln_2_weight']
    p_model_transformer_h_24_ln_2_bias = ph['p_model_transformer_h_24_ln_2_bias']
    p_model_transformer_h_24_mlp_c_fc_weight = ph['p_model_transformer_h_24_mlp_c_fc_weight']
    p_model_transformer_h_24_mlp_c_fc_bias = ph['p_model_transformer_h_24_mlp_c_fc_bias']
    p_model_transformer_h_24_mlp_c_proj_weight = ph['p_model_transformer_h_24_mlp_c_proj_weight']
    p_model_transformer_h_24_mlp_c_proj_bias = ph['p_model_transformer_h_24_mlp_c_proj_bias']
    p_model_transformer_h_25_ln_1_weight = ph['p_model_transformer_h_25_ln_1_weight']
    p_model_transformer_h_25_ln_1_bias = ph['p_model_transformer_h_25_ln_1_bias']
    p_model_transformer_h_25_attn_attention_q_proj_weight = ph['p_model_transformer_h_25_attn_attention_q_proj_weight']
    p_model_transformer_h_25_attn_attention_k_proj_weight = ph['p_model_transformer_h_25_attn_attention_k_proj_weight']
    p_model_transformer_h_25_attn_attention_v_proj_weight = ph['p_model_transformer_h_25_attn_attention_v_proj_weight']
    p_model_transformer_h_25_attn_attention_out_proj_weight = ph['p_model_transformer_h_25_attn_attention_out_proj_weight']
    p_model_transformer_h_25_attn_attention_out_proj_bias = ph['p_model_transformer_h_25_attn_attention_out_proj_bias']
    p_model_transformer_h_25_ln_2_weight = ph['p_model_transformer_h_25_ln_2_weight']
    p_model_transformer_h_25_ln_2_bias = ph['p_model_transformer_h_25_ln_2_bias']
    p_model_transformer_h_25_mlp_c_fc_weight = ph['p_model_transformer_h_25_mlp_c_fc_weight']
    p_model_transformer_h_25_mlp_c_fc_bias = ph['p_model_transformer_h_25_mlp_c_fc_bias']
    p_model_transformer_h_25_mlp_c_proj_weight = ph['p_model_transformer_h_25_mlp_c_proj_weight']
    p_model_transformer_h_25_mlp_c_proj_bias = ph['p_model_transformer_h_25_mlp_c_proj_bias']
    p_model_transformer_h_26_ln_1_weight = ph['p_model_transformer_h_26_ln_1_weight']
    p_model_transformer_h_26_ln_1_bias = ph['p_model_transformer_h_26_ln_1_bias']
    p_model_transformer_h_26_attn_attention_q_proj_weight = ph['p_model_transformer_h_26_attn_attention_q_proj_weight']
    p_model_transformer_h_26_attn_attention_k_proj_weight = ph['p_model_transformer_h_26_attn_attention_k_proj_weight']
    p_model_transformer_h_26_attn_attention_v_proj_weight = ph['p_model_transformer_h_26_attn_attention_v_proj_weight']
    p_model_transformer_h_26_attn_attention_out_proj_weight = ph['p_model_transformer_h_26_attn_attention_out_proj_weight']
    p_model_transformer_h_26_attn_attention_out_proj_bias = ph['p_model_transformer_h_26_attn_attention_out_proj_bias']
    p_model_transformer_h_26_ln_2_weight = ph['p_model_transformer_h_26_ln_2_weight']
    p_model_transformer_h_26_ln_2_bias = ph['p_model_transformer_h_26_ln_2_bias']
    p_model_transformer_h_26_mlp_c_fc_weight = ph['p_model_transformer_h_26_mlp_c_fc_weight']
    p_model_transformer_h_26_mlp_c_fc_bias = ph['p_model_transformer_h_26_mlp_c_fc_bias']
    p_model_transformer_h_26_mlp_c_proj_weight = ph['p_model_transformer_h_26_mlp_c_proj_weight']
    p_model_transformer_h_26_mlp_c_proj_bias = ph['p_model_transformer_h_26_mlp_c_proj_bias']
    p_model_transformer_h_27_ln_1_weight = ph['p_model_transformer_h_27_ln_1_weight']
    p_model_transformer_h_27_ln_1_bias = ph['p_model_transformer_h_27_ln_1_bias']
    p_model_transformer_h_27_attn_attention_q_proj_weight = ph['p_model_transformer_h_27_attn_attention_q_proj_weight']
    p_model_transformer_h_27_attn_attention_k_proj_weight = ph['p_model_transformer_h_27_attn_attention_k_proj_weight']
    p_model_transformer_h_27_attn_attention_v_proj_weight = ph['p_model_transformer_h_27_attn_attention_v_proj_weight']
    p_model_transformer_h_27_attn_attention_out_proj_weight = ph['p_model_transformer_h_27_attn_attention_out_proj_weight']
    p_model_transformer_h_27_attn_attention_out_proj_bias = ph['p_model_transformer_h_27_attn_attention_out_proj_bias']
    p_model_transformer_h_27_ln_2_weight = ph['p_model_transformer_h_27_ln_2_weight']
    p_model_transformer_h_27_ln_2_bias = ph['p_model_transformer_h_27_ln_2_bias']
    p_model_transformer_h_27_mlp_c_fc_weight = ph['p_model_transformer_h_27_mlp_c_fc_weight']
    p_model_transformer_h_27_mlp_c_fc_bias = ph['p_model_transformer_h_27_mlp_c_fc_bias']
    p_model_transformer_h_27_mlp_c_proj_weight = ph['p_model_transformer_h_27_mlp_c_proj_weight']
    p_model_transformer_h_27_mlp_c_proj_bias = ph['p_model_transformer_h_27_mlp_c_proj_bias']
    p_model_transformer_h_28_ln_1_weight = ph['p_model_transformer_h_28_ln_1_weight']
    p_model_transformer_h_28_ln_1_bias = ph['p_model_transformer_h_28_ln_1_bias']
    p_model_transformer_h_28_attn_attention_q_proj_weight = ph['p_model_transformer_h_28_attn_attention_q_proj_weight']
    p_model_transformer_h_28_attn_attention_k_proj_weight = ph['p_model_transformer_h_28_attn_attention_k_proj_weight']
    p_model_transformer_h_28_attn_attention_v_proj_weight = ph['p_model_transformer_h_28_attn_attention_v_proj_weight']
    p_model_transformer_h_28_attn_attention_out_proj_weight = ph['p_model_transformer_h_28_attn_attention_out_proj_weight']
    p_model_transformer_h_28_attn_attention_out_proj_bias = ph['p_model_transformer_h_28_attn_attention_out_proj_bias']
    p_model_transformer_h_28_ln_2_weight = ph['p_model_transformer_h_28_ln_2_weight']
    p_model_transformer_h_28_ln_2_bias = ph['p_model_transformer_h_28_ln_2_bias']
    p_model_transformer_h_28_mlp_c_fc_weight = ph['p_model_transformer_h_28_mlp_c_fc_weight']
    p_model_transformer_h_28_mlp_c_fc_bias = ph['p_model_transformer_h_28_mlp_c_fc_bias']
    p_model_transformer_h_28_mlp_c_proj_weight = ph['p_model_transformer_h_28_mlp_c_proj_weight']
    p_model_transformer_h_28_mlp_c_proj_bias = ph['p_model_transformer_h_28_mlp_c_proj_bias']
    p_model_transformer_h_29_ln_1_weight = ph['p_model_transformer_h_29_ln_1_weight']
    p_model_transformer_h_29_ln_1_bias = ph['p_model_transformer_h_29_ln_1_bias']
    p_model_transformer_h_29_attn_attention_q_proj_weight = ph['p_model_transformer_h_29_attn_attention_q_proj_weight']
    p_model_transformer_h_29_attn_attention_k_proj_weight = ph['p_model_transformer_h_29_attn_attention_k_proj_weight']
    p_model_transformer_h_29_attn_attention_v_proj_weight = ph['p_model_transformer_h_29_attn_attention_v_proj_weight']
    p_model_transformer_h_29_attn_attention_out_proj_weight = ph['p_model_transformer_h_29_attn_attention_out_proj_weight']
    p_model_transformer_h_29_attn_attention_out_proj_bias = ph['p_model_transformer_h_29_attn_attention_out_proj_bias']
    p_model_transformer_h_29_ln_2_weight = ph['p_model_transformer_h_29_ln_2_weight']
    p_model_transformer_h_29_ln_2_bias = ph['p_model_transformer_h_29_ln_2_bias']
    p_model_transformer_h_29_mlp_c_fc_weight = ph['p_model_transformer_h_29_mlp_c_fc_weight']
    p_model_transformer_h_29_mlp_c_fc_bias = ph['p_model_transformer_h_29_mlp_c_fc_bias']
    p_model_transformer_h_29_mlp_c_proj_weight = ph['p_model_transformer_h_29_mlp_c_proj_weight']
    p_model_transformer_h_29_mlp_c_proj_bias = ph['p_model_transformer_h_29_mlp_c_proj_bias']
    p_model_transformer_h_30_ln_1_weight = ph['p_model_transformer_h_30_ln_1_weight']
    p_model_transformer_h_30_ln_1_bias = ph['p_model_transformer_h_30_ln_1_bias']
    p_model_transformer_h_30_attn_attention_q_proj_weight = ph['p_model_transformer_h_30_attn_attention_q_proj_weight']
    p_model_transformer_h_30_attn_attention_k_proj_weight = ph['p_model_transformer_h_30_attn_attention_k_proj_weight']
    p_model_transformer_h_30_attn_attention_v_proj_weight = ph['p_model_transformer_h_30_attn_attention_v_proj_weight']
    p_model_transformer_h_30_attn_attention_out_proj_weight = ph['p_model_transformer_h_30_attn_attention_out_proj_weight']
    p_model_transformer_h_30_attn_attention_out_proj_bias = ph['p_model_transformer_h_30_attn_attention_out_proj_bias']
    p_model_transformer_h_30_ln_2_weight = ph['p_model_transformer_h_30_ln_2_weight']
    p_model_transformer_h_30_ln_2_bias = ph['p_model_transformer_h_30_ln_2_bias']
    p_model_transformer_h_30_mlp_c_fc_weight = ph['p_model_transformer_h_30_mlp_c_fc_weight']
    p_model_transformer_h_30_mlp_c_fc_bias = ph['p_model_transformer_h_30_mlp_c_fc_bias']
    p_model_transformer_h_30_mlp_c_proj_weight = ph['p_model_transformer_h_30_mlp_c_proj_weight']
    p_model_transformer_h_30_mlp_c_proj_bias = ph['p_model_transformer_h_30_mlp_c_proj_bias']
    p_model_transformer_h_31_ln_1_weight = ph['p_model_transformer_h_31_ln_1_weight']
    p_model_transformer_h_31_ln_1_bias = ph['p_model_transformer_h_31_ln_1_bias']
    p_model_transformer_h_31_attn_attention_q_proj_weight = ph['p_model_transformer_h_31_attn_attention_q_proj_weight']
    p_model_transformer_h_31_attn_attention_k_proj_weight = ph['p_model_transformer_h_31_attn_attention_k_proj_weight']
    p_model_transformer_h_31_attn_attention_v_proj_weight = ph['p_model_transformer_h_31_attn_attention_v_proj_weight']
    p_model_transformer_h_31_attn_attention_out_proj_weight = ph['p_model_transformer_h_31_attn_attention_out_proj_weight']
    p_model_transformer_h_31_attn_attention_out_proj_bias = ph['p_model_transformer_h_31_attn_attention_out_proj_bias']
    p_model_transformer_h_31_ln_2_weight = ph['p_model_transformer_h_31_ln_2_weight']
    p_model_transformer_h_31_ln_2_bias = ph['p_model_transformer_h_31_ln_2_bias']
    p_model_transformer_h_31_mlp_c_fc_weight = ph['p_model_transformer_h_31_mlp_c_fc_weight']
    p_model_transformer_h_31_mlp_c_fc_bias = ph['p_model_transformer_h_31_mlp_c_fc_bias']
    p_model_transformer_h_31_mlp_c_proj_weight = ph['p_model_transformer_h_31_mlp_c_proj_weight']
    p_model_transformer_h_31_mlp_c_proj_bias = ph['p_model_transformer_h_31_mlp_c_proj_bias']
    p_model_transformer_ln_f_weight = ph['p_model_transformer_ln_f_weight']
    p_model_transformer_ln_f_bias = ph['p_model_transformer_ln_f_bias']
    p_model_lm_head_weight = ph['p_model_lm_head_weight']
    b_model_transformer_h_0_attn_attention_bias = ph['b_model_transformer_h_0_attn_attention_bias']
    b_model_transformer_h_1_attn_attention_bias = ph['b_model_transformer_h_1_attn_attention_bias']
    b_model_transformer_h_2_attn_attention_bias = ph['b_model_transformer_h_2_attn_attention_bias']
    b_model_transformer_h_3_attn_attention_bias = ph['b_model_transformer_h_3_attn_attention_bias']
    b_model_transformer_h_4_attn_attention_bias = ph['b_model_transformer_h_4_attn_attention_bias']
    b_model_transformer_h_5_attn_attention_bias = ph['b_model_transformer_h_5_attn_attention_bias']
    b_model_transformer_h_6_attn_attention_bias = ph['b_model_transformer_h_6_attn_attention_bias']
    b_model_transformer_h_7_attn_attention_bias = ph['b_model_transformer_h_7_attn_attention_bias']
    b_model_transformer_h_8_attn_attention_bias = ph['b_model_transformer_h_8_attn_attention_bias']
    b_model_transformer_h_9_attn_attention_bias = ph['b_model_transformer_h_9_attn_attention_bias']
    b_model_transformer_h_10_attn_attention_bias = ph['b_model_transformer_h_10_attn_attention_bias']
    b_model_transformer_h_11_attn_attention_bias = ph['b_model_transformer_h_11_attn_attention_bias']
    b_model_transformer_h_12_attn_attention_bias = ph['b_model_transformer_h_12_attn_attention_bias']
    b_model_transformer_h_13_attn_attention_bias = ph['b_model_transformer_h_13_attn_attention_bias']
    b_model_transformer_h_14_attn_attention_bias = ph['b_model_transformer_h_14_attn_attention_bias']
    b_model_transformer_h_15_attn_attention_bias = ph['b_model_transformer_h_15_attn_attention_bias']
    b_model_transformer_h_16_attn_attention_bias = ph['b_model_transformer_h_16_attn_attention_bias']
    b_model_transformer_h_17_attn_attention_bias = ph['b_model_transformer_h_17_attn_attention_bias']
    b_model_transformer_h_18_attn_attention_bias = ph['b_model_transformer_h_18_attn_attention_bias']
    b_model_transformer_h_19_attn_attention_bias = ph['b_model_transformer_h_19_attn_attention_bias']
    b_model_transformer_h_20_attn_attention_bias = ph['b_model_transformer_h_20_attn_attention_bias']
    b_model_transformer_h_21_attn_attention_bias = ph['b_model_transformer_h_21_attn_attention_bias']
    b_model_transformer_h_22_attn_attention_bias = ph['b_model_transformer_h_22_attn_attention_bias']
    b_model_transformer_h_23_attn_attention_bias = ph['b_model_transformer_h_23_attn_attention_bias']
    b_model_transformer_h_24_attn_attention_bias = ph['b_model_transformer_h_24_attn_attention_bias']
    b_model_transformer_h_25_attn_attention_bias = ph['b_model_transformer_h_25_attn_attention_bias']
    b_model_transformer_h_26_attn_attention_bias = ph['b_model_transformer_h_26_attn_attention_bias']
    b_model_transformer_h_27_attn_attention_bias = ph['b_model_transformer_h_27_attn_attention_bias']
    b_model_transformer_h_28_attn_attention_bias = ph['b_model_transformer_h_28_attn_attention_bias']
    b_model_transformer_h_29_attn_attention_bias = ph['b_model_transformer_h_29_attn_attention_bias']
    b_model_transformer_h_30_attn_attention_bias = ph['b_model_transformer_h_30_attn_attention_bias']
    b_model_transformer_h_31_attn_attention_bias = ph['b_model_transformer_h_31_attn_attention_bias']
    c_model_transformer_h_0_attn_attention_lifted_tensor_0 = ph['c_model_transformer_h_0_attn_attention_lifted_tensor_0']
    c_model_transformer_h_1_attn_attention_lifted_tensor_1 = ph['c_model_transformer_h_1_attn_attention_lifted_tensor_1']
    c_model_transformer_h_2_attn_attention_lifted_tensor_2 = ph['c_model_transformer_h_2_attn_attention_lifted_tensor_2']
    c_model_transformer_h_3_attn_attention_lifted_tensor_3 = ph['c_model_transformer_h_3_attn_attention_lifted_tensor_3']
    c_model_transformer_h_4_attn_attention_lifted_tensor_4 = ph['c_model_transformer_h_4_attn_attention_lifted_tensor_4']
    c_model_transformer_h_5_attn_attention_lifted_tensor_5 = ph['c_model_transformer_h_5_attn_attention_lifted_tensor_5']
    c_model_transformer_h_6_attn_attention_lifted_tensor_6 = ph['c_model_transformer_h_6_attn_attention_lifted_tensor_6']
    c_model_transformer_h_7_attn_attention_lifted_tensor_7 = ph['c_model_transformer_h_7_attn_attention_lifted_tensor_7']
    c_model_transformer_h_8_attn_attention_lifted_tensor_8 = ph['c_model_transformer_h_8_attn_attention_lifted_tensor_8']
    c_model_transformer_h_9_attn_attention_lifted_tensor_9 = ph['c_model_transformer_h_9_attn_attention_lifted_tensor_9']
    c_model_transformer_h_10_attn_attention_lifted_tensor_10 = ph['c_model_transformer_h_10_attn_attention_lifted_tensor_10']
    c_model_transformer_h_11_attn_attention_lifted_tensor_11 = ph['c_model_transformer_h_11_attn_attention_lifted_tensor_11']
    c_model_transformer_h_12_attn_attention_lifted_tensor_12 = ph['c_model_transformer_h_12_attn_attention_lifted_tensor_12']
    c_model_transformer_h_13_attn_attention_lifted_tensor_13 = ph['c_model_transformer_h_13_attn_attention_lifted_tensor_13']
    c_model_transformer_h_14_attn_attention_lifted_tensor_14 = ph['c_model_transformer_h_14_attn_attention_lifted_tensor_14']
    c_model_transformer_h_15_attn_attention_lifted_tensor_15 = ph['c_model_transformer_h_15_attn_attention_lifted_tensor_15']
    c_model_transformer_h_16_attn_attention_lifted_tensor_16 = ph['c_model_transformer_h_16_attn_attention_lifted_tensor_16']
    c_model_transformer_h_17_attn_attention_lifted_tensor_17 = ph['c_model_transformer_h_17_attn_attention_lifted_tensor_17']
    c_model_transformer_h_18_attn_attention_lifted_tensor_18 = ph['c_model_transformer_h_18_attn_attention_lifted_tensor_18']
    c_model_transformer_h_19_attn_attention_lifted_tensor_19 = ph['c_model_transformer_h_19_attn_attention_lifted_tensor_19']
    c_model_transformer_h_20_attn_attention_lifted_tensor_20 = ph['c_model_transformer_h_20_attn_attention_lifted_tensor_20']
    c_model_transformer_h_21_attn_attention_lifted_tensor_21 = ph['c_model_transformer_h_21_attn_attention_lifted_tensor_21']
    c_model_transformer_h_22_attn_attention_lifted_tensor_22 = ph['c_model_transformer_h_22_attn_attention_lifted_tensor_22']
    c_model_transformer_h_23_attn_attention_lifted_tensor_23 = ph['c_model_transformer_h_23_attn_attention_lifted_tensor_23']
    c_model_transformer_h_24_attn_attention_lifted_tensor_24 = ph['c_model_transformer_h_24_attn_attention_lifted_tensor_24']
    c_model_transformer_h_25_attn_attention_lifted_tensor_25 = ph['c_model_transformer_h_25_attn_attention_lifted_tensor_25']
    c_model_transformer_h_26_attn_attention_lifted_tensor_26 = ph['c_model_transformer_h_26_attn_attention_lifted_tensor_26']
    c_model_transformer_h_27_attn_attention_lifted_tensor_27 = ph['c_model_transformer_h_27_attn_attention_lifted_tensor_27']
    c_model_transformer_h_28_attn_attention_lifted_tensor_28 = ph['c_model_transformer_h_28_attn_attention_lifted_tensor_28']
    c_model_transformer_h_29_attn_attention_lifted_tensor_29 = ph['c_model_transformer_h_29_attn_attention_lifted_tensor_29']
    c_model_transformer_h_30_attn_attention_lifted_tensor_30 = ph['c_model_transformer_h_30_attn_attention_lifted_tensor_30']
    c_model_transformer_h_31_attn_attention_lifted_tensor_31 = ph['c_model_transformer_h_31_attn_attention_lifted_tensor_31']
    x = ph['x']
    embedding = torch.ops.aten.embedding.default(p_model_lm_head_weight, x)
    arange = torch.ops.aten.arange.start(0, 2047, device=device(type='cuda', index=0), pin_memory=False)
    unsqueeze = torch.ops.aten.unsqueeze.default(arange, 0)
    full = torch.ops.aten.full.default([2047, 2048], -3.4028234663852886e+38, dtype=torch.float32, device=device(type='cuda', index=0), pin_memory=False)
    triu = torch.ops.aten.triu.default(full, 1)
    arange_1 = torch.ops.aten.arange.default(2048, device=device(type='cuda', index=0), pin_memory=False)
    reshape = torch.ops.aten.reshape.default(arange, [-1, 1])
    gt = torch.ops.aten.gt.Tensor(arange_1, reshape)
    mul_ = torch.ops.aten.mul_.Tensor(triu, gt)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(mul_, 0)
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(unsqueeze_1, 1)
    slice_1 = torch.ops.aten.slice.Tensor(unsqueeze_2, 2, 0, 9223372036854775807)
    slice_2 = torch.ops.aten.slice.Tensor(slice_1, 3, 0, 9223372036854775807)
    expand = torch.ops.aten.expand.default(slice_2, [1, 1, -1, -1])
    embedding_1 = torch.ops.aten.embedding.default(p_model_transformer_wpe_weight, unsqueeze)
    add = torch.ops.aten.add.Tensor(embedding, embedding_1)
    dropout = torch.ops.aten.dropout.default(add, 0.0, False)
    layer_norm = torch.ops.aten.layer_norm.default(dropout, [2560], p_model_transformer_h_0_ln_1_weight, p_model_transformer_h_0_ln_1_bias)
    linear = torch.ops.aten.linear.default(layer_norm, p_model_transformer_h_0_attn_attention_q_proj_weight)
    linear_1 = torch.ops.aten.linear.default(layer_norm, p_model_transformer_h_0_attn_attention_k_proj_weight)
    linear_2 = torch.ops.aten.linear.default(layer_norm, p_model_transformer_h_0_attn_attention_v_proj_weight)
    view = torch.ops.aten.view.default(linear, [1, 2047, 20, 128])
    permute = torch.ops.aten.permute.default(view, [0, 2, 1, 3])
    view_1 = torch.ops.aten.view.default(linear_1, [1, 2047, 20, 128])
    permute_1 = torch.ops.aten.permute.default(view_1, [0, 2, 1, 3])
    view_2 = torch.ops.aten.view.default(linear_2, [1, 2047, 20, 128])
    permute_2 = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3])
    to = torch.ops.aten.to.dtype(permute, torch.float32)
    to_1 = torch.ops.aten.to.dtype(permute_1, torch.float32)
    transpose = torch.ops.aten.transpose.int(to_1, -1, -2)
    matmul = torch.ops.aten.matmul.default(to, transpose)
    slice_3 = torch.ops.aten.slice.Tensor(b_model_transformer_h_0_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_4 = torch.ops.aten.slice.Tensor(slice_3, 1, 0, 9223372036854775807)
    slice_5 = torch.ops.aten.slice.Tensor(slice_4, 2, 0, 2047)
    slice_6 = torch.ops.aten.slice.Tensor(slice_5, 3, 0, 2047)
    lift_fresh_copy = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_0_attn_attention_lifted_tensor_0)
    detach_ = torch.ops.aten.detach_.default(lift_fresh_copy)
    where = torch.ops.aten.where.self(slice_6, matmul, detach_)
    slice_7 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_8 = torch.ops.aten.slice.Tensor(slice_7, 1, 0, 9223372036854775807)
    slice_9 = torch.ops.aten.slice.Tensor(slice_8, 2, 0, 9223372036854775807)
    slice_10 = torch.ops.aten.slice.Tensor(slice_9, 3, 0, 2047)
    add_1 = torch.ops.aten.add.Tensor(where, slice_10)
    softmax = torch.ops.aten.softmax.int(add_1, -1)
    to_2 = torch.ops.aten.to.dtype(softmax, torch.float32)
    dropout_1 = torch.ops.aten.dropout.default(to_2, 0.0, False)
    matmul_1 = torch.ops.aten.matmul.default(dropout_1, permute_2)
    permute_3 = torch.ops.aten.permute.default(matmul_1, [0, 2, 1, 3])
    contiguous = torch.ops.aten.contiguous.default(permute_3)
    view_3 = torch.ops.aten.view.default(contiguous, [1, 2047, 2560])
    linear_3 = torch.ops.aten.linear.default(view_3, p_model_transformer_h_0_attn_attention_out_proj_weight, p_model_transformer_h_0_attn_attention_out_proj_bias)
    dropout_2 = torch.ops.aten.dropout.default(linear_3, 0.0, False)
    add_2 = torch.ops.aten.add.Tensor(dropout_2, dropout)
    layer_norm_1 = torch.ops.aten.layer_norm.default(add_2, [2560], p_model_transformer_h_0_ln_2_weight, p_model_transformer_h_0_ln_2_bias)
    linear_4 = torch.ops.aten.linear.default(layer_norm_1, p_model_transformer_h_0_mlp_c_fc_weight, p_model_transformer_h_0_mlp_c_fc_bias)
    mul = torch.ops.aten.mul.Tensor(linear_4, 0.5)
    pow_1 = torch.ops.aten.pow.Tensor_Scalar(linear_4, 3.0)
    mul_1 = torch.ops.aten.mul.Tensor(pow_1, 0.044715)
    add_3 = torch.ops.aten.add.Tensor(linear_4, mul_1)
    mul_2 = torch.ops.aten.mul.Tensor(add_3, 0.7978845608028654)
    tanh = torch.ops.aten.tanh.default(mul_2)
    add_4 = torch.ops.aten.add.Tensor(tanh, 1.0)
    mul_3 = torch.ops.aten.mul.Tensor(mul, add_4)
    linear_5 = torch.ops.aten.linear.default(mul_3, p_model_transformer_h_0_mlp_c_proj_weight, p_model_transformer_h_0_mlp_c_proj_bias)
    dropout_3 = torch.ops.aten.dropout.default(linear_5, 0.0, False)
    add_5 = torch.ops.aten.add.Tensor(add_2, dropout_3)
    layer_norm_2 = torch.ops.aten.layer_norm.default(add_5, [2560], p_model_transformer_h_1_ln_1_weight, p_model_transformer_h_1_ln_1_bias)
    linear_6 = torch.ops.aten.linear.default(layer_norm_2, p_model_transformer_h_1_attn_attention_q_proj_weight)
    linear_7 = torch.ops.aten.linear.default(layer_norm_2, p_model_transformer_h_1_attn_attention_k_proj_weight)
    linear_8 = torch.ops.aten.linear.default(layer_norm_2, p_model_transformer_h_1_attn_attention_v_proj_weight)
    view_4 = torch.ops.aten.view.default(linear_6, [1, 2047, 20, 128])
    permute_4 = torch.ops.aten.permute.default(view_4, [0, 2, 1, 3])
    view_5 = torch.ops.aten.view.default(linear_7, [1, 2047, 20, 128])
    permute_5 = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3])
    view_6 = torch.ops.aten.view.default(linear_8, [1, 2047, 20, 128])
    permute_6 = torch.ops.aten.permute.default(view_6, [0, 2, 1, 3])
    to_3 = torch.ops.aten.to.dtype(permute_4, torch.float32)
    to_4 = torch.ops.aten.to.dtype(permute_5, torch.float32)
    transpose_1 = torch.ops.aten.transpose.int(to_4, -1, -2)
    matmul_2 = torch.ops.aten.matmul.default(to_3, transpose_1)
    slice_11 = torch.ops.aten.slice.Tensor(b_model_transformer_h_1_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_12 = torch.ops.aten.slice.Tensor(slice_11, 1, 0, 9223372036854775807)
    slice_13 = torch.ops.aten.slice.Tensor(slice_12, 2, 0, 2047)
    slice_14 = torch.ops.aten.slice.Tensor(slice_13, 3, 0, 2047)
    lift_fresh_copy_1 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_1_attn_attention_lifted_tensor_1)
    detach__1 = torch.ops.aten.detach_.default(lift_fresh_copy_1)
    where_1 = torch.ops.aten.where.self(slice_14, matmul_2, detach__1)
    slice_15 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_16 = torch.ops.aten.slice.Tensor(slice_15, 1, 0, 9223372036854775807)
    slice_17 = torch.ops.aten.slice.Tensor(slice_16, 2, 0, 9223372036854775807)
    slice_18 = torch.ops.aten.slice.Tensor(slice_17, 3, 0, 2047)
    add_6 = torch.ops.aten.add.Tensor(where_1, slice_18)
    softmax_1 = torch.ops.aten.softmax.int(add_6, -1)
    to_5 = torch.ops.aten.to.dtype(softmax_1, torch.float32)
    dropout_4 = torch.ops.aten.dropout.default(to_5, 0.0, False)
    matmul_3 = torch.ops.aten.matmul.default(dropout_4, permute_6)
    permute_7 = torch.ops.aten.permute.default(matmul_3, [0, 2, 1, 3])
    contiguous_1 = torch.ops.aten.contiguous.default(permute_7)
    view_7 = torch.ops.aten.view.default(contiguous_1, [1, 2047, 2560])
    linear_9 = torch.ops.aten.linear.default(view_7, p_model_transformer_h_1_attn_attention_out_proj_weight, p_model_transformer_h_1_attn_attention_out_proj_bias)
    dropout_5 = torch.ops.aten.dropout.default(linear_9, 0.0, False)
    add_7 = torch.ops.aten.add.Tensor(dropout_5, add_5)
    layer_norm_3 = torch.ops.aten.layer_norm.default(add_7, [2560], p_model_transformer_h_1_ln_2_weight, p_model_transformer_h_1_ln_2_bias)
    linear_10 = torch.ops.aten.linear.default(layer_norm_3, p_model_transformer_h_1_mlp_c_fc_weight, p_model_transformer_h_1_mlp_c_fc_bias)
    mul_4 = torch.ops.aten.mul.Tensor(linear_10, 0.5)
    pow_2 = torch.ops.aten.pow.Tensor_Scalar(linear_10, 3.0)
    mul_5 = torch.ops.aten.mul.Tensor(pow_2, 0.044715)
    add_8 = torch.ops.aten.add.Tensor(linear_10, mul_5)
    mul_6 = torch.ops.aten.mul.Tensor(add_8, 0.7978845608028654)
    tanh_1 = torch.ops.aten.tanh.default(mul_6)
    add_9 = torch.ops.aten.add.Tensor(tanh_1, 1.0)
    mul_7 = torch.ops.aten.mul.Tensor(mul_4, add_9)
    linear_11 = torch.ops.aten.linear.default(mul_7, p_model_transformer_h_1_mlp_c_proj_weight, p_model_transformer_h_1_mlp_c_proj_bias)
    dropout_6 = torch.ops.aten.dropout.default(linear_11, 0.0, False)
    add_10 = torch.ops.aten.add.Tensor(add_7, dropout_6)
    layer_norm_4 = torch.ops.aten.layer_norm.default(add_10, [2560], p_model_transformer_h_2_ln_1_weight, p_model_transformer_h_2_ln_1_bias)
    linear_12 = torch.ops.aten.linear.default(layer_norm_4, p_model_transformer_h_2_attn_attention_q_proj_weight)
    linear_13 = torch.ops.aten.linear.default(layer_norm_4, p_model_transformer_h_2_attn_attention_k_proj_weight)
    linear_14 = torch.ops.aten.linear.default(layer_norm_4, p_model_transformer_h_2_attn_attention_v_proj_weight)
    view_8 = torch.ops.aten.view.default(linear_12, [1, 2047, 20, 128])
    permute_8 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3])
    view_9 = torch.ops.aten.view.default(linear_13, [1, 2047, 20, 128])
    permute_9 = torch.ops.aten.permute.default(view_9, [0, 2, 1, 3])
    view_10 = torch.ops.aten.view.default(linear_14, [1, 2047, 20, 128])
    permute_10 = torch.ops.aten.permute.default(view_10, [0, 2, 1, 3])
    to_6 = torch.ops.aten.to.dtype(permute_8, torch.float32)
    to_7 = torch.ops.aten.to.dtype(permute_9, torch.float32)
    transpose_2 = torch.ops.aten.transpose.int(to_7, -1, -2)
    matmul_4 = torch.ops.aten.matmul.default(to_6, transpose_2)
    slice_19 = torch.ops.aten.slice.Tensor(b_model_transformer_h_2_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_20 = torch.ops.aten.slice.Tensor(slice_19, 1, 0, 9223372036854775807)
    slice_21 = torch.ops.aten.slice.Tensor(slice_20, 2, 0, 2047)
    slice_22 = torch.ops.aten.slice.Tensor(slice_21, 3, 0, 2047)
    lift_fresh_copy_2 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_2_attn_attention_lifted_tensor_2)
    detach__2 = torch.ops.aten.detach_.default(lift_fresh_copy_2)
    where_2 = torch.ops.aten.where.self(slice_22, matmul_4, detach__2)
    slice_23 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_24 = torch.ops.aten.slice.Tensor(slice_23, 1, 0, 9223372036854775807)
    slice_25 = torch.ops.aten.slice.Tensor(slice_24, 2, 0, 9223372036854775807)
    slice_26 = torch.ops.aten.slice.Tensor(slice_25, 3, 0, 2047)
    add_11 = torch.ops.aten.add.Tensor(where_2, slice_26)
    softmax_2 = torch.ops.aten.softmax.int(add_11, -1)
    to_8 = torch.ops.aten.to.dtype(softmax_2, torch.float32)
    dropout_7 = torch.ops.aten.dropout.default(to_8, 0.0, False)
    matmul_5 = torch.ops.aten.matmul.default(dropout_7, permute_10)
    permute_11 = torch.ops.aten.permute.default(matmul_5, [0, 2, 1, 3])
    contiguous_2 = torch.ops.aten.contiguous.default(permute_11)
    view_11 = torch.ops.aten.view.default(contiguous_2, [1, 2047, 2560])
    linear_15 = torch.ops.aten.linear.default(view_11, p_model_transformer_h_2_attn_attention_out_proj_weight, p_model_transformer_h_2_attn_attention_out_proj_bias)
    dropout_8 = torch.ops.aten.dropout.default(linear_15, 0.0, False)
    add_12 = torch.ops.aten.add.Tensor(dropout_8, add_10)
    layer_norm_5 = torch.ops.aten.layer_norm.default(add_12, [2560], p_model_transformer_h_2_ln_2_weight, p_model_transformer_h_2_ln_2_bias)
    linear_16 = torch.ops.aten.linear.default(layer_norm_5, p_model_transformer_h_2_mlp_c_fc_weight, p_model_transformer_h_2_mlp_c_fc_bias)
    mul_8 = torch.ops.aten.mul.Tensor(linear_16, 0.5)
    pow_3 = torch.ops.aten.pow.Tensor_Scalar(linear_16, 3.0)
    mul_9 = torch.ops.aten.mul.Tensor(pow_3, 0.044715)
    add_13 = torch.ops.aten.add.Tensor(linear_16, mul_9)
    mul_10 = torch.ops.aten.mul.Tensor(add_13, 0.7978845608028654)
    tanh_2 = torch.ops.aten.tanh.default(mul_10)
    add_14 = torch.ops.aten.add.Tensor(tanh_2, 1.0)
    mul_11 = torch.ops.aten.mul.Tensor(mul_8, add_14)
    linear_17 = torch.ops.aten.linear.default(mul_11, p_model_transformer_h_2_mlp_c_proj_weight, p_model_transformer_h_2_mlp_c_proj_bias)
    dropout_9 = torch.ops.aten.dropout.default(linear_17, 0.0, False)
    add_15 = torch.ops.aten.add.Tensor(add_12, dropout_9)
    layer_norm_6 = torch.ops.aten.layer_norm.default(add_15, [2560], p_model_transformer_h_3_ln_1_weight, p_model_transformer_h_3_ln_1_bias)
    linear_18 = torch.ops.aten.linear.default(layer_norm_6, p_model_transformer_h_3_attn_attention_q_proj_weight)
    linear_19 = torch.ops.aten.linear.default(layer_norm_6, p_model_transformer_h_3_attn_attention_k_proj_weight)
    linear_20 = torch.ops.aten.linear.default(layer_norm_6, p_model_transformer_h_3_attn_attention_v_proj_weight)
    view_12 = torch.ops.aten.view.default(linear_18, [1, 2047, 20, 128])
    permute_12 = torch.ops.aten.permute.default(view_12, [0, 2, 1, 3])
    view_13 = torch.ops.aten.view.default(linear_19, [1, 2047, 20, 128])
    permute_13 = torch.ops.aten.permute.default(view_13, [0, 2, 1, 3])
    view_14 = torch.ops.aten.view.default(linear_20, [1, 2047, 20, 128])
    permute_14 = torch.ops.aten.permute.default(view_14, [0, 2, 1, 3])
    to_9 = torch.ops.aten.to.dtype(permute_12, torch.float32)
    to_10 = torch.ops.aten.to.dtype(permute_13, torch.float32)
    transpose_3 = torch.ops.aten.transpose.int(to_10, -1, -2)
    matmul_6 = torch.ops.aten.matmul.default(to_9, transpose_3)
    slice_27 = torch.ops.aten.slice.Tensor(b_model_transformer_h_3_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_28 = torch.ops.aten.slice.Tensor(slice_27, 1, 0, 9223372036854775807)
    slice_29 = torch.ops.aten.slice.Tensor(slice_28, 2, 0, 2047)
    slice_30 = torch.ops.aten.slice.Tensor(slice_29, 3, 0, 2047)
    lift_fresh_copy_3 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_3_attn_attention_lifted_tensor_3)
    detach__3 = torch.ops.aten.detach_.default(lift_fresh_copy_3)
    where_3 = torch.ops.aten.where.self(slice_30, matmul_6, detach__3)
    slice_31 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_32 = torch.ops.aten.slice.Tensor(slice_31, 1, 0, 9223372036854775807)
    slice_33 = torch.ops.aten.slice.Tensor(slice_32, 2, 0, 9223372036854775807)
    slice_34 = torch.ops.aten.slice.Tensor(slice_33, 3, 0, 2047)
    add_16 = torch.ops.aten.add.Tensor(where_3, slice_34)
    softmax_3 = torch.ops.aten.softmax.int(add_16, -1)
    to_11 = torch.ops.aten.to.dtype(softmax_3, torch.float32)
    dropout_10 = torch.ops.aten.dropout.default(to_11, 0.0, False)
    matmul_7 = torch.ops.aten.matmul.default(dropout_10, permute_14)
    permute_15 = torch.ops.aten.permute.default(matmul_7, [0, 2, 1, 3])
    contiguous_3 = torch.ops.aten.contiguous.default(permute_15)
    view_15 = torch.ops.aten.view.default(contiguous_3, [1, 2047, 2560])
    linear_21 = torch.ops.aten.linear.default(view_15, p_model_transformer_h_3_attn_attention_out_proj_weight, p_model_transformer_h_3_attn_attention_out_proj_bias)
    dropout_11 = torch.ops.aten.dropout.default(linear_21, 0.0, False)
    add_17 = torch.ops.aten.add.Tensor(dropout_11, add_15)
    layer_norm_7 = torch.ops.aten.layer_norm.default(add_17, [2560], p_model_transformer_h_3_ln_2_weight, p_model_transformer_h_3_ln_2_bias)
    linear_22 = torch.ops.aten.linear.default(layer_norm_7, p_model_transformer_h_3_mlp_c_fc_weight, p_model_transformer_h_3_mlp_c_fc_bias)
    mul_12 = torch.ops.aten.mul.Tensor(linear_22, 0.5)
    pow_4 = torch.ops.aten.pow.Tensor_Scalar(linear_22, 3.0)
    mul_13 = torch.ops.aten.mul.Tensor(pow_4, 0.044715)
    add_18 = torch.ops.aten.add.Tensor(linear_22, mul_13)
    mul_14 = torch.ops.aten.mul.Tensor(add_18, 0.7978845608028654)
    tanh_3 = torch.ops.aten.tanh.default(mul_14)
    add_19 = torch.ops.aten.add.Tensor(tanh_3, 1.0)
    mul_15 = torch.ops.aten.mul.Tensor(mul_12, add_19)
    linear_23 = torch.ops.aten.linear.default(mul_15, p_model_transformer_h_3_mlp_c_proj_weight, p_model_transformer_h_3_mlp_c_proj_bias)
    dropout_12 = torch.ops.aten.dropout.default(linear_23, 0.0, False)
    add_20 = torch.ops.aten.add.Tensor(add_17, dropout_12)
    layer_norm_8 = torch.ops.aten.layer_norm.default(add_20, [2560], p_model_transformer_h_4_ln_1_weight, p_model_transformer_h_4_ln_1_bias)
    linear_24 = torch.ops.aten.linear.default(layer_norm_8, p_model_transformer_h_4_attn_attention_q_proj_weight)
    linear_25 = torch.ops.aten.linear.default(layer_norm_8, p_model_transformer_h_4_attn_attention_k_proj_weight)
    linear_26 = torch.ops.aten.linear.default(layer_norm_8, p_model_transformer_h_4_attn_attention_v_proj_weight)
    view_16 = torch.ops.aten.view.default(linear_24, [1, 2047, 20, 128])
    permute_16 = torch.ops.aten.permute.default(view_16, [0, 2, 1, 3])
    view_17 = torch.ops.aten.view.default(linear_25, [1, 2047, 20, 128])
    permute_17 = torch.ops.aten.permute.default(view_17, [0, 2, 1, 3])
    view_18 = torch.ops.aten.view.default(linear_26, [1, 2047, 20, 128])
    permute_18 = torch.ops.aten.permute.default(view_18, [0, 2, 1, 3])
    to_12 = torch.ops.aten.to.dtype(permute_16, torch.float32)
    to_13 = torch.ops.aten.to.dtype(permute_17, torch.float32)
    transpose_4 = torch.ops.aten.transpose.int(to_13, -1, -2)
    matmul_8 = torch.ops.aten.matmul.default(to_12, transpose_4)
    slice_35 = torch.ops.aten.slice.Tensor(b_model_transformer_h_4_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_36 = torch.ops.aten.slice.Tensor(slice_35, 1, 0, 9223372036854775807)
    slice_37 = torch.ops.aten.slice.Tensor(slice_36, 2, 0, 2047)
    slice_38 = torch.ops.aten.slice.Tensor(slice_37, 3, 0, 2047)
    lift_fresh_copy_4 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_4_attn_attention_lifted_tensor_4)
    detach__4 = torch.ops.aten.detach_.default(lift_fresh_copy_4)
    where_4 = torch.ops.aten.where.self(slice_38, matmul_8, detach__4)
    slice_39 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_40 = torch.ops.aten.slice.Tensor(slice_39, 1, 0, 9223372036854775807)
    slice_41 = torch.ops.aten.slice.Tensor(slice_40, 2, 0, 9223372036854775807)
    slice_42 = torch.ops.aten.slice.Tensor(slice_41, 3, 0, 2047)
    add_21 = torch.ops.aten.add.Tensor(where_4, slice_42)
    softmax_4 = torch.ops.aten.softmax.int(add_21, -1)
    to_14 = torch.ops.aten.to.dtype(softmax_4, torch.float32)
    dropout_13 = torch.ops.aten.dropout.default(to_14, 0.0, False)
    matmul_9 = torch.ops.aten.matmul.default(dropout_13, permute_18)
    permute_19 = torch.ops.aten.permute.default(matmul_9, [0, 2, 1, 3])
    contiguous_4 = torch.ops.aten.contiguous.default(permute_19)
    view_19 = torch.ops.aten.view.default(contiguous_4, [1, 2047, 2560])
    linear_27 = torch.ops.aten.linear.default(view_19, p_model_transformer_h_4_attn_attention_out_proj_weight, p_model_transformer_h_4_attn_attention_out_proj_bias)
    dropout_14 = torch.ops.aten.dropout.default(linear_27, 0.0, False)
    add_22 = torch.ops.aten.add.Tensor(dropout_14, add_20)
    layer_norm_9 = torch.ops.aten.layer_norm.default(add_22, [2560], p_model_transformer_h_4_ln_2_weight, p_model_transformer_h_4_ln_2_bias)
    linear_28 = torch.ops.aten.linear.default(layer_norm_9, p_model_transformer_h_4_mlp_c_fc_weight, p_model_transformer_h_4_mlp_c_fc_bias)
    mul_16 = torch.ops.aten.mul.Tensor(linear_28, 0.5)
    pow_5 = torch.ops.aten.pow.Tensor_Scalar(linear_28, 3.0)
    mul_17 = torch.ops.aten.mul.Tensor(pow_5, 0.044715)
    add_23 = torch.ops.aten.add.Tensor(linear_28, mul_17)
    mul_18 = torch.ops.aten.mul.Tensor(add_23, 0.7978845608028654)
    tanh_4 = torch.ops.aten.tanh.default(mul_18)
    add_24 = torch.ops.aten.add.Tensor(tanh_4, 1.0)
    mul_19 = torch.ops.aten.mul.Tensor(mul_16, add_24)
    linear_29 = torch.ops.aten.linear.default(mul_19, p_model_transformer_h_4_mlp_c_proj_weight, p_model_transformer_h_4_mlp_c_proj_bias)
    dropout_15 = torch.ops.aten.dropout.default(linear_29, 0.0, False)
    add_25 = torch.ops.aten.add.Tensor(add_22, dropout_15)
    layer_norm_10 = torch.ops.aten.layer_norm.default(add_25, [2560], p_model_transformer_h_5_ln_1_weight, p_model_transformer_h_5_ln_1_bias)
    linear_30 = torch.ops.aten.linear.default(layer_norm_10, p_model_transformer_h_5_attn_attention_q_proj_weight)
    linear_31 = torch.ops.aten.linear.default(layer_norm_10, p_model_transformer_h_5_attn_attention_k_proj_weight)
    linear_32 = torch.ops.aten.linear.default(layer_norm_10, p_model_transformer_h_5_attn_attention_v_proj_weight)
    view_20 = torch.ops.aten.view.default(linear_30, [1, 2047, 20, 128])
    permute_20 = torch.ops.aten.permute.default(view_20, [0, 2, 1, 3])
    view_21 = torch.ops.aten.view.default(linear_31, [1, 2047, 20, 128])
    permute_21 = torch.ops.aten.permute.default(view_21, [0, 2, 1, 3])
    view_22 = torch.ops.aten.view.default(linear_32, [1, 2047, 20, 128])
    permute_22 = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3])
    to_15 = torch.ops.aten.to.dtype(permute_20, torch.float32)
    to_16 = torch.ops.aten.to.dtype(permute_21, torch.float32)
    transpose_5 = torch.ops.aten.transpose.int(to_16, -1, -2)
    matmul_10 = torch.ops.aten.matmul.default(to_15, transpose_5)
    slice_43 = torch.ops.aten.slice.Tensor(b_model_transformer_h_5_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_44 = torch.ops.aten.slice.Tensor(slice_43, 1, 0, 9223372036854775807)
    slice_45 = torch.ops.aten.slice.Tensor(slice_44, 2, 0, 2047)
    slice_46 = torch.ops.aten.slice.Tensor(slice_45, 3, 0, 2047)
    lift_fresh_copy_5 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_5_attn_attention_lifted_tensor_5)
    detach__5 = torch.ops.aten.detach_.default(lift_fresh_copy_5)
    where_5 = torch.ops.aten.where.self(slice_46, matmul_10, detach__5)
    slice_47 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_48 = torch.ops.aten.slice.Tensor(slice_47, 1, 0, 9223372036854775807)
    slice_49 = torch.ops.aten.slice.Tensor(slice_48, 2, 0, 9223372036854775807)
    slice_50 = torch.ops.aten.slice.Tensor(slice_49, 3, 0, 2047)
    add_26 = torch.ops.aten.add.Tensor(where_5, slice_50)
    softmax_5 = torch.ops.aten.softmax.int(add_26, -1)
    to_17 = torch.ops.aten.to.dtype(softmax_5, torch.float32)
    dropout_16 = torch.ops.aten.dropout.default(to_17, 0.0, False)
    matmul_11 = torch.ops.aten.matmul.default(dropout_16, permute_22)
    permute_23 = torch.ops.aten.permute.default(matmul_11, [0, 2, 1, 3])
    contiguous_5 = torch.ops.aten.contiguous.default(permute_23)
    view_23 = torch.ops.aten.view.default(contiguous_5, [1, 2047, 2560])
    linear_33 = torch.ops.aten.linear.default(view_23, p_model_transformer_h_5_attn_attention_out_proj_weight, p_model_transformer_h_5_attn_attention_out_proj_bias)
    dropout_17 = torch.ops.aten.dropout.default(linear_33, 0.0, False)
    add_27 = torch.ops.aten.add.Tensor(dropout_17, add_25)
    layer_norm_11 = torch.ops.aten.layer_norm.default(add_27, [2560], p_model_transformer_h_5_ln_2_weight, p_model_transformer_h_5_ln_2_bias)
    linear_34 = torch.ops.aten.linear.default(layer_norm_11, p_model_transformer_h_5_mlp_c_fc_weight, p_model_transformer_h_5_mlp_c_fc_bias)
    mul_20 = torch.ops.aten.mul.Tensor(linear_34, 0.5)
    pow_6 = torch.ops.aten.pow.Tensor_Scalar(linear_34, 3.0)
    mul_21 = torch.ops.aten.mul.Tensor(pow_6, 0.044715)
    add_28 = torch.ops.aten.add.Tensor(linear_34, mul_21)
    mul_22 = torch.ops.aten.mul.Tensor(add_28, 0.7978845608028654)
    tanh_5 = torch.ops.aten.tanh.default(mul_22)
    add_29 = torch.ops.aten.add.Tensor(tanh_5, 1.0)
    mul_23 = torch.ops.aten.mul.Tensor(mul_20, add_29)
    linear_35 = torch.ops.aten.linear.default(mul_23, p_model_transformer_h_5_mlp_c_proj_weight, p_model_transformer_h_5_mlp_c_proj_bias)
    dropout_18 = torch.ops.aten.dropout.default(linear_35, 0.0, False)
    add_30 = torch.ops.aten.add.Tensor(add_27, dropout_18)
    layer_norm_12 = torch.ops.aten.layer_norm.default(add_30, [2560], p_model_transformer_h_6_ln_1_weight, p_model_transformer_h_6_ln_1_bias)
    linear_36 = torch.ops.aten.linear.default(layer_norm_12, p_model_transformer_h_6_attn_attention_q_proj_weight)
    linear_37 = torch.ops.aten.linear.default(layer_norm_12, p_model_transformer_h_6_attn_attention_k_proj_weight)
    linear_38 = torch.ops.aten.linear.default(layer_norm_12, p_model_transformer_h_6_attn_attention_v_proj_weight)
    view_24 = torch.ops.aten.view.default(linear_36, [1, 2047, 20, 128])
    permute_24 = torch.ops.aten.permute.default(view_24, [0, 2, 1, 3])
    view_25 = torch.ops.aten.view.default(linear_37, [1, 2047, 20, 128])
    permute_25 = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3])
    view_26 = torch.ops.aten.view.default(linear_38, [1, 2047, 20, 128])
    permute_26 = torch.ops.aten.permute.default(view_26, [0, 2, 1, 3])
    to_18 = torch.ops.aten.to.dtype(permute_24, torch.float32)
    to_19 = torch.ops.aten.to.dtype(permute_25, torch.float32)
    transpose_6 = torch.ops.aten.transpose.int(to_19, -1, -2)
    matmul_12 = torch.ops.aten.matmul.default(to_18, transpose_6)
    slice_51 = torch.ops.aten.slice.Tensor(b_model_transformer_h_6_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_52 = torch.ops.aten.slice.Tensor(slice_51, 1, 0, 9223372036854775807)
    slice_53 = torch.ops.aten.slice.Tensor(slice_52, 2, 0, 2047)
    slice_54 = torch.ops.aten.slice.Tensor(slice_53, 3, 0, 2047)
    lift_fresh_copy_6 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_6_attn_attention_lifted_tensor_6)
    detach__6 = torch.ops.aten.detach_.default(lift_fresh_copy_6)
    where_6 = torch.ops.aten.where.self(slice_54, matmul_12, detach__6)
    slice_55 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_56 = torch.ops.aten.slice.Tensor(slice_55, 1, 0, 9223372036854775807)
    slice_57 = torch.ops.aten.slice.Tensor(slice_56, 2, 0, 9223372036854775807)
    slice_58 = torch.ops.aten.slice.Tensor(slice_57, 3, 0, 2047)
    add_31 = torch.ops.aten.add.Tensor(where_6, slice_58)
    softmax_6 = torch.ops.aten.softmax.int(add_31, -1)
    to_20 = torch.ops.aten.to.dtype(softmax_6, torch.float32)
    dropout_19 = torch.ops.aten.dropout.default(to_20, 0.0, False)
    matmul_13 = torch.ops.aten.matmul.default(dropout_19, permute_26)
    permute_27 = torch.ops.aten.permute.default(matmul_13, [0, 2, 1, 3])
    contiguous_6 = torch.ops.aten.contiguous.default(permute_27)
    view_27 = torch.ops.aten.view.default(contiguous_6, [1, 2047, 2560])
    linear_39 = torch.ops.aten.linear.default(view_27, p_model_transformer_h_6_attn_attention_out_proj_weight, p_model_transformer_h_6_attn_attention_out_proj_bias)
    dropout_20 = torch.ops.aten.dropout.default(linear_39, 0.0, False)
    add_32 = torch.ops.aten.add.Tensor(dropout_20, add_30)
    layer_norm_13 = torch.ops.aten.layer_norm.default(add_32, [2560], p_model_transformer_h_6_ln_2_weight, p_model_transformer_h_6_ln_2_bias)
    linear_40 = torch.ops.aten.linear.default(layer_norm_13, p_model_transformer_h_6_mlp_c_fc_weight, p_model_transformer_h_6_mlp_c_fc_bias)
    mul_24 = torch.ops.aten.mul.Tensor(linear_40, 0.5)
    pow_7 = torch.ops.aten.pow.Tensor_Scalar(linear_40, 3.0)
    mul_25 = torch.ops.aten.mul.Tensor(pow_7, 0.044715)
    add_33 = torch.ops.aten.add.Tensor(linear_40, mul_25)
    mul_26 = torch.ops.aten.mul.Tensor(add_33, 0.7978845608028654)
    tanh_6 = torch.ops.aten.tanh.default(mul_26)
    add_34 = torch.ops.aten.add.Tensor(tanh_6, 1.0)
    mul_27 = torch.ops.aten.mul.Tensor(mul_24, add_34)
    linear_41 = torch.ops.aten.linear.default(mul_27, p_model_transformer_h_6_mlp_c_proj_weight, p_model_transformer_h_6_mlp_c_proj_bias)
    dropout_21 = torch.ops.aten.dropout.default(linear_41, 0.0, False)
    add_35 = torch.ops.aten.add.Tensor(add_32, dropout_21)
    layer_norm_14 = torch.ops.aten.layer_norm.default(add_35, [2560], p_model_transformer_h_7_ln_1_weight, p_model_transformer_h_7_ln_1_bias)
    linear_42 = torch.ops.aten.linear.default(layer_norm_14, p_model_transformer_h_7_attn_attention_q_proj_weight)
    linear_43 = torch.ops.aten.linear.default(layer_norm_14, p_model_transformer_h_7_attn_attention_k_proj_weight)
    linear_44 = torch.ops.aten.linear.default(layer_norm_14, p_model_transformer_h_7_attn_attention_v_proj_weight)
    view_28 = torch.ops.aten.view.default(linear_42, [1, 2047, 20, 128])
    permute_28 = torch.ops.aten.permute.default(view_28, [0, 2, 1, 3])
    view_29 = torch.ops.aten.view.default(linear_43, [1, 2047, 20, 128])
    permute_29 = torch.ops.aten.permute.default(view_29, [0, 2, 1, 3])
    view_30 = torch.ops.aten.view.default(linear_44, [1, 2047, 20, 128])
    permute_30 = torch.ops.aten.permute.default(view_30, [0, 2, 1, 3])
    to_21 = torch.ops.aten.to.dtype(permute_28, torch.float32)
    to_22 = torch.ops.aten.to.dtype(permute_29, torch.float32)
    transpose_7 = torch.ops.aten.transpose.int(to_22, -1, -2)
    matmul_14 = torch.ops.aten.matmul.default(to_21, transpose_7)
    slice_59 = torch.ops.aten.slice.Tensor(b_model_transformer_h_7_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_60 = torch.ops.aten.slice.Tensor(slice_59, 1, 0, 9223372036854775807)
    slice_61 = torch.ops.aten.slice.Tensor(slice_60, 2, 0, 2047)
    slice_62 = torch.ops.aten.slice.Tensor(slice_61, 3, 0, 2047)
    lift_fresh_copy_7 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_7_attn_attention_lifted_tensor_7)
    detach__7 = torch.ops.aten.detach_.default(lift_fresh_copy_7)
    where_7 = torch.ops.aten.where.self(slice_62, matmul_14, detach__7)
    slice_63 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_64 = torch.ops.aten.slice.Tensor(slice_63, 1, 0, 9223372036854775807)
    slice_65 = torch.ops.aten.slice.Tensor(slice_64, 2, 0, 9223372036854775807)
    slice_66 = torch.ops.aten.slice.Tensor(slice_65, 3, 0, 2047)
    add_36 = torch.ops.aten.add.Tensor(where_7, slice_66)
    softmax_7 = torch.ops.aten.softmax.int(add_36, -1)
    to_23 = torch.ops.aten.to.dtype(softmax_7, torch.float32)
    dropout_22 = torch.ops.aten.dropout.default(to_23, 0.0, False)
    matmul_15 = torch.ops.aten.matmul.default(dropout_22, permute_30)
    permute_31 = torch.ops.aten.permute.default(matmul_15, [0, 2, 1, 3])
    contiguous_7 = torch.ops.aten.contiguous.default(permute_31)
    view_31 = torch.ops.aten.view.default(contiguous_7, [1, 2047, 2560])
    linear_45 = torch.ops.aten.linear.default(view_31, p_model_transformer_h_7_attn_attention_out_proj_weight, p_model_transformer_h_7_attn_attention_out_proj_bias)
    dropout_23 = torch.ops.aten.dropout.default(linear_45, 0.0, False)
    add_37 = torch.ops.aten.add.Tensor(dropout_23, add_35)
    layer_norm_15 = torch.ops.aten.layer_norm.default(add_37, [2560], p_model_transformer_h_7_ln_2_weight, p_model_transformer_h_7_ln_2_bias)
    linear_46 = torch.ops.aten.linear.default(layer_norm_15, p_model_transformer_h_7_mlp_c_fc_weight, p_model_transformer_h_7_mlp_c_fc_bias)
    mul_28 = torch.ops.aten.mul.Tensor(linear_46, 0.5)
    pow_8 = torch.ops.aten.pow.Tensor_Scalar(linear_46, 3.0)
    mul_29 = torch.ops.aten.mul.Tensor(pow_8, 0.044715)
    add_38 = torch.ops.aten.add.Tensor(linear_46, mul_29)
    mul_30 = torch.ops.aten.mul.Tensor(add_38, 0.7978845608028654)
    tanh_7 = torch.ops.aten.tanh.default(mul_30)
    add_39 = torch.ops.aten.add.Tensor(tanh_7, 1.0)
    mul_31 = torch.ops.aten.mul.Tensor(mul_28, add_39)
    linear_47 = torch.ops.aten.linear.default(mul_31, p_model_transformer_h_7_mlp_c_proj_weight, p_model_transformer_h_7_mlp_c_proj_bias)
    dropout_24 = torch.ops.aten.dropout.default(linear_47, 0.0, False)
    add_40 = torch.ops.aten.add.Tensor(add_37, dropout_24)
    layer_norm_16 = torch.ops.aten.layer_norm.default(add_40, [2560], p_model_transformer_h_8_ln_1_weight, p_model_transformer_h_8_ln_1_bias)
    linear_48 = torch.ops.aten.linear.default(layer_norm_16, p_model_transformer_h_8_attn_attention_q_proj_weight)
    linear_49 = torch.ops.aten.linear.default(layer_norm_16, p_model_transformer_h_8_attn_attention_k_proj_weight)
    linear_50 = torch.ops.aten.linear.default(layer_norm_16, p_model_transformer_h_8_attn_attention_v_proj_weight)
    view_32 = torch.ops.aten.view.default(linear_48, [1, 2047, 20, 128])
    permute_32 = torch.ops.aten.permute.default(view_32, [0, 2, 1, 3])
    view_33 = torch.ops.aten.view.default(linear_49, [1, 2047, 20, 128])
    permute_33 = torch.ops.aten.permute.default(view_33, [0, 2, 1, 3])
    view_34 = torch.ops.aten.view.default(linear_50, [1, 2047, 20, 128])
    permute_34 = torch.ops.aten.permute.default(view_34, [0, 2, 1, 3])
    to_24 = torch.ops.aten.to.dtype(permute_32, torch.float32)
    to_25 = torch.ops.aten.to.dtype(permute_33, torch.float32)
    transpose_8 = torch.ops.aten.transpose.int(to_25, -1, -2)
    matmul_16 = torch.ops.aten.matmul.default(to_24, transpose_8)
    slice_67 = torch.ops.aten.slice.Tensor(b_model_transformer_h_8_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_68 = torch.ops.aten.slice.Tensor(slice_67, 1, 0, 9223372036854775807)
    slice_69 = torch.ops.aten.slice.Tensor(slice_68, 2, 0, 2047)
    slice_70 = torch.ops.aten.slice.Tensor(slice_69, 3, 0, 2047)
    lift_fresh_copy_8 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_8_attn_attention_lifted_tensor_8)
    detach__8 = torch.ops.aten.detach_.default(lift_fresh_copy_8)
    where_8 = torch.ops.aten.where.self(slice_70, matmul_16, detach__8)
    slice_71 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_72 = torch.ops.aten.slice.Tensor(slice_71, 1, 0, 9223372036854775807)
    slice_73 = torch.ops.aten.slice.Tensor(slice_72, 2, 0, 9223372036854775807)
    slice_74 = torch.ops.aten.slice.Tensor(slice_73, 3, 0, 2047)
    add_41 = torch.ops.aten.add.Tensor(where_8, slice_74)
    softmax_8 = torch.ops.aten.softmax.int(add_41, -1)
    to_26 = torch.ops.aten.to.dtype(softmax_8, torch.float32)
    dropout_25 = torch.ops.aten.dropout.default(to_26, 0.0, False)
    matmul_17 = torch.ops.aten.matmul.default(dropout_25, permute_34)
    permute_35 = torch.ops.aten.permute.default(matmul_17, [0, 2, 1, 3])
    contiguous_8 = torch.ops.aten.contiguous.default(permute_35)
    view_35 = torch.ops.aten.view.default(contiguous_8, [1, 2047, 2560])
    linear_51 = torch.ops.aten.linear.default(view_35, p_model_transformer_h_8_attn_attention_out_proj_weight, p_model_transformer_h_8_attn_attention_out_proj_bias)
    dropout_26 = torch.ops.aten.dropout.default(linear_51, 0.0, False)
    add_42 = torch.ops.aten.add.Tensor(dropout_26, add_40)
    layer_norm_17 = torch.ops.aten.layer_norm.default(add_42, [2560], p_model_transformer_h_8_ln_2_weight, p_model_transformer_h_8_ln_2_bias)
    linear_52 = torch.ops.aten.linear.default(layer_norm_17, p_model_transformer_h_8_mlp_c_fc_weight, p_model_transformer_h_8_mlp_c_fc_bias)
    mul_32 = torch.ops.aten.mul.Tensor(linear_52, 0.5)
    pow_9 = torch.ops.aten.pow.Tensor_Scalar(linear_52, 3.0)
    mul_33 = torch.ops.aten.mul.Tensor(pow_9, 0.044715)
    add_43 = torch.ops.aten.add.Tensor(linear_52, mul_33)
    mul_34 = torch.ops.aten.mul.Tensor(add_43, 0.7978845608028654)
    tanh_8 = torch.ops.aten.tanh.default(mul_34)
    add_44 = torch.ops.aten.add.Tensor(tanh_8, 1.0)
    mul_35 = torch.ops.aten.mul.Tensor(mul_32, add_44)
    linear_53 = torch.ops.aten.linear.default(mul_35, p_model_transformer_h_8_mlp_c_proj_weight, p_model_transformer_h_8_mlp_c_proj_bias)
    dropout_27 = torch.ops.aten.dropout.default(linear_53, 0.0, False)
    add_45 = torch.ops.aten.add.Tensor(add_42, dropout_27)
    layer_norm_18 = torch.ops.aten.layer_norm.default(add_45, [2560], p_model_transformer_h_9_ln_1_weight, p_model_transformer_h_9_ln_1_bias)
    linear_54 = torch.ops.aten.linear.default(layer_norm_18, p_model_transformer_h_9_attn_attention_q_proj_weight)
    linear_55 = torch.ops.aten.linear.default(layer_norm_18, p_model_transformer_h_9_attn_attention_k_proj_weight)
    linear_56 = torch.ops.aten.linear.default(layer_norm_18, p_model_transformer_h_9_attn_attention_v_proj_weight)
    view_36 = torch.ops.aten.view.default(linear_54, [1, 2047, 20, 128])
    permute_36 = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3])
    view_37 = torch.ops.aten.view.default(linear_55, [1, 2047, 20, 128])
    permute_37 = torch.ops.aten.permute.default(view_37, [0, 2, 1, 3])
    view_38 = torch.ops.aten.view.default(linear_56, [1, 2047, 20, 128])
    permute_38 = torch.ops.aten.permute.default(view_38, [0, 2, 1, 3])
    to_27 = torch.ops.aten.to.dtype(permute_36, torch.float32)
    to_28 = torch.ops.aten.to.dtype(permute_37, torch.float32)
    transpose_9 = torch.ops.aten.transpose.int(to_28, -1, -2)
    matmul_18 = torch.ops.aten.matmul.default(to_27, transpose_9)
    slice_75 = torch.ops.aten.slice.Tensor(b_model_transformer_h_9_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_76 = torch.ops.aten.slice.Tensor(slice_75, 1, 0, 9223372036854775807)
    slice_77 = torch.ops.aten.slice.Tensor(slice_76, 2, 0, 2047)
    slice_78 = torch.ops.aten.slice.Tensor(slice_77, 3, 0, 2047)
    lift_fresh_copy_9 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_9_attn_attention_lifted_tensor_9)
    detach__9 = torch.ops.aten.detach_.default(lift_fresh_copy_9)
    where_9 = torch.ops.aten.where.self(slice_78, matmul_18, detach__9)
    slice_79 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_80 = torch.ops.aten.slice.Tensor(slice_79, 1, 0, 9223372036854775807)
    slice_81 = torch.ops.aten.slice.Tensor(slice_80, 2, 0, 9223372036854775807)
    slice_82 = torch.ops.aten.slice.Tensor(slice_81, 3, 0, 2047)
    add_46 = torch.ops.aten.add.Tensor(where_9, slice_82)
    softmax_9 = torch.ops.aten.softmax.int(add_46, -1)
    to_29 = torch.ops.aten.to.dtype(softmax_9, torch.float32)
    dropout_28 = torch.ops.aten.dropout.default(to_29, 0.0, False)
    matmul_19 = torch.ops.aten.matmul.default(dropout_28, permute_38)
    permute_39 = torch.ops.aten.permute.default(matmul_19, [0, 2, 1, 3])
    contiguous_9 = torch.ops.aten.contiguous.default(permute_39)
    view_39 = torch.ops.aten.view.default(contiguous_9, [1, 2047, 2560])
    linear_57 = torch.ops.aten.linear.default(view_39, p_model_transformer_h_9_attn_attention_out_proj_weight, p_model_transformer_h_9_attn_attention_out_proj_bias)
    dropout_29 = torch.ops.aten.dropout.default(linear_57, 0.0, False)
    add_47 = torch.ops.aten.add.Tensor(dropout_29, add_45)
    layer_norm_19 = torch.ops.aten.layer_norm.default(add_47, [2560], p_model_transformer_h_9_ln_2_weight, p_model_transformer_h_9_ln_2_bias)
    linear_58 = torch.ops.aten.linear.default(layer_norm_19, p_model_transformer_h_9_mlp_c_fc_weight, p_model_transformer_h_9_mlp_c_fc_bias)
    mul_36 = torch.ops.aten.mul.Tensor(linear_58, 0.5)
    pow_10 = torch.ops.aten.pow.Tensor_Scalar(linear_58, 3.0)
    mul_37 = torch.ops.aten.mul.Tensor(pow_10, 0.044715)
    add_48 = torch.ops.aten.add.Tensor(linear_58, mul_37)
    mul_38 = torch.ops.aten.mul.Tensor(add_48, 0.7978845608028654)
    tanh_9 = torch.ops.aten.tanh.default(mul_38)
    add_49 = torch.ops.aten.add.Tensor(tanh_9, 1.0)
    mul_39 = torch.ops.aten.mul.Tensor(mul_36, add_49)
    linear_59 = torch.ops.aten.linear.default(mul_39, p_model_transformer_h_9_mlp_c_proj_weight, p_model_transformer_h_9_mlp_c_proj_bias)
    dropout_30 = torch.ops.aten.dropout.default(linear_59, 0.0, False)
    add_50 = torch.ops.aten.add.Tensor(add_47, dropout_30)
    layer_norm_20 = torch.ops.aten.layer_norm.default(add_50, [2560], p_model_transformer_h_10_ln_1_weight, p_model_transformer_h_10_ln_1_bias)
    linear_60 = torch.ops.aten.linear.default(layer_norm_20, p_model_transformer_h_10_attn_attention_q_proj_weight)
    linear_61 = torch.ops.aten.linear.default(layer_norm_20, p_model_transformer_h_10_attn_attention_k_proj_weight)
    linear_62 = torch.ops.aten.linear.default(layer_norm_20, p_model_transformer_h_10_attn_attention_v_proj_weight)
    view_40 = torch.ops.aten.view.default(linear_60, [1, 2047, 20, 128])
    permute_40 = torch.ops.aten.permute.default(view_40, [0, 2, 1, 3])
    view_41 = torch.ops.aten.view.default(linear_61, [1, 2047, 20, 128])
    permute_41 = torch.ops.aten.permute.default(view_41, [0, 2, 1, 3])
    view_42 = torch.ops.aten.view.default(linear_62, [1, 2047, 20, 128])
    permute_42 = torch.ops.aten.permute.default(view_42, [0, 2, 1, 3])
    to_30 = torch.ops.aten.to.dtype(permute_40, torch.float32)
    to_31 = torch.ops.aten.to.dtype(permute_41, torch.float32)
    transpose_10 = torch.ops.aten.transpose.int(to_31, -1, -2)
    matmul_20 = torch.ops.aten.matmul.default(to_30, transpose_10)
    slice_83 = torch.ops.aten.slice.Tensor(b_model_transformer_h_10_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_84 = torch.ops.aten.slice.Tensor(slice_83, 1, 0, 9223372036854775807)
    slice_85 = torch.ops.aten.slice.Tensor(slice_84, 2, 0, 2047)
    slice_86 = torch.ops.aten.slice.Tensor(slice_85, 3, 0, 2047)
    lift_fresh_copy_10 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_10_attn_attention_lifted_tensor_10)
    detach__10 = torch.ops.aten.detach_.default(lift_fresh_copy_10)
    where_10 = torch.ops.aten.where.self(slice_86, matmul_20, detach__10)
    slice_87 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_88 = torch.ops.aten.slice.Tensor(slice_87, 1, 0, 9223372036854775807)
    slice_89 = torch.ops.aten.slice.Tensor(slice_88, 2, 0, 9223372036854775807)
    slice_90 = torch.ops.aten.slice.Tensor(slice_89, 3, 0, 2047)
    add_51 = torch.ops.aten.add.Tensor(where_10, slice_90)
    softmax_10 = torch.ops.aten.softmax.int(add_51, -1)
    to_32 = torch.ops.aten.to.dtype(softmax_10, torch.float32)
    dropout_31 = torch.ops.aten.dropout.default(to_32, 0.0, False)
    matmul_21 = torch.ops.aten.matmul.default(dropout_31, permute_42)
    permute_43 = torch.ops.aten.permute.default(matmul_21, [0, 2, 1, 3])
    contiguous_10 = torch.ops.aten.contiguous.default(permute_43)
    view_43 = torch.ops.aten.view.default(contiguous_10, [1, 2047, 2560])
    linear_63 = torch.ops.aten.linear.default(view_43, p_model_transformer_h_10_attn_attention_out_proj_weight, p_model_transformer_h_10_attn_attention_out_proj_bias)
    dropout_32 = torch.ops.aten.dropout.default(linear_63, 0.0, False)
    add_52 = torch.ops.aten.add.Tensor(dropout_32, add_50)
    layer_norm_21 = torch.ops.aten.layer_norm.default(add_52, [2560], p_model_transformer_h_10_ln_2_weight, p_model_transformer_h_10_ln_2_bias)
    linear_64 = torch.ops.aten.linear.default(layer_norm_21, p_model_transformer_h_10_mlp_c_fc_weight, p_model_transformer_h_10_mlp_c_fc_bias)
    mul_40 = torch.ops.aten.mul.Tensor(linear_64, 0.5)
    pow_11 = torch.ops.aten.pow.Tensor_Scalar(linear_64, 3.0)
    mul_41 = torch.ops.aten.mul.Tensor(pow_11, 0.044715)
    add_53 = torch.ops.aten.add.Tensor(linear_64, mul_41)
    mul_42 = torch.ops.aten.mul.Tensor(add_53, 0.7978845608028654)
    tanh_10 = torch.ops.aten.tanh.default(mul_42)
    add_54 = torch.ops.aten.add.Tensor(tanh_10, 1.0)
    mul_43 = torch.ops.aten.mul.Tensor(mul_40, add_54)
    linear_65 = torch.ops.aten.linear.default(mul_43, p_model_transformer_h_10_mlp_c_proj_weight, p_model_transformer_h_10_mlp_c_proj_bias)
    dropout_33 = torch.ops.aten.dropout.default(linear_65, 0.0, False)
    add_55 = torch.ops.aten.add.Tensor(add_52, dropout_33)
    layer_norm_22 = torch.ops.aten.layer_norm.default(add_55, [2560], p_model_transformer_h_11_ln_1_weight, p_model_transformer_h_11_ln_1_bias)
    linear_66 = torch.ops.aten.linear.default(layer_norm_22, p_model_transformer_h_11_attn_attention_q_proj_weight)
    linear_67 = torch.ops.aten.linear.default(layer_norm_22, p_model_transformer_h_11_attn_attention_k_proj_weight)
    linear_68 = torch.ops.aten.linear.default(layer_norm_22, p_model_transformer_h_11_attn_attention_v_proj_weight)
    view_44 = torch.ops.aten.view.default(linear_66, [1, 2047, 20, 128])
    permute_44 = torch.ops.aten.permute.default(view_44, [0, 2, 1, 3])
    view_45 = torch.ops.aten.view.default(linear_67, [1, 2047, 20, 128])
    permute_45 = torch.ops.aten.permute.default(view_45, [0, 2, 1, 3])
    view_46 = torch.ops.aten.view.default(linear_68, [1, 2047, 20, 128])
    permute_46 = torch.ops.aten.permute.default(view_46, [0, 2, 1, 3])
    to_33 = torch.ops.aten.to.dtype(permute_44, torch.float32)
    to_34 = torch.ops.aten.to.dtype(permute_45, torch.float32)
    transpose_11 = torch.ops.aten.transpose.int(to_34, -1, -2)
    matmul_22 = torch.ops.aten.matmul.default(to_33, transpose_11)
    slice_91 = torch.ops.aten.slice.Tensor(b_model_transformer_h_11_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_92 = torch.ops.aten.slice.Tensor(slice_91, 1, 0, 9223372036854775807)
    slice_93 = torch.ops.aten.slice.Tensor(slice_92, 2, 0, 2047)
    slice_94 = torch.ops.aten.slice.Tensor(slice_93, 3, 0, 2047)
    lift_fresh_copy_11 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_11_attn_attention_lifted_tensor_11)
    detach__11 = torch.ops.aten.detach_.default(lift_fresh_copy_11)
    where_11 = torch.ops.aten.where.self(slice_94, matmul_22, detach__11)
    slice_95 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_96 = torch.ops.aten.slice.Tensor(slice_95, 1, 0, 9223372036854775807)
    slice_97 = torch.ops.aten.slice.Tensor(slice_96, 2, 0, 9223372036854775807)
    slice_98 = torch.ops.aten.slice.Tensor(slice_97, 3, 0, 2047)
    add_56 = torch.ops.aten.add.Tensor(where_11, slice_98)
    softmax_11 = torch.ops.aten.softmax.int(add_56, -1)
    to_35 = torch.ops.aten.to.dtype(softmax_11, torch.float32)
    dropout_34 = torch.ops.aten.dropout.default(to_35, 0.0, False)
    matmul_23 = torch.ops.aten.matmul.default(dropout_34, permute_46)
    permute_47 = torch.ops.aten.permute.default(matmul_23, [0, 2, 1, 3])
    contiguous_11 = torch.ops.aten.contiguous.default(permute_47)
    view_47 = torch.ops.aten.view.default(contiguous_11, [1, 2047, 2560])
    linear_69 = torch.ops.aten.linear.default(view_47, p_model_transformer_h_11_attn_attention_out_proj_weight, p_model_transformer_h_11_attn_attention_out_proj_bias)
    dropout_35 = torch.ops.aten.dropout.default(linear_69, 0.0, False)
    add_57 = torch.ops.aten.add.Tensor(dropout_35, add_55)
    layer_norm_23 = torch.ops.aten.layer_norm.default(add_57, [2560], p_model_transformer_h_11_ln_2_weight, p_model_transformer_h_11_ln_2_bias)
    linear_70 = torch.ops.aten.linear.default(layer_norm_23, p_model_transformer_h_11_mlp_c_fc_weight, p_model_transformer_h_11_mlp_c_fc_bias)
    mul_44 = torch.ops.aten.mul.Tensor(linear_70, 0.5)
    pow_12 = torch.ops.aten.pow.Tensor_Scalar(linear_70, 3.0)
    mul_45 = torch.ops.aten.mul.Tensor(pow_12, 0.044715)
    add_58 = torch.ops.aten.add.Tensor(linear_70, mul_45)
    mul_46 = torch.ops.aten.mul.Tensor(add_58, 0.7978845608028654)
    tanh_11 = torch.ops.aten.tanh.default(mul_46)
    add_59 = torch.ops.aten.add.Tensor(tanh_11, 1.0)
    mul_47 = torch.ops.aten.mul.Tensor(mul_44, add_59)
    linear_71 = torch.ops.aten.linear.default(mul_47, p_model_transformer_h_11_mlp_c_proj_weight, p_model_transformer_h_11_mlp_c_proj_bias)
    dropout_36 = torch.ops.aten.dropout.default(linear_71, 0.0, False)
    add_60 = torch.ops.aten.add.Tensor(add_57, dropout_36)
    layer_norm_24 = torch.ops.aten.layer_norm.default(add_60, [2560], p_model_transformer_h_12_ln_1_weight, p_model_transformer_h_12_ln_1_bias)
    linear_72 = torch.ops.aten.linear.default(layer_norm_24, p_model_transformer_h_12_attn_attention_q_proj_weight)
    linear_73 = torch.ops.aten.linear.default(layer_norm_24, p_model_transformer_h_12_attn_attention_k_proj_weight)
    linear_74 = torch.ops.aten.linear.default(layer_norm_24, p_model_transformer_h_12_attn_attention_v_proj_weight)
    view_48 = torch.ops.aten.view.default(linear_72, [1, 2047, 20, 128])
    permute_48 = torch.ops.aten.permute.default(view_48, [0, 2, 1, 3])
    view_49 = torch.ops.aten.view.default(linear_73, [1, 2047, 20, 128])
    permute_49 = torch.ops.aten.permute.default(view_49, [0, 2, 1, 3])
    view_50 = torch.ops.aten.view.default(linear_74, [1, 2047, 20, 128])
    permute_50 = torch.ops.aten.permute.default(view_50, [0, 2, 1, 3])
    to_36 = torch.ops.aten.to.dtype(permute_48, torch.float32)
    to_37 = torch.ops.aten.to.dtype(permute_49, torch.float32)
    transpose_12 = torch.ops.aten.transpose.int(to_37, -1, -2)
    matmul_24 = torch.ops.aten.matmul.default(to_36, transpose_12)
    slice_99 = torch.ops.aten.slice.Tensor(b_model_transformer_h_12_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_100 = torch.ops.aten.slice.Tensor(slice_99, 1, 0, 9223372036854775807)
    slice_101 = torch.ops.aten.slice.Tensor(slice_100, 2, 0, 2047)
    slice_102 = torch.ops.aten.slice.Tensor(slice_101, 3, 0, 2047)
    lift_fresh_copy_12 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_12_attn_attention_lifted_tensor_12)
    detach__12 = torch.ops.aten.detach_.default(lift_fresh_copy_12)
    where_12 = torch.ops.aten.where.self(slice_102, matmul_24, detach__12)
    slice_103 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_104 = torch.ops.aten.slice.Tensor(slice_103, 1, 0, 9223372036854775807)
    slice_105 = torch.ops.aten.slice.Tensor(slice_104, 2, 0, 9223372036854775807)
    slice_106 = torch.ops.aten.slice.Tensor(slice_105, 3, 0, 2047)
    add_61 = torch.ops.aten.add.Tensor(where_12, slice_106)
    softmax_12 = torch.ops.aten.softmax.int(add_61, -1)
    to_38 = torch.ops.aten.to.dtype(softmax_12, torch.float32)
    dropout_37 = torch.ops.aten.dropout.default(to_38, 0.0, False)
    matmul_25 = torch.ops.aten.matmul.default(dropout_37, permute_50)
    permute_51 = torch.ops.aten.permute.default(matmul_25, [0, 2, 1, 3])
    contiguous_12 = torch.ops.aten.contiguous.default(permute_51)
    view_51 = torch.ops.aten.view.default(contiguous_12, [1, 2047, 2560])
    linear_75 = torch.ops.aten.linear.default(view_51, p_model_transformer_h_12_attn_attention_out_proj_weight, p_model_transformer_h_12_attn_attention_out_proj_bias)
    dropout_38 = torch.ops.aten.dropout.default(linear_75, 0.0, False)
    add_62 = torch.ops.aten.add.Tensor(dropout_38, add_60)
    layer_norm_25 = torch.ops.aten.layer_norm.default(add_62, [2560], p_model_transformer_h_12_ln_2_weight, p_model_transformer_h_12_ln_2_bias)
    linear_76 = torch.ops.aten.linear.default(layer_norm_25, p_model_transformer_h_12_mlp_c_fc_weight, p_model_transformer_h_12_mlp_c_fc_bias)
    mul_48 = torch.ops.aten.mul.Tensor(linear_76, 0.5)
    pow_13 = torch.ops.aten.pow.Tensor_Scalar(linear_76, 3.0)
    mul_49 = torch.ops.aten.mul.Tensor(pow_13, 0.044715)
    add_63 = torch.ops.aten.add.Tensor(linear_76, mul_49)
    mul_50 = torch.ops.aten.mul.Tensor(add_63, 0.7978845608028654)
    tanh_12 = torch.ops.aten.tanh.default(mul_50)
    add_64 = torch.ops.aten.add.Tensor(tanh_12, 1.0)
    mul_51 = torch.ops.aten.mul.Tensor(mul_48, add_64)
    linear_77 = torch.ops.aten.linear.default(mul_51, p_model_transformer_h_12_mlp_c_proj_weight, p_model_transformer_h_12_mlp_c_proj_bias)
    dropout_39 = torch.ops.aten.dropout.default(linear_77, 0.0, False)
    add_65 = torch.ops.aten.add.Tensor(add_62, dropout_39)
    layer_norm_26 = torch.ops.aten.layer_norm.default(add_65, [2560], p_model_transformer_h_13_ln_1_weight, p_model_transformer_h_13_ln_1_bias)
    linear_78 = torch.ops.aten.linear.default(layer_norm_26, p_model_transformer_h_13_attn_attention_q_proj_weight)
    linear_79 = torch.ops.aten.linear.default(layer_norm_26, p_model_transformer_h_13_attn_attention_k_proj_weight)
    linear_80 = torch.ops.aten.linear.default(layer_norm_26, p_model_transformer_h_13_attn_attention_v_proj_weight)
    view_52 = torch.ops.aten.view.default(linear_78, [1, 2047, 20, 128])
    permute_52 = torch.ops.aten.permute.default(view_52, [0, 2, 1, 3])
    view_53 = torch.ops.aten.view.default(linear_79, [1, 2047, 20, 128])
    permute_53 = torch.ops.aten.permute.default(view_53, [0, 2, 1, 3])
    view_54 = torch.ops.aten.view.default(linear_80, [1, 2047, 20, 128])
    permute_54 = torch.ops.aten.permute.default(view_54, [0, 2, 1, 3])
    to_39 = torch.ops.aten.to.dtype(permute_52, torch.float32)
    to_40 = torch.ops.aten.to.dtype(permute_53, torch.float32)
    transpose_13 = torch.ops.aten.transpose.int(to_40, -1, -2)
    matmul_26 = torch.ops.aten.matmul.default(to_39, transpose_13)
    slice_107 = torch.ops.aten.slice.Tensor(b_model_transformer_h_13_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_108 = torch.ops.aten.slice.Tensor(slice_107, 1, 0, 9223372036854775807)
    slice_109 = torch.ops.aten.slice.Tensor(slice_108, 2, 0, 2047)
    slice_110 = torch.ops.aten.slice.Tensor(slice_109, 3, 0, 2047)
    lift_fresh_copy_13 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_13_attn_attention_lifted_tensor_13)
    detach__13 = torch.ops.aten.detach_.default(lift_fresh_copy_13)
    where_13 = torch.ops.aten.where.self(slice_110, matmul_26, detach__13)
    slice_111 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_112 = torch.ops.aten.slice.Tensor(slice_111, 1, 0, 9223372036854775807)
    slice_113 = torch.ops.aten.slice.Tensor(slice_112, 2, 0, 9223372036854775807)
    slice_114 = torch.ops.aten.slice.Tensor(slice_113, 3, 0, 2047)
    add_66 = torch.ops.aten.add.Tensor(where_13, slice_114)
    softmax_13 = torch.ops.aten.softmax.int(add_66, -1)
    to_41 = torch.ops.aten.to.dtype(softmax_13, torch.float32)
    dropout_40 = torch.ops.aten.dropout.default(to_41, 0.0, False)
    matmul_27 = torch.ops.aten.matmul.default(dropout_40, permute_54)
    permute_55 = torch.ops.aten.permute.default(matmul_27, [0, 2, 1, 3])
    contiguous_13 = torch.ops.aten.contiguous.default(permute_55)
    view_55 = torch.ops.aten.view.default(contiguous_13, [1, 2047, 2560])
    linear_81 = torch.ops.aten.linear.default(view_55, p_model_transformer_h_13_attn_attention_out_proj_weight, p_model_transformer_h_13_attn_attention_out_proj_bias)
    dropout_41 = torch.ops.aten.dropout.default(linear_81, 0.0, False)
    add_67 = torch.ops.aten.add.Tensor(dropout_41, add_65)
    layer_norm_27 = torch.ops.aten.layer_norm.default(add_67, [2560], p_model_transformer_h_13_ln_2_weight, p_model_transformer_h_13_ln_2_bias)
    linear_82 = torch.ops.aten.linear.default(layer_norm_27, p_model_transformer_h_13_mlp_c_fc_weight, p_model_transformer_h_13_mlp_c_fc_bias)
    mul_52 = torch.ops.aten.mul.Tensor(linear_82, 0.5)
    pow_14 = torch.ops.aten.pow.Tensor_Scalar(linear_82, 3.0)
    mul_53 = torch.ops.aten.mul.Tensor(pow_14, 0.044715)
    add_68 = torch.ops.aten.add.Tensor(linear_82, mul_53)
    mul_54 = torch.ops.aten.mul.Tensor(add_68, 0.7978845608028654)
    tanh_13 = torch.ops.aten.tanh.default(mul_54)
    add_69 = torch.ops.aten.add.Tensor(tanh_13, 1.0)
    mul_55 = torch.ops.aten.mul.Tensor(mul_52, add_69)
    linear_83 = torch.ops.aten.linear.default(mul_55, p_model_transformer_h_13_mlp_c_proj_weight, p_model_transformer_h_13_mlp_c_proj_bias)
    dropout_42 = torch.ops.aten.dropout.default(linear_83, 0.0, False)
    add_70 = torch.ops.aten.add.Tensor(add_67, dropout_42)
    layer_norm_28 = torch.ops.aten.layer_norm.default(add_70, [2560], p_model_transformer_h_14_ln_1_weight, p_model_transformer_h_14_ln_1_bias)
    linear_84 = torch.ops.aten.linear.default(layer_norm_28, p_model_transformer_h_14_attn_attention_q_proj_weight)
    linear_85 = torch.ops.aten.linear.default(layer_norm_28, p_model_transformer_h_14_attn_attention_k_proj_weight)
    linear_86 = torch.ops.aten.linear.default(layer_norm_28, p_model_transformer_h_14_attn_attention_v_proj_weight)
    view_56 = torch.ops.aten.view.default(linear_84, [1, 2047, 20, 128])
    permute_56 = torch.ops.aten.permute.default(view_56, [0, 2, 1, 3])
    view_57 = torch.ops.aten.view.default(linear_85, [1, 2047, 20, 128])
    permute_57 = torch.ops.aten.permute.default(view_57, [0, 2, 1, 3])
    view_58 = torch.ops.aten.view.default(linear_86, [1, 2047, 20, 128])
    permute_58 = torch.ops.aten.permute.default(view_58, [0, 2, 1, 3])
    to_42 = torch.ops.aten.to.dtype(permute_56, torch.float32)
    to_43 = torch.ops.aten.to.dtype(permute_57, torch.float32)
    transpose_14 = torch.ops.aten.transpose.int(to_43, -1, -2)
    matmul_28 = torch.ops.aten.matmul.default(to_42, transpose_14)
    slice_115 = torch.ops.aten.slice.Tensor(b_model_transformer_h_14_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_116 = torch.ops.aten.slice.Tensor(slice_115, 1, 0, 9223372036854775807)
    slice_117 = torch.ops.aten.slice.Tensor(slice_116, 2, 0, 2047)
    slice_118 = torch.ops.aten.slice.Tensor(slice_117, 3, 0, 2047)
    lift_fresh_copy_14 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_14_attn_attention_lifted_tensor_14)
    detach__14 = torch.ops.aten.detach_.default(lift_fresh_copy_14)
    where_14 = torch.ops.aten.where.self(slice_118, matmul_28, detach__14)
    slice_119 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_120 = torch.ops.aten.slice.Tensor(slice_119, 1, 0, 9223372036854775807)
    slice_121 = torch.ops.aten.slice.Tensor(slice_120, 2, 0, 9223372036854775807)
    slice_122 = torch.ops.aten.slice.Tensor(slice_121, 3, 0, 2047)
    add_71 = torch.ops.aten.add.Tensor(where_14, slice_122)
    softmax_14 = torch.ops.aten.softmax.int(add_71, -1)
    to_44 = torch.ops.aten.to.dtype(softmax_14, torch.float32)
    dropout_43 = torch.ops.aten.dropout.default(to_44, 0.0, False)
    matmul_29 = torch.ops.aten.matmul.default(dropout_43, permute_58)
    permute_59 = torch.ops.aten.permute.default(matmul_29, [0, 2, 1, 3])
    contiguous_14 = torch.ops.aten.contiguous.default(permute_59)
    view_59 = torch.ops.aten.view.default(contiguous_14, [1, 2047, 2560])
    linear_87 = torch.ops.aten.linear.default(view_59, p_model_transformer_h_14_attn_attention_out_proj_weight, p_model_transformer_h_14_attn_attention_out_proj_bias)
    dropout_44 = torch.ops.aten.dropout.default(linear_87, 0.0, False)
    add_72 = torch.ops.aten.add.Tensor(dropout_44, add_70)
    layer_norm_29 = torch.ops.aten.layer_norm.default(add_72, [2560], p_model_transformer_h_14_ln_2_weight, p_model_transformer_h_14_ln_2_bias)
    linear_88 = torch.ops.aten.linear.default(layer_norm_29, p_model_transformer_h_14_mlp_c_fc_weight, p_model_transformer_h_14_mlp_c_fc_bias)
    mul_56 = torch.ops.aten.mul.Tensor(linear_88, 0.5)
    pow_15 = torch.ops.aten.pow.Tensor_Scalar(linear_88, 3.0)
    mul_57 = torch.ops.aten.mul.Tensor(pow_15, 0.044715)
    add_73 = torch.ops.aten.add.Tensor(linear_88, mul_57)
    mul_58 = torch.ops.aten.mul.Tensor(add_73, 0.7978845608028654)
    tanh_14 = torch.ops.aten.tanh.default(mul_58)
    add_74 = torch.ops.aten.add.Tensor(tanh_14, 1.0)
    mul_59 = torch.ops.aten.mul.Tensor(mul_56, add_74)
    linear_89 = torch.ops.aten.linear.default(mul_59, p_model_transformer_h_14_mlp_c_proj_weight, p_model_transformer_h_14_mlp_c_proj_bias)
    dropout_45 = torch.ops.aten.dropout.default(linear_89, 0.0, False)
    add_75 = torch.ops.aten.add.Tensor(add_72, dropout_45)
    layer_norm_30 = torch.ops.aten.layer_norm.default(add_75, [2560], p_model_transformer_h_15_ln_1_weight, p_model_transformer_h_15_ln_1_bias)
    linear_90 = torch.ops.aten.linear.default(layer_norm_30, p_model_transformer_h_15_attn_attention_q_proj_weight)
    linear_91 = torch.ops.aten.linear.default(layer_norm_30, p_model_transformer_h_15_attn_attention_k_proj_weight)
    linear_92 = torch.ops.aten.linear.default(layer_norm_30, p_model_transformer_h_15_attn_attention_v_proj_weight)
    view_60 = torch.ops.aten.view.default(linear_90, [1, 2047, 20, 128])
    permute_60 = torch.ops.aten.permute.default(view_60, [0, 2, 1, 3])
    view_61 = torch.ops.aten.view.default(linear_91, [1, 2047, 20, 128])
    permute_61 = torch.ops.aten.permute.default(view_61, [0, 2, 1, 3])
    view_62 = torch.ops.aten.view.default(linear_92, [1, 2047, 20, 128])
    permute_62 = torch.ops.aten.permute.default(view_62, [0, 2, 1, 3])
    to_45 = torch.ops.aten.to.dtype(permute_60, torch.float32)
    to_46 = torch.ops.aten.to.dtype(permute_61, torch.float32)
    transpose_15 = torch.ops.aten.transpose.int(to_46, -1, -2)
    matmul_30 = torch.ops.aten.matmul.default(to_45, transpose_15)
    slice_123 = torch.ops.aten.slice.Tensor(b_model_transformer_h_15_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_124 = torch.ops.aten.slice.Tensor(slice_123, 1, 0, 9223372036854775807)
    slice_125 = torch.ops.aten.slice.Tensor(slice_124, 2, 0, 2047)
    slice_126 = torch.ops.aten.slice.Tensor(slice_125, 3, 0, 2047)
    lift_fresh_copy_15 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_15_attn_attention_lifted_tensor_15)
    detach__15 = torch.ops.aten.detach_.default(lift_fresh_copy_15)
    where_15 = torch.ops.aten.where.self(slice_126, matmul_30, detach__15)
    slice_127 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_128 = torch.ops.aten.slice.Tensor(slice_127, 1, 0, 9223372036854775807)
    slice_129 = torch.ops.aten.slice.Tensor(slice_128, 2, 0, 9223372036854775807)
    slice_130 = torch.ops.aten.slice.Tensor(slice_129, 3, 0, 2047)
    add_76 = torch.ops.aten.add.Tensor(where_15, slice_130)
    softmax_15 = torch.ops.aten.softmax.int(add_76, -1)
    to_47 = torch.ops.aten.to.dtype(softmax_15, torch.float32)
    dropout_46 = torch.ops.aten.dropout.default(to_47, 0.0, False)
    matmul_31 = torch.ops.aten.matmul.default(dropout_46, permute_62)
    permute_63 = torch.ops.aten.permute.default(matmul_31, [0, 2, 1, 3])
    contiguous_15 = torch.ops.aten.contiguous.default(permute_63)
    view_63 = torch.ops.aten.view.default(contiguous_15, [1, 2047, 2560])
    linear_93 = torch.ops.aten.linear.default(view_63, p_model_transformer_h_15_attn_attention_out_proj_weight, p_model_transformer_h_15_attn_attention_out_proj_bias)
    dropout_47 = torch.ops.aten.dropout.default(linear_93, 0.0, False)
    add_77 = torch.ops.aten.add.Tensor(dropout_47, add_75)
    layer_norm_31 = torch.ops.aten.layer_norm.default(add_77, [2560], p_model_transformer_h_15_ln_2_weight, p_model_transformer_h_15_ln_2_bias)
    linear_94 = torch.ops.aten.linear.default(layer_norm_31, p_model_transformer_h_15_mlp_c_fc_weight, p_model_transformer_h_15_mlp_c_fc_bias)
    mul_60 = torch.ops.aten.mul.Tensor(linear_94, 0.5)
    pow_16 = torch.ops.aten.pow.Tensor_Scalar(linear_94, 3.0)
    mul_61 = torch.ops.aten.mul.Tensor(pow_16, 0.044715)
    add_78 = torch.ops.aten.add.Tensor(linear_94, mul_61)
    mul_62 = torch.ops.aten.mul.Tensor(add_78, 0.7978845608028654)
    tanh_15 = torch.ops.aten.tanh.default(mul_62)
    add_79 = torch.ops.aten.add.Tensor(tanh_15, 1.0)
    mul_63 = torch.ops.aten.mul.Tensor(mul_60, add_79)
    linear_95 = torch.ops.aten.linear.default(mul_63, p_model_transformer_h_15_mlp_c_proj_weight, p_model_transformer_h_15_mlp_c_proj_bias)
    dropout_48 = torch.ops.aten.dropout.default(linear_95, 0.0, False)
    add_80 = torch.ops.aten.add.Tensor(add_77, dropout_48)
    layer_norm_32 = torch.ops.aten.layer_norm.default(add_80, [2560], p_model_transformer_h_16_ln_1_weight, p_model_transformer_h_16_ln_1_bias)
    linear_96 = torch.ops.aten.linear.default(layer_norm_32, p_model_transformer_h_16_attn_attention_q_proj_weight)
    linear_97 = torch.ops.aten.linear.default(layer_norm_32, p_model_transformer_h_16_attn_attention_k_proj_weight)
    linear_98 = torch.ops.aten.linear.default(layer_norm_32, p_model_transformer_h_16_attn_attention_v_proj_weight)
    view_64 = torch.ops.aten.view.default(linear_96, [1, 2047, 20, 128])
    permute_64 = torch.ops.aten.permute.default(view_64, [0, 2, 1, 3])
    view_65 = torch.ops.aten.view.default(linear_97, [1, 2047, 20, 128])
    permute_65 = torch.ops.aten.permute.default(view_65, [0, 2, 1, 3])
    view_66 = torch.ops.aten.view.default(linear_98, [1, 2047, 20, 128])
    permute_66 = torch.ops.aten.permute.default(view_66, [0, 2, 1, 3])
    to_48 = torch.ops.aten.to.dtype(permute_64, torch.float32)
    to_49 = torch.ops.aten.to.dtype(permute_65, torch.float32)
    transpose_16 = torch.ops.aten.transpose.int(to_49, -1, -2)
    matmul_32 = torch.ops.aten.matmul.default(to_48, transpose_16)
    slice_131 = torch.ops.aten.slice.Tensor(b_model_transformer_h_16_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_132 = torch.ops.aten.slice.Tensor(slice_131, 1, 0, 9223372036854775807)
    slice_133 = torch.ops.aten.slice.Tensor(slice_132, 2, 0, 2047)
    slice_134 = torch.ops.aten.slice.Tensor(slice_133, 3, 0, 2047)
    lift_fresh_copy_16 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_16_attn_attention_lifted_tensor_16)
    detach__16 = torch.ops.aten.detach_.default(lift_fresh_copy_16)
    where_16 = torch.ops.aten.where.self(slice_134, matmul_32, detach__16)
    slice_135 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_136 = torch.ops.aten.slice.Tensor(slice_135, 1, 0, 9223372036854775807)
    slice_137 = torch.ops.aten.slice.Tensor(slice_136, 2, 0, 9223372036854775807)
    slice_138 = torch.ops.aten.slice.Tensor(slice_137, 3, 0, 2047)
    add_81 = torch.ops.aten.add.Tensor(where_16, slice_138)
    softmax_16 = torch.ops.aten.softmax.int(add_81, -1)
    to_50 = torch.ops.aten.to.dtype(softmax_16, torch.float32)
    dropout_49 = torch.ops.aten.dropout.default(to_50, 0.0, False)
    matmul_33 = torch.ops.aten.matmul.default(dropout_49, permute_66)
    permute_67 = torch.ops.aten.permute.default(matmul_33, [0, 2, 1, 3])
    contiguous_16 = torch.ops.aten.contiguous.default(permute_67)
    view_67 = torch.ops.aten.view.default(contiguous_16, [1, 2047, 2560])
    linear_99 = torch.ops.aten.linear.default(view_67, p_model_transformer_h_16_attn_attention_out_proj_weight, p_model_transformer_h_16_attn_attention_out_proj_bias)
    dropout_50 = torch.ops.aten.dropout.default(linear_99, 0.0, False)
    add_82 = torch.ops.aten.add.Tensor(dropout_50, add_80)
    layer_norm_33 = torch.ops.aten.layer_norm.default(add_82, [2560], p_model_transformer_h_16_ln_2_weight, p_model_transformer_h_16_ln_2_bias)
    linear_100 = torch.ops.aten.linear.default(layer_norm_33, p_model_transformer_h_16_mlp_c_fc_weight, p_model_transformer_h_16_mlp_c_fc_bias)
    mul_64 = torch.ops.aten.mul.Tensor(linear_100, 0.5)
    pow_17 = torch.ops.aten.pow.Tensor_Scalar(linear_100, 3.0)
    mul_65 = torch.ops.aten.mul.Tensor(pow_17, 0.044715)
    add_83 = torch.ops.aten.add.Tensor(linear_100, mul_65)
    mul_66 = torch.ops.aten.mul.Tensor(add_83, 0.7978845608028654)
    tanh_16 = torch.ops.aten.tanh.default(mul_66)
    add_84 = torch.ops.aten.add.Tensor(tanh_16, 1.0)
    mul_67 = torch.ops.aten.mul.Tensor(mul_64, add_84)
    linear_101 = torch.ops.aten.linear.default(mul_67, p_model_transformer_h_16_mlp_c_proj_weight, p_model_transformer_h_16_mlp_c_proj_bias)
    dropout_51 = torch.ops.aten.dropout.default(linear_101, 0.0, False)
    add_85 = torch.ops.aten.add.Tensor(add_82, dropout_51)
    layer_norm_34 = torch.ops.aten.layer_norm.default(add_85, [2560], p_model_transformer_h_17_ln_1_weight, p_model_transformer_h_17_ln_1_bias)
    linear_102 = torch.ops.aten.linear.default(layer_norm_34, p_model_transformer_h_17_attn_attention_q_proj_weight)
    linear_103 = torch.ops.aten.linear.default(layer_norm_34, p_model_transformer_h_17_attn_attention_k_proj_weight)
    linear_104 = torch.ops.aten.linear.default(layer_norm_34, p_model_transformer_h_17_attn_attention_v_proj_weight)
    view_68 = torch.ops.aten.view.default(linear_102, [1, 2047, 20, 128])
    permute_68 = torch.ops.aten.permute.default(view_68, [0, 2, 1, 3])
    view_69 = torch.ops.aten.view.default(linear_103, [1, 2047, 20, 128])
    permute_69 = torch.ops.aten.permute.default(view_69, [0, 2, 1, 3])
    view_70 = torch.ops.aten.view.default(linear_104, [1, 2047, 20, 128])
    permute_70 = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3])
    to_51 = torch.ops.aten.to.dtype(permute_68, torch.float32)
    to_52 = torch.ops.aten.to.dtype(permute_69, torch.float32)
    transpose_17 = torch.ops.aten.transpose.int(to_52, -1, -2)
    matmul_34 = torch.ops.aten.matmul.default(to_51, transpose_17)
    slice_139 = torch.ops.aten.slice.Tensor(b_model_transformer_h_17_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_140 = torch.ops.aten.slice.Tensor(slice_139, 1, 0, 9223372036854775807)
    slice_141 = torch.ops.aten.slice.Tensor(slice_140, 2, 0, 2047)
    slice_142 = torch.ops.aten.slice.Tensor(slice_141, 3, 0, 2047)
    lift_fresh_copy_17 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_17_attn_attention_lifted_tensor_17)
    detach__17 = torch.ops.aten.detach_.default(lift_fresh_copy_17)
    where_17 = torch.ops.aten.where.self(slice_142, matmul_34, detach__17)
    slice_143 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_144 = torch.ops.aten.slice.Tensor(slice_143, 1, 0, 9223372036854775807)
    slice_145 = torch.ops.aten.slice.Tensor(slice_144, 2, 0, 9223372036854775807)
    slice_146 = torch.ops.aten.slice.Tensor(slice_145, 3, 0, 2047)
    add_86 = torch.ops.aten.add.Tensor(where_17, slice_146)
    softmax_17 = torch.ops.aten.softmax.int(add_86, -1)
    to_53 = torch.ops.aten.to.dtype(softmax_17, torch.float32)
    dropout_52 = torch.ops.aten.dropout.default(to_53, 0.0, False)
    matmul_35 = torch.ops.aten.matmul.default(dropout_52, permute_70)
    permute_71 = torch.ops.aten.permute.default(matmul_35, [0, 2, 1, 3])
    contiguous_17 = torch.ops.aten.contiguous.default(permute_71)
    view_71 = torch.ops.aten.view.default(contiguous_17, [1, 2047, 2560])
    linear_105 = torch.ops.aten.linear.default(view_71, p_model_transformer_h_17_attn_attention_out_proj_weight, p_model_transformer_h_17_attn_attention_out_proj_bias)
    dropout_53 = torch.ops.aten.dropout.default(linear_105, 0.0, False)
    add_87 = torch.ops.aten.add.Tensor(dropout_53, add_85)
    layer_norm_35 = torch.ops.aten.layer_norm.default(add_87, [2560], p_model_transformer_h_17_ln_2_weight, p_model_transformer_h_17_ln_2_bias)
    linear_106 = torch.ops.aten.linear.default(layer_norm_35, p_model_transformer_h_17_mlp_c_fc_weight, p_model_transformer_h_17_mlp_c_fc_bias)
    mul_68 = torch.ops.aten.mul.Tensor(linear_106, 0.5)
    pow_18 = torch.ops.aten.pow.Tensor_Scalar(linear_106, 3.0)
    mul_69 = torch.ops.aten.mul.Tensor(pow_18, 0.044715)
    add_88 = torch.ops.aten.add.Tensor(linear_106, mul_69)
    mul_70 = torch.ops.aten.mul.Tensor(add_88, 0.7978845608028654)
    tanh_17 = torch.ops.aten.tanh.default(mul_70)
    add_89 = torch.ops.aten.add.Tensor(tanh_17, 1.0)
    mul_71 = torch.ops.aten.mul.Tensor(mul_68, add_89)
    linear_107 = torch.ops.aten.linear.default(mul_71, p_model_transformer_h_17_mlp_c_proj_weight, p_model_transformer_h_17_mlp_c_proj_bias)
    dropout_54 = torch.ops.aten.dropout.default(linear_107, 0.0, False)
    add_90 = torch.ops.aten.add.Tensor(add_87, dropout_54)
    layer_norm_36 = torch.ops.aten.layer_norm.default(add_90, [2560], p_model_transformer_h_18_ln_1_weight, p_model_transformer_h_18_ln_1_bias)
    linear_108 = torch.ops.aten.linear.default(layer_norm_36, p_model_transformer_h_18_attn_attention_q_proj_weight)
    linear_109 = torch.ops.aten.linear.default(layer_norm_36, p_model_transformer_h_18_attn_attention_k_proj_weight)
    linear_110 = torch.ops.aten.linear.default(layer_norm_36, p_model_transformer_h_18_attn_attention_v_proj_weight)
    view_72 = torch.ops.aten.view.default(linear_108, [1, 2047, 20, 128])
    permute_72 = torch.ops.aten.permute.default(view_72, [0, 2, 1, 3])
    view_73 = torch.ops.aten.view.default(linear_109, [1, 2047, 20, 128])
    permute_73 = torch.ops.aten.permute.default(view_73, [0, 2, 1, 3])
    view_74 = torch.ops.aten.view.default(linear_110, [1, 2047, 20, 128])
    permute_74 = torch.ops.aten.permute.default(view_74, [0, 2, 1, 3])
    to_54 = torch.ops.aten.to.dtype(permute_72, torch.float32)
    to_55 = torch.ops.aten.to.dtype(permute_73, torch.float32)
    transpose_18 = torch.ops.aten.transpose.int(to_55, -1, -2)
    matmul_36 = torch.ops.aten.matmul.default(to_54, transpose_18)
    slice_147 = torch.ops.aten.slice.Tensor(b_model_transformer_h_18_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_148 = torch.ops.aten.slice.Tensor(slice_147, 1, 0, 9223372036854775807)
    slice_149 = torch.ops.aten.slice.Tensor(slice_148, 2, 0, 2047)
    slice_150 = torch.ops.aten.slice.Tensor(slice_149, 3, 0, 2047)
    lift_fresh_copy_18 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_18_attn_attention_lifted_tensor_18)
    detach__18 = torch.ops.aten.detach_.default(lift_fresh_copy_18)
    where_18 = torch.ops.aten.where.self(slice_150, matmul_36, detach__18)
    slice_151 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_152 = torch.ops.aten.slice.Tensor(slice_151, 1, 0, 9223372036854775807)
    slice_153 = torch.ops.aten.slice.Tensor(slice_152, 2, 0, 9223372036854775807)
    slice_154 = torch.ops.aten.slice.Tensor(slice_153, 3, 0, 2047)
    add_91 = torch.ops.aten.add.Tensor(where_18, slice_154)
    softmax_18 = torch.ops.aten.softmax.int(add_91, -1)
    to_56 = torch.ops.aten.to.dtype(softmax_18, torch.float32)
    dropout_55 = torch.ops.aten.dropout.default(to_56, 0.0, False)
    matmul_37 = torch.ops.aten.matmul.default(dropout_55, permute_74)
    permute_75 = torch.ops.aten.permute.default(matmul_37, [0, 2, 1, 3])
    contiguous_18 = torch.ops.aten.contiguous.default(permute_75)
    view_75 = torch.ops.aten.view.default(contiguous_18, [1, 2047, 2560])
    linear_111 = torch.ops.aten.linear.default(view_75, p_model_transformer_h_18_attn_attention_out_proj_weight, p_model_transformer_h_18_attn_attention_out_proj_bias)
    dropout_56 = torch.ops.aten.dropout.default(linear_111, 0.0, False)
    add_92 = torch.ops.aten.add.Tensor(dropout_56, add_90)
    layer_norm_37 = torch.ops.aten.layer_norm.default(add_92, [2560], p_model_transformer_h_18_ln_2_weight, p_model_transformer_h_18_ln_2_bias)
    linear_112 = torch.ops.aten.linear.default(layer_norm_37, p_model_transformer_h_18_mlp_c_fc_weight, p_model_transformer_h_18_mlp_c_fc_bias)
    mul_72 = torch.ops.aten.mul.Tensor(linear_112, 0.5)
    pow_19 = torch.ops.aten.pow.Tensor_Scalar(linear_112, 3.0)
    mul_73 = torch.ops.aten.mul.Tensor(pow_19, 0.044715)
    add_93 = torch.ops.aten.add.Tensor(linear_112, mul_73)
    mul_74 = torch.ops.aten.mul.Tensor(add_93, 0.7978845608028654)
    tanh_18 = torch.ops.aten.tanh.default(mul_74)
    add_94 = torch.ops.aten.add.Tensor(tanh_18, 1.0)
    mul_75 = torch.ops.aten.mul.Tensor(mul_72, add_94)
    linear_113 = torch.ops.aten.linear.default(mul_75, p_model_transformer_h_18_mlp_c_proj_weight, p_model_transformer_h_18_mlp_c_proj_bias)
    dropout_57 = torch.ops.aten.dropout.default(linear_113, 0.0, False)
    add_95 = torch.ops.aten.add.Tensor(add_92, dropout_57)
    layer_norm_38 = torch.ops.aten.layer_norm.default(add_95, [2560], p_model_transformer_h_19_ln_1_weight, p_model_transformer_h_19_ln_1_bias)
    linear_114 = torch.ops.aten.linear.default(layer_norm_38, p_model_transformer_h_19_attn_attention_q_proj_weight)
    linear_115 = torch.ops.aten.linear.default(layer_norm_38, p_model_transformer_h_19_attn_attention_k_proj_weight)
    linear_116 = torch.ops.aten.linear.default(layer_norm_38, p_model_transformer_h_19_attn_attention_v_proj_weight)
    view_76 = torch.ops.aten.view.default(linear_114, [1, 2047, 20, 128])
    permute_76 = torch.ops.aten.permute.default(view_76, [0, 2, 1, 3])
    view_77 = torch.ops.aten.view.default(linear_115, [1, 2047, 20, 128])
    permute_77 = torch.ops.aten.permute.default(view_77, [0, 2, 1, 3])
    view_78 = torch.ops.aten.view.default(linear_116, [1, 2047, 20, 128])
    permute_78 = torch.ops.aten.permute.default(view_78, [0, 2, 1, 3])
    to_57 = torch.ops.aten.to.dtype(permute_76, torch.float32)
    to_58 = torch.ops.aten.to.dtype(permute_77, torch.float32)
    transpose_19 = torch.ops.aten.transpose.int(to_58, -1, -2)
    matmul_38 = torch.ops.aten.matmul.default(to_57, transpose_19)
    slice_155 = torch.ops.aten.slice.Tensor(b_model_transformer_h_19_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_156 = torch.ops.aten.slice.Tensor(slice_155, 1, 0, 9223372036854775807)
    slice_157 = torch.ops.aten.slice.Tensor(slice_156, 2, 0, 2047)
    slice_158 = torch.ops.aten.slice.Tensor(slice_157, 3, 0, 2047)
    lift_fresh_copy_19 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_19_attn_attention_lifted_tensor_19)
    detach__19 = torch.ops.aten.detach_.default(lift_fresh_copy_19)
    where_19 = torch.ops.aten.where.self(slice_158, matmul_38, detach__19)
    slice_159 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_160 = torch.ops.aten.slice.Tensor(slice_159, 1, 0, 9223372036854775807)
    slice_161 = torch.ops.aten.slice.Tensor(slice_160, 2, 0, 9223372036854775807)
    slice_162 = torch.ops.aten.slice.Tensor(slice_161, 3, 0, 2047)
    add_96 = torch.ops.aten.add.Tensor(where_19, slice_162)
    softmax_19 = torch.ops.aten.softmax.int(add_96, -1)
    to_59 = torch.ops.aten.to.dtype(softmax_19, torch.float32)
    dropout_58 = torch.ops.aten.dropout.default(to_59, 0.0, False)
    matmul_39 = torch.ops.aten.matmul.default(dropout_58, permute_78)
    permute_79 = torch.ops.aten.permute.default(matmul_39, [0, 2, 1, 3])
    contiguous_19 = torch.ops.aten.contiguous.default(permute_79)
    view_79 = torch.ops.aten.view.default(contiguous_19, [1, 2047, 2560])
    linear_117 = torch.ops.aten.linear.default(view_79, p_model_transformer_h_19_attn_attention_out_proj_weight, p_model_transformer_h_19_attn_attention_out_proj_bias)
    dropout_59 = torch.ops.aten.dropout.default(linear_117, 0.0, False)
    add_97 = torch.ops.aten.add.Tensor(dropout_59, add_95)
    layer_norm_39 = torch.ops.aten.layer_norm.default(add_97, [2560], p_model_transformer_h_19_ln_2_weight, p_model_transformer_h_19_ln_2_bias)
    linear_118 = torch.ops.aten.linear.default(layer_norm_39, p_model_transformer_h_19_mlp_c_fc_weight, p_model_transformer_h_19_mlp_c_fc_bias)
    mul_76 = torch.ops.aten.mul.Tensor(linear_118, 0.5)
    pow_20 = torch.ops.aten.pow.Tensor_Scalar(linear_118, 3.0)
    mul_77 = torch.ops.aten.mul.Tensor(pow_20, 0.044715)
    add_98 = torch.ops.aten.add.Tensor(linear_118, mul_77)
    mul_78 = torch.ops.aten.mul.Tensor(add_98, 0.7978845608028654)
    tanh_19 = torch.ops.aten.tanh.default(mul_78)
    add_99 = torch.ops.aten.add.Tensor(tanh_19, 1.0)
    mul_79 = torch.ops.aten.mul.Tensor(mul_76, add_99)
    linear_119 = torch.ops.aten.linear.default(mul_79, p_model_transformer_h_19_mlp_c_proj_weight, p_model_transformer_h_19_mlp_c_proj_bias)
    dropout_60 = torch.ops.aten.dropout.default(linear_119, 0.0, False)
    add_100 = torch.ops.aten.add.Tensor(add_97, dropout_60)
    layer_norm_40 = torch.ops.aten.layer_norm.default(add_100, [2560], p_model_transformer_h_20_ln_1_weight, p_model_transformer_h_20_ln_1_bias)
    linear_120 = torch.ops.aten.linear.default(layer_norm_40, p_model_transformer_h_20_attn_attention_q_proj_weight)
    linear_121 = torch.ops.aten.linear.default(layer_norm_40, p_model_transformer_h_20_attn_attention_k_proj_weight)
    linear_122 = torch.ops.aten.linear.default(layer_norm_40, p_model_transformer_h_20_attn_attention_v_proj_weight)
    view_80 = torch.ops.aten.view.default(linear_120, [1, 2047, 20, 128])
    permute_80 = torch.ops.aten.permute.default(view_80, [0, 2, 1, 3])
    view_81 = torch.ops.aten.view.default(linear_121, [1, 2047, 20, 128])
    permute_81 = torch.ops.aten.permute.default(view_81, [0, 2, 1, 3])
    view_82 = torch.ops.aten.view.default(linear_122, [1, 2047, 20, 128])
    permute_82 = torch.ops.aten.permute.default(view_82, [0, 2, 1, 3])
    to_60 = torch.ops.aten.to.dtype(permute_80, torch.float32)
    to_61 = torch.ops.aten.to.dtype(permute_81, torch.float32)
    transpose_20 = torch.ops.aten.transpose.int(to_61, -1, -2)
    matmul_40 = torch.ops.aten.matmul.default(to_60, transpose_20)
    slice_163 = torch.ops.aten.slice.Tensor(b_model_transformer_h_20_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_164 = torch.ops.aten.slice.Tensor(slice_163, 1, 0, 9223372036854775807)
    slice_165 = torch.ops.aten.slice.Tensor(slice_164, 2, 0, 2047)
    slice_166 = torch.ops.aten.slice.Tensor(slice_165, 3, 0, 2047)
    lift_fresh_copy_20 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_20_attn_attention_lifted_tensor_20)
    detach__20 = torch.ops.aten.detach_.default(lift_fresh_copy_20)
    where_20 = torch.ops.aten.where.self(slice_166, matmul_40, detach__20)
    slice_167 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_168 = torch.ops.aten.slice.Tensor(slice_167, 1, 0, 9223372036854775807)
    slice_169 = torch.ops.aten.slice.Tensor(slice_168, 2, 0, 9223372036854775807)
    slice_170 = torch.ops.aten.slice.Tensor(slice_169, 3, 0, 2047)
    add_101 = torch.ops.aten.add.Tensor(where_20, slice_170)
    softmax_20 = torch.ops.aten.softmax.int(add_101, -1)
    to_62 = torch.ops.aten.to.dtype(softmax_20, torch.float32)
    dropout_61 = torch.ops.aten.dropout.default(to_62, 0.0, False)
    matmul_41 = torch.ops.aten.matmul.default(dropout_61, permute_82)
    permute_83 = torch.ops.aten.permute.default(matmul_41, [0, 2, 1, 3])
    contiguous_20 = torch.ops.aten.contiguous.default(permute_83)
    view_83 = torch.ops.aten.view.default(contiguous_20, [1, 2047, 2560])
    linear_123 = torch.ops.aten.linear.default(view_83, p_model_transformer_h_20_attn_attention_out_proj_weight, p_model_transformer_h_20_attn_attention_out_proj_bias)
    dropout_62 = torch.ops.aten.dropout.default(linear_123, 0.0, False)
    add_102 = torch.ops.aten.add.Tensor(dropout_62, add_100)
    layer_norm_41 = torch.ops.aten.layer_norm.default(add_102, [2560], p_model_transformer_h_20_ln_2_weight, p_model_transformer_h_20_ln_2_bias)
    linear_124 = torch.ops.aten.linear.default(layer_norm_41, p_model_transformer_h_20_mlp_c_fc_weight, p_model_transformer_h_20_mlp_c_fc_bias)
    mul_80 = torch.ops.aten.mul.Tensor(linear_124, 0.5)
    pow_21 = torch.ops.aten.pow.Tensor_Scalar(linear_124, 3.0)
    mul_81 = torch.ops.aten.mul.Tensor(pow_21, 0.044715)
    add_103 = torch.ops.aten.add.Tensor(linear_124, mul_81)
    mul_82 = torch.ops.aten.mul.Tensor(add_103, 0.7978845608028654)
    tanh_20 = torch.ops.aten.tanh.default(mul_82)
    add_104 = torch.ops.aten.add.Tensor(tanh_20, 1.0)
    mul_83 = torch.ops.aten.mul.Tensor(mul_80, add_104)
    linear_125 = torch.ops.aten.linear.default(mul_83, p_model_transformer_h_20_mlp_c_proj_weight, p_model_transformer_h_20_mlp_c_proj_bias)
    dropout_63 = torch.ops.aten.dropout.default(linear_125, 0.0, False)
    add_105 = torch.ops.aten.add.Tensor(add_102, dropout_63)
    layer_norm_42 = torch.ops.aten.layer_norm.default(add_105, [2560], p_model_transformer_h_21_ln_1_weight, p_model_transformer_h_21_ln_1_bias)
    linear_126 = torch.ops.aten.linear.default(layer_norm_42, p_model_transformer_h_21_attn_attention_q_proj_weight)
    linear_127 = torch.ops.aten.linear.default(layer_norm_42, p_model_transformer_h_21_attn_attention_k_proj_weight)
    linear_128 = torch.ops.aten.linear.default(layer_norm_42, p_model_transformer_h_21_attn_attention_v_proj_weight)
    view_84 = torch.ops.aten.view.default(linear_126, [1, 2047, 20, 128])
    permute_84 = torch.ops.aten.permute.default(view_84, [0, 2, 1, 3])
    view_85 = torch.ops.aten.view.default(linear_127, [1, 2047, 20, 128])
    permute_85 = torch.ops.aten.permute.default(view_85, [0, 2, 1, 3])
    view_86 = torch.ops.aten.view.default(linear_128, [1, 2047, 20, 128])
    permute_86 = torch.ops.aten.permute.default(view_86, [0, 2, 1, 3])
    to_63 = torch.ops.aten.to.dtype(permute_84, torch.float32)
    to_64 = torch.ops.aten.to.dtype(permute_85, torch.float32)
    transpose_21 = torch.ops.aten.transpose.int(to_64, -1, -2)
    matmul_42 = torch.ops.aten.matmul.default(to_63, transpose_21)
    slice_171 = torch.ops.aten.slice.Tensor(b_model_transformer_h_21_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_172 = torch.ops.aten.slice.Tensor(slice_171, 1, 0, 9223372036854775807)
    slice_173 = torch.ops.aten.slice.Tensor(slice_172, 2, 0, 2047)
    slice_174 = torch.ops.aten.slice.Tensor(slice_173, 3, 0, 2047)
    lift_fresh_copy_21 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_21_attn_attention_lifted_tensor_21)
    detach__21 = torch.ops.aten.detach_.default(lift_fresh_copy_21)
    where_21 = torch.ops.aten.where.self(slice_174, matmul_42, detach__21)
    slice_175 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_176 = torch.ops.aten.slice.Tensor(slice_175, 1, 0, 9223372036854775807)
    slice_177 = torch.ops.aten.slice.Tensor(slice_176, 2, 0, 9223372036854775807)
    slice_178 = torch.ops.aten.slice.Tensor(slice_177, 3, 0, 2047)
    add_106 = torch.ops.aten.add.Tensor(where_21, slice_178)
    softmax_21 = torch.ops.aten.softmax.int(add_106, -1)
    to_65 = torch.ops.aten.to.dtype(softmax_21, torch.float32)
    dropout_64 = torch.ops.aten.dropout.default(to_65, 0.0, False)
    matmul_43 = torch.ops.aten.matmul.default(dropout_64, permute_86)
    permute_87 = torch.ops.aten.permute.default(matmul_43, [0, 2, 1, 3])
    contiguous_21 = torch.ops.aten.contiguous.default(permute_87)
    view_87 = torch.ops.aten.view.default(contiguous_21, [1, 2047, 2560])
    linear_129 = torch.ops.aten.linear.default(view_87, p_model_transformer_h_21_attn_attention_out_proj_weight, p_model_transformer_h_21_attn_attention_out_proj_bias)
    dropout_65 = torch.ops.aten.dropout.default(linear_129, 0.0, False)
    add_107 = torch.ops.aten.add.Tensor(dropout_65, add_105)
    layer_norm_43 = torch.ops.aten.layer_norm.default(add_107, [2560], p_model_transformer_h_21_ln_2_weight, p_model_transformer_h_21_ln_2_bias)
    linear_130 = torch.ops.aten.linear.default(layer_norm_43, p_model_transformer_h_21_mlp_c_fc_weight, p_model_transformer_h_21_mlp_c_fc_bias)
    mul_84 = torch.ops.aten.mul.Tensor(linear_130, 0.5)
    pow_22 = torch.ops.aten.pow.Tensor_Scalar(linear_130, 3.0)
    mul_85 = torch.ops.aten.mul.Tensor(pow_22, 0.044715)
    add_108 = torch.ops.aten.add.Tensor(linear_130, mul_85)
    mul_86 = torch.ops.aten.mul.Tensor(add_108, 0.7978845608028654)
    tanh_21 = torch.ops.aten.tanh.default(mul_86)
    add_109 = torch.ops.aten.add.Tensor(tanh_21, 1.0)
    mul_87 = torch.ops.aten.mul.Tensor(mul_84, add_109)
    linear_131 = torch.ops.aten.linear.default(mul_87, p_model_transformer_h_21_mlp_c_proj_weight, p_model_transformer_h_21_mlp_c_proj_bias)
    dropout_66 = torch.ops.aten.dropout.default(linear_131, 0.0, False)
    add_110 = torch.ops.aten.add.Tensor(add_107, dropout_66)
    layer_norm_44 = torch.ops.aten.layer_norm.default(add_110, [2560], p_model_transformer_h_22_ln_1_weight, p_model_transformer_h_22_ln_1_bias)
    linear_132 = torch.ops.aten.linear.default(layer_norm_44, p_model_transformer_h_22_attn_attention_q_proj_weight)
    linear_133 = torch.ops.aten.linear.default(layer_norm_44, p_model_transformer_h_22_attn_attention_k_proj_weight)
    linear_134 = torch.ops.aten.linear.default(layer_norm_44, p_model_transformer_h_22_attn_attention_v_proj_weight)
    view_88 = torch.ops.aten.view.default(linear_132, [1, 2047, 20, 128])
    permute_88 = torch.ops.aten.permute.default(view_88, [0, 2, 1, 3])
    view_89 = torch.ops.aten.view.default(linear_133, [1, 2047, 20, 128])
    permute_89 = torch.ops.aten.permute.default(view_89, [0, 2, 1, 3])
    view_90 = torch.ops.aten.view.default(linear_134, [1, 2047, 20, 128])
    permute_90 = torch.ops.aten.permute.default(view_90, [0, 2, 1, 3])
    to_66 = torch.ops.aten.to.dtype(permute_88, torch.float32)
    to_67 = torch.ops.aten.to.dtype(permute_89, torch.float32)
    transpose_22 = torch.ops.aten.transpose.int(to_67, -1, -2)
    matmul_44 = torch.ops.aten.matmul.default(to_66, transpose_22)
    slice_179 = torch.ops.aten.slice.Tensor(b_model_transformer_h_22_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_180 = torch.ops.aten.slice.Tensor(slice_179, 1, 0, 9223372036854775807)
    slice_181 = torch.ops.aten.slice.Tensor(slice_180, 2, 0, 2047)
    slice_182 = torch.ops.aten.slice.Tensor(slice_181, 3, 0, 2047)
    lift_fresh_copy_22 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_22_attn_attention_lifted_tensor_22)
    detach__22 = torch.ops.aten.detach_.default(lift_fresh_copy_22)
    where_22 = torch.ops.aten.where.self(slice_182, matmul_44, detach__22)
    slice_183 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_184 = torch.ops.aten.slice.Tensor(slice_183, 1, 0, 9223372036854775807)
    slice_185 = torch.ops.aten.slice.Tensor(slice_184, 2, 0, 9223372036854775807)
    slice_186 = torch.ops.aten.slice.Tensor(slice_185, 3, 0, 2047)
    add_111 = torch.ops.aten.add.Tensor(where_22, slice_186)
    softmax_22 = torch.ops.aten.softmax.int(add_111, -1)
    to_68 = torch.ops.aten.to.dtype(softmax_22, torch.float32)
    dropout_67 = torch.ops.aten.dropout.default(to_68, 0.0, False)
    matmul_45 = torch.ops.aten.matmul.default(dropout_67, permute_90)
    permute_91 = torch.ops.aten.permute.default(matmul_45, [0, 2, 1, 3])
    contiguous_22 = torch.ops.aten.contiguous.default(permute_91)
    view_91 = torch.ops.aten.view.default(contiguous_22, [1, 2047, 2560])
    linear_135 = torch.ops.aten.linear.default(view_91, p_model_transformer_h_22_attn_attention_out_proj_weight, p_model_transformer_h_22_attn_attention_out_proj_bias)
    dropout_68 = torch.ops.aten.dropout.default(linear_135, 0.0, False)
    add_112 = torch.ops.aten.add.Tensor(dropout_68, add_110)
    layer_norm_45 = torch.ops.aten.layer_norm.default(add_112, [2560], p_model_transformer_h_22_ln_2_weight, p_model_transformer_h_22_ln_2_bias)
    linear_136 = torch.ops.aten.linear.default(layer_norm_45, p_model_transformer_h_22_mlp_c_fc_weight, p_model_transformer_h_22_mlp_c_fc_bias)
    mul_88 = torch.ops.aten.mul.Tensor(linear_136, 0.5)
    pow_23 = torch.ops.aten.pow.Tensor_Scalar(linear_136, 3.0)
    mul_89 = torch.ops.aten.mul.Tensor(pow_23, 0.044715)
    add_113 = torch.ops.aten.add.Tensor(linear_136, mul_89)
    mul_90 = torch.ops.aten.mul.Tensor(add_113, 0.7978845608028654)
    tanh_22 = torch.ops.aten.tanh.default(mul_90)
    add_114 = torch.ops.aten.add.Tensor(tanh_22, 1.0)
    mul_91 = torch.ops.aten.mul.Tensor(mul_88, add_114)
    linear_137 = torch.ops.aten.linear.default(mul_91, p_model_transformer_h_22_mlp_c_proj_weight, p_model_transformer_h_22_mlp_c_proj_bias)
    dropout_69 = torch.ops.aten.dropout.default(linear_137, 0.0, False)
    add_115 = torch.ops.aten.add.Tensor(add_112, dropout_69)
    layer_norm_46 = torch.ops.aten.layer_norm.default(add_115, [2560], p_model_transformer_h_23_ln_1_weight, p_model_transformer_h_23_ln_1_bias)
    linear_138 = torch.ops.aten.linear.default(layer_norm_46, p_model_transformer_h_23_attn_attention_q_proj_weight)
    linear_139 = torch.ops.aten.linear.default(layer_norm_46, p_model_transformer_h_23_attn_attention_k_proj_weight)
    linear_140 = torch.ops.aten.linear.default(layer_norm_46, p_model_transformer_h_23_attn_attention_v_proj_weight)
    view_92 = torch.ops.aten.view.default(linear_138, [1, 2047, 20, 128])
    permute_92 = torch.ops.aten.permute.default(view_92, [0, 2, 1, 3])
    view_93 = torch.ops.aten.view.default(linear_139, [1, 2047, 20, 128])
    permute_93 = torch.ops.aten.permute.default(view_93, [0, 2, 1, 3])
    view_94 = torch.ops.aten.view.default(linear_140, [1, 2047, 20, 128])
    permute_94 = torch.ops.aten.permute.default(view_94, [0, 2, 1, 3])
    to_69 = torch.ops.aten.to.dtype(permute_92, torch.float32)
    to_70 = torch.ops.aten.to.dtype(permute_93, torch.float32)
    transpose_23 = torch.ops.aten.transpose.int(to_70, -1, -2)
    matmul_46 = torch.ops.aten.matmul.default(to_69, transpose_23)
    slice_187 = torch.ops.aten.slice.Tensor(b_model_transformer_h_23_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_188 = torch.ops.aten.slice.Tensor(slice_187, 1, 0, 9223372036854775807)
    slice_189 = torch.ops.aten.slice.Tensor(slice_188, 2, 0, 2047)
    slice_190 = torch.ops.aten.slice.Tensor(slice_189, 3, 0, 2047)
    lift_fresh_copy_23 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_23_attn_attention_lifted_tensor_23)
    detach__23 = torch.ops.aten.detach_.default(lift_fresh_copy_23)
    where_23 = torch.ops.aten.where.self(slice_190, matmul_46, detach__23)
    slice_191 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_192 = torch.ops.aten.slice.Tensor(slice_191, 1, 0, 9223372036854775807)
    slice_193 = torch.ops.aten.slice.Tensor(slice_192, 2, 0, 9223372036854775807)
    slice_194 = torch.ops.aten.slice.Tensor(slice_193, 3, 0, 2047)
    add_116 = torch.ops.aten.add.Tensor(where_23, slice_194)
    softmax_23 = torch.ops.aten.softmax.int(add_116, -1)
    to_71 = torch.ops.aten.to.dtype(softmax_23, torch.float32)
    dropout_70 = torch.ops.aten.dropout.default(to_71, 0.0, False)
    matmul_47 = torch.ops.aten.matmul.default(dropout_70, permute_94)
    permute_95 = torch.ops.aten.permute.default(matmul_47, [0, 2, 1, 3])
    contiguous_23 = torch.ops.aten.contiguous.default(permute_95)
    view_95 = torch.ops.aten.view.default(contiguous_23, [1, 2047, 2560])
    linear_141 = torch.ops.aten.linear.default(view_95, p_model_transformer_h_23_attn_attention_out_proj_weight, p_model_transformer_h_23_attn_attention_out_proj_bias)
    dropout_71 = torch.ops.aten.dropout.default(linear_141, 0.0, False)
    add_117 = torch.ops.aten.add.Tensor(dropout_71, add_115)
    layer_norm_47 = torch.ops.aten.layer_norm.default(add_117, [2560], p_model_transformer_h_23_ln_2_weight, p_model_transformer_h_23_ln_2_bias)
    linear_142 = torch.ops.aten.linear.default(layer_norm_47, p_model_transformer_h_23_mlp_c_fc_weight, p_model_transformer_h_23_mlp_c_fc_bias)
    mul_92 = torch.ops.aten.mul.Tensor(linear_142, 0.5)
    pow_24 = torch.ops.aten.pow.Tensor_Scalar(linear_142, 3.0)
    mul_93 = torch.ops.aten.mul.Tensor(pow_24, 0.044715)
    add_118 = torch.ops.aten.add.Tensor(linear_142, mul_93)
    mul_94 = torch.ops.aten.mul.Tensor(add_118, 0.7978845608028654)
    tanh_23 = torch.ops.aten.tanh.default(mul_94)
    add_119 = torch.ops.aten.add.Tensor(tanh_23, 1.0)
    mul_95 = torch.ops.aten.mul.Tensor(mul_92, add_119)
    linear_143 = torch.ops.aten.linear.default(mul_95, p_model_transformer_h_23_mlp_c_proj_weight, p_model_transformer_h_23_mlp_c_proj_bias)
    dropout_72 = torch.ops.aten.dropout.default(linear_143, 0.0, False)
    add_120 = torch.ops.aten.add.Tensor(add_117, dropout_72)
    layer_norm_48 = torch.ops.aten.layer_norm.default(add_120, [2560], p_model_transformer_h_24_ln_1_weight, p_model_transformer_h_24_ln_1_bias)
    linear_144 = torch.ops.aten.linear.default(layer_norm_48, p_model_transformer_h_24_attn_attention_q_proj_weight)
    linear_145 = torch.ops.aten.linear.default(layer_norm_48, p_model_transformer_h_24_attn_attention_k_proj_weight)
    linear_146 = torch.ops.aten.linear.default(layer_norm_48, p_model_transformer_h_24_attn_attention_v_proj_weight)
    view_96 = torch.ops.aten.view.default(linear_144, [1, 2047, 20, 128])
    permute_96 = torch.ops.aten.permute.default(view_96, [0, 2, 1, 3])
    view_97 = torch.ops.aten.view.default(linear_145, [1, 2047, 20, 128])
    permute_97 = torch.ops.aten.permute.default(view_97, [0, 2, 1, 3])
    view_98 = torch.ops.aten.view.default(linear_146, [1, 2047, 20, 128])
    permute_98 = torch.ops.aten.permute.default(view_98, [0, 2, 1, 3])
    to_72 = torch.ops.aten.to.dtype(permute_96, torch.float32)
    to_73 = torch.ops.aten.to.dtype(permute_97, torch.float32)
    transpose_24 = torch.ops.aten.transpose.int(to_73, -1, -2)
    matmul_48 = torch.ops.aten.matmul.default(to_72, transpose_24)
    slice_195 = torch.ops.aten.slice.Tensor(b_model_transformer_h_24_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_196 = torch.ops.aten.slice.Tensor(slice_195, 1, 0, 9223372036854775807)
    slice_197 = torch.ops.aten.slice.Tensor(slice_196, 2, 0, 2047)
    slice_198 = torch.ops.aten.slice.Tensor(slice_197, 3, 0, 2047)
    lift_fresh_copy_24 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_24_attn_attention_lifted_tensor_24)
    detach__24 = torch.ops.aten.detach_.default(lift_fresh_copy_24)
    where_24 = torch.ops.aten.where.self(slice_198, matmul_48, detach__24)
    slice_199 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_200 = torch.ops.aten.slice.Tensor(slice_199, 1, 0, 9223372036854775807)
    slice_201 = torch.ops.aten.slice.Tensor(slice_200, 2, 0, 9223372036854775807)
    slice_202 = torch.ops.aten.slice.Tensor(slice_201, 3, 0, 2047)
    add_121 = torch.ops.aten.add.Tensor(where_24, slice_202)
    softmax_24 = torch.ops.aten.softmax.int(add_121, -1)
    to_74 = torch.ops.aten.to.dtype(softmax_24, torch.float32)
    dropout_73 = torch.ops.aten.dropout.default(to_74, 0.0, False)
    matmul_49 = torch.ops.aten.matmul.default(dropout_73, permute_98)
    permute_99 = torch.ops.aten.permute.default(matmul_49, [0, 2, 1, 3])
    contiguous_24 = torch.ops.aten.contiguous.default(permute_99)
    view_99 = torch.ops.aten.view.default(contiguous_24, [1, 2047, 2560])
    linear_147 = torch.ops.aten.linear.default(view_99, p_model_transformer_h_24_attn_attention_out_proj_weight, p_model_transformer_h_24_attn_attention_out_proj_bias)
    dropout_74 = torch.ops.aten.dropout.default(linear_147, 0.0, False)
    add_122 = torch.ops.aten.add.Tensor(dropout_74, add_120)
    layer_norm_49 = torch.ops.aten.layer_norm.default(add_122, [2560], p_model_transformer_h_24_ln_2_weight, p_model_transformer_h_24_ln_2_bias)
    linear_148 = torch.ops.aten.linear.default(layer_norm_49, p_model_transformer_h_24_mlp_c_fc_weight, p_model_transformer_h_24_mlp_c_fc_bias)
    mul_96 = torch.ops.aten.mul.Tensor(linear_148, 0.5)
    pow_25 = torch.ops.aten.pow.Tensor_Scalar(linear_148, 3.0)
    mul_97 = torch.ops.aten.mul.Tensor(pow_25, 0.044715)
    add_123 = torch.ops.aten.add.Tensor(linear_148, mul_97)
    mul_98 = torch.ops.aten.mul.Tensor(add_123, 0.7978845608028654)
    tanh_24 = torch.ops.aten.tanh.default(mul_98)
    add_124 = torch.ops.aten.add.Tensor(tanh_24, 1.0)
    mul_99 = torch.ops.aten.mul.Tensor(mul_96, add_124)
    linear_149 = torch.ops.aten.linear.default(mul_99, p_model_transformer_h_24_mlp_c_proj_weight, p_model_transformer_h_24_mlp_c_proj_bias)
    dropout_75 = torch.ops.aten.dropout.default(linear_149, 0.0, False)
    add_125 = torch.ops.aten.add.Tensor(add_122, dropout_75)
    layer_norm_50 = torch.ops.aten.layer_norm.default(add_125, [2560], p_model_transformer_h_25_ln_1_weight, p_model_transformer_h_25_ln_1_bias)
    linear_150 = torch.ops.aten.linear.default(layer_norm_50, p_model_transformer_h_25_attn_attention_q_proj_weight)
    linear_151 = torch.ops.aten.linear.default(layer_norm_50, p_model_transformer_h_25_attn_attention_k_proj_weight)
    linear_152 = torch.ops.aten.linear.default(layer_norm_50, p_model_transformer_h_25_attn_attention_v_proj_weight)
    view_100 = torch.ops.aten.view.default(linear_150, [1, 2047, 20, 128])
    permute_100 = torch.ops.aten.permute.default(view_100, [0, 2, 1, 3])
    view_101 = torch.ops.aten.view.default(linear_151, [1, 2047, 20, 128])
    permute_101 = torch.ops.aten.permute.default(view_101, [0, 2, 1, 3])
    view_102 = torch.ops.aten.view.default(linear_152, [1, 2047, 20, 128])
    permute_102 = torch.ops.aten.permute.default(view_102, [0, 2, 1, 3])
    to_75 = torch.ops.aten.to.dtype(permute_100, torch.float32)
    to_76 = torch.ops.aten.to.dtype(permute_101, torch.float32)
    transpose_25 = torch.ops.aten.transpose.int(to_76, -1, -2)
    matmul_50 = torch.ops.aten.matmul.default(to_75, transpose_25)
    slice_203 = torch.ops.aten.slice.Tensor(b_model_transformer_h_25_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_204 = torch.ops.aten.slice.Tensor(slice_203, 1, 0, 9223372036854775807)
    slice_205 = torch.ops.aten.slice.Tensor(slice_204, 2, 0, 2047)
    slice_206 = torch.ops.aten.slice.Tensor(slice_205, 3, 0, 2047)
    lift_fresh_copy_25 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_25_attn_attention_lifted_tensor_25)
    detach__25 = torch.ops.aten.detach_.default(lift_fresh_copy_25)
    where_25 = torch.ops.aten.where.self(slice_206, matmul_50, detach__25)
    slice_207 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_208 = torch.ops.aten.slice.Tensor(slice_207, 1, 0, 9223372036854775807)
    slice_209 = torch.ops.aten.slice.Tensor(slice_208, 2, 0, 9223372036854775807)
    slice_210 = torch.ops.aten.slice.Tensor(slice_209, 3, 0, 2047)
    add_126 = torch.ops.aten.add.Tensor(where_25, slice_210)
    softmax_25 = torch.ops.aten.softmax.int(add_126, -1)
    to_77 = torch.ops.aten.to.dtype(softmax_25, torch.float32)
    dropout_76 = torch.ops.aten.dropout.default(to_77, 0.0, False)
    matmul_51 = torch.ops.aten.matmul.default(dropout_76, permute_102)
    permute_103 = torch.ops.aten.permute.default(matmul_51, [0, 2, 1, 3])
    contiguous_25 = torch.ops.aten.contiguous.default(permute_103)
    view_103 = torch.ops.aten.view.default(contiguous_25, [1, 2047, 2560])
    linear_153 = torch.ops.aten.linear.default(view_103, p_model_transformer_h_25_attn_attention_out_proj_weight, p_model_transformer_h_25_attn_attention_out_proj_bias)
    dropout_77 = torch.ops.aten.dropout.default(linear_153, 0.0, False)
    add_127 = torch.ops.aten.add.Tensor(dropout_77, add_125)
    layer_norm_51 = torch.ops.aten.layer_norm.default(add_127, [2560], p_model_transformer_h_25_ln_2_weight, p_model_transformer_h_25_ln_2_bias)
    linear_154 = torch.ops.aten.linear.default(layer_norm_51, p_model_transformer_h_25_mlp_c_fc_weight, p_model_transformer_h_25_mlp_c_fc_bias)
    mul_100 = torch.ops.aten.mul.Tensor(linear_154, 0.5)
    pow_26 = torch.ops.aten.pow.Tensor_Scalar(linear_154, 3.0)
    mul_101 = torch.ops.aten.mul.Tensor(pow_26, 0.044715)
    add_128 = torch.ops.aten.add.Tensor(linear_154, mul_101)
    mul_102 = torch.ops.aten.mul.Tensor(add_128, 0.7978845608028654)
    tanh_25 = torch.ops.aten.tanh.default(mul_102)
    add_129 = torch.ops.aten.add.Tensor(tanh_25, 1.0)
    mul_103 = torch.ops.aten.mul.Tensor(mul_100, add_129)
    linear_155 = torch.ops.aten.linear.default(mul_103, p_model_transformer_h_25_mlp_c_proj_weight, p_model_transformer_h_25_mlp_c_proj_bias)
    dropout_78 = torch.ops.aten.dropout.default(linear_155, 0.0, False)
    add_130 = torch.ops.aten.add.Tensor(add_127, dropout_78)
    layer_norm_52 = torch.ops.aten.layer_norm.default(add_130, [2560], p_model_transformer_h_26_ln_1_weight, p_model_transformer_h_26_ln_1_bias)
    linear_156 = torch.ops.aten.linear.default(layer_norm_52, p_model_transformer_h_26_attn_attention_q_proj_weight)
    linear_157 = torch.ops.aten.linear.default(layer_norm_52, p_model_transformer_h_26_attn_attention_k_proj_weight)
    linear_158 = torch.ops.aten.linear.default(layer_norm_52, p_model_transformer_h_26_attn_attention_v_proj_weight)
    view_104 = torch.ops.aten.view.default(linear_156, [1, 2047, 20, 128])
    permute_104 = torch.ops.aten.permute.default(view_104, [0, 2, 1, 3])
    view_105 = torch.ops.aten.view.default(linear_157, [1, 2047, 20, 128])
    permute_105 = torch.ops.aten.permute.default(view_105, [0, 2, 1, 3])
    view_106 = torch.ops.aten.view.default(linear_158, [1, 2047, 20, 128])
    permute_106 = torch.ops.aten.permute.default(view_106, [0, 2, 1, 3])
    to_78 = torch.ops.aten.to.dtype(permute_104, torch.float32)
    to_79 = torch.ops.aten.to.dtype(permute_105, torch.float32)
    transpose_26 = torch.ops.aten.transpose.int(to_79, -1, -2)
    matmul_52 = torch.ops.aten.matmul.default(to_78, transpose_26)
    slice_211 = torch.ops.aten.slice.Tensor(b_model_transformer_h_26_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_212 = torch.ops.aten.slice.Tensor(slice_211, 1, 0, 9223372036854775807)
    slice_213 = torch.ops.aten.slice.Tensor(slice_212, 2, 0, 2047)
    slice_214 = torch.ops.aten.slice.Tensor(slice_213, 3, 0, 2047)
    lift_fresh_copy_26 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_26_attn_attention_lifted_tensor_26)
    detach__26 = torch.ops.aten.detach_.default(lift_fresh_copy_26)
    where_26 = torch.ops.aten.where.self(slice_214, matmul_52, detach__26)
    slice_215 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_216 = torch.ops.aten.slice.Tensor(slice_215, 1, 0, 9223372036854775807)
    slice_217 = torch.ops.aten.slice.Tensor(slice_216, 2, 0, 9223372036854775807)
    slice_218 = torch.ops.aten.slice.Tensor(slice_217, 3, 0, 2047)
    add_131 = torch.ops.aten.add.Tensor(where_26, slice_218)
    softmax_26 = torch.ops.aten.softmax.int(add_131, -1)
    to_80 = torch.ops.aten.to.dtype(softmax_26, torch.float32)
    dropout_79 = torch.ops.aten.dropout.default(to_80, 0.0, False)
    matmul_53 = torch.ops.aten.matmul.default(dropout_79, permute_106)
    permute_107 = torch.ops.aten.permute.default(matmul_53, [0, 2, 1, 3])
    contiguous_26 = torch.ops.aten.contiguous.default(permute_107)
    view_107 = torch.ops.aten.view.default(contiguous_26, [1, 2047, 2560])
    linear_159 = torch.ops.aten.linear.default(view_107, p_model_transformer_h_26_attn_attention_out_proj_weight, p_model_transformer_h_26_attn_attention_out_proj_bias)
    dropout_80 = torch.ops.aten.dropout.default(linear_159, 0.0, False)
    add_132 = torch.ops.aten.add.Tensor(dropout_80, add_130)
    layer_norm_53 = torch.ops.aten.layer_norm.default(add_132, [2560], p_model_transformer_h_26_ln_2_weight, p_model_transformer_h_26_ln_2_bias)
    linear_160 = torch.ops.aten.linear.default(layer_norm_53, p_model_transformer_h_26_mlp_c_fc_weight, p_model_transformer_h_26_mlp_c_fc_bias)
    mul_104 = torch.ops.aten.mul.Tensor(linear_160, 0.5)
    pow_27 = torch.ops.aten.pow.Tensor_Scalar(linear_160, 3.0)
    mul_105 = torch.ops.aten.mul.Tensor(pow_27, 0.044715)
    add_133 = torch.ops.aten.add.Tensor(linear_160, mul_105)
    mul_106 = torch.ops.aten.mul.Tensor(add_133, 0.7978845608028654)
    tanh_26 = torch.ops.aten.tanh.default(mul_106)
    add_134 = torch.ops.aten.add.Tensor(tanh_26, 1.0)
    mul_107 = torch.ops.aten.mul.Tensor(mul_104, add_134)
    linear_161 = torch.ops.aten.linear.default(mul_107, p_model_transformer_h_26_mlp_c_proj_weight, p_model_transformer_h_26_mlp_c_proj_bias)
    dropout_81 = torch.ops.aten.dropout.default(linear_161, 0.0, False)
    add_135 = torch.ops.aten.add.Tensor(add_132, dropout_81)
    layer_norm_54 = torch.ops.aten.layer_norm.default(add_135, [2560], p_model_transformer_h_27_ln_1_weight, p_model_transformer_h_27_ln_1_bias)
    linear_162 = torch.ops.aten.linear.default(layer_norm_54, p_model_transformer_h_27_attn_attention_q_proj_weight)
    linear_163 = torch.ops.aten.linear.default(layer_norm_54, p_model_transformer_h_27_attn_attention_k_proj_weight)
    linear_164 = torch.ops.aten.linear.default(layer_norm_54, p_model_transformer_h_27_attn_attention_v_proj_weight)
    view_108 = torch.ops.aten.view.default(linear_162, [1, 2047, 20, 128])
    permute_108 = torch.ops.aten.permute.default(view_108, [0, 2, 1, 3])
    view_109 = torch.ops.aten.view.default(linear_163, [1, 2047, 20, 128])
    permute_109 = torch.ops.aten.permute.default(view_109, [0, 2, 1, 3])
    view_110 = torch.ops.aten.view.default(linear_164, [1, 2047, 20, 128])
    permute_110 = torch.ops.aten.permute.default(view_110, [0, 2, 1, 3])
    to_81 = torch.ops.aten.to.dtype(permute_108, torch.float32)
    to_82 = torch.ops.aten.to.dtype(permute_109, torch.float32)
    transpose_27 = torch.ops.aten.transpose.int(to_82, -1, -2)
    matmul_54 = torch.ops.aten.matmul.default(to_81, transpose_27)
    slice_219 = torch.ops.aten.slice.Tensor(b_model_transformer_h_27_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_220 = torch.ops.aten.slice.Tensor(slice_219, 1, 0, 9223372036854775807)
    slice_221 = torch.ops.aten.slice.Tensor(slice_220, 2, 0, 2047)
    slice_222 = torch.ops.aten.slice.Tensor(slice_221, 3, 0, 2047)
    lift_fresh_copy_27 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_27_attn_attention_lifted_tensor_27)
    detach__27 = torch.ops.aten.detach_.default(lift_fresh_copy_27)
    where_27 = torch.ops.aten.where.self(slice_222, matmul_54, detach__27)
    slice_223 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_224 = torch.ops.aten.slice.Tensor(slice_223, 1, 0, 9223372036854775807)
    slice_225 = torch.ops.aten.slice.Tensor(slice_224, 2, 0, 9223372036854775807)
    slice_226 = torch.ops.aten.slice.Tensor(slice_225, 3, 0, 2047)
    add_136 = torch.ops.aten.add.Tensor(where_27, slice_226)
    softmax_27 = torch.ops.aten.softmax.int(add_136, -1)
    to_83 = torch.ops.aten.to.dtype(softmax_27, torch.float32)
    dropout_82 = torch.ops.aten.dropout.default(to_83, 0.0, False)
    matmul_55 = torch.ops.aten.matmul.default(dropout_82, permute_110)
    permute_111 = torch.ops.aten.permute.default(matmul_55, [0, 2, 1, 3])
    contiguous_27 = torch.ops.aten.contiguous.default(permute_111)
    view_111 = torch.ops.aten.view.default(contiguous_27, [1, 2047, 2560])
    linear_165 = torch.ops.aten.linear.default(view_111, p_model_transformer_h_27_attn_attention_out_proj_weight, p_model_transformer_h_27_attn_attention_out_proj_bias)
    dropout_83 = torch.ops.aten.dropout.default(linear_165, 0.0, False)
    add_137 = torch.ops.aten.add.Tensor(dropout_83, add_135)
    layer_norm_55 = torch.ops.aten.layer_norm.default(add_137, [2560], p_model_transformer_h_27_ln_2_weight, p_model_transformer_h_27_ln_2_bias)
    linear_166 = torch.ops.aten.linear.default(layer_norm_55, p_model_transformer_h_27_mlp_c_fc_weight, p_model_transformer_h_27_mlp_c_fc_bias)
    mul_108 = torch.ops.aten.mul.Tensor(linear_166, 0.5)
    pow_28 = torch.ops.aten.pow.Tensor_Scalar(linear_166, 3.0)
    mul_109 = torch.ops.aten.mul.Tensor(pow_28, 0.044715)
    add_138 = torch.ops.aten.add.Tensor(linear_166, mul_109)
    mul_110 = torch.ops.aten.mul.Tensor(add_138, 0.7978845608028654)
    tanh_27 = torch.ops.aten.tanh.default(mul_110)
    add_139 = torch.ops.aten.add.Tensor(tanh_27, 1.0)
    mul_111 = torch.ops.aten.mul.Tensor(mul_108, add_139)
    linear_167 = torch.ops.aten.linear.default(mul_111, p_model_transformer_h_27_mlp_c_proj_weight, p_model_transformer_h_27_mlp_c_proj_bias)
    dropout_84 = torch.ops.aten.dropout.default(linear_167, 0.0, False)
    add_140 = torch.ops.aten.add.Tensor(add_137, dropout_84)
    layer_norm_56 = torch.ops.aten.layer_norm.default(add_140, [2560], p_model_transformer_h_28_ln_1_weight, p_model_transformer_h_28_ln_1_bias)
    linear_168 = torch.ops.aten.linear.default(layer_norm_56, p_model_transformer_h_28_attn_attention_q_proj_weight)
    linear_169 = torch.ops.aten.linear.default(layer_norm_56, p_model_transformer_h_28_attn_attention_k_proj_weight)
    linear_170 = torch.ops.aten.linear.default(layer_norm_56, p_model_transformer_h_28_attn_attention_v_proj_weight)
    view_112 = torch.ops.aten.view.default(linear_168, [1, 2047, 20, 128])
    permute_112 = torch.ops.aten.permute.default(view_112, [0, 2, 1, 3])
    view_113 = torch.ops.aten.view.default(linear_169, [1, 2047, 20, 128])
    permute_113 = torch.ops.aten.permute.default(view_113, [0, 2, 1, 3])
    view_114 = torch.ops.aten.view.default(linear_170, [1, 2047, 20, 128])
    permute_114 = torch.ops.aten.permute.default(view_114, [0, 2, 1, 3])
    to_84 = torch.ops.aten.to.dtype(permute_112, torch.float32)
    to_85 = torch.ops.aten.to.dtype(permute_113, torch.float32)
    transpose_28 = torch.ops.aten.transpose.int(to_85, -1, -2)
    matmul_56 = torch.ops.aten.matmul.default(to_84, transpose_28)
    slice_227 = torch.ops.aten.slice.Tensor(b_model_transformer_h_28_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_228 = torch.ops.aten.slice.Tensor(slice_227, 1, 0, 9223372036854775807)
    slice_229 = torch.ops.aten.slice.Tensor(slice_228, 2, 0, 2047)
    slice_230 = torch.ops.aten.slice.Tensor(slice_229, 3, 0, 2047)
    lift_fresh_copy_28 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_28_attn_attention_lifted_tensor_28)
    detach__28 = torch.ops.aten.detach_.default(lift_fresh_copy_28)
    where_28 = torch.ops.aten.where.self(slice_230, matmul_56, detach__28)
    slice_231 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_232 = torch.ops.aten.slice.Tensor(slice_231, 1, 0, 9223372036854775807)
    slice_233 = torch.ops.aten.slice.Tensor(slice_232, 2, 0, 9223372036854775807)
    slice_234 = torch.ops.aten.slice.Tensor(slice_233, 3, 0, 2047)
    add_141 = torch.ops.aten.add.Tensor(where_28, slice_234)
    softmax_28 = torch.ops.aten.softmax.int(add_141, -1)
    to_86 = torch.ops.aten.to.dtype(softmax_28, torch.float32)
    dropout_85 = torch.ops.aten.dropout.default(to_86, 0.0, False)
    matmul_57 = torch.ops.aten.matmul.default(dropout_85, permute_114)
    permute_115 = torch.ops.aten.permute.default(matmul_57, [0, 2, 1, 3])
    contiguous_28 = torch.ops.aten.contiguous.default(permute_115)
    view_115 = torch.ops.aten.view.default(contiguous_28, [1, 2047, 2560])
    linear_171 = torch.ops.aten.linear.default(view_115, p_model_transformer_h_28_attn_attention_out_proj_weight, p_model_transformer_h_28_attn_attention_out_proj_bias)
    dropout_86 = torch.ops.aten.dropout.default(linear_171, 0.0, False)
    add_142 = torch.ops.aten.add.Tensor(dropout_86, add_140)
    layer_norm_57 = torch.ops.aten.layer_norm.default(add_142, [2560], p_model_transformer_h_28_ln_2_weight, p_model_transformer_h_28_ln_2_bias)
    linear_172 = torch.ops.aten.linear.default(layer_norm_57, p_model_transformer_h_28_mlp_c_fc_weight, p_model_transformer_h_28_mlp_c_fc_bias)
    mul_112 = torch.ops.aten.mul.Tensor(linear_172, 0.5)
    pow_29 = torch.ops.aten.pow.Tensor_Scalar(linear_172, 3.0)
    mul_113 = torch.ops.aten.mul.Tensor(pow_29, 0.044715)
    add_143 = torch.ops.aten.add.Tensor(linear_172, mul_113)
    mul_114 = torch.ops.aten.mul.Tensor(add_143, 0.7978845608028654)
    tanh_28 = torch.ops.aten.tanh.default(mul_114)
    add_144 = torch.ops.aten.add.Tensor(tanh_28, 1.0)
    mul_115 = torch.ops.aten.mul.Tensor(mul_112, add_144)
    linear_173 = torch.ops.aten.linear.default(mul_115, p_model_transformer_h_28_mlp_c_proj_weight, p_model_transformer_h_28_mlp_c_proj_bias)
    dropout_87 = torch.ops.aten.dropout.default(linear_173, 0.0, False)
    add_145 = torch.ops.aten.add.Tensor(add_142, dropout_87)
    layer_norm_58 = torch.ops.aten.layer_norm.default(add_145, [2560], p_model_transformer_h_29_ln_1_weight, p_model_transformer_h_29_ln_1_bias)
    linear_174 = torch.ops.aten.linear.default(layer_norm_58, p_model_transformer_h_29_attn_attention_q_proj_weight)
    linear_175 = torch.ops.aten.linear.default(layer_norm_58, p_model_transformer_h_29_attn_attention_k_proj_weight)
    linear_176 = torch.ops.aten.linear.default(layer_norm_58, p_model_transformer_h_29_attn_attention_v_proj_weight)
    view_116 = torch.ops.aten.view.default(linear_174, [1, 2047, 20, 128])
    permute_116 = torch.ops.aten.permute.default(view_116, [0, 2, 1, 3])
    view_117 = torch.ops.aten.view.default(linear_175, [1, 2047, 20, 128])
    permute_117 = torch.ops.aten.permute.default(view_117, [0, 2, 1, 3])
    view_118 = torch.ops.aten.view.default(linear_176, [1, 2047, 20, 128])
    permute_118 = torch.ops.aten.permute.default(view_118, [0, 2, 1, 3])
    to_87 = torch.ops.aten.to.dtype(permute_116, torch.float32)
    to_88 = torch.ops.aten.to.dtype(permute_117, torch.float32)
    transpose_29 = torch.ops.aten.transpose.int(to_88, -1, -2)
    matmul_58 = torch.ops.aten.matmul.default(to_87, transpose_29)
    slice_235 = torch.ops.aten.slice.Tensor(b_model_transformer_h_29_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_236 = torch.ops.aten.slice.Tensor(slice_235, 1, 0, 9223372036854775807)
    slice_237 = torch.ops.aten.slice.Tensor(slice_236, 2, 0, 2047)
    slice_238 = torch.ops.aten.slice.Tensor(slice_237, 3, 0, 2047)
    lift_fresh_copy_29 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_29_attn_attention_lifted_tensor_29)
    detach__29 = torch.ops.aten.detach_.default(lift_fresh_copy_29)
    where_29 = torch.ops.aten.where.self(slice_238, matmul_58, detach__29)
    slice_239 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_240 = torch.ops.aten.slice.Tensor(slice_239, 1, 0, 9223372036854775807)
    slice_241 = torch.ops.aten.slice.Tensor(slice_240, 2, 0, 9223372036854775807)
    slice_242 = torch.ops.aten.slice.Tensor(slice_241, 3, 0, 2047)
    add_146 = torch.ops.aten.add.Tensor(where_29, slice_242)
    softmax_29 = torch.ops.aten.softmax.int(add_146, -1)
    to_89 = torch.ops.aten.to.dtype(softmax_29, torch.float32)
    dropout_88 = torch.ops.aten.dropout.default(to_89, 0.0, False)
    matmul_59 = torch.ops.aten.matmul.default(dropout_88, permute_118)
    permute_119 = torch.ops.aten.permute.default(matmul_59, [0, 2, 1, 3])
    contiguous_29 = torch.ops.aten.contiguous.default(permute_119)
    view_119 = torch.ops.aten.view.default(contiguous_29, [1, 2047, 2560])
    linear_177 = torch.ops.aten.linear.default(view_119, p_model_transformer_h_29_attn_attention_out_proj_weight, p_model_transformer_h_29_attn_attention_out_proj_bias)
    dropout_89 = torch.ops.aten.dropout.default(linear_177, 0.0, False)
    add_147 = torch.ops.aten.add.Tensor(dropout_89, add_145)
    layer_norm_59 = torch.ops.aten.layer_norm.default(add_147, [2560], p_model_transformer_h_29_ln_2_weight, p_model_transformer_h_29_ln_2_bias)
    linear_178 = torch.ops.aten.linear.default(layer_norm_59, p_model_transformer_h_29_mlp_c_fc_weight, p_model_transformer_h_29_mlp_c_fc_bias)
    mul_116 = torch.ops.aten.mul.Tensor(linear_178, 0.5)
    pow_30 = torch.ops.aten.pow.Tensor_Scalar(linear_178, 3.0)
    mul_117 = torch.ops.aten.mul.Tensor(pow_30, 0.044715)
    add_148 = torch.ops.aten.add.Tensor(linear_178, mul_117)
    mul_118 = torch.ops.aten.mul.Tensor(add_148, 0.7978845608028654)
    tanh_29 = torch.ops.aten.tanh.default(mul_118)
    add_149 = torch.ops.aten.add.Tensor(tanh_29, 1.0)
    mul_119 = torch.ops.aten.mul.Tensor(mul_116, add_149)
    linear_179 = torch.ops.aten.linear.default(mul_119, p_model_transformer_h_29_mlp_c_proj_weight, p_model_transformer_h_29_mlp_c_proj_bias)
    dropout_90 = torch.ops.aten.dropout.default(linear_179, 0.0, False)
    add_150 = torch.ops.aten.add.Tensor(add_147, dropout_90)
    layer_norm_60 = torch.ops.aten.layer_norm.default(add_150, [2560], p_model_transformer_h_30_ln_1_weight, p_model_transformer_h_30_ln_1_bias)
    linear_180 = torch.ops.aten.linear.default(layer_norm_60, p_model_transformer_h_30_attn_attention_q_proj_weight)
    linear_181 = torch.ops.aten.linear.default(layer_norm_60, p_model_transformer_h_30_attn_attention_k_proj_weight)
    linear_182 = torch.ops.aten.linear.default(layer_norm_60, p_model_transformer_h_30_attn_attention_v_proj_weight)
    view_120 = torch.ops.aten.view.default(linear_180, [1, 2047, 20, 128])
    permute_120 = torch.ops.aten.permute.default(view_120, [0, 2, 1, 3])
    view_121 = torch.ops.aten.view.default(linear_181, [1, 2047, 20, 128])
    permute_121 = torch.ops.aten.permute.default(view_121, [0, 2, 1, 3])
    view_122 = torch.ops.aten.view.default(linear_182, [1, 2047, 20, 128])
    permute_122 = torch.ops.aten.permute.default(view_122, [0, 2, 1, 3])
    to_90 = torch.ops.aten.to.dtype(permute_120, torch.float32)
    to_91 = torch.ops.aten.to.dtype(permute_121, torch.float32)
    transpose_30 = torch.ops.aten.transpose.int(to_91, -1, -2)
    matmul_60 = torch.ops.aten.matmul.default(to_90, transpose_30)
    slice_243 = torch.ops.aten.slice.Tensor(b_model_transformer_h_30_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_244 = torch.ops.aten.slice.Tensor(slice_243, 1, 0, 9223372036854775807)
    slice_245 = torch.ops.aten.slice.Tensor(slice_244, 2, 0, 2047)
    slice_246 = torch.ops.aten.slice.Tensor(slice_245, 3, 0, 2047)
    lift_fresh_copy_30 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_30_attn_attention_lifted_tensor_30)
    detach__30 = torch.ops.aten.detach_.default(lift_fresh_copy_30)
    where_30 = torch.ops.aten.where.self(slice_246, matmul_60, detach__30)
    slice_247 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_248 = torch.ops.aten.slice.Tensor(slice_247, 1, 0, 9223372036854775807)
    slice_249 = torch.ops.aten.slice.Tensor(slice_248, 2, 0, 9223372036854775807)
    slice_250 = torch.ops.aten.slice.Tensor(slice_249, 3, 0, 2047)
    add_151 = torch.ops.aten.add.Tensor(where_30, slice_250)
    softmax_30 = torch.ops.aten.softmax.int(add_151, -1)
    to_92 = torch.ops.aten.to.dtype(softmax_30, torch.float32)
    dropout_91 = torch.ops.aten.dropout.default(to_92, 0.0, False)
    matmul_61 = torch.ops.aten.matmul.default(dropout_91, permute_122)
    permute_123 = torch.ops.aten.permute.default(matmul_61, [0, 2, 1, 3])
    contiguous_30 = torch.ops.aten.contiguous.default(permute_123)
    view_123 = torch.ops.aten.view.default(contiguous_30, [1, 2047, 2560])
    linear_183 = torch.ops.aten.linear.default(view_123, p_model_transformer_h_30_attn_attention_out_proj_weight, p_model_transformer_h_30_attn_attention_out_proj_bias)
    dropout_92 = torch.ops.aten.dropout.default(linear_183, 0.0, False)
    add_152 = torch.ops.aten.add.Tensor(dropout_92, add_150)
    layer_norm_61 = torch.ops.aten.layer_norm.default(add_152, [2560], p_model_transformer_h_30_ln_2_weight, p_model_transformer_h_30_ln_2_bias)
    linear_184 = torch.ops.aten.linear.default(layer_norm_61, p_model_transformer_h_30_mlp_c_fc_weight, p_model_transformer_h_30_mlp_c_fc_bias)
    mul_120 = torch.ops.aten.mul.Tensor(linear_184, 0.5)
    pow_31 = torch.ops.aten.pow.Tensor_Scalar(linear_184, 3.0)
    mul_121 = torch.ops.aten.mul.Tensor(pow_31, 0.044715)
    add_153 = torch.ops.aten.add.Tensor(linear_184, mul_121)
    mul_122 = torch.ops.aten.mul.Tensor(add_153, 0.7978845608028654)
    tanh_30 = torch.ops.aten.tanh.default(mul_122)
    add_154 = torch.ops.aten.add.Tensor(tanh_30, 1.0)
    mul_123 = torch.ops.aten.mul.Tensor(mul_120, add_154)
    linear_185 = torch.ops.aten.linear.default(mul_123, p_model_transformer_h_30_mlp_c_proj_weight, p_model_transformer_h_30_mlp_c_proj_bias)
    dropout_93 = torch.ops.aten.dropout.default(linear_185, 0.0, False)
    add_155 = torch.ops.aten.add.Tensor(add_152, dropout_93)
    layer_norm_62 = torch.ops.aten.layer_norm.default(add_155, [2560], p_model_transformer_h_31_ln_1_weight, p_model_transformer_h_31_ln_1_bias)
    linear_186 = torch.ops.aten.linear.default(layer_norm_62, p_model_transformer_h_31_attn_attention_q_proj_weight)
    linear_187 = torch.ops.aten.linear.default(layer_norm_62, p_model_transformer_h_31_attn_attention_k_proj_weight)
    linear_188 = torch.ops.aten.linear.default(layer_norm_62, p_model_transformer_h_31_attn_attention_v_proj_weight)
    view_124 = torch.ops.aten.view.default(linear_186, [1, 2047, 20, 128])
    permute_124 = torch.ops.aten.permute.default(view_124, [0, 2, 1, 3])
    view_125 = torch.ops.aten.view.default(linear_187, [1, 2047, 20, 128])
    permute_125 = torch.ops.aten.permute.default(view_125, [0, 2, 1, 3])
    view_126 = torch.ops.aten.view.default(linear_188, [1, 2047, 20, 128])
    permute_126 = torch.ops.aten.permute.default(view_126, [0, 2, 1, 3])
    to_93 = torch.ops.aten.to.dtype(permute_124, torch.float32)
    to_94 = torch.ops.aten.to.dtype(permute_125, torch.float32)
    transpose_31 = torch.ops.aten.transpose.int(to_94, -1, -2)
    matmul_62 = torch.ops.aten.matmul.default(to_93, transpose_31)
    slice_251 = torch.ops.aten.slice.Tensor(b_model_transformer_h_31_attn_attention_bias, 0, 0, 9223372036854775807)
    slice_252 = torch.ops.aten.slice.Tensor(slice_251, 1, 0, 9223372036854775807)
    slice_253 = torch.ops.aten.slice.Tensor(slice_252, 2, 0, 2047)
    slice_254 = torch.ops.aten.slice.Tensor(slice_253, 3, 0, 2047)
    lift_fresh_copy_31 = torch.ops.aten.lift_fresh_copy.default(c_model_transformer_h_31_attn_attention_lifted_tensor_31)
    detach__31 = torch.ops.aten.detach_.default(lift_fresh_copy_31)
    where_31 = torch.ops.aten.where.self(slice_254, matmul_62, detach__31)
    slice_255 = torch.ops.aten.slice.Tensor(expand, 0, 0, 9223372036854775807)
    slice_256 = torch.ops.aten.slice.Tensor(slice_255, 1, 0, 9223372036854775807)
    slice_257 = torch.ops.aten.slice.Tensor(slice_256, 2, 0, 9223372036854775807)
    slice_258 = torch.ops.aten.slice.Tensor(slice_257, 3, 0, 2047)
    add_156 = torch.ops.aten.add.Tensor(where_31, slice_258)
    softmax_31 = torch.ops.aten.softmax.int(add_156, -1)
    to_95 = torch.ops.aten.to.dtype(softmax_31, torch.float32)
    dropout_94 = torch.ops.aten.dropout.default(to_95, 0.0, False)
    matmul_63 = torch.ops.aten.matmul.default(dropout_94, permute_126)
    permute_127 = torch.ops.aten.permute.default(matmul_63, [0, 2, 1, 3])
    contiguous_31 = torch.ops.aten.contiguous.default(permute_127)
    view_127 = torch.ops.aten.view.default(contiguous_31, [1, 2047, 2560])
    linear_189 = torch.ops.aten.linear.default(view_127, p_model_transformer_h_31_attn_attention_out_proj_weight, p_model_transformer_h_31_attn_attention_out_proj_bias)
    dropout_95 = torch.ops.aten.dropout.default(linear_189, 0.0, False)
    add_157 = torch.ops.aten.add.Tensor(dropout_95, add_155)
    layer_norm_63 = torch.ops.aten.layer_norm.default(add_157, [2560], p_model_transformer_h_31_ln_2_weight, p_model_transformer_h_31_ln_2_bias)
    linear_190 = torch.ops.aten.linear.default(layer_norm_63, p_model_transformer_h_31_mlp_c_fc_weight, p_model_transformer_h_31_mlp_c_fc_bias)
    mul_124 = torch.ops.aten.mul.Tensor(linear_190, 0.5)
    pow_32 = torch.ops.aten.pow.Tensor_Scalar(linear_190, 3.0)
    mul_125 = torch.ops.aten.mul.Tensor(pow_32, 0.044715)
    add_158 = torch.ops.aten.add.Tensor(linear_190, mul_125)
    mul_126 = torch.ops.aten.mul.Tensor(add_158, 0.7978845608028654)
    tanh_31 = torch.ops.aten.tanh.default(mul_126)
    add_159 = torch.ops.aten.add.Tensor(tanh_31, 1.0)
    mul_127 = torch.ops.aten.mul.Tensor(mul_124, add_159)
    linear_191 = torch.ops.aten.linear.default(mul_127, p_model_transformer_h_31_mlp_c_proj_weight, p_model_transformer_h_31_mlp_c_proj_bias)
    dropout_96 = torch.ops.aten.dropout.default(linear_191, 0.0, False)
    add_160 = torch.ops.aten.add.Tensor(add_157, dropout_96)
    layer_norm_64 = torch.ops.aten.layer_norm.default(add_160, [2560], p_model_transformer_ln_f_weight, p_model_transformer_ln_f_bias)
    view_128 = torch.ops.aten.view.default(layer_norm_64, [-1, 2047, 2560])
    linear_192 = torch.ops.aten.linear.default(view_128, p_model_lm_head_weight)
    return (linear_192,)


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

    model_name = "EleutherAI/gpt-neo-2.7B"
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