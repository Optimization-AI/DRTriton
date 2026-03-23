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
        'p_model_electra_embeddings_word_embeddings_weight'
        'p_model_electra_embeddings_token_type_embeddings_weight'
        'p_model_electra_embeddings_position_embeddings_weight'
        'p_model_electra_embeddings_layernorm_weight'
        'p_model_electra_embeddings_layernorm_bias'
        'p_model_electra_embeddings_project_weight'
        'p_model_electra_embeddings_project_bias'
        'p_model_electra_encoder_layer_0_attention_self_query_weight'
        'p_model_electra_encoder_layer_0_attention_self_query_bias'
        'p_model_electra_encoder_layer_0_attention_self_key_weight'
        'p_model_electra_encoder_layer_0_attention_self_key_bias'
        'p_model_electra_encoder_layer_0_attention_self_value_weight'
        'p_model_electra_encoder_layer_0_attention_self_value_bias'
        'p_model_electra_encoder_layer_0_attention_output_dense_weight'
        'p_model_electra_encoder_layer_0_attention_output_dense_bias'
        'p_model_electra_encoder_layer_0_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_0_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_0_intermediate_dense_weight'
        'p_model_electra_encoder_layer_0_intermediate_dense_bias'
        'p_model_electra_encoder_layer_0_output_dense_weight'
        'p_model_electra_encoder_layer_0_output_dense_bias'
        'p_model_electra_encoder_layer_0_output_layernorm_weight'
        'p_model_electra_encoder_layer_0_output_layernorm_bias'
        'p_model_electra_encoder_layer_1_attention_self_query_weight'
        'p_model_electra_encoder_layer_1_attention_self_query_bias'
        'p_model_electra_encoder_layer_1_attention_self_key_weight'
        'p_model_electra_encoder_layer_1_attention_self_key_bias'
        'p_model_electra_encoder_layer_1_attention_self_value_weight'
        'p_model_electra_encoder_layer_1_attention_self_value_bias'
        'p_model_electra_encoder_layer_1_attention_output_dense_weight'
        'p_model_electra_encoder_layer_1_attention_output_dense_bias'
        'p_model_electra_encoder_layer_1_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_1_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_1_intermediate_dense_weight'
        'p_model_electra_encoder_layer_1_intermediate_dense_bias'
        'p_model_electra_encoder_layer_1_output_dense_weight'
        'p_model_electra_encoder_layer_1_output_dense_bias'
        'p_model_electra_encoder_layer_1_output_layernorm_weight'
        'p_model_electra_encoder_layer_1_output_layernorm_bias'
        'p_model_electra_encoder_layer_2_attention_self_query_weight'
        'p_model_electra_encoder_layer_2_attention_self_query_bias'
        'p_model_electra_encoder_layer_2_attention_self_key_weight'
        'p_model_electra_encoder_layer_2_attention_self_key_bias'
        'p_model_electra_encoder_layer_2_attention_self_value_weight'
        'p_model_electra_encoder_layer_2_attention_self_value_bias'
        'p_model_electra_encoder_layer_2_attention_output_dense_weight'
        'p_model_electra_encoder_layer_2_attention_output_dense_bias'
        'p_model_electra_encoder_layer_2_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_2_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_2_intermediate_dense_weight'
        'p_model_electra_encoder_layer_2_intermediate_dense_bias'
        'p_model_electra_encoder_layer_2_output_dense_weight'
        'p_model_electra_encoder_layer_2_output_dense_bias'
        'p_model_electra_encoder_layer_2_output_layernorm_weight'
        'p_model_electra_encoder_layer_2_output_layernorm_bias'
        'p_model_electra_encoder_layer_3_attention_self_query_weight'
        'p_model_electra_encoder_layer_3_attention_self_query_bias'
        'p_model_electra_encoder_layer_3_attention_self_key_weight'
        'p_model_electra_encoder_layer_3_attention_self_key_bias'
        'p_model_electra_encoder_layer_3_attention_self_value_weight'
        'p_model_electra_encoder_layer_3_attention_self_value_bias'
        'p_model_electra_encoder_layer_3_attention_output_dense_weight'
        'p_model_electra_encoder_layer_3_attention_output_dense_bias'
        'p_model_electra_encoder_layer_3_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_3_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_3_intermediate_dense_weight'
        'p_model_electra_encoder_layer_3_intermediate_dense_bias'
        'p_model_electra_encoder_layer_3_output_dense_weight'
        'p_model_electra_encoder_layer_3_output_dense_bias'
        'p_model_electra_encoder_layer_3_output_layernorm_weight'
        'p_model_electra_encoder_layer_3_output_layernorm_bias'
        'p_model_electra_encoder_layer_4_attention_self_query_weight'
        'p_model_electra_encoder_layer_4_attention_self_query_bias'
        'p_model_electra_encoder_layer_4_attention_self_key_weight'
        'p_model_electra_encoder_layer_4_attention_self_key_bias'
        'p_model_electra_encoder_layer_4_attention_self_value_weight'
        'p_model_electra_encoder_layer_4_attention_self_value_bias'
        'p_model_electra_encoder_layer_4_attention_output_dense_weight'
        'p_model_electra_encoder_layer_4_attention_output_dense_bias'
        'p_model_electra_encoder_layer_4_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_4_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_4_intermediate_dense_weight'
        'p_model_electra_encoder_layer_4_intermediate_dense_bias'
        'p_model_electra_encoder_layer_4_output_dense_weight'
        'p_model_electra_encoder_layer_4_output_dense_bias'
        'p_model_electra_encoder_layer_4_output_layernorm_weight'
        'p_model_electra_encoder_layer_4_output_layernorm_bias'
        'p_model_electra_encoder_layer_5_attention_self_query_weight'
        'p_model_electra_encoder_layer_5_attention_self_query_bias'
        'p_model_electra_encoder_layer_5_attention_self_key_weight'
        'p_model_electra_encoder_layer_5_attention_self_key_bias'
        'p_model_electra_encoder_layer_5_attention_self_value_weight'
        'p_model_electra_encoder_layer_5_attention_self_value_bias'
        'p_model_electra_encoder_layer_5_attention_output_dense_weight'
        'p_model_electra_encoder_layer_5_attention_output_dense_bias'
        'p_model_electra_encoder_layer_5_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_5_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_5_intermediate_dense_weight'
        'p_model_electra_encoder_layer_5_intermediate_dense_bias'
        'p_model_electra_encoder_layer_5_output_dense_weight'
        'p_model_electra_encoder_layer_5_output_dense_bias'
        'p_model_electra_encoder_layer_5_output_layernorm_weight'
        'p_model_electra_encoder_layer_5_output_layernorm_bias'
        'p_model_electra_encoder_layer_6_attention_self_query_weight'
        'p_model_electra_encoder_layer_6_attention_self_query_bias'
        'p_model_electra_encoder_layer_6_attention_self_key_weight'
        'p_model_electra_encoder_layer_6_attention_self_key_bias'
        'p_model_electra_encoder_layer_6_attention_self_value_weight'
        'p_model_electra_encoder_layer_6_attention_self_value_bias'
        'p_model_electra_encoder_layer_6_attention_output_dense_weight'
        'p_model_electra_encoder_layer_6_attention_output_dense_bias'
        'p_model_electra_encoder_layer_6_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_6_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_6_intermediate_dense_weight'
        'p_model_electra_encoder_layer_6_intermediate_dense_bias'
        'p_model_electra_encoder_layer_6_output_dense_weight'
        'p_model_electra_encoder_layer_6_output_dense_bias'
        'p_model_electra_encoder_layer_6_output_layernorm_weight'
        'p_model_electra_encoder_layer_6_output_layernorm_bias'
        'p_model_electra_encoder_layer_7_attention_self_query_weight'
        'p_model_electra_encoder_layer_7_attention_self_query_bias'
        'p_model_electra_encoder_layer_7_attention_self_key_weight'
        'p_model_electra_encoder_layer_7_attention_self_key_bias'
        'p_model_electra_encoder_layer_7_attention_self_value_weight'
        'p_model_electra_encoder_layer_7_attention_self_value_bias'
        'p_model_electra_encoder_layer_7_attention_output_dense_weight'
        'p_model_electra_encoder_layer_7_attention_output_dense_bias'
        'p_model_electra_encoder_layer_7_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_7_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_7_intermediate_dense_weight'
        'p_model_electra_encoder_layer_7_intermediate_dense_bias'
        'p_model_electra_encoder_layer_7_output_dense_weight'
        'p_model_electra_encoder_layer_7_output_dense_bias'
        'p_model_electra_encoder_layer_7_output_layernorm_weight'
        'p_model_electra_encoder_layer_7_output_layernorm_bias'
        'p_model_electra_encoder_layer_8_attention_self_query_weight'
        'p_model_electra_encoder_layer_8_attention_self_query_bias'
        'p_model_electra_encoder_layer_8_attention_self_key_weight'
        'p_model_electra_encoder_layer_8_attention_self_key_bias'
        'p_model_electra_encoder_layer_8_attention_self_value_weight'
        'p_model_electra_encoder_layer_8_attention_self_value_bias'
        'p_model_electra_encoder_layer_8_attention_output_dense_weight'
        'p_model_electra_encoder_layer_8_attention_output_dense_bias'
        'p_model_electra_encoder_layer_8_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_8_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_8_intermediate_dense_weight'
        'p_model_electra_encoder_layer_8_intermediate_dense_bias'
        'p_model_electra_encoder_layer_8_output_dense_weight'
        'p_model_electra_encoder_layer_8_output_dense_bias'
        'p_model_electra_encoder_layer_8_output_layernorm_weight'
        'p_model_electra_encoder_layer_8_output_layernorm_bias'
        'p_model_electra_encoder_layer_9_attention_self_query_weight'
        'p_model_electra_encoder_layer_9_attention_self_query_bias'
        'p_model_electra_encoder_layer_9_attention_self_key_weight'
        'p_model_electra_encoder_layer_9_attention_self_key_bias'
        'p_model_electra_encoder_layer_9_attention_self_value_weight'
        'p_model_electra_encoder_layer_9_attention_self_value_bias'
        'p_model_electra_encoder_layer_9_attention_output_dense_weight'
        'p_model_electra_encoder_layer_9_attention_output_dense_bias'
        'p_model_electra_encoder_layer_9_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_9_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_9_intermediate_dense_weight'
        'p_model_electra_encoder_layer_9_intermediate_dense_bias'
        'p_model_electra_encoder_layer_9_output_dense_weight'
        'p_model_electra_encoder_layer_9_output_dense_bias'
        'p_model_electra_encoder_layer_9_output_layernorm_weight'
        'p_model_electra_encoder_layer_9_output_layernorm_bias'
        'p_model_electra_encoder_layer_10_attention_self_query_weight'
        'p_model_electra_encoder_layer_10_attention_self_query_bias'
        'p_model_electra_encoder_layer_10_attention_self_key_weight'
        'p_model_electra_encoder_layer_10_attention_self_key_bias'
        'p_model_electra_encoder_layer_10_attention_self_value_weight'
        'p_model_electra_encoder_layer_10_attention_self_value_bias'
        'p_model_electra_encoder_layer_10_attention_output_dense_weight'
        'p_model_electra_encoder_layer_10_attention_output_dense_bias'
        'p_model_electra_encoder_layer_10_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_10_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_10_intermediate_dense_weight'
        'p_model_electra_encoder_layer_10_intermediate_dense_bias'
        'p_model_electra_encoder_layer_10_output_dense_weight'
        'p_model_electra_encoder_layer_10_output_dense_bias'
        'p_model_electra_encoder_layer_10_output_layernorm_weight'
        'p_model_electra_encoder_layer_10_output_layernorm_bias'
        'p_model_electra_encoder_layer_11_attention_self_query_weight'
        'p_model_electra_encoder_layer_11_attention_self_query_bias'
        'p_model_electra_encoder_layer_11_attention_self_key_weight'
        'p_model_electra_encoder_layer_11_attention_self_key_bias'
        'p_model_electra_encoder_layer_11_attention_self_value_weight'
        'p_model_electra_encoder_layer_11_attention_self_value_bias'
        'p_model_electra_encoder_layer_11_attention_output_dense_weight'
        'p_model_electra_encoder_layer_11_attention_output_dense_bias'
        'p_model_electra_encoder_layer_11_attention_output_layernorm_weight'
        'p_model_electra_encoder_layer_11_attention_output_layernorm_bias'
        'p_model_electra_encoder_layer_11_intermediate_dense_weight'
        'p_model_electra_encoder_layer_11_intermediate_dense_bias'
        'p_model_electra_encoder_layer_11_output_dense_weight'
        'p_model_electra_encoder_layer_11_output_dense_bias'
        'p_model_electra_encoder_layer_11_output_layernorm_weight'
        'p_model_electra_encoder_layer_11_output_layernorm_bias'
        'p_model_generator_predictions_dense_weight'
        'p_model_generator_predictions_dense_bias'
        'p_model_generator_predictions_layernorm_weight'
        'p_model_generator_predictions_layernorm_bias'
        'p_model_generator_lm_head_weight'
        'p_model_generator_lm_head_bias'
        'b_model_electra_embeddings_token_type_ids'
        'b_model_electra_embeddings_position_ids'
        'x'
    """
    p_model_electra_embeddings_word_embeddings_weight = ph['p_model_electra_embeddings_word_embeddings_weight']
    p_model_electra_embeddings_token_type_embeddings_weight = ph['p_model_electra_embeddings_token_type_embeddings_weight']
    p_model_electra_embeddings_position_embeddings_weight = ph['p_model_electra_embeddings_position_embeddings_weight']
    p_model_electra_embeddings_layernorm_weight = ph['p_model_electra_embeddings_layernorm_weight']
    p_model_electra_embeddings_layernorm_bias = ph['p_model_electra_embeddings_layernorm_bias']
    p_model_electra_embeddings_project_weight = ph['p_model_electra_embeddings_project_weight']
    p_model_electra_embeddings_project_bias = ph['p_model_electra_embeddings_project_bias']
    p_model_electra_encoder_layer_0_attention_self_query_weight = ph['p_model_electra_encoder_layer_0_attention_self_query_weight']
    p_model_electra_encoder_layer_0_attention_self_query_bias = ph['p_model_electra_encoder_layer_0_attention_self_query_bias']
    p_model_electra_encoder_layer_0_attention_self_key_weight = ph['p_model_electra_encoder_layer_0_attention_self_key_weight']
    p_model_electra_encoder_layer_0_attention_self_key_bias = ph['p_model_electra_encoder_layer_0_attention_self_key_bias']
    p_model_electra_encoder_layer_0_attention_self_value_weight = ph['p_model_electra_encoder_layer_0_attention_self_value_weight']
    p_model_electra_encoder_layer_0_attention_self_value_bias = ph['p_model_electra_encoder_layer_0_attention_self_value_bias']
    p_model_electra_encoder_layer_0_attention_output_dense_weight = ph['p_model_electra_encoder_layer_0_attention_output_dense_weight']
    p_model_electra_encoder_layer_0_attention_output_dense_bias = ph['p_model_electra_encoder_layer_0_attention_output_dense_bias']
    p_model_electra_encoder_layer_0_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_0_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_0_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_0_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_0_intermediate_dense_weight = ph['p_model_electra_encoder_layer_0_intermediate_dense_weight']
    p_model_electra_encoder_layer_0_intermediate_dense_bias = ph['p_model_electra_encoder_layer_0_intermediate_dense_bias']
    p_model_electra_encoder_layer_0_output_dense_weight = ph['p_model_electra_encoder_layer_0_output_dense_weight']
    p_model_electra_encoder_layer_0_output_dense_bias = ph['p_model_electra_encoder_layer_0_output_dense_bias']
    p_model_electra_encoder_layer_0_output_layernorm_weight = ph['p_model_electra_encoder_layer_0_output_layernorm_weight']
    p_model_electra_encoder_layer_0_output_layernorm_bias = ph['p_model_electra_encoder_layer_0_output_layernorm_bias']
    p_model_electra_encoder_layer_1_attention_self_query_weight = ph['p_model_electra_encoder_layer_1_attention_self_query_weight']
    p_model_electra_encoder_layer_1_attention_self_query_bias = ph['p_model_electra_encoder_layer_1_attention_self_query_bias']
    p_model_electra_encoder_layer_1_attention_self_key_weight = ph['p_model_electra_encoder_layer_1_attention_self_key_weight']
    p_model_electra_encoder_layer_1_attention_self_key_bias = ph['p_model_electra_encoder_layer_1_attention_self_key_bias']
    p_model_electra_encoder_layer_1_attention_self_value_weight = ph['p_model_electra_encoder_layer_1_attention_self_value_weight']
    p_model_electra_encoder_layer_1_attention_self_value_bias = ph['p_model_electra_encoder_layer_1_attention_self_value_bias']
    p_model_electra_encoder_layer_1_attention_output_dense_weight = ph['p_model_electra_encoder_layer_1_attention_output_dense_weight']
    p_model_electra_encoder_layer_1_attention_output_dense_bias = ph['p_model_electra_encoder_layer_1_attention_output_dense_bias']
    p_model_electra_encoder_layer_1_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_1_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_1_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_1_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_1_intermediate_dense_weight = ph['p_model_electra_encoder_layer_1_intermediate_dense_weight']
    p_model_electra_encoder_layer_1_intermediate_dense_bias = ph['p_model_electra_encoder_layer_1_intermediate_dense_bias']
    p_model_electra_encoder_layer_1_output_dense_weight = ph['p_model_electra_encoder_layer_1_output_dense_weight']
    p_model_electra_encoder_layer_1_output_dense_bias = ph['p_model_electra_encoder_layer_1_output_dense_bias']
    p_model_electra_encoder_layer_1_output_layernorm_weight = ph['p_model_electra_encoder_layer_1_output_layernorm_weight']
    p_model_electra_encoder_layer_1_output_layernorm_bias = ph['p_model_electra_encoder_layer_1_output_layernorm_bias']
    p_model_electra_encoder_layer_2_attention_self_query_weight = ph['p_model_electra_encoder_layer_2_attention_self_query_weight']
    p_model_electra_encoder_layer_2_attention_self_query_bias = ph['p_model_electra_encoder_layer_2_attention_self_query_bias']
    p_model_electra_encoder_layer_2_attention_self_key_weight = ph['p_model_electra_encoder_layer_2_attention_self_key_weight']
    p_model_electra_encoder_layer_2_attention_self_key_bias = ph['p_model_electra_encoder_layer_2_attention_self_key_bias']
    p_model_electra_encoder_layer_2_attention_self_value_weight = ph['p_model_electra_encoder_layer_2_attention_self_value_weight']
    p_model_electra_encoder_layer_2_attention_self_value_bias = ph['p_model_electra_encoder_layer_2_attention_self_value_bias']
    p_model_electra_encoder_layer_2_attention_output_dense_weight = ph['p_model_electra_encoder_layer_2_attention_output_dense_weight']
    p_model_electra_encoder_layer_2_attention_output_dense_bias = ph['p_model_electra_encoder_layer_2_attention_output_dense_bias']
    p_model_electra_encoder_layer_2_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_2_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_2_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_2_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_2_intermediate_dense_weight = ph['p_model_electra_encoder_layer_2_intermediate_dense_weight']
    p_model_electra_encoder_layer_2_intermediate_dense_bias = ph['p_model_electra_encoder_layer_2_intermediate_dense_bias']
    p_model_electra_encoder_layer_2_output_dense_weight = ph['p_model_electra_encoder_layer_2_output_dense_weight']
    p_model_electra_encoder_layer_2_output_dense_bias = ph['p_model_electra_encoder_layer_2_output_dense_bias']
    p_model_electra_encoder_layer_2_output_layernorm_weight = ph['p_model_electra_encoder_layer_2_output_layernorm_weight']
    p_model_electra_encoder_layer_2_output_layernorm_bias = ph['p_model_electra_encoder_layer_2_output_layernorm_bias']
    p_model_electra_encoder_layer_3_attention_self_query_weight = ph['p_model_electra_encoder_layer_3_attention_self_query_weight']
    p_model_electra_encoder_layer_3_attention_self_query_bias = ph['p_model_electra_encoder_layer_3_attention_self_query_bias']
    p_model_electra_encoder_layer_3_attention_self_key_weight = ph['p_model_electra_encoder_layer_3_attention_self_key_weight']
    p_model_electra_encoder_layer_3_attention_self_key_bias = ph['p_model_electra_encoder_layer_3_attention_self_key_bias']
    p_model_electra_encoder_layer_3_attention_self_value_weight = ph['p_model_electra_encoder_layer_3_attention_self_value_weight']
    p_model_electra_encoder_layer_3_attention_self_value_bias = ph['p_model_electra_encoder_layer_3_attention_self_value_bias']
    p_model_electra_encoder_layer_3_attention_output_dense_weight = ph['p_model_electra_encoder_layer_3_attention_output_dense_weight']
    p_model_electra_encoder_layer_3_attention_output_dense_bias = ph['p_model_electra_encoder_layer_3_attention_output_dense_bias']
    p_model_electra_encoder_layer_3_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_3_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_3_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_3_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_3_intermediate_dense_weight = ph['p_model_electra_encoder_layer_3_intermediate_dense_weight']
    p_model_electra_encoder_layer_3_intermediate_dense_bias = ph['p_model_electra_encoder_layer_3_intermediate_dense_bias']
    p_model_electra_encoder_layer_3_output_dense_weight = ph['p_model_electra_encoder_layer_3_output_dense_weight']
    p_model_electra_encoder_layer_3_output_dense_bias = ph['p_model_electra_encoder_layer_3_output_dense_bias']
    p_model_electra_encoder_layer_3_output_layernorm_weight = ph['p_model_electra_encoder_layer_3_output_layernorm_weight']
    p_model_electra_encoder_layer_3_output_layernorm_bias = ph['p_model_electra_encoder_layer_3_output_layernorm_bias']
    p_model_electra_encoder_layer_4_attention_self_query_weight = ph['p_model_electra_encoder_layer_4_attention_self_query_weight']
    p_model_electra_encoder_layer_4_attention_self_query_bias = ph['p_model_electra_encoder_layer_4_attention_self_query_bias']
    p_model_electra_encoder_layer_4_attention_self_key_weight = ph['p_model_electra_encoder_layer_4_attention_self_key_weight']
    p_model_electra_encoder_layer_4_attention_self_key_bias = ph['p_model_electra_encoder_layer_4_attention_self_key_bias']
    p_model_electra_encoder_layer_4_attention_self_value_weight = ph['p_model_electra_encoder_layer_4_attention_self_value_weight']
    p_model_electra_encoder_layer_4_attention_self_value_bias = ph['p_model_electra_encoder_layer_4_attention_self_value_bias']
    p_model_electra_encoder_layer_4_attention_output_dense_weight = ph['p_model_electra_encoder_layer_4_attention_output_dense_weight']
    p_model_electra_encoder_layer_4_attention_output_dense_bias = ph['p_model_electra_encoder_layer_4_attention_output_dense_bias']
    p_model_electra_encoder_layer_4_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_4_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_4_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_4_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_4_intermediate_dense_weight = ph['p_model_electra_encoder_layer_4_intermediate_dense_weight']
    p_model_electra_encoder_layer_4_intermediate_dense_bias = ph['p_model_electra_encoder_layer_4_intermediate_dense_bias']
    p_model_electra_encoder_layer_4_output_dense_weight = ph['p_model_electra_encoder_layer_4_output_dense_weight']
    p_model_electra_encoder_layer_4_output_dense_bias = ph['p_model_electra_encoder_layer_4_output_dense_bias']
    p_model_electra_encoder_layer_4_output_layernorm_weight = ph['p_model_electra_encoder_layer_4_output_layernorm_weight']
    p_model_electra_encoder_layer_4_output_layernorm_bias = ph['p_model_electra_encoder_layer_4_output_layernorm_bias']
    p_model_electra_encoder_layer_5_attention_self_query_weight = ph['p_model_electra_encoder_layer_5_attention_self_query_weight']
    p_model_electra_encoder_layer_5_attention_self_query_bias = ph['p_model_electra_encoder_layer_5_attention_self_query_bias']
    p_model_electra_encoder_layer_5_attention_self_key_weight = ph['p_model_electra_encoder_layer_5_attention_self_key_weight']
    p_model_electra_encoder_layer_5_attention_self_key_bias = ph['p_model_electra_encoder_layer_5_attention_self_key_bias']
    p_model_electra_encoder_layer_5_attention_self_value_weight = ph['p_model_electra_encoder_layer_5_attention_self_value_weight']
    p_model_electra_encoder_layer_5_attention_self_value_bias = ph['p_model_electra_encoder_layer_5_attention_self_value_bias']
    p_model_electra_encoder_layer_5_attention_output_dense_weight = ph['p_model_electra_encoder_layer_5_attention_output_dense_weight']
    p_model_electra_encoder_layer_5_attention_output_dense_bias = ph['p_model_electra_encoder_layer_5_attention_output_dense_bias']
    p_model_electra_encoder_layer_5_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_5_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_5_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_5_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_5_intermediate_dense_weight = ph['p_model_electra_encoder_layer_5_intermediate_dense_weight']
    p_model_electra_encoder_layer_5_intermediate_dense_bias = ph['p_model_electra_encoder_layer_5_intermediate_dense_bias']
    p_model_electra_encoder_layer_5_output_dense_weight = ph['p_model_electra_encoder_layer_5_output_dense_weight']
    p_model_electra_encoder_layer_5_output_dense_bias = ph['p_model_electra_encoder_layer_5_output_dense_bias']
    p_model_electra_encoder_layer_5_output_layernorm_weight = ph['p_model_electra_encoder_layer_5_output_layernorm_weight']
    p_model_electra_encoder_layer_5_output_layernorm_bias = ph['p_model_electra_encoder_layer_5_output_layernorm_bias']
    p_model_electra_encoder_layer_6_attention_self_query_weight = ph['p_model_electra_encoder_layer_6_attention_self_query_weight']
    p_model_electra_encoder_layer_6_attention_self_query_bias = ph['p_model_electra_encoder_layer_6_attention_self_query_bias']
    p_model_electra_encoder_layer_6_attention_self_key_weight = ph['p_model_electra_encoder_layer_6_attention_self_key_weight']
    p_model_electra_encoder_layer_6_attention_self_key_bias = ph['p_model_electra_encoder_layer_6_attention_self_key_bias']
    p_model_electra_encoder_layer_6_attention_self_value_weight = ph['p_model_electra_encoder_layer_6_attention_self_value_weight']
    p_model_electra_encoder_layer_6_attention_self_value_bias = ph['p_model_electra_encoder_layer_6_attention_self_value_bias']
    p_model_electra_encoder_layer_6_attention_output_dense_weight = ph['p_model_electra_encoder_layer_6_attention_output_dense_weight']
    p_model_electra_encoder_layer_6_attention_output_dense_bias = ph['p_model_electra_encoder_layer_6_attention_output_dense_bias']
    p_model_electra_encoder_layer_6_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_6_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_6_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_6_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_6_intermediate_dense_weight = ph['p_model_electra_encoder_layer_6_intermediate_dense_weight']
    p_model_electra_encoder_layer_6_intermediate_dense_bias = ph['p_model_electra_encoder_layer_6_intermediate_dense_bias']
    p_model_electra_encoder_layer_6_output_dense_weight = ph['p_model_electra_encoder_layer_6_output_dense_weight']
    p_model_electra_encoder_layer_6_output_dense_bias = ph['p_model_electra_encoder_layer_6_output_dense_bias']
    p_model_electra_encoder_layer_6_output_layernorm_weight = ph['p_model_electra_encoder_layer_6_output_layernorm_weight']
    p_model_electra_encoder_layer_6_output_layernorm_bias = ph['p_model_electra_encoder_layer_6_output_layernorm_bias']
    p_model_electra_encoder_layer_7_attention_self_query_weight = ph['p_model_electra_encoder_layer_7_attention_self_query_weight']
    p_model_electra_encoder_layer_7_attention_self_query_bias = ph['p_model_electra_encoder_layer_7_attention_self_query_bias']
    p_model_electra_encoder_layer_7_attention_self_key_weight = ph['p_model_electra_encoder_layer_7_attention_self_key_weight']
    p_model_electra_encoder_layer_7_attention_self_key_bias = ph['p_model_electra_encoder_layer_7_attention_self_key_bias']
    p_model_electra_encoder_layer_7_attention_self_value_weight = ph['p_model_electra_encoder_layer_7_attention_self_value_weight']
    p_model_electra_encoder_layer_7_attention_self_value_bias = ph['p_model_electra_encoder_layer_7_attention_self_value_bias']
    p_model_electra_encoder_layer_7_attention_output_dense_weight = ph['p_model_electra_encoder_layer_7_attention_output_dense_weight']
    p_model_electra_encoder_layer_7_attention_output_dense_bias = ph['p_model_electra_encoder_layer_7_attention_output_dense_bias']
    p_model_electra_encoder_layer_7_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_7_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_7_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_7_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_7_intermediate_dense_weight = ph['p_model_electra_encoder_layer_7_intermediate_dense_weight']
    p_model_electra_encoder_layer_7_intermediate_dense_bias = ph['p_model_electra_encoder_layer_7_intermediate_dense_bias']
    p_model_electra_encoder_layer_7_output_dense_weight = ph['p_model_electra_encoder_layer_7_output_dense_weight']
    p_model_electra_encoder_layer_7_output_dense_bias = ph['p_model_electra_encoder_layer_7_output_dense_bias']
    p_model_electra_encoder_layer_7_output_layernorm_weight = ph['p_model_electra_encoder_layer_7_output_layernorm_weight']
    p_model_electra_encoder_layer_7_output_layernorm_bias = ph['p_model_electra_encoder_layer_7_output_layernorm_bias']
    p_model_electra_encoder_layer_8_attention_self_query_weight = ph['p_model_electra_encoder_layer_8_attention_self_query_weight']
    p_model_electra_encoder_layer_8_attention_self_query_bias = ph['p_model_electra_encoder_layer_8_attention_self_query_bias']
    p_model_electra_encoder_layer_8_attention_self_key_weight = ph['p_model_electra_encoder_layer_8_attention_self_key_weight']
    p_model_electra_encoder_layer_8_attention_self_key_bias = ph['p_model_electra_encoder_layer_8_attention_self_key_bias']
    p_model_electra_encoder_layer_8_attention_self_value_weight = ph['p_model_electra_encoder_layer_8_attention_self_value_weight']
    p_model_electra_encoder_layer_8_attention_self_value_bias = ph['p_model_electra_encoder_layer_8_attention_self_value_bias']
    p_model_electra_encoder_layer_8_attention_output_dense_weight = ph['p_model_electra_encoder_layer_8_attention_output_dense_weight']
    p_model_electra_encoder_layer_8_attention_output_dense_bias = ph['p_model_electra_encoder_layer_8_attention_output_dense_bias']
    p_model_electra_encoder_layer_8_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_8_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_8_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_8_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_8_intermediate_dense_weight = ph['p_model_electra_encoder_layer_8_intermediate_dense_weight']
    p_model_electra_encoder_layer_8_intermediate_dense_bias = ph['p_model_electra_encoder_layer_8_intermediate_dense_bias']
    p_model_electra_encoder_layer_8_output_dense_weight = ph['p_model_electra_encoder_layer_8_output_dense_weight']
    p_model_electra_encoder_layer_8_output_dense_bias = ph['p_model_electra_encoder_layer_8_output_dense_bias']
    p_model_electra_encoder_layer_8_output_layernorm_weight = ph['p_model_electra_encoder_layer_8_output_layernorm_weight']
    p_model_electra_encoder_layer_8_output_layernorm_bias = ph['p_model_electra_encoder_layer_8_output_layernorm_bias']
    p_model_electra_encoder_layer_9_attention_self_query_weight = ph['p_model_electra_encoder_layer_9_attention_self_query_weight']
    p_model_electra_encoder_layer_9_attention_self_query_bias = ph['p_model_electra_encoder_layer_9_attention_self_query_bias']
    p_model_electra_encoder_layer_9_attention_self_key_weight = ph['p_model_electra_encoder_layer_9_attention_self_key_weight']
    p_model_electra_encoder_layer_9_attention_self_key_bias = ph['p_model_electra_encoder_layer_9_attention_self_key_bias']
    p_model_electra_encoder_layer_9_attention_self_value_weight = ph['p_model_electra_encoder_layer_9_attention_self_value_weight']
    p_model_electra_encoder_layer_9_attention_self_value_bias = ph['p_model_electra_encoder_layer_9_attention_self_value_bias']
    p_model_electra_encoder_layer_9_attention_output_dense_weight = ph['p_model_electra_encoder_layer_9_attention_output_dense_weight']
    p_model_electra_encoder_layer_9_attention_output_dense_bias = ph['p_model_electra_encoder_layer_9_attention_output_dense_bias']
    p_model_electra_encoder_layer_9_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_9_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_9_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_9_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_9_intermediate_dense_weight = ph['p_model_electra_encoder_layer_9_intermediate_dense_weight']
    p_model_electra_encoder_layer_9_intermediate_dense_bias = ph['p_model_electra_encoder_layer_9_intermediate_dense_bias']
    p_model_electra_encoder_layer_9_output_dense_weight = ph['p_model_electra_encoder_layer_9_output_dense_weight']
    p_model_electra_encoder_layer_9_output_dense_bias = ph['p_model_electra_encoder_layer_9_output_dense_bias']
    p_model_electra_encoder_layer_9_output_layernorm_weight = ph['p_model_electra_encoder_layer_9_output_layernorm_weight']
    p_model_electra_encoder_layer_9_output_layernorm_bias = ph['p_model_electra_encoder_layer_9_output_layernorm_bias']
    p_model_electra_encoder_layer_10_attention_self_query_weight = ph['p_model_electra_encoder_layer_10_attention_self_query_weight']
    p_model_electra_encoder_layer_10_attention_self_query_bias = ph['p_model_electra_encoder_layer_10_attention_self_query_bias']
    p_model_electra_encoder_layer_10_attention_self_key_weight = ph['p_model_electra_encoder_layer_10_attention_self_key_weight']
    p_model_electra_encoder_layer_10_attention_self_key_bias = ph['p_model_electra_encoder_layer_10_attention_self_key_bias']
    p_model_electra_encoder_layer_10_attention_self_value_weight = ph['p_model_electra_encoder_layer_10_attention_self_value_weight']
    p_model_electra_encoder_layer_10_attention_self_value_bias = ph['p_model_electra_encoder_layer_10_attention_self_value_bias']
    p_model_electra_encoder_layer_10_attention_output_dense_weight = ph['p_model_electra_encoder_layer_10_attention_output_dense_weight']
    p_model_electra_encoder_layer_10_attention_output_dense_bias = ph['p_model_electra_encoder_layer_10_attention_output_dense_bias']
    p_model_electra_encoder_layer_10_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_10_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_10_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_10_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_10_intermediate_dense_weight = ph['p_model_electra_encoder_layer_10_intermediate_dense_weight']
    p_model_electra_encoder_layer_10_intermediate_dense_bias = ph['p_model_electra_encoder_layer_10_intermediate_dense_bias']
    p_model_electra_encoder_layer_10_output_dense_weight = ph['p_model_electra_encoder_layer_10_output_dense_weight']
    p_model_electra_encoder_layer_10_output_dense_bias = ph['p_model_electra_encoder_layer_10_output_dense_bias']
    p_model_electra_encoder_layer_10_output_layernorm_weight = ph['p_model_electra_encoder_layer_10_output_layernorm_weight']
    p_model_electra_encoder_layer_10_output_layernorm_bias = ph['p_model_electra_encoder_layer_10_output_layernorm_bias']
    p_model_electra_encoder_layer_11_attention_self_query_weight = ph['p_model_electra_encoder_layer_11_attention_self_query_weight']
    p_model_electra_encoder_layer_11_attention_self_query_bias = ph['p_model_electra_encoder_layer_11_attention_self_query_bias']
    p_model_electra_encoder_layer_11_attention_self_key_weight = ph['p_model_electra_encoder_layer_11_attention_self_key_weight']
    p_model_electra_encoder_layer_11_attention_self_key_bias = ph['p_model_electra_encoder_layer_11_attention_self_key_bias']
    p_model_electra_encoder_layer_11_attention_self_value_weight = ph['p_model_electra_encoder_layer_11_attention_self_value_weight']
    p_model_electra_encoder_layer_11_attention_self_value_bias = ph['p_model_electra_encoder_layer_11_attention_self_value_bias']
    p_model_electra_encoder_layer_11_attention_output_dense_weight = ph['p_model_electra_encoder_layer_11_attention_output_dense_weight']
    p_model_electra_encoder_layer_11_attention_output_dense_bias = ph['p_model_electra_encoder_layer_11_attention_output_dense_bias']
    p_model_electra_encoder_layer_11_attention_output_layernorm_weight = ph['p_model_electra_encoder_layer_11_attention_output_layernorm_weight']
    p_model_electra_encoder_layer_11_attention_output_layernorm_bias = ph['p_model_electra_encoder_layer_11_attention_output_layernorm_bias']
    p_model_electra_encoder_layer_11_intermediate_dense_weight = ph['p_model_electra_encoder_layer_11_intermediate_dense_weight']
    p_model_electra_encoder_layer_11_intermediate_dense_bias = ph['p_model_electra_encoder_layer_11_intermediate_dense_bias']
    p_model_electra_encoder_layer_11_output_dense_weight = ph['p_model_electra_encoder_layer_11_output_dense_weight']
    p_model_electra_encoder_layer_11_output_dense_bias = ph['p_model_electra_encoder_layer_11_output_dense_bias']
    p_model_electra_encoder_layer_11_output_layernorm_weight = ph['p_model_electra_encoder_layer_11_output_layernorm_weight']
    p_model_electra_encoder_layer_11_output_layernorm_bias = ph['p_model_electra_encoder_layer_11_output_layernorm_bias']
    p_model_generator_predictions_dense_weight = ph['p_model_generator_predictions_dense_weight']
    p_model_generator_predictions_dense_bias = ph['p_model_generator_predictions_dense_bias']
    p_model_generator_predictions_layernorm_weight = ph['p_model_generator_predictions_layernorm_weight']
    p_model_generator_predictions_layernorm_bias = ph['p_model_generator_predictions_layernorm_bias']
    p_model_generator_lm_head_weight = ph['p_model_generator_lm_head_weight']
    p_model_generator_lm_head_bias = ph['p_model_generator_lm_head_bias']
    b_model_electra_embeddings_token_type_ids = ph['b_model_electra_embeddings_token_type_ids']
    b_model_electra_embeddings_position_ids = ph['b_model_electra_embeddings_position_ids']
    x = ph['x']
    ones = torch.ops.aten.ones.default([1, 511], device=device(type='cuda', index=0), pin_memory=False)
    slice_1 = torch.ops.aten.slice.Tensor(b_model_electra_embeddings_token_type_ids, 0, 0, 9223372036854775807)
    slice_2 = torch.ops.aten.slice.Tensor(slice_1, 1, 0, 511)
    expand = torch.ops.aten.expand.default(slice_2, [1, 511])
    slice_3 = torch.ops.aten.slice.Tensor(ones, 0, 0, 9223372036854775807)
    unsqueeze = torch.ops.aten.unsqueeze.default(slice_3, 1)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, 2)
    slice_4 = torch.ops.aten.slice.Tensor(unsqueeze_1, 3, 0, 9223372036854775807)
    to = torch.ops.aten.to.dtype(slice_4, torch.float32)
    rsub = torch.ops.aten.rsub.Scalar(to, 1.0)
    mul = torch.ops.aten.mul.Tensor(rsub, -3.4028234663852886e+38)
    slice_5 = torch.ops.aten.slice.Tensor(b_model_electra_embeddings_position_ids, 0, 0, 9223372036854775807)
    slice_6 = torch.ops.aten.slice.Tensor(slice_5, 1, 0, 511)
    embedding = torch.ops.aten.embedding.default(p_model_generator_lm_head_weight, x, 0)
    embedding_1 = torch.ops.aten.embedding.default(p_model_electra_embeddings_token_type_embeddings_weight, expand)
    add = torch.ops.aten.add.Tensor(embedding, embedding_1)
    embedding_2 = torch.ops.aten.embedding.default(p_model_electra_embeddings_position_embeddings_weight, slice_6)
    add_ = torch.ops.aten.add_.Tensor(add, embedding_2)
    layer_norm = torch.ops.aten.layer_norm.default(add_, [128], p_model_electra_embeddings_layernorm_weight, p_model_electra_embeddings_layernorm_bias, 1e-12)
    dropout = torch.ops.aten.dropout.default(layer_norm, 0.1, False)
    linear = torch.ops.aten.linear.default(dropout, p_model_electra_embeddings_project_weight, p_model_electra_embeddings_project_bias)
    linear_1 = torch.ops.aten.linear.default(linear, p_model_electra_encoder_layer_0_attention_self_query_weight, p_model_electra_encoder_layer_0_attention_self_query_bias)
    linear_2 = torch.ops.aten.linear.default(linear, p_model_electra_encoder_layer_0_attention_self_key_weight, p_model_electra_encoder_layer_0_attention_self_key_bias)
    view = torch.ops.aten.view.default(linear_2, [1, 511, 4, 64])
    permute = torch.ops.aten.permute.default(view, [0, 2, 1, 3])
    linear_3 = torch.ops.aten.linear.default(linear, p_model_electra_encoder_layer_0_attention_self_value_weight, p_model_electra_encoder_layer_0_attention_self_value_bias)
    view_1 = torch.ops.aten.view.default(linear_3, [1, 511, 4, 64])
    permute_1 = torch.ops.aten.permute.default(view_1, [0, 2, 1, 3])
    view_2 = torch.ops.aten.view.default(linear_1, [1, 511, 4, 64])
    permute_2 = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3])
    transpose = torch.ops.aten.transpose.int(permute, -1, -2)
    matmul = torch.ops.aten.matmul.default(permute_2, transpose)
    div = torch.ops.aten.div.Tensor(matmul, 8.0)
    add_1 = torch.ops.aten.add.Tensor(div, mul)
    softmax = torch.ops.aten.softmax.int(add_1, -1)
    dropout_1 = torch.ops.aten.dropout.default(softmax, 0.1, False)
    matmul_1 = torch.ops.aten.matmul.default(dropout_1, permute_1)
    permute_3 = torch.ops.aten.permute.default(matmul_1, [0, 2, 1, 3])
    contiguous = torch.ops.aten.contiguous.default(permute_3)
    view_3 = torch.ops.aten.view.default(contiguous, [1, 511, 256])
    linear_4 = torch.ops.aten.linear.default(view_3, p_model_electra_encoder_layer_0_attention_output_dense_weight, p_model_electra_encoder_layer_0_attention_output_dense_bias)
    dropout_2 = torch.ops.aten.dropout.default(linear_4, 0.1, False)
    add_2 = torch.ops.aten.add.Tensor(dropout_2, linear)
    layer_norm_1 = torch.ops.aten.layer_norm.default(add_2, [256], p_model_electra_encoder_layer_0_attention_output_layernorm_weight, p_model_electra_encoder_layer_0_attention_output_layernorm_bias, 1e-12)
    linear_5 = torch.ops.aten.linear.default(layer_norm_1, p_model_electra_encoder_layer_0_intermediate_dense_weight, p_model_electra_encoder_layer_0_intermediate_dense_bias)
    gelu = torch.ops.aten.gelu.default(linear_5)
    linear_6 = torch.ops.aten.linear.default(gelu, p_model_electra_encoder_layer_0_output_dense_weight, p_model_electra_encoder_layer_0_output_dense_bias)
    dropout_3 = torch.ops.aten.dropout.default(linear_6, 0.1, False)
    add_3 = torch.ops.aten.add.Tensor(dropout_3, layer_norm_1)
    layer_norm_2 = torch.ops.aten.layer_norm.default(add_3, [256], p_model_electra_encoder_layer_0_output_layernorm_weight, p_model_electra_encoder_layer_0_output_layernorm_bias, 1e-12)
    linear_7 = torch.ops.aten.linear.default(layer_norm_2, p_model_electra_encoder_layer_1_attention_self_query_weight, p_model_electra_encoder_layer_1_attention_self_query_bias)
    linear_8 = torch.ops.aten.linear.default(layer_norm_2, p_model_electra_encoder_layer_1_attention_self_key_weight, p_model_electra_encoder_layer_1_attention_self_key_bias)
    view_4 = torch.ops.aten.view.default(linear_8, [1, 511, 4, 64])
    permute_4 = torch.ops.aten.permute.default(view_4, [0, 2, 1, 3])
    linear_9 = torch.ops.aten.linear.default(layer_norm_2, p_model_electra_encoder_layer_1_attention_self_value_weight, p_model_electra_encoder_layer_1_attention_self_value_bias)
    view_5 = torch.ops.aten.view.default(linear_9, [1, 511, 4, 64])
    permute_5 = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3])
    view_6 = torch.ops.aten.view.default(linear_7, [1, 511, 4, 64])
    permute_6 = torch.ops.aten.permute.default(view_6, [0, 2, 1, 3])
    transpose_1 = torch.ops.aten.transpose.int(permute_4, -1, -2)
    matmul_2 = torch.ops.aten.matmul.default(permute_6, transpose_1)
    div_1 = torch.ops.aten.div.Tensor(matmul_2, 8.0)
    add_4 = torch.ops.aten.add.Tensor(div_1, mul)
    softmax_1 = torch.ops.aten.softmax.int(add_4, -1)
    dropout_4 = torch.ops.aten.dropout.default(softmax_1, 0.1, False)
    matmul_3 = torch.ops.aten.matmul.default(dropout_4, permute_5)
    permute_7 = torch.ops.aten.permute.default(matmul_3, [0, 2, 1, 3])
    contiguous_1 = torch.ops.aten.contiguous.default(permute_7)
    view_7 = torch.ops.aten.view.default(contiguous_1, [1, 511, 256])
    linear_10 = torch.ops.aten.linear.default(view_7, p_model_electra_encoder_layer_1_attention_output_dense_weight, p_model_electra_encoder_layer_1_attention_output_dense_bias)
    dropout_5 = torch.ops.aten.dropout.default(linear_10, 0.1, False)
    add_5 = torch.ops.aten.add.Tensor(dropout_5, layer_norm_2)
    layer_norm_3 = torch.ops.aten.layer_norm.default(add_5, [256], p_model_electra_encoder_layer_1_attention_output_layernorm_weight, p_model_electra_encoder_layer_1_attention_output_layernorm_bias, 1e-12)
    linear_11 = torch.ops.aten.linear.default(layer_norm_3, p_model_electra_encoder_layer_1_intermediate_dense_weight, p_model_electra_encoder_layer_1_intermediate_dense_bias)
    gelu_1 = torch.ops.aten.gelu.default(linear_11)
    linear_12 = torch.ops.aten.linear.default(gelu_1, p_model_electra_encoder_layer_1_output_dense_weight, p_model_electra_encoder_layer_1_output_dense_bias)
    dropout_6 = torch.ops.aten.dropout.default(linear_12, 0.1, False)
    add_6 = torch.ops.aten.add.Tensor(dropout_6, layer_norm_3)
    layer_norm_4 = torch.ops.aten.layer_norm.default(add_6, [256], p_model_electra_encoder_layer_1_output_layernorm_weight, p_model_electra_encoder_layer_1_output_layernorm_bias, 1e-12)
    linear_13 = torch.ops.aten.linear.default(layer_norm_4, p_model_electra_encoder_layer_2_attention_self_query_weight, p_model_electra_encoder_layer_2_attention_self_query_bias)
    linear_14 = torch.ops.aten.linear.default(layer_norm_4, p_model_electra_encoder_layer_2_attention_self_key_weight, p_model_electra_encoder_layer_2_attention_self_key_bias)
    view_8 = torch.ops.aten.view.default(linear_14, [1, 511, 4, 64])
    permute_8 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3])
    linear_15 = torch.ops.aten.linear.default(layer_norm_4, p_model_electra_encoder_layer_2_attention_self_value_weight, p_model_electra_encoder_layer_2_attention_self_value_bias)
    view_9 = torch.ops.aten.view.default(linear_15, [1, 511, 4, 64])
    permute_9 = torch.ops.aten.permute.default(view_9, [0, 2, 1, 3])
    view_10 = torch.ops.aten.view.default(linear_13, [1, 511, 4, 64])
    permute_10 = torch.ops.aten.permute.default(view_10, [0, 2, 1, 3])
    transpose_2 = torch.ops.aten.transpose.int(permute_8, -1, -2)
    matmul_4 = torch.ops.aten.matmul.default(permute_10, transpose_2)
    div_2 = torch.ops.aten.div.Tensor(matmul_4, 8.0)
    add_7 = torch.ops.aten.add.Tensor(div_2, mul)
    softmax_2 = torch.ops.aten.softmax.int(add_7, -1)
    dropout_7 = torch.ops.aten.dropout.default(softmax_2, 0.1, False)
    matmul_5 = torch.ops.aten.matmul.default(dropout_7, permute_9)
    permute_11 = torch.ops.aten.permute.default(matmul_5, [0, 2, 1, 3])
    contiguous_2 = torch.ops.aten.contiguous.default(permute_11)
    view_11 = torch.ops.aten.view.default(contiguous_2, [1, 511, 256])
    linear_16 = torch.ops.aten.linear.default(view_11, p_model_electra_encoder_layer_2_attention_output_dense_weight, p_model_electra_encoder_layer_2_attention_output_dense_bias)
    dropout_8 = torch.ops.aten.dropout.default(linear_16, 0.1, False)
    add_8 = torch.ops.aten.add.Tensor(dropout_8, layer_norm_4)
    layer_norm_5 = torch.ops.aten.layer_norm.default(add_8, [256], p_model_electra_encoder_layer_2_attention_output_layernorm_weight, p_model_electra_encoder_layer_2_attention_output_layernorm_bias, 1e-12)
    linear_17 = torch.ops.aten.linear.default(layer_norm_5, p_model_electra_encoder_layer_2_intermediate_dense_weight, p_model_electra_encoder_layer_2_intermediate_dense_bias)
    gelu_2 = torch.ops.aten.gelu.default(linear_17)
    linear_18 = torch.ops.aten.linear.default(gelu_2, p_model_electra_encoder_layer_2_output_dense_weight, p_model_electra_encoder_layer_2_output_dense_bias)
    dropout_9 = torch.ops.aten.dropout.default(linear_18, 0.1, False)
    add_9 = torch.ops.aten.add.Tensor(dropout_9, layer_norm_5)
    layer_norm_6 = torch.ops.aten.layer_norm.default(add_9, [256], p_model_electra_encoder_layer_2_output_layernorm_weight, p_model_electra_encoder_layer_2_output_layernorm_bias, 1e-12)
    linear_19 = torch.ops.aten.linear.default(layer_norm_6, p_model_electra_encoder_layer_3_attention_self_query_weight, p_model_electra_encoder_layer_3_attention_self_query_bias)
    linear_20 = torch.ops.aten.linear.default(layer_norm_6, p_model_electra_encoder_layer_3_attention_self_key_weight, p_model_electra_encoder_layer_3_attention_self_key_bias)
    view_12 = torch.ops.aten.view.default(linear_20, [1, 511, 4, 64])
    permute_12 = torch.ops.aten.permute.default(view_12, [0, 2, 1, 3])
    linear_21 = torch.ops.aten.linear.default(layer_norm_6, p_model_electra_encoder_layer_3_attention_self_value_weight, p_model_electra_encoder_layer_3_attention_self_value_bias)
    view_13 = torch.ops.aten.view.default(linear_21, [1, 511, 4, 64])
    permute_13 = torch.ops.aten.permute.default(view_13, [0, 2, 1, 3])
    view_14 = torch.ops.aten.view.default(linear_19, [1, 511, 4, 64])
    permute_14 = torch.ops.aten.permute.default(view_14, [0, 2, 1, 3])
    transpose_3 = torch.ops.aten.transpose.int(permute_12, -1, -2)
    matmul_6 = torch.ops.aten.matmul.default(permute_14, transpose_3)
    div_3 = torch.ops.aten.div.Tensor(matmul_6, 8.0)
    add_10 = torch.ops.aten.add.Tensor(div_3, mul)
    softmax_3 = torch.ops.aten.softmax.int(add_10, -1)
    dropout_10 = torch.ops.aten.dropout.default(softmax_3, 0.1, False)
    matmul_7 = torch.ops.aten.matmul.default(dropout_10, permute_13)
    permute_15 = torch.ops.aten.permute.default(matmul_7, [0, 2, 1, 3])
    contiguous_3 = torch.ops.aten.contiguous.default(permute_15)
    view_15 = torch.ops.aten.view.default(contiguous_3, [1, 511, 256])
    linear_22 = torch.ops.aten.linear.default(view_15, p_model_electra_encoder_layer_3_attention_output_dense_weight, p_model_electra_encoder_layer_3_attention_output_dense_bias)
    dropout_11 = torch.ops.aten.dropout.default(linear_22, 0.1, False)
    add_11 = torch.ops.aten.add.Tensor(dropout_11, layer_norm_6)
    layer_norm_7 = torch.ops.aten.layer_norm.default(add_11, [256], p_model_electra_encoder_layer_3_attention_output_layernorm_weight, p_model_electra_encoder_layer_3_attention_output_layernorm_bias, 1e-12)
    linear_23 = torch.ops.aten.linear.default(layer_norm_7, p_model_electra_encoder_layer_3_intermediate_dense_weight, p_model_electra_encoder_layer_3_intermediate_dense_bias)
    gelu_3 = torch.ops.aten.gelu.default(linear_23)
    linear_24 = torch.ops.aten.linear.default(gelu_3, p_model_electra_encoder_layer_3_output_dense_weight, p_model_electra_encoder_layer_3_output_dense_bias)
    dropout_12 = torch.ops.aten.dropout.default(linear_24, 0.1, False)
    add_12 = torch.ops.aten.add.Tensor(dropout_12, layer_norm_7)
    layer_norm_8 = torch.ops.aten.layer_norm.default(add_12, [256], p_model_electra_encoder_layer_3_output_layernorm_weight, p_model_electra_encoder_layer_3_output_layernorm_bias, 1e-12)
    linear_25 = torch.ops.aten.linear.default(layer_norm_8, p_model_electra_encoder_layer_4_attention_self_query_weight, p_model_electra_encoder_layer_4_attention_self_query_bias)
    linear_26 = torch.ops.aten.linear.default(layer_norm_8, p_model_electra_encoder_layer_4_attention_self_key_weight, p_model_electra_encoder_layer_4_attention_self_key_bias)
    view_16 = torch.ops.aten.view.default(linear_26, [1, 511, 4, 64])
    permute_16 = torch.ops.aten.permute.default(view_16, [0, 2, 1, 3])
    linear_27 = torch.ops.aten.linear.default(layer_norm_8, p_model_electra_encoder_layer_4_attention_self_value_weight, p_model_electra_encoder_layer_4_attention_self_value_bias)
    view_17 = torch.ops.aten.view.default(linear_27, [1, 511, 4, 64])
    permute_17 = torch.ops.aten.permute.default(view_17, [0, 2, 1, 3])
    view_18 = torch.ops.aten.view.default(linear_25, [1, 511, 4, 64])
    permute_18 = torch.ops.aten.permute.default(view_18, [0, 2, 1, 3])
    transpose_4 = torch.ops.aten.transpose.int(permute_16, -1, -2)
    matmul_8 = torch.ops.aten.matmul.default(permute_18, transpose_4)
    div_4 = torch.ops.aten.div.Tensor(matmul_8, 8.0)
    add_13 = torch.ops.aten.add.Tensor(div_4, mul)
    softmax_4 = torch.ops.aten.softmax.int(add_13, -1)
    dropout_13 = torch.ops.aten.dropout.default(softmax_4, 0.1, False)
    matmul_9 = torch.ops.aten.matmul.default(dropout_13, permute_17)
    permute_19 = torch.ops.aten.permute.default(matmul_9, [0, 2, 1, 3])
    contiguous_4 = torch.ops.aten.contiguous.default(permute_19)
    view_19 = torch.ops.aten.view.default(contiguous_4, [1, 511, 256])
    linear_28 = torch.ops.aten.linear.default(view_19, p_model_electra_encoder_layer_4_attention_output_dense_weight, p_model_electra_encoder_layer_4_attention_output_dense_bias)
    dropout_14 = torch.ops.aten.dropout.default(linear_28, 0.1, False)
    add_14 = torch.ops.aten.add.Tensor(dropout_14, layer_norm_8)
    layer_norm_9 = torch.ops.aten.layer_norm.default(add_14, [256], p_model_electra_encoder_layer_4_attention_output_layernorm_weight, p_model_electra_encoder_layer_4_attention_output_layernorm_bias, 1e-12)
    linear_29 = torch.ops.aten.linear.default(layer_norm_9, p_model_electra_encoder_layer_4_intermediate_dense_weight, p_model_electra_encoder_layer_4_intermediate_dense_bias)
    gelu_4 = torch.ops.aten.gelu.default(linear_29)
    linear_30 = torch.ops.aten.linear.default(gelu_4, p_model_electra_encoder_layer_4_output_dense_weight, p_model_electra_encoder_layer_4_output_dense_bias)
    dropout_15 = torch.ops.aten.dropout.default(linear_30, 0.1, False)
    add_15 = torch.ops.aten.add.Tensor(dropout_15, layer_norm_9)
    layer_norm_10 = torch.ops.aten.layer_norm.default(add_15, [256], p_model_electra_encoder_layer_4_output_layernorm_weight, p_model_electra_encoder_layer_4_output_layernorm_bias, 1e-12)
    linear_31 = torch.ops.aten.linear.default(layer_norm_10, p_model_electra_encoder_layer_5_attention_self_query_weight, p_model_electra_encoder_layer_5_attention_self_query_bias)
    linear_32 = torch.ops.aten.linear.default(layer_norm_10, p_model_electra_encoder_layer_5_attention_self_key_weight, p_model_electra_encoder_layer_5_attention_self_key_bias)
    view_20 = torch.ops.aten.view.default(linear_32, [1, 511, 4, 64])
    permute_20 = torch.ops.aten.permute.default(view_20, [0, 2, 1, 3])
    linear_33 = torch.ops.aten.linear.default(layer_norm_10, p_model_electra_encoder_layer_5_attention_self_value_weight, p_model_electra_encoder_layer_5_attention_self_value_bias)
    view_21 = torch.ops.aten.view.default(linear_33, [1, 511, 4, 64])
    permute_21 = torch.ops.aten.permute.default(view_21, [0, 2, 1, 3])
    view_22 = torch.ops.aten.view.default(linear_31, [1, 511, 4, 64])
    permute_22 = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3])
    transpose_5 = torch.ops.aten.transpose.int(permute_20, -1, -2)
    matmul_10 = torch.ops.aten.matmul.default(permute_22, transpose_5)
    div_5 = torch.ops.aten.div.Tensor(matmul_10, 8.0)
    add_16 = torch.ops.aten.add.Tensor(div_5, mul)
    softmax_5 = torch.ops.aten.softmax.int(add_16, -1)
    dropout_16 = torch.ops.aten.dropout.default(softmax_5, 0.1, False)
    matmul_11 = torch.ops.aten.matmul.default(dropout_16, permute_21)
    permute_23 = torch.ops.aten.permute.default(matmul_11, [0, 2, 1, 3])
    contiguous_5 = torch.ops.aten.contiguous.default(permute_23)
    view_23 = torch.ops.aten.view.default(contiguous_5, [1, 511, 256])
    linear_34 = torch.ops.aten.linear.default(view_23, p_model_electra_encoder_layer_5_attention_output_dense_weight, p_model_electra_encoder_layer_5_attention_output_dense_bias)
    dropout_17 = torch.ops.aten.dropout.default(linear_34, 0.1, False)
    add_17 = torch.ops.aten.add.Tensor(dropout_17, layer_norm_10)
    layer_norm_11 = torch.ops.aten.layer_norm.default(add_17, [256], p_model_electra_encoder_layer_5_attention_output_layernorm_weight, p_model_electra_encoder_layer_5_attention_output_layernorm_bias, 1e-12)
    linear_35 = torch.ops.aten.linear.default(layer_norm_11, p_model_electra_encoder_layer_5_intermediate_dense_weight, p_model_electra_encoder_layer_5_intermediate_dense_bias)
    gelu_5 = torch.ops.aten.gelu.default(linear_35)
    linear_36 = torch.ops.aten.linear.default(gelu_5, p_model_electra_encoder_layer_5_output_dense_weight, p_model_electra_encoder_layer_5_output_dense_bias)
    dropout_18 = torch.ops.aten.dropout.default(linear_36, 0.1, False)
    add_18 = torch.ops.aten.add.Tensor(dropout_18, layer_norm_11)
    layer_norm_12 = torch.ops.aten.layer_norm.default(add_18, [256], p_model_electra_encoder_layer_5_output_layernorm_weight, p_model_electra_encoder_layer_5_output_layernorm_bias, 1e-12)
    linear_37 = torch.ops.aten.linear.default(layer_norm_12, p_model_electra_encoder_layer_6_attention_self_query_weight, p_model_electra_encoder_layer_6_attention_self_query_bias)
    linear_38 = torch.ops.aten.linear.default(layer_norm_12, p_model_electra_encoder_layer_6_attention_self_key_weight, p_model_electra_encoder_layer_6_attention_self_key_bias)
    view_24 = torch.ops.aten.view.default(linear_38, [1, 511, 4, 64])
    permute_24 = torch.ops.aten.permute.default(view_24, [0, 2, 1, 3])
    linear_39 = torch.ops.aten.linear.default(layer_norm_12, p_model_electra_encoder_layer_6_attention_self_value_weight, p_model_electra_encoder_layer_6_attention_self_value_bias)
    view_25 = torch.ops.aten.view.default(linear_39, [1, 511, 4, 64])
    permute_25 = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3])
    view_26 = torch.ops.aten.view.default(linear_37, [1, 511, 4, 64])
    permute_26 = torch.ops.aten.permute.default(view_26, [0, 2, 1, 3])
    transpose_6 = torch.ops.aten.transpose.int(permute_24, -1, -2)
    matmul_12 = torch.ops.aten.matmul.default(permute_26, transpose_6)
    div_6 = torch.ops.aten.div.Tensor(matmul_12, 8.0)
    add_19 = torch.ops.aten.add.Tensor(div_6, mul)
    softmax_6 = torch.ops.aten.softmax.int(add_19, -1)
    dropout_19 = torch.ops.aten.dropout.default(softmax_6, 0.1, False)
    matmul_13 = torch.ops.aten.matmul.default(dropout_19, permute_25)
    permute_27 = torch.ops.aten.permute.default(matmul_13, [0, 2, 1, 3])
    contiguous_6 = torch.ops.aten.contiguous.default(permute_27)
    view_27 = torch.ops.aten.view.default(contiguous_6, [1, 511, 256])
    linear_40 = torch.ops.aten.linear.default(view_27, p_model_electra_encoder_layer_6_attention_output_dense_weight, p_model_electra_encoder_layer_6_attention_output_dense_bias)
    dropout_20 = torch.ops.aten.dropout.default(linear_40, 0.1, False)
    add_20 = torch.ops.aten.add.Tensor(dropout_20, layer_norm_12)
    layer_norm_13 = torch.ops.aten.layer_norm.default(add_20, [256], p_model_electra_encoder_layer_6_attention_output_layernorm_weight, p_model_electra_encoder_layer_6_attention_output_layernorm_bias, 1e-12)
    linear_41 = torch.ops.aten.linear.default(layer_norm_13, p_model_electra_encoder_layer_6_intermediate_dense_weight, p_model_electra_encoder_layer_6_intermediate_dense_bias)
    gelu_6 = torch.ops.aten.gelu.default(linear_41)
    linear_42 = torch.ops.aten.linear.default(gelu_6, p_model_electra_encoder_layer_6_output_dense_weight, p_model_electra_encoder_layer_6_output_dense_bias)
    dropout_21 = torch.ops.aten.dropout.default(linear_42, 0.1, False)
    add_21 = torch.ops.aten.add.Tensor(dropout_21, layer_norm_13)
    layer_norm_14 = torch.ops.aten.layer_norm.default(add_21, [256], p_model_electra_encoder_layer_6_output_layernorm_weight, p_model_electra_encoder_layer_6_output_layernorm_bias, 1e-12)
    linear_43 = torch.ops.aten.linear.default(layer_norm_14, p_model_electra_encoder_layer_7_attention_self_query_weight, p_model_electra_encoder_layer_7_attention_self_query_bias)
    linear_44 = torch.ops.aten.linear.default(layer_norm_14, p_model_electra_encoder_layer_7_attention_self_key_weight, p_model_electra_encoder_layer_7_attention_self_key_bias)
    view_28 = torch.ops.aten.view.default(linear_44, [1, 511, 4, 64])
    permute_28 = torch.ops.aten.permute.default(view_28, [0, 2, 1, 3])
    linear_45 = torch.ops.aten.linear.default(layer_norm_14, p_model_electra_encoder_layer_7_attention_self_value_weight, p_model_electra_encoder_layer_7_attention_self_value_bias)
    view_29 = torch.ops.aten.view.default(linear_45, [1, 511, 4, 64])
    permute_29 = torch.ops.aten.permute.default(view_29, [0, 2, 1, 3])
    view_30 = torch.ops.aten.view.default(linear_43, [1, 511, 4, 64])
    permute_30 = torch.ops.aten.permute.default(view_30, [0, 2, 1, 3])
    transpose_7 = torch.ops.aten.transpose.int(permute_28, -1, -2)
    matmul_14 = torch.ops.aten.matmul.default(permute_30, transpose_7)
    div_7 = torch.ops.aten.div.Tensor(matmul_14, 8.0)
    add_22 = torch.ops.aten.add.Tensor(div_7, mul)
    softmax_7 = torch.ops.aten.softmax.int(add_22, -1)
    dropout_22 = torch.ops.aten.dropout.default(softmax_7, 0.1, False)
    matmul_15 = torch.ops.aten.matmul.default(dropout_22, permute_29)
    permute_31 = torch.ops.aten.permute.default(matmul_15, [0, 2, 1, 3])
    contiguous_7 = torch.ops.aten.contiguous.default(permute_31)
    view_31 = torch.ops.aten.view.default(contiguous_7, [1, 511, 256])
    linear_46 = torch.ops.aten.linear.default(view_31, p_model_electra_encoder_layer_7_attention_output_dense_weight, p_model_electra_encoder_layer_7_attention_output_dense_bias)
    dropout_23 = torch.ops.aten.dropout.default(linear_46, 0.1, False)
    add_23 = torch.ops.aten.add.Tensor(dropout_23, layer_norm_14)
    layer_norm_15 = torch.ops.aten.layer_norm.default(add_23, [256], p_model_electra_encoder_layer_7_attention_output_layernorm_weight, p_model_electra_encoder_layer_7_attention_output_layernorm_bias, 1e-12)
    linear_47 = torch.ops.aten.linear.default(layer_norm_15, p_model_electra_encoder_layer_7_intermediate_dense_weight, p_model_electra_encoder_layer_7_intermediate_dense_bias)
    gelu_7 = torch.ops.aten.gelu.default(linear_47)
    linear_48 = torch.ops.aten.linear.default(gelu_7, p_model_electra_encoder_layer_7_output_dense_weight, p_model_electra_encoder_layer_7_output_dense_bias)
    dropout_24 = torch.ops.aten.dropout.default(linear_48, 0.1, False)
    add_24 = torch.ops.aten.add.Tensor(dropout_24, layer_norm_15)
    layer_norm_16 = torch.ops.aten.layer_norm.default(add_24, [256], p_model_electra_encoder_layer_7_output_layernorm_weight, p_model_electra_encoder_layer_7_output_layernorm_bias, 1e-12)
    linear_49 = torch.ops.aten.linear.default(layer_norm_16, p_model_electra_encoder_layer_8_attention_self_query_weight, p_model_electra_encoder_layer_8_attention_self_query_bias)
    linear_50 = torch.ops.aten.linear.default(layer_norm_16, p_model_electra_encoder_layer_8_attention_self_key_weight, p_model_electra_encoder_layer_8_attention_self_key_bias)
    view_32 = torch.ops.aten.view.default(linear_50, [1, 511, 4, 64])
    permute_32 = torch.ops.aten.permute.default(view_32, [0, 2, 1, 3])
    linear_51 = torch.ops.aten.linear.default(layer_norm_16, p_model_electra_encoder_layer_8_attention_self_value_weight, p_model_electra_encoder_layer_8_attention_self_value_bias)
    view_33 = torch.ops.aten.view.default(linear_51, [1, 511, 4, 64])
    permute_33 = torch.ops.aten.permute.default(view_33, [0, 2, 1, 3])
    view_34 = torch.ops.aten.view.default(linear_49, [1, 511, 4, 64])
    permute_34 = torch.ops.aten.permute.default(view_34, [0, 2, 1, 3])
    transpose_8 = torch.ops.aten.transpose.int(permute_32, -1, -2)
    matmul_16 = torch.ops.aten.matmul.default(permute_34, transpose_8)
    div_8 = torch.ops.aten.div.Tensor(matmul_16, 8.0)
    add_25 = torch.ops.aten.add.Tensor(div_8, mul)
    softmax_8 = torch.ops.aten.softmax.int(add_25, -1)
    dropout_25 = torch.ops.aten.dropout.default(softmax_8, 0.1, False)
    matmul_17 = torch.ops.aten.matmul.default(dropout_25, permute_33)
    permute_35 = torch.ops.aten.permute.default(matmul_17, [0, 2, 1, 3])
    contiguous_8 = torch.ops.aten.contiguous.default(permute_35)
    view_35 = torch.ops.aten.view.default(contiguous_8, [1, 511, 256])
    linear_52 = torch.ops.aten.linear.default(view_35, p_model_electra_encoder_layer_8_attention_output_dense_weight, p_model_electra_encoder_layer_8_attention_output_dense_bias)
    dropout_26 = torch.ops.aten.dropout.default(linear_52, 0.1, False)
    add_26 = torch.ops.aten.add.Tensor(dropout_26, layer_norm_16)
    layer_norm_17 = torch.ops.aten.layer_norm.default(add_26, [256], p_model_electra_encoder_layer_8_attention_output_layernorm_weight, p_model_electra_encoder_layer_8_attention_output_layernorm_bias, 1e-12)
    linear_53 = torch.ops.aten.linear.default(layer_norm_17, p_model_electra_encoder_layer_8_intermediate_dense_weight, p_model_electra_encoder_layer_8_intermediate_dense_bias)
    gelu_8 = torch.ops.aten.gelu.default(linear_53)
    linear_54 = torch.ops.aten.linear.default(gelu_8, p_model_electra_encoder_layer_8_output_dense_weight, p_model_electra_encoder_layer_8_output_dense_bias)
    dropout_27 = torch.ops.aten.dropout.default(linear_54, 0.1, False)
    add_27 = torch.ops.aten.add.Tensor(dropout_27, layer_norm_17)
    layer_norm_18 = torch.ops.aten.layer_norm.default(add_27, [256], p_model_electra_encoder_layer_8_output_layernorm_weight, p_model_electra_encoder_layer_8_output_layernorm_bias, 1e-12)
    linear_55 = torch.ops.aten.linear.default(layer_norm_18, p_model_electra_encoder_layer_9_attention_self_query_weight, p_model_electra_encoder_layer_9_attention_self_query_bias)
    linear_56 = torch.ops.aten.linear.default(layer_norm_18, p_model_electra_encoder_layer_9_attention_self_key_weight, p_model_electra_encoder_layer_9_attention_self_key_bias)
    view_36 = torch.ops.aten.view.default(linear_56, [1, 511, 4, 64])
    permute_36 = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3])
    linear_57 = torch.ops.aten.linear.default(layer_norm_18, p_model_electra_encoder_layer_9_attention_self_value_weight, p_model_electra_encoder_layer_9_attention_self_value_bias)
    view_37 = torch.ops.aten.view.default(linear_57, [1, 511, 4, 64])
    permute_37 = torch.ops.aten.permute.default(view_37, [0, 2, 1, 3])
    view_38 = torch.ops.aten.view.default(linear_55, [1, 511, 4, 64])
    permute_38 = torch.ops.aten.permute.default(view_38, [0, 2, 1, 3])
    transpose_9 = torch.ops.aten.transpose.int(permute_36, -1, -2)
    matmul_18 = torch.ops.aten.matmul.default(permute_38, transpose_9)
    div_9 = torch.ops.aten.div.Tensor(matmul_18, 8.0)
    add_28 = torch.ops.aten.add.Tensor(div_9, mul)
    softmax_9 = torch.ops.aten.softmax.int(add_28, -1)
    dropout_28 = torch.ops.aten.dropout.default(softmax_9, 0.1, False)
    matmul_19 = torch.ops.aten.matmul.default(dropout_28, permute_37)
    permute_39 = torch.ops.aten.permute.default(matmul_19, [0, 2, 1, 3])
    contiguous_9 = torch.ops.aten.contiguous.default(permute_39)
    view_39 = torch.ops.aten.view.default(contiguous_9, [1, 511, 256])
    linear_58 = torch.ops.aten.linear.default(view_39, p_model_electra_encoder_layer_9_attention_output_dense_weight, p_model_electra_encoder_layer_9_attention_output_dense_bias)
    dropout_29 = torch.ops.aten.dropout.default(linear_58, 0.1, False)
    add_29 = torch.ops.aten.add.Tensor(dropout_29, layer_norm_18)
    layer_norm_19 = torch.ops.aten.layer_norm.default(add_29, [256], p_model_electra_encoder_layer_9_attention_output_layernorm_weight, p_model_electra_encoder_layer_9_attention_output_layernorm_bias, 1e-12)
    linear_59 = torch.ops.aten.linear.default(layer_norm_19, p_model_electra_encoder_layer_9_intermediate_dense_weight, p_model_electra_encoder_layer_9_intermediate_dense_bias)
    gelu_9 = torch.ops.aten.gelu.default(linear_59)
    linear_60 = torch.ops.aten.linear.default(gelu_9, p_model_electra_encoder_layer_9_output_dense_weight, p_model_electra_encoder_layer_9_output_dense_bias)
    dropout_30 = torch.ops.aten.dropout.default(linear_60, 0.1, False)
    add_30 = torch.ops.aten.add.Tensor(dropout_30, layer_norm_19)
    layer_norm_20 = torch.ops.aten.layer_norm.default(add_30, [256], p_model_electra_encoder_layer_9_output_layernorm_weight, p_model_electra_encoder_layer_9_output_layernorm_bias, 1e-12)
    linear_61 = torch.ops.aten.linear.default(layer_norm_20, p_model_electra_encoder_layer_10_attention_self_query_weight, p_model_electra_encoder_layer_10_attention_self_query_bias)
    linear_62 = torch.ops.aten.linear.default(layer_norm_20, p_model_electra_encoder_layer_10_attention_self_key_weight, p_model_electra_encoder_layer_10_attention_self_key_bias)
    view_40 = torch.ops.aten.view.default(linear_62, [1, 511, 4, 64])
    permute_40 = torch.ops.aten.permute.default(view_40, [0, 2, 1, 3])
    linear_63 = torch.ops.aten.linear.default(layer_norm_20, p_model_electra_encoder_layer_10_attention_self_value_weight, p_model_electra_encoder_layer_10_attention_self_value_bias)
    view_41 = torch.ops.aten.view.default(linear_63, [1, 511, 4, 64])
    permute_41 = torch.ops.aten.permute.default(view_41, [0, 2, 1, 3])
    view_42 = torch.ops.aten.view.default(linear_61, [1, 511, 4, 64])
    permute_42 = torch.ops.aten.permute.default(view_42, [0, 2, 1, 3])
    transpose_10 = torch.ops.aten.transpose.int(permute_40, -1, -2)
    matmul_20 = torch.ops.aten.matmul.default(permute_42, transpose_10)
    div_10 = torch.ops.aten.div.Tensor(matmul_20, 8.0)
    add_31 = torch.ops.aten.add.Tensor(div_10, mul)
    softmax_10 = torch.ops.aten.softmax.int(add_31, -1)
    dropout_31 = torch.ops.aten.dropout.default(softmax_10, 0.1, False)
    matmul_21 = torch.ops.aten.matmul.default(dropout_31, permute_41)
    permute_43 = torch.ops.aten.permute.default(matmul_21, [0, 2, 1, 3])
    contiguous_10 = torch.ops.aten.contiguous.default(permute_43)
    view_43 = torch.ops.aten.view.default(contiguous_10, [1, 511, 256])
    linear_64 = torch.ops.aten.linear.default(view_43, p_model_electra_encoder_layer_10_attention_output_dense_weight, p_model_electra_encoder_layer_10_attention_output_dense_bias)
    dropout_32 = torch.ops.aten.dropout.default(linear_64, 0.1, False)
    add_32 = torch.ops.aten.add.Tensor(dropout_32, layer_norm_20)
    layer_norm_21 = torch.ops.aten.layer_norm.default(add_32, [256], p_model_electra_encoder_layer_10_attention_output_layernorm_weight, p_model_electra_encoder_layer_10_attention_output_layernorm_bias, 1e-12)
    linear_65 = torch.ops.aten.linear.default(layer_norm_21, p_model_electra_encoder_layer_10_intermediate_dense_weight, p_model_electra_encoder_layer_10_intermediate_dense_bias)
    gelu_10 = torch.ops.aten.gelu.default(linear_65)
    linear_66 = torch.ops.aten.linear.default(gelu_10, p_model_electra_encoder_layer_10_output_dense_weight, p_model_electra_encoder_layer_10_output_dense_bias)
    dropout_33 = torch.ops.aten.dropout.default(linear_66, 0.1, False)
    add_33 = torch.ops.aten.add.Tensor(dropout_33, layer_norm_21)
    layer_norm_22 = torch.ops.aten.layer_norm.default(add_33, [256], p_model_electra_encoder_layer_10_output_layernorm_weight, p_model_electra_encoder_layer_10_output_layernorm_bias, 1e-12)
    linear_67 = torch.ops.aten.linear.default(layer_norm_22, p_model_electra_encoder_layer_11_attention_self_query_weight, p_model_electra_encoder_layer_11_attention_self_query_bias)
    linear_68 = torch.ops.aten.linear.default(layer_norm_22, p_model_electra_encoder_layer_11_attention_self_key_weight, p_model_electra_encoder_layer_11_attention_self_key_bias)
    view_44 = torch.ops.aten.view.default(linear_68, [1, 511, 4, 64])
    permute_44 = torch.ops.aten.permute.default(view_44, [0, 2, 1, 3])
    linear_69 = torch.ops.aten.linear.default(layer_norm_22, p_model_electra_encoder_layer_11_attention_self_value_weight, p_model_electra_encoder_layer_11_attention_self_value_bias)
    view_45 = torch.ops.aten.view.default(linear_69, [1, 511, 4, 64])
    permute_45 = torch.ops.aten.permute.default(view_45, [0, 2, 1, 3])
    view_46 = torch.ops.aten.view.default(linear_67, [1, 511, 4, 64])
    permute_46 = torch.ops.aten.permute.default(view_46, [0, 2, 1, 3])
    transpose_11 = torch.ops.aten.transpose.int(permute_44, -1, -2)
    matmul_22 = torch.ops.aten.matmul.default(permute_46, transpose_11)
    div_11 = torch.ops.aten.div.Tensor(matmul_22, 8.0)
    add_34 = torch.ops.aten.add.Tensor(div_11, mul)
    softmax_11 = torch.ops.aten.softmax.int(add_34, -1)
    dropout_34 = torch.ops.aten.dropout.default(softmax_11, 0.1, False)
    matmul_23 = torch.ops.aten.matmul.default(dropout_34, permute_45)
    permute_47 = torch.ops.aten.permute.default(matmul_23, [0, 2, 1, 3])
    contiguous_11 = torch.ops.aten.contiguous.default(permute_47)
    view_47 = torch.ops.aten.view.default(contiguous_11, [1, 511, 256])
    linear_70 = torch.ops.aten.linear.default(view_47, p_model_electra_encoder_layer_11_attention_output_dense_weight, p_model_electra_encoder_layer_11_attention_output_dense_bias)
    dropout_35 = torch.ops.aten.dropout.default(linear_70, 0.1, False)
    add_35 = torch.ops.aten.add.Tensor(dropout_35, layer_norm_22)
    layer_norm_23 = torch.ops.aten.layer_norm.default(add_35, [256], p_model_electra_encoder_layer_11_attention_output_layernorm_weight, p_model_electra_encoder_layer_11_attention_output_layernorm_bias, 1e-12)
    linear_71 = torch.ops.aten.linear.default(layer_norm_23, p_model_electra_encoder_layer_11_intermediate_dense_weight, p_model_electra_encoder_layer_11_intermediate_dense_bias)
    gelu_11 = torch.ops.aten.gelu.default(linear_71)
    linear_72 = torch.ops.aten.linear.default(gelu_11, p_model_electra_encoder_layer_11_output_dense_weight, p_model_electra_encoder_layer_11_output_dense_bias)
    dropout_36 = torch.ops.aten.dropout.default(linear_72, 0.1, False)
    add_36 = torch.ops.aten.add.Tensor(dropout_36, layer_norm_23)
    layer_norm_24 = torch.ops.aten.layer_norm.default(add_36, [256], p_model_electra_encoder_layer_11_output_layernorm_weight, p_model_electra_encoder_layer_11_output_layernorm_bias, 1e-12)
    linear_73 = torch.ops.aten.linear.default(layer_norm_24, p_model_generator_predictions_dense_weight, p_model_generator_predictions_dense_bias)
    gelu_12 = torch.ops.aten.gelu.default(linear_73)
    layer_norm_25 = torch.ops.aten.layer_norm.default(gelu_12, [128], p_model_generator_predictions_layernorm_weight, p_model_generator_predictions_layernorm_bias, 1e-12)
    linear_74 = torch.ops.aten.linear.default(layer_norm_25, p_model_generator_lm_head_weight, p_model_generator_lm_head_bias)
    return (linear_74,)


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

    model_name = "google/electra-small-discriminator"
    config = AutoConfig.from_pretrained(model_name)
    vocab_size = config.vocab_size
    sequence_length = 511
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