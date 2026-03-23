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
    _param_map = {'p_features_0_weight': 'features.0.weight', 'p_features_1_weight': 'features.1.weight', 'p_features_1_bias': 'features.1.bias', 'p_dense_blocks_0_layers_0_0_weight': 'dense_blocks.0.layers.0.0.weight', 'p_dense_blocks_0_layers_0_0_bias': 'dense_blocks.0.layers.0.0.bias', 'p_dense_blocks_0_layers_0_2_weight': 'dense_blocks.0.layers.0.2.weight', 'p_dense_blocks_0_layers_1_0_weight': 'dense_blocks.0.layers.1.0.weight', 'p_dense_blocks_0_layers_1_0_bias': 'dense_blocks.0.layers.1.0.bias', 'p_dense_blocks_0_layers_1_2_weight': 'dense_blocks.0.layers.1.2.weight', 'p_dense_blocks_0_layers_2_0_weight': 'dense_blocks.0.layers.2.0.weight', 'p_dense_blocks_0_layers_2_0_bias': 'dense_blocks.0.layers.2.0.bias', 'p_dense_blocks_0_layers_2_2_weight': 'dense_blocks.0.layers.2.2.weight', 'p_dense_blocks_0_layers_3_0_weight': 'dense_blocks.0.layers.3.0.weight', 'p_dense_blocks_0_layers_3_0_bias': 'dense_blocks.0.layers.3.0.bias', 'p_dense_blocks_0_layers_3_2_weight': 'dense_blocks.0.layers.3.2.weight', 'p_dense_blocks_0_layers_4_0_weight': 'dense_blocks.0.layers.4.0.weight', 'p_dense_blocks_0_layers_4_0_bias': 'dense_blocks.0.layers.4.0.bias', 'p_dense_blocks_0_layers_4_2_weight': 'dense_blocks.0.layers.4.2.weight', 'p_dense_blocks_0_layers_5_0_weight': 'dense_blocks.0.layers.5.0.weight', 'p_dense_blocks_0_layers_5_0_bias': 'dense_blocks.0.layers.5.0.bias', 'p_dense_blocks_0_layers_5_2_weight': 'dense_blocks.0.layers.5.2.weight', 'p_transition_layers_0_transition_0_weight': 'transition_layers.0.transition.0.weight', 'p_transition_layers_0_transition_0_bias': 'transition_layers.0.transition.0.bias', 'p_transition_layers_0_transition_2_weight': 'transition_layers.0.transition.2.weight', 'p_dense_blocks_1_layers_0_0_weight': 'dense_blocks.1.layers.0.0.weight', 'p_dense_blocks_1_layers_0_0_bias': 'dense_blocks.1.layers.0.0.bias', 'p_dense_blocks_1_layers_0_2_weight': 'dense_blocks.1.layers.0.2.weight', 'p_dense_blocks_1_layers_1_0_weight': 'dense_blocks.1.layers.1.0.weight', 'p_dense_blocks_1_layers_1_0_bias': 'dense_blocks.1.layers.1.0.bias', 'p_dense_blocks_1_layers_1_2_weight': 'dense_blocks.1.layers.1.2.weight', 'p_dense_blocks_1_layers_2_0_weight': 'dense_blocks.1.layers.2.0.weight', 'p_dense_blocks_1_layers_2_0_bias': 'dense_blocks.1.layers.2.0.bias', 'p_dense_blocks_1_layers_2_2_weight': 'dense_blocks.1.layers.2.2.weight', 'p_dense_blocks_1_layers_3_0_weight': 'dense_blocks.1.layers.3.0.weight', 'p_dense_blocks_1_layers_3_0_bias': 'dense_blocks.1.layers.3.0.bias', 'p_dense_blocks_1_layers_3_2_weight': 'dense_blocks.1.layers.3.2.weight', 'p_dense_blocks_1_layers_4_0_weight': 'dense_blocks.1.layers.4.0.weight', 'p_dense_blocks_1_layers_4_0_bias': 'dense_blocks.1.layers.4.0.bias', 'p_dense_blocks_1_layers_4_2_weight': 'dense_blocks.1.layers.4.2.weight', 'p_dense_blocks_1_layers_5_0_weight': 'dense_blocks.1.layers.5.0.weight', 'p_dense_blocks_1_layers_5_0_bias': 'dense_blocks.1.layers.5.0.bias', 'p_dense_blocks_1_layers_5_2_weight': 'dense_blocks.1.layers.5.2.weight', 'p_dense_blocks_1_layers_6_0_weight': 'dense_blocks.1.layers.6.0.weight', 'p_dense_blocks_1_layers_6_0_bias': 'dense_blocks.1.layers.6.0.bias', 'p_dense_blocks_1_layers_6_2_weight': 'dense_blocks.1.layers.6.2.weight', 'p_dense_blocks_1_layers_7_0_weight': 'dense_blocks.1.layers.7.0.weight', 'p_dense_blocks_1_layers_7_0_bias': 'dense_blocks.1.layers.7.0.bias', 'p_dense_blocks_1_layers_7_2_weight': 'dense_blocks.1.layers.7.2.weight', 'p_dense_blocks_1_layers_8_0_weight': 'dense_blocks.1.layers.8.0.weight', 'p_dense_blocks_1_layers_8_0_bias': 'dense_blocks.1.layers.8.0.bias', 'p_dense_blocks_1_layers_8_2_weight': 'dense_blocks.1.layers.8.2.weight', 'p_dense_blocks_1_layers_9_0_weight': 'dense_blocks.1.layers.9.0.weight', 'p_dense_blocks_1_layers_9_0_bias': 'dense_blocks.1.layers.9.0.bias', 'p_dense_blocks_1_layers_9_2_weight': 'dense_blocks.1.layers.9.2.weight', 'p_dense_blocks_1_layers_10_0_weight': 'dense_blocks.1.layers.10.0.weight', 'p_dense_blocks_1_layers_10_0_bias': 'dense_blocks.1.layers.10.0.bias', 'p_dense_blocks_1_layers_10_2_weight': 'dense_blocks.1.layers.10.2.weight', 'p_dense_blocks_1_layers_11_0_weight': 'dense_blocks.1.layers.11.0.weight', 'p_dense_blocks_1_layers_11_0_bias': 'dense_blocks.1.layers.11.0.bias', 'p_dense_blocks_1_layers_11_2_weight': 'dense_blocks.1.layers.11.2.weight', 'p_transition_layers_1_transition_0_weight': 'transition_layers.1.transition.0.weight', 'p_transition_layers_1_transition_0_bias': 'transition_layers.1.transition.0.bias', 'p_transition_layers_1_transition_2_weight': 'transition_layers.1.transition.2.weight', 'p_dense_blocks_2_layers_0_0_weight': 'dense_blocks.2.layers.0.0.weight', 'p_dense_blocks_2_layers_0_0_bias': 'dense_blocks.2.layers.0.0.bias', 'p_dense_blocks_2_layers_0_2_weight': 'dense_blocks.2.layers.0.2.weight', 'p_dense_blocks_2_layers_1_0_weight': 'dense_blocks.2.layers.1.0.weight', 'p_dense_blocks_2_layers_1_0_bias': 'dense_blocks.2.layers.1.0.bias', 'p_dense_blocks_2_layers_1_2_weight': 'dense_blocks.2.layers.1.2.weight', 'p_dense_blocks_2_layers_2_0_weight': 'dense_blocks.2.layers.2.0.weight', 'p_dense_blocks_2_layers_2_0_bias': 'dense_blocks.2.layers.2.0.bias', 'p_dense_blocks_2_layers_2_2_weight': 'dense_blocks.2.layers.2.2.weight', 'p_dense_blocks_2_layers_3_0_weight': 'dense_blocks.2.layers.3.0.weight', 'p_dense_blocks_2_layers_3_0_bias': 'dense_blocks.2.layers.3.0.bias', 'p_dense_blocks_2_layers_3_2_weight': 'dense_blocks.2.layers.3.2.weight', 'p_dense_blocks_2_layers_4_0_weight': 'dense_blocks.2.layers.4.0.weight', 'p_dense_blocks_2_layers_4_0_bias': 'dense_blocks.2.layers.4.0.bias', 'p_dense_blocks_2_layers_4_2_weight': 'dense_blocks.2.layers.4.2.weight', 'p_dense_blocks_2_layers_5_0_weight': 'dense_blocks.2.layers.5.0.weight', 'p_dense_blocks_2_layers_5_0_bias': 'dense_blocks.2.layers.5.0.bias', 'p_dense_blocks_2_layers_5_2_weight': 'dense_blocks.2.layers.5.2.weight', 'p_dense_blocks_2_layers_6_0_weight': 'dense_blocks.2.layers.6.0.weight', 'p_dense_blocks_2_layers_6_0_bias': 'dense_blocks.2.layers.6.0.bias', 'p_dense_blocks_2_layers_6_2_weight': 'dense_blocks.2.layers.6.2.weight', 'p_dense_blocks_2_layers_7_0_weight': 'dense_blocks.2.layers.7.0.weight', 'p_dense_blocks_2_layers_7_0_bias': 'dense_blocks.2.layers.7.0.bias', 'p_dense_blocks_2_layers_7_2_weight': 'dense_blocks.2.layers.7.2.weight', 'p_dense_blocks_2_layers_8_0_weight': 'dense_blocks.2.layers.8.0.weight', 'p_dense_blocks_2_layers_8_0_bias': 'dense_blocks.2.layers.8.0.bias', 'p_dense_blocks_2_layers_8_2_weight': 'dense_blocks.2.layers.8.2.weight', 'p_dense_blocks_2_layers_9_0_weight': 'dense_blocks.2.layers.9.0.weight', 'p_dense_blocks_2_layers_9_0_bias': 'dense_blocks.2.layers.9.0.bias', 'p_dense_blocks_2_layers_9_2_weight': 'dense_blocks.2.layers.9.2.weight', 'p_dense_blocks_2_layers_10_0_weight': 'dense_blocks.2.layers.10.0.weight', 'p_dense_blocks_2_layers_10_0_bias': 'dense_blocks.2.layers.10.0.bias', 'p_dense_blocks_2_layers_10_2_weight': 'dense_blocks.2.layers.10.2.weight', 'p_dense_blocks_2_layers_11_0_weight': 'dense_blocks.2.layers.11.0.weight', 'p_dense_blocks_2_layers_11_0_bias': 'dense_blocks.2.layers.11.0.bias', 'p_dense_blocks_2_layers_11_2_weight': 'dense_blocks.2.layers.11.2.weight', 'p_dense_blocks_2_layers_12_0_weight': 'dense_blocks.2.layers.12.0.weight', 'p_dense_blocks_2_layers_12_0_bias': 'dense_blocks.2.layers.12.0.bias', 'p_dense_blocks_2_layers_12_2_weight': 'dense_blocks.2.layers.12.2.weight', 'p_dense_blocks_2_layers_13_0_weight': 'dense_blocks.2.layers.13.0.weight', 'p_dense_blocks_2_layers_13_0_bias': 'dense_blocks.2.layers.13.0.bias', 'p_dense_blocks_2_layers_13_2_weight': 'dense_blocks.2.layers.13.2.weight', 'p_dense_blocks_2_layers_14_0_weight': 'dense_blocks.2.layers.14.0.weight', 'p_dense_blocks_2_layers_14_0_bias': 'dense_blocks.2.layers.14.0.bias', 'p_dense_blocks_2_layers_14_2_weight': 'dense_blocks.2.layers.14.2.weight', 'p_dense_blocks_2_layers_15_0_weight': 'dense_blocks.2.layers.15.0.weight', 'p_dense_blocks_2_layers_15_0_bias': 'dense_blocks.2.layers.15.0.bias', 'p_dense_blocks_2_layers_15_2_weight': 'dense_blocks.2.layers.15.2.weight', 'p_dense_blocks_2_layers_16_0_weight': 'dense_blocks.2.layers.16.0.weight', 'p_dense_blocks_2_layers_16_0_bias': 'dense_blocks.2.layers.16.0.bias', 'p_dense_blocks_2_layers_16_2_weight': 'dense_blocks.2.layers.16.2.weight', 'p_dense_blocks_2_layers_17_0_weight': 'dense_blocks.2.layers.17.0.weight', 'p_dense_blocks_2_layers_17_0_bias': 'dense_blocks.2.layers.17.0.bias', 'p_dense_blocks_2_layers_17_2_weight': 'dense_blocks.2.layers.17.2.weight', 'p_dense_blocks_2_layers_18_0_weight': 'dense_blocks.2.layers.18.0.weight', 'p_dense_blocks_2_layers_18_0_bias': 'dense_blocks.2.layers.18.0.bias', 'p_dense_blocks_2_layers_18_2_weight': 'dense_blocks.2.layers.18.2.weight', 'p_dense_blocks_2_layers_19_0_weight': 'dense_blocks.2.layers.19.0.weight', 'p_dense_blocks_2_layers_19_0_bias': 'dense_blocks.2.layers.19.0.bias', 'p_dense_blocks_2_layers_19_2_weight': 'dense_blocks.2.layers.19.2.weight', 'p_dense_blocks_2_layers_20_0_weight': 'dense_blocks.2.layers.20.0.weight', 'p_dense_blocks_2_layers_20_0_bias': 'dense_blocks.2.layers.20.0.bias', 'p_dense_blocks_2_layers_20_2_weight': 'dense_blocks.2.layers.20.2.weight', 'p_dense_blocks_2_layers_21_0_weight': 'dense_blocks.2.layers.21.0.weight', 'p_dense_blocks_2_layers_21_0_bias': 'dense_blocks.2.layers.21.0.bias', 'p_dense_blocks_2_layers_21_2_weight': 'dense_blocks.2.layers.21.2.weight', 'p_dense_blocks_2_layers_22_0_weight': 'dense_blocks.2.layers.22.0.weight', 'p_dense_blocks_2_layers_22_0_bias': 'dense_blocks.2.layers.22.0.bias', 'p_dense_blocks_2_layers_22_2_weight': 'dense_blocks.2.layers.22.2.weight', 'p_dense_blocks_2_layers_23_0_weight': 'dense_blocks.2.layers.23.0.weight', 'p_dense_blocks_2_layers_23_0_bias': 'dense_blocks.2.layers.23.0.bias', 'p_dense_blocks_2_layers_23_2_weight': 'dense_blocks.2.layers.23.2.weight', 'p_dense_blocks_2_layers_24_0_weight': 'dense_blocks.2.layers.24.0.weight', 'p_dense_blocks_2_layers_24_0_bias': 'dense_blocks.2.layers.24.0.bias', 'p_dense_blocks_2_layers_24_2_weight': 'dense_blocks.2.layers.24.2.weight', 'p_dense_blocks_2_layers_25_0_weight': 'dense_blocks.2.layers.25.0.weight', 'p_dense_blocks_2_layers_25_0_bias': 'dense_blocks.2.layers.25.0.bias', 'p_dense_blocks_2_layers_25_2_weight': 'dense_blocks.2.layers.25.2.weight', 'p_dense_blocks_2_layers_26_0_weight': 'dense_blocks.2.layers.26.0.weight', 'p_dense_blocks_2_layers_26_0_bias': 'dense_blocks.2.layers.26.0.bias', 'p_dense_blocks_2_layers_26_2_weight': 'dense_blocks.2.layers.26.2.weight', 'p_dense_blocks_2_layers_27_0_weight': 'dense_blocks.2.layers.27.0.weight', 'p_dense_blocks_2_layers_27_0_bias': 'dense_blocks.2.layers.27.0.bias', 'p_dense_blocks_2_layers_27_2_weight': 'dense_blocks.2.layers.27.2.weight', 'p_dense_blocks_2_layers_28_0_weight': 'dense_blocks.2.layers.28.0.weight', 'p_dense_blocks_2_layers_28_0_bias': 'dense_blocks.2.layers.28.0.bias', 'p_dense_blocks_2_layers_28_2_weight': 'dense_blocks.2.layers.28.2.weight', 'p_dense_blocks_2_layers_29_0_weight': 'dense_blocks.2.layers.29.0.weight', 'p_dense_blocks_2_layers_29_0_bias': 'dense_blocks.2.layers.29.0.bias', 'p_dense_blocks_2_layers_29_2_weight': 'dense_blocks.2.layers.29.2.weight', 'p_dense_blocks_2_layers_30_0_weight': 'dense_blocks.2.layers.30.0.weight', 'p_dense_blocks_2_layers_30_0_bias': 'dense_blocks.2.layers.30.0.bias', 'p_dense_blocks_2_layers_30_2_weight': 'dense_blocks.2.layers.30.2.weight', 'p_dense_blocks_2_layers_31_0_weight': 'dense_blocks.2.layers.31.0.weight', 'p_dense_blocks_2_layers_31_0_bias': 'dense_blocks.2.layers.31.0.bias', 'p_dense_blocks_2_layers_31_2_weight': 'dense_blocks.2.layers.31.2.weight', 'p_dense_blocks_2_layers_32_0_weight': 'dense_blocks.2.layers.32.0.weight', 'p_dense_blocks_2_layers_32_0_bias': 'dense_blocks.2.layers.32.0.bias', 'p_dense_blocks_2_layers_32_2_weight': 'dense_blocks.2.layers.32.2.weight', 'p_dense_blocks_2_layers_33_0_weight': 'dense_blocks.2.layers.33.0.weight', 'p_dense_blocks_2_layers_33_0_bias': 'dense_blocks.2.layers.33.0.bias', 'p_dense_blocks_2_layers_33_2_weight': 'dense_blocks.2.layers.33.2.weight', 'p_dense_blocks_2_layers_34_0_weight': 'dense_blocks.2.layers.34.0.weight', 'p_dense_blocks_2_layers_34_0_bias': 'dense_blocks.2.layers.34.0.bias', 'p_dense_blocks_2_layers_34_2_weight': 'dense_blocks.2.layers.34.2.weight', 'p_dense_blocks_2_layers_35_0_weight': 'dense_blocks.2.layers.35.0.weight', 'p_dense_blocks_2_layers_35_0_bias': 'dense_blocks.2.layers.35.0.bias', 'p_dense_blocks_2_layers_35_2_weight': 'dense_blocks.2.layers.35.2.weight', 'p_dense_blocks_2_layers_36_0_weight': 'dense_blocks.2.layers.36.0.weight', 'p_dense_blocks_2_layers_36_0_bias': 'dense_blocks.2.layers.36.0.bias', 'p_dense_blocks_2_layers_36_2_weight': 'dense_blocks.2.layers.36.2.weight', 'p_dense_blocks_2_layers_37_0_weight': 'dense_blocks.2.layers.37.0.weight', 'p_dense_blocks_2_layers_37_0_bias': 'dense_blocks.2.layers.37.0.bias', 'p_dense_blocks_2_layers_37_2_weight': 'dense_blocks.2.layers.37.2.weight', 'p_dense_blocks_2_layers_38_0_weight': 'dense_blocks.2.layers.38.0.weight', 'p_dense_blocks_2_layers_38_0_bias': 'dense_blocks.2.layers.38.0.bias', 'p_dense_blocks_2_layers_38_2_weight': 'dense_blocks.2.layers.38.2.weight', 'p_dense_blocks_2_layers_39_0_weight': 'dense_blocks.2.layers.39.0.weight', 'p_dense_blocks_2_layers_39_0_bias': 'dense_blocks.2.layers.39.0.bias', 'p_dense_blocks_2_layers_39_2_weight': 'dense_blocks.2.layers.39.2.weight', 'p_dense_blocks_2_layers_40_0_weight': 'dense_blocks.2.layers.40.0.weight', 'p_dense_blocks_2_layers_40_0_bias': 'dense_blocks.2.layers.40.0.bias', 'p_dense_blocks_2_layers_40_2_weight': 'dense_blocks.2.layers.40.2.weight', 'p_dense_blocks_2_layers_41_0_weight': 'dense_blocks.2.layers.41.0.weight', 'p_dense_blocks_2_layers_41_0_bias': 'dense_blocks.2.layers.41.0.bias', 'p_dense_blocks_2_layers_41_2_weight': 'dense_blocks.2.layers.41.2.weight', 'p_dense_blocks_2_layers_42_0_weight': 'dense_blocks.2.layers.42.0.weight', 'p_dense_blocks_2_layers_42_0_bias': 'dense_blocks.2.layers.42.0.bias', 'p_dense_blocks_2_layers_42_2_weight': 'dense_blocks.2.layers.42.2.weight', 'p_dense_blocks_2_layers_43_0_weight': 'dense_blocks.2.layers.43.0.weight', 'p_dense_blocks_2_layers_43_0_bias': 'dense_blocks.2.layers.43.0.bias', 'p_dense_blocks_2_layers_43_2_weight': 'dense_blocks.2.layers.43.2.weight', 'p_dense_blocks_2_layers_44_0_weight': 'dense_blocks.2.layers.44.0.weight', 'p_dense_blocks_2_layers_44_0_bias': 'dense_blocks.2.layers.44.0.bias', 'p_dense_blocks_2_layers_44_2_weight': 'dense_blocks.2.layers.44.2.weight', 'p_dense_blocks_2_layers_45_0_weight': 'dense_blocks.2.layers.45.0.weight', 'p_dense_blocks_2_layers_45_0_bias': 'dense_blocks.2.layers.45.0.bias', 'p_dense_blocks_2_layers_45_2_weight': 'dense_blocks.2.layers.45.2.weight', 'p_dense_blocks_2_layers_46_0_weight': 'dense_blocks.2.layers.46.0.weight', 'p_dense_blocks_2_layers_46_0_bias': 'dense_blocks.2.layers.46.0.bias', 'p_dense_blocks_2_layers_46_2_weight': 'dense_blocks.2.layers.46.2.weight', 'p_dense_blocks_2_layers_47_0_weight': 'dense_blocks.2.layers.47.0.weight', 'p_dense_blocks_2_layers_47_0_bias': 'dense_blocks.2.layers.47.0.bias', 'p_dense_blocks_2_layers_47_2_weight': 'dense_blocks.2.layers.47.2.weight', 'p_transition_layers_2_transition_0_weight': 'transition_layers.2.transition.0.weight', 'p_transition_layers_2_transition_0_bias': 'transition_layers.2.transition.0.bias', 'p_transition_layers_2_transition_2_weight': 'transition_layers.2.transition.2.weight', 'p_dense_blocks_3_layers_0_0_weight': 'dense_blocks.3.layers.0.0.weight', 'p_dense_blocks_3_layers_0_0_bias': 'dense_blocks.3.layers.0.0.bias', 'p_dense_blocks_3_layers_0_2_weight': 'dense_blocks.3.layers.0.2.weight', 'p_dense_blocks_3_layers_1_0_weight': 'dense_blocks.3.layers.1.0.weight', 'p_dense_blocks_3_layers_1_0_bias': 'dense_blocks.3.layers.1.0.bias', 'p_dense_blocks_3_layers_1_2_weight': 'dense_blocks.3.layers.1.2.weight', 'p_dense_blocks_3_layers_2_0_weight': 'dense_blocks.3.layers.2.0.weight', 'p_dense_blocks_3_layers_2_0_bias': 'dense_blocks.3.layers.2.0.bias', 'p_dense_blocks_3_layers_2_2_weight': 'dense_blocks.3.layers.2.2.weight', 'p_dense_blocks_3_layers_3_0_weight': 'dense_blocks.3.layers.3.0.weight', 'p_dense_blocks_3_layers_3_0_bias': 'dense_blocks.3.layers.3.0.bias', 'p_dense_blocks_3_layers_3_2_weight': 'dense_blocks.3.layers.3.2.weight', 'p_dense_blocks_3_layers_4_0_weight': 'dense_blocks.3.layers.4.0.weight', 'p_dense_blocks_3_layers_4_0_bias': 'dense_blocks.3.layers.4.0.bias', 'p_dense_blocks_3_layers_4_2_weight': 'dense_blocks.3.layers.4.2.weight', 'p_dense_blocks_3_layers_5_0_weight': 'dense_blocks.3.layers.5.0.weight', 'p_dense_blocks_3_layers_5_0_bias': 'dense_blocks.3.layers.5.0.bias', 'p_dense_blocks_3_layers_5_2_weight': 'dense_blocks.3.layers.5.2.weight', 'p_dense_blocks_3_layers_6_0_weight': 'dense_blocks.3.layers.6.0.weight', 'p_dense_blocks_3_layers_6_0_bias': 'dense_blocks.3.layers.6.0.bias', 'p_dense_blocks_3_layers_6_2_weight': 'dense_blocks.3.layers.6.2.weight', 'p_dense_blocks_3_layers_7_0_weight': 'dense_blocks.3.layers.7.0.weight', 'p_dense_blocks_3_layers_7_0_bias': 'dense_blocks.3.layers.7.0.bias', 'p_dense_blocks_3_layers_7_2_weight': 'dense_blocks.3.layers.7.2.weight', 'p_dense_blocks_3_layers_8_0_weight': 'dense_blocks.3.layers.8.0.weight', 'p_dense_blocks_3_layers_8_0_bias': 'dense_blocks.3.layers.8.0.bias', 'p_dense_blocks_3_layers_8_2_weight': 'dense_blocks.3.layers.8.2.weight', 'p_dense_blocks_3_layers_9_0_weight': 'dense_blocks.3.layers.9.0.weight', 'p_dense_blocks_3_layers_9_0_bias': 'dense_blocks.3.layers.9.0.bias', 'p_dense_blocks_3_layers_9_2_weight': 'dense_blocks.3.layers.9.2.weight', 'p_dense_blocks_3_layers_10_0_weight': 'dense_blocks.3.layers.10.0.weight', 'p_dense_blocks_3_layers_10_0_bias': 'dense_blocks.3.layers.10.0.bias', 'p_dense_blocks_3_layers_10_2_weight': 'dense_blocks.3.layers.10.2.weight', 'p_dense_blocks_3_layers_11_0_weight': 'dense_blocks.3.layers.11.0.weight', 'p_dense_blocks_3_layers_11_0_bias': 'dense_blocks.3.layers.11.0.bias', 'p_dense_blocks_3_layers_11_2_weight': 'dense_blocks.3.layers.11.2.weight', 'p_dense_blocks_3_layers_12_0_weight': 'dense_blocks.3.layers.12.0.weight', 'p_dense_blocks_3_layers_12_0_bias': 'dense_blocks.3.layers.12.0.bias', 'p_dense_blocks_3_layers_12_2_weight': 'dense_blocks.3.layers.12.2.weight', 'p_dense_blocks_3_layers_13_0_weight': 'dense_blocks.3.layers.13.0.weight', 'p_dense_blocks_3_layers_13_0_bias': 'dense_blocks.3.layers.13.0.bias', 'p_dense_blocks_3_layers_13_2_weight': 'dense_blocks.3.layers.13.2.weight', 'p_dense_blocks_3_layers_14_0_weight': 'dense_blocks.3.layers.14.0.weight', 'p_dense_blocks_3_layers_14_0_bias': 'dense_blocks.3.layers.14.0.bias', 'p_dense_blocks_3_layers_14_2_weight': 'dense_blocks.3.layers.14.2.weight', 'p_dense_blocks_3_layers_15_0_weight': 'dense_blocks.3.layers.15.0.weight', 'p_dense_blocks_3_layers_15_0_bias': 'dense_blocks.3.layers.15.0.bias', 'p_dense_blocks_3_layers_15_2_weight': 'dense_blocks.3.layers.15.2.weight', 'p_dense_blocks_3_layers_16_0_weight': 'dense_blocks.3.layers.16.0.weight', 'p_dense_blocks_3_layers_16_0_bias': 'dense_blocks.3.layers.16.0.bias', 'p_dense_blocks_3_layers_16_2_weight': 'dense_blocks.3.layers.16.2.weight', 'p_dense_blocks_3_layers_17_0_weight': 'dense_blocks.3.layers.17.0.weight', 'p_dense_blocks_3_layers_17_0_bias': 'dense_blocks.3.layers.17.0.bias', 'p_dense_blocks_3_layers_17_2_weight': 'dense_blocks.3.layers.17.2.weight', 'p_dense_blocks_3_layers_18_0_weight': 'dense_blocks.3.layers.18.0.weight', 'p_dense_blocks_3_layers_18_0_bias': 'dense_blocks.3.layers.18.0.bias', 'p_dense_blocks_3_layers_18_2_weight': 'dense_blocks.3.layers.18.2.weight', 'p_dense_blocks_3_layers_19_0_weight': 'dense_blocks.3.layers.19.0.weight', 'p_dense_blocks_3_layers_19_0_bias': 'dense_blocks.3.layers.19.0.bias', 'p_dense_blocks_3_layers_19_2_weight': 'dense_blocks.3.layers.19.2.weight', 'p_dense_blocks_3_layers_20_0_weight': 'dense_blocks.3.layers.20.0.weight', 'p_dense_blocks_3_layers_20_0_bias': 'dense_blocks.3.layers.20.0.bias', 'p_dense_blocks_3_layers_20_2_weight': 'dense_blocks.3.layers.20.2.weight', 'p_dense_blocks_3_layers_21_0_weight': 'dense_blocks.3.layers.21.0.weight', 'p_dense_blocks_3_layers_21_0_bias': 'dense_blocks.3.layers.21.0.bias', 'p_dense_blocks_3_layers_21_2_weight': 'dense_blocks.3.layers.21.2.weight', 'p_dense_blocks_3_layers_22_0_weight': 'dense_blocks.3.layers.22.0.weight', 'p_dense_blocks_3_layers_22_0_bias': 'dense_blocks.3.layers.22.0.bias', 'p_dense_blocks_3_layers_22_2_weight': 'dense_blocks.3.layers.22.2.weight', 'p_dense_blocks_3_layers_23_0_weight': 'dense_blocks.3.layers.23.0.weight', 'p_dense_blocks_3_layers_23_0_bias': 'dense_blocks.3.layers.23.0.bias', 'p_dense_blocks_3_layers_23_2_weight': 'dense_blocks.3.layers.23.2.weight', 'p_dense_blocks_3_layers_24_0_weight': 'dense_blocks.3.layers.24.0.weight', 'p_dense_blocks_3_layers_24_0_bias': 'dense_blocks.3.layers.24.0.bias', 'p_dense_blocks_3_layers_24_2_weight': 'dense_blocks.3.layers.24.2.weight', 'p_dense_blocks_3_layers_25_0_weight': 'dense_blocks.3.layers.25.0.weight', 'p_dense_blocks_3_layers_25_0_bias': 'dense_blocks.3.layers.25.0.bias', 'p_dense_blocks_3_layers_25_2_weight': 'dense_blocks.3.layers.25.2.weight', 'p_dense_blocks_3_layers_26_0_weight': 'dense_blocks.3.layers.26.0.weight', 'p_dense_blocks_3_layers_26_0_bias': 'dense_blocks.3.layers.26.0.bias', 'p_dense_blocks_3_layers_26_2_weight': 'dense_blocks.3.layers.26.2.weight', 'p_dense_blocks_3_layers_27_0_weight': 'dense_blocks.3.layers.27.0.weight', 'p_dense_blocks_3_layers_27_0_bias': 'dense_blocks.3.layers.27.0.bias', 'p_dense_blocks_3_layers_27_2_weight': 'dense_blocks.3.layers.27.2.weight', 'p_dense_blocks_3_layers_28_0_weight': 'dense_blocks.3.layers.28.0.weight', 'p_dense_blocks_3_layers_28_0_bias': 'dense_blocks.3.layers.28.0.bias', 'p_dense_blocks_3_layers_28_2_weight': 'dense_blocks.3.layers.28.2.weight', 'p_dense_blocks_3_layers_29_0_weight': 'dense_blocks.3.layers.29.0.weight', 'p_dense_blocks_3_layers_29_0_bias': 'dense_blocks.3.layers.29.0.bias', 'p_dense_blocks_3_layers_29_2_weight': 'dense_blocks.3.layers.29.2.weight', 'p_dense_blocks_3_layers_30_0_weight': 'dense_blocks.3.layers.30.0.weight', 'p_dense_blocks_3_layers_30_0_bias': 'dense_blocks.3.layers.30.0.bias', 'p_dense_blocks_3_layers_30_2_weight': 'dense_blocks.3.layers.30.2.weight', 'p_dense_blocks_3_layers_31_0_weight': 'dense_blocks.3.layers.31.0.weight', 'p_dense_blocks_3_layers_31_0_bias': 'dense_blocks.3.layers.31.0.bias', 'p_dense_blocks_3_layers_31_2_weight': 'dense_blocks.3.layers.31.2.weight', 'p_final_bn_weight': 'final_bn.weight', 'p_final_bn_bias': 'final_bn.bias', 'p_classifier_weight': 'classifier.weight', 'p_classifier_bias': 'classifier.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_features_1_running_mean': 'features.1.running_mean', 'b_features_1_running_var': 'features.1.running_var', 'b_features_1_num_batches_tracked': 'features.1.num_batches_tracked', 'b_dense_blocks_0_layers_0_0_running_mean': 'dense_blocks.0.layers.0.0.running_mean', 'b_dense_blocks_0_layers_0_0_running_var': 'dense_blocks.0.layers.0.0.running_var', 'b_dense_blocks_0_layers_0_0_num_batches_tracked': 'dense_blocks.0.layers.0.0.num_batches_tracked', 'b_dense_blocks_0_layers_1_0_running_mean': 'dense_blocks.0.layers.1.0.running_mean', 'b_dense_blocks_0_layers_1_0_running_var': 'dense_blocks.0.layers.1.0.running_var', 'b_dense_blocks_0_layers_1_0_num_batches_tracked': 'dense_blocks.0.layers.1.0.num_batches_tracked', 'b_dense_blocks_0_layers_2_0_running_mean': 'dense_blocks.0.layers.2.0.running_mean', 'b_dense_blocks_0_layers_2_0_running_var': 'dense_blocks.0.layers.2.0.running_var', 'b_dense_blocks_0_layers_2_0_num_batches_tracked': 'dense_blocks.0.layers.2.0.num_batches_tracked', 'b_dense_blocks_0_layers_3_0_running_mean': 'dense_blocks.0.layers.3.0.running_mean', 'b_dense_blocks_0_layers_3_0_running_var': 'dense_blocks.0.layers.3.0.running_var', 'b_dense_blocks_0_layers_3_0_num_batches_tracked': 'dense_blocks.0.layers.3.0.num_batches_tracked', 'b_dense_blocks_0_layers_4_0_running_mean': 'dense_blocks.0.layers.4.0.running_mean', 'b_dense_blocks_0_layers_4_0_running_var': 'dense_blocks.0.layers.4.0.running_var', 'b_dense_blocks_0_layers_4_0_num_batches_tracked': 'dense_blocks.0.layers.4.0.num_batches_tracked', 'b_dense_blocks_0_layers_5_0_running_mean': 'dense_blocks.0.layers.5.0.running_mean', 'b_dense_blocks_0_layers_5_0_running_var': 'dense_blocks.0.layers.5.0.running_var', 'b_dense_blocks_0_layers_5_0_num_batches_tracked': 'dense_blocks.0.layers.5.0.num_batches_tracked', 'b_transition_layers_0_transition_0_running_mean': 'transition_layers.0.transition.0.running_mean', 'b_transition_layers_0_transition_0_running_var': 'transition_layers.0.transition.0.running_var', 'b_transition_layers_0_transition_0_num_batches_tracked': 'transition_layers.0.transition.0.num_batches_tracked', 'b_dense_blocks_1_layers_0_0_running_mean': 'dense_blocks.1.layers.0.0.running_mean', 'b_dense_blocks_1_layers_0_0_running_var': 'dense_blocks.1.layers.0.0.running_var', 'b_dense_blocks_1_layers_0_0_num_batches_tracked': 'dense_blocks.1.layers.0.0.num_batches_tracked', 'b_dense_blocks_1_layers_1_0_running_mean': 'dense_blocks.1.layers.1.0.running_mean', 'b_dense_blocks_1_layers_1_0_running_var': 'dense_blocks.1.layers.1.0.running_var', 'b_dense_blocks_1_layers_1_0_num_batches_tracked': 'dense_blocks.1.layers.1.0.num_batches_tracked', 'b_dense_blocks_1_layers_2_0_running_mean': 'dense_blocks.1.layers.2.0.running_mean', 'b_dense_blocks_1_layers_2_0_running_var': 'dense_blocks.1.layers.2.0.running_var', 'b_dense_blocks_1_layers_2_0_num_batches_tracked': 'dense_blocks.1.layers.2.0.num_batches_tracked', 'b_dense_blocks_1_layers_3_0_running_mean': 'dense_blocks.1.layers.3.0.running_mean', 'b_dense_blocks_1_layers_3_0_running_var': 'dense_blocks.1.layers.3.0.running_var', 'b_dense_blocks_1_layers_3_0_num_batches_tracked': 'dense_blocks.1.layers.3.0.num_batches_tracked', 'b_dense_blocks_1_layers_4_0_running_mean': 'dense_blocks.1.layers.4.0.running_mean', 'b_dense_blocks_1_layers_4_0_running_var': 'dense_blocks.1.layers.4.0.running_var', 'b_dense_blocks_1_layers_4_0_num_batches_tracked': 'dense_blocks.1.layers.4.0.num_batches_tracked', 'b_dense_blocks_1_layers_5_0_running_mean': 'dense_blocks.1.layers.5.0.running_mean', 'b_dense_blocks_1_layers_5_0_running_var': 'dense_blocks.1.layers.5.0.running_var', 'b_dense_blocks_1_layers_5_0_num_batches_tracked': 'dense_blocks.1.layers.5.0.num_batches_tracked', 'b_dense_blocks_1_layers_6_0_running_mean': 'dense_blocks.1.layers.6.0.running_mean', 'b_dense_blocks_1_layers_6_0_running_var': 'dense_blocks.1.layers.6.0.running_var', 'b_dense_blocks_1_layers_6_0_num_batches_tracked': 'dense_blocks.1.layers.6.0.num_batches_tracked', 'b_dense_blocks_1_layers_7_0_running_mean': 'dense_blocks.1.layers.7.0.running_mean', 'b_dense_blocks_1_layers_7_0_running_var': 'dense_blocks.1.layers.7.0.running_var', 'b_dense_blocks_1_layers_7_0_num_batches_tracked': 'dense_blocks.1.layers.7.0.num_batches_tracked', 'b_dense_blocks_1_layers_8_0_running_mean': 'dense_blocks.1.layers.8.0.running_mean', 'b_dense_blocks_1_layers_8_0_running_var': 'dense_blocks.1.layers.8.0.running_var', 'b_dense_blocks_1_layers_8_0_num_batches_tracked': 'dense_blocks.1.layers.8.0.num_batches_tracked', 'b_dense_blocks_1_layers_9_0_running_mean': 'dense_blocks.1.layers.9.0.running_mean', 'b_dense_blocks_1_layers_9_0_running_var': 'dense_blocks.1.layers.9.0.running_var', 'b_dense_blocks_1_layers_9_0_num_batches_tracked': 'dense_blocks.1.layers.9.0.num_batches_tracked', 'b_dense_blocks_1_layers_10_0_running_mean': 'dense_blocks.1.layers.10.0.running_mean', 'b_dense_blocks_1_layers_10_0_running_var': 'dense_blocks.1.layers.10.0.running_var', 'b_dense_blocks_1_layers_10_0_num_batches_tracked': 'dense_blocks.1.layers.10.0.num_batches_tracked', 'b_dense_blocks_1_layers_11_0_running_mean': 'dense_blocks.1.layers.11.0.running_mean', 'b_dense_blocks_1_layers_11_0_running_var': 'dense_blocks.1.layers.11.0.running_var', 'b_dense_blocks_1_layers_11_0_num_batches_tracked': 'dense_blocks.1.layers.11.0.num_batches_tracked', 'b_transition_layers_1_transition_0_running_mean': 'transition_layers.1.transition.0.running_mean', 'b_transition_layers_1_transition_0_running_var': 'transition_layers.1.transition.0.running_var', 'b_transition_layers_1_transition_0_num_batches_tracked': 'transition_layers.1.transition.0.num_batches_tracked', 'b_dense_blocks_2_layers_0_0_running_mean': 'dense_blocks.2.layers.0.0.running_mean', 'b_dense_blocks_2_layers_0_0_running_var': 'dense_blocks.2.layers.0.0.running_var', 'b_dense_blocks_2_layers_0_0_num_batches_tracked': 'dense_blocks.2.layers.0.0.num_batches_tracked', 'b_dense_blocks_2_layers_1_0_running_mean': 'dense_blocks.2.layers.1.0.running_mean', 'b_dense_blocks_2_layers_1_0_running_var': 'dense_blocks.2.layers.1.0.running_var', 'b_dense_blocks_2_layers_1_0_num_batches_tracked': 'dense_blocks.2.layers.1.0.num_batches_tracked', 'b_dense_blocks_2_layers_2_0_running_mean': 'dense_blocks.2.layers.2.0.running_mean', 'b_dense_blocks_2_layers_2_0_running_var': 'dense_blocks.2.layers.2.0.running_var', 'b_dense_blocks_2_layers_2_0_num_batches_tracked': 'dense_blocks.2.layers.2.0.num_batches_tracked', 'b_dense_blocks_2_layers_3_0_running_mean': 'dense_blocks.2.layers.3.0.running_mean', 'b_dense_blocks_2_layers_3_0_running_var': 'dense_blocks.2.layers.3.0.running_var', 'b_dense_blocks_2_layers_3_0_num_batches_tracked': 'dense_blocks.2.layers.3.0.num_batches_tracked', 'b_dense_blocks_2_layers_4_0_running_mean': 'dense_blocks.2.layers.4.0.running_mean', 'b_dense_blocks_2_layers_4_0_running_var': 'dense_blocks.2.layers.4.0.running_var', 'b_dense_blocks_2_layers_4_0_num_batches_tracked': 'dense_blocks.2.layers.4.0.num_batches_tracked', 'b_dense_blocks_2_layers_5_0_running_mean': 'dense_blocks.2.layers.5.0.running_mean', 'b_dense_blocks_2_layers_5_0_running_var': 'dense_blocks.2.layers.5.0.running_var', 'b_dense_blocks_2_layers_5_0_num_batches_tracked': 'dense_blocks.2.layers.5.0.num_batches_tracked', 'b_dense_blocks_2_layers_6_0_running_mean': 'dense_blocks.2.layers.6.0.running_mean', 'b_dense_blocks_2_layers_6_0_running_var': 'dense_blocks.2.layers.6.0.running_var', 'b_dense_blocks_2_layers_6_0_num_batches_tracked': 'dense_blocks.2.layers.6.0.num_batches_tracked', 'b_dense_blocks_2_layers_7_0_running_mean': 'dense_blocks.2.layers.7.0.running_mean', 'b_dense_blocks_2_layers_7_0_running_var': 'dense_blocks.2.layers.7.0.running_var', 'b_dense_blocks_2_layers_7_0_num_batches_tracked': 'dense_blocks.2.layers.7.0.num_batches_tracked', 'b_dense_blocks_2_layers_8_0_running_mean': 'dense_blocks.2.layers.8.0.running_mean', 'b_dense_blocks_2_layers_8_0_running_var': 'dense_blocks.2.layers.8.0.running_var', 'b_dense_blocks_2_layers_8_0_num_batches_tracked': 'dense_blocks.2.layers.8.0.num_batches_tracked', 'b_dense_blocks_2_layers_9_0_running_mean': 'dense_blocks.2.layers.9.0.running_mean', 'b_dense_blocks_2_layers_9_0_running_var': 'dense_blocks.2.layers.9.0.running_var', 'b_dense_blocks_2_layers_9_0_num_batches_tracked': 'dense_blocks.2.layers.9.0.num_batches_tracked', 'b_dense_blocks_2_layers_10_0_running_mean': 'dense_blocks.2.layers.10.0.running_mean', 'b_dense_blocks_2_layers_10_0_running_var': 'dense_blocks.2.layers.10.0.running_var', 'b_dense_blocks_2_layers_10_0_num_batches_tracked': 'dense_blocks.2.layers.10.0.num_batches_tracked', 'b_dense_blocks_2_layers_11_0_running_mean': 'dense_blocks.2.layers.11.0.running_mean', 'b_dense_blocks_2_layers_11_0_running_var': 'dense_blocks.2.layers.11.0.running_var', 'b_dense_blocks_2_layers_11_0_num_batches_tracked': 'dense_blocks.2.layers.11.0.num_batches_tracked', 'b_dense_blocks_2_layers_12_0_running_mean': 'dense_blocks.2.layers.12.0.running_mean', 'b_dense_blocks_2_layers_12_0_running_var': 'dense_blocks.2.layers.12.0.running_var', 'b_dense_blocks_2_layers_12_0_num_batches_tracked': 'dense_blocks.2.layers.12.0.num_batches_tracked', 'b_dense_blocks_2_layers_13_0_running_mean': 'dense_blocks.2.layers.13.0.running_mean', 'b_dense_blocks_2_layers_13_0_running_var': 'dense_blocks.2.layers.13.0.running_var', 'b_dense_blocks_2_layers_13_0_num_batches_tracked': 'dense_blocks.2.layers.13.0.num_batches_tracked', 'b_dense_blocks_2_layers_14_0_running_mean': 'dense_blocks.2.layers.14.0.running_mean', 'b_dense_blocks_2_layers_14_0_running_var': 'dense_blocks.2.layers.14.0.running_var', 'b_dense_blocks_2_layers_14_0_num_batches_tracked': 'dense_blocks.2.layers.14.0.num_batches_tracked', 'b_dense_blocks_2_layers_15_0_running_mean': 'dense_blocks.2.layers.15.0.running_mean', 'b_dense_blocks_2_layers_15_0_running_var': 'dense_blocks.2.layers.15.0.running_var', 'b_dense_blocks_2_layers_15_0_num_batches_tracked': 'dense_blocks.2.layers.15.0.num_batches_tracked', 'b_dense_blocks_2_layers_16_0_running_mean': 'dense_blocks.2.layers.16.0.running_mean', 'b_dense_blocks_2_layers_16_0_running_var': 'dense_blocks.2.layers.16.0.running_var', 'b_dense_blocks_2_layers_16_0_num_batches_tracked': 'dense_blocks.2.layers.16.0.num_batches_tracked', 'b_dense_blocks_2_layers_17_0_running_mean': 'dense_blocks.2.layers.17.0.running_mean', 'b_dense_blocks_2_layers_17_0_running_var': 'dense_blocks.2.layers.17.0.running_var', 'b_dense_blocks_2_layers_17_0_num_batches_tracked': 'dense_blocks.2.layers.17.0.num_batches_tracked', 'b_dense_blocks_2_layers_18_0_running_mean': 'dense_blocks.2.layers.18.0.running_mean', 'b_dense_blocks_2_layers_18_0_running_var': 'dense_blocks.2.layers.18.0.running_var', 'b_dense_blocks_2_layers_18_0_num_batches_tracked': 'dense_blocks.2.layers.18.0.num_batches_tracked', 'b_dense_blocks_2_layers_19_0_running_mean': 'dense_blocks.2.layers.19.0.running_mean', 'b_dense_blocks_2_layers_19_0_running_var': 'dense_blocks.2.layers.19.0.running_var', 'b_dense_blocks_2_layers_19_0_num_batches_tracked': 'dense_blocks.2.layers.19.0.num_batches_tracked', 'b_dense_blocks_2_layers_20_0_running_mean': 'dense_blocks.2.layers.20.0.running_mean', 'b_dense_blocks_2_layers_20_0_running_var': 'dense_blocks.2.layers.20.0.running_var', 'b_dense_blocks_2_layers_20_0_num_batches_tracked': 'dense_blocks.2.layers.20.0.num_batches_tracked', 'b_dense_blocks_2_layers_21_0_running_mean': 'dense_blocks.2.layers.21.0.running_mean', 'b_dense_blocks_2_layers_21_0_running_var': 'dense_blocks.2.layers.21.0.running_var', 'b_dense_blocks_2_layers_21_0_num_batches_tracked': 'dense_blocks.2.layers.21.0.num_batches_tracked', 'b_dense_blocks_2_layers_22_0_running_mean': 'dense_blocks.2.layers.22.0.running_mean', 'b_dense_blocks_2_layers_22_0_running_var': 'dense_blocks.2.layers.22.0.running_var', 'b_dense_blocks_2_layers_22_0_num_batches_tracked': 'dense_blocks.2.layers.22.0.num_batches_tracked', 'b_dense_blocks_2_layers_23_0_running_mean': 'dense_blocks.2.layers.23.0.running_mean', 'b_dense_blocks_2_layers_23_0_running_var': 'dense_blocks.2.layers.23.0.running_var', 'b_dense_blocks_2_layers_23_0_num_batches_tracked': 'dense_blocks.2.layers.23.0.num_batches_tracked', 'b_dense_blocks_2_layers_24_0_running_mean': 'dense_blocks.2.layers.24.0.running_mean', 'b_dense_blocks_2_layers_24_0_running_var': 'dense_blocks.2.layers.24.0.running_var', 'b_dense_blocks_2_layers_24_0_num_batches_tracked': 'dense_blocks.2.layers.24.0.num_batches_tracked', 'b_dense_blocks_2_layers_25_0_running_mean': 'dense_blocks.2.layers.25.0.running_mean', 'b_dense_blocks_2_layers_25_0_running_var': 'dense_blocks.2.layers.25.0.running_var', 'b_dense_blocks_2_layers_25_0_num_batches_tracked': 'dense_blocks.2.layers.25.0.num_batches_tracked', 'b_dense_blocks_2_layers_26_0_running_mean': 'dense_blocks.2.layers.26.0.running_mean', 'b_dense_blocks_2_layers_26_0_running_var': 'dense_blocks.2.layers.26.0.running_var', 'b_dense_blocks_2_layers_26_0_num_batches_tracked': 'dense_blocks.2.layers.26.0.num_batches_tracked', 'b_dense_blocks_2_layers_27_0_running_mean': 'dense_blocks.2.layers.27.0.running_mean', 'b_dense_blocks_2_layers_27_0_running_var': 'dense_blocks.2.layers.27.0.running_var', 'b_dense_blocks_2_layers_27_0_num_batches_tracked': 'dense_blocks.2.layers.27.0.num_batches_tracked', 'b_dense_blocks_2_layers_28_0_running_mean': 'dense_blocks.2.layers.28.0.running_mean', 'b_dense_blocks_2_layers_28_0_running_var': 'dense_blocks.2.layers.28.0.running_var', 'b_dense_blocks_2_layers_28_0_num_batches_tracked': 'dense_blocks.2.layers.28.0.num_batches_tracked', 'b_dense_blocks_2_layers_29_0_running_mean': 'dense_blocks.2.layers.29.0.running_mean', 'b_dense_blocks_2_layers_29_0_running_var': 'dense_blocks.2.layers.29.0.running_var', 'b_dense_blocks_2_layers_29_0_num_batches_tracked': 'dense_blocks.2.layers.29.0.num_batches_tracked', 'b_dense_blocks_2_layers_30_0_running_mean': 'dense_blocks.2.layers.30.0.running_mean', 'b_dense_blocks_2_layers_30_0_running_var': 'dense_blocks.2.layers.30.0.running_var', 'b_dense_blocks_2_layers_30_0_num_batches_tracked': 'dense_blocks.2.layers.30.0.num_batches_tracked', 'b_dense_blocks_2_layers_31_0_running_mean': 'dense_blocks.2.layers.31.0.running_mean', 'b_dense_blocks_2_layers_31_0_running_var': 'dense_blocks.2.layers.31.0.running_var', 'b_dense_blocks_2_layers_31_0_num_batches_tracked': 'dense_blocks.2.layers.31.0.num_batches_tracked', 'b_dense_blocks_2_layers_32_0_running_mean': 'dense_blocks.2.layers.32.0.running_mean', 'b_dense_blocks_2_layers_32_0_running_var': 'dense_blocks.2.layers.32.0.running_var', 'b_dense_blocks_2_layers_32_0_num_batches_tracked': 'dense_blocks.2.layers.32.0.num_batches_tracked', 'b_dense_blocks_2_layers_33_0_running_mean': 'dense_blocks.2.layers.33.0.running_mean', 'b_dense_blocks_2_layers_33_0_running_var': 'dense_blocks.2.layers.33.0.running_var', 'b_dense_blocks_2_layers_33_0_num_batches_tracked': 'dense_blocks.2.layers.33.0.num_batches_tracked', 'b_dense_blocks_2_layers_34_0_running_mean': 'dense_blocks.2.layers.34.0.running_mean', 'b_dense_blocks_2_layers_34_0_running_var': 'dense_blocks.2.layers.34.0.running_var', 'b_dense_blocks_2_layers_34_0_num_batches_tracked': 'dense_blocks.2.layers.34.0.num_batches_tracked', 'b_dense_blocks_2_layers_35_0_running_mean': 'dense_blocks.2.layers.35.0.running_mean', 'b_dense_blocks_2_layers_35_0_running_var': 'dense_blocks.2.layers.35.0.running_var', 'b_dense_blocks_2_layers_35_0_num_batches_tracked': 'dense_blocks.2.layers.35.0.num_batches_tracked', 'b_dense_blocks_2_layers_36_0_running_mean': 'dense_blocks.2.layers.36.0.running_mean', 'b_dense_blocks_2_layers_36_0_running_var': 'dense_blocks.2.layers.36.0.running_var', 'b_dense_blocks_2_layers_36_0_num_batches_tracked': 'dense_blocks.2.layers.36.0.num_batches_tracked', 'b_dense_blocks_2_layers_37_0_running_mean': 'dense_blocks.2.layers.37.0.running_mean', 'b_dense_blocks_2_layers_37_0_running_var': 'dense_blocks.2.layers.37.0.running_var', 'b_dense_blocks_2_layers_37_0_num_batches_tracked': 'dense_blocks.2.layers.37.0.num_batches_tracked', 'b_dense_blocks_2_layers_38_0_running_mean': 'dense_blocks.2.layers.38.0.running_mean', 'b_dense_blocks_2_layers_38_0_running_var': 'dense_blocks.2.layers.38.0.running_var', 'b_dense_blocks_2_layers_38_0_num_batches_tracked': 'dense_blocks.2.layers.38.0.num_batches_tracked', 'b_dense_blocks_2_layers_39_0_running_mean': 'dense_blocks.2.layers.39.0.running_mean', 'b_dense_blocks_2_layers_39_0_running_var': 'dense_blocks.2.layers.39.0.running_var', 'b_dense_blocks_2_layers_39_0_num_batches_tracked': 'dense_blocks.2.layers.39.0.num_batches_tracked', 'b_dense_blocks_2_layers_40_0_running_mean': 'dense_blocks.2.layers.40.0.running_mean', 'b_dense_blocks_2_layers_40_0_running_var': 'dense_blocks.2.layers.40.0.running_var', 'b_dense_blocks_2_layers_40_0_num_batches_tracked': 'dense_blocks.2.layers.40.0.num_batches_tracked', 'b_dense_blocks_2_layers_41_0_running_mean': 'dense_blocks.2.layers.41.0.running_mean', 'b_dense_blocks_2_layers_41_0_running_var': 'dense_blocks.2.layers.41.0.running_var', 'b_dense_blocks_2_layers_41_0_num_batches_tracked': 'dense_blocks.2.layers.41.0.num_batches_tracked', 'b_dense_blocks_2_layers_42_0_running_mean': 'dense_blocks.2.layers.42.0.running_mean', 'b_dense_blocks_2_layers_42_0_running_var': 'dense_blocks.2.layers.42.0.running_var', 'b_dense_blocks_2_layers_42_0_num_batches_tracked': 'dense_blocks.2.layers.42.0.num_batches_tracked', 'b_dense_blocks_2_layers_43_0_running_mean': 'dense_blocks.2.layers.43.0.running_mean', 'b_dense_blocks_2_layers_43_0_running_var': 'dense_blocks.2.layers.43.0.running_var', 'b_dense_blocks_2_layers_43_0_num_batches_tracked': 'dense_blocks.2.layers.43.0.num_batches_tracked', 'b_dense_blocks_2_layers_44_0_running_mean': 'dense_blocks.2.layers.44.0.running_mean', 'b_dense_blocks_2_layers_44_0_running_var': 'dense_blocks.2.layers.44.0.running_var', 'b_dense_blocks_2_layers_44_0_num_batches_tracked': 'dense_blocks.2.layers.44.0.num_batches_tracked', 'b_dense_blocks_2_layers_45_0_running_mean': 'dense_blocks.2.layers.45.0.running_mean', 'b_dense_blocks_2_layers_45_0_running_var': 'dense_blocks.2.layers.45.0.running_var', 'b_dense_blocks_2_layers_45_0_num_batches_tracked': 'dense_blocks.2.layers.45.0.num_batches_tracked', 'b_dense_blocks_2_layers_46_0_running_mean': 'dense_blocks.2.layers.46.0.running_mean', 'b_dense_blocks_2_layers_46_0_running_var': 'dense_blocks.2.layers.46.0.running_var', 'b_dense_blocks_2_layers_46_0_num_batches_tracked': 'dense_blocks.2.layers.46.0.num_batches_tracked', 'b_dense_blocks_2_layers_47_0_running_mean': 'dense_blocks.2.layers.47.0.running_mean', 'b_dense_blocks_2_layers_47_0_running_var': 'dense_blocks.2.layers.47.0.running_var', 'b_dense_blocks_2_layers_47_0_num_batches_tracked': 'dense_blocks.2.layers.47.0.num_batches_tracked', 'b_transition_layers_2_transition_0_running_mean': 'transition_layers.2.transition.0.running_mean', 'b_transition_layers_2_transition_0_running_var': 'transition_layers.2.transition.0.running_var', 'b_transition_layers_2_transition_0_num_batches_tracked': 'transition_layers.2.transition.0.num_batches_tracked', 'b_dense_blocks_3_layers_0_0_running_mean': 'dense_blocks.3.layers.0.0.running_mean', 'b_dense_blocks_3_layers_0_0_running_var': 'dense_blocks.3.layers.0.0.running_var', 'b_dense_blocks_3_layers_0_0_num_batches_tracked': 'dense_blocks.3.layers.0.0.num_batches_tracked', 'b_dense_blocks_3_layers_1_0_running_mean': 'dense_blocks.3.layers.1.0.running_mean', 'b_dense_blocks_3_layers_1_0_running_var': 'dense_blocks.3.layers.1.0.running_var', 'b_dense_blocks_3_layers_1_0_num_batches_tracked': 'dense_blocks.3.layers.1.0.num_batches_tracked', 'b_dense_blocks_3_layers_2_0_running_mean': 'dense_blocks.3.layers.2.0.running_mean', 'b_dense_blocks_3_layers_2_0_running_var': 'dense_blocks.3.layers.2.0.running_var', 'b_dense_blocks_3_layers_2_0_num_batches_tracked': 'dense_blocks.3.layers.2.0.num_batches_tracked', 'b_dense_blocks_3_layers_3_0_running_mean': 'dense_blocks.3.layers.3.0.running_mean', 'b_dense_blocks_3_layers_3_0_running_var': 'dense_blocks.3.layers.3.0.running_var', 'b_dense_blocks_3_layers_3_0_num_batches_tracked': 'dense_blocks.3.layers.3.0.num_batches_tracked', 'b_dense_blocks_3_layers_4_0_running_mean': 'dense_blocks.3.layers.4.0.running_mean', 'b_dense_blocks_3_layers_4_0_running_var': 'dense_blocks.3.layers.4.0.running_var', 'b_dense_blocks_3_layers_4_0_num_batches_tracked': 'dense_blocks.3.layers.4.0.num_batches_tracked', 'b_dense_blocks_3_layers_5_0_running_mean': 'dense_blocks.3.layers.5.0.running_mean', 'b_dense_blocks_3_layers_5_0_running_var': 'dense_blocks.3.layers.5.0.running_var', 'b_dense_blocks_3_layers_5_0_num_batches_tracked': 'dense_blocks.3.layers.5.0.num_batches_tracked', 'b_dense_blocks_3_layers_6_0_running_mean': 'dense_blocks.3.layers.6.0.running_mean', 'b_dense_blocks_3_layers_6_0_running_var': 'dense_blocks.3.layers.6.0.running_var', 'b_dense_blocks_3_layers_6_0_num_batches_tracked': 'dense_blocks.3.layers.6.0.num_batches_tracked', 'b_dense_blocks_3_layers_7_0_running_mean': 'dense_blocks.3.layers.7.0.running_mean', 'b_dense_blocks_3_layers_7_0_running_var': 'dense_blocks.3.layers.7.0.running_var', 'b_dense_blocks_3_layers_7_0_num_batches_tracked': 'dense_blocks.3.layers.7.0.num_batches_tracked', 'b_dense_blocks_3_layers_8_0_running_mean': 'dense_blocks.3.layers.8.0.running_mean', 'b_dense_blocks_3_layers_8_0_running_var': 'dense_blocks.3.layers.8.0.running_var', 'b_dense_blocks_3_layers_8_0_num_batches_tracked': 'dense_blocks.3.layers.8.0.num_batches_tracked', 'b_dense_blocks_3_layers_9_0_running_mean': 'dense_blocks.3.layers.9.0.running_mean', 'b_dense_blocks_3_layers_9_0_running_var': 'dense_blocks.3.layers.9.0.running_var', 'b_dense_blocks_3_layers_9_0_num_batches_tracked': 'dense_blocks.3.layers.9.0.num_batches_tracked', 'b_dense_blocks_3_layers_10_0_running_mean': 'dense_blocks.3.layers.10.0.running_mean', 'b_dense_blocks_3_layers_10_0_running_var': 'dense_blocks.3.layers.10.0.running_var', 'b_dense_blocks_3_layers_10_0_num_batches_tracked': 'dense_blocks.3.layers.10.0.num_batches_tracked', 'b_dense_blocks_3_layers_11_0_running_mean': 'dense_blocks.3.layers.11.0.running_mean', 'b_dense_blocks_3_layers_11_0_running_var': 'dense_blocks.3.layers.11.0.running_var', 'b_dense_blocks_3_layers_11_0_num_batches_tracked': 'dense_blocks.3.layers.11.0.num_batches_tracked', 'b_dense_blocks_3_layers_12_0_running_mean': 'dense_blocks.3.layers.12.0.running_mean', 'b_dense_blocks_3_layers_12_0_running_var': 'dense_blocks.3.layers.12.0.running_var', 'b_dense_blocks_3_layers_12_0_num_batches_tracked': 'dense_blocks.3.layers.12.0.num_batches_tracked', 'b_dense_blocks_3_layers_13_0_running_mean': 'dense_blocks.3.layers.13.0.running_mean', 'b_dense_blocks_3_layers_13_0_running_var': 'dense_blocks.3.layers.13.0.running_var', 'b_dense_blocks_3_layers_13_0_num_batches_tracked': 'dense_blocks.3.layers.13.0.num_batches_tracked', 'b_dense_blocks_3_layers_14_0_running_mean': 'dense_blocks.3.layers.14.0.running_mean', 'b_dense_blocks_3_layers_14_0_running_var': 'dense_blocks.3.layers.14.0.running_var', 'b_dense_blocks_3_layers_14_0_num_batches_tracked': 'dense_blocks.3.layers.14.0.num_batches_tracked', 'b_dense_blocks_3_layers_15_0_running_mean': 'dense_blocks.3.layers.15.0.running_mean', 'b_dense_blocks_3_layers_15_0_running_var': 'dense_blocks.3.layers.15.0.running_var', 'b_dense_blocks_3_layers_15_0_num_batches_tracked': 'dense_blocks.3.layers.15.0.num_batches_tracked', 'b_dense_blocks_3_layers_16_0_running_mean': 'dense_blocks.3.layers.16.0.running_mean', 'b_dense_blocks_3_layers_16_0_running_var': 'dense_blocks.3.layers.16.0.running_var', 'b_dense_blocks_3_layers_16_0_num_batches_tracked': 'dense_blocks.3.layers.16.0.num_batches_tracked', 'b_dense_blocks_3_layers_17_0_running_mean': 'dense_blocks.3.layers.17.0.running_mean', 'b_dense_blocks_3_layers_17_0_running_var': 'dense_blocks.3.layers.17.0.running_var', 'b_dense_blocks_3_layers_17_0_num_batches_tracked': 'dense_blocks.3.layers.17.0.num_batches_tracked', 'b_dense_blocks_3_layers_18_0_running_mean': 'dense_blocks.3.layers.18.0.running_mean', 'b_dense_blocks_3_layers_18_0_running_var': 'dense_blocks.3.layers.18.0.running_var', 'b_dense_blocks_3_layers_18_0_num_batches_tracked': 'dense_blocks.3.layers.18.0.num_batches_tracked', 'b_dense_blocks_3_layers_19_0_running_mean': 'dense_blocks.3.layers.19.0.running_mean', 'b_dense_blocks_3_layers_19_0_running_var': 'dense_blocks.3.layers.19.0.running_var', 'b_dense_blocks_3_layers_19_0_num_batches_tracked': 'dense_blocks.3.layers.19.0.num_batches_tracked', 'b_dense_blocks_3_layers_20_0_running_mean': 'dense_blocks.3.layers.20.0.running_mean', 'b_dense_blocks_3_layers_20_0_running_var': 'dense_blocks.3.layers.20.0.running_var', 'b_dense_blocks_3_layers_20_0_num_batches_tracked': 'dense_blocks.3.layers.20.0.num_batches_tracked', 'b_dense_blocks_3_layers_21_0_running_mean': 'dense_blocks.3.layers.21.0.running_mean', 'b_dense_blocks_3_layers_21_0_running_var': 'dense_blocks.3.layers.21.0.running_var', 'b_dense_blocks_3_layers_21_0_num_batches_tracked': 'dense_blocks.3.layers.21.0.num_batches_tracked', 'b_dense_blocks_3_layers_22_0_running_mean': 'dense_blocks.3.layers.22.0.running_mean', 'b_dense_blocks_3_layers_22_0_running_var': 'dense_blocks.3.layers.22.0.running_var', 'b_dense_blocks_3_layers_22_0_num_batches_tracked': 'dense_blocks.3.layers.22.0.num_batches_tracked', 'b_dense_blocks_3_layers_23_0_running_mean': 'dense_blocks.3.layers.23.0.running_mean', 'b_dense_blocks_3_layers_23_0_running_var': 'dense_blocks.3.layers.23.0.running_var', 'b_dense_blocks_3_layers_23_0_num_batches_tracked': 'dense_blocks.3.layers.23.0.num_batches_tracked', 'b_dense_blocks_3_layers_24_0_running_mean': 'dense_blocks.3.layers.24.0.running_mean', 'b_dense_blocks_3_layers_24_0_running_var': 'dense_blocks.3.layers.24.0.running_var', 'b_dense_blocks_3_layers_24_0_num_batches_tracked': 'dense_blocks.3.layers.24.0.num_batches_tracked', 'b_dense_blocks_3_layers_25_0_running_mean': 'dense_blocks.3.layers.25.0.running_mean', 'b_dense_blocks_3_layers_25_0_running_var': 'dense_blocks.3.layers.25.0.running_var', 'b_dense_blocks_3_layers_25_0_num_batches_tracked': 'dense_blocks.3.layers.25.0.num_batches_tracked', 'b_dense_blocks_3_layers_26_0_running_mean': 'dense_blocks.3.layers.26.0.running_mean', 'b_dense_blocks_3_layers_26_0_running_var': 'dense_blocks.3.layers.26.0.running_var', 'b_dense_blocks_3_layers_26_0_num_batches_tracked': 'dense_blocks.3.layers.26.0.num_batches_tracked', 'b_dense_blocks_3_layers_27_0_running_mean': 'dense_blocks.3.layers.27.0.running_mean', 'b_dense_blocks_3_layers_27_0_running_var': 'dense_blocks.3.layers.27.0.running_var', 'b_dense_blocks_3_layers_27_0_num_batches_tracked': 'dense_blocks.3.layers.27.0.num_batches_tracked', 'b_dense_blocks_3_layers_28_0_running_mean': 'dense_blocks.3.layers.28.0.running_mean', 'b_dense_blocks_3_layers_28_0_running_var': 'dense_blocks.3.layers.28.0.running_var', 'b_dense_blocks_3_layers_28_0_num_batches_tracked': 'dense_blocks.3.layers.28.0.num_batches_tracked', 'b_dense_blocks_3_layers_29_0_running_mean': 'dense_blocks.3.layers.29.0.running_mean', 'b_dense_blocks_3_layers_29_0_running_var': 'dense_blocks.3.layers.29.0.running_var', 'b_dense_blocks_3_layers_29_0_num_batches_tracked': 'dense_blocks.3.layers.29.0.num_batches_tracked', 'b_dense_blocks_3_layers_30_0_running_mean': 'dense_blocks.3.layers.30.0.running_mean', 'b_dense_blocks_3_layers_30_0_running_var': 'dense_blocks.3.layers.30.0.running_var', 'b_dense_blocks_3_layers_30_0_num_batches_tracked': 'dense_blocks.3.layers.30.0.num_batches_tracked', 'b_dense_blocks_3_layers_31_0_running_mean': 'dense_blocks.3.layers.31.0.running_mean', 'b_dense_blocks_3_layers_31_0_running_var': 'dense_blocks.3.layers.31.0.running_var', 'b_dense_blocks_3_layers_31_0_num_batches_tracked': 'dense_blocks.3.layers.31.0.num_batches_tracked', 'b_final_bn_running_mean': 'final_bn.running_mean', 'b_final_bn_running_var': 'final_bn.running_var', 'b_final_bn_num_batches_tracked': 'final_bn.num_batches_tracked'}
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
        'p_features_0_weight'
        'p_features_1_weight'
        'p_features_1_bias'
        'p_dense_blocks_0_layers_0_0_weight'
        'p_dense_blocks_0_layers_0_0_bias'
        'p_dense_blocks_0_layers_0_2_weight'
        'p_dense_blocks_0_layers_1_0_weight'
        'p_dense_blocks_0_layers_1_0_bias'
        'p_dense_blocks_0_layers_1_2_weight'
        'p_dense_blocks_0_layers_2_0_weight'
        'p_dense_blocks_0_layers_2_0_bias'
        'p_dense_blocks_0_layers_2_2_weight'
        'p_dense_blocks_0_layers_3_0_weight'
        'p_dense_blocks_0_layers_3_0_bias'
        'p_dense_blocks_0_layers_3_2_weight'
        'p_dense_blocks_0_layers_4_0_weight'
        'p_dense_blocks_0_layers_4_0_bias'
        'p_dense_blocks_0_layers_4_2_weight'
        'p_dense_blocks_0_layers_5_0_weight'
        'p_dense_blocks_0_layers_5_0_bias'
        'p_dense_blocks_0_layers_5_2_weight'
        'p_transition_layers_0_transition_0_weight'
        'p_transition_layers_0_transition_0_bias'
        'p_transition_layers_0_transition_2_weight'
        'p_dense_blocks_1_layers_0_0_weight'
        'p_dense_blocks_1_layers_0_0_bias'
        'p_dense_blocks_1_layers_0_2_weight'
        'p_dense_blocks_1_layers_1_0_weight'
        'p_dense_blocks_1_layers_1_0_bias'
        'p_dense_blocks_1_layers_1_2_weight'
        'p_dense_blocks_1_layers_2_0_weight'
        'p_dense_blocks_1_layers_2_0_bias'
        'p_dense_blocks_1_layers_2_2_weight'
        'p_dense_blocks_1_layers_3_0_weight'
        'p_dense_blocks_1_layers_3_0_bias'
        'p_dense_blocks_1_layers_3_2_weight'
        'p_dense_blocks_1_layers_4_0_weight'
        'p_dense_blocks_1_layers_4_0_bias'
        'p_dense_blocks_1_layers_4_2_weight'
        'p_dense_blocks_1_layers_5_0_weight'
        'p_dense_blocks_1_layers_5_0_bias'
        'p_dense_blocks_1_layers_5_2_weight'
        'p_dense_blocks_1_layers_6_0_weight'
        'p_dense_blocks_1_layers_6_0_bias'
        'p_dense_blocks_1_layers_6_2_weight'
        'p_dense_blocks_1_layers_7_0_weight'
        'p_dense_blocks_1_layers_7_0_bias'
        'p_dense_blocks_1_layers_7_2_weight'
        'p_dense_blocks_1_layers_8_0_weight'
        'p_dense_blocks_1_layers_8_0_bias'
        'p_dense_blocks_1_layers_8_2_weight'
        'p_dense_blocks_1_layers_9_0_weight'
        'p_dense_blocks_1_layers_9_0_bias'
        'p_dense_blocks_1_layers_9_2_weight'
        'p_dense_blocks_1_layers_10_0_weight'
        'p_dense_blocks_1_layers_10_0_bias'
        'p_dense_blocks_1_layers_10_2_weight'
        'p_dense_blocks_1_layers_11_0_weight'
        'p_dense_blocks_1_layers_11_0_bias'
        'p_dense_blocks_1_layers_11_2_weight'
        'p_transition_layers_1_transition_0_weight'
        'p_transition_layers_1_transition_0_bias'
        'p_transition_layers_1_transition_2_weight'
        'p_dense_blocks_2_layers_0_0_weight'
        'p_dense_blocks_2_layers_0_0_bias'
        'p_dense_blocks_2_layers_0_2_weight'
        'p_dense_blocks_2_layers_1_0_weight'
        'p_dense_blocks_2_layers_1_0_bias'
        'p_dense_blocks_2_layers_1_2_weight'
        'p_dense_blocks_2_layers_2_0_weight'
        'p_dense_blocks_2_layers_2_0_bias'
        'p_dense_blocks_2_layers_2_2_weight'
        'p_dense_blocks_2_layers_3_0_weight'
        'p_dense_blocks_2_layers_3_0_bias'
        'p_dense_blocks_2_layers_3_2_weight'
        'p_dense_blocks_2_layers_4_0_weight'
        'p_dense_blocks_2_layers_4_0_bias'
        'p_dense_blocks_2_layers_4_2_weight'
        'p_dense_blocks_2_layers_5_0_weight'
        'p_dense_blocks_2_layers_5_0_bias'
        'p_dense_blocks_2_layers_5_2_weight'
        'p_dense_blocks_2_layers_6_0_weight'
        'p_dense_blocks_2_layers_6_0_bias'
        'p_dense_blocks_2_layers_6_2_weight'
        'p_dense_blocks_2_layers_7_0_weight'
        'p_dense_blocks_2_layers_7_0_bias'
        'p_dense_blocks_2_layers_7_2_weight'
        'p_dense_blocks_2_layers_8_0_weight'
        'p_dense_blocks_2_layers_8_0_bias'
        'p_dense_blocks_2_layers_8_2_weight'
        'p_dense_blocks_2_layers_9_0_weight'
        'p_dense_blocks_2_layers_9_0_bias'
        'p_dense_blocks_2_layers_9_2_weight'
        'p_dense_blocks_2_layers_10_0_weight'
        'p_dense_blocks_2_layers_10_0_bias'
        'p_dense_blocks_2_layers_10_2_weight'
        'p_dense_blocks_2_layers_11_0_weight'
        'p_dense_blocks_2_layers_11_0_bias'
        'p_dense_blocks_2_layers_11_2_weight'
        'p_dense_blocks_2_layers_12_0_weight'
        'p_dense_blocks_2_layers_12_0_bias'
        'p_dense_blocks_2_layers_12_2_weight'
        'p_dense_blocks_2_layers_13_0_weight'
        'p_dense_blocks_2_layers_13_0_bias'
        'p_dense_blocks_2_layers_13_2_weight'
        'p_dense_blocks_2_layers_14_0_weight'
        'p_dense_blocks_2_layers_14_0_bias'
        'p_dense_blocks_2_layers_14_2_weight'
        'p_dense_blocks_2_layers_15_0_weight'
        'p_dense_blocks_2_layers_15_0_bias'
        'p_dense_blocks_2_layers_15_2_weight'
        'p_dense_blocks_2_layers_16_0_weight'
        'p_dense_blocks_2_layers_16_0_bias'
        'p_dense_blocks_2_layers_16_2_weight'
        'p_dense_blocks_2_layers_17_0_weight'
        'p_dense_blocks_2_layers_17_0_bias'
        'p_dense_blocks_2_layers_17_2_weight'
        'p_dense_blocks_2_layers_18_0_weight'
        'p_dense_blocks_2_layers_18_0_bias'
        'p_dense_blocks_2_layers_18_2_weight'
        'p_dense_blocks_2_layers_19_0_weight'
        'p_dense_blocks_2_layers_19_0_bias'
        'p_dense_blocks_2_layers_19_2_weight'
        'p_dense_blocks_2_layers_20_0_weight'
        'p_dense_blocks_2_layers_20_0_bias'
        'p_dense_blocks_2_layers_20_2_weight'
        'p_dense_blocks_2_layers_21_0_weight'
        'p_dense_blocks_2_layers_21_0_bias'
        'p_dense_blocks_2_layers_21_2_weight'
        'p_dense_blocks_2_layers_22_0_weight'
        'p_dense_blocks_2_layers_22_0_bias'
        'p_dense_blocks_2_layers_22_2_weight'
        'p_dense_blocks_2_layers_23_0_weight'
        'p_dense_blocks_2_layers_23_0_bias'
        'p_dense_blocks_2_layers_23_2_weight'
        'p_dense_blocks_2_layers_24_0_weight'
        'p_dense_blocks_2_layers_24_0_bias'
        'p_dense_blocks_2_layers_24_2_weight'
        'p_dense_blocks_2_layers_25_0_weight'
        'p_dense_blocks_2_layers_25_0_bias'
        'p_dense_blocks_2_layers_25_2_weight'
        'p_dense_blocks_2_layers_26_0_weight'
        'p_dense_blocks_2_layers_26_0_bias'
        'p_dense_blocks_2_layers_26_2_weight'
        'p_dense_blocks_2_layers_27_0_weight'
        'p_dense_blocks_2_layers_27_0_bias'
        'p_dense_blocks_2_layers_27_2_weight'
        'p_dense_blocks_2_layers_28_0_weight'
        'p_dense_blocks_2_layers_28_0_bias'
        'p_dense_blocks_2_layers_28_2_weight'
        'p_dense_blocks_2_layers_29_0_weight'
        'p_dense_blocks_2_layers_29_0_bias'
        'p_dense_blocks_2_layers_29_2_weight'
        'p_dense_blocks_2_layers_30_0_weight'
        'p_dense_blocks_2_layers_30_0_bias'
        'p_dense_blocks_2_layers_30_2_weight'
        'p_dense_blocks_2_layers_31_0_weight'
        'p_dense_blocks_2_layers_31_0_bias'
        'p_dense_blocks_2_layers_31_2_weight'
        'p_dense_blocks_2_layers_32_0_weight'
        'p_dense_blocks_2_layers_32_0_bias'
        'p_dense_blocks_2_layers_32_2_weight'
        'p_dense_blocks_2_layers_33_0_weight'
        'p_dense_blocks_2_layers_33_0_bias'
        'p_dense_blocks_2_layers_33_2_weight'
        'p_dense_blocks_2_layers_34_0_weight'
        'p_dense_blocks_2_layers_34_0_bias'
        'p_dense_blocks_2_layers_34_2_weight'
        'p_dense_blocks_2_layers_35_0_weight'
        'p_dense_blocks_2_layers_35_0_bias'
        'p_dense_blocks_2_layers_35_2_weight'
        'p_dense_blocks_2_layers_36_0_weight'
        'p_dense_blocks_2_layers_36_0_bias'
        'p_dense_blocks_2_layers_36_2_weight'
        'p_dense_blocks_2_layers_37_0_weight'
        'p_dense_blocks_2_layers_37_0_bias'
        'p_dense_blocks_2_layers_37_2_weight'
        'p_dense_blocks_2_layers_38_0_weight'
        'p_dense_blocks_2_layers_38_0_bias'
        'p_dense_blocks_2_layers_38_2_weight'
        'p_dense_blocks_2_layers_39_0_weight'
        'p_dense_blocks_2_layers_39_0_bias'
        'p_dense_blocks_2_layers_39_2_weight'
        'p_dense_blocks_2_layers_40_0_weight'
        'p_dense_blocks_2_layers_40_0_bias'
        'p_dense_blocks_2_layers_40_2_weight'
        'p_dense_blocks_2_layers_41_0_weight'
        'p_dense_blocks_2_layers_41_0_bias'
        'p_dense_blocks_2_layers_41_2_weight'
        'p_dense_blocks_2_layers_42_0_weight'
        'p_dense_blocks_2_layers_42_0_bias'
        'p_dense_blocks_2_layers_42_2_weight'
        'p_dense_blocks_2_layers_43_0_weight'
        'p_dense_blocks_2_layers_43_0_bias'
        'p_dense_blocks_2_layers_43_2_weight'
        'p_dense_blocks_2_layers_44_0_weight'
        'p_dense_blocks_2_layers_44_0_bias'
        'p_dense_blocks_2_layers_44_2_weight'
        'p_dense_blocks_2_layers_45_0_weight'
        'p_dense_blocks_2_layers_45_0_bias'
        'p_dense_blocks_2_layers_45_2_weight'
        'p_dense_blocks_2_layers_46_0_weight'
        'p_dense_blocks_2_layers_46_0_bias'
        'p_dense_blocks_2_layers_46_2_weight'
        'p_dense_blocks_2_layers_47_0_weight'
        'p_dense_blocks_2_layers_47_0_bias'
        'p_dense_blocks_2_layers_47_2_weight'
        'p_transition_layers_2_transition_0_weight'
        'p_transition_layers_2_transition_0_bias'
        'p_transition_layers_2_transition_2_weight'
        'p_dense_blocks_3_layers_0_0_weight'
        'p_dense_blocks_3_layers_0_0_bias'
        'p_dense_blocks_3_layers_0_2_weight'
        'p_dense_blocks_3_layers_1_0_weight'
        'p_dense_blocks_3_layers_1_0_bias'
        'p_dense_blocks_3_layers_1_2_weight'
        'p_dense_blocks_3_layers_2_0_weight'
        'p_dense_blocks_3_layers_2_0_bias'
        'p_dense_blocks_3_layers_2_2_weight'
        'p_dense_blocks_3_layers_3_0_weight'
        'p_dense_blocks_3_layers_3_0_bias'
        'p_dense_blocks_3_layers_3_2_weight'
        'p_dense_blocks_3_layers_4_0_weight'
        'p_dense_blocks_3_layers_4_0_bias'
        'p_dense_blocks_3_layers_4_2_weight'
        'p_dense_blocks_3_layers_5_0_weight'
        'p_dense_blocks_3_layers_5_0_bias'
        'p_dense_blocks_3_layers_5_2_weight'
        'p_dense_blocks_3_layers_6_0_weight'
        'p_dense_blocks_3_layers_6_0_bias'
        'p_dense_blocks_3_layers_6_2_weight'
        'p_dense_blocks_3_layers_7_0_weight'
        'p_dense_blocks_3_layers_7_0_bias'
        'p_dense_blocks_3_layers_7_2_weight'
        'p_dense_blocks_3_layers_8_0_weight'
        'p_dense_blocks_3_layers_8_0_bias'
        'p_dense_blocks_3_layers_8_2_weight'
        'p_dense_blocks_3_layers_9_0_weight'
        'p_dense_blocks_3_layers_9_0_bias'
        'p_dense_blocks_3_layers_9_2_weight'
        'p_dense_blocks_3_layers_10_0_weight'
        'p_dense_blocks_3_layers_10_0_bias'
        'p_dense_blocks_3_layers_10_2_weight'
        'p_dense_blocks_3_layers_11_0_weight'
        'p_dense_blocks_3_layers_11_0_bias'
        'p_dense_blocks_3_layers_11_2_weight'
        'p_dense_blocks_3_layers_12_0_weight'
        'p_dense_blocks_3_layers_12_0_bias'
        'p_dense_blocks_3_layers_12_2_weight'
        'p_dense_blocks_3_layers_13_0_weight'
        'p_dense_blocks_3_layers_13_0_bias'
        'p_dense_blocks_3_layers_13_2_weight'
        'p_dense_blocks_3_layers_14_0_weight'
        'p_dense_blocks_3_layers_14_0_bias'
        'p_dense_blocks_3_layers_14_2_weight'
        'p_dense_blocks_3_layers_15_0_weight'
        'p_dense_blocks_3_layers_15_0_bias'
        'p_dense_blocks_3_layers_15_2_weight'
        'p_dense_blocks_3_layers_16_0_weight'
        'p_dense_blocks_3_layers_16_0_bias'
        'p_dense_blocks_3_layers_16_2_weight'
        'p_dense_blocks_3_layers_17_0_weight'
        'p_dense_blocks_3_layers_17_0_bias'
        'p_dense_blocks_3_layers_17_2_weight'
        'p_dense_blocks_3_layers_18_0_weight'
        'p_dense_blocks_3_layers_18_0_bias'
        'p_dense_blocks_3_layers_18_2_weight'
        'p_dense_blocks_3_layers_19_0_weight'
        'p_dense_blocks_3_layers_19_0_bias'
        'p_dense_blocks_3_layers_19_2_weight'
        'p_dense_blocks_3_layers_20_0_weight'
        'p_dense_blocks_3_layers_20_0_bias'
        'p_dense_blocks_3_layers_20_2_weight'
        'p_dense_blocks_3_layers_21_0_weight'
        'p_dense_blocks_3_layers_21_0_bias'
        'p_dense_blocks_3_layers_21_2_weight'
        'p_dense_blocks_3_layers_22_0_weight'
        'p_dense_blocks_3_layers_22_0_bias'
        'p_dense_blocks_3_layers_22_2_weight'
        'p_dense_blocks_3_layers_23_0_weight'
        'p_dense_blocks_3_layers_23_0_bias'
        'p_dense_blocks_3_layers_23_2_weight'
        'p_dense_blocks_3_layers_24_0_weight'
        'p_dense_blocks_3_layers_24_0_bias'
        'p_dense_blocks_3_layers_24_2_weight'
        'p_dense_blocks_3_layers_25_0_weight'
        'p_dense_blocks_3_layers_25_0_bias'
        'p_dense_blocks_3_layers_25_2_weight'
        'p_dense_blocks_3_layers_26_0_weight'
        'p_dense_blocks_3_layers_26_0_bias'
        'p_dense_blocks_3_layers_26_2_weight'
        'p_dense_blocks_3_layers_27_0_weight'
        'p_dense_blocks_3_layers_27_0_bias'
        'p_dense_blocks_3_layers_27_2_weight'
        'p_dense_blocks_3_layers_28_0_weight'
        'p_dense_blocks_3_layers_28_0_bias'
        'p_dense_blocks_3_layers_28_2_weight'
        'p_dense_blocks_3_layers_29_0_weight'
        'p_dense_blocks_3_layers_29_0_bias'
        'p_dense_blocks_3_layers_29_2_weight'
        'p_dense_blocks_3_layers_30_0_weight'
        'p_dense_blocks_3_layers_30_0_bias'
        'p_dense_blocks_3_layers_30_2_weight'
        'p_dense_blocks_3_layers_31_0_weight'
        'p_dense_blocks_3_layers_31_0_bias'
        'p_dense_blocks_3_layers_31_2_weight'
        'p_final_bn_weight'
        'p_final_bn_bias'
        'p_classifier_weight'
        'p_classifier_bias'
        'b_features_1_running_mean'
        'b_features_1_running_var'
        'b_features_1_num_batches_tracked'
        'b_dense_blocks_0_layers_0_0_running_mean'
        'b_dense_blocks_0_layers_0_0_running_var'
        'b_dense_blocks_0_layers_0_0_num_batches_tracked'
        'b_dense_blocks_0_layers_1_0_running_mean'
        'b_dense_blocks_0_layers_1_0_running_var'
        'b_dense_blocks_0_layers_1_0_num_batches_tracked'
        'b_dense_blocks_0_layers_2_0_running_mean'
        'b_dense_blocks_0_layers_2_0_running_var'
        'b_dense_blocks_0_layers_2_0_num_batches_tracked'
        'b_dense_blocks_0_layers_3_0_running_mean'
        'b_dense_blocks_0_layers_3_0_running_var'
        'b_dense_blocks_0_layers_3_0_num_batches_tracked'
        'b_dense_blocks_0_layers_4_0_running_mean'
        'b_dense_blocks_0_layers_4_0_running_var'
        'b_dense_blocks_0_layers_4_0_num_batches_tracked'
        'b_dense_blocks_0_layers_5_0_running_mean'
        'b_dense_blocks_0_layers_5_0_running_var'
        'b_dense_blocks_0_layers_5_0_num_batches_tracked'
        'b_transition_layers_0_transition_0_running_mean'
        'b_transition_layers_0_transition_0_running_var'
        'b_transition_layers_0_transition_0_num_batches_tracked'
        'b_dense_blocks_1_layers_0_0_running_mean'
        'b_dense_blocks_1_layers_0_0_running_var'
        'b_dense_blocks_1_layers_0_0_num_batches_tracked'
        'b_dense_blocks_1_layers_1_0_running_mean'
        'b_dense_blocks_1_layers_1_0_running_var'
        'b_dense_blocks_1_layers_1_0_num_batches_tracked'
        'b_dense_blocks_1_layers_2_0_running_mean'
        'b_dense_blocks_1_layers_2_0_running_var'
        'b_dense_blocks_1_layers_2_0_num_batches_tracked'
        'b_dense_blocks_1_layers_3_0_running_mean'
        'b_dense_blocks_1_layers_3_0_running_var'
        'b_dense_blocks_1_layers_3_0_num_batches_tracked'
        'b_dense_blocks_1_layers_4_0_running_mean'
        'b_dense_blocks_1_layers_4_0_running_var'
        'b_dense_blocks_1_layers_4_0_num_batches_tracked'
        'b_dense_blocks_1_layers_5_0_running_mean'
        'b_dense_blocks_1_layers_5_0_running_var'
        'b_dense_blocks_1_layers_5_0_num_batches_tracked'
        'b_dense_blocks_1_layers_6_0_running_mean'
        'b_dense_blocks_1_layers_6_0_running_var'
        'b_dense_blocks_1_layers_6_0_num_batches_tracked'
        'b_dense_blocks_1_layers_7_0_running_mean'
        'b_dense_blocks_1_layers_7_0_running_var'
        'b_dense_blocks_1_layers_7_0_num_batches_tracked'
        'b_dense_blocks_1_layers_8_0_running_mean'
        'b_dense_blocks_1_layers_8_0_running_var'
        'b_dense_blocks_1_layers_8_0_num_batches_tracked'
        'b_dense_blocks_1_layers_9_0_running_mean'
        'b_dense_blocks_1_layers_9_0_running_var'
        'b_dense_blocks_1_layers_9_0_num_batches_tracked'
        'b_dense_blocks_1_layers_10_0_running_mean'
        'b_dense_blocks_1_layers_10_0_running_var'
        'b_dense_blocks_1_layers_10_0_num_batches_tracked'
        'b_dense_blocks_1_layers_11_0_running_mean'
        'b_dense_blocks_1_layers_11_0_running_var'
        'b_dense_blocks_1_layers_11_0_num_batches_tracked'
        'b_transition_layers_1_transition_0_running_mean'
        'b_transition_layers_1_transition_0_running_var'
        'b_transition_layers_1_transition_0_num_batches_tracked'
        'b_dense_blocks_2_layers_0_0_running_mean'
        'b_dense_blocks_2_layers_0_0_running_var'
        'b_dense_blocks_2_layers_0_0_num_batches_tracked'
        'b_dense_blocks_2_layers_1_0_running_mean'
        'b_dense_blocks_2_layers_1_0_running_var'
        'b_dense_blocks_2_layers_1_0_num_batches_tracked'
        'b_dense_blocks_2_layers_2_0_running_mean'
        'b_dense_blocks_2_layers_2_0_running_var'
        'b_dense_blocks_2_layers_2_0_num_batches_tracked'
        'b_dense_blocks_2_layers_3_0_running_mean'
        'b_dense_blocks_2_layers_3_0_running_var'
        'b_dense_blocks_2_layers_3_0_num_batches_tracked'
        'b_dense_blocks_2_layers_4_0_running_mean'
        'b_dense_blocks_2_layers_4_0_running_var'
        'b_dense_blocks_2_layers_4_0_num_batches_tracked'
        'b_dense_blocks_2_layers_5_0_running_mean'
        'b_dense_blocks_2_layers_5_0_running_var'
        'b_dense_blocks_2_layers_5_0_num_batches_tracked'
        'b_dense_blocks_2_layers_6_0_running_mean'
        'b_dense_blocks_2_layers_6_0_running_var'
        'b_dense_blocks_2_layers_6_0_num_batches_tracked'
        'b_dense_blocks_2_layers_7_0_running_mean'
        'b_dense_blocks_2_layers_7_0_running_var'
        'b_dense_blocks_2_layers_7_0_num_batches_tracked'
        'b_dense_blocks_2_layers_8_0_running_mean'
        'b_dense_blocks_2_layers_8_0_running_var'
        'b_dense_blocks_2_layers_8_0_num_batches_tracked'
        'b_dense_blocks_2_layers_9_0_running_mean'
        'b_dense_blocks_2_layers_9_0_running_var'
        'b_dense_blocks_2_layers_9_0_num_batches_tracked'
        'b_dense_blocks_2_layers_10_0_running_mean'
        'b_dense_blocks_2_layers_10_0_running_var'
        'b_dense_blocks_2_layers_10_0_num_batches_tracked'
        'b_dense_blocks_2_layers_11_0_running_mean'
        'b_dense_blocks_2_layers_11_0_running_var'
        'b_dense_blocks_2_layers_11_0_num_batches_tracked'
        'b_dense_blocks_2_layers_12_0_running_mean'
        'b_dense_blocks_2_layers_12_0_running_var'
        'b_dense_blocks_2_layers_12_0_num_batches_tracked'
        'b_dense_blocks_2_layers_13_0_running_mean'
        'b_dense_blocks_2_layers_13_0_running_var'
        'b_dense_blocks_2_layers_13_0_num_batches_tracked'
        'b_dense_blocks_2_layers_14_0_running_mean'
        'b_dense_blocks_2_layers_14_0_running_var'
        'b_dense_blocks_2_layers_14_0_num_batches_tracked'
        'b_dense_blocks_2_layers_15_0_running_mean'
        'b_dense_blocks_2_layers_15_0_running_var'
        'b_dense_blocks_2_layers_15_0_num_batches_tracked'
        'b_dense_blocks_2_layers_16_0_running_mean'
        'b_dense_blocks_2_layers_16_0_running_var'
        'b_dense_blocks_2_layers_16_0_num_batches_tracked'
        'b_dense_blocks_2_layers_17_0_running_mean'
        'b_dense_blocks_2_layers_17_0_running_var'
        'b_dense_blocks_2_layers_17_0_num_batches_tracked'
        'b_dense_blocks_2_layers_18_0_running_mean'
        'b_dense_blocks_2_layers_18_0_running_var'
        'b_dense_blocks_2_layers_18_0_num_batches_tracked'
        'b_dense_blocks_2_layers_19_0_running_mean'
        'b_dense_blocks_2_layers_19_0_running_var'
        'b_dense_blocks_2_layers_19_0_num_batches_tracked'
        'b_dense_blocks_2_layers_20_0_running_mean'
        'b_dense_blocks_2_layers_20_0_running_var'
        'b_dense_blocks_2_layers_20_0_num_batches_tracked'
        'b_dense_blocks_2_layers_21_0_running_mean'
        'b_dense_blocks_2_layers_21_0_running_var'
        'b_dense_blocks_2_layers_21_0_num_batches_tracked'
        'b_dense_blocks_2_layers_22_0_running_mean'
        'b_dense_blocks_2_layers_22_0_running_var'
        'b_dense_blocks_2_layers_22_0_num_batches_tracked'
        'b_dense_blocks_2_layers_23_0_running_mean'
        'b_dense_blocks_2_layers_23_0_running_var'
        'b_dense_blocks_2_layers_23_0_num_batches_tracked'
        'b_dense_blocks_2_layers_24_0_running_mean'
        'b_dense_blocks_2_layers_24_0_running_var'
        'b_dense_blocks_2_layers_24_0_num_batches_tracked'
        'b_dense_blocks_2_layers_25_0_running_mean'
        'b_dense_blocks_2_layers_25_0_running_var'
        'b_dense_blocks_2_layers_25_0_num_batches_tracked'
        'b_dense_blocks_2_layers_26_0_running_mean'
        'b_dense_blocks_2_layers_26_0_running_var'
        'b_dense_blocks_2_layers_26_0_num_batches_tracked'
        'b_dense_blocks_2_layers_27_0_running_mean'
        'b_dense_blocks_2_layers_27_0_running_var'
        'b_dense_blocks_2_layers_27_0_num_batches_tracked'
        'b_dense_blocks_2_layers_28_0_running_mean'
        'b_dense_blocks_2_layers_28_0_running_var'
        'b_dense_blocks_2_layers_28_0_num_batches_tracked'
        'b_dense_blocks_2_layers_29_0_running_mean'
        'b_dense_blocks_2_layers_29_0_running_var'
        'b_dense_blocks_2_layers_29_0_num_batches_tracked'
        'b_dense_blocks_2_layers_30_0_running_mean'
        'b_dense_blocks_2_layers_30_0_running_var'
        'b_dense_blocks_2_layers_30_0_num_batches_tracked'
        'b_dense_blocks_2_layers_31_0_running_mean'
        'b_dense_blocks_2_layers_31_0_running_var'
        'b_dense_blocks_2_layers_31_0_num_batches_tracked'
        'b_dense_blocks_2_layers_32_0_running_mean'
        'b_dense_blocks_2_layers_32_0_running_var'
        'b_dense_blocks_2_layers_32_0_num_batches_tracked'
        'b_dense_blocks_2_layers_33_0_running_mean'
        'b_dense_blocks_2_layers_33_0_running_var'
        'b_dense_blocks_2_layers_33_0_num_batches_tracked'
        'b_dense_blocks_2_layers_34_0_running_mean'
        'b_dense_blocks_2_layers_34_0_running_var'
        'b_dense_blocks_2_layers_34_0_num_batches_tracked'
        'b_dense_blocks_2_layers_35_0_running_mean'
        'b_dense_blocks_2_layers_35_0_running_var'
        'b_dense_blocks_2_layers_35_0_num_batches_tracked'
        'b_dense_blocks_2_layers_36_0_running_mean'
        'b_dense_blocks_2_layers_36_0_running_var'
        'b_dense_blocks_2_layers_36_0_num_batches_tracked'
        'b_dense_blocks_2_layers_37_0_running_mean'
        'b_dense_blocks_2_layers_37_0_running_var'
        'b_dense_blocks_2_layers_37_0_num_batches_tracked'
        'b_dense_blocks_2_layers_38_0_running_mean'
        'b_dense_blocks_2_layers_38_0_running_var'
        'b_dense_blocks_2_layers_38_0_num_batches_tracked'
        'b_dense_blocks_2_layers_39_0_running_mean'
        'b_dense_blocks_2_layers_39_0_running_var'
        'b_dense_blocks_2_layers_39_0_num_batches_tracked'
        'b_dense_blocks_2_layers_40_0_running_mean'
        'b_dense_blocks_2_layers_40_0_running_var'
        'b_dense_blocks_2_layers_40_0_num_batches_tracked'
        'b_dense_blocks_2_layers_41_0_running_mean'
        'b_dense_blocks_2_layers_41_0_running_var'
        'b_dense_blocks_2_layers_41_0_num_batches_tracked'
        'b_dense_blocks_2_layers_42_0_running_mean'
        'b_dense_blocks_2_layers_42_0_running_var'
        'b_dense_blocks_2_layers_42_0_num_batches_tracked'
        'b_dense_blocks_2_layers_43_0_running_mean'
        'b_dense_blocks_2_layers_43_0_running_var'
        'b_dense_blocks_2_layers_43_0_num_batches_tracked'
        'b_dense_blocks_2_layers_44_0_running_mean'
        'b_dense_blocks_2_layers_44_0_running_var'
        'b_dense_blocks_2_layers_44_0_num_batches_tracked'
        'b_dense_blocks_2_layers_45_0_running_mean'
        'b_dense_blocks_2_layers_45_0_running_var'
        'b_dense_blocks_2_layers_45_0_num_batches_tracked'
        'b_dense_blocks_2_layers_46_0_running_mean'
        'b_dense_blocks_2_layers_46_0_running_var'
        'b_dense_blocks_2_layers_46_0_num_batches_tracked'
        'b_dense_blocks_2_layers_47_0_running_mean'
        'b_dense_blocks_2_layers_47_0_running_var'
        'b_dense_blocks_2_layers_47_0_num_batches_tracked'
        'b_transition_layers_2_transition_0_running_mean'
        'b_transition_layers_2_transition_0_running_var'
        'b_transition_layers_2_transition_0_num_batches_tracked'
        'b_dense_blocks_3_layers_0_0_running_mean'
        'b_dense_blocks_3_layers_0_0_running_var'
        'b_dense_blocks_3_layers_0_0_num_batches_tracked'
        'b_dense_blocks_3_layers_1_0_running_mean'
        'b_dense_blocks_3_layers_1_0_running_var'
        'b_dense_blocks_3_layers_1_0_num_batches_tracked'
        'b_dense_blocks_3_layers_2_0_running_mean'
        'b_dense_blocks_3_layers_2_0_running_var'
        'b_dense_blocks_3_layers_2_0_num_batches_tracked'
        'b_dense_blocks_3_layers_3_0_running_mean'
        'b_dense_blocks_3_layers_3_0_running_var'
        'b_dense_blocks_3_layers_3_0_num_batches_tracked'
        'b_dense_blocks_3_layers_4_0_running_mean'
        'b_dense_blocks_3_layers_4_0_running_var'
        'b_dense_blocks_3_layers_4_0_num_batches_tracked'
        'b_dense_blocks_3_layers_5_0_running_mean'
        'b_dense_blocks_3_layers_5_0_running_var'
        'b_dense_blocks_3_layers_5_0_num_batches_tracked'
        'b_dense_blocks_3_layers_6_0_running_mean'
        'b_dense_blocks_3_layers_6_0_running_var'
        'b_dense_blocks_3_layers_6_0_num_batches_tracked'
        'b_dense_blocks_3_layers_7_0_running_mean'
        'b_dense_blocks_3_layers_7_0_running_var'
        'b_dense_blocks_3_layers_7_0_num_batches_tracked'
        'b_dense_blocks_3_layers_8_0_running_mean'
        'b_dense_blocks_3_layers_8_0_running_var'
        'b_dense_blocks_3_layers_8_0_num_batches_tracked'
        'b_dense_blocks_3_layers_9_0_running_mean'
        'b_dense_blocks_3_layers_9_0_running_var'
        'b_dense_blocks_3_layers_9_0_num_batches_tracked'
        'b_dense_blocks_3_layers_10_0_running_mean'
        'b_dense_blocks_3_layers_10_0_running_var'
        'b_dense_blocks_3_layers_10_0_num_batches_tracked'
        'b_dense_blocks_3_layers_11_0_running_mean'
        'b_dense_blocks_3_layers_11_0_running_var'
        'b_dense_blocks_3_layers_11_0_num_batches_tracked'
        'b_dense_blocks_3_layers_12_0_running_mean'
        'b_dense_blocks_3_layers_12_0_running_var'
        'b_dense_blocks_3_layers_12_0_num_batches_tracked'
        'b_dense_blocks_3_layers_13_0_running_mean'
        'b_dense_blocks_3_layers_13_0_running_var'
        'b_dense_blocks_3_layers_13_0_num_batches_tracked'
        'b_dense_blocks_3_layers_14_0_running_mean'
        'b_dense_blocks_3_layers_14_0_running_var'
        'b_dense_blocks_3_layers_14_0_num_batches_tracked'
        'b_dense_blocks_3_layers_15_0_running_mean'
        'b_dense_blocks_3_layers_15_0_running_var'
        'b_dense_blocks_3_layers_15_0_num_batches_tracked'
        'b_dense_blocks_3_layers_16_0_running_mean'
        'b_dense_blocks_3_layers_16_0_running_var'
        'b_dense_blocks_3_layers_16_0_num_batches_tracked'
        'b_dense_blocks_3_layers_17_0_running_mean'
        'b_dense_blocks_3_layers_17_0_running_var'
        'b_dense_blocks_3_layers_17_0_num_batches_tracked'
        'b_dense_blocks_3_layers_18_0_running_mean'
        'b_dense_blocks_3_layers_18_0_running_var'
        'b_dense_blocks_3_layers_18_0_num_batches_tracked'
        'b_dense_blocks_3_layers_19_0_running_mean'
        'b_dense_blocks_3_layers_19_0_running_var'
        'b_dense_blocks_3_layers_19_0_num_batches_tracked'
        'b_dense_blocks_3_layers_20_0_running_mean'
        'b_dense_blocks_3_layers_20_0_running_var'
        'b_dense_blocks_3_layers_20_0_num_batches_tracked'
        'b_dense_blocks_3_layers_21_0_running_mean'
        'b_dense_blocks_3_layers_21_0_running_var'
        'b_dense_blocks_3_layers_21_0_num_batches_tracked'
        'b_dense_blocks_3_layers_22_0_running_mean'
        'b_dense_blocks_3_layers_22_0_running_var'
        'b_dense_blocks_3_layers_22_0_num_batches_tracked'
        'b_dense_blocks_3_layers_23_0_running_mean'
        'b_dense_blocks_3_layers_23_0_running_var'
        'b_dense_blocks_3_layers_23_0_num_batches_tracked'
        'b_dense_blocks_3_layers_24_0_running_mean'
        'b_dense_blocks_3_layers_24_0_running_var'
        'b_dense_blocks_3_layers_24_0_num_batches_tracked'
        'b_dense_blocks_3_layers_25_0_running_mean'
        'b_dense_blocks_3_layers_25_0_running_var'
        'b_dense_blocks_3_layers_25_0_num_batches_tracked'
        'b_dense_blocks_3_layers_26_0_running_mean'
        'b_dense_blocks_3_layers_26_0_running_var'
        'b_dense_blocks_3_layers_26_0_num_batches_tracked'
        'b_dense_blocks_3_layers_27_0_running_mean'
        'b_dense_blocks_3_layers_27_0_running_var'
        'b_dense_blocks_3_layers_27_0_num_batches_tracked'
        'b_dense_blocks_3_layers_28_0_running_mean'
        'b_dense_blocks_3_layers_28_0_running_var'
        'b_dense_blocks_3_layers_28_0_num_batches_tracked'
        'b_dense_blocks_3_layers_29_0_running_mean'
        'b_dense_blocks_3_layers_29_0_running_var'
        'b_dense_blocks_3_layers_29_0_num_batches_tracked'
        'b_dense_blocks_3_layers_30_0_running_mean'
        'b_dense_blocks_3_layers_30_0_running_var'
        'b_dense_blocks_3_layers_30_0_num_batches_tracked'
        'b_dense_blocks_3_layers_31_0_running_mean'
        'b_dense_blocks_3_layers_31_0_running_var'
        'b_dense_blocks_3_layers_31_0_num_batches_tracked'
        'b_final_bn_running_mean'
        'b_final_bn_running_var'
        'b_final_bn_num_batches_tracked'
        'x'
    """
    p_features_0_weight = ph['p_features_0_weight']
    p_features_1_weight = ph['p_features_1_weight']
    p_features_1_bias = ph['p_features_1_bias']
    p_dense_blocks_0_layers_0_0_weight = ph['p_dense_blocks_0_layers_0_0_weight']
    p_dense_blocks_0_layers_0_0_bias = ph['p_dense_blocks_0_layers_0_0_bias']
    p_dense_blocks_0_layers_0_2_weight = ph['p_dense_blocks_0_layers_0_2_weight']
    p_dense_blocks_0_layers_1_0_weight = ph['p_dense_blocks_0_layers_1_0_weight']
    p_dense_blocks_0_layers_1_0_bias = ph['p_dense_blocks_0_layers_1_0_bias']
    p_dense_blocks_0_layers_1_2_weight = ph['p_dense_blocks_0_layers_1_2_weight']
    p_dense_blocks_0_layers_2_0_weight = ph['p_dense_blocks_0_layers_2_0_weight']
    p_dense_blocks_0_layers_2_0_bias = ph['p_dense_blocks_0_layers_2_0_bias']
    p_dense_blocks_0_layers_2_2_weight = ph['p_dense_blocks_0_layers_2_2_weight']
    p_dense_blocks_0_layers_3_0_weight = ph['p_dense_blocks_0_layers_3_0_weight']
    p_dense_blocks_0_layers_3_0_bias = ph['p_dense_blocks_0_layers_3_0_bias']
    p_dense_blocks_0_layers_3_2_weight = ph['p_dense_blocks_0_layers_3_2_weight']
    p_dense_blocks_0_layers_4_0_weight = ph['p_dense_blocks_0_layers_4_0_weight']
    p_dense_blocks_0_layers_4_0_bias = ph['p_dense_blocks_0_layers_4_0_bias']
    p_dense_blocks_0_layers_4_2_weight = ph['p_dense_blocks_0_layers_4_2_weight']
    p_dense_blocks_0_layers_5_0_weight = ph['p_dense_blocks_0_layers_5_0_weight']
    p_dense_blocks_0_layers_5_0_bias = ph['p_dense_blocks_0_layers_5_0_bias']
    p_dense_blocks_0_layers_5_2_weight = ph['p_dense_blocks_0_layers_5_2_weight']
    p_transition_layers_0_transition_0_weight = ph['p_transition_layers_0_transition_0_weight']
    p_transition_layers_0_transition_0_bias = ph['p_transition_layers_0_transition_0_bias']
    p_transition_layers_0_transition_2_weight = ph['p_transition_layers_0_transition_2_weight']
    p_dense_blocks_1_layers_0_0_weight = ph['p_dense_blocks_1_layers_0_0_weight']
    p_dense_blocks_1_layers_0_0_bias = ph['p_dense_blocks_1_layers_0_0_bias']
    p_dense_blocks_1_layers_0_2_weight = ph['p_dense_blocks_1_layers_0_2_weight']
    p_dense_blocks_1_layers_1_0_weight = ph['p_dense_blocks_1_layers_1_0_weight']
    p_dense_blocks_1_layers_1_0_bias = ph['p_dense_blocks_1_layers_1_0_bias']
    p_dense_blocks_1_layers_1_2_weight = ph['p_dense_blocks_1_layers_1_2_weight']
    p_dense_blocks_1_layers_2_0_weight = ph['p_dense_blocks_1_layers_2_0_weight']
    p_dense_blocks_1_layers_2_0_bias = ph['p_dense_blocks_1_layers_2_0_bias']
    p_dense_blocks_1_layers_2_2_weight = ph['p_dense_blocks_1_layers_2_2_weight']
    p_dense_blocks_1_layers_3_0_weight = ph['p_dense_blocks_1_layers_3_0_weight']
    p_dense_blocks_1_layers_3_0_bias = ph['p_dense_blocks_1_layers_3_0_bias']
    p_dense_blocks_1_layers_3_2_weight = ph['p_dense_blocks_1_layers_3_2_weight']
    p_dense_blocks_1_layers_4_0_weight = ph['p_dense_blocks_1_layers_4_0_weight']
    p_dense_blocks_1_layers_4_0_bias = ph['p_dense_blocks_1_layers_4_0_bias']
    p_dense_blocks_1_layers_4_2_weight = ph['p_dense_blocks_1_layers_4_2_weight']
    p_dense_blocks_1_layers_5_0_weight = ph['p_dense_blocks_1_layers_5_0_weight']
    p_dense_blocks_1_layers_5_0_bias = ph['p_dense_blocks_1_layers_5_0_bias']
    p_dense_blocks_1_layers_5_2_weight = ph['p_dense_blocks_1_layers_5_2_weight']
    p_dense_blocks_1_layers_6_0_weight = ph['p_dense_blocks_1_layers_6_0_weight']
    p_dense_blocks_1_layers_6_0_bias = ph['p_dense_blocks_1_layers_6_0_bias']
    p_dense_blocks_1_layers_6_2_weight = ph['p_dense_blocks_1_layers_6_2_weight']
    p_dense_blocks_1_layers_7_0_weight = ph['p_dense_blocks_1_layers_7_0_weight']
    p_dense_blocks_1_layers_7_0_bias = ph['p_dense_blocks_1_layers_7_0_bias']
    p_dense_blocks_1_layers_7_2_weight = ph['p_dense_blocks_1_layers_7_2_weight']
    p_dense_blocks_1_layers_8_0_weight = ph['p_dense_blocks_1_layers_8_0_weight']
    p_dense_blocks_1_layers_8_0_bias = ph['p_dense_blocks_1_layers_8_0_bias']
    p_dense_blocks_1_layers_8_2_weight = ph['p_dense_blocks_1_layers_8_2_weight']
    p_dense_blocks_1_layers_9_0_weight = ph['p_dense_blocks_1_layers_9_0_weight']
    p_dense_blocks_1_layers_9_0_bias = ph['p_dense_blocks_1_layers_9_0_bias']
    p_dense_blocks_1_layers_9_2_weight = ph['p_dense_blocks_1_layers_9_2_weight']
    p_dense_blocks_1_layers_10_0_weight = ph['p_dense_blocks_1_layers_10_0_weight']
    p_dense_blocks_1_layers_10_0_bias = ph['p_dense_blocks_1_layers_10_0_bias']
    p_dense_blocks_1_layers_10_2_weight = ph['p_dense_blocks_1_layers_10_2_weight']
    p_dense_blocks_1_layers_11_0_weight = ph['p_dense_blocks_1_layers_11_0_weight']
    p_dense_blocks_1_layers_11_0_bias = ph['p_dense_blocks_1_layers_11_0_bias']
    p_dense_blocks_1_layers_11_2_weight = ph['p_dense_blocks_1_layers_11_2_weight']
    p_transition_layers_1_transition_0_weight = ph['p_transition_layers_1_transition_0_weight']
    p_transition_layers_1_transition_0_bias = ph['p_transition_layers_1_transition_0_bias']
    p_transition_layers_1_transition_2_weight = ph['p_transition_layers_1_transition_2_weight']
    p_dense_blocks_2_layers_0_0_weight = ph['p_dense_blocks_2_layers_0_0_weight']
    p_dense_blocks_2_layers_0_0_bias = ph['p_dense_blocks_2_layers_0_0_bias']
    p_dense_blocks_2_layers_0_2_weight = ph['p_dense_blocks_2_layers_0_2_weight']
    p_dense_blocks_2_layers_1_0_weight = ph['p_dense_blocks_2_layers_1_0_weight']
    p_dense_blocks_2_layers_1_0_bias = ph['p_dense_blocks_2_layers_1_0_bias']
    p_dense_blocks_2_layers_1_2_weight = ph['p_dense_blocks_2_layers_1_2_weight']
    p_dense_blocks_2_layers_2_0_weight = ph['p_dense_blocks_2_layers_2_0_weight']
    p_dense_blocks_2_layers_2_0_bias = ph['p_dense_blocks_2_layers_2_0_bias']
    p_dense_blocks_2_layers_2_2_weight = ph['p_dense_blocks_2_layers_2_2_weight']
    p_dense_blocks_2_layers_3_0_weight = ph['p_dense_blocks_2_layers_3_0_weight']
    p_dense_blocks_2_layers_3_0_bias = ph['p_dense_blocks_2_layers_3_0_bias']
    p_dense_blocks_2_layers_3_2_weight = ph['p_dense_blocks_2_layers_3_2_weight']
    p_dense_blocks_2_layers_4_0_weight = ph['p_dense_blocks_2_layers_4_0_weight']
    p_dense_blocks_2_layers_4_0_bias = ph['p_dense_blocks_2_layers_4_0_bias']
    p_dense_blocks_2_layers_4_2_weight = ph['p_dense_blocks_2_layers_4_2_weight']
    p_dense_blocks_2_layers_5_0_weight = ph['p_dense_blocks_2_layers_5_0_weight']
    p_dense_blocks_2_layers_5_0_bias = ph['p_dense_blocks_2_layers_5_0_bias']
    p_dense_blocks_2_layers_5_2_weight = ph['p_dense_blocks_2_layers_5_2_weight']
    p_dense_blocks_2_layers_6_0_weight = ph['p_dense_blocks_2_layers_6_0_weight']
    p_dense_blocks_2_layers_6_0_bias = ph['p_dense_blocks_2_layers_6_0_bias']
    p_dense_blocks_2_layers_6_2_weight = ph['p_dense_blocks_2_layers_6_2_weight']
    p_dense_blocks_2_layers_7_0_weight = ph['p_dense_blocks_2_layers_7_0_weight']
    p_dense_blocks_2_layers_7_0_bias = ph['p_dense_blocks_2_layers_7_0_bias']
    p_dense_blocks_2_layers_7_2_weight = ph['p_dense_blocks_2_layers_7_2_weight']
    p_dense_blocks_2_layers_8_0_weight = ph['p_dense_blocks_2_layers_8_0_weight']
    p_dense_blocks_2_layers_8_0_bias = ph['p_dense_blocks_2_layers_8_0_bias']
    p_dense_blocks_2_layers_8_2_weight = ph['p_dense_blocks_2_layers_8_2_weight']
    p_dense_blocks_2_layers_9_0_weight = ph['p_dense_blocks_2_layers_9_0_weight']
    p_dense_blocks_2_layers_9_0_bias = ph['p_dense_blocks_2_layers_9_0_bias']
    p_dense_blocks_2_layers_9_2_weight = ph['p_dense_blocks_2_layers_9_2_weight']
    p_dense_blocks_2_layers_10_0_weight = ph['p_dense_blocks_2_layers_10_0_weight']
    p_dense_blocks_2_layers_10_0_bias = ph['p_dense_blocks_2_layers_10_0_bias']
    p_dense_blocks_2_layers_10_2_weight = ph['p_dense_blocks_2_layers_10_2_weight']
    p_dense_blocks_2_layers_11_0_weight = ph['p_dense_blocks_2_layers_11_0_weight']
    p_dense_blocks_2_layers_11_0_bias = ph['p_dense_blocks_2_layers_11_0_bias']
    p_dense_blocks_2_layers_11_2_weight = ph['p_dense_blocks_2_layers_11_2_weight']
    p_dense_blocks_2_layers_12_0_weight = ph['p_dense_blocks_2_layers_12_0_weight']
    p_dense_blocks_2_layers_12_0_bias = ph['p_dense_blocks_2_layers_12_0_bias']
    p_dense_blocks_2_layers_12_2_weight = ph['p_dense_blocks_2_layers_12_2_weight']
    p_dense_blocks_2_layers_13_0_weight = ph['p_dense_blocks_2_layers_13_0_weight']
    p_dense_blocks_2_layers_13_0_bias = ph['p_dense_blocks_2_layers_13_0_bias']
    p_dense_blocks_2_layers_13_2_weight = ph['p_dense_blocks_2_layers_13_2_weight']
    p_dense_blocks_2_layers_14_0_weight = ph['p_dense_blocks_2_layers_14_0_weight']
    p_dense_blocks_2_layers_14_0_bias = ph['p_dense_blocks_2_layers_14_0_bias']
    p_dense_blocks_2_layers_14_2_weight = ph['p_dense_blocks_2_layers_14_2_weight']
    p_dense_blocks_2_layers_15_0_weight = ph['p_dense_blocks_2_layers_15_0_weight']
    p_dense_blocks_2_layers_15_0_bias = ph['p_dense_blocks_2_layers_15_0_bias']
    p_dense_blocks_2_layers_15_2_weight = ph['p_dense_blocks_2_layers_15_2_weight']
    p_dense_blocks_2_layers_16_0_weight = ph['p_dense_blocks_2_layers_16_0_weight']
    p_dense_blocks_2_layers_16_0_bias = ph['p_dense_blocks_2_layers_16_0_bias']
    p_dense_blocks_2_layers_16_2_weight = ph['p_dense_blocks_2_layers_16_2_weight']
    p_dense_blocks_2_layers_17_0_weight = ph['p_dense_blocks_2_layers_17_0_weight']
    p_dense_blocks_2_layers_17_0_bias = ph['p_dense_blocks_2_layers_17_0_bias']
    p_dense_blocks_2_layers_17_2_weight = ph['p_dense_blocks_2_layers_17_2_weight']
    p_dense_blocks_2_layers_18_0_weight = ph['p_dense_blocks_2_layers_18_0_weight']
    p_dense_blocks_2_layers_18_0_bias = ph['p_dense_blocks_2_layers_18_0_bias']
    p_dense_blocks_2_layers_18_2_weight = ph['p_dense_blocks_2_layers_18_2_weight']
    p_dense_blocks_2_layers_19_0_weight = ph['p_dense_blocks_2_layers_19_0_weight']
    p_dense_blocks_2_layers_19_0_bias = ph['p_dense_blocks_2_layers_19_0_bias']
    p_dense_blocks_2_layers_19_2_weight = ph['p_dense_blocks_2_layers_19_2_weight']
    p_dense_blocks_2_layers_20_0_weight = ph['p_dense_blocks_2_layers_20_0_weight']
    p_dense_blocks_2_layers_20_0_bias = ph['p_dense_blocks_2_layers_20_0_bias']
    p_dense_blocks_2_layers_20_2_weight = ph['p_dense_blocks_2_layers_20_2_weight']
    p_dense_blocks_2_layers_21_0_weight = ph['p_dense_blocks_2_layers_21_0_weight']
    p_dense_blocks_2_layers_21_0_bias = ph['p_dense_blocks_2_layers_21_0_bias']
    p_dense_blocks_2_layers_21_2_weight = ph['p_dense_blocks_2_layers_21_2_weight']
    p_dense_blocks_2_layers_22_0_weight = ph['p_dense_blocks_2_layers_22_0_weight']
    p_dense_blocks_2_layers_22_0_bias = ph['p_dense_blocks_2_layers_22_0_bias']
    p_dense_blocks_2_layers_22_2_weight = ph['p_dense_blocks_2_layers_22_2_weight']
    p_dense_blocks_2_layers_23_0_weight = ph['p_dense_blocks_2_layers_23_0_weight']
    p_dense_blocks_2_layers_23_0_bias = ph['p_dense_blocks_2_layers_23_0_bias']
    p_dense_blocks_2_layers_23_2_weight = ph['p_dense_blocks_2_layers_23_2_weight']
    p_dense_blocks_2_layers_24_0_weight = ph['p_dense_blocks_2_layers_24_0_weight']
    p_dense_blocks_2_layers_24_0_bias = ph['p_dense_blocks_2_layers_24_0_bias']
    p_dense_blocks_2_layers_24_2_weight = ph['p_dense_blocks_2_layers_24_2_weight']
    p_dense_blocks_2_layers_25_0_weight = ph['p_dense_blocks_2_layers_25_0_weight']
    p_dense_blocks_2_layers_25_0_bias = ph['p_dense_blocks_2_layers_25_0_bias']
    p_dense_blocks_2_layers_25_2_weight = ph['p_dense_blocks_2_layers_25_2_weight']
    p_dense_blocks_2_layers_26_0_weight = ph['p_dense_blocks_2_layers_26_0_weight']
    p_dense_blocks_2_layers_26_0_bias = ph['p_dense_blocks_2_layers_26_0_bias']
    p_dense_blocks_2_layers_26_2_weight = ph['p_dense_blocks_2_layers_26_2_weight']
    p_dense_blocks_2_layers_27_0_weight = ph['p_dense_blocks_2_layers_27_0_weight']
    p_dense_blocks_2_layers_27_0_bias = ph['p_dense_blocks_2_layers_27_0_bias']
    p_dense_blocks_2_layers_27_2_weight = ph['p_dense_blocks_2_layers_27_2_weight']
    p_dense_blocks_2_layers_28_0_weight = ph['p_dense_blocks_2_layers_28_0_weight']
    p_dense_blocks_2_layers_28_0_bias = ph['p_dense_blocks_2_layers_28_0_bias']
    p_dense_blocks_2_layers_28_2_weight = ph['p_dense_blocks_2_layers_28_2_weight']
    p_dense_blocks_2_layers_29_0_weight = ph['p_dense_blocks_2_layers_29_0_weight']
    p_dense_blocks_2_layers_29_0_bias = ph['p_dense_blocks_2_layers_29_0_bias']
    p_dense_blocks_2_layers_29_2_weight = ph['p_dense_blocks_2_layers_29_2_weight']
    p_dense_blocks_2_layers_30_0_weight = ph['p_dense_blocks_2_layers_30_0_weight']
    p_dense_blocks_2_layers_30_0_bias = ph['p_dense_blocks_2_layers_30_0_bias']
    p_dense_blocks_2_layers_30_2_weight = ph['p_dense_blocks_2_layers_30_2_weight']
    p_dense_blocks_2_layers_31_0_weight = ph['p_dense_blocks_2_layers_31_0_weight']
    p_dense_blocks_2_layers_31_0_bias = ph['p_dense_blocks_2_layers_31_0_bias']
    p_dense_blocks_2_layers_31_2_weight = ph['p_dense_blocks_2_layers_31_2_weight']
    p_dense_blocks_2_layers_32_0_weight = ph['p_dense_blocks_2_layers_32_0_weight']
    p_dense_blocks_2_layers_32_0_bias = ph['p_dense_blocks_2_layers_32_0_bias']
    p_dense_blocks_2_layers_32_2_weight = ph['p_dense_blocks_2_layers_32_2_weight']
    p_dense_blocks_2_layers_33_0_weight = ph['p_dense_blocks_2_layers_33_0_weight']
    p_dense_blocks_2_layers_33_0_bias = ph['p_dense_blocks_2_layers_33_0_bias']
    p_dense_blocks_2_layers_33_2_weight = ph['p_dense_blocks_2_layers_33_2_weight']
    p_dense_blocks_2_layers_34_0_weight = ph['p_dense_blocks_2_layers_34_0_weight']
    p_dense_blocks_2_layers_34_0_bias = ph['p_dense_blocks_2_layers_34_0_bias']
    p_dense_blocks_2_layers_34_2_weight = ph['p_dense_blocks_2_layers_34_2_weight']
    p_dense_blocks_2_layers_35_0_weight = ph['p_dense_blocks_2_layers_35_0_weight']
    p_dense_blocks_2_layers_35_0_bias = ph['p_dense_blocks_2_layers_35_0_bias']
    p_dense_blocks_2_layers_35_2_weight = ph['p_dense_blocks_2_layers_35_2_weight']
    p_dense_blocks_2_layers_36_0_weight = ph['p_dense_blocks_2_layers_36_0_weight']
    p_dense_blocks_2_layers_36_0_bias = ph['p_dense_blocks_2_layers_36_0_bias']
    p_dense_blocks_2_layers_36_2_weight = ph['p_dense_blocks_2_layers_36_2_weight']
    p_dense_blocks_2_layers_37_0_weight = ph['p_dense_blocks_2_layers_37_0_weight']
    p_dense_blocks_2_layers_37_0_bias = ph['p_dense_blocks_2_layers_37_0_bias']
    p_dense_blocks_2_layers_37_2_weight = ph['p_dense_blocks_2_layers_37_2_weight']
    p_dense_blocks_2_layers_38_0_weight = ph['p_dense_blocks_2_layers_38_0_weight']
    p_dense_blocks_2_layers_38_0_bias = ph['p_dense_blocks_2_layers_38_0_bias']
    p_dense_blocks_2_layers_38_2_weight = ph['p_dense_blocks_2_layers_38_2_weight']
    p_dense_blocks_2_layers_39_0_weight = ph['p_dense_blocks_2_layers_39_0_weight']
    p_dense_blocks_2_layers_39_0_bias = ph['p_dense_blocks_2_layers_39_0_bias']
    p_dense_blocks_2_layers_39_2_weight = ph['p_dense_blocks_2_layers_39_2_weight']
    p_dense_blocks_2_layers_40_0_weight = ph['p_dense_blocks_2_layers_40_0_weight']
    p_dense_blocks_2_layers_40_0_bias = ph['p_dense_blocks_2_layers_40_0_bias']
    p_dense_blocks_2_layers_40_2_weight = ph['p_dense_blocks_2_layers_40_2_weight']
    p_dense_blocks_2_layers_41_0_weight = ph['p_dense_blocks_2_layers_41_0_weight']
    p_dense_blocks_2_layers_41_0_bias = ph['p_dense_blocks_2_layers_41_0_bias']
    p_dense_blocks_2_layers_41_2_weight = ph['p_dense_blocks_2_layers_41_2_weight']
    p_dense_blocks_2_layers_42_0_weight = ph['p_dense_blocks_2_layers_42_0_weight']
    p_dense_blocks_2_layers_42_0_bias = ph['p_dense_blocks_2_layers_42_0_bias']
    p_dense_blocks_2_layers_42_2_weight = ph['p_dense_blocks_2_layers_42_2_weight']
    p_dense_blocks_2_layers_43_0_weight = ph['p_dense_blocks_2_layers_43_0_weight']
    p_dense_blocks_2_layers_43_0_bias = ph['p_dense_blocks_2_layers_43_0_bias']
    p_dense_blocks_2_layers_43_2_weight = ph['p_dense_blocks_2_layers_43_2_weight']
    p_dense_blocks_2_layers_44_0_weight = ph['p_dense_blocks_2_layers_44_0_weight']
    p_dense_blocks_2_layers_44_0_bias = ph['p_dense_blocks_2_layers_44_0_bias']
    p_dense_blocks_2_layers_44_2_weight = ph['p_dense_blocks_2_layers_44_2_weight']
    p_dense_blocks_2_layers_45_0_weight = ph['p_dense_blocks_2_layers_45_0_weight']
    p_dense_blocks_2_layers_45_0_bias = ph['p_dense_blocks_2_layers_45_0_bias']
    p_dense_blocks_2_layers_45_2_weight = ph['p_dense_blocks_2_layers_45_2_weight']
    p_dense_blocks_2_layers_46_0_weight = ph['p_dense_blocks_2_layers_46_0_weight']
    p_dense_blocks_2_layers_46_0_bias = ph['p_dense_blocks_2_layers_46_0_bias']
    p_dense_blocks_2_layers_46_2_weight = ph['p_dense_blocks_2_layers_46_2_weight']
    p_dense_blocks_2_layers_47_0_weight = ph['p_dense_blocks_2_layers_47_0_weight']
    p_dense_blocks_2_layers_47_0_bias = ph['p_dense_blocks_2_layers_47_0_bias']
    p_dense_blocks_2_layers_47_2_weight = ph['p_dense_blocks_2_layers_47_2_weight']
    p_transition_layers_2_transition_0_weight = ph['p_transition_layers_2_transition_0_weight']
    p_transition_layers_2_transition_0_bias = ph['p_transition_layers_2_transition_0_bias']
    p_transition_layers_2_transition_2_weight = ph['p_transition_layers_2_transition_2_weight']
    p_dense_blocks_3_layers_0_0_weight = ph['p_dense_blocks_3_layers_0_0_weight']
    p_dense_blocks_3_layers_0_0_bias = ph['p_dense_blocks_3_layers_0_0_bias']
    p_dense_blocks_3_layers_0_2_weight = ph['p_dense_blocks_3_layers_0_2_weight']
    p_dense_blocks_3_layers_1_0_weight = ph['p_dense_blocks_3_layers_1_0_weight']
    p_dense_blocks_3_layers_1_0_bias = ph['p_dense_blocks_3_layers_1_0_bias']
    p_dense_blocks_3_layers_1_2_weight = ph['p_dense_blocks_3_layers_1_2_weight']
    p_dense_blocks_3_layers_2_0_weight = ph['p_dense_blocks_3_layers_2_0_weight']
    p_dense_blocks_3_layers_2_0_bias = ph['p_dense_blocks_3_layers_2_0_bias']
    p_dense_blocks_3_layers_2_2_weight = ph['p_dense_blocks_3_layers_2_2_weight']
    p_dense_blocks_3_layers_3_0_weight = ph['p_dense_blocks_3_layers_3_0_weight']
    p_dense_blocks_3_layers_3_0_bias = ph['p_dense_blocks_3_layers_3_0_bias']
    p_dense_blocks_3_layers_3_2_weight = ph['p_dense_blocks_3_layers_3_2_weight']
    p_dense_blocks_3_layers_4_0_weight = ph['p_dense_blocks_3_layers_4_0_weight']
    p_dense_blocks_3_layers_4_0_bias = ph['p_dense_blocks_3_layers_4_0_bias']
    p_dense_blocks_3_layers_4_2_weight = ph['p_dense_blocks_3_layers_4_2_weight']
    p_dense_blocks_3_layers_5_0_weight = ph['p_dense_blocks_3_layers_5_0_weight']
    p_dense_blocks_3_layers_5_0_bias = ph['p_dense_blocks_3_layers_5_0_bias']
    p_dense_blocks_3_layers_5_2_weight = ph['p_dense_blocks_3_layers_5_2_weight']
    p_dense_blocks_3_layers_6_0_weight = ph['p_dense_blocks_3_layers_6_0_weight']
    p_dense_blocks_3_layers_6_0_bias = ph['p_dense_blocks_3_layers_6_0_bias']
    p_dense_blocks_3_layers_6_2_weight = ph['p_dense_blocks_3_layers_6_2_weight']
    p_dense_blocks_3_layers_7_0_weight = ph['p_dense_blocks_3_layers_7_0_weight']
    p_dense_blocks_3_layers_7_0_bias = ph['p_dense_blocks_3_layers_7_0_bias']
    p_dense_blocks_3_layers_7_2_weight = ph['p_dense_blocks_3_layers_7_2_weight']
    p_dense_blocks_3_layers_8_0_weight = ph['p_dense_blocks_3_layers_8_0_weight']
    p_dense_blocks_3_layers_8_0_bias = ph['p_dense_blocks_3_layers_8_0_bias']
    p_dense_blocks_3_layers_8_2_weight = ph['p_dense_blocks_3_layers_8_2_weight']
    p_dense_blocks_3_layers_9_0_weight = ph['p_dense_blocks_3_layers_9_0_weight']
    p_dense_blocks_3_layers_9_0_bias = ph['p_dense_blocks_3_layers_9_0_bias']
    p_dense_blocks_3_layers_9_2_weight = ph['p_dense_blocks_3_layers_9_2_weight']
    p_dense_blocks_3_layers_10_0_weight = ph['p_dense_blocks_3_layers_10_0_weight']
    p_dense_blocks_3_layers_10_0_bias = ph['p_dense_blocks_3_layers_10_0_bias']
    p_dense_blocks_3_layers_10_2_weight = ph['p_dense_blocks_3_layers_10_2_weight']
    p_dense_blocks_3_layers_11_0_weight = ph['p_dense_blocks_3_layers_11_0_weight']
    p_dense_blocks_3_layers_11_0_bias = ph['p_dense_blocks_3_layers_11_0_bias']
    p_dense_blocks_3_layers_11_2_weight = ph['p_dense_blocks_3_layers_11_2_weight']
    p_dense_blocks_3_layers_12_0_weight = ph['p_dense_blocks_3_layers_12_0_weight']
    p_dense_blocks_3_layers_12_0_bias = ph['p_dense_blocks_3_layers_12_0_bias']
    p_dense_blocks_3_layers_12_2_weight = ph['p_dense_blocks_3_layers_12_2_weight']
    p_dense_blocks_3_layers_13_0_weight = ph['p_dense_blocks_3_layers_13_0_weight']
    p_dense_blocks_3_layers_13_0_bias = ph['p_dense_blocks_3_layers_13_0_bias']
    p_dense_blocks_3_layers_13_2_weight = ph['p_dense_blocks_3_layers_13_2_weight']
    p_dense_blocks_3_layers_14_0_weight = ph['p_dense_blocks_3_layers_14_0_weight']
    p_dense_blocks_3_layers_14_0_bias = ph['p_dense_blocks_3_layers_14_0_bias']
    p_dense_blocks_3_layers_14_2_weight = ph['p_dense_blocks_3_layers_14_2_weight']
    p_dense_blocks_3_layers_15_0_weight = ph['p_dense_blocks_3_layers_15_0_weight']
    p_dense_blocks_3_layers_15_0_bias = ph['p_dense_blocks_3_layers_15_0_bias']
    p_dense_blocks_3_layers_15_2_weight = ph['p_dense_blocks_3_layers_15_2_weight']
    p_dense_blocks_3_layers_16_0_weight = ph['p_dense_blocks_3_layers_16_0_weight']
    p_dense_blocks_3_layers_16_0_bias = ph['p_dense_blocks_3_layers_16_0_bias']
    p_dense_blocks_3_layers_16_2_weight = ph['p_dense_blocks_3_layers_16_2_weight']
    p_dense_blocks_3_layers_17_0_weight = ph['p_dense_blocks_3_layers_17_0_weight']
    p_dense_blocks_3_layers_17_0_bias = ph['p_dense_blocks_3_layers_17_0_bias']
    p_dense_blocks_3_layers_17_2_weight = ph['p_dense_blocks_3_layers_17_2_weight']
    p_dense_blocks_3_layers_18_0_weight = ph['p_dense_blocks_3_layers_18_0_weight']
    p_dense_blocks_3_layers_18_0_bias = ph['p_dense_blocks_3_layers_18_0_bias']
    p_dense_blocks_3_layers_18_2_weight = ph['p_dense_blocks_3_layers_18_2_weight']
    p_dense_blocks_3_layers_19_0_weight = ph['p_dense_blocks_3_layers_19_0_weight']
    p_dense_blocks_3_layers_19_0_bias = ph['p_dense_blocks_3_layers_19_0_bias']
    p_dense_blocks_3_layers_19_2_weight = ph['p_dense_blocks_3_layers_19_2_weight']
    p_dense_blocks_3_layers_20_0_weight = ph['p_dense_blocks_3_layers_20_0_weight']
    p_dense_blocks_3_layers_20_0_bias = ph['p_dense_blocks_3_layers_20_0_bias']
    p_dense_blocks_3_layers_20_2_weight = ph['p_dense_blocks_3_layers_20_2_weight']
    p_dense_blocks_3_layers_21_0_weight = ph['p_dense_blocks_3_layers_21_0_weight']
    p_dense_blocks_3_layers_21_0_bias = ph['p_dense_blocks_3_layers_21_0_bias']
    p_dense_blocks_3_layers_21_2_weight = ph['p_dense_blocks_3_layers_21_2_weight']
    p_dense_blocks_3_layers_22_0_weight = ph['p_dense_blocks_3_layers_22_0_weight']
    p_dense_blocks_3_layers_22_0_bias = ph['p_dense_blocks_3_layers_22_0_bias']
    p_dense_blocks_3_layers_22_2_weight = ph['p_dense_blocks_3_layers_22_2_weight']
    p_dense_blocks_3_layers_23_0_weight = ph['p_dense_blocks_3_layers_23_0_weight']
    p_dense_blocks_3_layers_23_0_bias = ph['p_dense_blocks_3_layers_23_0_bias']
    p_dense_blocks_3_layers_23_2_weight = ph['p_dense_blocks_3_layers_23_2_weight']
    p_dense_blocks_3_layers_24_0_weight = ph['p_dense_blocks_3_layers_24_0_weight']
    p_dense_blocks_3_layers_24_0_bias = ph['p_dense_blocks_3_layers_24_0_bias']
    p_dense_blocks_3_layers_24_2_weight = ph['p_dense_blocks_3_layers_24_2_weight']
    p_dense_blocks_3_layers_25_0_weight = ph['p_dense_blocks_3_layers_25_0_weight']
    p_dense_blocks_3_layers_25_0_bias = ph['p_dense_blocks_3_layers_25_0_bias']
    p_dense_blocks_3_layers_25_2_weight = ph['p_dense_blocks_3_layers_25_2_weight']
    p_dense_blocks_3_layers_26_0_weight = ph['p_dense_blocks_3_layers_26_0_weight']
    p_dense_blocks_3_layers_26_0_bias = ph['p_dense_blocks_3_layers_26_0_bias']
    p_dense_blocks_3_layers_26_2_weight = ph['p_dense_blocks_3_layers_26_2_weight']
    p_dense_blocks_3_layers_27_0_weight = ph['p_dense_blocks_3_layers_27_0_weight']
    p_dense_blocks_3_layers_27_0_bias = ph['p_dense_blocks_3_layers_27_0_bias']
    p_dense_blocks_3_layers_27_2_weight = ph['p_dense_blocks_3_layers_27_2_weight']
    p_dense_blocks_3_layers_28_0_weight = ph['p_dense_blocks_3_layers_28_0_weight']
    p_dense_blocks_3_layers_28_0_bias = ph['p_dense_blocks_3_layers_28_0_bias']
    p_dense_blocks_3_layers_28_2_weight = ph['p_dense_blocks_3_layers_28_2_weight']
    p_dense_blocks_3_layers_29_0_weight = ph['p_dense_blocks_3_layers_29_0_weight']
    p_dense_blocks_3_layers_29_0_bias = ph['p_dense_blocks_3_layers_29_0_bias']
    p_dense_blocks_3_layers_29_2_weight = ph['p_dense_blocks_3_layers_29_2_weight']
    p_dense_blocks_3_layers_30_0_weight = ph['p_dense_blocks_3_layers_30_0_weight']
    p_dense_blocks_3_layers_30_0_bias = ph['p_dense_blocks_3_layers_30_0_bias']
    p_dense_blocks_3_layers_30_2_weight = ph['p_dense_blocks_3_layers_30_2_weight']
    p_dense_blocks_3_layers_31_0_weight = ph['p_dense_blocks_3_layers_31_0_weight']
    p_dense_blocks_3_layers_31_0_bias = ph['p_dense_blocks_3_layers_31_0_bias']
    p_dense_blocks_3_layers_31_2_weight = ph['p_dense_blocks_3_layers_31_2_weight']
    p_final_bn_weight = ph['p_final_bn_weight']
    p_final_bn_bias = ph['p_final_bn_bias']
    p_classifier_weight = ph['p_classifier_weight']
    p_classifier_bias = ph['p_classifier_bias']
    b_features_1_running_mean = ph['b_features_1_running_mean']
    b_features_1_running_var = ph['b_features_1_running_var']
    b_features_1_num_batches_tracked = ph['b_features_1_num_batches_tracked']
    b_dense_blocks_0_layers_0_0_running_mean = ph['b_dense_blocks_0_layers_0_0_running_mean']
    b_dense_blocks_0_layers_0_0_running_var = ph['b_dense_blocks_0_layers_0_0_running_var']
    b_dense_blocks_0_layers_0_0_num_batches_tracked = ph['b_dense_blocks_0_layers_0_0_num_batches_tracked']
    b_dense_blocks_0_layers_1_0_running_mean = ph['b_dense_blocks_0_layers_1_0_running_mean']
    b_dense_blocks_0_layers_1_0_running_var = ph['b_dense_blocks_0_layers_1_0_running_var']
    b_dense_blocks_0_layers_1_0_num_batches_tracked = ph['b_dense_blocks_0_layers_1_0_num_batches_tracked']
    b_dense_blocks_0_layers_2_0_running_mean = ph['b_dense_blocks_0_layers_2_0_running_mean']
    b_dense_blocks_0_layers_2_0_running_var = ph['b_dense_blocks_0_layers_2_0_running_var']
    b_dense_blocks_0_layers_2_0_num_batches_tracked = ph['b_dense_blocks_0_layers_2_0_num_batches_tracked']
    b_dense_blocks_0_layers_3_0_running_mean = ph['b_dense_blocks_0_layers_3_0_running_mean']
    b_dense_blocks_0_layers_3_0_running_var = ph['b_dense_blocks_0_layers_3_0_running_var']
    b_dense_blocks_0_layers_3_0_num_batches_tracked = ph['b_dense_blocks_0_layers_3_0_num_batches_tracked']
    b_dense_blocks_0_layers_4_0_running_mean = ph['b_dense_blocks_0_layers_4_0_running_mean']
    b_dense_blocks_0_layers_4_0_running_var = ph['b_dense_blocks_0_layers_4_0_running_var']
    b_dense_blocks_0_layers_4_0_num_batches_tracked = ph['b_dense_blocks_0_layers_4_0_num_batches_tracked']
    b_dense_blocks_0_layers_5_0_running_mean = ph['b_dense_blocks_0_layers_5_0_running_mean']
    b_dense_blocks_0_layers_5_0_running_var = ph['b_dense_blocks_0_layers_5_0_running_var']
    b_dense_blocks_0_layers_5_0_num_batches_tracked = ph['b_dense_blocks_0_layers_5_0_num_batches_tracked']
    b_transition_layers_0_transition_0_running_mean = ph['b_transition_layers_0_transition_0_running_mean']
    b_transition_layers_0_transition_0_running_var = ph['b_transition_layers_0_transition_0_running_var']
    b_transition_layers_0_transition_0_num_batches_tracked = ph['b_transition_layers_0_transition_0_num_batches_tracked']
    b_dense_blocks_1_layers_0_0_running_mean = ph['b_dense_blocks_1_layers_0_0_running_mean']
    b_dense_blocks_1_layers_0_0_running_var = ph['b_dense_blocks_1_layers_0_0_running_var']
    b_dense_blocks_1_layers_0_0_num_batches_tracked = ph['b_dense_blocks_1_layers_0_0_num_batches_tracked']
    b_dense_blocks_1_layers_1_0_running_mean = ph['b_dense_blocks_1_layers_1_0_running_mean']
    b_dense_blocks_1_layers_1_0_running_var = ph['b_dense_blocks_1_layers_1_0_running_var']
    b_dense_blocks_1_layers_1_0_num_batches_tracked = ph['b_dense_blocks_1_layers_1_0_num_batches_tracked']
    b_dense_blocks_1_layers_2_0_running_mean = ph['b_dense_blocks_1_layers_2_0_running_mean']
    b_dense_blocks_1_layers_2_0_running_var = ph['b_dense_blocks_1_layers_2_0_running_var']
    b_dense_blocks_1_layers_2_0_num_batches_tracked = ph['b_dense_blocks_1_layers_2_0_num_batches_tracked']
    b_dense_blocks_1_layers_3_0_running_mean = ph['b_dense_blocks_1_layers_3_0_running_mean']
    b_dense_blocks_1_layers_3_0_running_var = ph['b_dense_blocks_1_layers_3_0_running_var']
    b_dense_blocks_1_layers_3_0_num_batches_tracked = ph['b_dense_blocks_1_layers_3_0_num_batches_tracked']
    b_dense_blocks_1_layers_4_0_running_mean = ph['b_dense_blocks_1_layers_4_0_running_mean']
    b_dense_blocks_1_layers_4_0_running_var = ph['b_dense_blocks_1_layers_4_0_running_var']
    b_dense_blocks_1_layers_4_0_num_batches_tracked = ph['b_dense_blocks_1_layers_4_0_num_batches_tracked']
    b_dense_blocks_1_layers_5_0_running_mean = ph['b_dense_blocks_1_layers_5_0_running_mean']
    b_dense_blocks_1_layers_5_0_running_var = ph['b_dense_blocks_1_layers_5_0_running_var']
    b_dense_blocks_1_layers_5_0_num_batches_tracked = ph['b_dense_blocks_1_layers_5_0_num_batches_tracked']
    b_dense_blocks_1_layers_6_0_running_mean = ph['b_dense_blocks_1_layers_6_0_running_mean']
    b_dense_blocks_1_layers_6_0_running_var = ph['b_dense_blocks_1_layers_6_0_running_var']
    b_dense_blocks_1_layers_6_0_num_batches_tracked = ph['b_dense_blocks_1_layers_6_0_num_batches_tracked']
    b_dense_blocks_1_layers_7_0_running_mean = ph['b_dense_blocks_1_layers_7_0_running_mean']
    b_dense_blocks_1_layers_7_0_running_var = ph['b_dense_blocks_1_layers_7_0_running_var']
    b_dense_blocks_1_layers_7_0_num_batches_tracked = ph['b_dense_blocks_1_layers_7_0_num_batches_tracked']
    b_dense_blocks_1_layers_8_0_running_mean = ph['b_dense_blocks_1_layers_8_0_running_mean']
    b_dense_blocks_1_layers_8_0_running_var = ph['b_dense_blocks_1_layers_8_0_running_var']
    b_dense_blocks_1_layers_8_0_num_batches_tracked = ph['b_dense_blocks_1_layers_8_0_num_batches_tracked']
    b_dense_blocks_1_layers_9_0_running_mean = ph['b_dense_blocks_1_layers_9_0_running_mean']
    b_dense_blocks_1_layers_9_0_running_var = ph['b_dense_blocks_1_layers_9_0_running_var']
    b_dense_blocks_1_layers_9_0_num_batches_tracked = ph['b_dense_blocks_1_layers_9_0_num_batches_tracked']
    b_dense_blocks_1_layers_10_0_running_mean = ph['b_dense_blocks_1_layers_10_0_running_mean']
    b_dense_blocks_1_layers_10_0_running_var = ph['b_dense_blocks_1_layers_10_0_running_var']
    b_dense_blocks_1_layers_10_0_num_batches_tracked = ph['b_dense_blocks_1_layers_10_0_num_batches_tracked']
    b_dense_blocks_1_layers_11_0_running_mean = ph['b_dense_blocks_1_layers_11_0_running_mean']
    b_dense_blocks_1_layers_11_0_running_var = ph['b_dense_blocks_1_layers_11_0_running_var']
    b_dense_blocks_1_layers_11_0_num_batches_tracked = ph['b_dense_blocks_1_layers_11_0_num_batches_tracked']
    b_transition_layers_1_transition_0_running_mean = ph['b_transition_layers_1_transition_0_running_mean']
    b_transition_layers_1_transition_0_running_var = ph['b_transition_layers_1_transition_0_running_var']
    b_transition_layers_1_transition_0_num_batches_tracked = ph['b_transition_layers_1_transition_0_num_batches_tracked']
    b_dense_blocks_2_layers_0_0_running_mean = ph['b_dense_blocks_2_layers_0_0_running_mean']
    b_dense_blocks_2_layers_0_0_running_var = ph['b_dense_blocks_2_layers_0_0_running_var']
    b_dense_blocks_2_layers_0_0_num_batches_tracked = ph['b_dense_blocks_2_layers_0_0_num_batches_tracked']
    b_dense_blocks_2_layers_1_0_running_mean = ph['b_dense_blocks_2_layers_1_0_running_mean']
    b_dense_blocks_2_layers_1_0_running_var = ph['b_dense_blocks_2_layers_1_0_running_var']
    b_dense_blocks_2_layers_1_0_num_batches_tracked = ph['b_dense_blocks_2_layers_1_0_num_batches_tracked']
    b_dense_blocks_2_layers_2_0_running_mean = ph['b_dense_blocks_2_layers_2_0_running_mean']
    b_dense_blocks_2_layers_2_0_running_var = ph['b_dense_blocks_2_layers_2_0_running_var']
    b_dense_blocks_2_layers_2_0_num_batches_tracked = ph['b_dense_blocks_2_layers_2_0_num_batches_tracked']
    b_dense_blocks_2_layers_3_0_running_mean = ph['b_dense_blocks_2_layers_3_0_running_mean']
    b_dense_blocks_2_layers_3_0_running_var = ph['b_dense_blocks_2_layers_3_0_running_var']
    b_dense_blocks_2_layers_3_0_num_batches_tracked = ph['b_dense_blocks_2_layers_3_0_num_batches_tracked']
    b_dense_blocks_2_layers_4_0_running_mean = ph['b_dense_blocks_2_layers_4_0_running_mean']
    b_dense_blocks_2_layers_4_0_running_var = ph['b_dense_blocks_2_layers_4_0_running_var']
    b_dense_blocks_2_layers_4_0_num_batches_tracked = ph['b_dense_blocks_2_layers_4_0_num_batches_tracked']
    b_dense_blocks_2_layers_5_0_running_mean = ph['b_dense_blocks_2_layers_5_0_running_mean']
    b_dense_blocks_2_layers_5_0_running_var = ph['b_dense_blocks_2_layers_5_0_running_var']
    b_dense_blocks_2_layers_5_0_num_batches_tracked = ph['b_dense_blocks_2_layers_5_0_num_batches_tracked']
    b_dense_blocks_2_layers_6_0_running_mean = ph['b_dense_blocks_2_layers_6_0_running_mean']
    b_dense_blocks_2_layers_6_0_running_var = ph['b_dense_blocks_2_layers_6_0_running_var']
    b_dense_blocks_2_layers_6_0_num_batches_tracked = ph['b_dense_blocks_2_layers_6_0_num_batches_tracked']
    b_dense_blocks_2_layers_7_0_running_mean = ph['b_dense_blocks_2_layers_7_0_running_mean']
    b_dense_blocks_2_layers_7_0_running_var = ph['b_dense_blocks_2_layers_7_0_running_var']
    b_dense_blocks_2_layers_7_0_num_batches_tracked = ph['b_dense_blocks_2_layers_7_0_num_batches_tracked']
    b_dense_blocks_2_layers_8_0_running_mean = ph['b_dense_blocks_2_layers_8_0_running_mean']
    b_dense_blocks_2_layers_8_0_running_var = ph['b_dense_blocks_2_layers_8_0_running_var']
    b_dense_blocks_2_layers_8_0_num_batches_tracked = ph['b_dense_blocks_2_layers_8_0_num_batches_tracked']
    b_dense_blocks_2_layers_9_0_running_mean = ph['b_dense_blocks_2_layers_9_0_running_mean']
    b_dense_blocks_2_layers_9_0_running_var = ph['b_dense_blocks_2_layers_9_0_running_var']
    b_dense_blocks_2_layers_9_0_num_batches_tracked = ph['b_dense_blocks_2_layers_9_0_num_batches_tracked']
    b_dense_blocks_2_layers_10_0_running_mean = ph['b_dense_blocks_2_layers_10_0_running_mean']
    b_dense_blocks_2_layers_10_0_running_var = ph['b_dense_blocks_2_layers_10_0_running_var']
    b_dense_blocks_2_layers_10_0_num_batches_tracked = ph['b_dense_blocks_2_layers_10_0_num_batches_tracked']
    b_dense_blocks_2_layers_11_0_running_mean = ph['b_dense_blocks_2_layers_11_0_running_mean']
    b_dense_blocks_2_layers_11_0_running_var = ph['b_dense_blocks_2_layers_11_0_running_var']
    b_dense_blocks_2_layers_11_0_num_batches_tracked = ph['b_dense_blocks_2_layers_11_0_num_batches_tracked']
    b_dense_blocks_2_layers_12_0_running_mean = ph['b_dense_blocks_2_layers_12_0_running_mean']
    b_dense_blocks_2_layers_12_0_running_var = ph['b_dense_blocks_2_layers_12_0_running_var']
    b_dense_blocks_2_layers_12_0_num_batches_tracked = ph['b_dense_blocks_2_layers_12_0_num_batches_tracked']
    b_dense_blocks_2_layers_13_0_running_mean = ph['b_dense_blocks_2_layers_13_0_running_mean']
    b_dense_blocks_2_layers_13_0_running_var = ph['b_dense_blocks_2_layers_13_0_running_var']
    b_dense_blocks_2_layers_13_0_num_batches_tracked = ph['b_dense_blocks_2_layers_13_0_num_batches_tracked']
    b_dense_blocks_2_layers_14_0_running_mean = ph['b_dense_blocks_2_layers_14_0_running_mean']
    b_dense_blocks_2_layers_14_0_running_var = ph['b_dense_blocks_2_layers_14_0_running_var']
    b_dense_blocks_2_layers_14_0_num_batches_tracked = ph['b_dense_blocks_2_layers_14_0_num_batches_tracked']
    b_dense_blocks_2_layers_15_0_running_mean = ph['b_dense_blocks_2_layers_15_0_running_mean']
    b_dense_blocks_2_layers_15_0_running_var = ph['b_dense_blocks_2_layers_15_0_running_var']
    b_dense_blocks_2_layers_15_0_num_batches_tracked = ph['b_dense_blocks_2_layers_15_0_num_batches_tracked']
    b_dense_blocks_2_layers_16_0_running_mean = ph['b_dense_blocks_2_layers_16_0_running_mean']
    b_dense_blocks_2_layers_16_0_running_var = ph['b_dense_blocks_2_layers_16_0_running_var']
    b_dense_blocks_2_layers_16_0_num_batches_tracked = ph['b_dense_blocks_2_layers_16_0_num_batches_tracked']
    b_dense_blocks_2_layers_17_0_running_mean = ph['b_dense_blocks_2_layers_17_0_running_mean']
    b_dense_blocks_2_layers_17_0_running_var = ph['b_dense_blocks_2_layers_17_0_running_var']
    b_dense_blocks_2_layers_17_0_num_batches_tracked = ph['b_dense_blocks_2_layers_17_0_num_batches_tracked']
    b_dense_blocks_2_layers_18_0_running_mean = ph['b_dense_blocks_2_layers_18_0_running_mean']
    b_dense_blocks_2_layers_18_0_running_var = ph['b_dense_blocks_2_layers_18_0_running_var']
    b_dense_blocks_2_layers_18_0_num_batches_tracked = ph['b_dense_blocks_2_layers_18_0_num_batches_tracked']
    b_dense_blocks_2_layers_19_0_running_mean = ph['b_dense_blocks_2_layers_19_0_running_mean']
    b_dense_blocks_2_layers_19_0_running_var = ph['b_dense_blocks_2_layers_19_0_running_var']
    b_dense_blocks_2_layers_19_0_num_batches_tracked = ph['b_dense_blocks_2_layers_19_0_num_batches_tracked']
    b_dense_blocks_2_layers_20_0_running_mean = ph['b_dense_blocks_2_layers_20_0_running_mean']
    b_dense_blocks_2_layers_20_0_running_var = ph['b_dense_blocks_2_layers_20_0_running_var']
    b_dense_blocks_2_layers_20_0_num_batches_tracked = ph['b_dense_blocks_2_layers_20_0_num_batches_tracked']
    b_dense_blocks_2_layers_21_0_running_mean = ph['b_dense_blocks_2_layers_21_0_running_mean']
    b_dense_blocks_2_layers_21_0_running_var = ph['b_dense_blocks_2_layers_21_0_running_var']
    b_dense_blocks_2_layers_21_0_num_batches_tracked = ph['b_dense_blocks_2_layers_21_0_num_batches_tracked']
    b_dense_blocks_2_layers_22_0_running_mean = ph['b_dense_blocks_2_layers_22_0_running_mean']
    b_dense_blocks_2_layers_22_0_running_var = ph['b_dense_blocks_2_layers_22_0_running_var']
    b_dense_blocks_2_layers_22_0_num_batches_tracked = ph['b_dense_blocks_2_layers_22_0_num_batches_tracked']
    b_dense_blocks_2_layers_23_0_running_mean = ph['b_dense_blocks_2_layers_23_0_running_mean']
    b_dense_blocks_2_layers_23_0_running_var = ph['b_dense_blocks_2_layers_23_0_running_var']
    b_dense_blocks_2_layers_23_0_num_batches_tracked = ph['b_dense_blocks_2_layers_23_0_num_batches_tracked']
    b_dense_blocks_2_layers_24_0_running_mean = ph['b_dense_blocks_2_layers_24_0_running_mean']
    b_dense_blocks_2_layers_24_0_running_var = ph['b_dense_blocks_2_layers_24_0_running_var']
    b_dense_blocks_2_layers_24_0_num_batches_tracked = ph['b_dense_blocks_2_layers_24_0_num_batches_tracked']
    b_dense_blocks_2_layers_25_0_running_mean = ph['b_dense_blocks_2_layers_25_0_running_mean']
    b_dense_blocks_2_layers_25_0_running_var = ph['b_dense_blocks_2_layers_25_0_running_var']
    b_dense_blocks_2_layers_25_0_num_batches_tracked = ph['b_dense_blocks_2_layers_25_0_num_batches_tracked']
    b_dense_blocks_2_layers_26_0_running_mean = ph['b_dense_blocks_2_layers_26_0_running_mean']
    b_dense_blocks_2_layers_26_0_running_var = ph['b_dense_blocks_2_layers_26_0_running_var']
    b_dense_blocks_2_layers_26_0_num_batches_tracked = ph['b_dense_blocks_2_layers_26_0_num_batches_tracked']
    b_dense_blocks_2_layers_27_0_running_mean = ph['b_dense_blocks_2_layers_27_0_running_mean']
    b_dense_blocks_2_layers_27_0_running_var = ph['b_dense_blocks_2_layers_27_0_running_var']
    b_dense_blocks_2_layers_27_0_num_batches_tracked = ph['b_dense_blocks_2_layers_27_0_num_batches_tracked']
    b_dense_blocks_2_layers_28_0_running_mean = ph['b_dense_blocks_2_layers_28_0_running_mean']
    b_dense_blocks_2_layers_28_0_running_var = ph['b_dense_blocks_2_layers_28_0_running_var']
    b_dense_blocks_2_layers_28_0_num_batches_tracked = ph['b_dense_blocks_2_layers_28_0_num_batches_tracked']
    b_dense_blocks_2_layers_29_0_running_mean = ph['b_dense_blocks_2_layers_29_0_running_mean']
    b_dense_blocks_2_layers_29_0_running_var = ph['b_dense_blocks_2_layers_29_0_running_var']
    b_dense_blocks_2_layers_29_0_num_batches_tracked = ph['b_dense_blocks_2_layers_29_0_num_batches_tracked']
    b_dense_blocks_2_layers_30_0_running_mean = ph['b_dense_blocks_2_layers_30_0_running_mean']
    b_dense_blocks_2_layers_30_0_running_var = ph['b_dense_blocks_2_layers_30_0_running_var']
    b_dense_blocks_2_layers_30_0_num_batches_tracked = ph['b_dense_blocks_2_layers_30_0_num_batches_tracked']
    b_dense_blocks_2_layers_31_0_running_mean = ph['b_dense_blocks_2_layers_31_0_running_mean']
    b_dense_blocks_2_layers_31_0_running_var = ph['b_dense_blocks_2_layers_31_0_running_var']
    b_dense_blocks_2_layers_31_0_num_batches_tracked = ph['b_dense_blocks_2_layers_31_0_num_batches_tracked']
    b_dense_blocks_2_layers_32_0_running_mean = ph['b_dense_blocks_2_layers_32_0_running_mean']
    b_dense_blocks_2_layers_32_0_running_var = ph['b_dense_blocks_2_layers_32_0_running_var']
    b_dense_blocks_2_layers_32_0_num_batches_tracked = ph['b_dense_blocks_2_layers_32_0_num_batches_tracked']
    b_dense_blocks_2_layers_33_0_running_mean = ph['b_dense_blocks_2_layers_33_0_running_mean']
    b_dense_blocks_2_layers_33_0_running_var = ph['b_dense_blocks_2_layers_33_0_running_var']
    b_dense_blocks_2_layers_33_0_num_batches_tracked = ph['b_dense_blocks_2_layers_33_0_num_batches_tracked']
    b_dense_blocks_2_layers_34_0_running_mean = ph['b_dense_blocks_2_layers_34_0_running_mean']
    b_dense_blocks_2_layers_34_0_running_var = ph['b_dense_blocks_2_layers_34_0_running_var']
    b_dense_blocks_2_layers_34_0_num_batches_tracked = ph['b_dense_blocks_2_layers_34_0_num_batches_tracked']
    b_dense_blocks_2_layers_35_0_running_mean = ph['b_dense_blocks_2_layers_35_0_running_mean']
    b_dense_blocks_2_layers_35_0_running_var = ph['b_dense_blocks_2_layers_35_0_running_var']
    b_dense_blocks_2_layers_35_0_num_batches_tracked = ph['b_dense_blocks_2_layers_35_0_num_batches_tracked']
    b_dense_blocks_2_layers_36_0_running_mean = ph['b_dense_blocks_2_layers_36_0_running_mean']
    b_dense_blocks_2_layers_36_0_running_var = ph['b_dense_blocks_2_layers_36_0_running_var']
    b_dense_blocks_2_layers_36_0_num_batches_tracked = ph['b_dense_blocks_2_layers_36_0_num_batches_tracked']
    b_dense_blocks_2_layers_37_0_running_mean = ph['b_dense_blocks_2_layers_37_0_running_mean']
    b_dense_blocks_2_layers_37_0_running_var = ph['b_dense_blocks_2_layers_37_0_running_var']
    b_dense_blocks_2_layers_37_0_num_batches_tracked = ph['b_dense_blocks_2_layers_37_0_num_batches_tracked']
    b_dense_blocks_2_layers_38_0_running_mean = ph['b_dense_blocks_2_layers_38_0_running_mean']
    b_dense_blocks_2_layers_38_0_running_var = ph['b_dense_blocks_2_layers_38_0_running_var']
    b_dense_blocks_2_layers_38_0_num_batches_tracked = ph['b_dense_blocks_2_layers_38_0_num_batches_tracked']
    b_dense_blocks_2_layers_39_0_running_mean = ph['b_dense_blocks_2_layers_39_0_running_mean']
    b_dense_blocks_2_layers_39_0_running_var = ph['b_dense_blocks_2_layers_39_0_running_var']
    b_dense_blocks_2_layers_39_0_num_batches_tracked = ph['b_dense_blocks_2_layers_39_0_num_batches_tracked']
    b_dense_blocks_2_layers_40_0_running_mean = ph['b_dense_blocks_2_layers_40_0_running_mean']
    b_dense_blocks_2_layers_40_0_running_var = ph['b_dense_blocks_2_layers_40_0_running_var']
    b_dense_blocks_2_layers_40_0_num_batches_tracked = ph['b_dense_blocks_2_layers_40_0_num_batches_tracked']
    b_dense_blocks_2_layers_41_0_running_mean = ph['b_dense_blocks_2_layers_41_0_running_mean']
    b_dense_blocks_2_layers_41_0_running_var = ph['b_dense_blocks_2_layers_41_0_running_var']
    b_dense_blocks_2_layers_41_0_num_batches_tracked = ph['b_dense_blocks_2_layers_41_0_num_batches_tracked']
    b_dense_blocks_2_layers_42_0_running_mean = ph['b_dense_blocks_2_layers_42_0_running_mean']
    b_dense_blocks_2_layers_42_0_running_var = ph['b_dense_blocks_2_layers_42_0_running_var']
    b_dense_blocks_2_layers_42_0_num_batches_tracked = ph['b_dense_blocks_2_layers_42_0_num_batches_tracked']
    b_dense_blocks_2_layers_43_0_running_mean = ph['b_dense_blocks_2_layers_43_0_running_mean']
    b_dense_blocks_2_layers_43_0_running_var = ph['b_dense_blocks_2_layers_43_0_running_var']
    b_dense_blocks_2_layers_43_0_num_batches_tracked = ph['b_dense_blocks_2_layers_43_0_num_batches_tracked']
    b_dense_blocks_2_layers_44_0_running_mean = ph['b_dense_blocks_2_layers_44_0_running_mean']
    b_dense_blocks_2_layers_44_0_running_var = ph['b_dense_blocks_2_layers_44_0_running_var']
    b_dense_blocks_2_layers_44_0_num_batches_tracked = ph['b_dense_blocks_2_layers_44_0_num_batches_tracked']
    b_dense_blocks_2_layers_45_0_running_mean = ph['b_dense_blocks_2_layers_45_0_running_mean']
    b_dense_blocks_2_layers_45_0_running_var = ph['b_dense_blocks_2_layers_45_0_running_var']
    b_dense_blocks_2_layers_45_0_num_batches_tracked = ph['b_dense_blocks_2_layers_45_0_num_batches_tracked']
    b_dense_blocks_2_layers_46_0_running_mean = ph['b_dense_blocks_2_layers_46_0_running_mean']
    b_dense_blocks_2_layers_46_0_running_var = ph['b_dense_blocks_2_layers_46_0_running_var']
    b_dense_blocks_2_layers_46_0_num_batches_tracked = ph['b_dense_blocks_2_layers_46_0_num_batches_tracked']
    b_dense_blocks_2_layers_47_0_running_mean = ph['b_dense_blocks_2_layers_47_0_running_mean']
    b_dense_blocks_2_layers_47_0_running_var = ph['b_dense_blocks_2_layers_47_0_running_var']
    b_dense_blocks_2_layers_47_0_num_batches_tracked = ph['b_dense_blocks_2_layers_47_0_num_batches_tracked']
    b_transition_layers_2_transition_0_running_mean = ph['b_transition_layers_2_transition_0_running_mean']
    b_transition_layers_2_transition_0_running_var = ph['b_transition_layers_2_transition_0_running_var']
    b_transition_layers_2_transition_0_num_batches_tracked = ph['b_transition_layers_2_transition_0_num_batches_tracked']
    b_dense_blocks_3_layers_0_0_running_mean = ph['b_dense_blocks_3_layers_0_0_running_mean']
    b_dense_blocks_3_layers_0_0_running_var = ph['b_dense_blocks_3_layers_0_0_running_var']
    b_dense_blocks_3_layers_0_0_num_batches_tracked = ph['b_dense_blocks_3_layers_0_0_num_batches_tracked']
    b_dense_blocks_3_layers_1_0_running_mean = ph['b_dense_blocks_3_layers_1_0_running_mean']
    b_dense_blocks_3_layers_1_0_running_var = ph['b_dense_blocks_3_layers_1_0_running_var']
    b_dense_blocks_3_layers_1_0_num_batches_tracked = ph['b_dense_blocks_3_layers_1_0_num_batches_tracked']
    b_dense_blocks_3_layers_2_0_running_mean = ph['b_dense_blocks_3_layers_2_0_running_mean']
    b_dense_blocks_3_layers_2_0_running_var = ph['b_dense_blocks_3_layers_2_0_running_var']
    b_dense_blocks_3_layers_2_0_num_batches_tracked = ph['b_dense_blocks_3_layers_2_0_num_batches_tracked']
    b_dense_blocks_3_layers_3_0_running_mean = ph['b_dense_blocks_3_layers_3_0_running_mean']
    b_dense_blocks_3_layers_3_0_running_var = ph['b_dense_blocks_3_layers_3_0_running_var']
    b_dense_blocks_3_layers_3_0_num_batches_tracked = ph['b_dense_blocks_3_layers_3_0_num_batches_tracked']
    b_dense_blocks_3_layers_4_0_running_mean = ph['b_dense_blocks_3_layers_4_0_running_mean']
    b_dense_blocks_3_layers_4_0_running_var = ph['b_dense_blocks_3_layers_4_0_running_var']
    b_dense_blocks_3_layers_4_0_num_batches_tracked = ph['b_dense_blocks_3_layers_4_0_num_batches_tracked']
    b_dense_blocks_3_layers_5_0_running_mean = ph['b_dense_blocks_3_layers_5_0_running_mean']
    b_dense_blocks_3_layers_5_0_running_var = ph['b_dense_blocks_3_layers_5_0_running_var']
    b_dense_blocks_3_layers_5_0_num_batches_tracked = ph['b_dense_blocks_3_layers_5_0_num_batches_tracked']
    b_dense_blocks_3_layers_6_0_running_mean = ph['b_dense_blocks_3_layers_6_0_running_mean']
    b_dense_blocks_3_layers_6_0_running_var = ph['b_dense_blocks_3_layers_6_0_running_var']
    b_dense_blocks_3_layers_6_0_num_batches_tracked = ph['b_dense_blocks_3_layers_6_0_num_batches_tracked']
    b_dense_blocks_3_layers_7_0_running_mean = ph['b_dense_blocks_3_layers_7_0_running_mean']
    b_dense_blocks_3_layers_7_0_running_var = ph['b_dense_blocks_3_layers_7_0_running_var']
    b_dense_blocks_3_layers_7_0_num_batches_tracked = ph['b_dense_blocks_3_layers_7_0_num_batches_tracked']
    b_dense_blocks_3_layers_8_0_running_mean = ph['b_dense_blocks_3_layers_8_0_running_mean']
    b_dense_blocks_3_layers_8_0_running_var = ph['b_dense_blocks_3_layers_8_0_running_var']
    b_dense_blocks_3_layers_8_0_num_batches_tracked = ph['b_dense_blocks_3_layers_8_0_num_batches_tracked']
    b_dense_blocks_3_layers_9_0_running_mean = ph['b_dense_blocks_3_layers_9_0_running_mean']
    b_dense_blocks_3_layers_9_0_running_var = ph['b_dense_blocks_3_layers_9_0_running_var']
    b_dense_blocks_3_layers_9_0_num_batches_tracked = ph['b_dense_blocks_3_layers_9_0_num_batches_tracked']
    b_dense_blocks_3_layers_10_0_running_mean = ph['b_dense_blocks_3_layers_10_0_running_mean']
    b_dense_blocks_3_layers_10_0_running_var = ph['b_dense_blocks_3_layers_10_0_running_var']
    b_dense_blocks_3_layers_10_0_num_batches_tracked = ph['b_dense_blocks_3_layers_10_0_num_batches_tracked']
    b_dense_blocks_3_layers_11_0_running_mean = ph['b_dense_blocks_3_layers_11_0_running_mean']
    b_dense_blocks_3_layers_11_0_running_var = ph['b_dense_blocks_3_layers_11_0_running_var']
    b_dense_blocks_3_layers_11_0_num_batches_tracked = ph['b_dense_blocks_3_layers_11_0_num_batches_tracked']
    b_dense_blocks_3_layers_12_0_running_mean = ph['b_dense_blocks_3_layers_12_0_running_mean']
    b_dense_blocks_3_layers_12_0_running_var = ph['b_dense_blocks_3_layers_12_0_running_var']
    b_dense_blocks_3_layers_12_0_num_batches_tracked = ph['b_dense_blocks_3_layers_12_0_num_batches_tracked']
    b_dense_blocks_3_layers_13_0_running_mean = ph['b_dense_blocks_3_layers_13_0_running_mean']
    b_dense_blocks_3_layers_13_0_running_var = ph['b_dense_blocks_3_layers_13_0_running_var']
    b_dense_blocks_3_layers_13_0_num_batches_tracked = ph['b_dense_blocks_3_layers_13_0_num_batches_tracked']
    b_dense_blocks_3_layers_14_0_running_mean = ph['b_dense_blocks_3_layers_14_0_running_mean']
    b_dense_blocks_3_layers_14_0_running_var = ph['b_dense_blocks_3_layers_14_0_running_var']
    b_dense_blocks_3_layers_14_0_num_batches_tracked = ph['b_dense_blocks_3_layers_14_0_num_batches_tracked']
    b_dense_blocks_3_layers_15_0_running_mean = ph['b_dense_blocks_3_layers_15_0_running_mean']
    b_dense_blocks_3_layers_15_0_running_var = ph['b_dense_blocks_3_layers_15_0_running_var']
    b_dense_blocks_3_layers_15_0_num_batches_tracked = ph['b_dense_blocks_3_layers_15_0_num_batches_tracked']
    b_dense_blocks_3_layers_16_0_running_mean = ph['b_dense_blocks_3_layers_16_0_running_mean']
    b_dense_blocks_3_layers_16_0_running_var = ph['b_dense_blocks_3_layers_16_0_running_var']
    b_dense_blocks_3_layers_16_0_num_batches_tracked = ph['b_dense_blocks_3_layers_16_0_num_batches_tracked']
    b_dense_blocks_3_layers_17_0_running_mean = ph['b_dense_blocks_3_layers_17_0_running_mean']
    b_dense_blocks_3_layers_17_0_running_var = ph['b_dense_blocks_3_layers_17_0_running_var']
    b_dense_blocks_3_layers_17_0_num_batches_tracked = ph['b_dense_blocks_3_layers_17_0_num_batches_tracked']
    b_dense_blocks_3_layers_18_0_running_mean = ph['b_dense_blocks_3_layers_18_0_running_mean']
    b_dense_blocks_3_layers_18_0_running_var = ph['b_dense_blocks_3_layers_18_0_running_var']
    b_dense_blocks_3_layers_18_0_num_batches_tracked = ph['b_dense_blocks_3_layers_18_0_num_batches_tracked']
    b_dense_blocks_3_layers_19_0_running_mean = ph['b_dense_blocks_3_layers_19_0_running_mean']
    b_dense_blocks_3_layers_19_0_running_var = ph['b_dense_blocks_3_layers_19_0_running_var']
    b_dense_blocks_3_layers_19_0_num_batches_tracked = ph['b_dense_blocks_3_layers_19_0_num_batches_tracked']
    b_dense_blocks_3_layers_20_0_running_mean = ph['b_dense_blocks_3_layers_20_0_running_mean']
    b_dense_blocks_3_layers_20_0_running_var = ph['b_dense_blocks_3_layers_20_0_running_var']
    b_dense_blocks_3_layers_20_0_num_batches_tracked = ph['b_dense_blocks_3_layers_20_0_num_batches_tracked']
    b_dense_blocks_3_layers_21_0_running_mean = ph['b_dense_blocks_3_layers_21_0_running_mean']
    b_dense_blocks_3_layers_21_0_running_var = ph['b_dense_blocks_3_layers_21_0_running_var']
    b_dense_blocks_3_layers_21_0_num_batches_tracked = ph['b_dense_blocks_3_layers_21_0_num_batches_tracked']
    b_dense_blocks_3_layers_22_0_running_mean = ph['b_dense_blocks_3_layers_22_0_running_mean']
    b_dense_blocks_3_layers_22_0_running_var = ph['b_dense_blocks_3_layers_22_0_running_var']
    b_dense_blocks_3_layers_22_0_num_batches_tracked = ph['b_dense_blocks_3_layers_22_0_num_batches_tracked']
    b_dense_blocks_3_layers_23_0_running_mean = ph['b_dense_blocks_3_layers_23_0_running_mean']
    b_dense_blocks_3_layers_23_0_running_var = ph['b_dense_blocks_3_layers_23_0_running_var']
    b_dense_blocks_3_layers_23_0_num_batches_tracked = ph['b_dense_blocks_3_layers_23_0_num_batches_tracked']
    b_dense_blocks_3_layers_24_0_running_mean = ph['b_dense_blocks_3_layers_24_0_running_mean']
    b_dense_blocks_3_layers_24_0_running_var = ph['b_dense_blocks_3_layers_24_0_running_var']
    b_dense_blocks_3_layers_24_0_num_batches_tracked = ph['b_dense_blocks_3_layers_24_0_num_batches_tracked']
    b_dense_blocks_3_layers_25_0_running_mean = ph['b_dense_blocks_3_layers_25_0_running_mean']
    b_dense_blocks_3_layers_25_0_running_var = ph['b_dense_blocks_3_layers_25_0_running_var']
    b_dense_blocks_3_layers_25_0_num_batches_tracked = ph['b_dense_blocks_3_layers_25_0_num_batches_tracked']
    b_dense_blocks_3_layers_26_0_running_mean = ph['b_dense_blocks_3_layers_26_0_running_mean']
    b_dense_blocks_3_layers_26_0_running_var = ph['b_dense_blocks_3_layers_26_0_running_var']
    b_dense_blocks_3_layers_26_0_num_batches_tracked = ph['b_dense_blocks_3_layers_26_0_num_batches_tracked']
    b_dense_blocks_3_layers_27_0_running_mean = ph['b_dense_blocks_3_layers_27_0_running_mean']
    b_dense_blocks_3_layers_27_0_running_var = ph['b_dense_blocks_3_layers_27_0_running_var']
    b_dense_blocks_3_layers_27_0_num_batches_tracked = ph['b_dense_blocks_3_layers_27_0_num_batches_tracked']
    b_dense_blocks_3_layers_28_0_running_mean = ph['b_dense_blocks_3_layers_28_0_running_mean']
    b_dense_blocks_3_layers_28_0_running_var = ph['b_dense_blocks_3_layers_28_0_running_var']
    b_dense_blocks_3_layers_28_0_num_batches_tracked = ph['b_dense_blocks_3_layers_28_0_num_batches_tracked']
    b_dense_blocks_3_layers_29_0_running_mean = ph['b_dense_blocks_3_layers_29_0_running_mean']
    b_dense_blocks_3_layers_29_0_running_var = ph['b_dense_blocks_3_layers_29_0_running_var']
    b_dense_blocks_3_layers_29_0_num_batches_tracked = ph['b_dense_blocks_3_layers_29_0_num_batches_tracked']
    b_dense_blocks_3_layers_30_0_running_mean = ph['b_dense_blocks_3_layers_30_0_running_mean']
    b_dense_blocks_3_layers_30_0_running_var = ph['b_dense_blocks_3_layers_30_0_running_var']
    b_dense_blocks_3_layers_30_0_num_batches_tracked = ph['b_dense_blocks_3_layers_30_0_num_batches_tracked']
    b_dense_blocks_3_layers_31_0_running_mean = ph['b_dense_blocks_3_layers_31_0_running_mean']
    b_dense_blocks_3_layers_31_0_running_var = ph['b_dense_blocks_3_layers_31_0_running_var']
    b_dense_blocks_3_layers_31_0_num_batches_tracked = ph['b_dense_blocks_3_layers_31_0_num_batches_tracked']
    b_final_bn_running_mean = ph['b_final_bn_running_mean']
    b_final_bn_running_var = ph['b_final_bn_running_var']
    b_final_bn_num_batches_tracked = ph['b_final_bn_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_features_0_weight, None, [2, 2], [3, 3])
    add_ = torch.ops.aten.add_.Tensor(b_features_1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_features_1_weight, p_features_1_bias, b_features_1_running_mean, b_features_1_running_var, True, 0.1, 1e-05, True)
    relu_ = torch.ops.aten.relu_.default(batch_norm)
    max_pool2d = torch.ops.aten.max_pool2d.default(relu_, [3, 3], [2, 2], [1, 1])
    add__1 = torch.ops.aten.add_.Tensor(b_dense_blocks_0_layers_0_0_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(max_pool2d, p_dense_blocks_0_layers_0_0_weight, p_dense_blocks_0_layers_0_0_bias, b_dense_blocks_0_layers_0_0_running_mean, b_dense_blocks_0_layers_0_0_running_var, True, 0.1, 1e-05, True)
    relu__1 = torch.ops.aten.relu_.default(batch_norm_1)
    conv2d_1 = torch.ops.aten.conv2d.default(relu__1, p_dense_blocks_0_layers_0_2_weight, None, [1, 1], [1, 1])
    dropout = torch.ops.aten.dropout.default(conv2d_1, 0.0, True)
    cat = torch.ops.aten.cat.default([max_pool2d, dropout], 1)
    add__2 = torch.ops.aten.add_.Tensor(b_dense_blocks_0_layers_1_0_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(cat, p_dense_blocks_0_layers_1_0_weight, p_dense_blocks_0_layers_1_0_bias, b_dense_blocks_0_layers_1_0_running_mean, b_dense_blocks_0_layers_1_0_running_var, True, 0.1, 1e-05, True)
    relu__2 = torch.ops.aten.relu_.default(batch_norm_2)
    conv2d_2 = torch.ops.aten.conv2d.default(relu__2, p_dense_blocks_0_layers_1_2_weight, None, [1, 1], [1, 1])
    dropout_1 = torch.ops.aten.dropout.default(conv2d_2, 0.0, True)
    cat_1 = torch.ops.aten.cat.default([max_pool2d, dropout, dropout_1], 1)
    add__3 = torch.ops.aten.add_.Tensor(b_dense_blocks_0_layers_2_0_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(cat_1, p_dense_blocks_0_layers_2_0_weight, p_dense_blocks_0_layers_2_0_bias, b_dense_blocks_0_layers_2_0_running_mean, b_dense_blocks_0_layers_2_0_running_var, True, 0.1, 1e-05, True)
    relu__3 = torch.ops.aten.relu_.default(batch_norm_3)
    conv2d_3 = torch.ops.aten.conv2d.default(relu__3, p_dense_blocks_0_layers_2_2_weight, None, [1, 1], [1, 1])
    dropout_2 = torch.ops.aten.dropout.default(conv2d_3, 0.0, True)
    cat_2 = torch.ops.aten.cat.default([max_pool2d, dropout, dropout_1, dropout_2], 1)
    add__4 = torch.ops.aten.add_.Tensor(b_dense_blocks_0_layers_3_0_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(cat_2, p_dense_blocks_0_layers_3_0_weight, p_dense_blocks_0_layers_3_0_bias, b_dense_blocks_0_layers_3_0_running_mean, b_dense_blocks_0_layers_3_0_running_var, True, 0.1, 1e-05, True)
    relu__4 = torch.ops.aten.relu_.default(batch_norm_4)
    conv2d_4 = torch.ops.aten.conv2d.default(relu__4, p_dense_blocks_0_layers_3_2_weight, None, [1, 1], [1, 1])
    dropout_3 = torch.ops.aten.dropout.default(conv2d_4, 0.0, True)
    cat_3 = torch.ops.aten.cat.default([max_pool2d, dropout, dropout_1, dropout_2, dropout_3], 1)
    add__5 = torch.ops.aten.add_.Tensor(b_dense_blocks_0_layers_4_0_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(cat_3, p_dense_blocks_0_layers_4_0_weight, p_dense_blocks_0_layers_4_0_bias, b_dense_blocks_0_layers_4_0_running_mean, b_dense_blocks_0_layers_4_0_running_var, True, 0.1, 1e-05, True)
    relu__5 = torch.ops.aten.relu_.default(batch_norm_5)
    conv2d_5 = torch.ops.aten.conv2d.default(relu__5, p_dense_blocks_0_layers_4_2_weight, None, [1, 1], [1, 1])
    dropout_4 = torch.ops.aten.dropout.default(conv2d_5, 0.0, True)
    cat_4 = torch.ops.aten.cat.default([max_pool2d, dropout, dropout_1, dropout_2, dropout_3, dropout_4], 1)
    add__6 = torch.ops.aten.add_.Tensor(b_dense_blocks_0_layers_5_0_num_batches_tracked, 1)
    batch_norm_6 = torch.ops.aten.batch_norm.default(cat_4, p_dense_blocks_0_layers_5_0_weight, p_dense_blocks_0_layers_5_0_bias, b_dense_blocks_0_layers_5_0_running_mean, b_dense_blocks_0_layers_5_0_running_var, True, 0.1, 1e-05, True)
    relu__6 = torch.ops.aten.relu_.default(batch_norm_6)
    conv2d_6 = torch.ops.aten.conv2d.default(relu__6, p_dense_blocks_0_layers_5_2_weight, None, [1, 1], [1, 1])
    dropout_5 = torch.ops.aten.dropout.default(conv2d_6, 0.0, True)
    cat_5 = torch.ops.aten.cat.default([max_pool2d, dropout, dropout_1, dropout_2, dropout_3, dropout_4, dropout_5], 1)
    add__7 = torch.ops.aten.add_.Tensor(b_transition_layers_0_transition_0_num_batches_tracked, 1)
    batch_norm_7 = torch.ops.aten.batch_norm.default(cat_5, p_transition_layers_0_transition_0_weight, p_transition_layers_0_transition_0_bias, b_transition_layers_0_transition_0_running_mean, b_transition_layers_0_transition_0_running_var, True, 0.1, 1e-05, True)
    relu__7 = torch.ops.aten.relu_.default(batch_norm_7)
    conv2d_7 = torch.ops.aten.conv2d.default(relu__7, p_transition_layers_0_transition_2_weight)
    avg_pool2d = torch.ops.aten.avg_pool2d.default(conv2d_7, [2, 2], [2, 2])
    add__8 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_0_0_num_batches_tracked, 1)
    batch_norm_8 = torch.ops.aten.batch_norm.default(avg_pool2d, p_dense_blocks_1_layers_0_0_weight, p_dense_blocks_1_layers_0_0_bias, b_dense_blocks_1_layers_0_0_running_mean, b_dense_blocks_1_layers_0_0_running_var, True, 0.1, 1e-05, True)
    relu__8 = torch.ops.aten.relu_.default(batch_norm_8)
    conv2d_8 = torch.ops.aten.conv2d.default(relu__8, p_dense_blocks_1_layers_0_2_weight, None, [1, 1], [1, 1])
    dropout_6 = torch.ops.aten.dropout.default(conv2d_8, 0.0, True)
    cat_6 = torch.ops.aten.cat.default([avg_pool2d, dropout_6], 1)
    add__9 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_1_0_num_batches_tracked, 1)
    batch_norm_9 = torch.ops.aten.batch_norm.default(cat_6, p_dense_blocks_1_layers_1_0_weight, p_dense_blocks_1_layers_1_0_bias, b_dense_blocks_1_layers_1_0_running_mean, b_dense_blocks_1_layers_1_0_running_var, True, 0.1, 1e-05, True)
    relu__9 = torch.ops.aten.relu_.default(batch_norm_9)
    conv2d_9 = torch.ops.aten.conv2d.default(relu__9, p_dense_blocks_1_layers_1_2_weight, None, [1, 1], [1, 1])
    dropout_7 = torch.ops.aten.dropout.default(conv2d_9, 0.0, True)
    cat_7 = torch.ops.aten.cat.default([avg_pool2d, dropout_6, dropout_7], 1)
    add__10 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_2_0_num_batches_tracked, 1)
    batch_norm_10 = torch.ops.aten.batch_norm.default(cat_7, p_dense_blocks_1_layers_2_0_weight, p_dense_blocks_1_layers_2_0_bias, b_dense_blocks_1_layers_2_0_running_mean, b_dense_blocks_1_layers_2_0_running_var, True, 0.1, 1e-05, True)
    relu__10 = torch.ops.aten.relu_.default(batch_norm_10)
    conv2d_10 = torch.ops.aten.conv2d.default(relu__10, p_dense_blocks_1_layers_2_2_weight, None, [1, 1], [1, 1])
    dropout_8 = torch.ops.aten.dropout.default(conv2d_10, 0.0, True)
    cat_8 = torch.ops.aten.cat.default([avg_pool2d, dropout_6, dropout_7, dropout_8], 1)
    add__11 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_3_0_num_batches_tracked, 1)
    batch_norm_11 = torch.ops.aten.batch_norm.default(cat_8, p_dense_blocks_1_layers_3_0_weight, p_dense_blocks_1_layers_3_0_bias, b_dense_blocks_1_layers_3_0_running_mean, b_dense_blocks_1_layers_3_0_running_var, True, 0.1, 1e-05, True)
    relu__11 = torch.ops.aten.relu_.default(batch_norm_11)
    conv2d_11 = torch.ops.aten.conv2d.default(relu__11, p_dense_blocks_1_layers_3_2_weight, None, [1, 1], [1, 1])
    dropout_9 = torch.ops.aten.dropout.default(conv2d_11, 0.0, True)
    cat_9 = torch.ops.aten.cat.default([avg_pool2d, dropout_6, dropout_7, dropout_8, dropout_9], 1)
    add__12 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_4_0_num_batches_tracked, 1)
    batch_norm_12 = torch.ops.aten.batch_norm.default(cat_9, p_dense_blocks_1_layers_4_0_weight, p_dense_blocks_1_layers_4_0_bias, b_dense_blocks_1_layers_4_0_running_mean, b_dense_blocks_1_layers_4_0_running_var, True, 0.1, 1e-05, True)
    relu__12 = torch.ops.aten.relu_.default(batch_norm_12)
    conv2d_12 = torch.ops.aten.conv2d.default(relu__12, p_dense_blocks_1_layers_4_2_weight, None, [1, 1], [1, 1])
    dropout_10 = torch.ops.aten.dropout.default(conv2d_12, 0.0, True)
    cat_10 = torch.ops.aten.cat.default([avg_pool2d, dropout_6, dropout_7, dropout_8, dropout_9, dropout_10], 1)
    add__13 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_5_0_num_batches_tracked, 1)
    batch_norm_13 = torch.ops.aten.batch_norm.default(cat_10, p_dense_blocks_1_layers_5_0_weight, p_dense_blocks_1_layers_5_0_bias, b_dense_blocks_1_layers_5_0_running_mean, b_dense_blocks_1_layers_5_0_running_var, True, 0.1, 1e-05, True)
    relu__13 = torch.ops.aten.relu_.default(batch_norm_13)
    conv2d_13 = torch.ops.aten.conv2d.default(relu__13, p_dense_blocks_1_layers_5_2_weight, None, [1, 1], [1, 1])
    dropout_11 = torch.ops.aten.dropout.default(conv2d_13, 0.0, True)
    cat_11 = torch.ops.aten.cat.default([avg_pool2d, dropout_6, dropout_7, dropout_8, dropout_9, dropout_10, dropout_11], 1)
    add__14 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_6_0_num_batches_tracked, 1)
    batch_norm_14 = torch.ops.aten.batch_norm.default(cat_11, p_dense_blocks_1_layers_6_0_weight, p_dense_blocks_1_layers_6_0_bias, b_dense_blocks_1_layers_6_0_running_mean, b_dense_blocks_1_layers_6_0_running_var, True, 0.1, 1e-05, True)
    relu__14 = torch.ops.aten.relu_.default(batch_norm_14)
    conv2d_14 = torch.ops.aten.conv2d.default(relu__14, p_dense_blocks_1_layers_6_2_weight, None, [1, 1], [1, 1])
    dropout_12 = torch.ops.aten.dropout.default(conv2d_14, 0.0, True)
    cat_12 = torch.ops.aten.cat.default([avg_pool2d, dropout_6, dropout_7, dropout_8, dropout_9, dropout_10, dropout_11, dropout_12], 1)
    add__15 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_7_0_num_batches_tracked, 1)
    batch_norm_15 = torch.ops.aten.batch_norm.default(cat_12, p_dense_blocks_1_layers_7_0_weight, p_dense_blocks_1_layers_7_0_bias, b_dense_blocks_1_layers_7_0_running_mean, b_dense_blocks_1_layers_7_0_running_var, True, 0.1, 1e-05, True)
    relu__15 = torch.ops.aten.relu_.default(batch_norm_15)
    conv2d_15 = torch.ops.aten.conv2d.default(relu__15, p_dense_blocks_1_layers_7_2_weight, None, [1, 1], [1, 1])
    dropout_13 = torch.ops.aten.dropout.default(conv2d_15, 0.0, True)
    cat_13 = torch.ops.aten.cat.default([avg_pool2d, dropout_6, dropout_7, dropout_8, dropout_9, dropout_10, dropout_11, dropout_12, dropout_13], 1)
    add__16 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_8_0_num_batches_tracked, 1)
    batch_norm_16 = torch.ops.aten.batch_norm.default(cat_13, p_dense_blocks_1_layers_8_0_weight, p_dense_blocks_1_layers_8_0_bias, b_dense_blocks_1_layers_8_0_running_mean, b_dense_blocks_1_layers_8_0_running_var, True, 0.1, 1e-05, True)
    relu__16 = torch.ops.aten.relu_.default(batch_norm_16)
    conv2d_16 = torch.ops.aten.conv2d.default(relu__16, p_dense_blocks_1_layers_8_2_weight, None, [1, 1], [1, 1])
    dropout_14 = torch.ops.aten.dropout.default(conv2d_16, 0.0, True)
    cat_14 = torch.ops.aten.cat.default([avg_pool2d, dropout_6, dropout_7, dropout_8, dropout_9, dropout_10, dropout_11, dropout_12, dropout_13, dropout_14], 1)
    add__17 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_9_0_num_batches_tracked, 1)
    batch_norm_17 = torch.ops.aten.batch_norm.default(cat_14, p_dense_blocks_1_layers_9_0_weight, p_dense_blocks_1_layers_9_0_bias, b_dense_blocks_1_layers_9_0_running_mean, b_dense_blocks_1_layers_9_0_running_var, True, 0.1, 1e-05, True)
    relu__17 = torch.ops.aten.relu_.default(batch_norm_17)
    conv2d_17 = torch.ops.aten.conv2d.default(relu__17, p_dense_blocks_1_layers_9_2_weight, None, [1, 1], [1, 1])
    dropout_15 = torch.ops.aten.dropout.default(conv2d_17, 0.0, True)
    cat_15 = torch.ops.aten.cat.default([avg_pool2d, dropout_6, dropout_7, dropout_8, dropout_9, dropout_10, dropout_11, dropout_12, dropout_13, dropout_14, dropout_15], 1)
    add__18 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_10_0_num_batches_tracked, 1)
    batch_norm_18 = torch.ops.aten.batch_norm.default(cat_15, p_dense_blocks_1_layers_10_0_weight, p_dense_blocks_1_layers_10_0_bias, b_dense_blocks_1_layers_10_0_running_mean, b_dense_blocks_1_layers_10_0_running_var, True, 0.1, 1e-05, True)
    relu__18 = torch.ops.aten.relu_.default(batch_norm_18)
    conv2d_18 = torch.ops.aten.conv2d.default(relu__18, p_dense_blocks_1_layers_10_2_weight, None, [1, 1], [1, 1])
    dropout_16 = torch.ops.aten.dropout.default(conv2d_18, 0.0, True)
    cat_16 = torch.ops.aten.cat.default([avg_pool2d, dropout_6, dropout_7, dropout_8, dropout_9, dropout_10, dropout_11, dropout_12, dropout_13, dropout_14, dropout_15, dropout_16], 1)
    add__19 = torch.ops.aten.add_.Tensor(b_dense_blocks_1_layers_11_0_num_batches_tracked, 1)
    batch_norm_19 = torch.ops.aten.batch_norm.default(cat_16, p_dense_blocks_1_layers_11_0_weight, p_dense_blocks_1_layers_11_0_bias, b_dense_blocks_1_layers_11_0_running_mean, b_dense_blocks_1_layers_11_0_running_var, True, 0.1, 1e-05, True)
    relu__19 = torch.ops.aten.relu_.default(batch_norm_19)
    conv2d_19 = torch.ops.aten.conv2d.default(relu__19, p_dense_blocks_1_layers_11_2_weight, None, [1, 1], [1, 1])
    dropout_17 = torch.ops.aten.dropout.default(conv2d_19, 0.0, True)
    cat_17 = torch.ops.aten.cat.default([avg_pool2d, dropout_6, dropout_7, dropout_8, dropout_9, dropout_10, dropout_11, dropout_12, dropout_13, dropout_14, dropout_15, dropout_16, dropout_17], 1)
    add__20 = torch.ops.aten.add_.Tensor(b_transition_layers_1_transition_0_num_batches_tracked, 1)
    batch_norm_20 = torch.ops.aten.batch_norm.default(cat_17, p_transition_layers_1_transition_0_weight, p_transition_layers_1_transition_0_bias, b_transition_layers_1_transition_0_running_mean, b_transition_layers_1_transition_0_running_var, True, 0.1, 1e-05, True)
    relu__20 = torch.ops.aten.relu_.default(batch_norm_20)
    conv2d_20 = torch.ops.aten.conv2d.default(relu__20, p_transition_layers_1_transition_2_weight)
    avg_pool2d_1 = torch.ops.aten.avg_pool2d.default(conv2d_20, [2, 2], [2, 2])
    add__21 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_0_0_num_batches_tracked, 1)
    batch_norm_21 = torch.ops.aten.batch_norm.default(avg_pool2d_1, p_dense_blocks_2_layers_0_0_weight, p_dense_blocks_2_layers_0_0_bias, b_dense_blocks_2_layers_0_0_running_mean, b_dense_blocks_2_layers_0_0_running_var, True, 0.1, 1e-05, True)
    relu__21 = torch.ops.aten.relu_.default(batch_norm_21)
    conv2d_21 = torch.ops.aten.conv2d.default(relu__21, p_dense_blocks_2_layers_0_2_weight, None, [1, 1], [1, 1])
    dropout_18 = torch.ops.aten.dropout.default(conv2d_21, 0.0, True)
    cat_18 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18], 1)
    add__22 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_1_0_num_batches_tracked, 1)
    batch_norm_22 = torch.ops.aten.batch_norm.default(cat_18, p_dense_blocks_2_layers_1_0_weight, p_dense_blocks_2_layers_1_0_bias, b_dense_blocks_2_layers_1_0_running_mean, b_dense_blocks_2_layers_1_0_running_var, True, 0.1, 1e-05, True)
    relu__22 = torch.ops.aten.relu_.default(batch_norm_22)
    conv2d_22 = torch.ops.aten.conv2d.default(relu__22, p_dense_blocks_2_layers_1_2_weight, None, [1, 1], [1, 1])
    dropout_19 = torch.ops.aten.dropout.default(conv2d_22, 0.0, True)
    cat_19 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19], 1)
    add__23 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_2_0_num_batches_tracked, 1)
    batch_norm_23 = torch.ops.aten.batch_norm.default(cat_19, p_dense_blocks_2_layers_2_0_weight, p_dense_blocks_2_layers_2_0_bias, b_dense_blocks_2_layers_2_0_running_mean, b_dense_blocks_2_layers_2_0_running_var, True, 0.1, 1e-05, True)
    relu__23 = torch.ops.aten.relu_.default(batch_norm_23)
    conv2d_23 = torch.ops.aten.conv2d.default(relu__23, p_dense_blocks_2_layers_2_2_weight, None, [1, 1], [1, 1])
    dropout_20 = torch.ops.aten.dropout.default(conv2d_23, 0.0, True)
    cat_20 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20], 1)
    add__24 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_3_0_num_batches_tracked, 1)
    batch_norm_24 = torch.ops.aten.batch_norm.default(cat_20, p_dense_blocks_2_layers_3_0_weight, p_dense_blocks_2_layers_3_0_bias, b_dense_blocks_2_layers_3_0_running_mean, b_dense_blocks_2_layers_3_0_running_var, True, 0.1, 1e-05, True)
    relu__24 = torch.ops.aten.relu_.default(batch_norm_24)
    conv2d_24 = torch.ops.aten.conv2d.default(relu__24, p_dense_blocks_2_layers_3_2_weight, None, [1, 1], [1, 1])
    dropout_21 = torch.ops.aten.dropout.default(conv2d_24, 0.0, True)
    cat_21 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21], 1)
    add__25 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_4_0_num_batches_tracked, 1)
    batch_norm_25 = torch.ops.aten.batch_norm.default(cat_21, p_dense_blocks_2_layers_4_0_weight, p_dense_blocks_2_layers_4_0_bias, b_dense_blocks_2_layers_4_0_running_mean, b_dense_blocks_2_layers_4_0_running_var, True, 0.1, 1e-05, True)
    relu__25 = torch.ops.aten.relu_.default(batch_norm_25)
    conv2d_25 = torch.ops.aten.conv2d.default(relu__25, p_dense_blocks_2_layers_4_2_weight, None, [1, 1], [1, 1])
    dropout_22 = torch.ops.aten.dropout.default(conv2d_25, 0.0, True)
    cat_22 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22], 1)
    add__26 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_5_0_num_batches_tracked, 1)
    batch_norm_26 = torch.ops.aten.batch_norm.default(cat_22, p_dense_blocks_2_layers_5_0_weight, p_dense_blocks_2_layers_5_0_bias, b_dense_blocks_2_layers_5_0_running_mean, b_dense_blocks_2_layers_5_0_running_var, True, 0.1, 1e-05, True)
    relu__26 = torch.ops.aten.relu_.default(batch_norm_26)
    conv2d_26 = torch.ops.aten.conv2d.default(relu__26, p_dense_blocks_2_layers_5_2_weight, None, [1, 1], [1, 1])
    dropout_23 = torch.ops.aten.dropout.default(conv2d_26, 0.0, True)
    cat_23 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23], 1)
    add__27 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_6_0_num_batches_tracked, 1)
    batch_norm_27 = torch.ops.aten.batch_norm.default(cat_23, p_dense_blocks_2_layers_6_0_weight, p_dense_blocks_2_layers_6_0_bias, b_dense_blocks_2_layers_6_0_running_mean, b_dense_blocks_2_layers_6_0_running_var, True, 0.1, 1e-05, True)
    relu__27 = torch.ops.aten.relu_.default(batch_norm_27)
    conv2d_27 = torch.ops.aten.conv2d.default(relu__27, p_dense_blocks_2_layers_6_2_weight, None, [1, 1], [1, 1])
    dropout_24 = torch.ops.aten.dropout.default(conv2d_27, 0.0, True)
    cat_24 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24], 1)
    add__28 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_7_0_num_batches_tracked, 1)
    batch_norm_28 = torch.ops.aten.batch_norm.default(cat_24, p_dense_blocks_2_layers_7_0_weight, p_dense_blocks_2_layers_7_0_bias, b_dense_blocks_2_layers_7_0_running_mean, b_dense_blocks_2_layers_7_0_running_var, True, 0.1, 1e-05, True)
    relu__28 = torch.ops.aten.relu_.default(batch_norm_28)
    conv2d_28 = torch.ops.aten.conv2d.default(relu__28, p_dense_blocks_2_layers_7_2_weight, None, [1, 1], [1, 1])
    dropout_25 = torch.ops.aten.dropout.default(conv2d_28, 0.0, True)
    cat_25 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25], 1)
    add__29 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_8_0_num_batches_tracked, 1)
    batch_norm_29 = torch.ops.aten.batch_norm.default(cat_25, p_dense_blocks_2_layers_8_0_weight, p_dense_blocks_2_layers_8_0_bias, b_dense_blocks_2_layers_8_0_running_mean, b_dense_blocks_2_layers_8_0_running_var, True, 0.1, 1e-05, True)
    relu__29 = torch.ops.aten.relu_.default(batch_norm_29)
    conv2d_29 = torch.ops.aten.conv2d.default(relu__29, p_dense_blocks_2_layers_8_2_weight, None, [1, 1], [1, 1])
    dropout_26 = torch.ops.aten.dropout.default(conv2d_29, 0.0, True)
    cat_26 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26], 1)
    add__30 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_9_0_num_batches_tracked, 1)
    batch_norm_30 = torch.ops.aten.batch_norm.default(cat_26, p_dense_blocks_2_layers_9_0_weight, p_dense_blocks_2_layers_9_0_bias, b_dense_blocks_2_layers_9_0_running_mean, b_dense_blocks_2_layers_9_0_running_var, True, 0.1, 1e-05, True)
    relu__30 = torch.ops.aten.relu_.default(batch_norm_30)
    conv2d_30 = torch.ops.aten.conv2d.default(relu__30, p_dense_blocks_2_layers_9_2_weight, None, [1, 1], [1, 1])
    dropout_27 = torch.ops.aten.dropout.default(conv2d_30, 0.0, True)
    cat_27 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27], 1)
    add__31 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_10_0_num_batches_tracked, 1)
    batch_norm_31 = torch.ops.aten.batch_norm.default(cat_27, p_dense_blocks_2_layers_10_0_weight, p_dense_blocks_2_layers_10_0_bias, b_dense_blocks_2_layers_10_0_running_mean, b_dense_blocks_2_layers_10_0_running_var, True, 0.1, 1e-05, True)
    relu__31 = torch.ops.aten.relu_.default(batch_norm_31)
    conv2d_31 = torch.ops.aten.conv2d.default(relu__31, p_dense_blocks_2_layers_10_2_weight, None, [1, 1], [1, 1])
    dropout_28 = torch.ops.aten.dropout.default(conv2d_31, 0.0, True)
    cat_28 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28], 1)
    add__32 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_11_0_num_batches_tracked, 1)
    batch_norm_32 = torch.ops.aten.batch_norm.default(cat_28, p_dense_blocks_2_layers_11_0_weight, p_dense_blocks_2_layers_11_0_bias, b_dense_blocks_2_layers_11_0_running_mean, b_dense_blocks_2_layers_11_0_running_var, True, 0.1, 1e-05, True)
    relu__32 = torch.ops.aten.relu_.default(batch_norm_32)
    conv2d_32 = torch.ops.aten.conv2d.default(relu__32, p_dense_blocks_2_layers_11_2_weight, None, [1, 1], [1, 1])
    dropout_29 = torch.ops.aten.dropout.default(conv2d_32, 0.0, True)
    cat_29 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29], 1)
    add__33 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_12_0_num_batches_tracked, 1)
    batch_norm_33 = torch.ops.aten.batch_norm.default(cat_29, p_dense_blocks_2_layers_12_0_weight, p_dense_blocks_2_layers_12_0_bias, b_dense_blocks_2_layers_12_0_running_mean, b_dense_blocks_2_layers_12_0_running_var, True, 0.1, 1e-05, True)
    relu__33 = torch.ops.aten.relu_.default(batch_norm_33)
    conv2d_33 = torch.ops.aten.conv2d.default(relu__33, p_dense_blocks_2_layers_12_2_weight, None, [1, 1], [1, 1])
    dropout_30 = torch.ops.aten.dropout.default(conv2d_33, 0.0, True)
    cat_30 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30], 1)
    add__34 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_13_0_num_batches_tracked, 1)
    batch_norm_34 = torch.ops.aten.batch_norm.default(cat_30, p_dense_blocks_2_layers_13_0_weight, p_dense_blocks_2_layers_13_0_bias, b_dense_blocks_2_layers_13_0_running_mean, b_dense_blocks_2_layers_13_0_running_var, True, 0.1, 1e-05, True)
    relu__34 = torch.ops.aten.relu_.default(batch_norm_34)
    conv2d_34 = torch.ops.aten.conv2d.default(relu__34, p_dense_blocks_2_layers_13_2_weight, None, [1, 1], [1, 1])
    dropout_31 = torch.ops.aten.dropout.default(conv2d_34, 0.0, True)
    cat_31 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31], 1)
    add__35 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_14_0_num_batches_tracked, 1)
    batch_norm_35 = torch.ops.aten.batch_norm.default(cat_31, p_dense_blocks_2_layers_14_0_weight, p_dense_blocks_2_layers_14_0_bias, b_dense_blocks_2_layers_14_0_running_mean, b_dense_blocks_2_layers_14_0_running_var, True, 0.1, 1e-05, True)
    relu__35 = torch.ops.aten.relu_.default(batch_norm_35)
    conv2d_35 = torch.ops.aten.conv2d.default(relu__35, p_dense_blocks_2_layers_14_2_weight, None, [1, 1], [1, 1])
    dropout_32 = torch.ops.aten.dropout.default(conv2d_35, 0.0, True)
    cat_32 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32], 1)
    add__36 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_15_0_num_batches_tracked, 1)
    batch_norm_36 = torch.ops.aten.batch_norm.default(cat_32, p_dense_blocks_2_layers_15_0_weight, p_dense_blocks_2_layers_15_0_bias, b_dense_blocks_2_layers_15_0_running_mean, b_dense_blocks_2_layers_15_0_running_var, True, 0.1, 1e-05, True)
    relu__36 = torch.ops.aten.relu_.default(batch_norm_36)
    conv2d_36 = torch.ops.aten.conv2d.default(relu__36, p_dense_blocks_2_layers_15_2_weight, None, [1, 1], [1, 1])
    dropout_33 = torch.ops.aten.dropout.default(conv2d_36, 0.0, True)
    cat_33 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33], 1)
    add__37 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_16_0_num_batches_tracked, 1)
    batch_norm_37 = torch.ops.aten.batch_norm.default(cat_33, p_dense_blocks_2_layers_16_0_weight, p_dense_blocks_2_layers_16_0_bias, b_dense_blocks_2_layers_16_0_running_mean, b_dense_blocks_2_layers_16_0_running_var, True, 0.1, 1e-05, True)
    relu__37 = torch.ops.aten.relu_.default(batch_norm_37)
    conv2d_37 = torch.ops.aten.conv2d.default(relu__37, p_dense_blocks_2_layers_16_2_weight, None, [1, 1], [1, 1])
    dropout_34 = torch.ops.aten.dropout.default(conv2d_37, 0.0, True)
    cat_34 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34], 1)
    add__38 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_17_0_num_batches_tracked, 1)
    batch_norm_38 = torch.ops.aten.batch_norm.default(cat_34, p_dense_blocks_2_layers_17_0_weight, p_dense_blocks_2_layers_17_0_bias, b_dense_blocks_2_layers_17_0_running_mean, b_dense_blocks_2_layers_17_0_running_var, True, 0.1, 1e-05, True)
    relu__38 = torch.ops.aten.relu_.default(batch_norm_38)
    conv2d_38 = torch.ops.aten.conv2d.default(relu__38, p_dense_blocks_2_layers_17_2_weight, None, [1, 1], [1, 1])
    dropout_35 = torch.ops.aten.dropout.default(conv2d_38, 0.0, True)
    cat_35 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35], 1)
    add__39 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_18_0_num_batches_tracked, 1)
    batch_norm_39 = torch.ops.aten.batch_norm.default(cat_35, p_dense_blocks_2_layers_18_0_weight, p_dense_blocks_2_layers_18_0_bias, b_dense_blocks_2_layers_18_0_running_mean, b_dense_blocks_2_layers_18_0_running_var, True, 0.1, 1e-05, True)
    relu__39 = torch.ops.aten.relu_.default(batch_norm_39)
    conv2d_39 = torch.ops.aten.conv2d.default(relu__39, p_dense_blocks_2_layers_18_2_weight, None, [1, 1], [1, 1])
    dropout_36 = torch.ops.aten.dropout.default(conv2d_39, 0.0, True)
    cat_36 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36], 1)
    add__40 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_19_0_num_batches_tracked, 1)
    batch_norm_40 = torch.ops.aten.batch_norm.default(cat_36, p_dense_blocks_2_layers_19_0_weight, p_dense_blocks_2_layers_19_0_bias, b_dense_blocks_2_layers_19_0_running_mean, b_dense_blocks_2_layers_19_0_running_var, True, 0.1, 1e-05, True)
    relu__40 = torch.ops.aten.relu_.default(batch_norm_40)
    conv2d_40 = torch.ops.aten.conv2d.default(relu__40, p_dense_blocks_2_layers_19_2_weight, None, [1, 1], [1, 1])
    dropout_37 = torch.ops.aten.dropout.default(conv2d_40, 0.0, True)
    cat_37 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37], 1)
    add__41 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_20_0_num_batches_tracked, 1)
    batch_norm_41 = torch.ops.aten.batch_norm.default(cat_37, p_dense_blocks_2_layers_20_0_weight, p_dense_blocks_2_layers_20_0_bias, b_dense_blocks_2_layers_20_0_running_mean, b_dense_blocks_2_layers_20_0_running_var, True, 0.1, 1e-05, True)
    relu__41 = torch.ops.aten.relu_.default(batch_norm_41)
    conv2d_41 = torch.ops.aten.conv2d.default(relu__41, p_dense_blocks_2_layers_20_2_weight, None, [1, 1], [1, 1])
    dropout_38 = torch.ops.aten.dropout.default(conv2d_41, 0.0, True)
    cat_38 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38], 1)
    add__42 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_21_0_num_batches_tracked, 1)
    batch_norm_42 = torch.ops.aten.batch_norm.default(cat_38, p_dense_blocks_2_layers_21_0_weight, p_dense_blocks_2_layers_21_0_bias, b_dense_blocks_2_layers_21_0_running_mean, b_dense_blocks_2_layers_21_0_running_var, True, 0.1, 1e-05, True)
    relu__42 = torch.ops.aten.relu_.default(batch_norm_42)
    conv2d_42 = torch.ops.aten.conv2d.default(relu__42, p_dense_blocks_2_layers_21_2_weight, None, [1, 1], [1, 1])
    dropout_39 = torch.ops.aten.dropout.default(conv2d_42, 0.0, True)
    cat_39 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39], 1)
    add__43 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_22_0_num_batches_tracked, 1)
    batch_norm_43 = torch.ops.aten.batch_norm.default(cat_39, p_dense_blocks_2_layers_22_0_weight, p_dense_blocks_2_layers_22_0_bias, b_dense_blocks_2_layers_22_0_running_mean, b_dense_blocks_2_layers_22_0_running_var, True, 0.1, 1e-05, True)
    relu__43 = torch.ops.aten.relu_.default(batch_norm_43)
    conv2d_43 = torch.ops.aten.conv2d.default(relu__43, p_dense_blocks_2_layers_22_2_weight, None, [1, 1], [1, 1])
    dropout_40 = torch.ops.aten.dropout.default(conv2d_43, 0.0, True)
    cat_40 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40], 1)
    add__44 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_23_0_num_batches_tracked, 1)
    batch_norm_44 = torch.ops.aten.batch_norm.default(cat_40, p_dense_blocks_2_layers_23_0_weight, p_dense_blocks_2_layers_23_0_bias, b_dense_blocks_2_layers_23_0_running_mean, b_dense_blocks_2_layers_23_0_running_var, True, 0.1, 1e-05, True)
    relu__44 = torch.ops.aten.relu_.default(batch_norm_44)
    conv2d_44 = torch.ops.aten.conv2d.default(relu__44, p_dense_blocks_2_layers_23_2_weight, None, [1, 1], [1, 1])
    dropout_41 = torch.ops.aten.dropout.default(conv2d_44, 0.0, True)
    cat_41 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41], 1)
    add__45 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_24_0_num_batches_tracked, 1)
    batch_norm_45 = torch.ops.aten.batch_norm.default(cat_41, p_dense_blocks_2_layers_24_0_weight, p_dense_blocks_2_layers_24_0_bias, b_dense_blocks_2_layers_24_0_running_mean, b_dense_blocks_2_layers_24_0_running_var, True, 0.1, 1e-05, True)
    relu__45 = torch.ops.aten.relu_.default(batch_norm_45)
    conv2d_45 = torch.ops.aten.conv2d.default(relu__45, p_dense_blocks_2_layers_24_2_weight, None, [1, 1], [1, 1])
    dropout_42 = torch.ops.aten.dropout.default(conv2d_45, 0.0, True)
    cat_42 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42], 1)
    add__46 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_25_0_num_batches_tracked, 1)
    batch_norm_46 = torch.ops.aten.batch_norm.default(cat_42, p_dense_blocks_2_layers_25_0_weight, p_dense_blocks_2_layers_25_0_bias, b_dense_blocks_2_layers_25_0_running_mean, b_dense_blocks_2_layers_25_0_running_var, True, 0.1, 1e-05, True)
    relu__46 = torch.ops.aten.relu_.default(batch_norm_46)
    conv2d_46 = torch.ops.aten.conv2d.default(relu__46, p_dense_blocks_2_layers_25_2_weight, None, [1, 1], [1, 1])
    dropout_43 = torch.ops.aten.dropout.default(conv2d_46, 0.0, True)
    cat_43 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43], 1)
    add__47 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_26_0_num_batches_tracked, 1)
    batch_norm_47 = torch.ops.aten.batch_norm.default(cat_43, p_dense_blocks_2_layers_26_0_weight, p_dense_blocks_2_layers_26_0_bias, b_dense_blocks_2_layers_26_0_running_mean, b_dense_blocks_2_layers_26_0_running_var, True, 0.1, 1e-05, True)
    relu__47 = torch.ops.aten.relu_.default(batch_norm_47)
    conv2d_47 = torch.ops.aten.conv2d.default(relu__47, p_dense_blocks_2_layers_26_2_weight, None, [1, 1], [1, 1])
    dropout_44 = torch.ops.aten.dropout.default(conv2d_47, 0.0, True)
    cat_44 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44], 1)
    add__48 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_27_0_num_batches_tracked, 1)
    batch_norm_48 = torch.ops.aten.batch_norm.default(cat_44, p_dense_blocks_2_layers_27_0_weight, p_dense_blocks_2_layers_27_0_bias, b_dense_blocks_2_layers_27_0_running_mean, b_dense_blocks_2_layers_27_0_running_var, True, 0.1, 1e-05, True)
    relu__48 = torch.ops.aten.relu_.default(batch_norm_48)
    conv2d_48 = torch.ops.aten.conv2d.default(relu__48, p_dense_blocks_2_layers_27_2_weight, None, [1, 1], [1, 1])
    dropout_45 = torch.ops.aten.dropout.default(conv2d_48, 0.0, True)
    cat_45 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45], 1)
    add__49 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_28_0_num_batches_tracked, 1)
    batch_norm_49 = torch.ops.aten.batch_norm.default(cat_45, p_dense_blocks_2_layers_28_0_weight, p_dense_blocks_2_layers_28_0_bias, b_dense_blocks_2_layers_28_0_running_mean, b_dense_blocks_2_layers_28_0_running_var, True, 0.1, 1e-05, True)
    relu__49 = torch.ops.aten.relu_.default(batch_norm_49)
    conv2d_49 = torch.ops.aten.conv2d.default(relu__49, p_dense_blocks_2_layers_28_2_weight, None, [1, 1], [1, 1])
    dropout_46 = torch.ops.aten.dropout.default(conv2d_49, 0.0, True)
    cat_46 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46], 1)
    add__50 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_29_0_num_batches_tracked, 1)
    batch_norm_50 = torch.ops.aten.batch_norm.default(cat_46, p_dense_blocks_2_layers_29_0_weight, p_dense_blocks_2_layers_29_0_bias, b_dense_blocks_2_layers_29_0_running_mean, b_dense_blocks_2_layers_29_0_running_var, True, 0.1, 1e-05, True)
    relu__50 = torch.ops.aten.relu_.default(batch_norm_50)
    conv2d_50 = torch.ops.aten.conv2d.default(relu__50, p_dense_blocks_2_layers_29_2_weight, None, [1, 1], [1, 1])
    dropout_47 = torch.ops.aten.dropout.default(conv2d_50, 0.0, True)
    cat_47 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47], 1)
    add__51 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_30_0_num_batches_tracked, 1)
    batch_norm_51 = torch.ops.aten.batch_norm.default(cat_47, p_dense_blocks_2_layers_30_0_weight, p_dense_blocks_2_layers_30_0_bias, b_dense_blocks_2_layers_30_0_running_mean, b_dense_blocks_2_layers_30_0_running_var, True, 0.1, 1e-05, True)
    relu__51 = torch.ops.aten.relu_.default(batch_norm_51)
    conv2d_51 = torch.ops.aten.conv2d.default(relu__51, p_dense_blocks_2_layers_30_2_weight, None, [1, 1], [1, 1])
    dropout_48 = torch.ops.aten.dropout.default(conv2d_51, 0.0, True)
    cat_48 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48], 1)
    add__52 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_31_0_num_batches_tracked, 1)
    batch_norm_52 = torch.ops.aten.batch_norm.default(cat_48, p_dense_blocks_2_layers_31_0_weight, p_dense_blocks_2_layers_31_0_bias, b_dense_blocks_2_layers_31_0_running_mean, b_dense_blocks_2_layers_31_0_running_var, True, 0.1, 1e-05, True)
    relu__52 = torch.ops.aten.relu_.default(batch_norm_52)
    conv2d_52 = torch.ops.aten.conv2d.default(relu__52, p_dense_blocks_2_layers_31_2_weight, None, [1, 1], [1, 1])
    dropout_49 = torch.ops.aten.dropout.default(conv2d_52, 0.0, True)
    cat_49 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49], 1)
    add__53 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_32_0_num_batches_tracked, 1)
    batch_norm_53 = torch.ops.aten.batch_norm.default(cat_49, p_dense_blocks_2_layers_32_0_weight, p_dense_blocks_2_layers_32_0_bias, b_dense_blocks_2_layers_32_0_running_mean, b_dense_blocks_2_layers_32_0_running_var, True, 0.1, 1e-05, True)
    relu__53 = torch.ops.aten.relu_.default(batch_norm_53)
    conv2d_53 = torch.ops.aten.conv2d.default(relu__53, p_dense_blocks_2_layers_32_2_weight, None, [1, 1], [1, 1])
    dropout_50 = torch.ops.aten.dropout.default(conv2d_53, 0.0, True)
    cat_50 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50], 1)
    add__54 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_33_0_num_batches_tracked, 1)
    batch_norm_54 = torch.ops.aten.batch_norm.default(cat_50, p_dense_blocks_2_layers_33_0_weight, p_dense_blocks_2_layers_33_0_bias, b_dense_blocks_2_layers_33_0_running_mean, b_dense_blocks_2_layers_33_0_running_var, True, 0.1, 1e-05, True)
    relu__54 = torch.ops.aten.relu_.default(batch_norm_54)
    conv2d_54 = torch.ops.aten.conv2d.default(relu__54, p_dense_blocks_2_layers_33_2_weight, None, [1, 1], [1, 1])
    dropout_51 = torch.ops.aten.dropout.default(conv2d_54, 0.0, True)
    cat_51 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51], 1)
    add__55 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_34_0_num_batches_tracked, 1)
    batch_norm_55 = torch.ops.aten.batch_norm.default(cat_51, p_dense_blocks_2_layers_34_0_weight, p_dense_blocks_2_layers_34_0_bias, b_dense_blocks_2_layers_34_0_running_mean, b_dense_blocks_2_layers_34_0_running_var, True, 0.1, 1e-05, True)
    relu__55 = torch.ops.aten.relu_.default(batch_norm_55)
    conv2d_55 = torch.ops.aten.conv2d.default(relu__55, p_dense_blocks_2_layers_34_2_weight, None, [1, 1], [1, 1])
    dropout_52 = torch.ops.aten.dropout.default(conv2d_55, 0.0, True)
    cat_52 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52], 1)
    add__56 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_35_0_num_batches_tracked, 1)
    batch_norm_56 = torch.ops.aten.batch_norm.default(cat_52, p_dense_blocks_2_layers_35_0_weight, p_dense_blocks_2_layers_35_0_bias, b_dense_blocks_2_layers_35_0_running_mean, b_dense_blocks_2_layers_35_0_running_var, True, 0.1, 1e-05, True)
    relu__56 = torch.ops.aten.relu_.default(batch_norm_56)
    conv2d_56 = torch.ops.aten.conv2d.default(relu__56, p_dense_blocks_2_layers_35_2_weight, None, [1, 1], [1, 1])
    dropout_53 = torch.ops.aten.dropout.default(conv2d_56, 0.0, True)
    cat_53 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53], 1)
    add__57 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_36_0_num_batches_tracked, 1)
    batch_norm_57 = torch.ops.aten.batch_norm.default(cat_53, p_dense_blocks_2_layers_36_0_weight, p_dense_blocks_2_layers_36_0_bias, b_dense_blocks_2_layers_36_0_running_mean, b_dense_blocks_2_layers_36_0_running_var, True, 0.1, 1e-05, True)
    relu__57 = torch.ops.aten.relu_.default(batch_norm_57)
    conv2d_57 = torch.ops.aten.conv2d.default(relu__57, p_dense_blocks_2_layers_36_2_weight, None, [1, 1], [1, 1])
    dropout_54 = torch.ops.aten.dropout.default(conv2d_57, 0.0, True)
    cat_54 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54], 1)
    add__58 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_37_0_num_batches_tracked, 1)
    batch_norm_58 = torch.ops.aten.batch_norm.default(cat_54, p_dense_blocks_2_layers_37_0_weight, p_dense_blocks_2_layers_37_0_bias, b_dense_blocks_2_layers_37_0_running_mean, b_dense_blocks_2_layers_37_0_running_var, True, 0.1, 1e-05, True)
    relu__58 = torch.ops.aten.relu_.default(batch_norm_58)
    conv2d_58 = torch.ops.aten.conv2d.default(relu__58, p_dense_blocks_2_layers_37_2_weight, None, [1, 1], [1, 1])
    dropout_55 = torch.ops.aten.dropout.default(conv2d_58, 0.0, True)
    cat_55 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54, dropout_55], 1)
    add__59 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_38_0_num_batches_tracked, 1)
    batch_norm_59 = torch.ops.aten.batch_norm.default(cat_55, p_dense_blocks_2_layers_38_0_weight, p_dense_blocks_2_layers_38_0_bias, b_dense_blocks_2_layers_38_0_running_mean, b_dense_blocks_2_layers_38_0_running_var, True, 0.1, 1e-05, True)
    relu__59 = torch.ops.aten.relu_.default(batch_norm_59)
    conv2d_59 = torch.ops.aten.conv2d.default(relu__59, p_dense_blocks_2_layers_38_2_weight, None, [1, 1], [1, 1])
    dropout_56 = torch.ops.aten.dropout.default(conv2d_59, 0.0, True)
    cat_56 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54, dropout_55, dropout_56], 1)
    add__60 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_39_0_num_batches_tracked, 1)
    batch_norm_60 = torch.ops.aten.batch_norm.default(cat_56, p_dense_blocks_2_layers_39_0_weight, p_dense_blocks_2_layers_39_0_bias, b_dense_blocks_2_layers_39_0_running_mean, b_dense_blocks_2_layers_39_0_running_var, True, 0.1, 1e-05, True)
    relu__60 = torch.ops.aten.relu_.default(batch_norm_60)
    conv2d_60 = torch.ops.aten.conv2d.default(relu__60, p_dense_blocks_2_layers_39_2_weight, None, [1, 1], [1, 1])
    dropout_57 = torch.ops.aten.dropout.default(conv2d_60, 0.0, True)
    cat_57 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54, dropout_55, dropout_56, dropout_57], 1)
    add__61 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_40_0_num_batches_tracked, 1)
    batch_norm_61 = torch.ops.aten.batch_norm.default(cat_57, p_dense_blocks_2_layers_40_0_weight, p_dense_blocks_2_layers_40_0_bias, b_dense_blocks_2_layers_40_0_running_mean, b_dense_blocks_2_layers_40_0_running_var, True, 0.1, 1e-05, True)
    relu__61 = torch.ops.aten.relu_.default(batch_norm_61)
    conv2d_61 = torch.ops.aten.conv2d.default(relu__61, p_dense_blocks_2_layers_40_2_weight, None, [1, 1], [1, 1])
    dropout_58 = torch.ops.aten.dropout.default(conv2d_61, 0.0, True)
    cat_58 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54, dropout_55, dropout_56, dropout_57, dropout_58], 1)
    add__62 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_41_0_num_batches_tracked, 1)
    batch_norm_62 = torch.ops.aten.batch_norm.default(cat_58, p_dense_blocks_2_layers_41_0_weight, p_dense_blocks_2_layers_41_0_bias, b_dense_blocks_2_layers_41_0_running_mean, b_dense_blocks_2_layers_41_0_running_var, True, 0.1, 1e-05, True)
    relu__62 = torch.ops.aten.relu_.default(batch_norm_62)
    conv2d_62 = torch.ops.aten.conv2d.default(relu__62, p_dense_blocks_2_layers_41_2_weight, None, [1, 1], [1, 1])
    dropout_59 = torch.ops.aten.dropout.default(conv2d_62, 0.0, True)
    cat_59 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54, dropout_55, dropout_56, dropout_57, dropout_58, dropout_59], 1)
    add__63 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_42_0_num_batches_tracked, 1)
    batch_norm_63 = torch.ops.aten.batch_norm.default(cat_59, p_dense_blocks_2_layers_42_0_weight, p_dense_blocks_2_layers_42_0_bias, b_dense_blocks_2_layers_42_0_running_mean, b_dense_blocks_2_layers_42_0_running_var, True, 0.1, 1e-05, True)
    relu__63 = torch.ops.aten.relu_.default(batch_norm_63)
    conv2d_63 = torch.ops.aten.conv2d.default(relu__63, p_dense_blocks_2_layers_42_2_weight, None, [1, 1], [1, 1])
    dropout_60 = torch.ops.aten.dropout.default(conv2d_63, 0.0, True)
    cat_60 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54, dropout_55, dropout_56, dropout_57, dropout_58, dropout_59, dropout_60], 1)
    add__64 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_43_0_num_batches_tracked, 1)
    batch_norm_64 = torch.ops.aten.batch_norm.default(cat_60, p_dense_blocks_2_layers_43_0_weight, p_dense_blocks_2_layers_43_0_bias, b_dense_blocks_2_layers_43_0_running_mean, b_dense_blocks_2_layers_43_0_running_var, True, 0.1, 1e-05, True)
    relu__64 = torch.ops.aten.relu_.default(batch_norm_64)
    conv2d_64 = torch.ops.aten.conv2d.default(relu__64, p_dense_blocks_2_layers_43_2_weight, None, [1, 1], [1, 1])
    dropout_61 = torch.ops.aten.dropout.default(conv2d_64, 0.0, True)
    cat_61 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54, dropout_55, dropout_56, dropout_57, dropout_58, dropout_59, dropout_60, dropout_61], 1)
    add__65 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_44_0_num_batches_tracked, 1)
    batch_norm_65 = torch.ops.aten.batch_norm.default(cat_61, p_dense_blocks_2_layers_44_0_weight, p_dense_blocks_2_layers_44_0_bias, b_dense_blocks_2_layers_44_0_running_mean, b_dense_blocks_2_layers_44_0_running_var, True, 0.1, 1e-05, True)
    relu__65 = torch.ops.aten.relu_.default(batch_norm_65)
    conv2d_65 = torch.ops.aten.conv2d.default(relu__65, p_dense_blocks_2_layers_44_2_weight, None, [1, 1], [1, 1])
    dropout_62 = torch.ops.aten.dropout.default(conv2d_65, 0.0, True)
    cat_62 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54, dropout_55, dropout_56, dropout_57, dropout_58, dropout_59, dropout_60, dropout_61, dropout_62], 1)
    add__66 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_45_0_num_batches_tracked, 1)
    batch_norm_66 = torch.ops.aten.batch_norm.default(cat_62, p_dense_blocks_2_layers_45_0_weight, p_dense_blocks_2_layers_45_0_bias, b_dense_blocks_2_layers_45_0_running_mean, b_dense_blocks_2_layers_45_0_running_var, True, 0.1, 1e-05, True)
    relu__66 = torch.ops.aten.relu_.default(batch_norm_66)
    conv2d_66 = torch.ops.aten.conv2d.default(relu__66, p_dense_blocks_2_layers_45_2_weight, None, [1, 1], [1, 1])
    dropout_63 = torch.ops.aten.dropout.default(conv2d_66, 0.0, True)
    cat_63 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54, dropout_55, dropout_56, dropout_57, dropout_58, dropout_59, dropout_60, dropout_61, dropout_62, dropout_63], 1)
    add__67 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_46_0_num_batches_tracked, 1)
    batch_norm_67 = torch.ops.aten.batch_norm.default(cat_63, p_dense_blocks_2_layers_46_0_weight, p_dense_blocks_2_layers_46_0_bias, b_dense_blocks_2_layers_46_0_running_mean, b_dense_blocks_2_layers_46_0_running_var, True, 0.1, 1e-05, True)
    relu__67 = torch.ops.aten.relu_.default(batch_norm_67)
    conv2d_67 = torch.ops.aten.conv2d.default(relu__67, p_dense_blocks_2_layers_46_2_weight, None, [1, 1], [1, 1])
    dropout_64 = torch.ops.aten.dropout.default(conv2d_67, 0.0, True)
    cat_64 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54, dropout_55, dropout_56, dropout_57, dropout_58, dropout_59, dropout_60, dropout_61, dropout_62, dropout_63, dropout_64], 1)
    add__68 = torch.ops.aten.add_.Tensor(b_dense_blocks_2_layers_47_0_num_batches_tracked, 1)
    batch_norm_68 = torch.ops.aten.batch_norm.default(cat_64, p_dense_blocks_2_layers_47_0_weight, p_dense_blocks_2_layers_47_0_bias, b_dense_blocks_2_layers_47_0_running_mean, b_dense_blocks_2_layers_47_0_running_var, True, 0.1, 1e-05, True)
    relu__68 = torch.ops.aten.relu_.default(batch_norm_68)
    conv2d_68 = torch.ops.aten.conv2d.default(relu__68, p_dense_blocks_2_layers_47_2_weight, None, [1, 1], [1, 1])
    dropout_65 = torch.ops.aten.dropout.default(conv2d_68, 0.0, True)
    cat_65 = torch.ops.aten.cat.default([avg_pool2d_1, dropout_18, dropout_19, dropout_20, dropout_21, dropout_22, dropout_23, dropout_24, dropout_25, dropout_26, dropout_27, dropout_28, dropout_29, dropout_30, dropout_31, dropout_32, dropout_33, dropout_34, dropout_35, dropout_36, dropout_37, dropout_38, dropout_39, dropout_40, dropout_41, dropout_42, dropout_43, dropout_44, dropout_45, dropout_46, dropout_47, dropout_48, dropout_49, dropout_50, dropout_51, dropout_52, dropout_53, dropout_54, dropout_55, dropout_56, dropout_57, dropout_58, dropout_59, dropout_60, dropout_61, dropout_62, dropout_63, dropout_64, dropout_65], 1)
    add__69 = torch.ops.aten.add_.Tensor(b_transition_layers_2_transition_0_num_batches_tracked, 1)
    batch_norm_69 = torch.ops.aten.batch_norm.default(cat_65, p_transition_layers_2_transition_0_weight, p_transition_layers_2_transition_0_bias, b_transition_layers_2_transition_0_running_mean, b_transition_layers_2_transition_0_running_var, True, 0.1, 1e-05, True)
    relu__69 = torch.ops.aten.relu_.default(batch_norm_69)
    conv2d_69 = torch.ops.aten.conv2d.default(relu__69, p_transition_layers_2_transition_2_weight)
    avg_pool2d_2 = torch.ops.aten.avg_pool2d.default(conv2d_69, [2, 2], [2, 2])
    add__70 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_0_0_num_batches_tracked, 1)
    batch_norm_70 = torch.ops.aten.batch_norm.default(avg_pool2d_2, p_dense_blocks_3_layers_0_0_weight, p_dense_blocks_3_layers_0_0_bias, b_dense_blocks_3_layers_0_0_running_mean, b_dense_blocks_3_layers_0_0_running_var, True, 0.1, 1e-05, True)
    relu__70 = torch.ops.aten.relu_.default(batch_norm_70)
    conv2d_70 = torch.ops.aten.conv2d.default(relu__70, p_dense_blocks_3_layers_0_2_weight, None, [1, 1], [1, 1])
    dropout_66 = torch.ops.aten.dropout.default(conv2d_70, 0.0, True)
    cat_66 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66], 1)
    add__71 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_1_0_num_batches_tracked, 1)
    batch_norm_71 = torch.ops.aten.batch_norm.default(cat_66, p_dense_blocks_3_layers_1_0_weight, p_dense_blocks_3_layers_1_0_bias, b_dense_blocks_3_layers_1_0_running_mean, b_dense_blocks_3_layers_1_0_running_var, True, 0.1, 1e-05, True)
    relu__71 = torch.ops.aten.relu_.default(batch_norm_71)
    conv2d_71 = torch.ops.aten.conv2d.default(relu__71, p_dense_blocks_3_layers_1_2_weight, None, [1, 1], [1, 1])
    dropout_67 = torch.ops.aten.dropout.default(conv2d_71, 0.0, True)
    cat_67 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67], 1)
    add__72 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_2_0_num_batches_tracked, 1)
    batch_norm_72 = torch.ops.aten.batch_norm.default(cat_67, p_dense_blocks_3_layers_2_0_weight, p_dense_blocks_3_layers_2_0_bias, b_dense_blocks_3_layers_2_0_running_mean, b_dense_blocks_3_layers_2_0_running_var, True, 0.1, 1e-05, True)
    relu__72 = torch.ops.aten.relu_.default(batch_norm_72)
    conv2d_72 = torch.ops.aten.conv2d.default(relu__72, p_dense_blocks_3_layers_2_2_weight, None, [1, 1], [1, 1])
    dropout_68 = torch.ops.aten.dropout.default(conv2d_72, 0.0, True)
    cat_68 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68], 1)
    add__73 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_3_0_num_batches_tracked, 1)
    batch_norm_73 = torch.ops.aten.batch_norm.default(cat_68, p_dense_blocks_3_layers_3_0_weight, p_dense_blocks_3_layers_3_0_bias, b_dense_blocks_3_layers_3_0_running_mean, b_dense_blocks_3_layers_3_0_running_var, True, 0.1, 1e-05, True)
    relu__73 = torch.ops.aten.relu_.default(batch_norm_73)
    conv2d_73 = torch.ops.aten.conv2d.default(relu__73, p_dense_blocks_3_layers_3_2_weight, None, [1, 1], [1, 1])
    dropout_69 = torch.ops.aten.dropout.default(conv2d_73, 0.0, True)
    cat_69 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69], 1)
    add__74 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_4_0_num_batches_tracked, 1)
    batch_norm_74 = torch.ops.aten.batch_norm.default(cat_69, p_dense_blocks_3_layers_4_0_weight, p_dense_blocks_3_layers_4_0_bias, b_dense_blocks_3_layers_4_0_running_mean, b_dense_blocks_3_layers_4_0_running_var, True, 0.1, 1e-05, True)
    relu__74 = torch.ops.aten.relu_.default(batch_norm_74)
    conv2d_74 = torch.ops.aten.conv2d.default(relu__74, p_dense_blocks_3_layers_4_2_weight, None, [1, 1], [1, 1])
    dropout_70 = torch.ops.aten.dropout.default(conv2d_74, 0.0, True)
    cat_70 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70], 1)
    add__75 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_5_0_num_batches_tracked, 1)
    batch_norm_75 = torch.ops.aten.batch_norm.default(cat_70, p_dense_blocks_3_layers_5_0_weight, p_dense_blocks_3_layers_5_0_bias, b_dense_blocks_3_layers_5_0_running_mean, b_dense_blocks_3_layers_5_0_running_var, True, 0.1, 1e-05, True)
    relu__75 = torch.ops.aten.relu_.default(batch_norm_75)
    conv2d_75 = torch.ops.aten.conv2d.default(relu__75, p_dense_blocks_3_layers_5_2_weight, None, [1, 1], [1, 1])
    dropout_71 = torch.ops.aten.dropout.default(conv2d_75, 0.0, True)
    cat_71 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71], 1)
    add__76 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_6_0_num_batches_tracked, 1)
    batch_norm_76 = torch.ops.aten.batch_norm.default(cat_71, p_dense_blocks_3_layers_6_0_weight, p_dense_blocks_3_layers_6_0_bias, b_dense_blocks_3_layers_6_0_running_mean, b_dense_blocks_3_layers_6_0_running_var, True, 0.1, 1e-05, True)
    relu__76 = torch.ops.aten.relu_.default(batch_norm_76)
    conv2d_76 = torch.ops.aten.conv2d.default(relu__76, p_dense_blocks_3_layers_6_2_weight, None, [1, 1], [1, 1])
    dropout_72 = torch.ops.aten.dropout.default(conv2d_76, 0.0, True)
    cat_72 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72], 1)
    add__77 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_7_0_num_batches_tracked, 1)
    batch_norm_77 = torch.ops.aten.batch_norm.default(cat_72, p_dense_blocks_3_layers_7_0_weight, p_dense_blocks_3_layers_7_0_bias, b_dense_blocks_3_layers_7_0_running_mean, b_dense_blocks_3_layers_7_0_running_var, True, 0.1, 1e-05, True)
    relu__77 = torch.ops.aten.relu_.default(batch_norm_77)
    conv2d_77 = torch.ops.aten.conv2d.default(relu__77, p_dense_blocks_3_layers_7_2_weight, None, [1, 1], [1, 1])
    dropout_73 = torch.ops.aten.dropout.default(conv2d_77, 0.0, True)
    cat_73 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73], 1)
    add__78 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_8_0_num_batches_tracked, 1)
    batch_norm_78 = torch.ops.aten.batch_norm.default(cat_73, p_dense_blocks_3_layers_8_0_weight, p_dense_blocks_3_layers_8_0_bias, b_dense_blocks_3_layers_8_0_running_mean, b_dense_blocks_3_layers_8_0_running_var, True, 0.1, 1e-05, True)
    relu__78 = torch.ops.aten.relu_.default(batch_norm_78)
    conv2d_78 = torch.ops.aten.conv2d.default(relu__78, p_dense_blocks_3_layers_8_2_weight, None, [1, 1], [1, 1])
    dropout_74 = torch.ops.aten.dropout.default(conv2d_78, 0.0, True)
    cat_74 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74], 1)
    add__79 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_9_0_num_batches_tracked, 1)
    batch_norm_79 = torch.ops.aten.batch_norm.default(cat_74, p_dense_blocks_3_layers_9_0_weight, p_dense_blocks_3_layers_9_0_bias, b_dense_blocks_3_layers_9_0_running_mean, b_dense_blocks_3_layers_9_0_running_var, True, 0.1, 1e-05, True)
    relu__79 = torch.ops.aten.relu_.default(batch_norm_79)
    conv2d_79 = torch.ops.aten.conv2d.default(relu__79, p_dense_blocks_3_layers_9_2_weight, None, [1, 1], [1, 1])
    dropout_75 = torch.ops.aten.dropout.default(conv2d_79, 0.0, True)
    cat_75 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75], 1)
    add__80 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_10_0_num_batches_tracked, 1)
    batch_norm_80 = torch.ops.aten.batch_norm.default(cat_75, p_dense_blocks_3_layers_10_0_weight, p_dense_blocks_3_layers_10_0_bias, b_dense_blocks_3_layers_10_0_running_mean, b_dense_blocks_3_layers_10_0_running_var, True, 0.1, 1e-05, True)
    relu__80 = torch.ops.aten.relu_.default(batch_norm_80)
    conv2d_80 = torch.ops.aten.conv2d.default(relu__80, p_dense_blocks_3_layers_10_2_weight, None, [1, 1], [1, 1])
    dropout_76 = torch.ops.aten.dropout.default(conv2d_80, 0.0, True)
    cat_76 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76], 1)
    add__81 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_11_0_num_batches_tracked, 1)
    batch_norm_81 = torch.ops.aten.batch_norm.default(cat_76, p_dense_blocks_3_layers_11_0_weight, p_dense_blocks_3_layers_11_0_bias, b_dense_blocks_3_layers_11_0_running_mean, b_dense_blocks_3_layers_11_0_running_var, True, 0.1, 1e-05, True)
    relu__81 = torch.ops.aten.relu_.default(batch_norm_81)
    conv2d_81 = torch.ops.aten.conv2d.default(relu__81, p_dense_blocks_3_layers_11_2_weight, None, [1, 1], [1, 1])
    dropout_77 = torch.ops.aten.dropout.default(conv2d_81, 0.0, True)
    cat_77 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77], 1)
    add__82 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_12_0_num_batches_tracked, 1)
    batch_norm_82 = torch.ops.aten.batch_norm.default(cat_77, p_dense_blocks_3_layers_12_0_weight, p_dense_blocks_3_layers_12_0_bias, b_dense_blocks_3_layers_12_0_running_mean, b_dense_blocks_3_layers_12_0_running_var, True, 0.1, 1e-05, True)
    relu__82 = torch.ops.aten.relu_.default(batch_norm_82)
    conv2d_82 = torch.ops.aten.conv2d.default(relu__82, p_dense_blocks_3_layers_12_2_weight, None, [1, 1], [1, 1])
    dropout_78 = torch.ops.aten.dropout.default(conv2d_82, 0.0, True)
    cat_78 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78], 1)
    add__83 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_13_0_num_batches_tracked, 1)
    batch_norm_83 = torch.ops.aten.batch_norm.default(cat_78, p_dense_blocks_3_layers_13_0_weight, p_dense_blocks_3_layers_13_0_bias, b_dense_blocks_3_layers_13_0_running_mean, b_dense_blocks_3_layers_13_0_running_var, True, 0.1, 1e-05, True)
    relu__83 = torch.ops.aten.relu_.default(batch_norm_83)
    conv2d_83 = torch.ops.aten.conv2d.default(relu__83, p_dense_blocks_3_layers_13_2_weight, None, [1, 1], [1, 1])
    dropout_79 = torch.ops.aten.dropout.default(conv2d_83, 0.0, True)
    cat_79 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79], 1)
    add__84 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_14_0_num_batches_tracked, 1)
    batch_norm_84 = torch.ops.aten.batch_norm.default(cat_79, p_dense_blocks_3_layers_14_0_weight, p_dense_blocks_3_layers_14_0_bias, b_dense_blocks_3_layers_14_0_running_mean, b_dense_blocks_3_layers_14_0_running_var, True, 0.1, 1e-05, True)
    relu__84 = torch.ops.aten.relu_.default(batch_norm_84)
    conv2d_84 = torch.ops.aten.conv2d.default(relu__84, p_dense_blocks_3_layers_14_2_weight, None, [1, 1], [1, 1])
    dropout_80 = torch.ops.aten.dropout.default(conv2d_84, 0.0, True)
    cat_80 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80], 1)
    add__85 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_15_0_num_batches_tracked, 1)
    batch_norm_85 = torch.ops.aten.batch_norm.default(cat_80, p_dense_blocks_3_layers_15_0_weight, p_dense_blocks_3_layers_15_0_bias, b_dense_blocks_3_layers_15_0_running_mean, b_dense_blocks_3_layers_15_0_running_var, True, 0.1, 1e-05, True)
    relu__85 = torch.ops.aten.relu_.default(batch_norm_85)
    conv2d_85 = torch.ops.aten.conv2d.default(relu__85, p_dense_blocks_3_layers_15_2_weight, None, [1, 1], [1, 1])
    dropout_81 = torch.ops.aten.dropout.default(conv2d_85, 0.0, True)
    cat_81 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81], 1)
    add__86 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_16_0_num_batches_tracked, 1)
    batch_norm_86 = torch.ops.aten.batch_norm.default(cat_81, p_dense_blocks_3_layers_16_0_weight, p_dense_blocks_3_layers_16_0_bias, b_dense_blocks_3_layers_16_0_running_mean, b_dense_blocks_3_layers_16_0_running_var, True, 0.1, 1e-05, True)
    relu__86 = torch.ops.aten.relu_.default(batch_norm_86)
    conv2d_86 = torch.ops.aten.conv2d.default(relu__86, p_dense_blocks_3_layers_16_2_weight, None, [1, 1], [1, 1])
    dropout_82 = torch.ops.aten.dropout.default(conv2d_86, 0.0, True)
    cat_82 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82], 1)
    add__87 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_17_0_num_batches_tracked, 1)
    batch_norm_87 = torch.ops.aten.batch_norm.default(cat_82, p_dense_blocks_3_layers_17_0_weight, p_dense_blocks_3_layers_17_0_bias, b_dense_blocks_3_layers_17_0_running_mean, b_dense_blocks_3_layers_17_0_running_var, True, 0.1, 1e-05, True)
    relu__87 = torch.ops.aten.relu_.default(batch_norm_87)
    conv2d_87 = torch.ops.aten.conv2d.default(relu__87, p_dense_blocks_3_layers_17_2_weight, None, [1, 1], [1, 1])
    dropout_83 = torch.ops.aten.dropout.default(conv2d_87, 0.0, True)
    cat_83 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83], 1)
    add__88 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_18_0_num_batches_tracked, 1)
    batch_norm_88 = torch.ops.aten.batch_norm.default(cat_83, p_dense_blocks_3_layers_18_0_weight, p_dense_blocks_3_layers_18_0_bias, b_dense_blocks_3_layers_18_0_running_mean, b_dense_blocks_3_layers_18_0_running_var, True, 0.1, 1e-05, True)
    relu__88 = torch.ops.aten.relu_.default(batch_norm_88)
    conv2d_88 = torch.ops.aten.conv2d.default(relu__88, p_dense_blocks_3_layers_18_2_weight, None, [1, 1], [1, 1])
    dropout_84 = torch.ops.aten.dropout.default(conv2d_88, 0.0, True)
    cat_84 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84], 1)
    add__89 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_19_0_num_batches_tracked, 1)
    batch_norm_89 = torch.ops.aten.batch_norm.default(cat_84, p_dense_blocks_3_layers_19_0_weight, p_dense_blocks_3_layers_19_0_bias, b_dense_blocks_3_layers_19_0_running_mean, b_dense_blocks_3_layers_19_0_running_var, True, 0.1, 1e-05, True)
    relu__89 = torch.ops.aten.relu_.default(batch_norm_89)
    conv2d_89 = torch.ops.aten.conv2d.default(relu__89, p_dense_blocks_3_layers_19_2_weight, None, [1, 1], [1, 1])
    dropout_85 = torch.ops.aten.dropout.default(conv2d_89, 0.0, True)
    cat_85 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85], 1)
    add__90 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_20_0_num_batches_tracked, 1)
    batch_norm_90 = torch.ops.aten.batch_norm.default(cat_85, p_dense_blocks_3_layers_20_0_weight, p_dense_blocks_3_layers_20_0_bias, b_dense_blocks_3_layers_20_0_running_mean, b_dense_blocks_3_layers_20_0_running_var, True, 0.1, 1e-05, True)
    relu__90 = torch.ops.aten.relu_.default(batch_norm_90)
    conv2d_90 = torch.ops.aten.conv2d.default(relu__90, p_dense_blocks_3_layers_20_2_weight, None, [1, 1], [1, 1])
    dropout_86 = torch.ops.aten.dropout.default(conv2d_90, 0.0, True)
    cat_86 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86], 1)
    add__91 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_21_0_num_batches_tracked, 1)
    batch_norm_91 = torch.ops.aten.batch_norm.default(cat_86, p_dense_blocks_3_layers_21_0_weight, p_dense_blocks_3_layers_21_0_bias, b_dense_blocks_3_layers_21_0_running_mean, b_dense_blocks_3_layers_21_0_running_var, True, 0.1, 1e-05, True)
    relu__91 = torch.ops.aten.relu_.default(batch_norm_91)
    conv2d_91 = torch.ops.aten.conv2d.default(relu__91, p_dense_blocks_3_layers_21_2_weight, None, [1, 1], [1, 1])
    dropout_87 = torch.ops.aten.dropout.default(conv2d_91, 0.0, True)
    cat_87 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86, dropout_87], 1)
    add__92 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_22_0_num_batches_tracked, 1)
    batch_norm_92 = torch.ops.aten.batch_norm.default(cat_87, p_dense_blocks_3_layers_22_0_weight, p_dense_blocks_3_layers_22_0_bias, b_dense_blocks_3_layers_22_0_running_mean, b_dense_blocks_3_layers_22_0_running_var, True, 0.1, 1e-05, True)
    relu__92 = torch.ops.aten.relu_.default(batch_norm_92)
    conv2d_92 = torch.ops.aten.conv2d.default(relu__92, p_dense_blocks_3_layers_22_2_weight, None, [1, 1], [1, 1])
    dropout_88 = torch.ops.aten.dropout.default(conv2d_92, 0.0, True)
    cat_88 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86, dropout_87, dropout_88], 1)
    add__93 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_23_0_num_batches_tracked, 1)
    batch_norm_93 = torch.ops.aten.batch_norm.default(cat_88, p_dense_blocks_3_layers_23_0_weight, p_dense_blocks_3_layers_23_0_bias, b_dense_blocks_3_layers_23_0_running_mean, b_dense_blocks_3_layers_23_0_running_var, True, 0.1, 1e-05, True)
    relu__93 = torch.ops.aten.relu_.default(batch_norm_93)
    conv2d_93 = torch.ops.aten.conv2d.default(relu__93, p_dense_blocks_3_layers_23_2_weight, None, [1, 1], [1, 1])
    dropout_89 = torch.ops.aten.dropout.default(conv2d_93, 0.0, True)
    cat_89 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86, dropout_87, dropout_88, dropout_89], 1)
    add__94 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_24_0_num_batches_tracked, 1)
    batch_norm_94 = torch.ops.aten.batch_norm.default(cat_89, p_dense_blocks_3_layers_24_0_weight, p_dense_blocks_3_layers_24_0_bias, b_dense_blocks_3_layers_24_0_running_mean, b_dense_blocks_3_layers_24_0_running_var, True, 0.1, 1e-05, True)
    relu__94 = torch.ops.aten.relu_.default(batch_norm_94)
    conv2d_94 = torch.ops.aten.conv2d.default(relu__94, p_dense_blocks_3_layers_24_2_weight, None, [1, 1], [1, 1])
    dropout_90 = torch.ops.aten.dropout.default(conv2d_94, 0.0, True)
    cat_90 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86, dropout_87, dropout_88, dropout_89, dropout_90], 1)
    add__95 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_25_0_num_batches_tracked, 1)
    batch_norm_95 = torch.ops.aten.batch_norm.default(cat_90, p_dense_blocks_3_layers_25_0_weight, p_dense_blocks_3_layers_25_0_bias, b_dense_blocks_3_layers_25_0_running_mean, b_dense_blocks_3_layers_25_0_running_var, True, 0.1, 1e-05, True)
    relu__95 = torch.ops.aten.relu_.default(batch_norm_95)
    conv2d_95 = torch.ops.aten.conv2d.default(relu__95, p_dense_blocks_3_layers_25_2_weight, None, [1, 1], [1, 1])
    dropout_91 = torch.ops.aten.dropout.default(conv2d_95, 0.0, True)
    cat_91 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86, dropout_87, dropout_88, dropout_89, dropout_90, dropout_91], 1)
    add__96 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_26_0_num_batches_tracked, 1)
    batch_norm_96 = torch.ops.aten.batch_norm.default(cat_91, p_dense_blocks_3_layers_26_0_weight, p_dense_blocks_3_layers_26_0_bias, b_dense_blocks_3_layers_26_0_running_mean, b_dense_blocks_3_layers_26_0_running_var, True, 0.1, 1e-05, True)
    relu__96 = torch.ops.aten.relu_.default(batch_norm_96)
    conv2d_96 = torch.ops.aten.conv2d.default(relu__96, p_dense_blocks_3_layers_26_2_weight, None, [1, 1], [1, 1])
    dropout_92 = torch.ops.aten.dropout.default(conv2d_96, 0.0, True)
    cat_92 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86, dropout_87, dropout_88, dropout_89, dropout_90, dropout_91, dropout_92], 1)
    add__97 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_27_0_num_batches_tracked, 1)
    batch_norm_97 = torch.ops.aten.batch_norm.default(cat_92, p_dense_blocks_3_layers_27_0_weight, p_dense_blocks_3_layers_27_0_bias, b_dense_blocks_3_layers_27_0_running_mean, b_dense_blocks_3_layers_27_0_running_var, True, 0.1, 1e-05, True)
    relu__97 = torch.ops.aten.relu_.default(batch_norm_97)
    conv2d_97 = torch.ops.aten.conv2d.default(relu__97, p_dense_blocks_3_layers_27_2_weight, None, [1, 1], [1, 1])
    dropout_93 = torch.ops.aten.dropout.default(conv2d_97, 0.0, True)
    cat_93 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86, dropout_87, dropout_88, dropout_89, dropout_90, dropout_91, dropout_92, dropout_93], 1)
    add__98 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_28_0_num_batches_tracked, 1)
    batch_norm_98 = torch.ops.aten.batch_norm.default(cat_93, p_dense_blocks_3_layers_28_0_weight, p_dense_blocks_3_layers_28_0_bias, b_dense_blocks_3_layers_28_0_running_mean, b_dense_blocks_3_layers_28_0_running_var, True, 0.1, 1e-05, True)
    relu__98 = torch.ops.aten.relu_.default(batch_norm_98)
    conv2d_98 = torch.ops.aten.conv2d.default(relu__98, p_dense_blocks_3_layers_28_2_weight, None, [1, 1], [1, 1])
    dropout_94 = torch.ops.aten.dropout.default(conv2d_98, 0.0, True)
    cat_94 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86, dropout_87, dropout_88, dropout_89, dropout_90, dropout_91, dropout_92, dropout_93, dropout_94], 1)
    add__99 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_29_0_num_batches_tracked, 1)
    batch_norm_99 = torch.ops.aten.batch_norm.default(cat_94, p_dense_blocks_3_layers_29_0_weight, p_dense_blocks_3_layers_29_0_bias, b_dense_blocks_3_layers_29_0_running_mean, b_dense_blocks_3_layers_29_0_running_var, True, 0.1, 1e-05, True)
    relu__99 = torch.ops.aten.relu_.default(batch_norm_99)
    conv2d_99 = torch.ops.aten.conv2d.default(relu__99, p_dense_blocks_3_layers_29_2_weight, None, [1, 1], [1, 1])
    dropout_95 = torch.ops.aten.dropout.default(conv2d_99, 0.0, True)
    cat_95 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86, dropout_87, dropout_88, dropout_89, dropout_90, dropout_91, dropout_92, dropout_93, dropout_94, dropout_95], 1)
    add__100 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_30_0_num_batches_tracked, 1)
    batch_norm_100 = torch.ops.aten.batch_norm.default(cat_95, p_dense_blocks_3_layers_30_0_weight, p_dense_blocks_3_layers_30_0_bias, b_dense_blocks_3_layers_30_0_running_mean, b_dense_blocks_3_layers_30_0_running_var, True, 0.1, 1e-05, True)
    relu__100 = torch.ops.aten.relu_.default(batch_norm_100)
    conv2d_100 = torch.ops.aten.conv2d.default(relu__100, p_dense_blocks_3_layers_30_2_weight, None, [1, 1], [1, 1])
    dropout_96 = torch.ops.aten.dropout.default(conv2d_100, 0.0, True)
    cat_96 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86, dropout_87, dropout_88, dropout_89, dropout_90, dropout_91, dropout_92, dropout_93, dropout_94, dropout_95, dropout_96], 1)
    add__101 = torch.ops.aten.add_.Tensor(b_dense_blocks_3_layers_31_0_num_batches_tracked, 1)
    batch_norm_101 = torch.ops.aten.batch_norm.default(cat_96, p_dense_blocks_3_layers_31_0_weight, p_dense_blocks_3_layers_31_0_bias, b_dense_blocks_3_layers_31_0_running_mean, b_dense_blocks_3_layers_31_0_running_var, True, 0.1, 1e-05, True)
    relu__101 = torch.ops.aten.relu_.default(batch_norm_101)
    conv2d_101 = torch.ops.aten.conv2d.default(relu__101, p_dense_blocks_3_layers_31_2_weight, None, [1, 1], [1, 1])
    dropout_97 = torch.ops.aten.dropout.default(conv2d_101, 0.0, True)
    cat_97 = torch.ops.aten.cat.default([avg_pool2d_2, dropout_66, dropout_67, dropout_68, dropout_69, dropout_70, dropout_71, dropout_72, dropout_73, dropout_74, dropout_75, dropout_76, dropout_77, dropout_78, dropout_79, dropout_80, dropout_81, dropout_82, dropout_83, dropout_84, dropout_85, dropout_86, dropout_87, dropout_88, dropout_89, dropout_90, dropout_91, dropout_92, dropout_93, dropout_94, dropout_95, dropout_96, dropout_97], 1)
    add__102 = torch.ops.aten.add_.Tensor(b_final_bn_num_batches_tracked, 1)
    batch_norm_102 = torch.ops.aten.batch_norm.default(cat_97, p_final_bn_weight, p_final_bn_bias, b_final_bn_running_mean, b_final_bn_running_var, True, 0.1, 1e-05, True)
    relu__102 = torch.ops.aten.relu_.default(batch_norm_102)
    adaptive_avg_pool2d = torch.ops.aten.adaptive_avg_pool2d.default(relu__102, [1, 1])
    view = torch.ops.aten.view.default(adaptive_avg_pool2d, [10, -1])
    linear = torch.ops.aten.linear.default(view, p_classifier_weight, p_classifier_bias)
    return (linear,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DenseBlock(nn.Module):
        def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
            """
            :param num_layers: The number of layers in the dense block
            :param num_input_features: The number of input feature maps
            :param growth_rate: The growth rate for the dense block (new features added per layer)
            """
            super(DenseBlock, self).__init__()
            layers = []
            for i in range(num_layers):
                layers.append(self._make_layer(num_input_features + i * growth_rate, growth_rate))
            self.layers = nn.ModuleList(layers)

        def _make_layer(self, in_features: int, growth_rate: int):
            """
            Creates a single layer with BatchNorm, ReLU, Conv2D, and Dropout.
            """
            return nn.Sequential(
                nn.BatchNorm2d(in_features),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_features, growth_rate, kernel_size=3, padding=1, bias=False),
                nn.Dropout(0.0)
            )

        def forward(self, x):
            """
            :param x: Input tensor of shape (batch_size, num_input_features, height, width)
            :return: Concatenated output tensor with shape (batch_size, num_output_features, height, width)
            """
            features = [x]
            for layer in self.layers:
                new_feature = layer(x)
                features.append(new_feature)
                x = torch.cat(features, 1)  # Concatenate along channel axis
            return x

    class TransitionLayer(nn.Module):
        def __init__(self, num_input_features: int, num_output_features: int):
            """
            :param num_input_features: The number of input feature maps
            :param num_output_features: The number of output feature maps
            """
            super(TransitionLayer, self).__init__()
            self.transition = nn.Sequential(
                nn.BatchNorm2d(num_input_features),
                nn.ReLU(inplace=True),
                nn.Conv2d(num_input_features, num_output_features, kernel_size=1, bias=False),
                nn.AvgPool2d(kernel_size=2, stride=2)
            )

        def forward(self, x):
            """
            :param x: Input tensor of shape (batch_size, num_input_features, height, width)
            :return: Downsampled tensor with reduced number of feature maps
            """
            return self.transition(x)

    class Model(nn.Module):
        def __init__(self, growth_rate: int = 32, num_classes: int = 1000):
            """
            :param growth_rate: The growth rate of the DenseNet (new features added per layer)
            :param num_classes: The number of output classes for classification
            """
            super(Model, self).__init__()

            # Initial convolution and pooling
            self.features = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )

            # Each dense block is followed by a transition layer, except the last one
            num_features = 64
            block_layers = [6, 12, 48, 32]  # Corresponding layers in DenseNet201

            self.dense_blocks = nn.ModuleList()
            self.transition_layers = nn.ModuleList()

            for i, num_layers in enumerate(block_layers):
                block = DenseBlock(num_layers=num_layers, num_input_features=num_features, growth_rate=growth_rate)
                self.dense_blocks.append(block)
                num_features = num_features + num_layers * growth_rate

                if i != len(block_layers) - 1:
                    transition = TransitionLayer(num_input_features=num_features, num_output_features=num_features // 2)
                    self.transition_layers.append(transition)
                    num_features = num_features // 2

            # Final batch norm and classifier
            self.final_bn = nn.BatchNorm2d(num_features)
            self.classifier = nn.Linear(num_features, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            :param x: Input tensor of shape (batch_size, 3, height, width)
            :return: Output tensor of shape (batch_size, num_classes)
            """
            x = self.features(x)

            for i, block in enumerate(self.dense_blocks):
                x = block(x)
                if i != len(self.dense_blocks) - 1:
                    x = self.transition_layers[i](x)

            x = self.final_bn(x)
            x = F.relu(x, inplace=True)
            x = F.adaptive_avg_pool2d(x, (1, 1)).view(x.size(0), -1)
            x = self.classifier(x)
            return x

    # Testing the DenseNet201 model
    batch_size = 10
    num_classes = 10
    height, width = 224, 224  # Standard input size for DenseNet

    def get_inputs():
        return [torch.rand(batch_size, 3, height, width)]

    def get_init_inputs():
        return [32, num_classes]


    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)