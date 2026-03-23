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
    _param_map = {'p_conv1_weight': 'conv1.weight', 'p_bn1_weight': 'bn1.weight', 'p_bn1_bias': 'bn1.bias', 'p_getattr_l__self___blocks___0___depthwise_conv_0_weight': 'blocks.0.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___0___depthwise_conv_1_weight': 'blocks.0.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___0___depthwise_conv_1_bias': 'blocks.0.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___0___project_conv_0_weight': 'blocks.0.project_conv.0.weight', 'p_getattr_l__self___blocks___0___project_conv_1_weight': 'blocks.0.project_conv.1.weight', 'p_getattr_l__self___blocks___0___project_conv_1_bias': 'blocks.0.project_conv.1.bias', 'p_getattr_l__self___blocks___1___expand_conv_0_weight': 'blocks.1.expand_conv.0.weight', 'p_getattr_l__self___blocks___1___expand_conv_1_weight': 'blocks.1.expand_conv.1.weight', 'p_getattr_l__self___blocks___1___expand_conv_1_bias': 'blocks.1.expand_conv.1.bias', 'p_getattr_l__self___blocks___1___depthwise_conv_0_weight': 'blocks.1.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___1___depthwise_conv_1_weight': 'blocks.1.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___1___depthwise_conv_1_bias': 'blocks.1.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___1___project_conv_0_weight': 'blocks.1.project_conv.0.weight', 'p_getattr_l__self___blocks___1___project_conv_1_weight': 'blocks.1.project_conv.1.weight', 'p_getattr_l__self___blocks___1___project_conv_1_bias': 'blocks.1.project_conv.1.bias', 'p_getattr_l__self___blocks___2___expand_conv_0_weight': 'blocks.2.expand_conv.0.weight', 'p_getattr_l__self___blocks___2___expand_conv_1_weight': 'blocks.2.expand_conv.1.weight', 'p_getattr_l__self___blocks___2___expand_conv_1_bias': 'blocks.2.expand_conv.1.bias', 'p_getattr_l__self___blocks___2___depthwise_conv_0_weight': 'blocks.2.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___2___depthwise_conv_1_weight': 'blocks.2.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___2___depthwise_conv_1_bias': 'blocks.2.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___2___project_conv_0_weight': 'blocks.2.project_conv.0.weight', 'p_getattr_l__self___blocks___2___project_conv_1_weight': 'blocks.2.project_conv.1.weight', 'p_getattr_l__self___blocks___2___project_conv_1_bias': 'blocks.2.project_conv.1.bias', 'p_getattr_l__self___blocks___3___expand_conv_0_weight': 'blocks.3.expand_conv.0.weight', 'p_getattr_l__self___blocks___3___expand_conv_1_weight': 'blocks.3.expand_conv.1.weight', 'p_getattr_l__self___blocks___3___expand_conv_1_bias': 'blocks.3.expand_conv.1.bias', 'p_getattr_l__self___blocks___3___depthwise_conv_0_weight': 'blocks.3.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___3___depthwise_conv_1_weight': 'blocks.3.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___3___depthwise_conv_1_bias': 'blocks.3.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___3___project_conv_0_weight': 'blocks.3.project_conv.0.weight', 'p_getattr_l__self___blocks___3___project_conv_1_weight': 'blocks.3.project_conv.1.weight', 'p_getattr_l__self___blocks___3___project_conv_1_bias': 'blocks.3.project_conv.1.bias', 'p_getattr_l__self___blocks___4___expand_conv_0_weight': 'blocks.4.expand_conv.0.weight', 'p_getattr_l__self___blocks___4___expand_conv_1_weight': 'blocks.4.expand_conv.1.weight', 'p_getattr_l__self___blocks___4___expand_conv_1_bias': 'blocks.4.expand_conv.1.bias', 'p_getattr_l__self___blocks___4___depthwise_conv_0_weight': 'blocks.4.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___4___depthwise_conv_1_weight': 'blocks.4.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___4___depthwise_conv_1_bias': 'blocks.4.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___4___project_conv_0_weight': 'blocks.4.project_conv.0.weight', 'p_getattr_l__self___blocks___4___project_conv_1_weight': 'blocks.4.project_conv.1.weight', 'p_getattr_l__self___blocks___4___project_conv_1_bias': 'blocks.4.project_conv.1.bias', 'p_getattr_l__self___blocks___5___expand_conv_0_weight': 'blocks.5.expand_conv.0.weight', 'p_getattr_l__self___blocks___5___expand_conv_1_weight': 'blocks.5.expand_conv.1.weight', 'p_getattr_l__self___blocks___5___expand_conv_1_bias': 'blocks.5.expand_conv.1.bias', 'p_getattr_l__self___blocks___5___depthwise_conv_0_weight': 'blocks.5.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___5___depthwise_conv_1_weight': 'blocks.5.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___5___depthwise_conv_1_bias': 'blocks.5.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___5___project_conv_0_weight': 'blocks.5.project_conv.0.weight', 'p_getattr_l__self___blocks___5___project_conv_1_weight': 'blocks.5.project_conv.1.weight', 'p_getattr_l__self___blocks___5___project_conv_1_bias': 'blocks.5.project_conv.1.bias', 'p_getattr_l__self___blocks___6___expand_conv_0_weight': 'blocks.6.expand_conv.0.weight', 'p_getattr_l__self___blocks___6___expand_conv_1_weight': 'blocks.6.expand_conv.1.weight', 'p_getattr_l__self___blocks___6___expand_conv_1_bias': 'blocks.6.expand_conv.1.bias', 'p_getattr_l__self___blocks___6___depthwise_conv_0_weight': 'blocks.6.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___6___depthwise_conv_1_weight': 'blocks.6.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___6___depthwise_conv_1_bias': 'blocks.6.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___6___project_conv_0_weight': 'blocks.6.project_conv.0.weight', 'p_getattr_l__self___blocks___6___project_conv_1_weight': 'blocks.6.project_conv.1.weight', 'p_getattr_l__self___blocks___6___project_conv_1_bias': 'blocks.6.project_conv.1.bias', 'p_getattr_l__self___blocks___7___expand_conv_0_weight': 'blocks.7.expand_conv.0.weight', 'p_getattr_l__self___blocks___7___expand_conv_1_weight': 'blocks.7.expand_conv.1.weight', 'p_getattr_l__self___blocks___7___expand_conv_1_bias': 'blocks.7.expand_conv.1.bias', 'p_getattr_l__self___blocks___7___depthwise_conv_0_weight': 'blocks.7.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___7___depthwise_conv_1_weight': 'blocks.7.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___7___depthwise_conv_1_bias': 'blocks.7.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___7___project_conv_0_weight': 'blocks.7.project_conv.0.weight', 'p_getattr_l__self___blocks___7___project_conv_1_weight': 'blocks.7.project_conv.1.weight', 'p_getattr_l__self___blocks___7___project_conv_1_bias': 'blocks.7.project_conv.1.bias', 'p_getattr_l__self___blocks___8___expand_conv_0_weight': 'blocks.8.expand_conv.0.weight', 'p_getattr_l__self___blocks___8___expand_conv_1_weight': 'blocks.8.expand_conv.1.weight', 'p_getattr_l__self___blocks___8___expand_conv_1_bias': 'blocks.8.expand_conv.1.bias', 'p_getattr_l__self___blocks___8___depthwise_conv_0_weight': 'blocks.8.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___8___depthwise_conv_1_weight': 'blocks.8.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___8___depthwise_conv_1_bias': 'blocks.8.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___8___project_conv_0_weight': 'blocks.8.project_conv.0.weight', 'p_getattr_l__self___blocks___8___project_conv_1_weight': 'blocks.8.project_conv.1.weight', 'p_getattr_l__self___blocks___8___project_conv_1_bias': 'blocks.8.project_conv.1.bias', 'p_getattr_l__self___blocks___9___expand_conv_0_weight': 'blocks.9.expand_conv.0.weight', 'p_getattr_l__self___blocks___9___expand_conv_1_weight': 'blocks.9.expand_conv.1.weight', 'p_getattr_l__self___blocks___9___expand_conv_1_bias': 'blocks.9.expand_conv.1.bias', 'p_getattr_l__self___blocks___9___depthwise_conv_0_weight': 'blocks.9.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___9___depthwise_conv_1_weight': 'blocks.9.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___9___depthwise_conv_1_bias': 'blocks.9.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___9___project_conv_0_weight': 'blocks.9.project_conv.0.weight', 'p_getattr_l__self___blocks___9___project_conv_1_weight': 'blocks.9.project_conv.1.weight', 'p_getattr_l__self___blocks___9___project_conv_1_bias': 'blocks.9.project_conv.1.bias', 'p_getattr_l__self___blocks___10___expand_conv_0_weight': 'blocks.10.expand_conv.0.weight', 'p_getattr_l__self___blocks___10___expand_conv_1_weight': 'blocks.10.expand_conv.1.weight', 'p_getattr_l__self___blocks___10___expand_conv_1_bias': 'blocks.10.expand_conv.1.bias', 'p_getattr_l__self___blocks___10___depthwise_conv_0_weight': 'blocks.10.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___10___depthwise_conv_1_weight': 'blocks.10.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___10___depthwise_conv_1_bias': 'blocks.10.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___10___project_conv_0_weight': 'blocks.10.project_conv.0.weight', 'p_getattr_l__self___blocks___10___project_conv_1_weight': 'blocks.10.project_conv.1.weight', 'p_getattr_l__self___blocks___10___project_conv_1_bias': 'blocks.10.project_conv.1.bias', 'p_getattr_l__self___blocks___11___expand_conv_0_weight': 'blocks.11.expand_conv.0.weight', 'p_getattr_l__self___blocks___11___expand_conv_1_weight': 'blocks.11.expand_conv.1.weight', 'p_getattr_l__self___blocks___11___expand_conv_1_bias': 'blocks.11.expand_conv.1.bias', 'p_getattr_l__self___blocks___11___depthwise_conv_0_weight': 'blocks.11.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___11___depthwise_conv_1_weight': 'blocks.11.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___11___depthwise_conv_1_bias': 'blocks.11.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___11___project_conv_0_weight': 'blocks.11.project_conv.0.weight', 'p_getattr_l__self___blocks___11___project_conv_1_weight': 'blocks.11.project_conv.1.weight', 'p_getattr_l__self___blocks___11___project_conv_1_bias': 'blocks.11.project_conv.1.bias', 'p_getattr_l__self___blocks___12___expand_conv_0_weight': 'blocks.12.expand_conv.0.weight', 'p_getattr_l__self___blocks___12___expand_conv_1_weight': 'blocks.12.expand_conv.1.weight', 'p_getattr_l__self___blocks___12___expand_conv_1_bias': 'blocks.12.expand_conv.1.bias', 'p_getattr_l__self___blocks___12___depthwise_conv_0_weight': 'blocks.12.depthwise_conv.0.weight', 'p_getattr_l__self___blocks___12___depthwise_conv_1_weight': 'blocks.12.depthwise_conv.1.weight', 'p_getattr_l__self___blocks___12___depthwise_conv_1_bias': 'blocks.12.depthwise_conv.1.bias', 'p_getattr_l__self___blocks___12___project_conv_0_weight': 'blocks.12.project_conv.0.weight', 'p_getattr_l__self___blocks___12___project_conv_1_weight': 'blocks.12.project_conv.1.weight', 'p_getattr_l__self___blocks___12___project_conv_1_bias': 'blocks.12.project_conv.1.bias', 'p_conv2_weight': 'conv2.weight', 'p_bn2_weight': 'bn2.weight', 'p_bn2_bias': 'bn2.bias', 'p_fc_weight': 'fc.weight', 'p_fc_bias': 'fc.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_bn1_running_mean': 'bn1.running_mean', 'b_bn1_running_var': 'bn1.running_var', 'b_bn1_num_batches_tracked': 'bn1.num_batches_tracked', 'b_getattr_l__self___blocks___0___depthwise_conv_1_running_mean': 'blocks.0.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___0___depthwise_conv_1_running_var': 'blocks.0.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___0___depthwise_conv_1_num_batches_tracked': 'blocks.0.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___0___project_conv_1_running_mean': 'blocks.0.project_conv.1.running_mean', 'b_getattr_l__self___blocks___0___project_conv_1_running_var': 'blocks.0.project_conv.1.running_var', 'b_getattr_l__self___blocks___0___project_conv_1_num_batches_tracked': 'blocks.0.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___1___expand_conv_1_running_mean': 'blocks.1.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___1___expand_conv_1_running_var': 'blocks.1.expand_conv.1.running_var', 'b_getattr_l__self___blocks___1___expand_conv_1_num_batches_tracked': 'blocks.1.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___1___depthwise_conv_1_running_mean': 'blocks.1.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___1___depthwise_conv_1_running_var': 'blocks.1.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___1___depthwise_conv_1_num_batches_tracked': 'blocks.1.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___1___project_conv_1_running_mean': 'blocks.1.project_conv.1.running_mean', 'b_getattr_l__self___blocks___1___project_conv_1_running_var': 'blocks.1.project_conv.1.running_var', 'b_getattr_l__self___blocks___1___project_conv_1_num_batches_tracked': 'blocks.1.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___2___expand_conv_1_running_mean': 'blocks.2.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___2___expand_conv_1_running_var': 'blocks.2.expand_conv.1.running_var', 'b_getattr_l__self___blocks___2___expand_conv_1_num_batches_tracked': 'blocks.2.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___2___depthwise_conv_1_running_mean': 'blocks.2.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___2___depthwise_conv_1_running_var': 'blocks.2.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___2___depthwise_conv_1_num_batches_tracked': 'blocks.2.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___2___project_conv_1_running_mean': 'blocks.2.project_conv.1.running_mean', 'b_getattr_l__self___blocks___2___project_conv_1_running_var': 'blocks.2.project_conv.1.running_var', 'b_getattr_l__self___blocks___2___project_conv_1_num_batches_tracked': 'blocks.2.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___3___expand_conv_1_running_mean': 'blocks.3.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___3___expand_conv_1_running_var': 'blocks.3.expand_conv.1.running_var', 'b_getattr_l__self___blocks___3___expand_conv_1_num_batches_tracked': 'blocks.3.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___3___depthwise_conv_1_running_mean': 'blocks.3.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___3___depthwise_conv_1_running_var': 'blocks.3.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___3___depthwise_conv_1_num_batches_tracked': 'blocks.3.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___3___project_conv_1_running_mean': 'blocks.3.project_conv.1.running_mean', 'b_getattr_l__self___blocks___3___project_conv_1_running_var': 'blocks.3.project_conv.1.running_var', 'b_getattr_l__self___blocks___3___project_conv_1_num_batches_tracked': 'blocks.3.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___4___expand_conv_1_running_mean': 'blocks.4.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___4___expand_conv_1_running_var': 'blocks.4.expand_conv.1.running_var', 'b_getattr_l__self___blocks___4___expand_conv_1_num_batches_tracked': 'blocks.4.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___4___depthwise_conv_1_running_mean': 'blocks.4.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___4___depthwise_conv_1_running_var': 'blocks.4.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___4___depthwise_conv_1_num_batches_tracked': 'blocks.4.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___4___project_conv_1_running_mean': 'blocks.4.project_conv.1.running_mean', 'b_getattr_l__self___blocks___4___project_conv_1_running_var': 'blocks.4.project_conv.1.running_var', 'b_getattr_l__self___blocks___4___project_conv_1_num_batches_tracked': 'blocks.4.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___5___expand_conv_1_running_mean': 'blocks.5.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___5___expand_conv_1_running_var': 'blocks.5.expand_conv.1.running_var', 'b_getattr_l__self___blocks___5___expand_conv_1_num_batches_tracked': 'blocks.5.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___5___depthwise_conv_1_running_mean': 'blocks.5.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___5___depthwise_conv_1_running_var': 'blocks.5.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___5___depthwise_conv_1_num_batches_tracked': 'blocks.5.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___5___project_conv_1_running_mean': 'blocks.5.project_conv.1.running_mean', 'b_getattr_l__self___blocks___5___project_conv_1_running_var': 'blocks.5.project_conv.1.running_var', 'b_getattr_l__self___blocks___5___project_conv_1_num_batches_tracked': 'blocks.5.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___6___expand_conv_1_running_mean': 'blocks.6.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___6___expand_conv_1_running_var': 'blocks.6.expand_conv.1.running_var', 'b_getattr_l__self___blocks___6___expand_conv_1_num_batches_tracked': 'blocks.6.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___6___depthwise_conv_1_running_mean': 'blocks.6.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___6___depthwise_conv_1_running_var': 'blocks.6.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___6___depthwise_conv_1_num_batches_tracked': 'blocks.6.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___6___project_conv_1_running_mean': 'blocks.6.project_conv.1.running_mean', 'b_getattr_l__self___blocks___6___project_conv_1_running_var': 'blocks.6.project_conv.1.running_var', 'b_getattr_l__self___blocks___6___project_conv_1_num_batches_tracked': 'blocks.6.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___7___expand_conv_1_running_mean': 'blocks.7.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___7___expand_conv_1_running_var': 'blocks.7.expand_conv.1.running_var', 'b_getattr_l__self___blocks___7___expand_conv_1_num_batches_tracked': 'blocks.7.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___7___depthwise_conv_1_running_mean': 'blocks.7.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___7___depthwise_conv_1_running_var': 'blocks.7.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___7___depthwise_conv_1_num_batches_tracked': 'blocks.7.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___7___project_conv_1_running_mean': 'blocks.7.project_conv.1.running_mean', 'b_getattr_l__self___blocks___7___project_conv_1_running_var': 'blocks.7.project_conv.1.running_var', 'b_getattr_l__self___blocks___7___project_conv_1_num_batches_tracked': 'blocks.7.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___8___expand_conv_1_running_mean': 'blocks.8.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___8___expand_conv_1_running_var': 'blocks.8.expand_conv.1.running_var', 'b_getattr_l__self___blocks___8___expand_conv_1_num_batches_tracked': 'blocks.8.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___8___depthwise_conv_1_running_mean': 'blocks.8.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___8___depthwise_conv_1_running_var': 'blocks.8.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___8___depthwise_conv_1_num_batches_tracked': 'blocks.8.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___8___project_conv_1_running_mean': 'blocks.8.project_conv.1.running_mean', 'b_getattr_l__self___blocks___8___project_conv_1_running_var': 'blocks.8.project_conv.1.running_var', 'b_getattr_l__self___blocks___8___project_conv_1_num_batches_tracked': 'blocks.8.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___9___expand_conv_1_running_mean': 'blocks.9.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___9___expand_conv_1_running_var': 'blocks.9.expand_conv.1.running_var', 'b_getattr_l__self___blocks___9___expand_conv_1_num_batches_tracked': 'blocks.9.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___9___depthwise_conv_1_running_mean': 'blocks.9.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___9___depthwise_conv_1_running_var': 'blocks.9.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___9___depthwise_conv_1_num_batches_tracked': 'blocks.9.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___9___project_conv_1_running_mean': 'blocks.9.project_conv.1.running_mean', 'b_getattr_l__self___blocks___9___project_conv_1_running_var': 'blocks.9.project_conv.1.running_var', 'b_getattr_l__self___blocks___9___project_conv_1_num_batches_tracked': 'blocks.9.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___10___expand_conv_1_running_mean': 'blocks.10.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___10___expand_conv_1_running_var': 'blocks.10.expand_conv.1.running_var', 'b_getattr_l__self___blocks___10___expand_conv_1_num_batches_tracked': 'blocks.10.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___10___depthwise_conv_1_running_mean': 'blocks.10.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___10___depthwise_conv_1_running_var': 'blocks.10.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___10___depthwise_conv_1_num_batches_tracked': 'blocks.10.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___10___project_conv_1_running_mean': 'blocks.10.project_conv.1.running_mean', 'b_getattr_l__self___blocks___10___project_conv_1_running_var': 'blocks.10.project_conv.1.running_var', 'b_getattr_l__self___blocks___10___project_conv_1_num_batches_tracked': 'blocks.10.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___11___expand_conv_1_running_mean': 'blocks.11.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___11___expand_conv_1_running_var': 'blocks.11.expand_conv.1.running_var', 'b_getattr_l__self___blocks___11___expand_conv_1_num_batches_tracked': 'blocks.11.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___11___depthwise_conv_1_running_mean': 'blocks.11.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___11___depthwise_conv_1_running_var': 'blocks.11.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___11___depthwise_conv_1_num_batches_tracked': 'blocks.11.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___11___project_conv_1_running_mean': 'blocks.11.project_conv.1.running_mean', 'b_getattr_l__self___blocks___11___project_conv_1_running_var': 'blocks.11.project_conv.1.running_var', 'b_getattr_l__self___blocks___11___project_conv_1_num_batches_tracked': 'blocks.11.project_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___12___expand_conv_1_running_mean': 'blocks.12.expand_conv.1.running_mean', 'b_getattr_l__self___blocks___12___expand_conv_1_running_var': 'blocks.12.expand_conv.1.running_var', 'b_getattr_l__self___blocks___12___expand_conv_1_num_batches_tracked': 'blocks.12.expand_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___12___depthwise_conv_1_running_mean': 'blocks.12.depthwise_conv.1.running_mean', 'b_getattr_l__self___blocks___12___depthwise_conv_1_running_var': 'blocks.12.depthwise_conv.1.running_var', 'b_getattr_l__self___blocks___12___depthwise_conv_1_num_batches_tracked': 'blocks.12.depthwise_conv.1.num_batches_tracked', 'b_getattr_l__self___blocks___12___project_conv_1_running_mean': 'blocks.12.project_conv.1.running_mean', 'b_getattr_l__self___blocks___12___project_conv_1_running_var': 'blocks.12.project_conv.1.running_var', 'b_getattr_l__self___blocks___12___project_conv_1_num_batches_tracked': 'blocks.12.project_conv.1.num_batches_tracked', 'b_bn2_running_mean': 'bn2.running_mean', 'b_bn2_running_var': 'bn2.running_var', 'b_bn2_num_batches_tracked': 'bn2.num_batches_tracked'}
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
        'p_conv1_weight'
        'p_bn1_weight'
        'p_bn1_bias'
        'p_getattr_l__self___blocks___0___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___0___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___0___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___0___project_conv_0_weight'
        'p_getattr_l__self___blocks___0___project_conv_1_weight'
        'p_getattr_l__self___blocks___0___project_conv_1_bias'
        'p_getattr_l__self___blocks___1___expand_conv_0_weight'
        'p_getattr_l__self___blocks___1___expand_conv_1_weight'
        'p_getattr_l__self___blocks___1___expand_conv_1_bias'
        'p_getattr_l__self___blocks___1___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___1___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___1___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___1___project_conv_0_weight'
        'p_getattr_l__self___blocks___1___project_conv_1_weight'
        'p_getattr_l__self___blocks___1___project_conv_1_bias'
        'p_getattr_l__self___blocks___2___expand_conv_0_weight'
        'p_getattr_l__self___blocks___2___expand_conv_1_weight'
        'p_getattr_l__self___blocks___2___expand_conv_1_bias'
        'p_getattr_l__self___blocks___2___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___2___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___2___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___2___project_conv_0_weight'
        'p_getattr_l__self___blocks___2___project_conv_1_weight'
        'p_getattr_l__self___blocks___2___project_conv_1_bias'
        'p_getattr_l__self___blocks___3___expand_conv_0_weight'
        'p_getattr_l__self___blocks___3___expand_conv_1_weight'
        'p_getattr_l__self___blocks___3___expand_conv_1_bias'
        'p_getattr_l__self___blocks___3___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___3___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___3___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___3___project_conv_0_weight'
        'p_getattr_l__self___blocks___3___project_conv_1_weight'
        'p_getattr_l__self___blocks___3___project_conv_1_bias'
        'p_getattr_l__self___blocks___4___expand_conv_0_weight'
        'p_getattr_l__self___blocks___4___expand_conv_1_weight'
        'p_getattr_l__self___blocks___4___expand_conv_1_bias'
        'p_getattr_l__self___blocks___4___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___4___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___4___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___4___project_conv_0_weight'
        'p_getattr_l__self___blocks___4___project_conv_1_weight'
        'p_getattr_l__self___blocks___4___project_conv_1_bias'
        'p_getattr_l__self___blocks___5___expand_conv_0_weight'
        'p_getattr_l__self___blocks___5___expand_conv_1_weight'
        'p_getattr_l__self___blocks___5___expand_conv_1_bias'
        'p_getattr_l__self___blocks___5___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___5___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___5___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___5___project_conv_0_weight'
        'p_getattr_l__self___blocks___5___project_conv_1_weight'
        'p_getattr_l__self___blocks___5___project_conv_1_bias'
        'p_getattr_l__self___blocks___6___expand_conv_0_weight'
        'p_getattr_l__self___blocks___6___expand_conv_1_weight'
        'p_getattr_l__self___blocks___6___expand_conv_1_bias'
        'p_getattr_l__self___blocks___6___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___6___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___6___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___6___project_conv_0_weight'
        'p_getattr_l__self___blocks___6___project_conv_1_weight'
        'p_getattr_l__self___blocks___6___project_conv_1_bias'
        'p_getattr_l__self___blocks___7___expand_conv_0_weight'
        'p_getattr_l__self___blocks___7___expand_conv_1_weight'
        'p_getattr_l__self___blocks___7___expand_conv_1_bias'
        'p_getattr_l__self___blocks___7___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___7___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___7___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___7___project_conv_0_weight'
        'p_getattr_l__self___blocks___7___project_conv_1_weight'
        'p_getattr_l__self___blocks___7___project_conv_1_bias'
        'p_getattr_l__self___blocks___8___expand_conv_0_weight'
        'p_getattr_l__self___blocks___8___expand_conv_1_weight'
        'p_getattr_l__self___blocks___8___expand_conv_1_bias'
        'p_getattr_l__self___blocks___8___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___8___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___8___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___8___project_conv_0_weight'
        'p_getattr_l__self___blocks___8___project_conv_1_weight'
        'p_getattr_l__self___blocks___8___project_conv_1_bias'
        'p_getattr_l__self___blocks___9___expand_conv_0_weight'
        'p_getattr_l__self___blocks___9___expand_conv_1_weight'
        'p_getattr_l__self___blocks___9___expand_conv_1_bias'
        'p_getattr_l__self___blocks___9___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___9___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___9___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___9___project_conv_0_weight'
        'p_getattr_l__self___blocks___9___project_conv_1_weight'
        'p_getattr_l__self___blocks___9___project_conv_1_bias'
        'p_getattr_l__self___blocks___10___expand_conv_0_weight'
        'p_getattr_l__self___blocks___10___expand_conv_1_weight'
        'p_getattr_l__self___blocks___10___expand_conv_1_bias'
        'p_getattr_l__self___blocks___10___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___10___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___10___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___10___project_conv_0_weight'
        'p_getattr_l__self___blocks___10___project_conv_1_weight'
        'p_getattr_l__self___blocks___10___project_conv_1_bias'
        'p_getattr_l__self___blocks___11___expand_conv_0_weight'
        'p_getattr_l__self___blocks___11___expand_conv_1_weight'
        'p_getattr_l__self___blocks___11___expand_conv_1_bias'
        'p_getattr_l__self___blocks___11___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___11___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___11___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___11___project_conv_0_weight'
        'p_getattr_l__self___blocks___11___project_conv_1_weight'
        'p_getattr_l__self___blocks___11___project_conv_1_bias'
        'p_getattr_l__self___blocks___12___expand_conv_0_weight'
        'p_getattr_l__self___blocks___12___expand_conv_1_weight'
        'p_getattr_l__self___blocks___12___expand_conv_1_bias'
        'p_getattr_l__self___blocks___12___depthwise_conv_0_weight'
        'p_getattr_l__self___blocks___12___depthwise_conv_1_weight'
        'p_getattr_l__self___blocks___12___depthwise_conv_1_bias'
        'p_getattr_l__self___blocks___12___project_conv_0_weight'
        'p_getattr_l__self___blocks___12___project_conv_1_weight'
        'p_getattr_l__self___blocks___12___project_conv_1_bias'
        'p_conv2_weight'
        'p_bn2_weight'
        'p_bn2_bias'
        'p_fc_weight'
        'p_fc_bias'
        'b_bn1_running_mean'
        'b_bn1_running_var'
        'b_bn1_num_batches_tracked'
        'b_getattr_l__self___blocks___0___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___0___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___0___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___0___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___0___project_conv_1_running_var'
        'b_getattr_l__self___blocks___0___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___1___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___1___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___1___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___1___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___1___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___1___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___1___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___1___project_conv_1_running_var'
        'b_getattr_l__self___blocks___1___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___2___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___2___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___2___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___2___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___2___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___2___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___2___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___2___project_conv_1_running_var'
        'b_getattr_l__self___blocks___2___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___3___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___3___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___3___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___3___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___3___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___3___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___3___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___3___project_conv_1_running_var'
        'b_getattr_l__self___blocks___3___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___4___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___4___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___4___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___4___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___4___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___4___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___4___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___4___project_conv_1_running_var'
        'b_getattr_l__self___blocks___4___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___5___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___5___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___5___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___5___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___5___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___5___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___5___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___5___project_conv_1_running_var'
        'b_getattr_l__self___blocks___5___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___6___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___6___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___6___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___6___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___6___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___6___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___6___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___6___project_conv_1_running_var'
        'b_getattr_l__self___blocks___6___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___7___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___7___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___7___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___7___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___7___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___7___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___7___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___7___project_conv_1_running_var'
        'b_getattr_l__self___blocks___7___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___8___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___8___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___8___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___8___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___8___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___8___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___8___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___8___project_conv_1_running_var'
        'b_getattr_l__self___blocks___8___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___9___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___9___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___9___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___9___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___9___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___9___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___9___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___9___project_conv_1_running_var'
        'b_getattr_l__self___blocks___9___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___10___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___10___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___10___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___10___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___10___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___10___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___10___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___10___project_conv_1_running_var'
        'b_getattr_l__self___blocks___10___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___11___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___11___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___11___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___11___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___11___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___11___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___11___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___11___project_conv_1_running_var'
        'b_getattr_l__self___blocks___11___project_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___12___expand_conv_1_running_mean'
        'b_getattr_l__self___blocks___12___expand_conv_1_running_var'
        'b_getattr_l__self___blocks___12___expand_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___12___depthwise_conv_1_running_mean'
        'b_getattr_l__self___blocks___12___depthwise_conv_1_running_var'
        'b_getattr_l__self___blocks___12___depthwise_conv_1_num_batches_tracked'
        'b_getattr_l__self___blocks___12___project_conv_1_running_mean'
        'b_getattr_l__self___blocks___12___project_conv_1_running_var'
        'b_getattr_l__self___blocks___12___project_conv_1_num_batches_tracked'
        'b_bn2_running_mean'
        'b_bn2_running_var'
        'b_bn2_num_batches_tracked'
        'x'
    """
    p_conv1_weight = ph['p_conv1_weight']
    p_bn1_weight = ph['p_bn1_weight']
    p_bn1_bias = ph['p_bn1_bias']
    p_getattr_l__self___blocks___0___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___0___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___0___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___0___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___0___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___0___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___0___project_conv_0_weight = ph['p_getattr_l__self___blocks___0___project_conv_0_weight']
    p_getattr_l__self___blocks___0___project_conv_1_weight = ph['p_getattr_l__self___blocks___0___project_conv_1_weight']
    p_getattr_l__self___blocks___0___project_conv_1_bias = ph['p_getattr_l__self___blocks___0___project_conv_1_bias']
    p_getattr_l__self___blocks___1___expand_conv_0_weight = ph['p_getattr_l__self___blocks___1___expand_conv_0_weight']
    p_getattr_l__self___blocks___1___expand_conv_1_weight = ph['p_getattr_l__self___blocks___1___expand_conv_1_weight']
    p_getattr_l__self___blocks___1___expand_conv_1_bias = ph['p_getattr_l__self___blocks___1___expand_conv_1_bias']
    p_getattr_l__self___blocks___1___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___1___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___1___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___1___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___1___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___1___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___1___project_conv_0_weight = ph['p_getattr_l__self___blocks___1___project_conv_0_weight']
    p_getattr_l__self___blocks___1___project_conv_1_weight = ph['p_getattr_l__self___blocks___1___project_conv_1_weight']
    p_getattr_l__self___blocks___1___project_conv_1_bias = ph['p_getattr_l__self___blocks___1___project_conv_1_bias']
    p_getattr_l__self___blocks___2___expand_conv_0_weight = ph['p_getattr_l__self___blocks___2___expand_conv_0_weight']
    p_getattr_l__self___blocks___2___expand_conv_1_weight = ph['p_getattr_l__self___blocks___2___expand_conv_1_weight']
    p_getattr_l__self___blocks___2___expand_conv_1_bias = ph['p_getattr_l__self___blocks___2___expand_conv_1_bias']
    p_getattr_l__self___blocks___2___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___2___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___2___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___2___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___2___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___2___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___2___project_conv_0_weight = ph['p_getattr_l__self___blocks___2___project_conv_0_weight']
    p_getattr_l__self___blocks___2___project_conv_1_weight = ph['p_getattr_l__self___blocks___2___project_conv_1_weight']
    p_getattr_l__self___blocks___2___project_conv_1_bias = ph['p_getattr_l__self___blocks___2___project_conv_1_bias']
    p_getattr_l__self___blocks___3___expand_conv_0_weight = ph['p_getattr_l__self___blocks___3___expand_conv_0_weight']
    p_getattr_l__self___blocks___3___expand_conv_1_weight = ph['p_getattr_l__self___blocks___3___expand_conv_1_weight']
    p_getattr_l__self___blocks___3___expand_conv_1_bias = ph['p_getattr_l__self___blocks___3___expand_conv_1_bias']
    p_getattr_l__self___blocks___3___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___3___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___3___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___3___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___3___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___3___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___3___project_conv_0_weight = ph['p_getattr_l__self___blocks___3___project_conv_0_weight']
    p_getattr_l__self___blocks___3___project_conv_1_weight = ph['p_getattr_l__self___blocks___3___project_conv_1_weight']
    p_getattr_l__self___blocks___3___project_conv_1_bias = ph['p_getattr_l__self___blocks___3___project_conv_1_bias']
    p_getattr_l__self___blocks___4___expand_conv_0_weight = ph['p_getattr_l__self___blocks___4___expand_conv_0_weight']
    p_getattr_l__self___blocks___4___expand_conv_1_weight = ph['p_getattr_l__self___blocks___4___expand_conv_1_weight']
    p_getattr_l__self___blocks___4___expand_conv_1_bias = ph['p_getattr_l__self___blocks___4___expand_conv_1_bias']
    p_getattr_l__self___blocks___4___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___4___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___4___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___4___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___4___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___4___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___4___project_conv_0_weight = ph['p_getattr_l__self___blocks___4___project_conv_0_weight']
    p_getattr_l__self___blocks___4___project_conv_1_weight = ph['p_getattr_l__self___blocks___4___project_conv_1_weight']
    p_getattr_l__self___blocks___4___project_conv_1_bias = ph['p_getattr_l__self___blocks___4___project_conv_1_bias']
    p_getattr_l__self___blocks___5___expand_conv_0_weight = ph['p_getattr_l__self___blocks___5___expand_conv_0_weight']
    p_getattr_l__self___blocks___5___expand_conv_1_weight = ph['p_getattr_l__self___blocks___5___expand_conv_1_weight']
    p_getattr_l__self___blocks___5___expand_conv_1_bias = ph['p_getattr_l__self___blocks___5___expand_conv_1_bias']
    p_getattr_l__self___blocks___5___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___5___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___5___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___5___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___5___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___5___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___5___project_conv_0_weight = ph['p_getattr_l__self___blocks___5___project_conv_0_weight']
    p_getattr_l__self___blocks___5___project_conv_1_weight = ph['p_getattr_l__self___blocks___5___project_conv_1_weight']
    p_getattr_l__self___blocks___5___project_conv_1_bias = ph['p_getattr_l__self___blocks___5___project_conv_1_bias']
    p_getattr_l__self___blocks___6___expand_conv_0_weight = ph['p_getattr_l__self___blocks___6___expand_conv_0_weight']
    p_getattr_l__self___blocks___6___expand_conv_1_weight = ph['p_getattr_l__self___blocks___6___expand_conv_1_weight']
    p_getattr_l__self___blocks___6___expand_conv_1_bias = ph['p_getattr_l__self___blocks___6___expand_conv_1_bias']
    p_getattr_l__self___blocks___6___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___6___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___6___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___6___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___6___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___6___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___6___project_conv_0_weight = ph['p_getattr_l__self___blocks___6___project_conv_0_weight']
    p_getattr_l__self___blocks___6___project_conv_1_weight = ph['p_getattr_l__self___blocks___6___project_conv_1_weight']
    p_getattr_l__self___blocks___6___project_conv_1_bias = ph['p_getattr_l__self___blocks___6___project_conv_1_bias']
    p_getattr_l__self___blocks___7___expand_conv_0_weight = ph['p_getattr_l__self___blocks___7___expand_conv_0_weight']
    p_getattr_l__self___blocks___7___expand_conv_1_weight = ph['p_getattr_l__self___blocks___7___expand_conv_1_weight']
    p_getattr_l__self___blocks___7___expand_conv_1_bias = ph['p_getattr_l__self___blocks___7___expand_conv_1_bias']
    p_getattr_l__self___blocks___7___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___7___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___7___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___7___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___7___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___7___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___7___project_conv_0_weight = ph['p_getattr_l__self___blocks___7___project_conv_0_weight']
    p_getattr_l__self___blocks___7___project_conv_1_weight = ph['p_getattr_l__self___blocks___7___project_conv_1_weight']
    p_getattr_l__self___blocks___7___project_conv_1_bias = ph['p_getattr_l__self___blocks___7___project_conv_1_bias']
    p_getattr_l__self___blocks___8___expand_conv_0_weight = ph['p_getattr_l__self___blocks___8___expand_conv_0_weight']
    p_getattr_l__self___blocks___8___expand_conv_1_weight = ph['p_getattr_l__self___blocks___8___expand_conv_1_weight']
    p_getattr_l__self___blocks___8___expand_conv_1_bias = ph['p_getattr_l__self___blocks___8___expand_conv_1_bias']
    p_getattr_l__self___blocks___8___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___8___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___8___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___8___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___8___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___8___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___8___project_conv_0_weight = ph['p_getattr_l__self___blocks___8___project_conv_0_weight']
    p_getattr_l__self___blocks___8___project_conv_1_weight = ph['p_getattr_l__self___blocks___8___project_conv_1_weight']
    p_getattr_l__self___blocks___8___project_conv_1_bias = ph['p_getattr_l__self___blocks___8___project_conv_1_bias']
    p_getattr_l__self___blocks___9___expand_conv_0_weight = ph['p_getattr_l__self___blocks___9___expand_conv_0_weight']
    p_getattr_l__self___blocks___9___expand_conv_1_weight = ph['p_getattr_l__self___blocks___9___expand_conv_1_weight']
    p_getattr_l__self___blocks___9___expand_conv_1_bias = ph['p_getattr_l__self___blocks___9___expand_conv_1_bias']
    p_getattr_l__self___blocks___9___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___9___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___9___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___9___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___9___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___9___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___9___project_conv_0_weight = ph['p_getattr_l__self___blocks___9___project_conv_0_weight']
    p_getattr_l__self___blocks___9___project_conv_1_weight = ph['p_getattr_l__self___blocks___9___project_conv_1_weight']
    p_getattr_l__self___blocks___9___project_conv_1_bias = ph['p_getattr_l__self___blocks___9___project_conv_1_bias']
    p_getattr_l__self___blocks___10___expand_conv_0_weight = ph['p_getattr_l__self___blocks___10___expand_conv_0_weight']
    p_getattr_l__self___blocks___10___expand_conv_1_weight = ph['p_getattr_l__self___blocks___10___expand_conv_1_weight']
    p_getattr_l__self___blocks___10___expand_conv_1_bias = ph['p_getattr_l__self___blocks___10___expand_conv_1_bias']
    p_getattr_l__self___blocks___10___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___10___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___10___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___10___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___10___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___10___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___10___project_conv_0_weight = ph['p_getattr_l__self___blocks___10___project_conv_0_weight']
    p_getattr_l__self___blocks___10___project_conv_1_weight = ph['p_getattr_l__self___blocks___10___project_conv_1_weight']
    p_getattr_l__self___blocks___10___project_conv_1_bias = ph['p_getattr_l__self___blocks___10___project_conv_1_bias']
    p_getattr_l__self___blocks___11___expand_conv_0_weight = ph['p_getattr_l__self___blocks___11___expand_conv_0_weight']
    p_getattr_l__self___blocks___11___expand_conv_1_weight = ph['p_getattr_l__self___blocks___11___expand_conv_1_weight']
    p_getattr_l__self___blocks___11___expand_conv_1_bias = ph['p_getattr_l__self___blocks___11___expand_conv_1_bias']
    p_getattr_l__self___blocks___11___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___11___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___11___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___11___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___11___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___11___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___11___project_conv_0_weight = ph['p_getattr_l__self___blocks___11___project_conv_0_weight']
    p_getattr_l__self___blocks___11___project_conv_1_weight = ph['p_getattr_l__self___blocks___11___project_conv_1_weight']
    p_getattr_l__self___blocks___11___project_conv_1_bias = ph['p_getattr_l__self___blocks___11___project_conv_1_bias']
    p_getattr_l__self___blocks___12___expand_conv_0_weight = ph['p_getattr_l__self___blocks___12___expand_conv_0_weight']
    p_getattr_l__self___blocks___12___expand_conv_1_weight = ph['p_getattr_l__self___blocks___12___expand_conv_1_weight']
    p_getattr_l__self___blocks___12___expand_conv_1_bias = ph['p_getattr_l__self___blocks___12___expand_conv_1_bias']
    p_getattr_l__self___blocks___12___depthwise_conv_0_weight = ph['p_getattr_l__self___blocks___12___depthwise_conv_0_weight']
    p_getattr_l__self___blocks___12___depthwise_conv_1_weight = ph['p_getattr_l__self___blocks___12___depthwise_conv_1_weight']
    p_getattr_l__self___blocks___12___depthwise_conv_1_bias = ph['p_getattr_l__self___blocks___12___depthwise_conv_1_bias']
    p_getattr_l__self___blocks___12___project_conv_0_weight = ph['p_getattr_l__self___blocks___12___project_conv_0_weight']
    p_getattr_l__self___blocks___12___project_conv_1_weight = ph['p_getattr_l__self___blocks___12___project_conv_1_weight']
    p_getattr_l__self___blocks___12___project_conv_1_bias = ph['p_getattr_l__self___blocks___12___project_conv_1_bias']
    p_conv2_weight = ph['p_conv2_weight']
    p_bn2_weight = ph['p_bn2_weight']
    p_bn2_bias = ph['p_bn2_bias']
    p_fc_weight = ph['p_fc_weight']
    p_fc_bias = ph['p_fc_bias']
    b_bn1_running_mean = ph['b_bn1_running_mean']
    b_bn1_running_var = ph['b_bn1_running_var']
    b_bn1_num_batches_tracked = ph['b_bn1_num_batches_tracked']
    b_getattr_l__self___blocks___0___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___0___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___0___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___0___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___0___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___0___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___0___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___0___project_conv_1_running_mean']
    b_getattr_l__self___blocks___0___project_conv_1_running_var = ph['b_getattr_l__self___blocks___0___project_conv_1_running_var']
    b_getattr_l__self___blocks___0___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___0___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___1___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___1___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___1___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___1___expand_conv_1_running_var']
    b_getattr_l__self___blocks___1___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___1___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___1___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___1___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___1___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___1___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___1___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___1___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___1___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___1___project_conv_1_running_mean']
    b_getattr_l__self___blocks___1___project_conv_1_running_var = ph['b_getattr_l__self___blocks___1___project_conv_1_running_var']
    b_getattr_l__self___blocks___1___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___1___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___2___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___2___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___2___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___2___expand_conv_1_running_var']
    b_getattr_l__self___blocks___2___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___2___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___2___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___2___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___2___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___2___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___2___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___2___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___2___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___2___project_conv_1_running_mean']
    b_getattr_l__self___blocks___2___project_conv_1_running_var = ph['b_getattr_l__self___blocks___2___project_conv_1_running_var']
    b_getattr_l__self___blocks___2___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___2___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___3___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___3___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___3___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___3___expand_conv_1_running_var']
    b_getattr_l__self___blocks___3___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___3___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___3___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___3___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___3___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___3___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___3___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___3___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___3___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___3___project_conv_1_running_mean']
    b_getattr_l__self___blocks___3___project_conv_1_running_var = ph['b_getattr_l__self___blocks___3___project_conv_1_running_var']
    b_getattr_l__self___blocks___3___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___3___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___4___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___4___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___4___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___4___expand_conv_1_running_var']
    b_getattr_l__self___blocks___4___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___4___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___4___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___4___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___4___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___4___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___4___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___4___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___4___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___4___project_conv_1_running_mean']
    b_getattr_l__self___blocks___4___project_conv_1_running_var = ph['b_getattr_l__self___blocks___4___project_conv_1_running_var']
    b_getattr_l__self___blocks___4___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___4___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___5___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___5___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___5___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___5___expand_conv_1_running_var']
    b_getattr_l__self___blocks___5___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___5___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___5___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___5___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___5___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___5___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___5___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___5___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___5___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___5___project_conv_1_running_mean']
    b_getattr_l__self___blocks___5___project_conv_1_running_var = ph['b_getattr_l__self___blocks___5___project_conv_1_running_var']
    b_getattr_l__self___blocks___5___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___5___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___6___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___6___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___6___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___6___expand_conv_1_running_var']
    b_getattr_l__self___blocks___6___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___6___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___6___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___6___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___6___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___6___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___6___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___6___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___6___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___6___project_conv_1_running_mean']
    b_getattr_l__self___blocks___6___project_conv_1_running_var = ph['b_getattr_l__self___blocks___6___project_conv_1_running_var']
    b_getattr_l__self___blocks___6___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___6___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___7___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___7___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___7___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___7___expand_conv_1_running_var']
    b_getattr_l__self___blocks___7___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___7___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___7___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___7___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___7___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___7___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___7___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___7___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___7___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___7___project_conv_1_running_mean']
    b_getattr_l__self___blocks___7___project_conv_1_running_var = ph['b_getattr_l__self___blocks___7___project_conv_1_running_var']
    b_getattr_l__self___blocks___7___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___7___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___8___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___8___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___8___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___8___expand_conv_1_running_var']
    b_getattr_l__self___blocks___8___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___8___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___8___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___8___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___8___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___8___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___8___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___8___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___8___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___8___project_conv_1_running_mean']
    b_getattr_l__self___blocks___8___project_conv_1_running_var = ph['b_getattr_l__self___blocks___8___project_conv_1_running_var']
    b_getattr_l__self___blocks___8___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___8___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___9___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___9___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___9___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___9___expand_conv_1_running_var']
    b_getattr_l__self___blocks___9___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___9___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___9___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___9___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___9___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___9___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___9___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___9___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___9___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___9___project_conv_1_running_mean']
    b_getattr_l__self___blocks___9___project_conv_1_running_var = ph['b_getattr_l__self___blocks___9___project_conv_1_running_var']
    b_getattr_l__self___blocks___9___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___9___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___10___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___10___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___10___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___10___expand_conv_1_running_var']
    b_getattr_l__self___blocks___10___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___10___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___10___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___10___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___10___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___10___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___10___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___10___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___10___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___10___project_conv_1_running_mean']
    b_getattr_l__self___blocks___10___project_conv_1_running_var = ph['b_getattr_l__self___blocks___10___project_conv_1_running_var']
    b_getattr_l__self___blocks___10___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___10___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___11___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___11___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___11___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___11___expand_conv_1_running_var']
    b_getattr_l__self___blocks___11___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___11___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___11___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___11___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___11___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___11___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___11___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___11___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___11___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___11___project_conv_1_running_mean']
    b_getattr_l__self___blocks___11___project_conv_1_running_var = ph['b_getattr_l__self___blocks___11___project_conv_1_running_var']
    b_getattr_l__self___blocks___11___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___11___project_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___12___expand_conv_1_running_mean = ph['b_getattr_l__self___blocks___12___expand_conv_1_running_mean']
    b_getattr_l__self___blocks___12___expand_conv_1_running_var = ph['b_getattr_l__self___blocks___12___expand_conv_1_running_var']
    b_getattr_l__self___blocks___12___expand_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___12___expand_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___12___depthwise_conv_1_running_mean = ph['b_getattr_l__self___blocks___12___depthwise_conv_1_running_mean']
    b_getattr_l__self___blocks___12___depthwise_conv_1_running_var = ph['b_getattr_l__self___blocks___12___depthwise_conv_1_running_var']
    b_getattr_l__self___blocks___12___depthwise_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___12___depthwise_conv_1_num_batches_tracked']
    b_getattr_l__self___blocks___12___project_conv_1_running_mean = ph['b_getattr_l__self___blocks___12___project_conv_1_running_mean']
    b_getattr_l__self___blocks___12___project_conv_1_running_var = ph['b_getattr_l__self___blocks___12___project_conv_1_running_var']
    b_getattr_l__self___blocks___12___project_conv_1_num_batches_tracked = ph['b_getattr_l__self___blocks___12___project_conv_1_num_batches_tracked']
    b_bn2_running_mean = ph['b_bn2_running_mean']
    b_bn2_running_var = ph['b_bn2_running_var']
    b_bn2_num_batches_tracked = ph['b_bn2_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv1_weight, None, [2, 2], [1, 1])
    add_ = torch.ops.aten.add_.Tensor(b_bn1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_bn1_weight, p_bn1_bias, b_bn1_running_mean, b_bn1_running_var, True, 0.1, 1e-05, True)
    relu = torch.ops.aten.relu.default(batch_norm)
    conv2d_1 = torch.ops.aten.conv2d.default(relu, p_getattr_l__self___blocks___0___depthwise_conv_0_weight, None, [1, 1], [1, 1], [1, 1], 32)
    add__1 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___0___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_getattr_l__self___blocks___0___depthwise_conv_1_weight, p_getattr_l__self___blocks___0___depthwise_conv_1_bias, b_getattr_l__self___blocks___0___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___0___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh_ = torch.ops.aten.hardtanh_.default(batch_norm_1, 0.0, 6.0)
    conv2d_2 = torch.ops.aten.conv2d.default(hardtanh_, p_getattr_l__self___blocks___0___project_conv_0_weight)
    add__2 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___0___project_conv_1_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_getattr_l__self___blocks___0___project_conv_1_weight, p_getattr_l__self___blocks___0___project_conv_1_bias, b_getattr_l__self___blocks___0___project_conv_1_running_mean, b_getattr_l__self___blocks___0___project_conv_1_running_var, True, 0.1, 1e-05, True)
    conv2d_3 = torch.ops.aten.conv2d.default(batch_norm_2, p_getattr_l__self___blocks___1___expand_conv_0_weight)
    add__3 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___1___expand_conv_1_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(conv2d_3, p_getattr_l__self___blocks___1___expand_conv_1_weight, p_getattr_l__self___blocks___1___expand_conv_1_bias, b_getattr_l__self___blocks___1___expand_conv_1_running_mean, b_getattr_l__self___blocks___1___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__1 = torch.ops.aten.hardtanh_.default(batch_norm_3, 0.0, 6.0)
    conv2d_4 = torch.ops.aten.conv2d.default(hardtanh__1, p_getattr_l__self___blocks___1___depthwise_conv_0_weight, None, [2, 2], [1, 1], [1, 1], 96)
    add__4 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___1___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(conv2d_4, p_getattr_l__self___blocks___1___depthwise_conv_1_weight, p_getattr_l__self___blocks___1___depthwise_conv_1_bias, b_getattr_l__self___blocks___1___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___1___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__2 = torch.ops.aten.hardtanh_.default(batch_norm_4, 0.0, 6.0)
    conv2d_5 = torch.ops.aten.conv2d.default(hardtanh__2, p_getattr_l__self___blocks___1___project_conv_0_weight)
    add__5 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___1___project_conv_1_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(conv2d_5, p_getattr_l__self___blocks___1___project_conv_1_weight, p_getattr_l__self___blocks___1___project_conv_1_bias, b_getattr_l__self___blocks___1___project_conv_1_running_mean, b_getattr_l__self___blocks___1___project_conv_1_running_var, True, 0.1, 1e-05, True)
    conv2d_6 = torch.ops.aten.conv2d.default(batch_norm_5, p_getattr_l__self___blocks___2___expand_conv_0_weight)
    add__6 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___2___expand_conv_1_num_batches_tracked, 1)
    batch_norm_6 = torch.ops.aten.batch_norm.default(conv2d_6, p_getattr_l__self___blocks___2___expand_conv_1_weight, p_getattr_l__self___blocks___2___expand_conv_1_bias, b_getattr_l__self___blocks___2___expand_conv_1_running_mean, b_getattr_l__self___blocks___2___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__3 = torch.ops.aten.hardtanh_.default(batch_norm_6, 0.0, 6.0)
    conv2d_7 = torch.ops.aten.conv2d.default(hardtanh__3, p_getattr_l__self___blocks___2___depthwise_conv_0_weight, None, [1, 1], [1, 1], [1, 1], 144)
    add__7 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___2___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_7 = torch.ops.aten.batch_norm.default(conv2d_7, p_getattr_l__self___blocks___2___depthwise_conv_1_weight, p_getattr_l__self___blocks___2___depthwise_conv_1_bias, b_getattr_l__self___blocks___2___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___2___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__4 = torch.ops.aten.hardtanh_.default(batch_norm_7, 0.0, 6.0)
    conv2d_8 = torch.ops.aten.conv2d.default(hardtanh__4, p_getattr_l__self___blocks___2___project_conv_0_weight)
    add__8 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___2___project_conv_1_num_batches_tracked, 1)
    batch_norm_8 = torch.ops.aten.batch_norm.default(conv2d_8, p_getattr_l__self___blocks___2___project_conv_1_weight, p_getattr_l__self___blocks___2___project_conv_1_bias, b_getattr_l__self___blocks___2___project_conv_1_running_mean, b_getattr_l__self___blocks___2___project_conv_1_running_var, True, 0.1, 1e-05, True)
    add__9 = torch.ops.aten.add_.Tensor(batch_norm_8, batch_norm_5)
    conv2d_9 = torch.ops.aten.conv2d.default(add__9, p_getattr_l__self___blocks___3___expand_conv_0_weight)
    add__10 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___3___expand_conv_1_num_batches_tracked, 1)
    batch_norm_9 = torch.ops.aten.batch_norm.default(conv2d_9, p_getattr_l__self___blocks___3___expand_conv_1_weight, p_getattr_l__self___blocks___3___expand_conv_1_bias, b_getattr_l__self___blocks___3___expand_conv_1_running_mean, b_getattr_l__self___blocks___3___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__5 = torch.ops.aten.hardtanh_.default(batch_norm_9, 0.0, 6.0)
    conv2d_10 = torch.ops.aten.conv2d.default(hardtanh__5, p_getattr_l__self___blocks___3___depthwise_conv_0_weight, None, [2, 2], [2, 2], [1, 1], 144)
    add__11 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___3___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_10 = torch.ops.aten.batch_norm.default(conv2d_10, p_getattr_l__self___blocks___3___depthwise_conv_1_weight, p_getattr_l__self___blocks___3___depthwise_conv_1_bias, b_getattr_l__self___blocks___3___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___3___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__6 = torch.ops.aten.hardtanh_.default(batch_norm_10, 0.0, 6.0)
    conv2d_11 = torch.ops.aten.conv2d.default(hardtanh__6, p_getattr_l__self___blocks___3___project_conv_0_weight)
    add__12 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___3___project_conv_1_num_batches_tracked, 1)
    batch_norm_11 = torch.ops.aten.batch_norm.default(conv2d_11, p_getattr_l__self___blocks___3___project_conv_1_weight, p_getattr_l__self___blocks___3___project_conv_1_bias, b_getattr_l__self___blocks___3___project_conv_1_running_mean, b_getattr_l__self___blocks___3___project_conv_1_running_var, True, 0.1, 1e-05, True)
    conv2d_12 = torch.ops.aten.conv2d.default(batch_norm_11, p_getattr_l__self___blocks___4___expand_conv_0_weight)
    add__13 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___4___expand_conv_1_num_batches_tracked, 1)
    batch_norm_12 = torch.ops.aten.batch_norm.default(conv2d_12, p_getattr_l__self___blocks___4___expand_conv_1_weight, p_getattr_l__self___blocks___4___expand_conv_1_bias, b_getattr_l__self___blocks___4___expand_conv_1_running_mean, b_getattr_l__self___blocks___4___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__7 = torch.ops.aten.hardtanh_.default(batch_norm_12, 0.0, 6.0)
    conv2d_13 = torch.ops.aten.conv2d.default(hardtanh__7, p_getattr_l__self___blocks___4___depthwise_conv_0_weight, None, [1, 1], [2, 2], [1, 1], 240)
    add__14 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___4___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_13 = torch.ops.aten.batch_norm.default(conv2d_13, p_getattr_l__self___blocks___4___depthwise_conv_1_weight, p_getattr_l__self___blocks___4___depthwise_conv_1_bias, b_getattr_l__self___blocks___4___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___4___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__8 = torch.ops.aten.hardtanh_.default(batch_norm_13, 0.0, 6.0)
    conv2d_14 = torch.ops.aten.conv2d.default(hardtanh__8, p_getattr_l__self___blocks___4___project_conv_0_weight)
    add__15 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___4___project_conv_1_num_batches_tracked, 1)
    batch_norm_14 = torch.ops.aten.batch_norm.default(conv2d_14, p_getattr_l__self___blocks___4___project_conv_1_weight, p_getattr_l__self___blocks___4___project_conv_1_bias, b_getattr_l__self___blocks___4___project_conv_1_running_mean, b_getattr_l__self___blocks___4___project_conv_1_running_var, True, 0.1, 1e-05, True)
    add__16 = torch.ops.aten.add_.Tensor(batch_norm_14, batch_norm_11)
    conv2d_15 = torch.ops.aten.conv2d.default(add__16, p_getattr_l__self___blocks___5___expand_conv_0_weight)
    add__17 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___5___expand_conv_1_num_batches_tracked, 1)
    batch_norm_15 = torch.ops.aten.batch_norm.default(conv2d_15, p_getattr_l__self___blocks___5___expand_conv_1_weight, p_getattr_l__self___blocks___5___expand_conv_1_bias, b_getattr_l__self___blocks___5___expand_conv_1_running_mean, b_getattr_l__self___blocks___5___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__9 = torch.ops.aten.hardtanh_.default(batch_norm_15, 0.0, 6.0)
    conv2d_16 = torch.ops.aten.conv2d.default(hardtanh__9, p_getattr_l__self___blocks___5___depthwise_conv_0_weight, None, [2, 2], [1, 1], [1, 1], 240)
    add__18 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___5___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_16 = torch.ops.aten.batch_norm.default(conv2d_16, p_getattr_l__self___blocks___5___depthwise_conv_1_weight, p_getattr_l__self___blocks___5___depthwise_conv_1_bias, b_getattr_l__self___blocks___5___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___5___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__10 = torch.ops.aten.hardtanh_.default(batch_norm_16, 0.0, 6.0)
    conv2d_17 = torch.ops.aten.conv2d.default(hardtanh__10, p_getattr_l__self___blocks___5___project_conv_0_weight)
    add__19 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___5___project_conv_1_num_batches_tracked, 1)
    batch_norm_17 = torch.ops.aten.batch_norm.default(conv2d_17, p_getattr_l__self___blocks___5___project_conv_1_weight, p_getattr_l__self___blocks___5___project_conv_1_bias, b_getattr_l__self___blocks___5___project_conv_1_running_mean, b_getattr_l__self___blocks___5___project_conv_1_running_var, True, 0.1, 1e-05, True)
    conv2d_18 = torch.ops.aten.conv2d.default(batch_norm_17, p_getattr_l__self___blocks___6___expand_conv_0_weight)
    add__20 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___6___expand_conv_1_num_batches_tracked, 1)
    batch_norm_18 = torch.ops.aten.batch_norm.default(conv2d_18, p_getattr_l__self___blocks___6___expand_conv_1_weight, p_getattr_l__self___blocks___6___expand_conv_1_bias, b_getattr_l__self___blocks___6___expand_conv_1_running_mean, b_getattr_l__self___blocks___6___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__11 = torch.ops.aten.hardtanh_.default(batch_norm_18, 0.0, 6.0)
    conv2d_19 = torch.ops.aten.conv2d.default(hardtanh__11, p_getattr_l__self___blocks___6___depthwise_conv_0_weight, None, [1, 1], [1, 1], [1, 1], 480)
    add__21 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___6___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_19 = torch.ops.aten.batch_norm.default(conv2d_19, p_getattr_l__self___blocks___6___depthwise_conv_1_weight, p_getattr_l__self___blocks___6___depthwise_conv_1_bias, b_getattr_l__self___blocks___6___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___6___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__12 = torch.ops.aten.hardtanh_.default(batch_norm_19, 0.0, 6.0)
    conv2d_20 = torch.ops.aten.conv2d.default(hardtanh__12, p_getattr_l__self___blocks___6___project_conv_0_weight)
    add__22 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___6___project_conv_1_num_batches_tracked, 1)
    batch_norm_20 = torch.ops.aten.batch_norm.default(conv2d_20, p_getattr_l__self___blocks___6___project_conv_1_weight, p_getattr_l__self___blocks___6___project_conv_1_bias, b_getattr_l__self___blocks___6___project_conv_1_running_mean, b_getattr_l__self___blocks___6___project_conv_1_running_var, True, 0.1, 1e-05, True)
    add__23 = torch.ops.aten.add_.Tensor(batch_norm_20, batch_norm_17)
    conv2d_21 = torch.ops.aten.conv2d.default(add__23, p_getattr_l__self___blocks___7___expand_conv_0_weight)
    add__24 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___7___expand_conv_1_num_batches_tracked, 1)
    batch_norm_21 = torch.ops.aten.batch_norm.default(conv2d_21, p_getattr_l__self___blocks___7___expand_conv_1_weight, p_getattr_l__self___blocks___7___expand_conv_1_bias, b_getattr_l__self___blocks___7___expand_conv_1_running_mean, b_getattr_l__self___blocks___7___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__13 = torch.ops.aten.hardtanh_.default(batch_norm_21, 0.0, 6.0)
    conv2d_22 = torch.ops.aten.conv2d.default(hardtanh__13, p_getattr_l__self___blocks___7___depthwise_conv_0_weight, None, [1, 1], [2, 2], [1, 1], 480)
    add__25 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___7___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_22 = torch.ops.aten.batch_norm.default(conv2d_22, p_getattr_l__self___blocks___7___depthwise_conv_1_weight, p_getattr_l__self___blocks___7___depthwise_conv_1_bias, b_getattr_l__self___blocks___7___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___7___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__14 = torch.ops.aten.hardtanh_.default(batch_norm_22, 0.0, 6.0)
    conv2d_23 = torch.ops.aten.conv2d.default(hardtanh__14, p_getattr_l__self___blocks___7___project_conv_0_weight)
    add__26 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___7___project_conv_1_num_batches_tracked, 1)
    batch_norm_23 = torch.ops.aten.batch_norm.default(conv2d_23, p_getattr_l__self___blocks___7___project_conv_1_weight, p_getattr_l__self___blocks___7___project_conv_1_bias, b_getattr_l__self___blocks___7___project_conv_1_running_mean, b_getattr_l__self___blocks___7___project_conv_1_running_var, True, 0.1, 1e-05, True)
    conv2d_24 = torch.ops.aten.conv2d.default(batch_norm_23, p_getattr_l__self___blocks___8___expand_conv_0_weight)
    add__27 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___8___expand_conv_1_num_batches_tracked, 1)
    batch_norm_24 = torch.ops.aten.batch_norm.default(conv2d_24, p_getattr_l__self___blocks___8___expand_conv_1_weight, p_getattr_l__self___blocks___8___expand_conv_1_bias, b_getattr_l__self___blocks___8___expand_conv_1_running_mean, b_getattr_l__self___blocks___8___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__15 = torch.ops.aten.hardtanh_.default(batch_norm_24, 0.0, 6.0)
    conv2d_25 = torch.ops.aten.conv2d.default(hardtanh__15, p_getattr_l__self___blocks___8___depthwise_conv_0_weight, None, [1, 1], [2, 2], [1, 1], 672)
    add__28 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___8___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_25 = torch.ops.aten.batch_norm.default(conv2d_25, p_getattr_l__self___blocks___8___depthwise_conv_1_weight, p_getattr_l__self___blocks___8___depthwise_conv_1_bias, b_getattr_l__self___blocks___8___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___8___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__16 = torch.ops.aten.hardtanh_.default(batch_norm_25, 0.0, 6.0)
    conv2d_26 = torch.ops.aten.conv2d.default(hardtanh__16, p_getattr_l__self___blocks___8___project_conv_0_weight)
    add__29 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___8___project_conv_1_num_batches_tracked, 1)
    batch_norm_26 = torch.ops.aten.batch_norm.default(conv2d_26, p_getattr_l__self___blocks___8___project_conv_1_weight, p_getattr_l__self___blocks___8___project_conv_1_bias, b_getattr_l__self___blocks___8___project_conv_1_running_mean, b_getattr_l__self___blocks___8___project_conv_1_running_var, True, 0.1, 1e-05, True)
    add__30 = torch.ops.aten.add_.Tensor(batch_norm_26, batch_norm_23)
    conv2d_27 = torch.ops.aten.conv2d.default(add__30, p_getattr_l__self___blocks___9___expand_conv_0_weight)
    add__31 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___9___expand_conv_1_num_batches_tracked, 1)
    batch_norm_27 = torch.ops.aten.batch_norm.default(conv2d_27, p_getattr_l__self___blocks___9___expand_conv_1_weight, p_getattr_l__self___blocks___9___expand_conv_1_bias, b_getattr_l__self___blocks___9___expand_conv_1_running_mean, b_getattr_l__self___blocks___9___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__17 = torch.ops.aten.hardtanh_.default(batch_norm_27, 0.0, 6.0)
    conv2d_28 = torch.ops.aten.conv2d.default(hardtanh__17, p_getattr_l__self___blocks___9___depthwise_conv_0_weight, None, [2, 2], [2, 2], [1, 1], 672)
    add__32 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___9___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_28 = torch.ops.aten.batch_norm.default(conv2d_28, p_getattr_l__self___blocks___9___depthwise_conv_1_weight, p_getattr_l__self___blocks___9___depthwise_conv_1_bias, b_getattr_l__self___blocks___9___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___9___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__18 = torch.ops.aten.hardtanh_.default(batch_norm_28, 0.0, 6.0)
    conv2d_29 = torch.ops.aten.conv2d.default(hardtanh__18, p_getattr_l__self___blocks___9___project_conv_0_weight)
    add__33 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___9___project_conv_1_num_batches_tracked, 1)
    batch_norm_29 = torch.ops.aten.batch_norm.default(conv2d_29, p_getattr_l__self___blocks___9___project_conv_1_weight, p_getattr_l__self___blocks___9___project_conv_1_bias, b_getattr_l__self___blocks___9___project_conv_1_running_mean, b_getattr_l__self___blocks___9___project_conv_1_running_var, True, 0.1, 1e-05, True)
    conv2d_30 = torch.ops.aten.conv2d.default(batch_norm_29, p_getattr_l__self___blocks___10___expand_conv_0_weight)
    add__34 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___10___expand_conv_1_num_batches_tracked, 1)
    batch_norm_30 = torch.ops.aten.batch_norm.default(conv2d_30, p_getattr_l__self___blocks___10___expand_conv_1_weight, p_getattr_l__self___blocks___10___expand_conv_1_bias, b_getattr_l__self___blocks___10___expand_conv_1_running_mean, b_getattr_l__self___blocks___10___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__19 = torch.ops.aten.hardtanh_.default(batch_norm_30, 0.0, 6.0)
    conv2d_31 = torch.ops.aten.conv2d.default(hardtanh__19, p_getattr_l__self___blocks___10___depthwise_conv_0_weight, None, [1, 1], [2, 2], [1, 1], 1152)
    add__35 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___10___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_31 = torch.ops.aten.batch_norm.default(conv2d_31, p_getattr_l__self___blocks___10___depthwise_conv_1_weight, p_getattr_l__self___blocks___10___depthwise_conv_1_bias, b_getattr_l__self___blocks___10___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___10___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__20 = torch.ops.aten.hardtanh_.default(batch_norm_31, 0.0, 6.0)
    conv2d_32 = torch.ops.aten.conv2d.default(hardtanh__20, p_getattr_l__self___blocks___10___project_conv_0_weight)
    add__36 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___10___project_conv_1_num_batches_tracked, 1)
    batch_norm_32 = torch.ops.aten.batch_norm.default(conv2d_32, p_getattr_l__self___blocks___10___project_conv_1_weight, p_getattr_l__self___blocks___10___project_conv_1_bias, b_getattr_l__self___blocks___10___project_conv_1_running_mean, b_getattr_l__self___blocks___10___project_conv_1_running_var, True, 0.1, 1e-05, True)
    add__37 = torch.ops.aten.add_.Tensor(batch_norm_32, batch_norm_29)
    conv2d_33 = torch.ops.aten.conv2d.default(add__37, p_getattr_l__self___blocks___11___expand_conv_0_weight)
    add__38 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___11___expand_conv_1_num_batches_tracked, 1)
    batch_norm_33 = torch.ops.aten.batch_norm.default(conv2d_33, p_getattr_l__self___blocks___11___expand_conv_1_weight, p_getattr_l__self___blocks___11___expand_conv_1_bias, b_getattr_l__self___blocks___11___expand_conv_1_running_mean, b_getattr_l__self___blocks___11___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__21 = torch.ops.aten.hardtanh_.default(batch_norm_33, 0.0, 6.0)
    conv2d_34 = torch.ops.aten.conv2d.default(hardtanh__21, p_getattr_l__self___blocks___11___depthwise_conv_0_weight, None, [1, 1], [2, 2], [1, 1], 1152)
    add__39 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___11___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_34 = torch.ops.aten.batch_norm.default(conv2d_34, p_getattr_l__self___blocks___11___depthwise_conv_1_weight, p_getattr_l__self___blocks___11___depthwise_conv_1_bias, b_getattr_l__self___blocks___11___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___11___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__22 = torch.ops.aten.hardtanh_.default(batch_norm_34, 0.0, 6.0)
    conv2d_35 = torch.ops.aten.conv2d.default(hardtanh__22, p_getattr_l__self___blocks___11___project_conv_0_weight)
    add__40 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___11___project_conv_1_num_batches_tracked, 1)
    batch_norm_35 = torch.ops.aten.batch_norm.default(conv2d_35, p_getattr_l__self___blocks___11___project_conv_1_weight, p_getattr_l__self___blocks___11___project_conv_1_bias, b_getattr_l__self___blocks___11___project_conv_1_running_mean, b_getattr_l__self___blocks___11___project_conv_1_running_var, True, 0.1, 1e-05, True)
    add__41 = torch.ops.aten.add_.Tensor(batch_norm_35, add__37)
    conv2d_36 = torch.ops.aten.conv2d.default(add__41, p_getattr_l__self___blocks___12___expand_conv_0_weight)
    add__42 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___12___expand_conv_1_num_batches_tracked, 1)
    batch_norm_36 = torch.ops.aten.batch_norm.default(conv2d_36, p_getattr_l__self___blocks___12___expand_conv_1_weight, p_getattr_l__self___blocks___12___expand_conv_1_bias, b_getattr_l__self___blocks___12___expand_conv_1_running_mean, b_getattr_l__self___blocks___12___expand_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__23 = torch.ops.aten.hardtanh_.default(batch_norm_36, 0.0, 6.0)
    conv2d_37 = torch.ops.aten.conv2d.default(hardtanh__23, p_getattr_l__self___blocks___12___depthwise_conv_0_weight, None, [1, 1], [1, 1], [1, 1], 1152)
    add__43 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___12___depthwise_conv_1_num_batches_tracked, 1)
    batch_norm_37 = torch.ops.aten.batch_norm.default(conv2d_37, p_getattr_l__self___blocks___12___depthwise_conv_1_weight, p_getattr_l__self___blocks___12___depthwise_conv_1_bias, b_getattr_l__self___blocks___12___depthwise_conv_1_running_mean, b_getattr_l__self___blocks___12___depthwise_conv_1_running_var, True, 0.1, 1e-05, True)
    hardtanh__24 = torch.ops.aten.hardtanh_.default(batch_norm_37, 0.0, 6.0)
    conv2d_38 = torch.ops.aten.conv2d.default(hardtanh__24, p_getattr_l__self___blocks___12___project_conv_0_weight)
    add__44 = torch.ops.aten.add_.Tensor(b_getattr_l__self___blocks___12___project_conv_1_num_batches_tracked, 1)
    batch_norm_38 = torch.ops.aten.batch_norm.default(conv2d_38, p_getattr_l__self___blocks___12___project_conv_1_weight, p_getattr_l__self___blocks___12___project_conv_1_bias, b_getattr_l__self___blocks___12___project_conv_1_running_mean, b_getattr_l__self___blocks___12___project_conv_1_running_var, True, 0.1, 1e-05, True)
    conv2d_39 = torch.ops.aten.conv2d.default(batch_norm_38, p_conv2_weight)
    add__45 = torch.ops.aten.add_.Tensor(b_bn2_num_batches_tracked, 1)
    batch_norm_39 = torch.ops.aten.batch_norm.default(conv2d_39, p_bn2_weight, p_bn2_bias, b_bn2_running_mean, b_bn2_running_var, True, 0.1, 1e-05, True)
    relu_1 = torch.ops.aten.relu.default(batch_norm_39)
    adaptive_avg_pool2d = torch.ops.aten.adaptive_avg_pool2d.default(relu_1, [1, 1])
    view = torch.ops.aten.view.default(adaptive_avg_pool2d, [10, -1])
    linear = torch.ops.aten.linear.default(view, p_fc_weight, p_fc_bias)
    return (linear,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, num_classes=1000):
            """
            EfficientNetB0 architecture implementation in PyTorch.

            :param num_classes: The number of output classes (default is 1000 for ImageNet).
            """
            super(Model, self).__init__()
        
            # Initial convolutional layer
            self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(32)
        
            # MBConv blocks
            self.blocks = nn.Sequential(
                # MBConv1 (32, 16, 1, 1)
                MBConv(32, 16, kernel_size=3, stride=1, expand_ratio=1),
                # MBConv6 (16, 24, 2, 6)
                MBConv(16, 24, kernel_size=3, stride=2, expand_ratio=6),
                # MBConv6 (24, 24, 1, 6)
                MBConv(24, 24, kernel_size=3, stride=1, expand_ratio=6),
                # MBConv6 (24, 40, 2, 6)
                MBConv(24, 40, kernel_size=5, stride=2, expand_ratio=6),
                # MBConv6 (40, 40, 1, 6)
                MBConv(40, 40, kernel_size=5, stride=1, expand_ratio=6),
                # MBConv6 (40, 80, 2, 6)
                MBConv(40, 80, kernel_size=3, stride=2, expand_ratio=6),
                # MBConv6 (80, 80, 1, 6)
                MBConv(80, 80, kernel_size=3, stride=1, expand_ratio=6),
                # MBConv6 (80, 112, 1, 6)
                MBConv(80, 112, kernel_size=5, stride=1, expand_ratio=6),
                # MBConv6 (112, 112, 1, 6)
                MBConv(112, 112, kernel_size=5, stride=1, expand_ratio=6),
                # MBConv6 (112, 192, 2, 6)
                MBConv(112, 192, kernel_size=5, stride=2, expand_ratio=6),
                # MBConv6 (192, 192, 1, 6)
                MBConv(192, 192, kernel_size=5, stride=1, expand_ratio=6),
                # MBConv6 (192, 192, 1, 6)
                MBConv(192, 192, kernel_size=5, stride=1, expand_ratio=6),
                # MBConv6 (192, 320, 1, 6)
                MBConv(192, 320, kernel_size=3, stride=1, expand_ratio=6)
            )
        
            # Final convolutional layer
            self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False)
            self.bn2 = nn.BatchNorm2d(1280)
        
            # Fully connected layer
            self.fc = nn.Linear(1280, num_classes)
    
        def forward(self, x):
            """
            Forward pass of the EfficientNetB0 model.

            :param x: The input tensor, shape (batch_size, 3, 224, 224)
            :return: The output tensor, shape (batch_size, num_classes)
            """
            x = F.relu(self.bn1(self.conv1(x)))
            x = self.blocks(x)
            x = F.relu(self.bn2(self.conv2(x)))
            x = F.adaptive_avg_pool2d(x, (1, 1))
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x

    class MBConv(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
            """
            MBConv block implementation.

            :param in_channels: Number of input channels.
            :param out_channels: Number of output channels.
            :param kernel_size: Kernel size for the depthwise convolution.
            :param stride: Stride for the depthwise convolution.
            :param expand_ratio: Expansion ratio for the intermediate channels.
            """
            super(MBConv, self).__init__()
        
            self.use_residual = (stride == 1 and in_channels == out_channels)
            hidden_dim = in_channels * expand_ratio
        
            if expand_ratio != 1:
                self.expand_conv = nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True)
                )
        
            self.depthwise_conv = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, padding=(kernel_size-1)//2, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            )
        
            self.project_conv = nn.Sequential(
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
        def forward(self, x):
            """
            Forward pass of the MBConv block.

            :param x: The input tensor, shape (batch_size, in_channels, H, W)
            :return: The output tensor, shape (batch_size, out_channels, H', W')
            """
            identity = x
        
            if hasattr(self, 'expand_conv'):
                x = self.expand_conv(x)
        
            x = self.depthwise_conv(x)
            x = self.project_conv(x)
        
            if self.use_residual:
                x += identity
        
            return x

    # Test code
    batch_size = 10
    num_classes = 1000

    def get_inputs():
        return [torch.rand(batch_size, 3, 224, 224)]

    def get_init_inputs():
        return [num_classes]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)