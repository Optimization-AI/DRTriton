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
    _param_map = {'p_conv1_weight': 'conv1.weight', 'p_bn1_weight': 'bn1.weight', 'p_bn1_bias': 'bn1.bias', 'p_getattr_l__self___stage2___0___conv1_weight': 'stage2.0.conv1.weight', 'p_getattr_l__self___stage2___0___bn1_weight': 'stage2.0.bn1.weight', 'p_getattr_l__self___stage2___0___bn1_bias': 'stage2.0.bn1.bias', 'p_getattr_l__self___stage2___0___conv2_weight': 'stage2.0.conv2.weight', 'p_getattr_l__self___stage2___0___bn2_weight': 'stage2.0.bn2.weight', 'p_getattr_l__self___stage2___0___bn2_bias': 'stage2.0.bn2.bias', 'p_getattr_l__self___stage2___0___conv3_weight': 'stage2.0.conv3.weight', 'p_getattr_l__self___stage2___0___bn3_weight': 'stage2.0.bn3.weight', 'p_getattr_l__self___stage2___0___bn3_bias': 'stage2.0.bn3.bias', 'p_getattr_l__self___stage2___0___shortcut_0_weight': 'stage2.0.shortcut.0.weight', 'p_getattr_l__self___stage2___0___shortcut_1_weight': 'stage2.0.shortcut.1.weight', 'p_getattr_l__self___stage2___0___shortcut_1_bias': 'stage2.0.shortcut.1.bias', 'p_getattr_l__self___stage2___1___conv1_weight': 'stage2.1.conv1.weight', 'p_getattr_l__self___stage2___1___bn1_weight': 'stage2.1.bn1.weight', 'p_getattr_l__self___stage2___1___bn1_bias': 'stage2.1.bn1.bias', 'p_getattr_l__self___stage2___1___conv2_weight': 'stage2.1.conv2.weight', 'p_getattr_l__self___stage2___1___bn2_weight': 'stage2.1.bn2.weight', 'p_getattr_l__self___stage2___1___bn2_bias': 'stage2.1.bn2.bias', 'p_getattr_l__self___stage2___1___conv3_weight': 'stage2.1.conv3.weight', 'p_getattr_l__self___stage2___1___bn3_weight': 'stage2.1.bn3.weight', 'p_getattr_l__self___stage2___1___bn3_bias': 'stage2.1.bn3.bias', 'p_getattr_l__self___stage2___2___conv1_weight': 'stage2.2.conv1.weight', 'p_getattr_l__self___stage2___2___bn1_weight': 'stage2.2.bn1.weight', 'p_getattr_l__self___stage2___2___bn1_bias': 'stage2.2.bn1.bias', 'p_getattr_l__self___stage2___2___conv2_weight': 'stage2.2.conv2.weight', 'p_getattr_l__self___stage2___2___bn2_weight': 'stage2.2.bn2.weight', 'p_getattr_l__self___stage2___2___bn2_bias': 'stage2.2.bn2.bias', 'p_getattr_l__self___stage2___2___conv3_weight': 'stage2.2.conv3.weight', 'p_getattr_l__self___stage2___2___bn3_weight': 'stage2.2.bn3.weight', 'p_getattr_l__self___stage2___2___bn3_bias': 'stage2.2.bn3.bias', 'p_getattr_l__self___stage3___0___conv1_weight': 'stage3.0.conv1.weight', 'p_getattr_l__self___stage3___0___bn1_weight': 'stage3.0.bn1.weight', 'p_getattr_l__self___stage3___0___bn1_bias': 'stage3.0.bn1.bias', 'p_getattr_l__self___stage3___0___conv2_weight': 'stage3.0.conv2.weight', 'p_getattr_l__self___stage3___0___bn2_weight': 'stage3.0.bn2.weight', 'p_getattr_l__self___stage3___0___bn2_bias': 'stage3.0.bn2.bias', 'p_getattr_l__self___stage3___0___conv3_weight': 'stage3.0.conv3.weight', 'p_getattr_l__self___stage3___0___bn3_weight': 'stage3.0.bn3.weight', 'p_getattr_l__self___stage3___0___bn3_bias': 'stage3.0.bn3.bias', 'p_getattr_l__self___stage3___0___shortcut_0_weight': 'stage3.0.shortcut.0.weight', 'p_getattr_l__self___stage3___0___shortcut_1_weight': 'stage3.0.shortcut.1.weight', 'p_getattr_l__self___stage3___0___shortcut_1_bias': 'stage3.0.shortcut.1.bias', 'p_getattr_l__self___stage3___1___conv1_weight': 'stage3.1.conv1.weight', 'p_getattr_l__self___stage3___1___bn1_weight': 'stage3.1.bn1.weight', 'p_getattr_l__self___stage3___1___bn1_bias': 'stage3.1.bn1.bias', 'p_getattr_l__self___stage3___1___conv2_weight': 'stage3.1.conv2.weight', 'p_getattr_l__self___stage3___1___bn2_weight': 'stage3.1.bn2.weight', 'p_getattr_l__self___stage3___1___bn2_bias': 'stage3.1.bn2.bias', 'p_getattr_l__self___stage3___1___conv3_weight': 'stage3.1.conv3.weight', 'p_getattr_l__self___stage3___1___bn3_weight': 'stage3.1.bn3.weight', 'p_getattr_l__self___stage3___1___bn3_bias': 'stage3.1.bn3.bias', 'p_getattr_l__self___stage3___2___conv1_weight': 'stage3.2.conv1.weight', 'p_getattr_l__self___stage3___2___bn1_weight': 'stage3.2.bn1.weight', 'p_getattr_l__self___stage3___2___bn1_bias': 'stage3.2.bn1.bias', 'p_getattr_l__self___stage3___2___conv2_weight': 'stage3.2.conv2.weight', 'p_getattr_l__self___stage3___2___bn2_weight': 'stage3.2.bn2.weight', 'p_getattr_l__self___stage3___2___bn2_bias': 'stage3.2.bn2.bias', 'p_getattr_l__self___stage3___2___conv3_weight': 'stage3.2.conv3.weight', 'p_getattr_l__self___stage3___2___bn3_weight': 'stage3.2.bn3.weight', 'p_getattr_l__self___stage3___2___bn3_bias': 'stage3.2.bn3.bias', 'p_getattr_l__self___stage3___3___conv1_weight': 'stage3.3.conv1.weight', 'p_getattr_l__self___stage3___3___bn1_weight': 'stage3.3.bn1.weight', 'p_getattr_l__self___stage3___3___bn1_bias': 'stage3.3.bn1.bias', 'p_getattr_l__self___stage3___3___conv2_weight': 'stage3.3.conv2.weight', 'p_getattr_l__self___stage3___3___bn2_weight': 'stage3.3.bn2.weight', 'p_getattr_l__self___stage3___3___bn2_bias': 'stage3.3.bn2.bias', 'p_getattr_l__self___stage3___3___conv3_weight': 'stage3.3.conv3.weight', 'p_getattr_l__self___stage3___3___bn3_weight': 'stage3.3.bn3.weight', 'p_getattr_l__self___stage3___3___bn3_bias': 'stage3.3.bn3.bias', 'p_getattr_l__self___stage3___4___conv1_weight': 'stage3.4.conv1.weight', 'p_getattr_l__self___stage3___4___bn1_weight': 'stage3.4.bn1.weight', 'p_getattr_l__self___stage3___4___bn1_bias': 'stage3.4.bn1.bias', 'p_getattr_l__self___stage3___4___conv2_weight': 'stage3.4.conv2.weight', 'p_getattr_l__self___stage3___4___bn2_weight': 'stage3.4.bn2.weight', 'p_getattr_l__self___stage3___4___bn2_bias': 'stage3.4.bn2.bias', 'p_getattr_l__self___stage3___4___conv3_weight': 'stage3.4.conv3.weight', 'p_getattr_l__self___stage3___4___bn3_weight': 'stage3.4.bn3.weight', 'p_getattr_l__self___stage3___4___bn3_bias': 'stage3.4.bn3.bias', 'p_getattr_l__self___stage3___5___conv1_weight': 'stage3.5.conv1.weight', 'p_getattr_l__self___stage3___5___bn1_weight': 'stage3.5.bn1.weight', 'p_getattr_l__self___stage3___5___bn1_bias': 'stage3.5.bn1.bias', 'p_getattr_l__self___stage3___5___conv2_weight': 'stage3.5.conv2.weight', 'p_getattr_l__self___stage3___5___bn2_weight': 'stage3.5.bn2.weight', 'p_getattr_l__self___stage3___5___bn2_bias': 'stage3.5.bn2.bias', 'p_getattr_l__self___stage3___5___conv3_weight': 'stage3.5.conv3.weight', 'p_getattr_l__self___stage3___5___bn3_weight': 'stage3.5.bn3.weight', 'p_getattr_l__self___stage3___5___bn3_bias': 'stage3.5.bn3.bias', 'p_getattr_l__self___stage3___6___conv1_weight': 'stage3.6.conv1.weight', 'p_getattr_l__self___stage3___6___bn1_weight': 'stage3.6.bn1.weight', 'p_getattr_l__self___stage3___6___bn1_bias': 'stage3.6.bn1.bias', 'p_getattr_l__self___stage3___6___conv2_weight': 'stage3.6.conv2.weight', 'p_getattr_l__self___stage3___6___bn2_weight': 'stage3.6.bn2.weight', 'p_getattr_l__self___stage3___6___bn2_bias': 'stage3.6.bn2.bias', 'p_getattr_l__self___stage3___6___conv3_weight': 'stage3.6.conv3.weight', 'p_getattr_l__self___stage3___6___bn3_weight': 'stage3.6.bn3.weight', 'p_getattr_l__self___stage3___6___bn3_bias': 'stage3.6.bn3.bias', 'p_getattr_l__self___stage4___0___conv1_weight': 'stage4.0.conv1.weight', 'p_getattr_l__self___stage4___0___bn1_weight': 'stage4.0.bn1.weight', 'p_getattr_l__self___stage4___0___bn1_bias': 'stage4.0.bn1.bias', 'p_getattr_l__self___stage4___0___conv2_weight': 'stage4.0.conv2.weight', 'p_getattr_l__self___stage4___0___bn2_weight': 'stage4.0.bn2.weight', 'p_getattr_l__self___stage4___0___bn2_bias': 'stage4.0.bn2.bias', 'p_getattr_l__self___stage4___0___conv3_weight': 'stage4.0.conv3.weight', 'p_getattr_l__self___stage4___0___bn3_weight': 'stage4.0.bn3.weight', 'p_getattr_l__self___stage4___0___bn3_bias': 'stage4.0.bn3.bias', 'p_getattr_l__self___stage4___0___shortcut_0_weight': 'stage4.0.shortcut.0.weight', 'p_getattr_l__self___stage4___0___shortcut_1_weight': 'stage4.0.shortcut.1.weight', 'p_getattr_l__self___stage4___0___shortcut_1_bias': 'stage4.0.shortcut.1.bias', 'p_getattr_l__self___stage4___1___conv1_weight': 'stage4.1.conv1.weight', 'p_getattr_l__self___stage4___1___bn1_weight': 'stage4.1.bn1.weight', 'p_getattr_l__self___stage4___1___bn1_bias': 'stage4.1.bn1.bias', 'p_getattr_l__self___stage4___1___conv2_weight': 'stage4.1.conv2.weight', 'p_getattr_l__self___stage4___1___bn2_weight': 'stage4.1.bn2.weight', 'p_getattr_l__self___stage4___1___bn2_bias': 'stage4.1.bn2.bias', 'p_getattr_l__self___stage4___1___conv3_weight': 'stage4.1.conv3.weight', 'p_getattr_l__self___stage4___1___bn3_weight': 'stage4.1.bn3.weight', 'p_getattr_l__self___stage4___1___bn3_bias': 'stage4.1.bn3.bias', 'p_getattr_l__self___stage4___2___conv1_weight': 'stage4.2.conv1.weight', 'p_getattr_l__self___stage4___2___bn1_weight': 'stage4.2.bn1.weight', 'p_getattr_l__self___stage4___2___bn1_bias': 'stage4.2.bn1.bias', 'p_getattr_l__self___stage4___2___conv2_weight': 'stage4.2.conv2.weight', 'p_getattr_l__self___stage4___2___bn2_weight': 'stage4.2.bn2.weight', 'p_getattr_l__self___stage4___2___bn2_bias': 'stage4.2.bn2.bias', 'p_getattr_l__self___stage4___2___conv3_weight': 'stage4.2.conv3.weight', 'p_getattr_l__self___stage4___2___bn3_weight': 'stage4.2.bn3.weight', 'p_getattr_l__self___stage4___2___bn3_bias': 'stage4.2.bn3.bias', 'p_conv5_weight': 'conv5.weight', 'p_bn5_weight': 'bn5.weight', 'p_bn5_bias': 'bn5.bias', 'p_fc_weight': 'fc.weight', 'p_fc_bias': 'fc.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_bn1_running_mean': 'bn1.running_mean', 'b_bn1_running_var': 'bn1.running_var', 'b_bn1_num_batches_tracked': 'bn1.num_batches_tracked', 'b_getattr_l__self___stage2___0___bn1_running_mean': 'stage2.0.bn1.running_mean', 'b_getattr_l__self___stage2___0___bn1_running_var': 'stage2.0.bn1.running_var', 'b_getattr_l__self___stage2___0___bn1_num_batches_tracked': 'stage2.0.bn1.num_batches_tracked', 'b_getattr_l__self___stage2___0___bn2_running_mean': 'stage2.0.bn2.running_mean', 'b_getattr_l__self___stage2___0___bn2_running_var': 'stage2.0.bn2.running_var', 'b_getattr_l__self___stage2___0___bn2_num_batches_tracked': 'stage2.0.bn2.num_batches_tracked', 'b_getattr_l__self___stage2___0___bn3_running_mean': 'stage2.0.bn3.running_mean', 'b_getattr_l__self___stage2___0___bn3_running_var': 'stage2.0.bn3.running_var', 'b_getattr_l__self___stage2___0___bn3_num_batches_tracked': 'stage2.0.bn3.num_batches_tracked', 'b_getattr_l__self___stage2___0___shortcut_1_running_mean': 'stage2.0.shortcut.1.running_mean', 'b_getattr_l__self___stage2___0___shortcut_1_running_var': 'stage2.0.shortcut.1.running_var', 'b_getattr_l__self___stage2___0___shortcut_1_num_batches_tracked': 'stage2.0.shortcut.1.num_batches_tracked', 'b_getattr_l__self___stage2___1___bn1_running_mean': 'stage2.1.bn1.running_mean', 'b_getattr_l__self___stage2___1___bn1_running_var': 'stage2.1.bn1.running_var', 'b_getattr_l__self___stage2___1___bn1_num_batches_tracked': 'stage2.1.bn1.num_batches_tracked', 'b_getattr_l__self___stage2___1___bn2_running_mean': 'stage2.1.bn2.running_mean', 'b_getattr_l__self___stage2___1___bn2_running_var': 'stage2.1.bn2.running_var', 'b_getattr_l__self___stage2___1___bn2_num_batches_tracked': 'stage2.1.bn2.num_batches_tracked', 'b_getattr_l__self___stage2___1___bn3_running_mean': 'stage2.1.bn3.running_mean', 'b_getattr_l__self___stage2___1___bn3_running_var': 'stage2.1.bn3.running_var', 'b_getattr_l__self___stage2___1___bn3_num_batches_tracked': 'stage2.1.bn3.num_batches_tracked', 'b_getattr_l__self___stage2___2___bn1_running_mean': 'stage2.2.bn1.running_mean', 'b_getattr_l__self___stage2___2___bn1_running_var': 'stage2.2.bn1.running_var', 'b_getattr_l__self___stage2___2___bn1_num_batches_tracked': 'stage2.2.bn1.num_batches_tracked', 'b_getattr_l__self___stage2___2___bn2_running_mean': 'stage2.2.bn2.running_mean', 'b_getattr_l__self___stage2___2___bn2_running_var': 'stage2.2.bn2.running_var', 'b_getattr_l__self___stage2___2___bn2_num_batches_tracked': 'stage2.2.bn2.num_batches_tracked', 'b_getattr_l__self___stage2___2___bn3_running_mean': 'stage2.2.bn3.running_mean', 'b_getattr_l__self___stage2___2___bn3_running_var': 'stage2.2.bn3.running_var', 'b_getattr_l__self___stage2___2___bn3_num_batches_tracked': 'stage2.2.bn3.num_batches_tracked', 'b_getattr_l__self___stage3___0___bn1_running_mean': 'stage3.0.bn1.running_mean', 'b_getattr_l__self___stage3___0___bn1_running_var': 'stage3.0.bn1.running_var', 'b_getattr_l__self___stage3___0___bn1_num_batches_tracked': 'stage3.0.bn1.num_batches_tracked', 'b_getattr_l__self___stage3___0___bn2_running_mean': 'stage3.0.bn2.running_mean', 'b_getattr_l__self___stage3___0___bn2_running_var': 'stage3.0.bn2.running_var', 'b_getattr_l__self___stage3___0___bn2_num_batches_tracked': 'stage3.0.bn2.num_batches_tracked', 'b_getattr_l__self___stage3___0___bn3_running_mean': 'stage3.0.bn3.running_mean', 'b_getattr_l__self___stage3___0___bn3_running_var': 'stage3.0.bn3.running_var', 'b_getattr_l__self___stage3___0___bn3_num_batches_tracked': 'stage3.0.bn3.num_batches_tracked', 'b_getattr_l__self___stage3___0___shortcut_1_running_mean': 'stage3.0.shortcut.1.running_mean', 'b_getattr_l__self___stage3___0___shortcut_1_running_var': 'stage3.0.shortcut.1.running_var', 'b_getattr_l__self___stage3___0___shortcut_1_num_batches_tracked': 'stage3.0.shortcut.1.num_batches_tracked', 'b_getattr_l__self___stage3___1___bn1_running_mean': 'stage3.1.bn1.running_mean', 'b_getattr_l__self___stage3___1___bn1_running_var': 'stage3.1.bn1.running_var', 'b_getattr_l__self___stage3___1___bn1_num_batches_tracked': 'stage3.1.bn1.num_batches_tracked', 'b_getattr_l__self___stage3___1___bn2_running_mean': 'stage3.1.bn2.running_mean', 'b_getattr_l__self___stage3___1___bn2_running_var': 'stage3.1.bn2.running_var', 'b_getattr_l__self___stage3___1___bn2_num_batches_tracked': 'stage3.1.bn2.num_batches_tracked', 'b_getattr_l__self___stage3___1___bn3_running_mean': 'stage3.1.bn3.running_mean', 'b_getattr_l__self___stage3___1___bn3_running_var': 'stage3.1.bn3.running_var', 'b_getattr_l__self___stage3___1___bn3_num_batches_tracked': 'stage3.1.bn3.num_batches_tracked', 'b_getattr_l__self___stage3___2___bn1_running_mean': 'stage3.2.bn1.running_mean', 'b_getattr_l__self___stage3___2___bn1_running_var': 'stage3.2.bn1.running_var', 'b_getattr_l__self___stage3___2___bn1_num_batches_tracked': 'stage3.2.bn1.num_batches_tracked', 'b_getattr_l__self___stage3___2___bn2_running_mean': 'stage3.2.bn2.running_mean', 'b_getattr_l__self___stage3___2___bn2_running_var': 'stage3.2.bn2.running_var', 'b_getattr_l__self___stage3___2___bn2_num_batches_tracked': 'stage3.2.bn2.num_batches_tracked', 'b_getattr_l__self___stage3___2___bn3_running_mean': 'stage3.2.bn3.running_mean', 'b_getattr_l__self___stage3___2___bn3_running_var': 'stage3.2.bn3.running_var', 'b_getattr_l__self___stage3___2___bn3_num_batches_tracked': 'stage3.2.bn3.num_batches_tracked', 'b_getattr_l__self___stage3___3___bn1_running_mean': 'stage3.3.bn1.running_mean', 'b_getattr_l__self___stage3___3___bn1_running_var': 'stage3.3.bn1.running_var', 'b_getattr_l__self___stage3___3___bn1_num_batches_tracked': 'stage3.3.bn1.num_batches_tracked', 'b_getattr_l__self___stage3___3___bn2_running_mean': 'stage3.3.bn2.running_mean', 'b_getattr_l__self___stage3___3___bn2_running_var': 'stage3.3.bn2.running_var', 'b_getattr_l__self___stage3___3___bn2_num_batches_tracked': 'stage3.3.bn2.num_batches_tracked', 'b_getattr_l__self___stage3___3___bn3_running_mean': 'stage3.3.bn3.running_mean', 'b_getattr_l__self___stage3___3___bn3_running_var': 'stage3.3.bn3.running_var', 'b_getattr_l__self___stage3___3___bn3_num_batches_tracked': 'stage3.3.bn3.num_batches_tracked', 'b_getattr_l__self___stage3___4___bn1_running_mean': 'stage3.4.bn1.running_mean', 'b_getattr_l__self___stage3___4___bn1_running_var': 'stage3.4.bn1.running_var', 'b_getattr_l__self___stage3___4___bn1_num_batches_tracked': 'stage3.4.bn1.num_batches_tracked', 'b_getattr_l__self___stage3___4___bn2_running_mean': 'stage3.4.bn2.running_mean', 'b_getattr_l__self___stage3___4___bn2_running_var': 'stage3.4.bn2.running_var', 'b_getattr_l__self___stage3___4___bn2_num_batches_tracked': 'stage3.4.bn2.num_batches_tracked', 'b_getattr_l__self___stage3___4___bn3_running_mean': 'stage3.4.bn3.running_mean', 'b_getattr_l__self___stage3___4___bn3_running_var': 'stage3.4.bn3.running_var', 'b_getattr_l__self___stage3___4___bn3_num_batches_tracked': 'stage3.4.bn3.num_batches_tracked', 'b_getattr_l__self___stage3___5___bn1_running_mean': 'stage3.5.bn1.running_mean', 'b_getattr_l__self___stage3___5___bn1_running_var': 'stage3.5.bn1.running_var', 'b_getattr_l__self___stage3___5___bn1_num_batches_tracked': 'stage3.5.bn1.num_batches_tracked', 'b_getattr_l__self___stage3___5___bn2_running_mean': 'stage3.5.bn2.running_mean', 'b_getattr_l__self___stage3___5___bn2_running_var': 'stage3.5.bn2.running_var', 'b_getattr_l__self___stage3___5___bn2_num_batches_tracked': 'stage3.5.bn2.num_batches_tracked', 'b_getattr_l__self___stage3___5___bn3_running_mean': 'stage3.5.bn3.running_mean', 'b_getattr_l__self___stage3___5___bn3_running_var': 'stage3.5.bn3.running_var', 'b_getattr_l__self___stage3___5___bn3_num_batches_tracked': 'stage3.5.bn3.num_batches_tracked', 'b_getattr_l__self___stage3___6___bn1_running_mean': 'stage3.6.bn1.running_mean', 'b_getattr_l__self___stage3___6___bn1_running_var': 'stage3.6.bn1.running_var', 'b_getattr_l__self___stage3___6___bn1_num_batches_tracked': 'stage3.6.bn1.num_batches_tracked', 'b_getattr_l__self___stage3___6___bn2_running_mean': 'stage3.6.bn2.running_mean', 'b_getattr_l__self___stage3___6___bn2_running_var': 'stage3.6.bn2.running_var', 'b_getattr_l__self___stage3___6___bn2_num_batches_tracked': 'stage3.6.bn2.num_batches_tracked', 'b_getattr_l__self___stage3___6___bn3_running_mean': 'stage3.6.bn3.running_mean', 'b_getattr_l__self___stage3___6___bn3_running_var': 'stage3.6.bn3.running_var', 'b_getattr_l__self___stage3___6___bn3_num_batches_tracked': 'stage3.6.bn3.num_batches_tracked', 'b_getattr_l__self___stage4___0___bn1_running_mean': 'stage4.0.bn1.running_mean', 'b_getattr_l__self___stage4___0___bn1_running_var': 'stage4.0.bn1.running_var', 'b_getattr_l__self___stage4___0___bn1_num_batches_tracked': 'stage4.0.bn1.num_batches_tracked', 'b_getattr_l__self___stage4___0___bn2_running_mean': 'stage4.0.bn2.running_mean', 'b_getattr_l__self___stage4___0___bn2_running_var': 'stage4.0.bn2.running_var', 'b_getattr_l__self___stage4___0___bn2_num_batches_tracked': 'stage4.0.bn2.num_batches_tracked', 'b_getattr_l__self___stage4___0___bn3_running_mean': 'stage4.0.bn3.running_mean', 'b_getattr_l__self___stage4___0___bn3_running_var': 'stage4.0.bn3.running_var', 'b_getattr_l__self___stage4___0___bn3_num_batches_tracked': 'stage4.0.bn3.num_batches_tracked', 'b_getattr_l__self___stage4___0___shortcut_1_running_mean': 'stage4.0.shortcut.1.running_mean', 'b_getattr_l__self___stage4___0___shortcut_1_running_var': 'stage4.0.shortcut.1.running_var', 'b_getattr_l__self___stage4___0___shortcut_1_num_batches_tracked': 'stage4.0.shortcut.1.num_batches_tracked', 'b_getattr_l__self___stage4___1___bn1_running_mean': 'stage4.1.bn1.running_mean', 'b_getattr_l__self___stage4___1___bn1_running_var': 'stage4.1.bn1.running_var', 'b_getattr_l__self___stage4___1___bn1_num_batches_tracked': 'stage4.1.bn1.num_batches_tracked', 'b_getattr_l__self___stage4___1___bn2_running_mean': 'stage4.1.bn2.running_mean', 'b_getattr_l__self___stage4___1___bn2_running_var': 'stage4.1.bn2.running_var', 'b_getattr_l__self___stage4___1___bn2_num_batches_tracked': 'stage4.1.bn2.num_batches_tracked', 'b_getattr_l__self___stage4___1___bn3_running_mean': 'stage4.1.bn3.running_mean', 'b_getattr_l__self___stage4___1___bn3_running_var': 'stage4.1.bn3.running_var', 'b_getattr_l__self___stage4___1___bn3_num_batches_tracked': 'stage4.1.bn3.num_batches_tracked', 'b_getattr_l__self___stage4___2___bn1_running_mean': 'stage4.2.bn1.running_mean', 'b_getattr_l__self___stage4___2___bn1_running_var': 'stage4.2.bn1.running_var', 'b_getattr_l__self___stage4___2___bn1_num_batches_tracked': 'stage4.2.bn1.num_batches_tracked', 'b_getattr_l__self___stage4___2___bn2_running_mean': 'stage4.2.bn2.running_mean', 'b_getattr_l__self___stage4___2___bn2_running_var': 'stage4.2.bn2.running_var', 'b_getattr_l__self___stage4___2___bn2_num_batches_tracked': 'stage4.2.bn2.num_batches_tracked', 'b_getattr_l__self___stage4___2___bn3_running_mean': 'stage4.2.bn3.running_mean', 'b_getattr_l__self___stage4___2___bn3_running_var': 'stage4.2.bn3.running_var', 'b_getattr_l__self___stage4___2___bn3_num_batches_tracked': 'stage4.2.bn3.num_batches_tracked', 'b_bn5_running_mean': 'bn5.running_mean', 'b_bn5_running_var': 'bn5.running_var', 'b_bn5_num_batches_tracked': 'bn5.num_batches_tracked'}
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
        'p_getattr_l__self___stage2___0___conv1_weight'
        'p_getattr_l__self___stage2___0___bn1_weight'
        'p_getattr_l__self___stage2___0___bn1_bias'
        'p_getattr_l__self___stage2___0___conv2_weight'
        'p_getattr_l__self___stage2___0___bn2_weight'
        'p_getattr_l__self___stage2___0___bn2_bias'
        'p_getattr_l__self___stage2___0___conv3_weight'
        'p_getattr_l__self___stage2___0___bn3_weight'
        'p_getattr_l__self___stage2___0___bn3_bias'
        'p_getattr_l__self___stage2___0___shortcut_0_weight'
        'p_getattr_l__self___stage2___0___shortcut_1_weight'
        'p_getattr_l__self___stage2___0___shortcut_1_bias'
        'p_getattr_l__self___stage2___1___conv1_weight'
        'p_getattr_l__self___stage2___1___bn1_weight'
        'p_getattr_l__self___stage2___1___bn1_bias'
        'p_getattr_l__self___stage2___1___conv2_weight'
        'p_getattr_l__self___stage2___1___bn2_weight'
        'p_getattr_l__self___stage2___1___bn2_bias'
        'p_getattr_l__self___stage2___1___conv3_weight'
        'p_getattr_l__self___stage2___1___bn3_weight'
        'p_getattr_l__self___stage2___1___bn3_bias'
        'p_getattr_l__self___stage2___2___conv1_weight'
        'p_getattr_l__self___stage2___2___bn1_weight'
        'p_getattr_l__self___stage2___2___bn1_bias'
        'p_getattr_l__self___stage2___2___conv2_weight'
        'p_getattr_l__self___stage2___2___bn2_weight'
        'p_getattr_l__self___stage2___2___bn2_bias'
        'p_getattr_l__self___stage2___2___conv3_weight'
        'p_getattr_l__self___stage2___2___bn3_weight'
        'p_getattr_l__self___stage2___2___bn3_bias'
        'p_getattr_l__self___stage3___0___conv1_weight'
        'p_getattr_l__self___stage3___0___bn1_weight'
        'p_getattr_l__self___stage3___0___bn1_bias'
        'p_getattr_l__self___stage3___0___conv2_weight'
        'p_getattr_l__self___stage3___0___bn2_weight'
        'p_getattr_l__self___stage3___0___bn2_bias'
        'p_getattr_l__self___stage3___0___conv3_weight'
        'p_getattr_l__self___stage3___0___bn3_weight'
        'p_getattr_l__self___stage3___0___bn3_bias'
        'p_getattr_l__self___stage3___0___shortcut_0_weight'
        'p_getattr_l__self___stage3___0___shortcut_1_weight'
        'p_getattr_l__self___stage3___0___shortcut_1_bias'
        'p_getattr_l__self___stage3___1___conv1_weight'
        'p_getattr_l__self___stage3___1___bn1_weight'
        'p_getattr_l__self___stage3___1___bn1_bias'
        'p_getattr_l__self___stage3___1___conv2_weight'
        'p_getattr_l__self___stage3___1___bn2_weight'
        'p_getattr_l__self___stage3___1___bn2_bias'
        'p_getattr_l__self___stage3___1___conv3_weight'
        'p_getattr_l__self___stage3___1___bn3_weight'
        'p_getattr_l__self___stage3___1___bn3_bias'
        'p_getattr_l__self___stage3___2___conv1_weight'
        'p_getattr_l__self___stage3___2___bn1_weight'
        'p_getattr_l__self___stage3___2___bn1_bias'
        'p_getattr_l__self___stage3___2___conv2_weight'
        'p_getattr_l__self___stage3___2___bn2_weight'
        'p_getattr_l__self___stage3___2___bn2_bias'
        'p_getattr_l__self___stage3___2___conv3_weight'
        'p_getattr_l__self___stage3___2___bn3_weight'
        'p_getattr_l__self___stage3___2___bn3_bias'
        'p_getattr_l__self___stage3___3___conv1_weight'
        'p_getattr_l__self___stage3___3___bn1_weight'
        'p_getattr_l__self___stage3___3___bn1_bias'
        'p_getattr_l__self___stage3___3___conv2_weight'
        'p_getattr_l__self___stage3___3___bn2_weight'
        'p_getattr_l__self___stage3___3___bn2_bias'
        'p_getattr_l__self___stage3___3___conv3_weight'
        'p_getattr_l__self___stage3___3___bn3_weight'
        'p_getattr_l__self___stage3___3___bn3_bias'
        'p_getattr_l__self___stage3___4___conv1_weight'
        'p_getattr_l__self___stage3___4___bn1_weight'
        'p_getattr_l__self___stage3___4___bn1_bias'
        'p_getattr_l__self___stage3___4___conv2_weight'
        'p_getattr_l__self___stage3___4___bn2_weight'
        'p_getattr_l__self___stage3___4___bn2_bias'
        'p_getattr_l__self___stage3___4___conv3_weight'
        'p_getattr_l__self___stage3___4___bn3_weight'
        'p_getattr_l__self___stage3___4___bn3_bias'
        'p_getattr_l__self___stage3___5___conv1_weight'
        'p_getattr_l__self___stage3___5___bn1_weight'
        'p_getattr_l__self___stage3___5___bn1_bias'
        'p_getattr_l__self___stage3___5___conv2_weight'
        'p_getattr_l__self___stage3___5___bn2_weight'
        'p_getattr_l__self___stage3___5___bn2_bias'
        'p_getattr_l__self___stage3___5___conv3_weight'
        'p_getattr_l__self___stage3___5___bn3_weight'
        'p_getattr_l__self___stage3___5___bn3_bias'
        'p_getattr_l__self___stage3___6___conv1_weight'
        'p_getattr_l__self___stage3___6___bn1_weight'
        'p_getattr_l__self___stage3___6___bn1_bias'
        'p_getattr_l__self___stage3___6___conv2_weight'
        'p_getattr_l__self___stage3___6___bn2_weight'
        'p_getattr_l__self___stage3___6___bn2_bias'
        'p_getattr_l__self___stage3___6___conv3_weight'
        'p_getattr_l__self___stage3___6___bn3_weight'
        'p_getattr_l__self___stage3___6___bn3_bias'
        'p_getattr_l__self___stage4___0___conv1_weight'
        'p_getattr_l__self___stage4___0___bn1_weight'
        'p_getattr_l__self___stage4___0___bn1_bias'
        'p_getattr_l__self___stage4___0___conv2_weight'
        'p_getattr_l__self___stage4___0___bn2_weight'
        'p_getattr_l__self___stage4___0___bn2_bias'
        'p_getattr_l__self___stage4___0___conv3_weight'
        'p_getattr_l__self___stage4___0___bn3_weight'
        'p_getattr_l__self___stage4___0___bn3_bias'
        'p_getattr_l__self___stage4___0___shortcut_0_weight'
        'p_getattr_l__self___stage4___0___shortcut_1_weight'
        'p_getattr_l__self___stage4___0___shortcut_1_bias'
        'p_getattr_l__self___stage4___1___conv1_weight'
        'p_getattr_l__self___stage4___1___bn1_weight'
        'p_getattr_l__self___stage4___1___bn1_bias'
        'p_getattr_l__self___stage4___1___conv2_weight'
        'p_getattr_l__self___stage4___1___bn2_weight'
        'p_getattr_l__self___stage4___1___bn2_bias'
        'p_getattr_l__self___stage4___1___conv3_weight'
        'p_getattr_l__self___stage4___1___bn3_weight'
        'p_getattr_l__self___stage4___1___bn3_bias'
        'p_getattr_l__self___stage4___2___conv1_weight'
        'p_getattr_l__self___stage4___2___bn1_weight'
        'p_getattr_l__self___stage4___2___bn1_bias'
        'p_getattr_l__self___stage4___2___conv2_weight'
        'p_getattr_l__self___stage4___2___bn2_weight'
        'p_getattr_l__self___stage4___2___bn2_bias'
        'p_getattr_l__self___stage4___2___conv3_weight'
        'p_getattr_l__self___stage4___2___bn3_weight'
        'p_getattr_l__self___stage4___2___bn3_bias'
        'p_conv5_weight'
        'p_bn5_weight'
        'p_bn5_bias'
        'p_fc_weight'
        'p_fc_bias'
        'b_bn1_running_mean'
        'b_bn1_running_var'
        'b_bn1_num_batches_tracked'
        'b_getattr_l__self___stage2___0___bn1_running_mean'
        'b_getattr_l__self___stage2___0___bn1_running_var'
        'b_getattr_l__self___stage2___0___bn1_num_batches_tracked'
        'b_getattr_l__self___stage2___0___bn2_running_mean'
        'b_getattr_l__self___stage2___0___bn2_running_var'
        'b_getattr_l__self___stage2___0___bn2_num_batches_tracked'
        'b_getattr_l__self___stage2___0___bn3_running_mean'
        'b_getattr_l__self___stage2___0___bn3_running_var'
        'b_getattr_l__self___stage2___0___bn3_num_batches_tracked'
        'b_getattr_l__self___stage2___0___shortcut_1_running_mean'
        'b_getattr_l__self___stage2___0___shortcut_1_running_var'
        'b_getattr_l__self___stage2___0___shortcut_1_num_batches_tracked'
        'b_getattr_l__self___stage2___1___bn1_running_mean'
        'b_getattr_l__self___stage2___1___bn1_running_var'
        'b_getattr_l__self___stage2___1___bn1_num_batches_tracked'
        'b_getattr_l__self___stage2___1___bn2_running_mean'
        'b_getattr_l__self___stage2___1___bn2_running_var'
        'b_getattr_l__self___stage2___1___bn2_num_batches_tracked'
        'b_getattr_l__self___stage2___1___bn3_running_mean'
        'b_getattr_l__self___stage2___1___bn3_running_var'
        'b_getattr_l__self___stage2___1___bn3_num_batches_tracked'
        'b_getattr_l__self___stage2___2___bn1_running_mean'
        'b_getattr_l__self___stage2___2___bn1_running_var'
        'b_getattr_l__self___stage2___2___bn1_num_batches_tracked'
        'b_getattr_l__self___stage2___2___bn2_running_mean'
        'b_getattr_l__self___stage2___2___bn2_running_var'
        'b_getattr_l__self___stage2___2___bn2_num_batches_tracked'
        'b_getattr_l__self___stage2___2___bn3_running_mean'
        'b_getattr_l__self___stage2___2___bn3_running_var'
        'b_getattr_l__self___stage2___2___bn3_num_batches_tracked'
        'b_getattr_l__self___stage3___0___bn1_running_mean'
        'b_getattr_l__self___stage3___0___bn1_running_var'
        'b_getattr_l__self___stage3___0___bn1_num_batches_tracked'
        'b_getattr_l__self___stage3___0___bn2_running_mean'
        'b_getattr_l__self___stage3___0___bn2_running_var'
        'b_getattr_l__self___stage3___0___bn2_num_batches_tracked'
        'b_getattr_l__self___stage3___0___bn3_running_mean'
        'b_getattr_l__self___stage3___0___bn3_running_var'
        'b_getattr_l__self___stage3___0___bn3_num_batches_tracked'
        'b_getattr_l__self___stage3___0___shortcut_1_running_mean'
        'b_getattr_l__self___stage3___0___shortcut_1_running_var'
        'b_getattr_l__self___stage3___0___shortcut_1_num_batches_tracked'
        'b_getattr_l__self___stage3___1___bn1_running_mean'
        'b_getattr_l__self___stage3___1___bn1_running_var'
        'b_getattr_l__self___stage3___1___bn1_num_batches_tracked'
        'b_getattr_l__self___stage3___1___bn2_running_mean'
        'b_getattr_l__self___stage3___1___bn2_running_var'
        'b_getattr_l__self___stage3___1___bn2_num_batches_tracked'
        'b_getattr_l__self___stage3___1___bn3_running_mean'
        'b_getattr_l__self___stage3___1___bn3_running_var'
        'b_getattr_l__self___stage3___1___bn3_num_batches_tracked'
        'b_getattr_l__self___stage3___2___bn1_running_mean'
        'b_getattr_l__self___stage3___2___bn1_running_var'
        'b_getattr_l__self___stage3___2___bn1_num_batches_tracked'
        'b_getattr_l__self___stage3___2___bn2_running_mean'
        'b_getattr_l__self___stage3___2___bn2_running_var'
        'b_getattr_l__self___stage3___2___bn2_num_batches_tracked'
        'b_getattr_l__self___stage3___2___bn3_running_mean'
        'b_getattr_l__self___stage3___2___bn3_running_var'
        'b_getattr_l__self___stage3___2___bn3_num_batches_tracked'
        'b_getattr_l__self___stage3___3___bn1_running_mean'
        'b_getattr_l__self___stage3___3___bn1_running_var'
        'b_getattr_l__self___stage3___3___bn1_num_batches_tracked'
        'b_getattr_l__self___stage3___3___bn2_running_mean'
        'b_getattr_l__self___stage3___3___bn2_running_var'
        'b_getattr_l__self___stage3___3___bn2_num_batches_tracked'
        'b_getattr_l__self___stage3___3___bn3_running_mean'
        'b_getattr_l__self___stage3___3___bn3_running_var'
        'b_getattr_l__self___stage3___3___bn3_num_batches_tracked'
        'b_getattr_l__self___stage3___4___bn1_running_mean'
        'b_getattr_l__self___stage3___4___bn1_running_var'
        'b_getattr_l__self___stage3___4___bn1_num_batches_tracked'
        'b_getattr_l__self___stage3___4___bn2_running_mean'
        'b_getattr_l__self___stage3___4___bn2_running_var'
        'b_getattr_l__self___stage3___4___bn2_num_batches_tracked'
        'b_getattr_l__self___stage3___4___bn3_running_mean'
        'b_getattr_l__self___stage3___4___bn3_running_var'
        'b_getattr_l__self___stage3___4___bn3_num_batches_tracked'
        'b_getattr_l__self___stage3___5___bn1_running_mean'
        'b_getattr_l__self___stage3___5___bn1_running_var'
        'b_getattr_l__self___stage3___5___bn1_num_batches_tracked'
        'b_getattr_l__self___stage3___5___bn2_running_mean'
        'b_getattr_l__self___stage3___5___bn2_running_var'
        'b_getattr_l__self___stage3___5___bn2_num_batches_tracked'
        'b_getattr_l__self___stage3___5___bn3_running_mean'
        'b_getattr_l__self___stage3___5___bn3_running_var'
        'b_getattr_l__self___stage3___5___bn3_num_batches_tracked'
        'b_getattr_l__self___stage3___6___bn1_running_mean'
        'b_getattr_l__self___stage3___6___bn1_running_var'
        'b_getattr_l__self___stage3___6___bn1_num_batches_tracked'
        'b_getattr_l__self___stage3___6___bn2_running_mean'
        'b_getattr_l__self___stage3___6___bn2_running_var'
        'b_getattr_l__self___stage3___6___bn2_num_batches_tracked'
        'b_getattr_l__self___stage3___6___bn3_running_mean'
        'b_getattr_l__self___stage3___6___bn3_running_var'
        'b_getattr_l__self___stage3___6___bn3_num_batches_tracked'
        'b_getattr_l__self___stage4___0___bn1_running_mean'
        'b_getattr_l__self___stage4___0___bn1_running_var'
        'b_getattr_l__self___stage4___0___bn1_num_batches_tracked'
        'b_getattr_l__self___stage4___0___bn2_running_mean'
        'b_getattr_l__self___stage4___0___bn2_running_var'
        'b_getattr_l__self___stage4___0___bn2_num_batches_tracked'
        'b_getattr_l__self___stage4___0___bn3_running_mean'
        'b_getattr_l__self___stage4___0___bn3_running_var'
        'b_getattr_l__self___stage4___0___bn3_num_batches_tracked'
        'b_getattr_l__self___stage4___0___shortcut_1_running_mean'
        'b_getattr_l__self___stage4___0___shortcut_1_running_var'
        'b_getattr_l__self___stage4___0___shortcut_1_num_batches_tracked'
        'b_getattr_l__self___stage4___1___bn1_running_mean'
        'b_getattr_l__self___stage4___1___bn1_running_var'
        'b_getattr_l__self___stage4___1___bn1_num_batches_tracked'
        'b_getattr_l__self___stage4___1___bn2_running_mean'
        'b_getattr_l__self___stage4___1___bn2_running_var'
        'b_getattr_l__self___stage4___1___bn2_num_batches_tracked'
        'b_getattr_l__self___stage4___1___bn3_running_mean'
        'b_getattr_l__self___stage4___1___bn3_running_var'
        'b_getattr_l__self___stage4___1___bn3_num_batches_tracked'
        'b_getattr_l__self___stage4___2___bn1_running_mean'
        'b_getattr_l__self___stage4___2___bn1_running_var'
        'b_getattr_l__self___stage4___2___bn1_num_batches_tracked'
        'b_getattr_l__self___stage4___2___bn2_running_mean'
        'b_getattr_l__self___stage4___2___bn2_running_var'
        'b_getattr_l__self___stage4___2___bn2_num_batches_tracked'
        'b_getattr_l__self___stage4___2___bn3_running_mean'
        'b_getattr_l__self___stage4___2___bn3_running_var'
        'b_getattr_l__self___stage4___2___bn3_num_batches_tracked'
        'b_bn5_running_mean'
        'b_bn5_running_var'
        'b_bn5_num_batches_tracked'
        'x'
    """
    p_conv1_weight = ph['p_conv1_weight']
    p_bn1_weight = ph['p_bn1_weight']
    p_bn1_bias = ph['p_bn1_bias']
    p_getattr_l__self___stage2___0___conv1_weight = ph['p_getattr_l__self___stage2___0___conv1_weight']
    p_getattr_l__self___stage2___0___bn1_weight = ph['p_getattr_l__self___stage2___0___bn1_weight']
    p_getattr_l__self___stage2___0___bn1_bias = ph['p_getattr_l__self___stage2___0___bn1_bias']
    p_getattr_l__self___stage2___0___conv2_weight = ph['p_getattr_l__self___stage2___0___conv2_weight']
    p_getattr_l__self___stage2___0___bn2_weight = ph['p_getattr_l__self___stage2___0___bn2_weight']
    p_getattr_l__self___stage2___0___bn2_bias = ph['p_getattr_l__self___stage2___0___bn2_bias']
    p_getattr_l__self___stage2___0___conv3_weight = ph['p_getattr_l__self___stage2___0___conv3_weight']
    p_getattr_l__self___stage2___0___bn3_weight = ph['p_getattr_l__self___stage2___0___bn3_weight']
    p_getattr_l__self___stage2___0___bn3_bias = ph['p_getattr_l__self___stage2___0___bn3_bias']
    p_getattr_l__self___stage2___0___shortcut_0_weight = ph['p_getattr_l__self___stage2___0___shortcut_0_weight']
    p_getattr_l__self___stage2___0___shortcut_1_weight = ph['p_getattr_l__self___stage2___0___shortcut_1_weight']
    p_getattr_l__self___stage2___0___shortcut_1_bias = ph['p_getattr_l__self___stage2___0___shortcut_1_bias']
    p_getattr_l__self___stage2___1___conv1_weight = ph['p_getattr_l__self___stage2___1___conv1_weight']
    p_getattr_l__self___stage2___1___bn1_weight = ph['p_getattr_l__self___stage2___1___bn1_weight']
    p_getattr_l__self___stage2___1___bn1_bias = ph['p_getattr_l__self___stage2___1___bn1_bias']
    p_getattr_l__self___stage2___1___conv2_weight = ph['p_getattr_l__self___stage2___1___conv2_weight']
    p_getattr_l__self___stage2___1___bn2_weight = ph['p_getattr_l__self___stage2___1___bn2_weight']
    p_getattr_l__self___stage2___1___bn2_bias = ph['p_getattr_l__self___stage2___1___bn2_bias']
    p_getattr_l__self___stage2___1___conv3_weight = ph['p_getattr_l__self___stage2___1___conv3_weight']
    p_getattr_l__self___stage2___1___bn3_weight = ph['p_getattr_l__self___stage2___1___bn3_weight']
    p_getattr_l__self___stage2___1___bn3_bias = ph['p_getattr_l__self___stage2___1___bn3_bias']
    p_getattr_l__self___stage2___2___conv1_weight = ph['p_getattr_l__self___stage2___2___conv1_weight']
    p_getattr_l__self___stage2___2___bn1_weight = ph['p_getattr_l__self___stage2___2___bn1_weight']
    p_getattr_l__self___stage2___2___bn1_bias = ph['p_getattr_l__self___stage2___2___bn1_bias']
    p_getattr_l__self___stage2___2___conv2_weight = ph['p_getattr_l__self___stage2___2___conv2_weight']
    p_getattr_l__self___stage2___2___bn2_weight = ph['p_getattr_l__self___stage2___2___bn2_weight']
    p_getattr_l__self___stage2___2___bn2_bias = ph['p_getattr_l__self___stage2___2___bn2_bias']
    p_getattr_l__self___stage2___2___conv3_weight = ph['p_getattr_l__self___stage2___2___conv3_weight']
    p_getattr_l__self___stage2___2___bn3_weight = ph['p_getattr_l__self___stage2___2___bn3_weight']
    p_getattr_l__self___stage2___2___bn3_bias = ph['p_getattr_l__self___stage2___2___bn3_bias']
    p_getattr_l__self___stage3___0___conv1_weight = ph['p_getattr_l__self___stage3___0___conv1_weight']
    p_getattr_l__self___stage3___0___bn1_weight = ph['p_getattr_l__self___stage3___0___bn1_weight']
    p_getattr_l__self___stage3___0___bn1_bias = ph['p_getattr_l__self___stage3___0___bn1_bias']
    p_getattr_l__self___stage3___0___conv2_weight = ph['p_getattr_l__self___stage3___0___conv2_weight']
    p_getattr_l__self___stage3___0___bn2_weight = ph['p_getattr_l__self___stage3___0___bn2_weight']
    p_getattr_l__self___stage3___0___bn2_bias = ph['p_getattr_l__self___stage3___0___bn2_bias']
    p_getattr_l__self___stage3___0___conv3_weight = ph['p_getattr_l__self___stage3___0___conv3_weight']
    p_getattr_l__self___stage3___0___bn3_weight = ph['p_getattr_l__self___stage3___0___bn3_weight']
    p_getattr_l__self___stage3___0___bn3_bias = ph['p_getattr_l__self___stage3___0___bn3_bias']
    p_getattr_l__self___stage3___0___shortcut_0_weight = ph['p_getattr_l__self___stage3___0___shortcut_0_weight']
    p_getattr_l__self___stage3___0___shortcut_1_weight = ph['p_getattr_l__self___stage3___0___shortcut_1_weight']
    p_getattr_l__self___stage3___0___shortcut_1_bias = ph['p_getattr_l__self___stage3___0___shortcut_1_bias']
    p_getattr_l__self___stage3___1___conv1_weight = ph['p_getattr_l__self___stage3___1___conv1_weight']
    p_getattr_l__self___stage3___1___bn1_weight = ph['p_getattr_l__self___stage3___1___bn1_weight']
    p_getattr_l__self___stage3___1___bn1_bias = ph['p_getattr_l__self___stage3___1___bn1_bias']
    p_getattr_l__self___stage3___1___conv2_weight = ph['p_getattr_l__self___stage3___1___conv2_weight']
    p_getattr_l__self___stage3___1___bn2_weight = ph['p_getattr_l__self___stage3___1___bn2_weight']
    p_getattr_l__self___stage3___1___bn2_bias = ph['p_getattr_l__self___stage3___1___bn2_bias']
    p_getattr_l__self___stage3___1___conv3_weight = ph['p_getattr_l__self___stage3___1___conv3_weight']
    p_getattr_l__self___stage3___1___bn3_weight = ph['p_getattr_l__self___stage3___1___bn3_weight']
    p_getattr_l__self___stage3___1___bn3_bias = ph['p_getattr_l__self___stage3___1___bn3_bias']
    p_getattr_l__self___stage3___2___conv1_weight = ph['p_getattr_l__self___stage3___2___conv1_weight']
    p_getattr_l__self___stage3___2___bn1_weight = ph['p_getattr_l__self___stage3___2___bn1_weight']
    p_getattr_l__self___stage3___2___bn1_bias = ph['p_getattr_l__self___stage3___2___bn1_bias']
    p_getattr_l__self___stage3___2___conv2_weight = ph['p_getattr_l__self___stage3___2___conv2_weight']
    p_getattr_l__self___stage3___2___bn2_weight = ph['p_getattr_l__self___stage3___2___bn2_weight']
    p_getattr_l__self___stage3___2___bn2_bias = ph['p_getattr_l__self___stage3___2___bn2_bias']
    p_getattr_l__self___stage3___2___conv3_weight = ph['p_getattr_l__self___stage3___2___conv3_weight']
    p_getattr_l__self___stage3___2___bn3_weight = ph['p_getattr_l__self___stage3___2___bn3_weight']
    p_getattr_l__self___stage3___2___bn3_bias = ph['p_getattr_l__self___stage3___2___bn3_bias']
    p_getattr_l__self___stage3___3___conv1_weight = ph['p_getattr_l__self___stage3___3___conv1_weight']
    p_getattr_l__self___stage3___3___bn1_weight = ph['p_getattr_l__self___stage3___3___bn1_weight']
    p_getattr_l__self___stage3___3___bn1_bias = ph['p_getattr_l__self___stage3___3___bn1_bias']
    p_getattr_l__self___stage3___3___conv2_weight = ph['p_getattr_l__self___stage3___3___conv2_weight']
    p_getattr_l__self___stage3___3___bn2_weight = ph['p_getattr_l__self___stage3___3___bn2_weight']
    p_getattr_l__self___stage3___3___bn2_bias = ph['p_getattr_l__self___stage3___3___bn2_bias']
    p_getattr_l__self___stage3___3___conv3_weight = ph['p_getattr_l__self___stage3___3___conv3_weight']
    p_getattr_l__self___stage3___3___bn3_weight = ph['p_getattr_l__self___stage3___3___bn3_weight']
    p_getattr_l__self___stage3___3___bn3_bias = ph['p_getattr_l__self___stage3___3___bn3_bias']
    p_getattr_l__self___stage3___4___conv1_weight = ph['p_getattr_l__self___stage3___4___conv1_weight']
    p_getattr_l__self___stage3___4___bn1_weight = ph['p_getattr_l__self___stage3___4___bn1_weight']
    p_getattr_l__self___stage3___4___bn1_bias = ph['p_getattr_l__self___stage3___4___bn1_bias']
    p_getattr_l__self___stage3___4___conv2_weight = ph['p_getattr_l__self___stage3___4___conv2_weight']
    p_getattr_l__self___stage3___4___bn2_weight = ph['p_getattr_l__self___stage3___4___bn2_weight']
    p_getattr_l__self___stage3___4___bn2_bias = ph['p_getattr_l__self___stage3___4___bn2_bias']
    p_getattr_l__self___stage3___4___conv3_weight = ph['p_getattr_l__self___stage3___4___conv3_weight']
    p_getattr_l__self___stage3___4___bn3_weight = ph['p_getattr_l__self___stage3___4___bn3_weight']
    p_getattr_l__self___stage3___4___bn3_bias = ph['p_getattr_l__self___stage3___4___bn3_bias']
    p_getattr_l__self___stage3___5___conv1_weight = ph['p_getattr_l__self___stage3___5___conv1_weight']
    p_getattr_l__self___stage3___5___bn1_weight = ph['p_getattr_l__self___stage3___5___bn1_weight']
    p_getattr_l__self___stage3___5___bn1_bias = ph['p_getattr_l__self___stage3___5___bn1_bias']
    p_getattr_l__self___stage3___5___conv2_weight = ph['p_getattr_l__self___stage3___5___conv2_weight']
    p_getattr_l__self___stage3___5___bn2_weight = ph['p_getattr_l__self___stage3___5___bn2_weight']
    p_getattr_l__self___stage3___5___bn2_bias = ph['p_getattr_l__self___stage3___5___bn2_bias']
    p_getattr_l__self___stage3___5___conv3_weight = ph['p_getattr_l__self___stage3___5___conv3_weight']
    p_getattr_l__self___stage3___5___bn3_weight = ph['p_getattr_l__self___stage3___5___bn3_weight']
    p_getattr_l__self___stage3___5___bn3_bias = ph['p_getattr_l__self___stage3___5___bn3_bias']
    p_getattr_l__self___stage3___6___conv1_weight = ph['p_getattr_l__self___stage3___6___conv1_weight']
    p_getattr_l__self___stage3___6___bn1_weight = ph['p_getattr_l__self___stage3___6___bn1_weight']
    p_getattr_l__self___stage3___6___bn1_bias = ph['p_getattr_l__self___stage3___6___bn1_bias']
    p_getattr_l__self___stage3___6___conv2_weight = ph['p_getattr_l__self___stage3___6___conv2_weight']
    p_getattr_l__self___stage3___6___bn2_weight = ph['p_getattr_l__self___stage3___6___bn2_weight']
    p_getattr_l__self___stage3___6___bn2_bias = ph['p_getattr_l__self___stage3___6___bn2_bias']
    p_getattr_l__self___stage3___6___conv3_weight = ph['p_getattr_l__self___stage3___6___conv3_weight']
    p_getattr_l__self___stage3___6___bn3_weight = ph['p_getattr_l__self___stage3___6___bn3_weight']
    p_getattr_l__self___stage3___6___bn3_bias = ph['p_getattr_l__self___stage3___6___bn3_bias']
    p_getattr_l__self___stage4___0___conv1_weight = ph['p_getattr_l__self___stage4___0___conv1_weight']
    p_getattr_l__self___stage4___0___bn1_weight = ph['p_getattr_l__self___stage4___0___bn1_weight']
    p_getattr_l__self___stage4___0___bn1_bias = ph['p_getattr_l__self___stage4___0___bn1_bias']
    p_getattr_l__self___stage4___0___conv2_weight = ph['p_getattr_l__self___stage4___0___conv2_weight']
    p_getattr_l__self___stage4___0___bn2_weight = ph['p_getattr_l__self___stage4___0___bn2_weight']
    p_getattr_l__self___stage4___0___bn2_bias = ph['p_getattr_l__self___stage4___0___bn2_bias']
    p_getattr_l__self___stage4___0___conv3_weight = ph['p_getattr_l__self___stage4___0___conv3_weight']
    p_getattr_l__self___stage4___0___bn3_weight = ph['p_getattr_l__self___stage4___0___bn3_weight']
    p_getattr_l__self___stage4___0___bn3_bias = ph['p_getattr_l__self___stage4___0___bn3_bias']
    p_getattr_l__self___stage4___0___shortcut_0_weight = ph['p_getattr_l__self___stage4___0___shortcut_0_weight']
    p_getattr_l__self___stage4___0___shortcut_1_weight = ph['p_getattr_l__self___stage4___0___shortcut_1_weight']
    p_getattr_l__self___stage4___0___shortcut_1_bias = ph['p_getattr_l__self___stage4___0___shortcut_1_bias']
    p_getattr_l__self___stage4___1___conv1_weight = ph['p_getattr_l__self___stage4___1___conv1_weight']
    p_getattr_l__self___stage4___1___bn1_weight = ph['p_getattr_l__self___stage4___1___bn1_weight']
    p_getattr_l__self___stage4___1___bn1_bias = ph['p_getattr_l__self___stage4___1___bn1_bias']
    p_getattr_l__self___stage4___1___conv2_weight = ph['p_getattr_l__self___stage4___1___conv2_weight']
    p_getattr_l__self___stage4___1___bn2_weight = ph['p_getattr_l__self___stage4___1___bn2_weight']
    p_getattr_l__self___stage4___1___bn2_bias = ph['p_getattr_l__self___stage4___1___bn2_bias']
    p_getattr_l__self___stage4___1___conv3_weight = ph['p_getattr_l__self___stage4___1___conv3_weight']
    p_getattr_l__self___stage4___1___bn3_weight = ph['p_getattr_l__self___stage4___1___bn3_weight']
    p_getattr_l__self___stage4___1___bn3_bias = ph['p_getattr_l__self___stage4___1___bn3_bias']
    p_getattr_l__self___stage4___2___conv1_weight = ph['p_getattr_l__self___stage4___2___conv1_weight']
    p_getattr_l__self___stage4___2___bn1_weight = ph['p_getattr_l__self___stage4___2___bn1_weight']
    p_getattr_l__self___stage4___2___bn1_bias = ph['p_getattr_l__self___stage4___2___bn1_bias']
    p_getattr_l__self___stage4___2___conv2_weight = ph['p_getattr_l__self___stage4___2___conv2_weight']
    p_getattr_l__self___stage4___2___bn2_weight = ph['p_getattr_l__self___stage4___2___bn2_weight']
    p_getattr_l__self___stage4___2___bn2_bias = ph['p_getattr_l__self___stage4___2___bn2_bias']
    p_getattr_l__self___stage4___2___conv3_weight = ph['p_getattr_l__self___stage4___2___conv3_weight']
    p_getattr_l__self___stage4___2___bn3_weight = ph['p_getattr_l__self___stage4___2___bn3_weight']
    p_getattr_l__self___stage4___2___bn3_bias = ph['p_getattr_l__self___stage4___2___bn3_bias']
    p_conv5_weight = ph['p_conv5_weight']
    p_bn5_weight = ph['p_bn5_weight']
    p_bn5_bias = ph['p_bn5_bias']
    p_fc_weight = ph['p_fc_weight']
    p_fc_bias = ph['p_fc_bias']
    b_bn1_running_mean = ph['b_bn1_running_mean']
    b_bn1_running_var = ph['b_bn1_running_var']
    b_bn1_num_batches_tracked = ph['b_bn1_num_batches_tracked']
    b_getattr_l__self___stage2___0___bn1_running_mean = ph['b_getattr_l__self___stage2___0___bn1_running_mean']
    b_getattr_l__self___stage2___0___bn1_running_var = ph['b_getattr_l__self___stage2___0___bn1_running_var']
    b_getattr_l__self___stage2___0___bn1_num_batches_tracked = ph['b_getattr_l__self___stage2___0___bn1_num_batches_tracked']
    b_getattr_l__self___stage2___0___bn2_running_mean = ph['b_getattr_l__self___stage2___0___bn2_running_mean']
    b_getattr_l__self___stage2___0___bn2_running_var = ph['b_getattr_l__self___stage2___0___bn2_running_var']
    b_getattr_l__self___stage2___0___bn2_num_batches_tracked = ph['b_getattr_l__self___stage2___0___bn2_num_batches_tracked']
    b_getattr_l__self___stage2___0___bn3_running_mean = ph['b_getattr_l__self___stage2___0___bn3_running_mean']
    b_getattr_l__self___stage2___0___bn3_running_var = ph['b_getattr_l__self___stage2___0___bn3_running_var']
    b_getattr_l__self___stage2___0___bn3_num_batches_tracked = ph['b_getattr_l__self___stage2___0___bn3_num_batches_tracked']
    b_getattr_l__self___stage2___0___shortcut_1_running_mean = ph['b_getattr_l__self___stage2___0___shortcut_1_running_mean']
    b_getattr_l__self___stage2___0___shortcut_1_running_var = ph['b_getattr_l__self___stage2___0___shortcut_1_running_var']
    b_getattr_l__self___stage2___0___shortcut_1_num_batches_tracked = ph['b_getattr_l__self___stage2___0___shortcut_1_num_batches_tracked']
    b_getattr_l__self___stage2___1___bn1_running_mean = ph['b_getattr_l__self___stage2___1___bn1_running_mean']
    b_getattr_l__self___stage2___1___bn1_running_var = ph['b_getattr_l__self___stage2___1___bn1_running_var']
    b_getattr_l__self___stage2___1___bn1_num_batches_tracked = ph['b_getattr_l__self___stage2___1___bn1_num_batches_tracked']
    b_getattr_l__self___stage2___1___bn2_running_mean = ph['b_getattr_l__self___stage2___1___bn2_running_mean']
    b_getattr_l__self___stage2___1___bn2_running_var = ph['b_getattr_l__self___stage2___1___bn2_running_var']
    b_getattr_l__self___stage2___1___bn2_num_batches_tracked = ph['b_getattr_l__self___stage2___1___bn2_num_batches_tracked']
    b_getattr_l__self___stage2___1___bn3_running_mean = ph['b_getattr_l__self___stage2___1___bn3_running_mean']
    b_getattr_l__self___stage2___1___bn3_running_var = ph['b_getattr_l__self___stage2___1___bn3_running_var']
    b_getattr_l__self___stage2___1___bn3_num_batches_tracked = ph['b_getattr_l__self___stage2___1___bn3_num_batches_tracked']
    b_getattr_l__self___stage2___2___bn1_running_mean = ph['b_getattr_l__self___stage2___2___bn1_running_mean']
    b_getattr_l__self___stage2___2___bn1_running_var = ph['b_getattr_l__self___stage2___2___bn1_running_var']
    b_getattr_l__self___stage2___2___bn1_num_batches_tracked = ph['b_getattr_l__self___stage2___2___bn1_num_batches_tracked']
    b_getattr_l__self___stage2___2___bn2_running_mean = ph['b_getattr_l__self___stage2___2___bn2_running_mean']
    b_getattr_l__self___stage2___2___bn2_running_var = ph['b_getattr_l__self___stage2___2___bn2_running_var']
    b_getattr_l__self___stage2___2___bn2_num_batches_tracked = ph['b_getattr_l__self___stage2___2___bn2_num_batches_tracked']
    b_getattr_l__self___stage2___2___bn3_running_mean = ph['b_getattr_l__self___stage2___2___bn3_running_mean']
    b_getattr_l__self___stage2___2___bn3_running_var = ph['b_getattr_l__self___stage2___2___bn3_running_var']
    b_getattr_l__self___stage2___2___bn3_num_batches_tracked = ph['b_getattr_l__self___stage2___2___bn3_num_batches_tracked']
    b_getattr_l__self___stage3___0___bn1_running_mean = ph['b_getattr_l__self___stage3___0___bn1_running_mean']
    b_getattr_l__self___stage3___0___bn1_running_var = ph['b_getattr_l__self___stage3___0___bn1_running_var']
    b_getattr_l__self___stage3___0___bn1_num_batches_tracked = ph['b_getattr_l__self___stage3___0___bn1_num_batches_tracked']
    b_getattr_l__self___stage3___0___bn2_running_mean = ph['b_getattr_l__self___stage3___0___bn2_running_mean']
    b_getattr_l__self___stage3___0___bn2_running_var = ph['b_getattr_l__self___stage3___0___bn2_running_var']
    b_getattr_l__self___stage3___0___bn2_num_batches_tracked = ph['b_getattr_l__self___stage3___0___bn2_num_batches_tracked']
    b_getattr_l__self___stage3___0___bn3_running_mean = ph['b_getattr_l__self___stage3___0___bn3_running_mean']
    b_getattr_l__self___stage3___0___bn3_running_var = ph['b_getattr_l__self___stage3___0___bn3_running_var']
    b_getattr_l__self___stage3___0___bn3_num_batches_tracked = ph['b_getattr_l__self___stage3___0___bn3_num_batches_tracked']
    b_getattr_l__self___stage3___0___shortcut_1_running_mean = ph['b_getattr_l__self___stage3___0___shortcut_1_running_mean']
    b_getattr_l__self___stage3___0___shortcut_1_running_var = ph['b_getattr_l__self___stage3___0___shortcut_1_running_var']
    b_getattr_l__self___stage3___0___shortcut_1_num_batches_tracked = ph['b_getattr_l__self___stage3___0___shortcut_1_num_batches_tracked']
    b_getattr_l__self___stage3___1___bn1_running_mean = ph['b_getattr_l__self___stage3___1___bn1_running_mean']
    b_getattr_l__self___stage3___1___bn1_running_var = ph['b_getattr_l__self___stage3___1___bn1_running_var']
    b_getattr_l__self___stage3___1___bn1_num_batches_tracked = ph['b_getattr_l__self___stage3___1___bn1_num_batches_tracked']
    b_getattr_l__self___stage3___1___bn2_running_mean = ph['b_getattr_l__self___stage3___1___bn2_running_mean']
    b_getattr_l__self___stage3___1___bn2_running_var = ph['b_getattr_l__self___stage3___1___bn2_running_var']
    b_getattr_l__self___stage3___1___bn2_num_batches_tracked = ph['b_getattr_l__self___stage3___1___bn2_num_batches_tracked']
    b_getattr_l__self___stage3___1___bn3_running_mean = ph['b_getattr_l__self___stage3___1___bn3_running_mean']
    b_getattr_l__self___stage3___1___bn3_running_var = ph['b_getattr_l__self___stage3___1___bn3_running_var']
    b_getattr_l__self___stage3___1___bn3_num_batches_tracked = ph['b_getattr_l__self___stage3___1___bn3_num_batches_tracked']
    b_getattr_l__self___stage3___2___bn1_running_mean = ph['b_getattr_l__self___stage3___2___bn1_running_mean']
    b_getattr_l__self___stage3___2___bn1_running_var = ph['b_getattr_l__self___stage3___2___bn1_running_var']
    b_getattr_l__self___stage3___2___bn1_num_batches_tracked = ph['b_getattr_l__self___stage3___2___bn1_num_batches_tracked']
    b_getattr_l__self___stage3___2___bn2_running_mean = ph['b_getattr_l__self___stage3___2___bn2_running_mean']
    b_getattr_l__self___stage3___2___bn2_running_var = ph['b_getattr_l__self___stage3___2___bn2_running_var']
    b_getattr_l__self___stage3___2___bn2_num_batches_tracked = ph['b_getattr_l__self___stage3___2___bn2_num_batches_tracked']
    b_getattr_l__self___stage3___2___bn3_running_mean = ph['b_getattr_l__self___stage3___2___bn3_running_mean']
    b_getattr_l__self___stage3___2___bn3_running_var = ph['b_getattr_l__self___stage3___2___bn3_running_var']
    b_getattr_l__self___stage3___2___bn3_num_batches_tracked = ph['b_getattr_l__self___stage3___2___bn3_num_batches_tracked']
    b_getattr_l__self___stage3___3___bn1_running_mean = ph['b_getattr_l__self___stage3___3___bn1_running_mean']
    b_getattr_l__self___stage3___3___bn1_running_var = ph['b_getattr_l__self___stage3___3___bn1_running_var']
    b_getattr_l__self___stage3___3___bn1_num_batches_tracked = ph['b_getattr_l__self___stage3___3___bn1_num_batches_tracked']
    b_getattr_l__self___stage3___3___bn2_running_mean = ph['b_getattr_l__self___stage3___3___bn2_running_mean']
    b_getattr_l__self___stage3___3___bn2_running_var = ph['b_getattr_l__self___stage3___3___bn2_running_var']
    b_getattr_l__self___stage3___3___bn2_num_batches_tracked = ph['b_getattr_l__self___stage3___3___bn2_num_batches_tracked']
    b_getattr_l__self___stage3___3___bn3_running_mean = ph['b_getattr_l__self___stage3___3___bn3_running_mean']
    b_getattr_l__self___stage3___3___bn3_running_var = ph['b_getattr_l__self___stage3___3___bn3_running_var']
    b_getattr_l__self___stage3___3___bn3_num_batches_tracked = ph['b_getattr_l__self___stage3___3___bn3_num_batches_tracked']
    b_getattr_l__self___stage3___4___bn1_running_mean = ph['b_getattr_l__self___stage3___4___bn1_running_mean']
    b_getattr_l__self___stage3___4___bn1_running_var = ph['b_getattr_l__self___stage3___4___bn1_running_var']
    b_getattr_l__self___stage3___4___bn1_num_batches_tracked = ph['b_getattr_l__self___stage3___4___bn1_num_batches_tracked']
    b_getattr_l__self___stage3___4___bn2_running_mean = ph['b_getattr_l__self___stage3___4___bn2_running_mean']
    b_getattr_l__self___stage3___4___bn2_running_var = ph['b_getattr_l__self___stage3___4___bn2_running_var']
    b_getattr_l__self___stage3___4___bn2_num_batches_tracked = ph['b_getattr_l__self___stage3___4___bn2_num_batches_tracked']
    b_getattr_l__self___stage3___4___bn3_running_mean = ph['b_getattr_l__self___stage3___4___bn3_running_mean']
    b_getattr_l__self___stage3___4___bn3_running_var = ph['b_getattr_l__self___stage3___4___bn3_running_var']
    b_getattr_l__self___stage3___4___bn3_num_batches_tracked = ph['b_getattr_l__self___stage3___4___bn3_num_batches_tracked']
    b_getattr_l__self___stage3___5___bn1_running_mean = ph['b_getattr_l__self___stage3___5___bn1_running_mean']
    b_getattr_l__self___stage3___5___bn1_running_var = ph['b_getattr_l__self___stage3___5___bn1_running_var']
    b_getattr_l__self___stage3___5___bn1_num_batches_tracked = ph['b_getattr_l__self___stage3___5___bn1_num_batches_tracked']
    b_getattr_l__self___stage3___5___bn2_running_mean = ph['b_getattr_l__self___stage3___5___bn2_running_mean']
    b_getattr_l__self___stage3___5___bn2_running_var = ph['b_getattr_l__self___stage3___5___bn2_running_var']
    b_getattr_l__self___stage3___5___bn2_num_batches_tracked = ph['b_getattr_l__self___stage3___5___bn2_num_batches_tracked']
    b_getattr_l__self___stage3___5___bn3_running_mean = ph['b_getattr_l__self___stage3___5___bn3_running_mean']
    b_getattr_l__self___stage3___5___bn3_running_var = ph['b_getattr_l__self___stage3___5___bn3_running_var']
    b_getattr_l__self___stage3___5___bn3_num_batches_tracked = ph['b_getattr_l__self___stage3___5___bn3_num_batches_tracked']
    b_getattr_l__self___stage3___6___bn1_running_mean = ph['b_getattr_l__self___stage3___6___bn1_running_mean']
    b_getattr_l__self___stage3___6___bn1_running_var = ph['b_getattr_l__self___stage3___6___bn1_running_var']
    b_getattr_l__self___stage3___6___bn1_num_batches_tracked = ph['b_getattr_l__self___stage3___6___bn1_num_batches_tracked']
    b_getattr_l__self___stage3___6___bn2_running_mean = ph['b_getattr_l__self___stage3___6___bn2_running_mean']
    b_getattr_l__self___stage3___6___bn2_running_var = ph['b_getattr_l__self___stage3___6___bn2_running_var']
    b_getattr_l__self___stage3___6___bn2_num_batches_tracked = ph['b_getattr_l__self___stage3___6___bn2_num_batches_tracked']
    b_getattr_l__self___stage3___6___bn3_running_mean = ph['b_getattr_l__self___stage3___6___bn3_running_mean']
    b_getattr_l__self___stage3___6___bn3_running_var = ph['b_getattr_l__self___stage3___6___bn3_running_var']
    b_getattr_l__self___stage3___6___bn3_num_batches_tracked = ph['b_getattr_l__self___stage3___6___bn3_num_batches_tracked']
    b_getattr_l__self___stage4___0___bn1_running_mean = ph['b_getattr_l__self___stage4___0___bn1_running_mean']
    b_getattr_l__self___stage4___0___bn1_running_var = ph['b_getattr_l__self___stage4___0___bn1_running_var']
    b_getattr_l__self___stage4___0___bn1_num_batches_tracked = ph['b_getattr_l__self___stage4___0___bn1_num_batches_tracked']
    b_getattr_l__self___stage4___0___bn2_running_mean = ph['b_getattr_l__self___stage4___0___bn2_running_mean']
    b_getattr_l__self___stage4___0___bn2_running_var = ph['b_getattr_l__self___stage4___0___bn2_running_var']
    b_getattr_l__self___stage4___0___bn2_num_batches_tracked = ph['b_getattr_l__self___stage4___0___bn2_num_batches_tracked']
    b_getattr_l__self___stage4___0___bn3_running_mean = ph['b_getattr_l__self___stage4___0___bn3_running_mean']
    b_getattr_l__self___stage4___0___bn3_running_var = ph['b_getattr_l__self___stage4___0___bn3_running_var']
    b_getattr_l__self___stage4___0___bn3_num_batches_tracked = ph['b_getattr_l__self___stage4___0___bn3_num_batches_tracked']
    b_getattr_l__self___stage4___0___shortcut_1_running_mean = ph['b_getattr_l__self___stage4___0___shortcut_1_running_mean']
    b_getattr_l__self___stage4___0___shortcut_1_running_var = ph['b_getattr_l__self___stage4___0___shortcut_1_running_var']
    b_getattr_l__self___stage4___0___shortcut_1_num_batches_tracked = ph['b_getattr_l__self___stage4___0___shortcut_1_num_batches_tracked']
    b_getattr_l__self___stage4___1___bn1_running_mean = ph['b_getattr_l__self___stage4___1___bn1_running_mean']
    b_getattr_l__self___stage4___1___bn1_running_var = ph['b_getattr_l__self___stage4___1___bn1_running_var']
    b_getattr_l__self___stage4___1___bn1_num_batches_tracked = ph['b_getattr_l__self___stage4___1___bn1_num_batches_tracked']
    b_getattr_l__self___stage4___1___bn2_running_mean = ph['b_getattr_l__self___stage4___1___bn2_running_mean']
    b_getattr_l__self___stage4___1___bn2_running_var = ph['b_getattr_l__self___stage4___1___bn2_running_var']
    b_getattr_l__self___stage4___1___bn2_num_batches_tracked = ph['b_getattr_l__self___stage4___1___bn2_num_batches_tracked']
    b_getattr_l__self___stage4___1___bn3_running_mean = ph['b_getattr_l__self___stage4___1___bn3_running_mean']
    b_getattr_l__self___stage4___1___bn3_running_var = ph['b_getattr_l__self___stage4___1___bn3_running_var']
    b_getattr_l__self___stage4___1___bn3_num_batches_tracked = ph['b_getattr_l__self___stage4___1___bn3_num_batches_tracked']
    b_getattr_l__self___stage4___2___bn1_running_mean = ph['b_getattr_l__self___stage4___2___bn1_running_mean']
    b_getattr_l__self___stage4___2___bn1_running_var = ph['b_getattr_l__self___stage4___2___bn1_running_var']
    b_getattr_l__self___stage4___2___bn1_num_batches_tracked = ph['b_getattr_l__self___stage4___2___bn1_num_batches_tracked']
    b_getattr_l__self___stage4___2___bn2_running_mean = ph['b_getattr_l__self___stage4___2___bn2_running_mean']
    b_getattr_l__self___stage4___2___bn2_running_var = ph['b_getattr_l__self___stage4___2___bn2_running_var']
    b_getattr_l__self___stage4___2___bn2_num_batches_tracked = ph['b_getattr_l__self___stage4___2___bn2_num_batches_tracked']
    b_getattr_l__self___stage4___2___bn3_running_mean = ph['b_getattr_l__self___stage4___2___bn3_running_mean']
    b_getattr_l__self___stage4___2___bn3_running_var = ph['b_getattr_l__self___stage4___2___bn3_running_var']
    b_getattr_l__self___stage4___2___bn3_num_batches_tracked = ph['b_getattr_l__self___stage4___2___bn3_num_batches_tracked']
    b_bn5_running_mean = ph['b_bn5_running_mean']
    b_bn5_running_var = ph['b_bn5_running_var']
    b_bn5_num_batches_tracked = ph['b_bn5_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv1_weight, None, [2, 2], [1, 1])
    add_ = torch.ops.aten.add_.Tensor(b_bn1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_bn1_weight, p_bn1_bias, b_bn1_running_mean, b_bn1_running_var, True, 0.1, 1e-05, True)
    relu = torch.ops.aten.relu.default(batch_norm)
    max_pool2d = torch.ops.aten.max_pool2d.default(relu, [3, 3], [2, 2], [1, 1])
    conv2d_1 = torch.ops.aten.conv2d.default(max_pool2d, p_getattr_l__self___stage2___0___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__1 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage2___0___bn1_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_getattr_l__self___stage2___0___bn1_weight, p_getattr_l__self___stage2___0___bn1_bias, b_getattr_l__self___stage2___0___bn1_running_mean, b_getattr_l__self___stage2___0___bn1_running_var, True, 0.1, 1e-05, True)
    relu_1 = torch.ops.aten.relu.default(batch_norm_1)
    conv2d_2 = torch.ops.aten.conv2d.default(relu_1, p_getattr_l__self___stage2___0___conv2_weight, None, [1, 1], [1, 1], [1, 1], 60)
    add__2 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage2___0___bn2_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_getattr_l__self___stage2___0___bn2_weight, p_getattr_l__self___stage2___0___bn2_bias, b_getattr_l__self___stage2___0___bn2_running_mean, b_getattr_l__self___stage2___0___bn2_running_var, True, 0.1, 1e-05, True)
    view = torch.ops.aten.view.default(batch_norm_2, [10, 3, 20, 56, 56])
    transpose = torch.ops.aten.transpose.int(view, 1, 2)
    contiguous = torch.ops.aten.contiguous.default(transpose)
    view_1 = torch.ops.aten.view.default(contiguous, [10, -1, 56, 56])
    conv2d_3 = torch.ops.aten.conv2d.default(view_1, p_getattr_l__self___stage2___0___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__3 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage2___0___bn3_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(conv2d_3, p_getattr_l__self___stage2___0___bn3_weight, p_getattr_l__self___stage2___0___bn3_bias, b_getattr_l__self___stage2___0___bn3_running_mean, b_getattr_l__self___stage2___0___bn3_running_var, True, 0.1, 1e-05, True)
    relu_2 = torch.ops.aten.relu.default(batch_norm_3)
    conv2d_4 = torch.ops.aten.conv2d.default(max_pool2d, p_getattr_l__self___stage2___0___shortcut_0_weight)
    add__4 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage2___0___shortcut_1_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(conv2d_4, p_getattr_l__self___stage2___0___shortcut_1_weight, p_getattr_l__self___stage2___0___shortcut_1_bias, b_getattr_l__self___stage2___0___shortcut_1_running_mean, b_getattr_l__self___stage2___0___shortcut_1_running_var, True, 0.1, 1e-05, True)
    add__5 = torch.ops.aten.add_.Tensor(relu_2, batch_norm_4)
    conv2d_5 = torch.ops.aten.conv2d.default(add__5, p_getattr_l__self___stage2___1___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__6 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage2___1___bn1_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(conv2d_5, p_getattr_l__self___stage2___1___bn1_weight, p_getattr_l__self___stage2___1___bn1_bias, b_getattr_l__self___stage2___1___bn1_running_mean, b_getattr_l__self___stage2___1___bn1_running_var, True, 0.1, 1e-05, True)
    relu_3 = torch.ops.aten.relu.default(batch_norm_5)
    conv2d_6 = torch.ops.aten.conv2d.default(relu_3, p_getattr_l__self___stage2___1___conv2_weight, None, [1, 1], [1, 1], [1, 1], 60)
    add__7 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage2___1___bn2_num_batches_tracked, 1)
    batch_norm_6 = torch.ops.aten.batch_norm.default(conv2d_6, p_getattr_l__self___stage2___1___bn2_weight, p_getattr_l__self___stage2___1___bn2_bias, b_getattr_l__self___stage2___1___bn2_running_mean, b_getattr_l__self___stage2___1___bn2_running_var, True, 0.1, 1e-05, True)
    view_2 = torch.ops.aten.view.default(batch_norm_6, [10, 3, 20, 56, 56])
    transpose_1 = torch.ops.aten.transpose.int(view_2, 1, 2)
    contiguous_1 = torch.ops.aten.contiguous.default(transpose_1)
    view_3 = torch.ops.aten.view.default(contiguous_1, [10, -1, 56, 56])
    conv2d_7 = torch.ops.aten.conv2d.default(view_3, p_getattr_l__self___stage2___1___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__8 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage2___1___bn3_num_batches_tracked, 1)
    batch_norm_7 = torch.ops.aten.batch_norm.default(conv2d_7, p_getattr_l__self___stage2___1___bn3_weight, p_getattr_l__self___stage2___1___bn3_bias, b_getattr_l__self___stage2___1___bn3_running_mean, b_getattr_l__self___stage2___1___bn3_running_var, True, 0.1, 1e-05, True)
    relu_4 = torch.ops.aten.relu.default(batch_norm_7)
    add__9 = torch.ops.aten.add_.Tensor(relu_4, add__5)
    conv2d_8 = torch.ops.aten.conv2d.default(add__9, p_getattr_l__self___stage2___2___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__10 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage2___2___bn1_num_batches_tracked, 1)
    batch_norm_8 = torch.ops.aten.batch_norm.default(conv2d_8, p_getattr_l__self___stage2___2___bn1_weight, p_getattr_l__self___stage2___2___bn1_bias, b_getattr_l__self___stage2___2___bn1_running_mean, b_getattr_l__self___stage2___2___bn1_running_var, True, 0.1, 1e-05, True)
    relu_5 = torch.ops.aten.relu.default(batch_norm_8)
    conv2d_9 = torch.ops.aten.conv2d.default(relu_5, p_getattr_l__self___stage2___2___conv2_weight, None, [1, 1], [1, 1], [1, 1], 60)
    add__11 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage2___2___bn2_num_batches_tracked, 1)
    batch_norm_9 = torch.ops.aten.batch_norm.default(conv2d_9, p_getattr_l__self___stage2___2___bn2_weight, p_getattr_l__self___stage2___2___bn2_bias, b_getattr_l__self___stage2___2___bn2_running_mean, b_getattr_l__self___stage2___2___bn2_running_var, True, 0.1, 1e-05, True)
    view_4 = torch.ops.aten.view.default(batch_norm_9, [10, 3, 20, 56, 56])
    transpose_2 = torch.ops.aten.transpose.int(view_4, 1, 2)
    contiguous_2 = torch.ops.aten.contiguous.default(transpose_2)
    view_5 = torch.ops.aten.view.default(contiguous_2, [10, -1, 56, 56])
    conv2d_10 = torch.ops.aten.conv2d.default(view_5, p_getattr_l__self___stage2___2___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__12 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage2___2___bn3_num_batches_tracked, 1)
    batch_norm_10 = torch.ops.aten.batch_norm.default(conv2d_10, p_getattr_l__self___stage2___2___bn3_weight, p_getattr_l__self___stage2___2___bn3_bias, b_getattr_l__self___stage2___2___bn3_running_mean, b_getattr_l__self___stage2___2___bn3_running_var, True, 0.1, 1e-05, True)
    relu_6 = torch.ops.aten.relu.default(batch_norm_10)
    add__13 = torch.ops.aten.add_.Tensor(relu_6, add__9)
    conv2d_11 = torch.ops.aten.conv2d.default(add__13, p_getattr_l__self___stage3___0___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__14 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___0___bn1_num_batches_tracked, 1)
    batch_norm_11 = torch.ops.aten.batch_norm.default(conv2d_11, p_getattr_l__self___stage3___0___bn1_weight, p_getattr_l__self___stage3___0___bn1_bias, b_getattr_l__self___stage3___0___bn1_running_mean, b_getattr_l__self___stage3___0___bn1_running_var, True, 0.1, 1e-05, True)
    relu_7 = torch.ops.aten.relu.default(batch_norm_11)
    conv2d_12 = torch.ops.aten.conv2d.default(relu_7, p_getattr_l__self___stage3___0___conv2_weight, None, [1, 1], [1, 1], [1, 1], 120)
    add__15 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___0___bn2_num_batches_tracked, 1)
    batch_norm_12 = torch.ops.aten.batch_norm.default(conv2d_12, p_getattr_l__self___stage3___0___bn2_weight, p_getattr_l__self___stage3___0___bn2_bias, b_getattr_l__self___stage3___0___bn2_running_mean, b_getattr_l__self___stage3___0___bn2_running_var, True, 0.1, 1e-05, True)
    view_6 = torch.ops.aten.view.default(batch_norm_12, [10, 3, 40, 56, 56])
    transpose_3 = torch.ops.aten.transpose.int(view_6, 1, 2)
    contiguous_3 = torch.ops.aten.contiguous.default(transpose_3)
    view_7 = torch.ops.aten.view.default(contiguous_3, [10, -1, 56, 56])
    conv2d_13 = torch.ops.aten.conv2d.default(view_7, p_getattr_l__self___stage3___0___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__16 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___0___bn3_num_batches_tracked, 1)
    batch_norm_13 = torch.ops.aten.batch_norm.default(conv2d_13, p_getattr_l__self___stage3___0___bn3_weight, p_getattr_l__self___stage3___0___bn3_bias, b_getattr_l__self___stage3___0___bn3_running_mean, b_getattr_l__self___stage3___0___bn3_running_var, True, 0.1, 1e-05, True)
    relu_8 = torch.ops.aten.relu.default(batch_norm_13)
    conv2d_14 = torch.ops.aten.conv2d.default(add__13, p_getattr_l__self___stage3___0___shortcut_0_weight)
    add__17 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___0___shortcut_1_num_batches_tracked, 1)
    batch_norm_14 = torch.ops.aten.batch_norm.default(conv2d_14, p_getattr_l__self___stage3___0___shortcut_1_weight, p_getattr_l__self___stage3___0___shortcut_1_bias, b_getattr_l__self___stage3___0___shortcut_1_running_mean, b_getattr_l__self___stage3___0___shortcut_1_running_var, True, 0.1, 1e-05, True)
    add__18 = torch.ops.aten.add_.Tensor(relu_8, batch_norm_14)
    conv2d_15 = torch.ops.aten.conv2d.default(add__18, p_getattr_l__self___stage3___1___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__19 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___1___bn1_num_batches_tracked, 1)
    batch_norm_15 = torch.ops.aten.batch_norm.default(conv2d_15, p_getattr_l__self___stage3___1___bn1_weight, p_getattr_l__self___stage3___1___bn1_bias, b_getattr_l__self___stage3___1___bn1_running_mean, b_getattr_l__self___stage3___1___bn1_running_var, True, 0.1, 1e-05, True)
    relu_9 = torch.ops.aten.relu.default(batch_norm_15)
    conv2d_16 = torch.ops.aten.conv2d.default(relu_9, p_getattr_l__self___stage3___1___conv2_weight, None, [1, 1], [1, 1], [1, 1], 120)
    add__20 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___1___bn2_num_batches_tracked, 1)
    batch_norm_16 = torch.ops.aten.batch_norm.default(conv2d_16, p_getattr_l__self___stage3___1___bn2_weight, p_getattr_l__self___stage3___1___bn2_bias, b_getattr_l__self___stage3___1___bn2_running_mean, b_getattr_l__self___stage3___1___bn2_running_var, True, 0.1, 1e-05, True)
    view_8 = torch.ops.aten.view.default(batch_norm_16, [10, 3, 40, 56, 56])
    transpose_4 = torch.ops.aten.transpose.int(view_8, 1, 2)
    contiguous_4 = torch.ops.aten.contiguous.default(transpose_4)
    view_9 = torch.ops.aten.view.default(contiguous_4, [10, -1, 56, 56])
    conv2d_17 = torch.ops.aten.conv2d.default(view_9, p_getattr_l__self___stage3___1___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__21 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___1___bn3_num_batches_tracked, 1)
    batch_norm_17 = torch.ops.aten.batch_norm.default(conv2d_17, p_getattr_l__self___stage3___1___bn3_weight, p_getattr_l__self___stage3___1___bn3_bias, b_getattr_l__self___stage3___1___bn3_running_mean, b_getattr_l__self___stage3___1___bn3_running_var, True, 0.1, 1e-05, True)
    relu_10 = torch.ops.aten.relu.default(batch_norm_17)
    add__22 = torch.ops.aten.add_.Tensor(relu_10, add__18)
    conv2d_18 = torch.ops.aten.conv2d.default(add__22, p_getattr_l__self___stage3___2___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__23 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___2___bn1_num_batches_tracked, 1)
    batch_norm_18 = torch.ops.aten.batch_norm.default(conv2d_18, p_getattr_l__self___stage3___2___bn1_weight, p_getattr_l__self___stage3___2___bn1_bias, b_getattr_l__self___stage3___2___bn1_running_mean, b_getattr_l__self___stage3___2___bn1_running_var, True, 0.1, 1e-05, True)
    relu_11 = torch.ops.aten.relu.default(batch_norm_18)
    conv2d_19 = torch.ops.aten.conv2d.default(relu_11, p_getattr_l__self___stage3___2___conv2_weight, None, [1, 1], [1, 1], [1, 1], 120)
    add__24 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___2___bn2_num_batches_tracked, 1)
    batch_norm_19 = torch.ops.aten.batch_norm.default(conv2d_19, p_getattr_l__self___stage3___2___bn2_weight, p_getattr_l__self___stage3___2___bn2_bias, b_getattr_l__self___stage3___2___bn2_running_mean, b_getattr_l__self___stage3___2___bn2_running_var, True, 0.1, 1e-05, True)
    view_10 = torch.ops.aten.view.default(batch_norm_19, [10, 3, 40, 56, 56])
    transpose_5 = torch.ops.aten.transpose.int(view_10, 1, 2)
    contiguous_5 = torch.ops.aten.contiguous.default(transpose_5)
    view_11 = torch.ops.aten.view.default(contiguous_5, [10, -1, 56, 56])
    conv2d_20 = torch.ops.aten.conv2d.default(view_11, p_getattr_l__self___stage3___2___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__25 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___2___bn3_num_batches_tracked, 1)
    batch_norm_20 = torch.ops.aten.batch_norm.default(conv2d_20, p_getattr_l__self___stage3___2___bn3_weight, p_getattr_l__self___stage3___2___bn3_bias, b_getattr_l__self___stage3___2___bn3_running_mean, b_getattr_l__self___stage3___2___bn3_running_var, True, 0.1, 1e-05, True)
    relu_12 = torch.ops.aten.relu.default(batch_norm_20)
    add__26 = torch.ops.aten.add_.Tensor(relu_12, add__22)
    conv2d_21 = torch.ops.aten.conv2d.default(add__26, p_getattr_l__self___stage3___3___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__27 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___3___bn1_num_batches_tracked, 1)
    batch_norm_21 = torch.ops.aten.batch_norm.default(conv2d_21, p_getattr_l__self___stage3___3___bn1_weight, p_getattr_l__self___stage3___3___bn1_bias, b_getattr_l__self___stage3___3___bn1_running_mean, b_getattr_l__self___stage3___3___bn1_running_var, True, 0.1, 1e-05, True)
    relu_13 = torch.ops.aten.relu.default(batch_norm_21)
    conv2d_22 = torch.ops.aten.conv2d.default(relu_13, p_getattr_l__self___stage3___3___conv2_weight, None, [1, 1], [1, 1], [1, 1], 120)
    add__28 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___3___bn2_num_batches_tracked, 1)
    batch_norm_22 = torch.ops.aten.batch_norm.default(conv2d_22, p_getattr_l__self___stage3___3___bn2_weight, p_getattr_l__self___stage3___3___bn2_bias, b_getattr_l__self___stage3___3___bn2_running_mean, b_getattr_l__self___stage3___3___bn2_running_var, True, 0.1, 1e-05, True)
    view_12 = torch.ops.aten.view.default(batch_norm_22, [10, 3, 40, 56, 56])
    transpose_6 = torch.ops.aten.transpose.int(view_12, 1, 2)
    contiguous_6 = torch.ops.aten.contiguous.default(transpose_6)
    view_13 = torch.ops.aten.view.default(contiguous_6, [10, -1, 56, 56])
    conv2d_23 = torch.ops.aten.conv2d.default(view_13, p_getattr_l__self___stage3___3___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__29 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___3___bn3_num_batches_tracked, 1)
    batch_norm_23 = torch.ops.aten.batch_norm.default(conv2d_23, p_getattr_l__self___stage3___3___bn3_weight, p_getattr_l__self___stage3___3___bn3_bias, b_getattr_l__self___stage3___3___bn3_running_mean, b_getattr_l__self___stage3___3___bn3_running_var, True, 0.1, 1e-05, True)
    relu_14 = torch.ops.aten.relu.default(batch_norm_23)
    add__30 = torch.ops.aten.add_.Tensor(relu_14, add__26)
    conv2d_24 = torch.ops.aten.conv2d.default(add__30, p_getattr_l__self___stage3___4___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__31 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___4___bn1_num_batches_tracked, 1)
    batch_norm_24 = torch.ops.aten.batch_norm.default(conv2d_24, p_getattr_l__self___stage3___4___bn1_weight, p_getattr_l__self___stage3___4___bn1_bias, b_getattr_l__self___stage3___4___bn1_running_mean, b_getattr_l__self___stage3___4___bn1_running_var, True, 0.1, 1e-05, True)
    relu_15 = torch.ops.aten.relu.default(batch_norm_24)
    conv2d_25 = torch.ops.aten.conv2d.default(relu_15, p_getattr_l__self___stage3___4___conv2_weight, None, [1, 1], [1, 1], [1, 1], 120)
    add__32 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___4___bn2_num_batches_tracked, 1)
    batch_norm_25 = torch.ops.aten.batch_norm.default(conv2d_25, p_getattr_l__self___stage3___4___bn2_weight, p_getattr_l__self___stage3___4___bn2_bias, b_getattr_l__self___stage3___4___bn2_running_mean, b_getattr_l__self___stage3___4___bn2_running_var, True, 0.1, 1e-05, True)
    view_14 = torch.ops.aten.view.default(batch_norm_25, [10, 3, 40, 56, 56])
    transpose_7 = torch.ops.aten.transpose.int(view_14, 1, 2)
    contiguous_7 = torch.ops.aten.contiguous.default(transpose_7)
    view_15 = torch.ops.aten.view.default(contiguous_7, [10, -1, 56, 56])
    conv2d_26 = torch.ops.aten.conv2d.default(view_15, p_getattr_l__self___stage3___4___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__33 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___4___bn3_num_batches_tracked, 1)
    batch_norm_26 = torch.ops.aten.batch_norm.default(conv2d_26, p_getattr_l__self___stage3___4___bn3_weight, p_getattr_l__self___stage3___4___bn3_bias, b_getattr_l__self___stage3___4___bn3_running_mean, b_getattr_l__self___stage3___4___bn3_running_var, True, 0.1, 1e-05, True)
    relu_16 = torch.ops.aten.relu.default(batch_norm_26)
    add__34 = torch.ops.aten.add_.Tensor(relu_16, add__30)
    conv2d_27 = torch.ops.aten.conv2d.default(add__34, p_getattr_l__self___stage3___5___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__35 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___5___bn1_num_batches_tracked, 1)
    batch_norm_27 = torch.ops.aten.batch_norm.default(conv2d_27, p_getattr_l__self___stage3___5___bn1_weight, p_getattr_l__self___stage3___5___bn1_bias, b_getattr_l__self___stage3___5___bn1_running_mean, b_getattr_l__self___stage3___5___bn1_running_var, True, 0.1, 1e-05, True)
    relu_17 = torch.ops.aten.relu.default(batch_norm_27)
    conv2d_28 = torch.ops.aten.conv2d.default(relu_17, p_getattr_l__self___stage3___5___conv2_weight, None, [1, 1], [1, 1], [1, 1], 120)
    add__36 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___5___bn2_num_batches_tracked, 1)
    batch_norm_28 = torch.ops.aten.batch_norm.default(conv2d_28, p_getattr_l__self___stage3___5___bn2_weight, p_getattr_l__self___stage3___5___bn2_bias, b_getattr_l__self___stage3___5___bn2_running_mean, b_getattr_l__self___stage3___5___bn2_running_var, True, 0.1, 1e-05, True)
    view_16 = torch.ops.aten.view.default(batch_norm_28, [10, 3, 40, 56, 56])
    transpose_8 = torch.ops.aten.transpose.int(view_16, 1, 2)
    contiguous_8 = torch.ops.aten.contiguous.default(transpose_8)
    view_17 = torch.ops.aten.view.default(contiguous_8, [10, -1, 56, 56])
    conv2d_29 = torch.ops.aten.conv2d.default(view_17, p_getattr_l__self___stage3___5___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__37 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___5___bn3_num_batches_tracked, 1)
    batch_norm_29 = torch.ops.aten.batch_norm.default(conv2d_29, p_getattr_l__self___stage3___5___bn3_weight, p_getattr_l__self___stage3___5___bn3_bias, b_getattr_l__self___stage3___5___bn3_running_mean, b_getattr_l__self___stage3___5___bn3_running_var, True, 0.1, 1e-05, True)
    relu_18 = torch.ops.aten.relu.default(batch_norm_29)
    add__38 = torch.ops.aten.add_.Tensor(relu_18, add__34)
    conv2d_30 = torch.ops.aten.conv2d.default(add__38, p_getattr_l__self___stage3___6___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__39 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___6___bn1_num_batches_tracked, 1)
    batch_norm_30 = torch.ops.aten.batch_norm.default(conv2d_30, p_getattr_l__self___stage3___6___bn1_weight, p_getattr_l__self___stage3___6___bn1_bias, b_getattr_l__self___stage3___6___bn1_running_mean, b_getattr_l__self___stage3___6___bn1_running_var, True, 0.1, 1e-05, True)
    relu_19 = torch.ops.aten.relu.default(batch_norm_30)
    conv2d_31 = torch.ops.aten.conv2d.default(relu_19, p_getattr_l__self___stage3___6___conv2_weight, None, [1, 1], [1, 1], [1, 1], 120)
    add__40 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___6___bn2_num_batches_tracked, 1)
    batch_norm_31 = torch.ops.aten.batch_norm.default(conv2d_31, p_getattr_l__self___stage3___6___bn2_weight, p_getattr_l__self___stage3___6___bn2_bias, b_getattr_l__self___stage3___6___bn2_running_mean, b_getattr_l__self___stage3___6___bn2_running_var, True, 0.1, 1e-05, True)
    view_18 = torch.ops.aten.view.default(batch_norm_31, [10, 3, 40, 56, 56])
    transpose_9 = torch.ops.aten.transpose.int(view_18, 1, 2)
    contiguous_9 = torch.ops.aten.contiguous.default(transpose_9)
    view_19 = torch.ops.aten.view.default(contiguous_9, [10, -1, 56, 56])
    conv2d_32 = torch.ops.aten.conv2d.default(view_19, p_getattr_l__self___stage3___6___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__41 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage3___6___bn3_num_batches_tracked, 1)
    batch_norm_32 = torch.ops.aten.batch_norm.default(conv2d_32, p_getattr_l__self___stage3___6___bn3_weight, p_getattr_l__self___stage3___6___bn3_bias, b_getattr_l__self___stage3___6___bn3_running_mean, b_getattr_l__self___stage3___6___bn3_running_var, True, 0.1, 1e-05, True)
    relu_20 = torch.ops.aten.relu.default(batch_norm_32)
    add__42 = torch.ops.aten.add_.Tensor(relu_20, add__38)
    conv2d_33 = torch.ops.aten.conv2d.default(add__42, p_getattr_l__self___stage4___0___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__43 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage4___0___bn1_num_batches_tracked, 1)
    batch_norm_33 = torch.ops.aten.batch_norm.default(conv2d_33, p_getattr_l__self___stage4___0___bn1_weight, p_getattr_l__self___stage4___0___bn1_bias, b_getattr_l__self___stage4___0___bn1_running_mean, b_getattr_l__self___stage4___0___bn1_running_var, True, 0.1, 1e-05, True)
    relu_21 = torch.ops.aten.relu.default(batch_norm_33)
    conv2d_34 = torch.ops.aten.conv2d.default(relu_21, p_getattr_l__self___stage4___0___conv2_weight, None, [1, 1], [1, 1], [1, 1], 240)
    add__44 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage4___0___bn2_num_batches_tracked, 1)
    batch_norm_34 = torch.ops.aten.batch_norm.default(conv2d_34, p_getattr_l__self___stage4___0___bn2_weight, p_getattr_l__self___stage4___0___bn2_bias, b_getattr_l__self___stage4___0___bn2_running_mean, b_getattr_l__self___stage4___0___bn2_running_var, True, 0.1, 1e-05, True)
    view_20 = torch.ops.aten.view.default(batch_norm_34, [10, 3, 80, 56, 56])
    transpose_10 = torch.ops.aten.transpose.int(view_20, 1, 2)
    contiguous_10 = torch.ops.aten.contiguous.default(transpose_10)
    view_21 = torch.ops.aten.view.default(contiguous_10, [10, -1, 56, 56])
    conv2d_35 = torch.ops.aten.conv2d.default(view_21, p_getattr_l__self___stage4___0___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__45 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage4___0___bn3_num_batches_tracked, 1)
    batch_norm_35 = torch.ops.aten.batch_norm.default(conv2d_35, p_getattr_l__self___stage4___0___bn3_weight, p_getattr_l__self___stage4___0___bn3_bias, b_getattr_l__self___stage4___0___bn3_running_mean, b_getattr_l__self___stage4___0___bn3_running_var, True, 0.1, 1e-05, True)
    relu_22 = torch.ops.aten.relu.default(batch_norm_35)
    conv2d_36 = torch.ops.aten.conv2d.default(add__42, p_getattr_l__self___stage4___0___shortcut_0_weight)
    add__46 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage4___0___shortcut_1_num_batches_tracked, 1)
    batch_norm_36 = torch.ops.aten.batch_norm.default(conv2d_36, p_getattr_l__self___stage4___0___shortcut_1_weight, p_getattr_l__self___stage4___0___shortcut_1_bias, b_getattr_l__self___stage4___0___shortcut_1_running_mean, b_getattr_l__self___stage4___0___shortcut_1_running_var, True, 0.1, 1e-05, True)
    add__47 = torch.ops.aten.add_.Tensor(relu_22, batch_norm_36)
    conv2d_37 = torch.ops.aten.conv2d.default(add__47, p_getattr_l__self___stage4___1___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__48 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage4___1___bn1_num_batches_tracked, 1)
    batch_norm_37 = torch.ops.aten.batch_norm.default(conv2d_37, p_getattr_l__self___stage4___1___bn1_weight, p_getattr_l__self___stage4___1___bn1_bias, b_getattr_l__self___stage4___1___bn1_running_mean, b_getattr_l__self___stage4___1___bn1_running_var, True, 0.1, 1e-05, True)
    relu_23 = torch.ops.aten.relu.default(batch_norm_37)
    conv2d_38 = torch.ops.aten.conv2d.default(relu_23, p_getattr_l__self___stage4___1___conv2_weight, None, [1, 1], [1, 1], [1, 1], 240)
    add__49 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage4___1___bn2_num_batches_tracked, 1)
    batch_norm_38 = torch.ops.aten.batch_norm.default(conv2d_38, p_getattr_l__self___stage4___1___bn2_weight, p_getattr_l__self___stage4___1___bn2_bias, b_getattr_l__self___stage4___1___bn2_running_mean, b_getattr_l__self___stage4___1___bn2_running_var, True, 0.1, 1e-05, True)
    view_22 = torch.ops.aten.view.default(batch_norm_38, [10, 3, 80, 56, 56])
    transpose_11 = torch.ops.aten.transpose.int(view_22, 1, 2)
    contiguous_11 = torch.ops.aten.contiguous.default(transpose_11)
    view_23 = torch.ops.aten.view.default(contiguous_11, [10, -1, 56, 56])
    conv2d_39 = torch.ops.aten.conv2d.default(view_23, p_getattr_l__self___stage4___1___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__50 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage4___1___bn3_num_batches_tracked, 1)
    batch_norm_39 = torch.ops.aten.batch_norm.default(conv2d_39, p_getattr_l__self___stage4___1___bn3_weight, p_getattr_l__self___stage4___1___bn3_bias, b_getattr_l__self___stage4___1___bn3_running_mean, b_getattr_l__self___stage4___1___bn3_running_var, True, 0.1, 1e-05, True)
    relu_24 = torch.ops.aten.relu.default(batch_norm_39)
    add__51 = torch.ops.aten.add_.Tensor(relu_24, add__47)
    conv2d_40 = torch.ops.aten.conv2d.default(add__51, p_getattr_l__self___stage4___2___conv1_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__52 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage4___2___bn1_num_batches_tracked, 1)
    batch_norm_40 = torch.ops.aten.batch_norm.default(conv2d_40, p_getattr_l__self___stage4___2___bn1_weight, p_getattr_l__self___stage4___2___bn1_bias, b_getattr_l__self___stage4___2___bn1_running_mean, b_getattr_l__self___stage4___2___bn1_running_var, True, 0.1, 1e-05, True)
    relu_25 = torch.ops.aten.relu.default(batch_norm_40)
    conv2d_41 = torch.ops.aten.conv2d.default(relu_25, p_getattr_l__self___stage4___2___conv2_weight, None, [1, 1], [1, 1], [1, 1], 240)
    add__53 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage4___2___bn2_num_batches_tracked, 1)
    batch_norm_41 = torch.ops.aten.batch_norm.default(conv2d_41, p_getattr_l__self___stage4___2___bn2_weight, p_getattr_l__self___stage4___2___bn2_bias, b_getattr_l__self___stage4___2___bn2_running_mean, b_getattr_l__self___stage4___2___bn2_running_var, True, 0.1, 1e-05, True)
    view_24 = torch.ops.aten.view.default(batch_norm_41, [10, 3, 80, 56, 56])
    transpose_12 = torch.ops.aten.transpose.int(view_24, 1, 2)
    contiguous_12 = torch.ops.aten.contiguous.default(transpose_12)
    view_25 = torch.ops.aten.view.default(contiguous_12, [10, -1, 56, 56])
    conv2d_42 = torch.ops.aten.conv2d.default(view_25, p_getattr_l__self___stage4___2___conv3_weight, None, [1, 1], [0, 0], [1, 1], 3)
    add__54 = torch.ops.aten.add_.Tensor(b_getattr_l__self___stage4___2___bn3_num_batches_tracked, 1)
    batch_norm_42 = torch.ops.aten.batch_norm.default(conv2d_42, p_getattr_l__self___stage4___2___bn3_weight, p_getattr_l__self___stage4___2___bn3_bias, b_getattr_l__self___stage4___2___bn3_running_mean, b_getattr_l__self___stage4___2___bn3_running_var, True, 0.1, 1e-05, True)
    relu_26 = torch.ops.aten.relu.default(batch_norm_42)
    add__55 = torch.ops.aten.add_.Tensor(relu_26, add__51)
    conv2d_43 = torch.ops.aten.conv2d.default(add__55, p_conv5_weight)
    add__56 = torch.ops.aten.add_.Tensor(b_bn5_num_batches_tracked, 1)
    batch_norm_43 = torch.ops.aten.batch_norm.default(conv2d_43, p_bn5_weight, p_bn5_bias, b_bn5_running_mean, b_bn5_running_var, True, 0.1, 1e-05, True)
    relu_27 = torch.ops.aten.relu.default(batch_norm_43)
    adaptive_avg_pool2d = torch.ops.aten.adaptive_avg_pool2d.default(relu_27, [1, 1])
    view_26 = torch.ops.aten.view.default(adaptive_avg_pool2d, [10, -1])
    linear = torch.ops.aten.linear.default(view_26, p_fc_weight, p_fc_bias)
    return (linear,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ShuffleNetUnit(nn.Module):
        def __init__(self, in_channels, out_channels, groups=3):
            """
            ShuffleNet unit implementation.

            :param in_channels: Number of input channels.
            :param out_channels: Number of output channels.
            :param groups: Number of groups for group convolution.
            """
            super(ShuffleNetUnit, self).__init__()
        
            # Ensure the output channels are divisible by groups
            assert out_channels % 4 == 0
            mid_channels = out_channels // 4
        
            # First 1x1 group convolution
            self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
            self.bn1 = nn.BatchNorm2d(mid_channels)
        
            # Depthwise 3x3 convolution
            self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1, groups=mid_channels, bias=False)
            self.bn2 = nn.BatchNorm2d(mid_channels)
        
            # Second 1x1 group convolution
            self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
            self.bn3 = nn.BatchNorm2d(out_channels)
        
            # Shuffle operation
            self.shuffle = ChannelShuffle(groups)
        
            # Shortcut connection if input and output channels are the same
            if in_channels == out_channels:
                self.shortcut = nn.Sequential()
            else:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(out_channels)
                )
    
        def forward(self, x):
            """
            Forward pass for ShuffleNet unit.

            :param x: Input tensor, shape (batch_size, in_channels, height, width)
            :return: Output tensor, shape (batch_size, out_channels, height, width)
            """
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out = self.shuffle(out)
            out = F.relu(self.bn3(self.conv3(out)))
        
            out += self.shortcut(x)
            return out

    class ChannelShuffle(nn.Module):
        def __init__(self, groups):
            """
            Channel shuffle operation.

            :param groups: Number of groups for shuffling.
            """
            super(ChannelShuffle, self).__init__()
            self.groups = groups
    
        def forward(self, x):
            """
            Forward pass for channel shuffle.

            :param x: Input tensor, shape (batch_size, channels, height, width)
            :return: Output tensor, shape (batch_size, channels, height, width)
            """
            batch_size, channels, height, width = x.size()
            channels_per_group = channels // self.groups
        
            # Reshape
            x = x.view(batch_size, self.groups, channels_per_group, height, width)
        
            # Transpose
            x = x.transpose(1, 2).contiguous()
        
            # Flatten
            x = x.view(batch_size, -1, height, width)
        
            return x

    class Model(nn.Module):
        def __init__(self, num_classes=1000, groups=3, stages_repeats=[3, 7, 3], stages_out_channels=[24, 240, 480, 960]):
            """
            ShuffleNet architecture.

            :param num_classes: Number of output classes.
            :param groups: Number of groups for group convolution.
            :param stages_repeats: List of ints specifying the number of repeats for each stage.
            :param stages_out_channels: List of ints specifying the output channels for each stage.
            """
            super(Model, self).__init__()
        
            self.conv1 = nn.Conv2d(3, stages_out_channels[0], kernel_size=3, stride=2, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(stages_out_channels[0])
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
            self.stage2 = self._make_stage(stages_out_channels[0], stages_out_channels[1], stages_repeats[0], groups)
            self.stage3 = self._make_stage(stages_out_channels[1], stages_out_channels[2], stages_repeats[1], groups)
            self.stage4 = self._make_stage(stages_out_channels[2], stages_out_channels[3], stages_repeats[2], groups)
        
            self.conv5 = nn.Conv2d(stages_out_channels[3], 1024, kernel_size=1, stride=1, padding=0, bias=False)
            self.bn5 = nn.BatchNorm2d(1024)
        
            self.fc = nn.Linear(1024, num_classes)
    
        def _make_stage(self, in_channels, out_channels, repeats, groups):
            """
            Helper function to create a stage of ShuffleNet units.

            :param in_channels: Number of input channels.
            :param out_channels: Number of output channels.
            :param repeats: Number of ShuffleNet units in the stage.
            :param groups: Number of groups for group convolution.
            :return: nn.Sequential containing the stage.
            """
            layers = []
            layers.append(ShuffleNetUnit(in_channels, out_channels, groups))
            for _ in range(1, repeats):
                layers.append(ShuffleNetUnit(out_channels, out_channels, groups))
            return nn.Sequential(*layers)
    
        def forward(self, x):
            """
            Forward pass for ShuffleNet.

            :param x: Input tensor, shape (batch_size, 3, height, width)
            :return: Output tensor, shape (batch_size, num_classes)
            """
            x = F.relu(self.bn1(self.conv1(x)))
            x = self.maxpool(x)
        
            x = self.stage2(x)
            x = self.stage3(x)
            x = self.stage4(x)
        
            x = F.relu(self.bn5(self.conv5(x)))
            x = F.adaptive_avg_pool2d(x, (1, 1))
            x = x.view(x.size(0), -1)
            x = self.fc(x)
        
            return x

    # Test code
    batch_size = 10
    input_channels = 3
    height = 224
    width = 224
    num_classes = 1000

    def get_inputs():
        return [torch.rand(batch_size, input_channels, height, width)]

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