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
    _param_map = {'p_conv1_weight': 'conv1.weight', 'p_bn1_weight': 'bn1.weight', 'p_bn1_bias': 'bn1.bias', 'p_getattr_l__self___layer1___0___conv1_weight': 'layer1.0.conv1.weight', 'p_getattr_l__self___layer1___0___bn1_weight': 'layer1.0.bn1.weight', 'p_getattr_l__self___layer1___0___bn1_bias': 'layer1.0.bn1.bias', 'p_getattr_l__self___layer1___0___conv2_weight': 'layer1.0.conv2.weight', 'p_getattr_l__self___layer1___0___bn2_weight': 'layer1.0.bn2.weight', 'p_getattr_l__self___layer1___0___bn2_bias': 'layer1.0.bn2.bias', 'p_getattr_l__self___layer1___0___conv3_weight': 'layer1.0.conv3.weight', 'p_getattr_l__self___layer1___0___bn3_weight': 'layer1.0.bn3.weight', 'p_getattr_l__self___layer1___0___bn3_bias': 'layer1.0.bn3.bias', 'p_getattr_l__self___layer1___0___downsample_0_weight': 'layer1.0.downsample.0.weight', 'p_getattr_l__self___layer1___0___downsample_1_weight': 'layer1.0.downsample.1.weight', 'p_getattr_l__self___layer1___0___downsample_1_bias': 'layer1.0.downsample.1.bias', 'p_getattr_l__self___layer1___1___conv1_weight': 'layer1.1.conv1.weight', 'p_getattr_l__self___layer1___1___bn1_weight': 'layer1.1.bn1.weight', 'p_getattr_l__self___layer1___1___bn1_bias': 'layer1.1.bn1.bias', 'p_getattr_l__self___layer1___1___conv2_weight': 'layer1.1.conv2.weight', 'p_getattr_l__self___layer1___1___bn2_weight': 'layer1.1.bn2.weight', 'p_getattr_l__self___layer1___1___bn2_bias': 'layer1.1.bn2.bias', 'p_getattr_l__self___layer1___1___conv3_weight': 'layer1.1.conv3.weight', 'p_getattr_l__self___layer1___1___bn3_weight': 'layer1.1.bn3.weight', 'p_getattr_l__self___layer1___1___bn3_bias': 'layer1.1.bn3.bias', 'p_getattr_l__self___layer1___2___conv1_weight': 'layer1.2.conv1.weight', 'p_getattr_l__self___layer1___2___bn1_weight': 'layer1.2.bn1.weight', 'p_getattr_l__self___layer1___2___bn1_bias': 'layer1.2.bn1.bias', 'p_getattr_l__self___layer1___2___conv2_weight': 'layer1.2.conv2.weight', 'p_getattr_l__self___layer1___2___bn2_weight': 'layer1.2.bn2.weight', 'p_getattr_l__self___layer1___2___bn2_bias': 'layer1.2.bn2.bias', 'p_getattr_l__self___layer1___2___conv3_weight': 'layer1.2.conv3.weight', 'p_getattr_l__self___layer1___2___bn3_weight': 'layer1.2.bn3.weight', 'p_getattr_l__self___layer1___2___bn3_bias': 'layer1.2.bn3.bias', 'p_getattr_l__self___layer2___0___conv1_weight': 'layer2.0.conv1.weight', 'p_getattr_l__self___layer2___0___bn1_weight': 'layer2.0.bn1.weight', 'p_getattr_l__self___layer2___0___bn1_bias': 'layer2.0.bn1.bias', 'p_getattr_l__self___layer2___0___conv2_weight': 'layer2.0.conv2.weight', 'p_getattr_l__self___layer2___0___bn2_weight': 'layer2.0.bn2.weight', 'p_getattr_l__self___layer2___0___bn2_bias': 'layer2.0.bn2.bias', 'p_getattr_l__self___layer2___0___conv3_weight': 'layer2.0.conv3.weight', 'p_getattr_l__self___layer2___0___bn3_weight': 'layer2.0.bn3.weight', 'p_getattr_l__self___layer2___0___bn3_bias': 'layer2.0.bn3.bias', 'p_getattr_l__self___layer2___0___downsample_0_weight': 'layer2.0.downsample.0.weight', 'p_getattr_l__self___layer2___0___downsample_1_weight': 'layer2.0.downsample.1.weight', 'p_getattr_l__self___layer2___0___downsample_1_bias': 'layer2.0.downsample.1.bias', 'p_getattr_l__self___layer2___1___conv1_weight': 'layer2.1.conv1.weight', 'p_getattr_l__self___layer2___1___bn1_weight': 'layer2.1.bn1.weight', 'p_getattr_l__self___layer2___1___bn1_bias': 'layer2.1.bn1.bias', 'p_getattr_l__self___layer2___1___conv2_weight': 'layer2.1.conv2.weight', 'p_getattr_l__self___layer2___1___bn2_weight': 'layer2.1.bn2.weight', 'p_getattr_l__self___layer2___1___bn2_bias': 'layer2.1.bn2.bias', 'p_getattr_l__self___layer2___1___conv3_weight': 'layer2.1.conv3.weight', 'p_getattr_l__self___layer2___1___bn3_weight': 'layer2.1.bn3.weight', 'p_getattr_l__self___layer2___1___bn3_bias': 'layer2.1.bn3.bias', 'p_getattr_l__self___layer2___2___conv1_weight': 'layer2.2.conv1.weight', 'p_getattr_l__self___layer2___2___bn1_weight': 'layer2.2.bn1.weight', 'p_getattr_l__self___layer2___2___bn1_bias': 'layer2.2.bn1.bias', 'p_getattr_l__self___layer2___2___conv2_weight': 'layer2.2.conv2.weight', 'p_getattr_l__self___layer2___2___bn2_weight': 'layer2.2.bn2.weight', 'p_getattr_l__self___layer2___2___bn2_bias': 'layer2.2.bn2.bias', 'p_getattr_l__self___layer2___2___conv3_weight': 'layer2.2.conv3.weight', 'p_getattr_l__self___layer2___2___bn3_weight': 'layer2.2.bn3.weight', 'p_getattr_l__self___layer2___2___bn3_bias': 'layer2.2.bn3.bias', 'p_getattr_l__self___layer2___3___conv1_weight': 'layer2.3.conv1.weight', 'p_getattr_l__self___layer2___3___bn1_weight': 'layer2.3.bn1.weight', 'p_getattr_l__self___layer2___3___bn1_bias': 'layer2.3.bn1.bias', 'p_getattr_l__self___layer2___3___conv2_weight': 'layer2.3.conv2.weight', 'p_getattr_l__self___layer2___3___bn2_weight': 'layer2.3.bn2.weight', 'p_getattr_l__self___layer2___3___bn2_bias': 'layer2.3.bn2.bias', 'p_getattr_l__self___layer2___3___conv3_weight': 'layer2.3.conv3.weight', 'p_getattr_l__self___layer2___3___bn3_weight': 'layer2.3.bn3.weight', 'p_getattr_l__self___layer2___3___bn3_bias': 'layer2.3.bn3.bias', 'p_getattr_l__self___layer3___0___conv1_weight': 'layer3.0.conv1.weight', 'p_getattr_l__self___layer3___0___bn1_weight': 'layer3.0.bn1.weight', 'p_getattr_l__self___layer3___0___bn1_bias': 'layer3.0.bn1.bias', 'p_getattr_l__self___layer3___0___conv2_weight': 'layer3.0.conv2.weight', 'p_getattr_l__self___layer3___0___bn2_weight': 'layer3.0.bn2.weight', 'p_getattr_l__self___layer3___0___bn2_bias': 'layer3.0.bn2.bias', 'p_getattr_l__self___layer3___0___conv3_weight': 'layer3.0.conv3.weight', 'p_getattr_l__self___layer3___0___bn3_weight': 'layer3.0.bn3.weight', 'p_getattr_l__self___layer3___0___bn3_bias': 'layer3.0.bn3.bias', 'p_getattr_l__self___layer3___0___downsample_0_weight': 'layer3.0.downsample.0.weight', 'p_getattr_l__self___layer3___0___downsample_1_weight': 'layer3.0.downsample.1.weight', 'p_getattr_l__self___layer3___0___downsample_1_bias': 'layer3.0.downsample.1.bias', 'p_getattr_l__self___layer3___1___conv1_weight': 'layer3.1.conv1.weight', 'p_getattr_l__self___layer3___1___bn1_weight': 'layer3.1.bn1.weight', 'p_getattr_l__self___layer3___1___bn1_bias': 'layer3.1.bn1.bias', 'p_getattr_l__self___layer3___1___conv2_weight': 'layer3.1.conv2.weight', 'p_getattr_l__self___layer3___1___bn2_weight': 'layer3.1.bn2.weight', 'p_getattr_l__self___layer3___1___bn2_bias': 'layer3.1.bn2.bias', 'p_getattr_l__self___layer3___1___conv3_weight': 'layer3.1.conv3.weight', 'p_getattr_l__self___layer3___1___bn3_weight': 'layer3.1.bn3.weight', 'p_getattr_l__self___layer3___1___bn3_bias': 'layer3.1.bn3.bias', 'p_getattr_l__self___layer3___2___conv1_weight': 'layer3.2.conv1.weight', 'p_getattr_l__self___layer3___2___bn1_weight': 'layer3.2.bn1.weight', 'p_getattr_l__self___layer3___2___bn1_bias': 'layer3.2.bn1.bias', 'p_getattr_l__self___layer3___2___conv2_weight': 'layer3.2.conv2.weight', 'p_getattr_l__self___layer3___2___bn2_weight': 'layer3.2.bn2.weight', 'p_getattr_l__self___layer3___2___bn2_bias': 'layer3.2.bn2.bias', 'p_getattr_l__self___layer3___2___conv3_weight': 'layer3.2.conv3.weight', 'p_getattr_l__self___layer3___2___bn3_weight': 'layer3.2.bn3.weight', 'p_getattr_l__self___layer3___2___bn3_bias': 'layer3.2.bn3.bias', 'p_getattr_l__self___layer3___3___conv1_weight': 'layer3.3.conv1.weight', 'p_getattr_l__self___layer3___3___bn1_weight': 'layer3.3.bn1.weight', 'p_getattr_l__self___layer3___3___bn1_bias': 'layer3.3.bn1.bias', 'p_getattr_l__self___layer3___3___conv2_weight': 'layer3.3.conv2.weight', 'p_getattr_l__self___layer3___3___bn2_weight': 'layer3.3.bn2.weight', 'p_getattr_l__self___layer3___3___bn2_bias': 'layer3.3.bn2.bias', 'p_getattr_l__self___layer3___3___conv3_weight': 'layer3.3.conv3.weight', 'p_getattr_l__self___layer3___3___bn3_weight': 'layer3.3.bn3.weight', 'p_getattr_l__self___layer3___3___bn3_bias': 'layer3.3.bn3.bias', 'p_getattr_l__self___layer3___4___conv1_weight': 'layer3.4.conv1.weight', 'p_getattr_l__self___layer3___4___bn1_weight': 'layer3.4.bn1.weight', 'p_getattr_l__self___layer3___4___bn1_bias': 'layer3.4.bn1.bias', 'p_getattr_l__self___layer3___4___conv2_weight': 'layer3.4.conv2.weight', 'p_getattr_l__self___layer3___4___bn2_weight': 'layer3.4.bn2.weight', 'p_getattr_l__self___layer3___4___bn2_bias': 'layer3.4.bn2.bias', 'p_getattr_l__self___layer3___4___conv3_weight': 'layer3.4.conv3.weight', 'p_getattr_l__self___layer3___4___bn3_weight': 'layer3.4.bn3.weight', 'p_getattr_l__self___layer3___4___bn3_bias': 'layer3.4.bn3.bias', 'p_getattr_l__self___layer3___5___conv1_weight': 'layer3.5.conv1.weight', 'p_getattr_l__self___layer3___5___bn1_weight': 'layer3.5.bn1.weight', 'p_getattr_l__self___layer3___5___bn1_bias': 'layer3.5.bn1.bias', 'p_getattr_l__self___layer3___5___conv2_weight': 'layer3.5.conv2.weight', 'p_getattr_l__self___layer3___5___bn2_weight': 'layer3.5.bn2.weight', 'p_getattr_l__self___layer3___5___bn2_bias': 'layer3.5.bn2.bias', 'p_getattr_l__self___layer3___5___conv3_weight': 'layer3.5.conv3.weight', 'p_getattr_l__self___layer3___5___bn3_weight': 'layer3.5.bn3.weight', 'p_getattr_l__self___layer3___5___bn3_bias': 'layer3.5.bn3.bias', 'p_getattr_l__self___layer3___6___conv1_weight': 'layer3.6.conv1.weight', 'p_getattr_l__self___layer3___6___bn1_weight': 'layer3.6.bn1.weight', 'p_getattr_l__self___layer3___6___bn1_bias': 'layer3.6.bn1.bias', 'p_getattr_l__self___layer3___6___conv2_weight': 'layer3.6.conv2.weight', 'p_getattr_l__self___layer3___6___bn2_weight': 'layer3.6.bn2.weight', 'p_getattr_l__self___layer3___6___bn2_bias': 'layer3.6.bn2.bias', 'p_getattr_l__self___layer3___6___conv3_weight': 'layer3.6.conv3.weight', 'p_getattr_l__self___layer3___6___bn3_weight': 'layer3.6.bn3.weight', 'p_getattr_l__self___layer3___6___bn3_bias': 'layer3.6.bn3.bias', 'p_getattr_l__self___layer3___7___conv1_weight': 'layer3.7.conv1.weight', 'p_getattr_l__self___layer3___7___bn1_weight': 'layer3.7.bn1.weight', 'p_getattr_l__self___layer3___7___bn1_bias': 'layer3.7.bn1.bias', 'p_getattr_l__self___layer3___7___conv2_weight': 'layer3.7.conv2.weight', 'p_getattr_l__self___layer3___7___bn2_weight': 'layer3.7.bn2.weight', 'p_getattr_l__self___layer3___7___bn2_bias': 'layer3.7.bn2.bias', 'p_getattr_l__self___layer3___7___conv3_weight': 'layer3.7.conv3.weight', 'p_getattr_l__self___layer3___7___bn3_weight': 'layer3.7.bn3.weight', 'p_getattr_l__self___layer3___7___bn3_bias': 'layer3.7.bn3.bias', 'p_getattr_l__self___layer3___8___conv1_weight': 'layer3.8.conv1.weight', 'p_getattr_l__self___layer3___8___bn1_weight': 'layer3.8.bn1.weight', 'p_getattr_l__self___layer3___8___bn1_bias': 'layer3.8.bn1.bias', 'p_getattr_l__self___layer3___8___conv2_weight': 'layer3.8.conv2.weight', 'p_getattr_l__self___layer3___8___bn2_weight': 'layer3.8.bn2.weight', 'p_getattr_l__self___layer3___8___bn2_bias': 'layer3.8.bn2.bias', 'p_getattr_l__self___layer3___8___conv3_weight': 'layer3.8.conv3.weight', 'p_getattr_l__self___layer3___8___bn3_weight': 'layer3.8.bn3.weight', 'p_getattr_l__self___layer3___8___bn3_bias': 'layer3.8.bn3.bias', 'p_getattr_l__self___layer3___9___conv1_weight': 'layer3.9.conv1.weight', 'p_getattr_l__self___layer3___9___bn1_weight': 'layer3.9.bn1.weight', 'p_getattr_l__self___layer3___9___bn1_bias': 'layer3.9.bn1.bias', 'p_getattr_l__self___layer3___9___conv2_weight': 'layer3.9.conv2.weight', 'p_getattr_l__self___layer3___9___bn2_weight': 'layer3.9.bn2.weight', 'p_getattr_l__self___layer3___9___bn2_bias': 'layer3.9.bn2.bias', 'p_getattr_l__self___layer3___9___conv3_weight': 'layer3.9.conv3.weight', 'p_getattr_l__self___layer3___9___bn3_weight': 'layer3.9.bn3.weight', 'p_getattr_l__self___layer3___9___bn3_bias': 'layer3.9.bn3.bias', 'p_getattr_l__self___layer3___10___conv1_weight': 'layer3.10.conv1.weight', 'p_getattr_l__self___layer3___10___bn1_weight': 'layer3.10.bn1.weight', 'p_getattr_l__self___layer3___10___bn1_bias': 'layer3.10.bn1.bias', 'p_getattr_l__self___layer3___10___conv2_weight': 'layer3.10.conv2.weight', 'p_getattr_l__self___layer3___10___bn2_weight': 'layer3.10.bn2.weight', 'p_getattr_l__self___layer3___10___bn2_bias': 'layer3.10.bn2.bias', 'p_getattr_l__self___layer3___10___conv3_weight': 'layer3.10.conv3.weight', 'p_getattr_l__self___layer3___10___bn3_weight': 'layer3.10.bn3.weight', 'p_getattr_l__self___layer3___10___bn3_bias': 'layer3.10.bn3.bias', 'p_getattr_l__self___layer3___11___conv1_weight': 'layer3.11.conv1.weight', 'p_getattr_l__self___layer3___11___bn1_weight': 'layer3.11.bn1.weight', 'p_getattr_l__self___layer3___11___bn1_bias': 'layer3.11.bn1.bias', 'p_getattr_l__self___layer3___11___conv2_weight': 'layer3.11.conv2.weight', 'p_getattr_l__self___layer3___11___bn2_weight': 'layer3.11.bn2.weight', 'p_getattr_l__self___layer3___11___bn2_bias': 'layer3.11.bn2.bias', 'p_getattr_l__self___layer3___11___conv3_weight': 'layer3.11.conv3.weight', 'p_getattr_l__self___layer3___11___bn3_weight': 'layer3.11.bn3.weight', 'p_getattr_l__self___layer3___11___bn3_bias': 'layer3.11.bn3.bias', 'p_getattr_l__self___layer3___12___conv1_weight': 'layer3.12.conv1.weight', 'p_getattr_l__self___layer3___12___bn1_weight': 'layer3.12.bn1.weight', 'p_getattr_l__self___layer3___12___bn1_bias': 'layer3.12.bn1.bias', 'p_getattr_l__self___layer3___12___conv2_weight': 'layer3.12.conv2.weight', 'p_getattr_l__self___layer3___12___bn2_weight': 'layer3.12.bn2.weight', 'p_getattr_l__self___layer3___12___bn2_bias': 'layer3.12.bn2.bias', 'p_getattr_l__self___layer3___12___conv3_weight': 'layer3.12.conv3.weight', 'p_getattr_l__self___layer3___12___bn3_weight': 'layer3.12.bn3.weight', 'p_getattr_l__self___layer3___12___bn3_bias': 'layer3.12.bn3.bias', 'p_getattr_l__self___layer3___13___conv1_weight': 'layer3.13.conv1.weight', 'p_getattr_l__self___layer3___13___bn1_weight': 'layer3.13.bn1.weight', 'p_getattr_l__self___layer3___13___bn1_bias': 'layer3.13.bn1.bias', 'p_getattr_l__self___layer3___13___conv2_weight': 'layer3.13.conv2.weight', 'p_getattr_l__self___layer3___13___bn2_weight': 'layer3.13.bn2.weight', 'p_getattr_l__self___layer3___13___bn2_bias': 'layer3.13.bn2.bias', 'p_getattr_l__self___layer3___13___conv3_weight': 'layer3.13.conv3.weight', 'p_getattr_l__self___layer3___13___bn3_weight': 'layer3.13.bn3.weight', 'p_getattr_l__self___layer3___13___bn3_bias': 'layer3.13.bn3.bias', 'p_getattr_l__self___layer3___14___conv1_weight': 'layer3.14.conv1.weight', 'p_getattr_l__self___layer3___14___bn1_weight': 'layer3.14.bn1.weight', 'p_getattr_l__self___layer3___14___bn1_bias': 'layer3.14.bn1.bias', 'p_getattr_l__self___layer3___14___conv2_weight': 'layer3.14.conv2.weight', 'p_getattr_l__self___layer3___14___bn2_weight': 'layer3.14.bn2.weight', 'p_getattr_l__self___layer3___14___bn2_bias': 'layer3.14.bn2.bias', 'p_getattr_l__self___layer3___14___conv3_weight': 'layer3.14.conv3.weight', 'p_getattr_l__self___layer3___14___bn3_weight': 'layer3.14.bn3.weight', 'p_getattr_l__self___layer3___14___bn3_bias': 'layer3.14.bn3.bias', 'p_getattr_l__self___layer3___15___conv1_weight': 'layer3.15.conv1.weight', 'p_getattr_l__self___layer3___15___bn1_weight': 'layer3.15.bn1.weight', 'p_getattr_l__self___layer3___15___bn1_bias': 'layer3.15.bn1.bias', 'p_getattr_l__self___layer3___15___conv2_weight': 'layer3.15.conv2.weight', 'p_getattr_l__self___layer3___15___bn2_weight': 'layer3.15.bn2.weight', 'p_getattr_l__self___layer3___15___bn2_bias': 'layer3.15.bn2.bias', 'p_getattr_l__self___layer3___15___conv3_weight': 'layer3.15.conv3.weight', 'p_getattr_l__self___layer3___15___bn3_weight': 'layer3.15.bn3.weight', 'p_getattr_l__self___layer3___15___bn3_bias': 'layer3.15.bn3.bias', 'p_getattr_l__self___layer3___16___conv1_weight': 'layer3.16.conv1.weight', 'p_getattr_l__self___layer3___16___bn1_weight': 'layer3.16.bn1.weight', 'p_getattr_l__self___layer3___16___bn1_bias': 'layer3.16.bn1.bias', 'p_getattr_l__self___layer3___16___conv2_weight': 'layer3.16.conv2.weight', 'p_getattr_l__self___layer3___16___bn2_weight': 'layer3.16.bn2.weight', 'p_getattr_l__self___layer3___16___bn2_bias': 'layer3.16.bn2.bias', 'p_getattr_l__self___layer3___16___conv3_weight': 'layer3.16.conv3.weight', 'p_getattr_l__self___layer3___16___bn3_weight': 'layer3.16.bn3.weight', 'p_getattr_l__self___layer3___16___bn3_bias': 'layer3.16.bn3.bias', 'p_getattr_l__self___layer3___17___conv1_weight': 'layer3.17.conv1.weight', 'p_getattr_l__self___layer3___17___bn1_weight': 'layer3.17.bn1.weight', 'p_getattr_l__self___layer3___17___bn1_bias': 'layer3.17.bn1.bias', 'p_getattr_l__self___layer3___17___conv2_weight': 'layer3.17.conv2.weight', 'p_getattr_l__self___layer3___17___bn2_weight': 'layer3.17.bn2.weight', 'p_getattr_l__self___layer3___17___bn2_bias': 'layer3.17.bn2.bias', 'p_getattr_l__self___layer3___17___conv3_weight': 'layer3.17.conv3.weight', 'p_getattr_l__self___layer3___17___bn3_weight': 'layer3.17.bn3.weight', 'p_getattr_l__self___layer3___17___bn3_bias': 'layer3.17.bn3.bias', 'p_getattr_l__self___layer3___18___conv1_weight': 'layer3.18.conv1.weight', 'p_getattr_l__self___layer3___18___bn1_weight': 'layer3.18.bn1.weight', 'p_getattr_l__self___layer3___18___bn1_bias': 'layer3.18.bn1.bias', 'p_getattr_l__self___layer3___18___conv2_weight': 'layer3.18.conv2.weight', 'p_getattr_l__self___layer3___18___bn2_weight': 'layer3.18.bn2.weight', 'p_getattr_l__self___layer3___18___bn2_bias': 'layer3.18.bn2.bias', 'p_getattr_l__self___layer3___18___conv3_weight': 'layer3.18.conv3.weight', 'p_getattr_l__self___layer3___18___bn3_weight': 'layer3.18.bn3.weight', 'p_getattr_l__self___layer3___18___bn3_bias': 'layer3.18.bn3.bias', 'p_getattr_l__self___layer3___19___conv1_weight': 'layer3.19.conv1.weight', 'p_getattr_l__self___layer3___19___bn1_weight': 'layer3.19.bn1.weight', 'p_getattr_l__self___layer3___19___bn1_bias': 'layer3.19.bn1.bias', 'p_getattr_l__self___layer3___19___conv2_weight': 'layer3.19.conv2.weight', 'p_getattr_l__self___layer3___19___bn2_weight': 'layer3.19.bn2.weight', 'p_getattr_l__self___layer3___19___bn2_bias': 'layer3.19.bn2.bias', 'p_getattr_l__self___layer3___19___conv3_weight': 'layer3.19.conv3.weight', 'p_getattr_l__self___layer3___19___bn3_weight': 'layer3.19.bn3.weight', 'p_getattr_l__self___layer3___19___bn3_bias': 'layer3.19.bn3.bias', 'p_getattr_l__self___layer3___20___conv1_weight': 'layer3.20.conv1.weight', 'p_getattr_l__self___layer3___20___bn1_weight': 'layer3.20.bn1.weight', 'p_getattr_l__self___layer3___20___bn1_bias': 'layer3.20.bn1.bias', 'p_getattr_l__self___layer3___20___conv2_weight': 'layer3.20.conv2.weight', 'p_getattr_l__self___layer3___20___bn2_weight': 'layer3.20.bn2.weight', 'p_getattr_l__self___layer3___20___bn2_bias': 'layer3.20.bn2.bias', 'p_getattr_l__self___layer3___20___conv3_weight': 'layer3.20.conv3.weight', 'p_getattr_l__self___layer3___20___bn3_weight': 'layer3.20.bn3.weight', 'p_getattr_l__self___layer3___20___bn3_bias': 'layer3.20.bn3.bias', 'p_getattr_l__self___layer3___21___conv1_weight': 'layer3.21.conv1.weight', 'p_getattr_l__self___layer3___21___bn1_weight': 'layer3.21.bn1.weight', 'p_getattr_l__self___layer3___21___bn1_bias': 'layer3.21.bn1.bias', 'p_getattr_l__self___layer3___21___conv2_weight': 'layer3.21.conv2.weight', 'p_getattr_l__self___layer3___21___bn2_weight': 'layer3.21.bn2.weight', 'p_getattr_l__self___layer3___21___bn2_bias': 'layer3.21.bn2.bias', 'p_getattr_l__self___layer3___21___conv3_weight': 'layer3.21.conv3.weight', 'p_getattr_l__self___layer3___21___bn3_weight': 'layer3.21.bn3.weight', 'p_getattr_l__self___layer3___21___bn3_bias': 'layer3.21.bn3.bias', 'p_getattr_l__self___layer3___22___conv1_weight': 'layer3.22.conv1.weight', 'p_getattr_l__self___layer3___22___bn1_weight': 'layer3.22.bn1.weight', 'p_getattr_l__self___layer3___22___bn1_bias': 'layer3.22.bn1.bias', 'p_getattr_l__self___layer3___22___conv2_weight': 'layer3.22.conv2.weight', 'p_getattr_l__self___layer3___22___bn2_weight': 'layer3.22.bn2.weight', 'p_getattr_l__self___layer3___22___bn2_bias': 'layer3.22.bn2.bias', 'p_getattr_l__self___layer3___22___conv3_weight': 'layer3.22.conv3.weight', 'p_getattr_l__self___layer3___22___bn3_weight': 'layer3.22.bn3.weight', 'p_getattr_l__self___layer3___22___bn3_bias': 'layer3.22.bn3.bias', 'p_getattr_l__self___layer4___0___conv1_weight': 'layer4.0.conv1.weight', 'p_getattr_l__self___layer4___0___bn1_weight': 'layer4.0.bn1.weight', 'p_getattr_l__self___layer4___0___bn1_bias': 'layer4.0.bn1.bias', 'p_getattr_l__self___layer4___0___conv2_weight': 'layer4.0.conv2.weight', 'p_getattr_l__self___layer4___0___bn2_weight': 'layer4.0.bn2.weight', 'p_getattr_l__self___layer4___0___bn2_bias': 'layer4.0.bn2.bias', 'p_getattr_l__self___layer4___0___conv3_weight': 'layer4.0.conv3.weight', 'p_getattr_l__self___layer4___0___bn3_weight': 'layer4.0.bn3.weight', 'p_getattr_l__self___layer4___0___bn3_bias': 'layer4.0.bn3.bias', 'p_getattr_l__self___layer4___0___downsample_0_weight': 'layer4.0.downsample.0.weight', 'p_getattr_l__self___layer4___0___downsample_1_weight': 'layer4.0.downsample.1.weight', 'p_getattr_l__self___layer4___0___downsample_1_bias': 'layer4.0.downsample.1.bias', 'p_getattr_l__self___layer4___1___conv1_weight': 'layer4.1.conv1.weight', 'p_getattr_l__self___layer4___1___bn1_weight': 'layer4.1.bn1.weight', 'p_getattr_l__self___layer4___1___bn1_bias': 'layer4.1.bn1.bias', 'p_getattr_l__self___layer4___1___conv2_weight': 'layer4.1.conv2.weight', 'p_getattr_l__self___layer4___1___bn2_weight': 'layer4.1.bn2.weight', 'p_getattr_l__self___layer4___1___bn2_bias': 'layer4.1.bn2.bias', 'p_getattr_l__self___layer4___1___conv3_weight': 'layer4.1.conv3.weight', 'p_getattr_l__self___layer4___1___bn3_weight': 'layer4.1.bn3.weight', 'p_getattr_l__self___layer4___1___bn3_bias': 'layer4.1.bn3.bias', 'p_getattr_l__self___layer4___2___conv1_weight': 'layer4.2.conv1.weight', 'p_getattr_l__self___layer4___2___bn1_weight': 'layer4.2.bn1.weight', 'p_getattr_l__self___layer4___2___bn1_bias': 'layer4.2.bn1.bias', 'p_getattr_l__self___layer4___2___conv2_weight': 'layer4.2.conv2.weight', 'p_getattr_l__self___layer4___2___bn2_weight': 'layer4.2.bn2.weight', 'p_getattr_l__self___layer4___2___bn2_bias': 'layer4.2.bn2.bias', 'p_getattr_l__self___layer4___2___conv3_weight': 'layer4.2.conv3.weight', 'p_getattr_l__self___layer4___2___bn3_weight': 'layer4.2.bn3.weight', 'p_getattr_l__self___layer4___2___bn3_bias': 'layer4.2.bn3.bias', 'p_fc_weight': 'fc.weight', 'p_fc_bias': 'fc.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_bn1_running_mean': 'bn1.running_mean', 'b_bn1_running_var': 'bn1.running_var', 'b_bn1_num_batches_tracked': 'bn1.num_batches_tracked', 'b_getattr_l__self___layer1___0___bn1_running_mean': 'layer1.0.bn1.running_mean', 'b_getattr_l__self___layer1___0___bn1_running_var': 'layer1.0.bn1.running_var', 'b_getattr_l__self___layer1___0___bn1_num_batches_tracked': 'layer1.0.bn1.num_batches_tracked', 'b_getattr_l__self___layer1___0___bn2_running_mean': 'layer1.0.bn2.running_mean', 'b_getattr_l__self___layer1___0___bn2_running_var': 'layer1.0.bn2.running_var', 'b_getattr_l__self___layer1___0___bn2_num_batches_tracked': 'layer1.0.bn2.num_batches_tracked', 'b_getattr_l__self___layer1___0___bn3_running_mean': 'layer1.0.bn3.running_mean', 'b_getattr_l__self___layer1___0___bn3_running_var': 'layer1.0.bn3.running_var', 'b_getattr_l__self___layer1___0___bn3_num_batches_tracked': 'layer1.0.bn3.num_batches_tracked', 'b_getattr_l__self___layer1___0___downsample_1_running_mean': 'layer1.0.downsample.1.running_mean', 'b_getattr_l__self___layer1___0___downsample_1_running_var': 'layer1.0.downsample.1.running_var', 'b_getattr_l__self___layer1___0___downsample_1_num_batches_tracked': 'layer1.0.downsample.1.num_batches_tracked', 'b_getattr_l__self___layer1___1___bn1_running_mean': 'layer1.1.bn1.running_mean', 'b_getattr_l__self___layer1___1___bn1_running_var': 'layer1.1.bn1.running_var', 'b_getattr_l__self___layer1___1___bn1_num_batches_tracked': 'layer1.1.bn1.num_batches_tracked', 'b_getattr_l__self___layer1___1___bn2_running_mean': 'layer1.1.bn2.running_mean', 'b_getattr_l__self___layer1___1___bn2_running_var': 'layer1.1.bn2.running_var', 'b_getattr_l__self___layer1___1___bn2_num_batches_tracked': 'layer1.1.bn2.num_batches_tracked', 'b_getattr_l__self___layer1___1___bn3_running_mean': 'layer1.1.bn3.running_mean', 'b_getattr_l__self___layer1___1___bn3_running_var': 'layer1.1.bn3.running_var', 'b_getattr_l__self___layer1___1___bn3_num_batches_tracked': 'layer1.1.bn3.num_batches_tracked', 'b_getattr_l__self___layer1___2___bn1_running_mean': 'layer1.2.bn1.running_mean', 'b_getattr_l__self___layer1___2___bn1_running_var': 'layer1.2.bn1.running_var', 'b_getattr_l__self___layer1___2___bn1_num_batches_tracked': 'layer1.2.bn1.num_batches_tracked', 'b_getattr_l__self___layer1___2___bn2_running_mean': 'layer1.2.bn2.running_mean', 'b_getattr_l__self___layer1___2___bn2_running_var': 'layer1.2.bn2.running_var', 'b_getattr_l__self___layer1___2___bn2_num_batches_tracked': 'layer1.2.bn2.num_batches_tracked', 'b_getattr_l__self___layer1___2___bn3_running_mean': 'layer1.2.bn3.running_mean', 'b_getattr_l__self___layer1___2___bn3_running_var': 'layer1.2.bn3.running_var', 'b_getattr_l__self___layer1___2___bn3_num_batches_tracked': 'layer1.2.bn3.num_batches_tracked', 'b_getattr_l__self___layer2___0___bn1_running_mean': 'layer2.0.bn1.running_mean', 'b_getattr_l__self___layer2___0___bn1_running_var': 'layer2.0.bn1.running_var', 'b_getattr_l__self___layer2___0___bn1_num_batches_tracked': 'layer2.0.bn1.num_batches_tracked', 'b_getattr_l__self___layer2___0___bn2_running_mean': 'layer2.0.bn2.running_mean', 'b_getattr_l__self___layer2___0___bn2_running_var': 'layer2.0.bn2.running_var', 'b_getattr_l__self___layer2___0___bn2_num_batches_tracked': 'layer2.0.bn2.num_batches_tracked', 'b_getattr_l__self___layer2___0___bn3_running_mean': 'layer2.0.bn3.running_mean', 'b_getattr_l__self___layer2___0___bn3_running_var': 'layer2.0.bn3.running_var', 'b_getattr_l__self___layer2___0___bn3_num_batches_tracked': 'layer2.0.bn3.num_batches_tracked', 'b_getattr_l__self___layer2___0___downsample_1_running_mean': 'layer2.0.downsample.1.running_mean', 'b_getattr_l__self___layer2___0___downsample_1_running_var': 'layer2.0.downsample.1.running_var', 'b_getattr_l__self___layer2___0___downsample_1_num_batches_tracked': 'layer2.0.downsample.1.num_batches_tracked', 'b_getattr_l__self___layer2___1___bn1_running_mean': 'layer2.1.bn1.running_mean', 'b_getattr_l__self___layer2___1___bn1_running_var': 'layer2.1.bn1.running_var', 'b_getattr_l__self___layer2___1___bn1_num_batches_tracked': 'layer2.1.bn1.num_batches_tracked', 'b_getattr_l__self___layer2___1___bn2_running_mean': 'layer2.1.bn2.running_mean', 'b_getattr_l__self___layer2___1___bn2_running_var': 'layer2.1.bn2.running_var', 'b_getattr_l__self___layer2___1___bn2_num_batches_tracked': 'layer2.1.bn2.num_batches_tracked', 'b_getattr_l__self___layer2___1___bn3_running_mean': 'layer2.1.bn3.running_mean', 'b_getattr_l__self___layer2___1___bn3_running_var': 'layer2.1.bn3.running_var', 'b_getattr_l__self___layer2___1___bn3_num_batches_tracked': 'layer2.1.bn3.num_batches_tracked', 'b_getattr_l__self___layer2___2___bn1_running_mean': 'layer2.2.bn1.running_mean', 'b_getattr_l__self___layer2___2___bn1_running_var': 'layer2.2.bn1.running_var', 'b_getattr_l__self___layer2___2___bn1_num_batches_tracked': 'layer2.2.bn1.num_batches_tracked', 'b_getattr_l__self___layer2___2___bn2_running_mean': 'layer2.2.bn2.running_mean', 'b_getattr_l__self___layer2___2___bn2_running_var': 'layer2.2.bn2.running_var', 'b_getattr_l__self___layer2___2___bn2_num_batches_tracked': 'layer2.2.bn2.num_batches_tracked', 'b_getattr_l__self___layer2___2___bn3_running_mean': 'layer2.2.bn3.running_mean', 'b_getattr_l__self___layer2___2___bn3_running_var': 'layer2.2.bn3.running_var', 'b_getattr_l__self___layer2___2___bn3_num_batches_tracked': 'layer2.2.bn3.num_batches_tracked', 'b_getattr_l__self___layer2___3___bn1_running_mean': 'layer2.3.bn1.running_mean', 'b_getattr_l__self___layer2___3___bn1_running_var': 'layer2.3.bn1.running_var', 'b_getattr_l__self___layer2___3___bn1_num_batches_tracked': 'layer2.3.bn1.num_batches_tracked', 'b_getattr_l__self___layer2___3___bn2_running_mean': 'layer2.3.bn2.running_mean', 'b_getattr_l__self___layer2___3___bn2_running_var': 'layer2.3.bn2.running_var', 'b_getattr_l__self___layer2___3___bn2_num_batches_tracked': 'layer2.3.bn2.num_batches_tracked', 'b_getattr_l__self___layer2___3___bn3_running_mean': 'layer2.3.bn3.running_mean', 'b_getattr_l__self___layer2___3___bn3_running_var': 'layer2.3.bn3.running_var', 'b_getattr_l__self___layer2___3___bn3_num_batches_tracked': 'layer2.3.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___0___bn1_running_mean': 'layer3.0.bn1.running_mean', 'b_getattr_l__self___layer3___0___bn1_running_var': 'layer3.0.bn1.running_var', 'b_getattr_l__self___layer3___0___bn1_num_batches_tracked': 'layer3.0.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___0___bn2_running_mean': 'layer3.0.bn2.running_mean', 'b_getattr_l__self___layer3___0___bn2_running_var': 'layer3.0.bn2.running_var', 'b_getattr_l__self___layer3___0___bn2_num_batches_tracked': 'layer3.0.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___0___bn3_running_mean': 'layer3.0.bn3.running_mean', 'b_getattr_l__self___layer3___0___bn3_running_var': 'layer3.0.bn3.running_var', 'b_getattr_l__self___layer3___0___bn3_num_batches_tracked': 'layer3.0.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___0___downsample_1_running_mean': 'layer3.0.downsample.1.running_mean', 'b_getattr_l__self___layer3___0___downsample_1_running_var': 'layer3.0.downsample.1.running_var', 'b_getattr_l__self___layer3___0___downsample_1_num_batches_tracked': 'layer3.0.downsample.1.num_batches_tracked', 'b_getattr_l__self___layer3___1___bn1_running_mean': 'layer3.1.bn1.running_mean', 'b_getattr_l__self___layer3___1___bn1_running_var': 'layer3.1.bn1.running_var', 'b_getattr_l__self___layer3___1___bn1_num_batches_tracked': 'layer3.1.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___1___bn2_running_mean': 'layer3.1.bn2.running_mean', 'b_getattr_l__self___layer3___1___bn2_running_var': 'layer3.1.bn2.running_var', 'b_getattr_l__self___layer3___1___bn2_num_batches_tracked': 'layer3.1.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___1___bn3_running_mean': 'layer3.1.bn3.running_mean', 'b_getattr_l__self___layer3___1___bn3_running_var': 'layer3.1.bn3.running_var', 'b_getattr_l__self___layer3___1___bn3_num_batches_tracked': 'layer3.1.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___2___bn1_running_mean': 'layer3.2.bn1.running_mean', 'b_getattr_l__self___layer3___2___bn1_running_var': 'layer3.2.bn1.running_var', 'b_getattr_l__self___layer3___2___bn1_num_batches_tracked': 'layer3.2.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___2___bn2_running_mean': 'layer3.2.bn2.running_mean', 'b_getattr_l__self___layer3___2___bn2_running_var': 'layer3.2.bn2.running_var', 'b_getattr_l__self___layer3___2___bn2_num_batches_tracked': 'layer3.2.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___2___bn3_running_mean': 'layer3.2.bn3.running_mean', 'b_getattr_l__self___layer3___2___bn3_running_var': 'layer3.2.bn3.running_var', 'b_getattr_l__self___layer3___2___bn3_num_batches_tracked': 'layer3.2.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___3___bn1_running_mean': 'layer3.3.bn1.running_mean', 'b_getattr_l__self___layer3___3___bn1_running_var': 'layer3.3.bn1.running_var', 'b_getattr_l__self___layer3___3___bn1_num_batches_tracked': 'layer3.3.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___3___bn2_running_mean': 'layer3.3.bn2.running_mean', 'b_getattr_l__self___layer3___3___bn2_running_var': 'layer3.3.bn2.running_var', 'b_getattr_l__self___layer3___3___bn2_num_batches_tracked': 'layer3.3.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___3___bn3_running_mean': 'layer3.3.bn3.running_mean', 'b_getattr_l__self___layer3___3___bn3_running_var': 'layer3.3.bn3.running_var', 'b_getattr_l__self___layer3___3___bn3_num_batches_tracked': 'layer3.3.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___4___bn1_running_mean': 'layer3.4.bn1.running_mean', 'b_getattr_l__self___layer3___4___bn1_running_var': 'layer3.4.bn1.running_var', 'b_getattr_l__self___layer3___4___bn1_num_batches_tracked': 'layer3.4.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___4___bn2_running_mean': 'layer3.4.bn2.running_mean', 'b_getattr_l__self___layer3___4___bn2_running_var': 'layer3.4.bn2.running_var', 'b_getattr_l__self___layer3___4___bn2_num_batches_tracked': 'layer3.4.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___4___bn3_running_mean': 'layer3.4.bn3.running_mean', 'b_getattr_l__self___layer3___4___bn3_running_var': 'layer3.4.bn3.running_var', 'b_getattr_l__self___layer3___4___bn3_num_batches_tracked': 'layer3.4.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___5___bn1_running_mean': 'layer3.5.bn1.running_mean', 'b_getattr_l__self___layer3___5___bn1_running_var': 'layer3.5.bn1.running_var', 'b_getattr_l__self___layer3___5___bn1_num_batches_tracked': 'layer3.5.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___5___bn2_running_mean': 'layer3.5.bn2.running_mean', 'b_getattr_l__self___layer3___5___bn2_running_var': 'layer3.5.bn2.running_var', 'b_getattr_l__self___layer3___5___bn2_num_batches_tracked': 'layer3.5.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___5___bn3_running_mean': 'layer3.5.bn3.running_mean', 'b_getattr_l__self___layer3___5___bn3_running_var': 'layer3.5.bn3.running_var', 'b_getattr_l__self___layer3___5___bn3_num_batches_tracked': 'layer3.5.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___6___bn1_running_mean': 'layer3.6.bn1.running_mean', 'b_getattr_l__self___layer3___6___bn1_running_var': 'layer3.6.bn1.running_var', 'b_getattr_l__self___layer3___6___bn1_num_batches_tracked': 'layer3.6.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___6___bn2_running_mean': 'layer3.6.bn2.running_mean', 'b_getattr_l__self___layer3___6___bn2_running_var': 'layer3.6.bn2.running_var', 'b_getattr_l__self___layer3___6___bn2_num_batches_tracked': 'layer3.6.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___6___bn3_running_mean': 'layer3.6.bn3.running_mean', 'b_getattr_l__self___layer3___6___bn3_running_var': 'layer3.6.bn3.running_var', 'b_getattr_l__self___layer3___6___bn3_num_batches_tracked': 'layer3.6.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___7___bn1_running_mean': 'layer3.7.bn1.running_mean', 'b_getattr_l__self___layer3___7___bn1_running_var': 'layer3.7.bn1.running_var', 'b_getattr_l__self___layer3___7___bn1_num_batches_tracked': 'layer3.7.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___7___bn2_running_mean': 'layer3.7.bn2.running_mean', 'b_getattr_l__self___layer3___7___bn2_running_var': 'layer3.7.bn2.running_var', 'b_getattr_l__self___layer3___7___bn2_num_batches_tracked': 'layer3.7.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___7___bn3_running_mean': 'layer3.7.bn3.running_mean', 'b_getattr_l__self___layer3___7___bn3_running_var': 'layer3.7.bn3.running_var', 'b_getattr_l__self___layer3___7___bn3_num_batches_tracked': 'layer3.7.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___8___bn1_running_mean': 'layer3.8.bn1.running_mean', 'b_getattr_l__self___layer3___8___bn1_running_var': 'layer3.8.bn1.running_var', 'b_getattr_l__self___layer3___8___bn1_num_batches_tracked': 'layer3.8.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___8___bn2_running_mean': 'layer3.8.bn2.running_mean', 'b_getattr_l__self___layer3___8___bn2_running_var': 'layer3.8.bn2.running_var', 'b_getattr_l__self___layer3___8___bn2_num_batches_tracked': 'layer3.8.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___8___bn3_running_mean': 'layer3.8.bn3.running_mean', 'b_getattr_l__self___layer3___8___bn3_running_var': 'layer3.8.bn3.running_var', 'b_getattr_l__self___layer3___8___bn3_num_batches_tracked': 'layer3.8.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___9___bn1_running_mean': 'layer3.9.bn1.running_mean', 'b_getattr_l__self___layer3___9___bn1_running_var': 'layer3.9.bn1.running_var', 'b_getattr_l__self___layer3___9___bn1_num_batches_tracked': 'layer3.9.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___9___bn2_running_mean': 'layer3.9.bn2.running_mean', 'b_getattr_l__self___layer3___9___bn2_running_var': 'layer3.9.bn2.running_var', 'b_getattr_l__self___layer3___9___bn2_num_batches_tracked': 'layer3.9.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___9___bn3_running_mean': 'layer3.9.bn3.running_mean', 'b_getattr_l__self___layer3___9___bn3_running_var': 'layer3.9.bn3.running_var', 'b_getattr_l__self___layer3___9___bn3_num_batches_tracked': 'layer3.9.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___10___bn1_running_mean': 'layer3.10.bn1.running_mean', 'b_getattr_l__self___layer3___10___bn1_running_var': 'layer3.10.bn1.running_var', 'b_getattr_l__self___layer3___10___bn1_num_batches_tracked': 'layer3.10.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___10___bn2_running_mean': 'layer3.10.bn2.running_mean', 'b_getattr_l__self___layer3___10___bn2_running_var': 'layer3.10.bn2.running_var', 'b_getattr_l__self___layer3___10___bn2_num_batches_tracked': 'layer3.10.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___10___bn3_running_mean': 'layer3.10.bn3.running_mean', 'b_getattr_l__self___layer3___10___bn3_running_var': 'layer3.10.bn3.running_var', 'b_getattr_l__self___layer3___10___bn3_num_batches_tracked': 'layer3.10.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___11___bn1_running_mean': 'layer3.11.bn1.running_mean', 'b_getattr_l__self___layer3___11___bn1_running_var': 'layer3.11.bn1.running_var', 'b_getattr_l__self___layer3___11___bn1_num_batches_tracked': 'layer3.11.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___11___bn2_running_mean': 'layer3.11.bn2.running_mean', 'b_getattr_l__self___layer3___11___bn2_running_var': 'layer3.11.bn2.running_var', 'b_getattr_l__self___layer3___11___bn2_num_batches_tracked': 'layer3.11.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___11___bn3_running_mean': 'layer3.11.bn3.running_mean', 'b_getattr_l__self___layer3___11___bn3_running_var': 'layer3.11.bn3.running_var', 'b_getattr_l__self___layer3___11___bn3_num_batches_tracked': 'layer3.11.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___12___bn1_running_mean': 'layer3.12.bn1.running_mean', 'b_getattr_l__self___layer3___12___bn1_running_var': 'layer3.12.bn1.running_var', 'b_getattr_l__self___layer3___12___bn1_num_batches_tracked': 'layer3.12.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___12___bn2_running_mean': 'layer3.12.bn2.running_mean', 'b_getattr_l__self___layer3___12___bn2_running_var': 'layer3.12.bn2.running_var', 'b_getattr_l__self___layer3___12___bn2_num_batches_tracked': 'layer3.12.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___12___bn3_running_mean': 'layer3.12.bn3.running_mean', 'b_getattr_l__self___layer3___12___bn3_running_var': 'layer3.12.bn3.running_var', 'b_getattr_l__self___layer3___12___bn3_num_batches_tracked': 'layer3.12.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___13___bn1_running_mean': 'layer3.13.bn1.running_mean', 'b_getattr_l__self___layer3___13___bn1_running_var': 'layer3.13.bn1.running_var', 'b_getattr_l__self___layer3___13___bn1_num_batches_tracked': 'layer3.13.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___13___bn2_running_mean': 'layer3.13.bn2.running_mean', 'b_getattr_l__self___layer3___13___bn2_running_var': 'layer3.13.bn2.running_var', 'b_getattr_l__self___layer3___13___bn2_num_batches_tracked': 'layer3.13.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___13___bn3_running_mean': 'layer3.13.bn3.running_mean', 'b_getattr_l__self___layer3___13___bn3_running_var': 'layer3.13.bn3.running_var', 'b_getattr_l__self___layer3___13___bn3_num_batches_tracked': 'layer3.13.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___14___bn1_running_mean': 'layer3.14.bn1.running_mean', 'b_getattr_l__self___layer3___14___bn1_running_var': 'layer3.14.bn1.running_var', 'b_getattr_l__self___layer3___14___bn1_num_batches_tracked': 'layer3.14.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___14___bn2_running_mean': 'layer3.14.bn2.running_mean', 'b_getattr_l__self___layer3___14___bn2_running_var': 'layer3.14.bn2.running_var', 'b_getattr_l__self___layer3___14___bn2_num_batches_tracked': 'layer3.14.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___14___bn3_running_mean': 'layer3.14.bn3.running_mean', 'b_getattr_l__self___layer3___14___bn3_running_var': 'layer3.14.bn3.running_var', 'b_getattr_l__self___layer3___14___bn3_num_batches_tracked': 'layer3.14.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___15___bn1_running_mean': 'layer3.15.bn1.running_mean', 'b_getattr_l__self___layer3___15___bn1_running_var': 'layer3.15.bn1.running_var', 'b_getattr_l__self___layer3___15___bn1_num_batches_tracked': 'layer3.15.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___15___bn2_running_mean': 'layer3.15.bn2.running_mean', 'b_getattr_l__self___layer3___15___bn2_running_var': 'layer3.15.bn2.running_var', 'b_getattr_l__self___layer3___15___bn2_num_batches_tracked': 'layer3.15.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___15___bn3_running_mean': 'layer3.15.bn3.running_mean', 'b_getattr_l__self___layer3___15___bn3_running_var': 'layer3.15.bn3.running_var', 'b_getattr_l__self___layer3___15___bn3_num_batches_tracked': 'layer3.15.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___16___bn1_running_mean': 'layer3.16.bn1.running_mean', 'b_getattr_l__self___layer3___16___bn1_running_var': 'layer3.16.bn1.running_var', 'b_getattr_l__self___layer3___16___bn1_num_batches_tracked': 'layer3.16.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___16___bn2_running_mean': 'layer3.16.bn2.running_mean', 'b_getattr_l__self___layer3___16___bn2_running_var': 'layer3.16.bn2.running_var', 'b_getattr_l__self___layer3___16___bn2_num_batches_tracked': 'layer3.16.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___16___bn3_running_mean': 'layer3.16.bn3.running_mean', 'b_getattr_l__self___layer3___16___bn3_running_var': 'layer3.16.bn3.running_var', 'b_getattr_l__self___layer3___16___bn3_num_batches_tracked': 'layer3.16.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___17___bn1_running_mean': 'layer3.17.bn1.running_mean', 'b_getattr_l__self___layer3___17___bn1_running_var': 'layer3.17.bn1.running_var', 'b_getattr_l__self___layer3___17___bn1_num_batches_tracked': 'layer3.17.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___17___bn2_running_mean': 'layer3.17.bn2.running_mean', 'b_getattr_l__self___layer3___17___bn2_running_var': 'layer3.17.bn2.running_var', 'b_getattr_l__self___layer3___17___bn2_num_batches_tracked': 'layer3.17.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___17___bn3_running_mean': 'layer3.17.bn3.running_mean', 'b_getattr_l__self___layer3___17___bn3_running_var': 'layer3.17.bn3.running_var', 'b_getattr_l__self___layer3___17___bn3_num_batches_tracked': 'layer3.17.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___18___bn1_running_mean': 'layer3.18.bn1.running_mean', 'b_getattr_l__self___layer3___18___bn1_running_var': 'layer3.18.bn1.running_var', 'b_getattr_l__self___layer3___18___bn1_num_batches_tracked': 'layer3.18.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___18___bn2_running_mean': 'layer3.18.bn2.running_mean', 'b_getattr_l__self___layer3___18___bn2_running_var': 'layer3.18.bn2.running_var', 'b_getattr_l__self___layer3___18___bn2_num_batches_tracked': 'layer3.18.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___18___bn3_running_mean': 'layer3.18.bn3.running_mean', 'b_getattr_l__self___layer3___18___bn3_running_var': 'layer3.18.bn3.running_var', 'b_getattr_l__self___layer3___18___bn3_num_batches_tracked': 'layer3.18.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___19___bn1_running_mean': 'layer3.19.bn1.running_mean', 'b_getattr_l__self___layer3___19___bn1_running_var': 'layer3.19.bn1.running_var', 'b_getattr_l__self___layer3___19___bn1_num_batches_tracked': 'layer3.19.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___19___bn2_running_mean': 'layer3.19.bn2.running_mean', 'b_getattr_l__self___layer3___19___bn2_running_var': 'layer3.19.bn2.running_var', 'b_getattr_l__self___layer3___19___bn2_num_batches_tracked': 'layer3.19.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___19___bn3_running_mean': 'layer3.19.bn3.running_mean', 'b_getattr_l__self___layer3___19___bn3_running_var': 'layer3.19.bn3.running_var', 'b_getattr_l__self___layer3___19___bn3_num_batches_tracked': 'layer3.19.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___20___bn1_running_mean': 'layer3.20.bn1.running_mean', 'b_getattr_l__self___layer3___20___bn1_running_var': 'layer3.20.bn1.running_var', 'b_getattr_l__self___layer3___20___bn1_num_batches_tracked': 'layer3.20.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___20___bn2_running_mean': 'layer3.20.bn2.running_mean', 'b_getattr_l__self___layer3___20___bn2_running_var': 'layer3.20.bn2.running_var', 'b_getattr_l__self___layer3___20___bn2_num_batches_tracked': 'layer3.20.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___20___bn3_running_mean': 'layer3.20.bn3.running_mean', 'b_getattr_l__self___layer3___20___bn3_running_var': 'layer3.20.bn3.running_var', 'b_getattr_l__self___layer3___20___bn3_num_batches_tracked': 'layer3.20.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___21___bn1_running_mean': 'layer3.21.bn1.running_mean', 'b_getattr_l__self___layer3___21___bn1_running_var': 'layer3.21.bn1.running_var', 'b_getattr_l__self___layer3___21___bn1_num_batches_tracked': 'layer3.21.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___21___bn2_running_mean': 'layer3.21.bn2.running_mean', 'b_getattr_l__self___layer3___21___bn2_running_var': 'layer3.21.bn2.running_var', 'b_getattr_l__self___layer3___21___bn2_num_batches_tracked': 'layer3.21.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___21___bn3_running_mean': 'layer3.21.bn3.running_mean', 'b_getattr_l__self___layer3___21___bn3_running_var': 'layer3.21.bn3.running_var', 'b_getattr_l__self___layer3___21___bn3_num_batches_tracked': 'layer3.21.bn3.num_batches_tracked', 'b_getattr_l__self___layer3___22___bn1_running_mean': 'layer3.22.bn1.running_mean', 'b_getattr_l__self___layer3___22___bn1_running_var': 'layer3.22.bn1.running_var', 'b_getattr_l__self___layer3___22___bn1_num_batches_tracked': 'layer3.22.bn1.num_batches_tracked', 'b_getattr_l__self___layer3___22___bn2_running_mean': 'layer3.22.bn2.running_mean', 'b_getattr_l__self___layer3___22___bn2_running_var': 'layer3.22.bn2.running_var', 'b_getattr_l__self___layer3___22___bn2_num_batches_tracked': 'layer3.22.bn2.num_batches_tracked', 'b_getattr_l__self___layer3___22___bn3_running_mean': 'layer3.22.bn3.running_mean', 'b_getattr_l__self___layer3___22___bn3_running_var': 'layer3.22.bn3.running_var', 'b_getattr_l__self___layer3___22___bn3_num_batches_tracked': 'layer3.22.bn3.num_batches_tracked', 'b_getattr_l__self___layer4___0___bn1_running_mean': 'layer4.0.bn1.running_mean', 'b_getattr_l__self___layer4___0___bn1_running_var': 'layer4.0.bn1.running_var', 'b_getattr_l__self___layer4___0___bn1_num_batches_tracked': 'layer4.0.bn1.num_batches_tracked', 'b_getattr_l__self___layer4___0___bn2_running_mean': 'layer4.0.bn2.running_mean', 'b_getattr_l__self___layer4___0___bn2_running_var': 'layer4.0.bn2.running_var', 'b_getattr_l__self___layer4___0___bn2_num_batches_tracked': 'layer4.0.bn2.num_batches_tracked', 'b_getattr_l__self___layer4___0___bn3_running_mean': 'layer4.0.bn3.running_mean', 'b_getattr_l__self___layer4___0___bn3_running_var': 'layer4.0.bn3.running_var', 'b_getattr_l__self___layer4___0___bn3_num_batches_tracked': 'layer4.0.bn3.num_batches_tracked', 'b_getattr_l__self___layer4___0___downsample_1_running_mean': 'layer4.0.downsample.1.running_mean', 'b_getattr_l__self___layer4___0___downsample_1_running_var': 'layer4.0.downsample.1.running_var', 'b_getattr_l__self___layer4___0___downsample_1_num_batches_tracked': 'layer4.0.downsample.1.num_batches_tracked', 'b_getattr_l__self___layer4___1___bn1_running_mean': 'layer4.1.bn1.running_mean', 'b_getattr_l__self___layer4___1___bn1_running_var': 'layer4.1.bn1.running_var', 'b_getattr_l__self___layer4___1___bn1_num_batches_tracked': 'layer4.1.bn1.num_batches_tracked', 'b_getattr_l__self___layer4___1___bn2_running_mean': 'layer4.1.bn2.running_mean', 'b_getattr_l__self___layer4___1___bn2_running_var': 'layer4.1.bn2.running_var', 'b_getattr_l__self___layer4___1___bn2_num_batches_tracked': 'layer4.1.bn2.num_batches_tracked', 'b_getattr_l__self___layer4___1___bn3_running_mean': 'layer4.1.bn3.running_mean', 'b_getattr_l__self___layer4___1___bn3_running_var': 'layer4.1.bn3.running_var', 'b_getattr_l__self___layer4___1___bn3_num_batches_tracked': 'layer4.1.bn3.num_batches_tracked', 'b_getattr_l__self___layer4___2___bn1_running_mean': 'layer4.2.bn1.running_mean', 'b_getattr_l__self___layer4___2___bn1_running_var': 'layer4.2.bn1.running_var', 'b_getattr_l__self___layer4___2___bn1_num_batches_tracked': 'layer4.2.bn1.num_batches_tracked', 'b_getattr_l__self___layer4___2___bn2_running_mean': 'layer4.2.bn2.running_mean', 'b_getattr_l__self___layer4___2___bn2_running_var': 'layer4.2.bn2.running_var', 'b_getattr_l__self___layer4___2___bn2_num_batches_tracked': 'layer4.2.bn2.num_batches_tracked', 'b_getattr_l__self___layer4___2___bn3_running_mean': 'layer4.2.bn3.running_mean', 'b_getattr_l__self___layer4___2___bn3_running_var': 'layer4.2.bn3.running_var', 'b_getattr_l__self___layer4___2___bn3_num_batches_tracked': 'layer4.2.bn3.num_batches_tracked'}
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
        'p_getattr_l__self___layer1___0___conv1_weight'
        'p_getattr_l__self___layer1___0___bn1_weight'
        'p_getattr_l__self___layer1___0___bn1_bias'
        'p_getattr_l__self___layer1___0___conv2_weight'
        'p_getattr_l__self___layer1___0___bn2_weight'
        'p_getattr_l__self___layer1___0___bn2_bias'
        'p_getattr_l__self___layer1___0___conv3_weight'
        'p_getattr_l__self___layer1___0___bn3_weight'
        'p_getattr_l__self___layer1___0___bn3_bias'
        'p_getattr_l__self___layer1___0___downsample_0_weight'
        'p_getattr_l__self___layer1___0___downsample_1_weight'
        'p_getattr_l__self___layer1___0___downsample_1_bias'
        'p_getattr_l__self___layer1___1___conv1_weight'
        'p_getattr_l__self___layer1___1___bn1_weight'
        'p_getattr_l__self___layer1___1___bn1_bias'
        'p_getattr_l__self___layer1___1___conv2_weight'
        'p_getattr_l__self___layer1___1___bn2_weight'
        'p_getattr_l__self___layer1___1___bn2_bias'
        'p_getattr_l__self___layer1___1___conv3_weight'
        'p_getattr_l__self___layer1___1___bn3_weight'
        'p_getattr_l__self___layer1___1___bn3_bias'
        'p_getattr_l__self___layer1___2___conv1_weight'
        'p_getattr_l__self___layer1___2___bn1_weight'
        'p_getattr_l__self___layer1___2___bn1_bias'
        'p_getattr_l__self___layer1___2___conv2_weight'
        'p_getattr_l__self___layer1___2___bn2_weight'
        'p_getattr_l__self___layer1___2___bn2_bias'
        'p_getattr_l__self___layer1___2___conv3_weight'
        'p_getattr_l__self___layer1___2___bn3_weight'
        'p_getattr_l__self___layer1___2___bn3_bias'
        'p_getattr_l__self___layer2___0___conv1_weight'
        'p_getattr_l__self___layer2___0___bn1_weight'
        'p_getattr_l__self___layer2___0___bn1_bias'
        'p_getattr_l__self___layer2___0___conv2_weight'
        'p_getattr_l__self___layer2___0___bn2_weight'
        'p_getattr_l__self___layer2___0___bn2_bias'
        'p_getattr_l__self___layer2___0___conv3_weight'
        'p_getattr_l__self___layer2___0___bn3_weight'
        'p_getattr_l__self___layer2___0___bn3_bias'
        'p_getattr_l__self___layer2___0___downsample_0_weight'
        'p_getattr_l__self___layer2___0___downsample_1_weight'
        'p_getattr_l__self___layer2___0___downsample_1_bias'
        'p_getattr_l__self___layer2___1___conv1_weight'
        'p_getattr_l__self___layer2___1___bn1_weight'
        'p_getattr_l__self___layer2___1___bn1_bias'
        'p_getattr_l__self___layer2___1___conv2_weight'
        'p_getattr_l__self___layer2___1___bn2_weight'
        'p_getattr_l__self___layer2___1___bn2_bias'
        'p_getattr_l__self___layer2___1___conv3_weight'
        'p_getattr_l__self___layer2___1___bn3_weight'
        'p_getattr_l__self___layer2___1___bn3_bias'
        'p_getattr_l__self___layer2___2___conv1_weight'
        'p_getattr_l__self___layer2___2___bn1_weight'
        'p_getattr_l__self___layer2___2___bn1_bias'
        'p_getattr_l__self___layer2___2___conv2_weight'
        'p_getattr_l__self___layer2___2___bn2_weight'
        'p_getattr_l__self___layer2___2___bn2_bias'
        'p_getattr_l__self___layer2___2___conv3_weight'
        'p_getattr_l__self___layer2___2___bn3_weight'
        'p_getattr_l__self___layer2___2___bn3_bias'
        'p_getattr_l__self___layer2___3___conv1_weight'
        'p_getattr_l__self___layer2___3___bn1_weight'
        'p_getattr_l__self___layer2___3___bn1_bias'
        'p_getattr_l__self___layer2___3___conv2_weight'
        'p_getattr_l__self___layer2___3___bn2_weight'
        'p_getattr_l__self___layer2___3___bn2_bias'
        'p_getattr_l__self___layer2___3___conv3_weight'
        'p_getattr_l__self___layer2___3___bn3_weight'
        'p_getattr_l__self___layer2___3___bn3_bias'
        'p_getattr_l__self___layer3___0___conv1_weight'
        'p_getattr_l__self___layer3___0___bn1_weight'
        'p_getattr_l__self___layer3___0___bn1_bias'
        'p_getattr_l__self___layer3___0___conv2_weight'
        'p_getattr_l__self___layer3___0___bn2_weight'
        'p_getattr_l__self___layer3___0___bn2_bias'
        'p_getattr_l__self___layer3___0___conv3_weight'
        'p_getattr_l__self___layer3___0___bn3_weight'
        'p_getattr_l__self___layer3___0___bn3_bias'
        'p_getattr_l__self___layer3___0___downsample_0_weight'
        'p_getattr_l__self___layer3___0___downsample_1_weight'
        'p_getattr_l__self___layer3___0___downsample_1_bias'
        'p_getattr_l__self___layer3___1___conv1_weight'
        'p_getattr_l__self___layer3___1___bn1_weight'
        'p_getattr_l__self___layer3___1___bn1_bias'
        'p_getattr_l__self___layer3___1___conv2_weight'
        'p_getattr_l__self___layer3___1___bn2_weight'
        'p_getattr_l__self___layer3___1___bn2_bias'
        'p_getattr_l__self___layer3___1___conv3_weight'
        'p_getattr_l__self___layer3___1___bn3_weight'
        'p_getattr_l__self___layer3___1___bn3_bias'
        'p_getattr_l__self___layer3___2___conv1_weight'
        'p_getattr_l__self___layer3___2___bn1_weight'
        'p_getattr_l__self___layer3___2___bn1_bias'
        'p_getattr_l__self___layer3___2___conv2_weight'
        'p_getattr_l__self___layer3___2___bn2_weight'
        'p_getattr_l__self___layer3___2___bn2_bias'
        'p_getattr_l__self___layer3___2___conv3_weight'
        'p_getattr_l__self___layer3___2___bn3_weight'
        'p_getattr_l__self___layer3___2___bn3_bias'
        'p_getattr_l__self___layer3___3___conv1_weight'
        'p_getattr_l__self___layer3___3___bn1_weight'
        'p_getattr_l__self___layer3___3___bn1_bias'
        'p_getattr_l__self___layer3___3___conv2_weight'
        'p_getattr_l__self___layer3___3___bn2_weight'
        'p_getattr_l__self___layer3___3___bn2_bias'
        'p_getattr_l__self___layer3___3___conv3_weight'
        'p_getattr_l__self___layer3___3___bn3_weight'
        'p_getattr_l__self___layer3___3___bn3_bias'
        'p_getattr_l__self___layer3___4___conv1_weight'
        'p_getattr_l__self___layer3___4___bn1_weight'
        'p_getattr_l__self___layer3___4___bn1_bias'
        'p_getattr_l__self___layer3___4___conv2_weight'
        'p_getattr_l__self___layer3___4___bn2_weight'
        'p_getattr_l__self___layer3___4___bn2_bias'
        'p_getattr_l__self___layer3___4___conv3_weight'
        'p_getattr_l__self___layer3___4___bn3_weight'
        'p_getattr_l__self___layer3___4___bn3_bias'
        'p_getattr_l__self___layer3___5___conv1_weight'
        'p_getattr_l__self___layer3___5___bn1_weight'
        'p_getattr_l__self___layer3___5___bn1_bias'
        'p_getattr_l__self___layer3___5___conv2_weight'
        'p_getattr_l__self___layer3___5___bn2_weight'
        'p_getattr_l__self___layer3___5___bn2_bias'
        'p_getattr_l__self___layer3___5___conv3_weight'
        'p_getattr_l__self___layer3___5___bn3_weight'
        'p_getattr_l__self___layer3___5___bn3_bias'
        'p_getattr_l__self___layer3___6___conv1_weight'
        'p_getattr_l__self___layer3___6___bn1_weight'
        'p_getattr_l__self___layer3___6___bn1_bias'
        'p_getattr_l__self___layer3___6___conv2_weight'
        'p_getattr_l__self___layer3___6___bn2_weight'
        'p_getattr_l__self___layer3___6___bn2_bias'
        'p_getattr_l__self___layer3___6___conv3_weight'
        'p_getattr_l__self___layer3___6___bn3_weight'
        'p_getattr_l__self___layer3___6___bn3_bias'
        'p_getattr_l__self___layer3___7___conv1_weight'
        'p_getattr_l__self___layer3___7___bn1_weight'
        'p_getattr_l__self___layer3___7___bn1_bias'
        'p_getattr_l__self___layer3___7___conv2_weight'
        'p_getattr_l__self___layer3___7___bn2_weight'
        'p_getattr_l__self___layer3___7___bn2_bias'
        'p_getattr_l__self___layer3___7___conv3_weight'
        'p_getattr_l__self___layer3___7___bn3_weight'
        'p_getattr_l__self___layer3___7___bn3_bias'
        'p_getattr_l__self___layer3___8___conv1_weight'
        'p_getattr_l__self___layer3___8___bn1_weight'
        'p_getattr_l__self___layer3___8___bn1_bias'
        'p_getattr_l__self___layer3___8___conv2_weight'
        'p_getattr_l__self___layer3___8___bn2_weight'
        'p_getattr_l__self___layer3___8___bn2_bias'
        'p_getattr_l__self___layer3___8___conv3_weight'
        'p_getattr_l__self___layer3___8___bn3_weight'
        'p_getattr_l__self___layer3___8___bn3_bias'
        'p_getattr_l__self___layer3___9___conv1_weight'
        'p_getattr_l__self___layer3___9___bn1_weight'
        'p_getattr_l__self___layer3___9___bn1_bias'
        'p_getattr_l__self___layer3___9___conv2_weight'
        'p_getattr_l__self___layer3___9___bn2_weight'
        'p_getattr_l__self___layer3___9___bn2_bias'
        'p_getattr_l__self___layer3___9___conv3_weight'
        'p_getattr_l__self___layer3___9___bn3_weight'
        'p_getattr_l__self___layer3___9___bn3_bias'
        'p_getattr_l__self___layer3___10___conv1_weight'
        'p_getattr_l__self___layer3___10___bn1_weight'
        'p_getattr_l__self___layer3___10___bn1_bias'
        'p_getattr_l__self___layer3___10___conv2_weight'
        'p_getattr_l__self___layer3___10___bn2_weight'
        'p_getattr_l__self___layer3___10___bn2_bias'
        'p_getattr_l__self___layer3___10___conv3_weight'
        'p_getattr_l__self___layer3___10___bn3_weight'
        'p_getattr_l__self___layer3___10___bn3_bias'
        'p_getattr_l__self___layer3___11___conv1_weight'
        'p_getattr_l__self___layer3___11___bn1_weight'
        'p_getattr_l__self___layer3___11___bn1_bias'
        'p_getattr_l__self___layer3___11___conv2_weight'
        'p_getattr_l__self___layer3___11___bn2_weight'
        'p_getattr_l__self___layer3___11___bn2_bias'
        'p_getattr_l__self___layer3___11___conv3_weight'
        'p_getattr_l__self___layer3___11___bn3_weight'
        'p_getattr_l__self___layer3___11___bn3_bias'
        'p_getattr_l__self___layer3___12___conv1_weight'
        'p_getattr_l__self___layer3___12___bn1_weight'
        'p_getattr_l__self___layer3___12___bn1_bias'
        'p_getattr_l__self___layer3___12___conv2_weight'
        'p_getattr_l__self___layer3___12___bn2_weight'
        'p_getattr_l__self___layer3___12___bn2_bias'
        'p_getattr_l__self___layer3___12___conv3_weight'
        'p_getattr_l__self___layer3___12___bn3_weight'
        'p_getattr_l__self___layer3___12___bn3_bias'
        'p_getattr_l__self___layer3___13___conv1_weight'
        'p_getattr_l__self___layer3___13___bn1_weight'
        'p_getattr_l__self___layer3___13___bn1_bias'
        'p_getattr_l__self___layer3___13___conv2_weight'
        'p_getattr_l__self___layer3___13___bn2_weight'
        'p_getattr_l__self___layer3___13___bn2_bias'
        'p_getattr_l__self___layer3___13___conv3_weight'
        'p_getattr_l__self___layer3___13___bn3_weight'
        'p_getattr_l__self___layer3___13___bn3_bias'
        'p_getattr_l__self___layer3___14___conv1_weight'
        'p_getattr_l__self___layer3___14___bn1_weight'
        'p_getattr_l__self___layer3___14___bn1_bias'
        'p_getattr_l__self___layer3___14___conv2_weight'
        'p_getattr_l__self___layer3___14___bn2_weight'
        'p_getattr_l__self___layer3___14___bn2_bias'
        'p_getattr_l__self___layer3___14___conv3_weight'
        'p_getattr_l__self___layer3___14___bn3_weight'
        'p_getattr_l__self___layer3___14___bn3_bias'
        'p_getattr_l__self___layer3___15___conv1_weight'
        'p_getattr_l__self___layer3___15___bn1_weight'
        'p_getattr_l__self___layer3___15___bn1_bias'
        'p_getattr_l__self___layer3___15___conv2_weight'
        'p_getattr_l__self___layer3___15___bn2_weight'
        'p_getattr_l__self___layer3___15___bn2_bias'
        'p_getattr_l__self___layer3___15___conv3_weight'
        'p_getattr_l__self___layer3___15___bn3_weight'
        'p_getattr_l__self___layer3___15___bn3_bias'
        'p_getattr_l__self___layer3___16___conv1_weight'
        'p_getattr_l__self___layer3___16___bn1_weight'
        'p_getattr_l__self___layer3___16___bn1_bias'
        'p_getattr_l__self___layer3___16___conv2_weight'
        'p_getattr_l__self___layer3___16___bn2_weight'
        'p_getattr_l__self___layer3___16___bn2_bias'
        'p_getattr_l__self___layer3___16___conv3_weight'
        'p_getattr_l__self___layer3___16___bn3_weight'
        'p_getattr_l__self___layer3___16___bn3_bias'
        'p_getattr_l__self___layer3___17___conv1_weight'
        'p_getattr_l__self___layer3___17___bn1_weight'
        'p_getattr_l__self___layer3___17___bn1_bias'
        'p_getattr_l__self___layer3___17___conv2_weight'
        'p_getattr_l__self___layer3___17___bn2_weight'
        'p_getattr_l__self___layer3___17___bn2_bias'
        'p_getattr_l__self___layer3___17___conv3_weight'
        'p_getattr_l__self___layer3___17___bn3_weight'
        'p_getattr_l__self___layer3___17___bn3_bias'
        'p_getattr_l__self___layer3___18___conv1_weight'
        'p_getattr_l__self___layer3___18___bn1_weight'
        'p_getattr_l__self___layer3___18___bn1_bias'
        'p_getattr_l__self___layer3___18___conv2_weight'
        'p_getattr_l__self___layer3___18___bn2_weight'
        'p_getattr_l__self___layer3___18___bn2_bias'
        'p_getattr_l__self___layer3___18___conv3_weight'
        'p_getattr_l__self___layer3___18___bn3_weight'
        'p_getattr_l__self___layer3___18___bn3_bias'
        'p_getattr_l__self___layer3___19___conv1_weight'
        'p_getattr_l__self___layer3___19___bn1_weight'
        'p_getattr_l__self___layer3___19___bn1_bias'
        'p_getattr_l__self___layer3___19___conv2_weight'
        'p_getattr_l__self___layer3___19___bn2_weight'
        'p_getattr_l__self___layer3___19___bn2_bias'
        'p_getattr_l__self___layer3___19___conv3_weight'
        'p_getattr_l__self___layer3___19___bn3_weight'
        'p_getattr_l__self___layer3___19___bn3_bias'
        'p_getattr_l__self___layer3___20___conv1_weight'
        'p_getattr_l__self___layer3___20___bn1_weight'
        'p_getattr_l__self___layer3___20___bn1_bias'
        'p_getattr_l__self___layer3___20___conv2_weight'
        'p_getattr_l__self___layer3___20___bn2_weight'
        'p_getattr_l__self___layer3___20___bn2_bias'
        'p_getattr_l__self___layer3___20___conv3_weight'
        'p_getattr_l__self___layer3___20___bn3_weight'
        'p_getattr_l__self___layer3___20___bn3_bias'
        'p_getattr_l__self___layer3___21___conv1_weight'
        'p_getattr_l__self___layer3___21___bn1_weight'
        'p_getattr_l__self___layer3___21___bn1_bias'
        'p_getattr_l__self___layer3___21___conv2_weight'
        'p_getattr_l__self___layer3___21___bn2_weight'
        'p_getattr_l__self___layer3___21___bn2_bias'
        'p_getattr_l__self___layer3___21___conv3_weight'
        'p_getattr_l__self___layer3___21___bn3_weight'
        'p_getattr_l__self___layer3___21___bn3_bias'
        'p_getattr_l__self___layer3___22___conv1_weight'
        'p_getattr_l__self___layer3___22___bn1_weight'
        'p_getattr_l__self___layer3___22___bn1_bias'
        'p_getattr_l__self___layer3___22___conv2_weight'
        'p_getattr_l__self___layer3___22___bn2_weight'
        'p_getattr_l__self___layer3___22___bn2_bias'
        'p_getattr_l__self___layer3___22___conv3_weight'
        'p_getattr_l__self___layer3___22___bn3_weight'
        'p_getattr_l__self___layer3___22___bn3_bias'
        'p_getattr_l__self___layer4___0___conv1_weight'
        'p_getattr_l__self___layer4___0___bn1_weight'
        'p_getattr_l__self___layer4___0___bn1_bias'
        'p_getattr_l__self___layer4___0___conv2_weight'
        'p_getattr_l__self___layer4___0___bn2_weight'
        'p_getattr_l__self___layer4___0___bn2_bias'
        'p_getattr_l__self___layer4___0___conv3_weight'
        'p_getattr_l__self___layer4___0___bn3_weight'
        'p_getattr_l__self___layer4___0___bn3_bias'
        'p_getattr_l__self___layer4___0___downsample_0_weight'
        'p_getattr_l__self___layer4___0___downsample_1_weight'
        'p_getattr_l__self___layer4___0___downsample_1_bias'
        'p_getattr_l__self___layer4___1___conv1_weight'
        'p_getattr_l__self___layer4___1___bn1_weight'
        'p_getattr_l__self___layer4___1___bn1_bias'
        'p_getattr_l__self___layer4___1___conv2_weight'
        'p_getattr_l__self___layer4___1___bn2_weight'
        'p_getattr_l__self___layer4___1___bn2_bias'
        'p_getattr_l__self___layer4___1___conv3_weight'
        'p_getattr_l__self___layer4___1___bn3_weight'
        'p_getattr_l__self___layer4___1___bn3_bias'
        'p_getattr_l__self___layer4___2___conv1_weight'
        'p_getattr_l__self___layer4___2___bn1_weight'
        'p_getattr_l__self___layer4___2___bn1_bias'
        'p_getattr_l__self___layer4___2___conv2_weight'
        'p_getattr_l__self___layer4___2___bn2_weight'
        'p_getattr_l__self___layer4___2___bn2_bias'
        'p_getattr_l__self___layer4___2___conv3_weight'
        'p_getattr_l__self___layer4___2___bn3_weight'
        'p_getattr_l__self___layer4___2___bn3_bias'
        'p_fc_weight'
        'p_fc_bias'
        'b_bn1_running_mean'
        'b_bn1_running_var'
        'b_bn1_num_batches_tracked'
        'b_getattr_l__self___layer1___0___bn1_running_mean'
        'b_getattr_l__self___layer1___0___bn1_running_var'
        'b_getattr_l__self___layer1___0___bn1_num_batches_tracked'
        'b_getattr_l__self___layer1___0___bn2_running_mean'
        'b_getattr_l__self___layer1___0___bn2_running_var'
        'b_getattr_l__self___layer1___0___bn2_num_batches_tracked'
        'b_getattr_l__self___layer1___0___bn3_running_mean'
        'b_getattr_l__self___layer1___0___bn3_running_var'
        'b_getattr_l__self___layer1___0___bn3_num_batches_tracked'
        'b_getattr_l__self___layer1___0___downsample_1_running_mean'
        'b_getattr_l__self___layer1___0___downsample_1_running_var'
        'b_getattr_l__self___layer1___0___downsample_1_num_batches_tracked'
        'b_getattr_l__self___layer1___1___bn1_running_mean'
        'b_getattr_l__self___layer1___1___bn1_running_var'
        'b_getattr_l__self___layer1___1___bn1_num_batches_tracked'
        'b_getattr_l__self___layer1___1___bn2_running_mean'
        'b_getattr_l__self___layer1___1___bn2_running_var'
        'b_getattr_l__self___layer1___1___bn2_num_batches_tracked'
        'b_getattr_l__self___layer1___1___bn3_running_mean'
        'b_getattr_l__self___layer1___1___bn3_running_var'
        'b_getattr_l__self___layer1___1___bn3_num_batches_tracked'
        'b_getattr_l__self___layer1___2___bn1_running_mean'
        'b_getattr_l__self___layer1___2___bn1_running_var'
        'b_getattr_l__self___layer1___2___bn1_num_batches_tracked'
        'b_getattr_l__self___layer1___2___bn2_running_mean'
        'b_getattr_l__self___layer1___2___bn2_running_var'
        'b_getattr_l__self___layer1___2___bn2_num_batches_tracked'
        'b_getattr_l__self___layer1___2___bn3_running_mean'
        'b_getattr_l__self___layer1___2___bn3_running_var'
        'b_getattr_l__self___layer1___2___bn3_num_batches_tracked'
        'b_getattr_l__self___layer2___0___bn1_running_mean'
        'b_getattr_l__self___layer2___0___bn1_running_var'
        'b_getattr_l__self___layer2___0___bn1_num_batches_tracked'
        'b_getattr_l__self___layer2___0___bn2_running_mean'
        'b_getattr_l__self___layer2___0___bn2_running_var'
        'b_getattr_l__self___layer2___0___bn2_num_batches_tracked'
        'b_getattr_l__self___layer2___0___bn3_running_mean'
        'b_getattr_l__self___layer2___0___bn3_running_var'
        'b_getattr_l__self___layer2___0___bn3_num_batches_tracked'
        'b_getattr_l__self___layer2___0___downsample_1_running_mean'
        'b_getattr_l__self___layer2___0___downsample_1_running_var'
        'b_getattr_l__self___layer2___0___downsample_1_num_batches_tracked'
        'b_getattr_l__self___layer2___1___bn1_running_mean'
        'b_getattr_l__self___layer2___1___bn1_running_var'
        'b_getattr_l__self___layer2___1___bn1_num_batches_tracked'
        'b_getattr_l__self___layer2___1___bn2_running_mean'
        'b_getattr_l__self___layer2___1___bn2_running_var'
        'b_getattr_l__self___layer2___1___bn2_num_batches_tracked'
        'b_getattr_l__self___layer2___1___bn3_running_mean'
        'b_getattr_l__self___layer2___1___bn3_running_var'
        'b_getattr_l__self___layer2___1___bn3_num_batches_tracked'
        'b_getattr_l__self___layer2___2___bn1_running_mean'
        'b_getattr_l__self___layer2___2___bn1_running_var'
        'b_getattr_l__self___layer2___2___bn1_num_batches_tracked'
        'b_getattr_l__self___layer2___2___bn2_running_mean'
        'b_getattr_l__self___layer2___2___bn2_running_var'
        'b_getattr_l__self___layer2___2___bn2_num_batches_tracked'
        'b_getattr_l__self___layer2___2___bn3_running_mean'
        'b_getattr_l__self___layer2___2___bn3_running_var'
        'b_getattr_l__self___layer2___2___bn3_num_batches_tracked'
        'b_getattr_l__self___layer2___3___bn1_running_mean'
        'b_getattr_l__self___layer2___3___bn1_running_var'
        'b_getattr_l__self___layer2___3___bn1_num_batches_tracked'
        'b_getattr_l__self___layer2___3___bn2_running_mean'
        'b_getattr_l__self___layer2___3___bn2_running_var'
        'b_getattr_l__self___layer2___3___bn2_num_batches_tracked'
        'b_getattr_l__self___layer2___3___bn3_running_mean'
        'b_getattr_l__self___layer2___3___bn3_running_var'
        'b_getattr_l__self___layer2___3___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___0___bn1_running_mean'
        'b_getattr_l__self___layer3___0___bn1_running_var'
        'b_getattr_l__self___layer3___0___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___0___bn2_running_mean'
        'b_getattr_l__self___layer3___0___bn2_running_var'
        'b_getattr_l__self___layer3___0___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___0___bn3_running_mean'
        'b_getattr_l__self___layer3___0___bn3_running_var'
        'b_getattr_l__self___layer3___0___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___0___downsample_1_running_mean'
        'b_getattr_l__self___layer3___0___downsample_1_running_var'
        'b_getattr_l__self___layer3___0___downsample_1_num_batches_tracked'
        'b_getattr_l__self___layer3___1___bn1_running_mean'
        'b_getattr_l__self___layer3___1___bn1_running_var'
        'b_getattr_l__self___layer3___1___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___1___bn2_running_mean'
        'b_getattr_l__self___layer3___1___bn2_running_var'
        'b_getattr_l__self___layer3___1___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___1___bn3_running_mean'
        'b_getattr_l__self___layer3___1___bn3_running_var'
        'b_getattr_l__self___layer3___1___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___2___bn1_running_mean'
        'b_getattr_l__self___layer3___2___bn1_running_var'
        'b_getattr_l__self___layer3___2___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___2___bn2_running_mean'
        'b_getattr_l__self___layer3___2___bn2_running_var'
        'b_getattr_l__self___layer3___2___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___2___bn3_running_mean'
        'b_getattr_l__self___layer3___2___bn3_running_var'
        'b_getattr_l__self___layer3___2___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___3___bn1_running_mean'
        'b_getattr_l__self___layer3___3___bn1_running_var'
        'b_getattr_l__self___layer3___3___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___3___bn2_running_mean'
        'b_getattr_l__self___layer3___3___bn2_running_var'
        'b_getattr_l__self___layer3___3___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___3___bn3_running_mean'
        'b_getattr_l__self___layer3___3___bn3_running_var'
        'b_getattr_l__self___layer3___3___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___4___bn1_running_mean'
        'b_getattr_l__self___layer3___4___bn1_running_var'
        'b_getattr_l__self___layer3___4___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___4___bn2_running_mean'
        'b_getattr_l__self___layer3___4___bn2_running_var'
        'b_getattr_l__self___layer3___4___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___4___bn3_running_mean'
        'b_getattr_l__self___layer3___4___bn3_running_var'
        'b_getattr_l__self___layer3___4___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___5___bn1_running_mean'
        'b_getattr_l__self___layer3___5___bn1_running_var'
        'b_getattr_l__self___layer3___5___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___5___bn2_running_mean'
        'b_getattr_l__self___layer3___5___bn2_running_var'
        'b_getattr_l__self___layer3___5___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___5___bn3_running_mean'
        'b_getattr_l__self___layer3___5___bn3_running_var'
        'b_getattr_l__self___layer3___5___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___6___bn1_running_mean'
        'b_getattr_l__self___layer3___6___bn1_running_var'
        'b_getattr_l__self___layer3___6___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___6___bn2_running_mean'
        'b_getattr_l__self___layer3___6___bn2_running_var'
        'b_getattr_l__self___layer3___6___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___6___bn3_running_mean'
        'b_getattr_l__self___layer3___6___bn3_running_var'
        'b_getattr_l__self___layer3___6___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___7___bn1_running_mean'
        'b_getattr_l__self___layer3___7___bn1_running_var'
        'b_getattr_l__self___layer3___7___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___7___bn2_running_mean'
        'b_getattr_l__self___layer3___7___bn2_running_var'
        'b_getattr_l__self___layer3___7___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___7___bn3_running_mean'
        'b_getattr_l__self___layer3___7___bn3_running_var'
        'b_getattr_l__self___layer3___7___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___8___bn1_running_mean'
        'b_getattr_l__self___layer3___8___bn1_running_var'
        'b_getattr_l__self___layer3___8___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___8___bn2_running_mean'
        'b_getattr_l__self___layer3___8___bn2_running_var'
        'b_getattr_l__self___layer3___8___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___8___bn3_running_mean'
        'b_getattr_l__self___layer3___8___bn3_running_var'
        'b_getattr_l__self___layer3___8___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___9___bn1_running_mean'
        'b_getattr_l__self___layer3___9___bn1_running_var'
        'b_getattr_l__self___layer3___9___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___9___bn2_running_mean'
        'b_getattr_l__self___layer3___9___bn2_running_var'
        'b_getattr_l__self___layer3___9___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___9___bn3_running_mean'
        'b_getattr_l__self___layer3___9___bn3_running_var'
        'b_getattr_l__self___layer3___9___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___10___bn1_running_mean'
        'b_getattr_l__self___layer3___10___bn1_running_var'
        'b_getattr_l__self___layer3___10___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___10___bn2_running_mean'
        'b_getattr_l__self___layer3___10___bn2_running_var'
        'b_getattr_l__self___layer3___10___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___10___bn3_running_mean'
        'b_getattr_l__self___layer3___10___bn3_running_var'
        'b_getattr_l__self___layer3___10___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___11___bn1_running_mean'
        'b_getattr_l__self___layer3___11___bn1_running_var'
        'b_getattr_l__self___layer3___11___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___11___bn2_running_mean'
        'b_getattr_l__self___layer3___11___bn2_running_var'
        'b_getattr_l__self___layer3___11___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___11___bn3_running_mean'
        'b_getattr_l__self___layer3___11___bn3_running_var'
        'b_getattr_l__self___layer3___11___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___12___bn1_running_mean'
        'b_getattr_l__self___layer3___12___bn1_running_var'
        'b_getattr_l__self___layer3___12___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___12___bn2_running_mean'
        'b_getattr_l__self___layer3___12___bn2_running_var'
        'b_getattr_l__self___layer3___12___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___12___bn3_running_mean'
        'b_getattr_l__self___layer3___12___bn3_running_var'
        'b_getattr_l__self___layer3___12___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___13___bn1_running_mean'
        'b_getattr_l__self___layer3___13___bn1_running_var'
        'b_getattr_l__self___layer3___13___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___13___bn2_running_mean'
        'b_getattr_l__self___layer3___13___bn2_running_var'
        'b_getattr_l__self___layer3___13___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___13___bn3_running_mean'
        'b_getattr_l__self___layer3___13___bn3_running_var'
        'b_getattr_l__self___layer3___13___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___14___bn1_running_mean'
        'b_getattr_l__self___layer3___14___bn1_running_var'
        'b_getattr_l__self___layer3___14___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___14___bn2_running_mean'
        'b_getattr_l__self___layer3___14___bn2_running_var'
        'b_getattr_l__self___layer3___14___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___14___bn3_running_mean'
        'b_getattr_l__self___layer3___14___bn3_running_var'
        'b_getattr_l__self___layer3___14___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___15___bn1_running_mean'
        'b_getattr_l__self___layer3___15___bn1_running_var'
        'b_getattr_l__self___layer3___15___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___15___bn2_running_mean'
        'b_getattr_l__self___layer3___15___bn2_running_var'
        'b_getattr_l__self___layer3___15___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___15___bn3_running_mean'
        'b_getattr_l__self___layer3___15___bn3_running_var'
        'b_getattr_l__self___layer3___15___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___16___bn1_running_mean'
        'b_getattr_l__self___layer3___16___bn1_running_var'
        'b_getattr_l__self___layer3___16___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___16___bn2_running_mean'
        'b_getattr_l__self___layer3___16___bn2_running_var'
        'b_getattr_l__self___layer3___16___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___16___bn3_running_mean'
        'b_getattr_l__self___layer3___16___bn3_running_var'
        'b_getattr_l__self___layer3___16___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___17___bn1_running_mean'
        'b_getattr_l__self___layer3___17___bn1_running_var'
        'b_getattr_l__self___layer3___17___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___17___bn2_running_mean'
        'b_getattr_l__self___layer3___17___bn2_running_var'
        'b_getattr_l__self___layer3___17___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___17___bn3_running_mean'
        'b_getattr_l__self___layer3___17___bn3_running_var'
        'b_getattr_l__self___layer3___17___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___18___bn1_running_mean'
        'b_getattr_l__self___layer3___18___bn1_running_var'
        'b_getattr_l__self___layer3___18___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___18___bn2_running_mean'
        'b_getattr_l__self___layer3___18___bn2_running_var'
        'b_getattr_l__self___layer3___18___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___18___bn3_running_mean'
        'b_getattr_l__self___layer3___18___bn3_running_var'
        'b_getattr_l__self___layer3___18___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___19___bn1_running_mean'
        'b_getattr_l__self___layer3___19___bn1_running_var'
        'b_getattr_l__self___layer3___19___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___19___bn2_running_mean'
        'b_getattr_l__self___layer3___19___bn2_running_var'
        'b_getattr_l__self___layer3___19___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___19___bn3_running_mean'
        'b_getattr_l__self___layer3___19___bn3_running_var'
        'b_getattr_l__self___layer3___19___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___20___bn1_running_mean'
        'b_getattr_l__self___layer3___20___bn1_running_var'
        'b_getattr_l__self___layer3___20___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___20___bn2_running_mean'
        'b_getattr_l__self___layer3___20___bn2_running_var'
        'b_getattr_l__self___layer3___20___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___20___bn3_running_mean'
        'b_getattr_l__self___layer3___20___bn3_running_var'
        'b_getattr_l__self___layer3___20___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___21___bn1_running_mean'
        'b_getattr_l__self___layer3___21___bn1_running_var'
        'b_getattr_l__self___layer3___21___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___21___bn2_running_mean'
        'b_getattr_l__self___layer3___21___bn2_running_var'
        'b_getattr_l__self___layer3___21___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___21___bn3_running_mean'
        'b_getattr_l__self___layer3___21___bn3_running_var'
        'b_getattr_l__self___layer3___21___bn3_num_batches_tracked'
        'b_getattr_l__self___layer3___22___bn1_running_mean'
        'b_getattr_l__self___layer3___22___bn1_running_var'
        'b_getattr_l__self___layer3___22___bn1_num_batches_tracked'
        'b_getattr_l__self___layer3___22___bn2_running_mean'
        'b_getattr_l__self___layer3___22___bn2_running_var'
        'b_getattr_l__self___layer3___22___bn2_num_batches_tracked'
        'b_getattr_l__self___layer3___22___bn3_running_mean'
        'b_getattr_l__self___layer3___22___bn3_running_var'
        'b_getattr_l__self___layer3___22___bn3_num_batches_tracked'
        'b_getattr_l__self___layer4___0___bn1_running_mean'
        'b_getattr_l__self___layer4___0___bn1_running_var'
        'b_getattr_l__self___layer4___0___bn1_num_batches_tracked'
        'b_getattr_l__self___layer4___0___bn2_running_mean'
        'b_getattr_l__self___layer4___0___bn2_running_var'
        'b_getattr_l__self___layer4___0___bn2_num_batches_tracked'
        'b_getattr_l__self___layer4___0___bn3_running_mean'
        'b_getattr_l__self___layer4___0___bn3_running_var'
        'b_getattr_l__self___layer4___0___bn3_num_batches_tracked'
        'b_getattr_l__self___layer4___0___downsample_1_running_mean'
        'b_getattr_l__self___layer4___0___downsample_1_running_var'
        'b_getattr_l__self___layer4___0___downsample_1_num_batches_tracked'
        'b_getattr_l__self___layer4___1___bn1_running_mean'
        'b_getattr_l__self___layer4___1___bn1_running_var'
        'b_getattr_l__self___layer4___1___bn1_num_batches_tracked'
        'b_getattr_l__self___layer4___1___bn2_running_mean'
        'b_getattr_l__self___layer4___1___bn2_running_var'
        'b_getattr_l__self___layer4___1___bn2_num_batches_tracked'
        'b_getattr_l__self___layer4___1___bn3_running_mean'
        'b_getattr_l__self___layer4___1___bn3_running_var'
        'b_getattr_l__self___layer4___1___bn3_num_batches_tracked'
        'b_getattr_l__self___layer4___2___bn1_running_mean'
        'b_getattr_l__self___layer4___2___bn1_running_var'
        'b_getattr_l__self___layer4___2___bn1_num_batches_tracked'
        'b_getattr_l__self___layer4___2___bn2_running_mean'
        'b_getattr_l__self___layer4___2___bn2_running_var'
        'b_getattr_l__self___layer4___2___bn2_num_batches_tracked'
        'b_getattr_l__self___layer4___2___bn3_running_mean'
        'b_getattr_l__self___layer4___2___bn3_running_var'
        'b_getattr_l__self___layer4___2___bn3_num_batches_tracked'
        'x'
    """
    p_conv1_weight = ph['p_conv1_weight']
    p_bn1_weight = ph['p_bn1_weight']
    p_bn1_bias = ph['p_bn1_bias']
    p_getattr_l__self___layer1___0___conv1_weight = ph['p_getattr_l__self___layer1___0___conv1_weight']
    p_getattr_l__self___layer1___0___bn1_weight = ph['p_getattr_l__self___layer1___0___bn1_weight']
    p_getattr_l__self___layer1___0___bn1_bias = ph['p_getattr_l__self___layer1___0___bn1_bias']
    p_getattr_l__self___layer1___0___conv2_weight = ph['p_getattr_l__self___layer1___0___conv2_weight']
    p_getattr_l__self___layer1___0___bn2_weight = ph['p_getattr_l__self___layer1___0___bn2_weight']
    p_getattr_l__self___layer1___0___bn2_bias = ph['p_getattr_l__self___layer1___0___bn2_bias']
    p_getattr_l__self___layer1___0___conv3_weight = ph['p_getattr_l__self___layer1___0___conv3_weight']
    p_getattr_l__self___layer1___0___bn3_weight = ph['p_getattr_l__self___layer1___0___bn3_weight']
    p_getattr_l__self___layer1___0___bn3_bias = ph['p_getattr_l__self___layer1___0___bn3_bias']
    p_getattr_l__self___layer1___0___downsample_0_weight = ph['p_getattr_l__self___layer1___0___downsample_0_weight']
    p_getattr_l__self___layer1___0___downsample_1_weight = ph['p_getattr_l__self___layer1___0___downsample_1_weight']
    p_getattr_l__self___layer1___0___downsample_1_bias = ph['p_getattr_l__self___layer1___0___downsample_1_bias']
    p_getattr_l__self___layer1___1___conv1_weight = ph['p_getattr_l__self___layer1___1___conv1_weight']
    p_getattr_l__self___layer1___1___bn1_weight = ph['p_getattr_l__self___layer1___1___bn1_weight']
    p_getattr_l__self___layer1___1___bn1_bias = ph['p_getattr_l__self___layer1___1___bn1_bias']
    p_getattr_l__self___layer1___1___conv2_weight = ph['p_getattr_l__self___layer1___1___conv2_weight']
    p_getattr_l__self___layer1___1___bn2_weight = ph['p_getattr_l__self___layer1___1___bn2_weight']
    p_getattr_l__self___layer1___1___bn2_bias = ph['p_getattr_l__self___layer1___1___bn2_bias']
    p_getattr_l__self___layer1___1___conv3_weight = ph['p_getattr_l__self___layer1___1___conv3_weight']
    p_getattr_l__self___layer1___1___bn3_weight = ph['p_getattr_l__self___layer1___1___bn3_weight']
    p_getattr_l__self___layer1___1___bn3_bias = ph['p_getattr_l__self___layer1___1___bn3_bias']
    p_getattr_l__self___layer1___2___conv1_weight = ph['p_getattr_l__self___layer1___2___conv1_weight']
    p_getattr_l__self___layer1___2___bn1_weight = ph['p_getattr_l__self___layer1___2___bn1_weight']
    p_getattr_l__self___layer1___2___bn1_bias = ph['p_getattr_l__self___layer1___2___bn1_bias']
    p_getattr_l__self___layer1___2___conv2_weight = ph['p_getattr_l__self___layer1___2___conv2_weight']
    p_getattr_l__self___layer1___2___bn2_weight = ph['p_getattr_l__self___layer1___2___bn2_weight']
    p_getattr_l__self___layer1___2___bn2_bias = ph['p_getattr_l__self___layer1___2___bn2_bias']
    p_getattr_l__self___layer1___2___conv3_weight = ph['p_getattr_l__self___layer1___2___conv3_weight']
    p_getattr_l__self___layer1___2___bn3_weight = ph['p_getattr_l__self___layer1___2___bn3_weight']
    p_getattr_l__self___layer1___2___bn3_bias = ph['p_getattr_l__self___layer1___2___bn3_bias']
    p_getattr_l__self___layer2___0___conv1_weight = ph['p_getattr_l__self___layer2___0___conv1_weight']
    p_getattr_l__self___layer2___0___bn1_weight = ph['p_getattr_l__self___layer2___0___bn1_weight']
    p_getattr_l__self___layer2___0___bn1_bias = ph['p_getattr_l__self___layer2___0___bn1_bias']
    p_getattr_l__self___layer2___0___conv2_weight = ph['p_getattr_l__self___layer2___0___conv2_weight']
    p_getattr_l__self___layer2___0___bn2_weight = ph['p_getattr_l__self___layer2___0___bn2_weight']
    p_getattr_l__self___layer2___0___bn2_bias = ph['p_getattr_l__self___layer2___0___bn2_bias']
    p_getattr_l__self___layer2___0___conv3_weight = ph['p_getattr_l__self___layer2___0___conv3_weight']
    p_getattr_l__self___layer2___0___bn3_weight = ph['p_getattr_l__self___layer2___0___bn3_weight']
    p_getattr_l__self___layer2___0___bn3_bias = ph['p_getattr_l__self___layer2___0___bn3_bias']
    p_getattr_l__self___layer2___0___downsample_0_weight = ph['p_getattr_l__self___layer2___0___downsample_0_weight']
    p_getattr_l__self___layer2___0___downsample_1_weight = ph['p_getattr_l__self___layer2___0___downsample_1_weight']
    p_getattr_l__self___layer2___0___downsample_1_bias = ph['p_getattr_l__self___layer2___0___downsample_1_bias']
    p_getattr_l__self___layer2___1___conv1_weight = ph['p_getattr_l__self___layer2___1___conv1_weight']
    p_getattr_l__self___layer2___1___bn1_weight = ph['p_getattr_l__self___layer2___1___bn1_weight']
    p_getattr_l__self___layer2___1___bn1_bias = ph['p_getattr_l__self___layer2___1___bn1_bias']
    p_getattr_l__self___layer2___1___conv2_weight = ph['p_getattr_l__self___layer2___1___conv2_weight']
    p_getattr_l__self___layer2___1___bn2_weight = ph['p_getattr_l__self___layer2___1___bn2_weight']
    p_getattr_l__self___layer2___1___bn2_bias = ph['p_getattr_l__self___layer2___1___bn2_bias']
    p_getattr_l__self___layer2___1___conv3_weight = ph['p_getattr_l__self___layer2___1___conv3_weight']
    p_getattr_l__self___layer2___1___bn3_weight = ph['p_getattr_l__self___layer2___1___bn3_weight']
    p_getattr_l__self___layer2___1___bn3_bias = ph['p_getattr_l__self___layer2___1___bn3_bias']
    p_getattr_l__self___layer2___2___conv1_weight = ph['p_getattr_l__self___layer2___2___conv1_weight']
    p_getattr_l__self___layer2___2___bn1_weight = ph['p_getattr_l__self___layer2___2___bn1_weight']
    p_getattr_l__self___layer2___2___bn1_bias = ph['p_getattr_l__self___layer2___2___bn1_bias']
    p_getattr_l__self___layer2___2___conv2_weight = ph['p_getattr_l__self___layer2___2___conv2_weight']
    p_getattr_l__self___layer2___2___bn2_weight = ph['p_getattr_l__self___layer2___2___bn2_weight']
    p_getattr_l__self___layer2___2___bn2_bias = ph['p_getattr_l__self___layer2___2___bn2_bias']
    p_getattr_l__self___layer2___2___conv3_weight = ph['p_getattr_l__self___layer2___2___conv3_weight']
    p_getattr_l__self___layer2___2___bn3_weight = ph['p_getattr_l__self___layer2___2___bn3_weight']
    p_getattr_l__self___layer2___2___bn3_bias = ph['p_getattr_l__self___layer2___2___bn3_bias']
    p_getattr_l__self___layer2___3___conv1_weight = ph['p_getattr_l__self___layer2___3___conv1_weight']
    p_getattr_l__self___layer2___3___bn1_weight = ph['p_getattr_l__self___layer2___3___bn1_weight']
    p_getattr_l__self___layer2___3___bn1_bias = ph['p_getattr_l__self___layer2___3___bn1_bias']
    p_getattr_l__self___layer2___3___conv2_weight = ph['p_getattr_l__self___layer2___3___conv2_weight']
    p_getattr_l__self___layer2___3___bn2_weight = ph['p_getattr_l__self___layer2___3___bn2_weight']
    p_getattr_l__self___layer2___3___bn2_bias = ph['p_getattr_l__self___layer2___3___bn2_bias']
    p_getattr_l__self___layer2___3___conv3_weight = ph['p_getattr_l__self___layer2___3___conv3_weight']
    p_getattr_l__self___layer2___3___bn3_weight = ph['p_getattr_l__self___layer2___3___bn3_weight']
    p_getattr_l__self___layer2___3___bn3_bias = ph['p_getattr_l__self___layer2___3___bn3_bias']
    p_getattr_l__self___layer3___0___conv1_weight = ph['p_getattr_l__self___layer3___0___conv1_weight']
    p_getattr_l__self___layer3___0___bn1_weight = ph['p_getattr_l__self___layer3___0___bn1_weight']
    p_getattr_l__self___layer3___0___bn1_bias = ph['p_getattr_l__self___layer3___0___bn1_bias']
    p_getattr_l__self___layer3___0___conv2_weight = ph['p_getattr_l__self___layer3___0___conv2_weight']
    p_getattr_l__self___layer3___0___bn2_weight = ph['p_getattr_l__self___layer3___0___bn2_weight']
    p_getattr_l__self___layer3___0___bn2_bias = ph['p_getattr_l__self___layer3___0___bn2_bias']
    p_getattr_l__self___layer3___0___conv3_weight = ph['p_getattr_l__self___layer3___0___conv3_weight']
    p_getattr_l__self___layer3___0___bn3_weight = ph['p_getattr_l__self___layer3___0___bn3_weight']
    p_getattr_l__self___layer3___0___bn3_bias = ph['p_getattr_l__self___layer3___0___bn3_bias']
    p_getattr_l__self___layer3___0___downsample_0_weight = ph['p_getattr_l__self___layer3___0___downsample_0_weight']
    p_getattr_l__self___layer3___0___downsample_1_weight = ph['p_getattr_l__self___layer3___0___downsample_1_weight']
    p_getattr_l__self___layer3___0___downsample_1_bias = ph['p_getattr_l__self___layer3___0___downsample_1_bias']
    p_getattr_l__self___layer3___1___conv1_weight = ph['p_getattr_l__self___layer3___1___conv1_weight']
    p_getattr_l__self___layer3___1___bn1_weight = ph['p_getattr_l__self___layer3___1___bn1_weight']
    p_getattr_l__self___layer3___1___bn1_bias = ph['p_getattr_l__self___layer3___1___bn1_bias']
    p_getattr_l__self___layer3___1___conv2_weight = ph['p_getattr_l__self___layer3___1___conv2_weight']
    p_getattr_l__self___layer3___1___bn2_weight = ph['p_getattr_l__self___layer3___1___bn2_weight']
    p_getattr_l__self___layer3___1___bn2_bias = ph['p_getattr_l__self___layer3___1___bn2_bias']
    p_getattr_l__self___layer3___1___conv3_weight = ph['p_getattr_l__self___layer3___1___conv3_weight']
    p_getattr_l__self___layer3___1___bn3_weight = ph['p_getattr_l__self___layer3___1___bn3_weight']
    p_getattr_l__self___layer3___1___bn3_bias = ph['p_getattr_l__self___layer3___1___bn3_bias']
    p_getattr_l__self___layer3___2___conv1_weight = ph['p_getattr_l__self___layer3___2___conv1_weight']
    p_getattr_l__self___layer3___2___bn1_weight = ph['p_getattr_l__self___layer3___2___bn1_weight']
    p_getattr_l__self___layer3___2___bn1_bias = ph['p_getattr_l__self___layer3___2___bn1_bias']
    p_getattr_l__self___layer3___2___conv2_weight = ph['p_getattr_l__self___layer3___2___conv2_weight']
    p_getattr_l__self___layer3___2___bn2_weight = ph['p_getattr_l__self___layer3___2___bn2_weight']
    p_getattr_l__self___layer3___2___bn2_bias = ph['p_getattr_l__self___layer3___2___bn2_bias']
    p_getattr_l__self___layer3___2___conv3_weight = ph['p_getattr_l__self___layer3___2___conv3_weight']
    p_getattr_l__self___layer3___2___bn3_weight = ph['p_getattr_l__self___layer3___2___bn3_weight']
    p_getattr_l__self___layer3___2___bn3_bias = ph['p_getattr_l__self___layer3___2___bn3_bias']
    p_getattr_l__self___layer3___3___conv1_weight = ph['p_getattr_l__self___layer3___3___conv1_weight']
    p_getattr_l__self___layer3___3___bn1_weight = ph['p_getattr_l__self___layer3___3___bn1_weight']
    p_getattr_l__self___layer3___3___bn1_bias = ph['p_getattr_l__self___layer3___3___bn1_bias']
    p_getattr_l__self___layer3___3___conv2_weight = ph['p_getattr_l__self___layer3___3___conv2_weight']
    p_getattr_l__self___layer3___3___bn2_weight = ph['p_getattr_l__self___layer3___3___bn2_weight']
    p_getattr_l__self___layer3___3___bn2_bias = ph['p_getattr_l__self___layer3___3___bn2_bias']
    p_getattr_l__self___layer3___3___conv3_weight = ph['p_getattr_l__self___layer3___3___conv3_weight']
    p_getattr_l__self___layer3___3___bn3_weight = ph['p_getattr_l__self___layer3___3___bn3_weight']
    p_getattr_l__self___layer3___3___bn3_bias = ph['p_getattr_l__self___layer3___3___bn3_bias']
    p_getattr_l__self___layer3___4___conv1_weight = ph['p_getattr_l__self___layer3___4___conv1_weight']
    p_getattr_l__self___layer3___4___bn1_weight = ph['p_getattr_l__self___layer3___4___bn1_weight']
    p_getattr_l__self___layer3___4___bn1_bias = ph['p_getattr_l__self___layer3___4___bn1_bias']
    p_getattr_l__self___layer3___4___conv2_weight = ph['p_getattr_l__self___layer3___4___conv2_weight']
    p_getattr_l__self___layer3___4___bn2_weight = ph['p_getattr_l__self___layer3___4___bn2_weight']
    p_getattr_l__self___layer3___4___bn2_bias = ph['p_getattr_l__self___layer3___4___bn2_bias']
    p_getattr_l__self___layer3___4___conv3_weight = ph['p_getattr_l__self___layer3___4___conv3_weight']
    p_getattr_l__self___layer3___4___bn3_weight = ph['p_getattr_l__self___layer3___4___bn3_weight']
    p_getattr_l__self___layer3___4___bn3_bias = ph['p_getattr_l__self___layer3___4___bn3_bias']
    p_getattr_l__self___layer3___5___conv1_weight = ph['p_getattr_l__self___layer3___5___conv1_weight']
    p_getattr_l__self___layer3___5___bn1_weight = ph['p_getattr_l__self___layer3___5___bn1_weight']
    p_getattr_l__self___layer3___5___bn1_bias = ph['p_getattr_l__self___layer3___5___bn1_bias']
    p_getattr_l__self___layer3___5___conv2_weight = ph['p_getattr_l__self___layer3___5___conv2_weight']
    p_getattr_l__self___layer3___5___bn2_weight = ph['p_getattr_l__self___layer3___5___bn2_weight']
    p_getattr_l__self___layer3___5___bn2_bias = ph['p_getattr_l__self___layer3___5___bn2_bias']
    p_getattr_l__self___layer3___5___conv3_weight = ph['p_getattr_l__self___layer3___5___conv3_weight']
    p_getattr_l__self___layer3___5___bn3_weight = ph['p_getattr_l__self___layer3___5___bn3_weight']
    p_getattr_l__self___layer3___5___bn3_bias = ph['p_getattr_l__self___layer3___5___bn3_bias']
    p_getattr_l__self___layer3___6___conv1_weight = ph['p_getattr_l__self___layer3___6___conv1_weight']
    p_getattr_l__self___layer3___6___bn1_weight = ph['p_getattr_l__self___layer3___6___bn1_weight']
    p_getattr_l__self___layer3___6___bn1_bias = ph['p_getattr_l__self___layer3___6___bn1_bias']
    p_getattr_l__self___layer3___6___conv2_weight = ph['p_getattr_l__self___layer3___6___conv2_weight']
    p_getattr_l__self___layer3___6___bn2_weight = ph['p_getattr_l__self___layer3___6___bn2_weight']
    p_getattr_l__self___layer3___6___bn2_bias = ph['p_getattr_l__self___layer3___6___bn2_bias']
    p_getattr_l__self___layer3___6___conv3_weight = ph['p_getattr_l__self___layer3___6___conv3_weight']
    p_getattr_l__self___layer3___6___bn3_weight = ph['p_getattr_l__self___layer3___6___bn3_weight']
    p_getattr_l__self___layer3___6___bn3_bias = ph['p_getattr_l__self___layer3___6___bn3_bias']
    p_getattr_l__self___layer3___7___conv1_weight = ph['p_getattr_l__self___layer3___7___conv1_weight']
    p_getattr_l__self___layer3___7___bn1_weight = ph['p_getattr_l__self___layer3___7___bn1_weight']
    p_getattr_l__self___layer3___7___bn1_bias = ph['p_getattr_l__self___layer3___7___bn1_bias']
    p_getattr_l__self___layer3___7___conv2_weight = ph['p_getattr_l__self___layer3___7___conv2_weight']
    p_getattr_l__self___layer3___7___bn2_weight = ph['p_getattr_l__self___layer3___7___bn2_weight']
    p_getattr_l__self___layer3___7___bn2_bias = ph['p_getattr_l__self___layer3___7___bn2_bias']
    p_getattr_l__self___layer3___7___conv3_weight = ph['p_getattr_l__self___layer3___7___conv3_weight']
    p_getattr_l__self___layer3___7___bn3_weight = ph['p_getattr_l__self___layer3___7___bn3_weight']
    p_getattr_l__self___layer3___7___bn3_bias = ph['p_getattr_l__self___layer3___7___bn3_bias']
    p_getattr_l__self___layer3___8___conv1_weight = ph['p_getattr_l__self___layer3___8___conv1_weight']
    p_getattr_l__self___layer3___8___bn1_weight = ph['p_getattr_l__self___layer3___8___bn1_weight']
    p_getattr_l__self___layer3___8___bn1_bias = ph['p_getattr_l__self___layer3___8___bn1_bias']
    p_getattr_l__self___layer3___8___conv2_weight = ph['p_getattr_l__self___layer3___8___conv2_weight']
    p_getattr_l__self___layer3___8___bn2_weight = ph['p_getattr_l__self___layer3___8___bn2_weight']
    p_getattr_l__self___layer3___8___bn2_bias = ph['p_getattr_l__self___layer3___8___bn2_bias']
    p_getattr_l__self___layer3___8___conv3_weight = ph['p_getattr_l__self___layer3___8___conv3_weight']
    p_getattr_l__self___layer3___8___bn3_weight = ph['p_getattr_l__self___layer3___8___bn3_weight']
    p_getattr_l__self___layer3___8___bn3_bias = ph['p_getattr_l__self___layer3___8___bn3_bias']
    p_getattr_l__self___layer3___9___conv1_weight = ph['p_getattr_l__self___layer3___9___conv1_weight']
    p_getattr_l__self___layer3___9___bn1_weight = ph['p_getattr_l__self___layer3___9___bn1_weight']
    p_getattr_l__self___layer3___9___bn1_bias = ph['p_getattr_l__self___layer3___9___bn1_bias']
    p_getattr_l__self___layer3___9___conv2_weight = ph['p_getattr_l__self___layer3___9___conv2_weight']
    p_getattr_l__self___layer3___9___bn2_weight = ph['p_getattr_l__self___layer3___9___bn2_weight']
    p_getattr_l__self___layer3___9___bn2_bias = ph['p_getattr_l__self___layer3___9___bn2_bias']
    p_getattr_l__self___layer3___9___conv3_weight = ph['p_getattr_l__self___layer3___9___conv3_weight']
    p_getattr_l__self___layer3___9___bn3_weight = ph['p_getattr_l__self___layer3___9___bn3_weight']
    p_getattr_l__self___layer3___9___bn3_bias = ph['p_getattr_l__self___layer3___9___bn3_bias']
    p_getattr_l__self___layer3___10___conv1_weight = ph['p_getattr_l__self___layer3___10___conv1_weight']
    p_getattr_l__self___layer3___10___bn1_weight = ph['p_getattr_l__self___layer3___10___bn1_weight']
    p_getattr_l__self___layer3___10___bn1_bias = ph['p_getattr_l__self___layer3___10___bn1_bias']
    p_getattr_l__self___layer3___10___conv2_weight = ph['p_getattr_l__self___layer3___10___conv2_weight']
    p_getattr_l__self___layer3___10___bn2_weight = ph['p_getattr_l__self___layer3___10___bn2_weight']
    p_getattr_l__self___layer3___10___bn2_bias = ph['p_getattr_l__self___layer3___10___bn2_bias']
    p_getattr_l__self___layer3___10___conv3_weight = ph['p_getattr_l__self___layer3___10___conv3_weight']
    p_getattr_l__self___layer3___10___bn3_weight = ph['p_getattr_l__self___layer3___10___bn3_weight']
    p_getattr_l__self___layer3___10___bn3_bias = ph['p_getattr_l__self___layer3___10___bn3_bias']
    p_getattr_l__self___layer3___11___conv1_weight = ph['p_getattr_l__self___layer3___11___conv1_weight']
    p_getattr_l__self___layer3___11___bn1_weight = ph['p_getattr_l__self___layer3___11___bn1_weight']
    p_getattr_l__self___layer3___11___bn1_bias = ph['p_getattr_l__self___layer3___11___bn1_bias']
    p_getattr_l__self___layer3___11___conv2_weight = ph['p_getattr_l__self___layer3___11___conv2_weight']
    p_getattr_l__self___layer3___11___bn2_weight = ph['p_getattr_l__self___layer3___11___bn2_weight']
    p_getattr_l__self___layer3___11___bn2_bias = ph['p_getattr_l__self___layer3___11___bn2_bias']
    p_getattr_l__self___layer3___11___conv3_weight = ph['p_getattr_l__self___layer3___11___conv3_weight']
    p_getattr_l__self___layer3___11___bn3_weight = ph['p_getattr_l__self___layer3___11___bn3_weight']
    p_getattr_l__self___layer3___11___bn3_bias = ph['p_getattr_l__self___layer3___11___bn3_bias']
    p_getattr_l__self___layer3___12___conv1_weight = ph['p_getattr_l__self___layer3___12___conv1_weight']
    p_getattr_l__self___layer3___12___bn1_weight = ph['p_getattr_l__self___layer3___12___bn1_weight']
    p_getattr_l__self___layer3___12___bn1_bias = ph['p_getattr_l__self___layer3___12___bn1_bias']
    p_getattr_l__self___layer3___12___conv2_weight = ph['p_getattr_l__self___layer3___12___conv2_weight']
    p_getattr_l__self___layer3___12___bn2_weight = ph['p_getattr_l__self___layer3___12___bn2_weight']
    p_getattr_l__self___layer3___12___bn2_bias = ph['p_getattr_l__self___layer3___12___bn2_bias']
    p_getattr_l__self___layer3___12___conv3_weight = ph['p_getattr_l__self___layer3___12___conv3_weight']
    p_getattr_l__self___layer3___12___bn3_weight = ph['p_getattr_l__self___layer3___12___bn3_weight']
    p_getattr_l__self___layer3___12___bn3_bias = ph['p_getattr_l__self___layer3___12___bn3_bias']
    p_getattr_l__self___layer3___13___conv1_weight = ph['p_getattr_l__self___layer3___13___conv1_weight']
    p_getattr_l__self___layer3___13___bn1_weight = ph['p_getattr_l__self___layer3___13___bn1_weight']
    p_getattr_l__self___layer3___13___bn1_bias = ph['p_getattr_l__self___layer3___13___bn1_bias']
    p_getattr_l__self___layer3___13___conv2_weight = ph['p_getattr_l__self___layer3___13___conv2_weight']
    p_getattr_l__self___layer3___13___bn2_weight = ph['p_getattr_l__self___layer3___13___bn2_weight']
    p_getattr_l__self___layer3___13___bn2_bias = ph['p_getattr_l__self___layer3___13___bn2_bias']
    p_getattr_l__self___layer3___13___conv3_weight = ph['p_getattr_l__self___layer3___13___conv3_weight']
    p_getattr_l__self___layer3___13___bn3_weight = ph['p_getattr_l__self___layer3___13___bn3_weight']
    p_getattr_l__self___layer3___13___bn3_bias = ph['p_getattr_l__self___layer3___13___bn3_bias']
    p_getattr_l__self___layer3___14___conv1_weight = ph['p_getattr_l__self___layer3___14___conv1_weight']
    p_getattr_l__self___layer3___14___bn1_weight = ph['p_getattr_l__self___layer3___14___bn1_weight']
    p_getattr_l__self___layer3___14___bn1_bias = ph['p_getattr_l__self___layer3___14___bn1_bias']
    p_getattr_l__self___layer3___14___conv2_weight = ph['p_getattr_l__self___layer3___14___conv2_weight']
    p_getattr_l__self___layer3___14___bn2_weight = ph['p_getattr_l__self___layer3___14___bn2_weight']
    p_getattr_l__self___layer3___14___bn2_bias = ph['p_getattr_l__self___layer3___14___bn2_bias']
    p_getattr_l__self___layer3___14___conv3_weight = ph['p_getattr_l__self___layer3___14___conv3_weight']
    p_getattr_l__self___layer3___14___bn3_weight = ph['p_getattr_l__self___layer3___14___bn3_weight']
    p_getattr_l__self___layer3___14___bn3_bias = ph['p_getattr_l__self___layer3___14___bn3_bias']
    p_getattr_l__self___layer3___15___conv1_weight = ph['p_getattr_l__self___layer3___15___conv1_weight']
    p_getattr_l__self___layer3___15___bn1_weight = ph['p_getattr_l__self___layer3___15___bn1_weight']
    p_getattr_l__self___layer3___15___bn1_bias = ph['p_getattr_l__self___layer3___15___bn1_bias']
    p_getattr_l__self___layer3___15___conv2_weight = ph['p_getattr_l__self___layer3___15___conv2_weight']
    p_getattr_l__self___layer3___15___bn2_weight = ph['p_getattr_l__self___layer3___15___bn2_weight']
    p_getattr_l__self___layer3___15___bn2_bias = ph['p_getattr_l__self___layer3___15___bn2_bias']
    p_getattr_l__self___layer3___15___conv3_weight = ph['p_getattr_l__self___layer3___15___conv3_weight']
    p_getattr_l__self___layer3___15___bn3_weight = ph['p_getattr_l__self___layer3___15___bn3_weight']
    p_getattr_l__self___layer3___15___bn3_bias = ph['p_getattr_l__self___layer3___15___bn3_bias']
    p_getattr_l__self___layer3___16___conv1_weight = ph['p_getattr_l__self___layer3___16___conv1_weight']
    p_getattr_l__self___layer3___16___bn1_weight = ph['p_getattr_l__self___layer3___16___bn1_weight']
    p_getattr_l__self___layer3___16___bn1_bias = ph['p_getattr_l__self___layer3___16___bn1_bias']
    p_getattr_l__self___layer3___16___conv2_weight = ph['p_getattr_l__self___layer3___16___conv2_weight']
    p_getattr_l__self___layer3___16___bn2_weight = ph['p_getattr_l__self___layer3___16___bn2_weight']
    p_getattr_l__self___layer3___16___bn2_bias = ph['p_getattr_l__self___layer3___16___bn2_bias']
    p_getattr_l__self___layer3___16___conv3_weight = ph['p_getattr_l__self___layer3___16___conv3_weight']
    p_getattr_l__self___layer3___16___bn3_weight = ph['p_getattr_l__self___layer3___16___bn3_weight']
    p_getattr_l__self___layer3___16___bn3_bias = ph['p_getattr_l__self___layer3___16___bn3_bias']
    p_getattr_l__self___layer3___17___conv1_weight = ph['p_getattr_l__self___layer3___17___conv1_weight']
    p_getattr_l__self___layer3___17___bn1_weight = ph['p_getattr_l__self___layer3___17___bn1_weight']
    p_getattr_l__self___layer3___17___bn1_bias = ph['p_getattr_l__self___layer3___17___bn1_bias']
    p_getattr_l__self___layer3___17___conv2_weight = ph['p_getattr_l__self___layer3___17___conv2_weight']
    p_getattr_l__self___layer3___17___bn2_weight = ph['p_getattr_l__self___layer3___17___bn2_weight']
    p_getattr_l__self___layer3___17___bn2_bias = ph['p_getattr_l__self___layer3___17___bn2_bias']
    p_getattr_l__self___layer3___17___conv3_weight = ph['p_getattr_l__self___layer3___17___conv3_weight']
    p_getattr_l__self___layer3___17___bn3_weight = ph['p_getattr_l__self___layer3___17___bn3_weight']
    p_getattr_l__self___layer3___17___bn3_bias = ph['p_getattr_l__self___layer3___17___bn3_bias']
    p_getattr_l__self___layer3___18___conv1_weight = ph['p_getattr_l__self___layer3___18___conv1_weight']
    p_getattr_l__self___layer3___18___bn1_weight = ph['p_getattr_l__self___layer3___18___bn1_weight']
    p_getattr_l__self___layer3___18___bn1_bias = ph['p_getattr_l__self___layer3___18___bn1_bias']
    p_getattr_l__self___layer3___18___conv2_weight = ph['p_getattr_l__self___layer3___18___conv2_weight']
    p_getattr_l__self___layer3___18___bn2_weight = ph['p_getattr_l__self___layer3___18___bn2_weight']
    p_getattr_l__self___layer3___18___bn2_bias = ph['p_getattr_l__self___layer3___18___bn2_bias']
    p_getattr_l__self___layer3___18___conv3_weight = ph['p_getattr_l__self___layer3___18___conv3_weight']
    p_getattr_l__self___layer3___18___bn3_weight = ph['p_getattr_l__self___layer3___18___bn3_weight']
    p_getattr_l__self___layer3___18___bn3_bias = ph['p_getattr_l__self___layer3___18___bn3_bias']
    p_getattr_l__self___layer3___19___conv1_weight = ph['p_getattr_l__self___layer3___19___conv1_weight']
    p_getattr_l__self___layer3___19___bn1_weight = ph['p_getattr_l__self___layer3___19___bn1_weight']
    p_getattr_l__self___layer3___19___bn1_bias = ph['p_getattr_l__self___layer3___19___bn1_bias']
    p_getattr_l__self___layer3___19___conv2_weight = ph['p_getattr_l__self___layer3___19___conv2_weight']
    p_getattr_l__self___layer3___19___bn2_weight = ph['p_getattr_l__self___layer3___19___bn2_weight']
    p_getattr_l__self___layer3___19___bn2_bias = ph['p_getattr_l__self___layer3___19___bn2_bias']
    p_getattr_l__self___layer3___19___conv3_weight = ph['p_getattr_l__self___layer3___19___conv3_weight']
    p_getattr_l__self___layer3___19___bn3_weight = ph['p_getattr_l__self___layer3___19___bn3_weight']
    p_getattr_l__self___layer3___19___bn3_bias = ph['p_getattr_l__self___layer3___19___bn3_bias']
    p_getattr_l__self___layer3___20___conv1_weight = ph['p_getattr_l__self___layer3___20___conv1_weight']
    p_getattr_l__self___layer3___20___bn1_weight = ph['p_getattr_l__self___layer3___20___bn1_weight']
    p_getattr_l__self___layer3___20___bn1_bias = ph['p_getattr_l__self___layer3___20___bn1_bias']
    p_getattr_l__self___layer3___20___conv2_weight = ph['p_getattr_l__self___layer3___20___conv2_weight']
    p_getattr_l__self___layer3___20___bn2_weight = ph['p_getattr_l__self___layer3___20___bn2_weight']
    p_getattr_l__self___layer3___20___bn2_bias = ph['p_getattr_l__self___layer3___20___bn2_bias']
    p_getattr_l__self___layer3___20___conv3_weight = ph['p_getattr_l__self___layer3___20___conv3_weight']
    p_getattr_l__self___layer3___20___bn3_weight = ph['p_getattr_l__self___layer3___20___bn3_weight']
    p_getattr_l__self___layer3___20___bn3_bias = ph['p_getattr_l__self___layer3___20___bn3_bias']
    p_getattr_l__self___layer3___21___conv1_weight = ph['p_getattr_l__self___layer3___21___conv1_weight']
    p_getattr_l__self___layer3___21___bn1_weight = ph['p_getattr_l__self___layer3___21___bn1_weight']
    p_getattr_l__self___layer3___21___bn1_bias = ph['p_getattr_l__self___layer3___21___bn1_bias']
    p_getattr_l__self___layer3___21___conv2_weight = ph['p_getattr_l__self___layer3___21___conv2_weight']
    p_getattr_l__self___layer3___21___bn2_weight = ph['p_getattr_l__self___layer3___21___bn2_weight']
    p_getattr_l__self___layer3___21___bn2_bias = ph['p_getattr_l__self___layer3___21___bn2_bias']
    p_getattr_l__self___layer3___21___conv3_weight = ph['p_getattr_l__self___layer3___21___conv3_weight']
    p_getattr_l__self___layer3___21___bn3_weight = ph['p_getattr_l__self___layer3___21___bn3_weight']
    p_getattr_l__self___layer3___21___bn3_bias = ph['p_getattr_l__self___layer3___21___bn3_bias']
    p_getattr_l__self___layer3___22___conv1_weight = ph['p_getattr_l__self___layer3___22___conv1_weight']
    p_getattr_l__self___layer3___22___bn1_weight = ph['p_getattr_l__self___layer3___22___bn1_weight']
    p_getattr_l__self___layer3___22___bn1_bias = ph['p_getattr_l__self___layer3___22___bn1_bias']
    p_getattr_l__self___layer3___22___conv2_weight = ph['p_getattr_l__self___layer3___22___conv2_weight']
    p_getattr_l__self___layer3___22___bn2_weight = ph['p_getattr_l__self___layer3___22___bn2_weight']
    p_getattr_l__self___layer3___22___bn2_bias = ph['p_getattr_l__self___layer3___22___bn2_bias']
    p_getattr_l__self___layer3___22___conv3_weight = ph['p_getattr_l__self___layer3___22___conv3_weight']
    p_getattr_l__self___layer3___22___bn3_weight = ph['p_getattr_l__self___layer3___22___bn3_weight']
    p_getattr_l__self___layer3___22___bn3_bias = ph['p_getattr_l__self___layer3___22___bn3_bias']
    p_getattr_l__self___layer4___0___conv1_weight = ph['p_getattr_l__self___layer4___0___conv1_weight']
    p_getattr_l__self___layer4___0___bn1_weight = ph['p_getattr_l__self___layer4___0___bn1_weight']
    p_getattr_l__self___layer4___0___bn1_bias = ph['p_getattr_l__self___layer4___0___bn1_bias']
    p_getattr_l__self___layer4___0___conv2_weight = ph['p_getattr_l__self___layer4___0___conv2_weight']
    p_getattr_l__self___layer4___0___bn2_weight = ph['p_getattr_l__self___layer4___0___bn2_weight']
    p_getattr_l__self___layer4___0___bn2_bias = ph['p_getattr_l__self___layer4___0___bn2_bias']
    p_getattr_l__self___layer4___0___conv3_weight = ph['p_getattr_l__self___layer4___0___conv3_weight']
    p_getattr_l__self___layer4___0___bn3_weight = ph['p_getattr_l__self___layer4___0___bn3_weight']
    p_getattr_l__self___layer4___0___bn3_bias = ph['p_getattr_l__self___layer4___0___bn3_bias']
    p_getattr_l__self___layer4___0___downsample_0_weight = ph['p_getattr_l__self___layer4___0___downsample_0_weight']
    p_getattr_l__self___layer4___0___downsample_1_weight = ph['p_getattr_l__self___layer4___0___downsample_1_weight']
    p_getattr_l__self___layer4___0___downsample_1_bias = ph['p_getattr_l__self___layer4___0___downsample_1_bias']
    p_getattr_l__self___layer4___1___conv1_weight = ph['p_getattr_l__self___layer4___1___conv1_weight']
    p_getattr_l__self___layer4___1___bn1_weight = ph['p_getattr_l__self___layer4___1___bn1_weight']
    p_getattr_l__self___layer4___1___bn1_bias = ph['p_getattr_l__self___layer4___1___bn1_bias']
    p_getattr_l__self___layer4___1___conv2_weight = ph['p_getattr_l__self___layer4___1___conv2_weight']
    p_getattr_l__self___layer4___1___bn2_weight = ph['p_getattr_l__self___layer4___1___bn2_weight']
    p_getattr_l__self___layer4___1___bn2_bias = ph['p_getattr_l__self___layer4___1___bn2_bias']
    p_getattr_l__self___layer4___1___conv3_weight = ph['p_getattr_l__self___layer4___1___conv3_weight']
    p_getattr_l__self___layer4___1___bn3_weight = ph['p_getattr_l__self___layer4___1___bn3_weight']
    p_getattr_l__self___layer4___1___bn3_bias = ph['p_getattr_l__self___layer4___1___bn3_bias']
    p_getattr_l__self___layer4___2___conv1_weight = ph['p_getattr_l__self___layer4___2___conv1_weight']
    p_getattr_l__self___layer4___2___bn1_weight = ph['p_getattr_l__self___layer4___2___bn1_weight']
    p_getattr_l__self___layer4___2___bn1_bias = ph['p_getattr_l__self___layer4___2___bn1_bias']
    p_getattr_l__self___layer4___2___conv2_weight = ph['p_getattr_l__self___layer4___2___conv2_weight']
    p_getattr_l__self___layer4___2___bn2_weight = ph['p_getattr_l__self___layer4___2___bn2_weight']
    p_getattr_l__self___layer4___2___bn2_bias = ph['p_getattr_l__self___layer4___2___bn2_bias']
    p_getattr_l__self___layer4___2___conv3_weight = ph['p_getattr_l__self___layer4___2___conv3_weight']
    p_getattr_l__self___layer4___2___bn3_weight = ph['p_getattr_l__self___layer4___2___bn3_weight']
    p_getattr_l__self___layer4___2___bn3_bias = ph['p_getattr_l__self___layer4___2___bn3_bias']
    p_fc_weight = ph['p_fc_weight']
    p_fc_bias = ph['p_fc_bias']
    b_bn1_running_mean = ph['b_bn1_running_mean']
    b_bn1_running_var = ph['b_bn1_running_var']
    b_bn1_num_batches_tracked = ph['b_bn1_num_batches_tracked']
    b_getattr_l__self___layer1___0___bn1_running_mean = ph['b_getattr_l__self___layer1___0___bn1_running_mean']
    b_getattr_l__self___layer1___0___bn1_running_var = ph['b_getattr_l__self___layer1___0___bn1_running_var']
    b_getattr_l__self___layer1___0___bn1_num_batches_tracked = ph['b_getattr_l__self___layer1___0___bn1_num_batches_tracked']
    b_getattr_l__self___layer1___0___bn2_running_mean = ph['b_getattr_l__self___layer1___0___bn2_running_mean']
    b_getattr_l__self___layer1___0___bn2_running_var = ph['b_getattr_l__self___layer1___0___bn2_running_var']
    b_getattr_l__self___layer1___0___bn2_num_batches_tracked = ph['b_getattr_l__self___layer1___0___bn2_num_batches_tracked']
    b_getattr_l__self___layer1___0___bn3_running_mean = ph['b_getattr_l__self___layer1___0___bn3_running_mean']
    b_getattr_l__self___layer1___0___bn3_running_var = ph['b_getattr_l__self___layer1___0___bn3_running_var']
    b_getattr_l__self___layer1___0___bn3_num_batches_tracked = ph['b_getattr_l__self___layer1___0___bn3_num_batches_tracked']
    b_getattr_l__self___layer1___0___downsample_1_running_mean = ph['b_getattr_l__self___layer1___0___downsample_1_running_mean']
    b_getattr_l__self___layer1___0___downsample_1_running_var = ph['b_getattr_l__self___layer1___0___downsample_1_running_var']
    b_getattr_l__self___layer1___0___downsample_1_num_batches_tracked = ph['b_getattr_l__self___layer1___0___downsample_1_num_batches_tracked']
    b_getattr_l__self___layer1___1___bn1_running_mean = ph['b_getattr_l__self___layer1___1___bn1_running_mean']
    b_getattr_l__self___layer1___1___bn1_running_var = ph['b_getattr_l__self___layer1___1___bn1_running_var']
    b_getattr_l__self___layer1___1___bn1_num_batches_tracked = ph['b_getattr_l__self___layer1___1___bn1_num_batches_tracked']
    b_getattr_l__self___layer1___1___bn2_running_mean = ph['b_getattr_l__self___layer1___1___bn2_running_mean']
    b_getattr_l__self___layer1___1___bn2_running_var = ph['b_getattr_l__self___layer1___1___bn2_running_var']
    b_getattr_l__self___layer1___1___bn2_num_batches_tracked = ph['b_getattr_l__self___layer1___1___bn2_num_batches_tracked']
    b_getattr_l__self___layer1___1___bn3_running_mean = ph['b_getattr_l__self___layer1___1___bn3_running_mean']
    b_getattr_l__self___layer1___1___bn3_running_var = ph['b_getattr_l__self___layer1___1___bn3_running_var']
    b_getattr_l__self___layer1___1___bn3_num_batches_tracked = ph['b_getattr_l__self___layer1___1___bn3_num_batches_tracked']
    b_getattr_l__self___layer1___2___bn1_running_mean = ph['b_getattr_l__self___layer1___2___bn1_running_mean']
    b_getattr_l__self___layer1___2___bn1_running_var = ph['b_getattr_l__self___layer1___2___bn1_running_var']
    b_getattr_l__self___layer1___2___bn1_num_batches_tracked = ph['b_getattr_l__self___layer1___2___bn1_num_batches_tracked']
    b_getattr_l__self___layer1___2___bn2_running_mean = ph['b_getattr_l__self___layer1___2___bn2_running_mean']
    b_getattr_l__self___layer1___2___bn2_running_var = ph['b_getattr_l__self___layer1___2___bn2_running_var']
    b_getattr_l__self___layer1___2___bn2_num_batches_tracked = ph['b_getattr_l__self___layer1___2___bn2_num_batches_tracked']
    b_getattr_l__self___layer1___2___bn3_running_mean = ph['b_getattr_l__self___layer1___2___bn3_running_mean']
    b_getattr_l__self___layer1___2___bn3_running_var = ph['b_getattr_l__self___layer1___2___bn3_running_var']
    b_getattr_l__self___layer1___2___bn3_num_batches_tracked = ph['b_getattr_l__self___layer1___2___bn3_num_batches_tracked']
    b_getattr_l__self___layer2___0___bn1_running_mean = ph['b_getattr_l__self___layer2___0___bn1_running_mean']
    b_getattr_l__self___layer2___0___bn1_running_var = ph['b_getattr_l__self___layer2___0___bn1_running_var']
    b_getattr_l__self___layer2___0___bn1_num_batches_tracked = ph['b_getattr_l__self___layer2___0___bn1_num_batches_tracked']
    b_getattr_l__self___layer2___0___bn2_running_mean = ph['b_getattr_l__self___layer2___0___bn2_running_mean']
    b_getattr_l__self___layer2___0___bn2_running_var = ph['b_getattr_l__self___layer2___0___bn2_running_var']
    b_getattr_l__self___layer2___0___bn2_num_batches_tracked = ph['b_getattr_l__self___layer2___0___bn2_num_batches_tracked']
    b_getattr_l__self___layer2___0___bn3_running_mean = ph['b_getattr_l__self___layer2___0___bn3_running_mean']
    b_getattr_l__self___layer2___0___bn3_running_var = ph['b_getattr_l__self___layer2___0___bn3_running_var']
    b_getattr_l__self___layer2___0___bn3_num_batches_tracked = ph['b_getattr_l__self___layer2___0___bn3_num_batches_tracked']
    b_getattr_l__self___layer2___0___downsample_1_running_mean = ph['b_getattr_l__self___layer2___0___downsample_1_running_mean']
    b_getattr_l__self___layer2___0___downsample_1_running_var = ph['b_getattr_l__self___layer2___0___downsample_1_running_var']
    b_getattr_l__self___layer2___0___downsample_1_num_batches_tracked = ph['b_getattr_l__self___layer2___0___downsample_1_num_batches_tracked']
    b_getattr_l__self___layer2___1___bn1_running_mean = ph['b_getattr_l__self___layer2___1___bn1_running_mean']
    b_getattr_l__self___layer2___1___bn1_running_var = ph['b_getattr_l__self___layer2___1___bn1_running_var']
    b_getattr_l__self___layer2___1___bn1_num_batches_tracked = ph['b_getattr_l__self___layer2___1___bn1_num_batches_tracked']
    b_getattr_l__self___layer2___1___bn2_running_mean = ph['b_getattr_l__self___layer2___1___bn2_running_mean']
    b_getattr_l__self___layer2___1___bn2_running_var = ph['b_getattr_l__self___layer2___1___bn2_running_var']
    b_getattr_l__self___layer2___1___bn2_num_batches_tracked = ph['b_getattr_l__self___layer2___1___bn2_num_batches_tracked']
    b_getattr_l__self___layer2___1___bn3_running_mean = ph['b_getattr_l__self___layer2___1___bn3_running_mean']
    b_getattr_l__self___layer2___1___bn3_running_var = ph['b_getattr_l__self___layer2___1___bn3_running_var']
    b_getattr_l__self___layer2___1___bn3_num_batches_tracked = ph['b_getattr_l__self___layer2___1___bn3_num_batches_tracked']
    b_getattr_l__self___layer2___2___bn1_running_mean = ph['b_getattr_l__self___layer2___2___bn1_running_mean']
    b_getattr_l__self___layer2___2___bn1_running_var = ph['b_getattr_l__self___layer2___2___bn1_running_var']
    b_getattr_l__self___layer2___2___bn1_num_batches_tracked = ph['b_getattr_l__self___layer2___2___bn1_num_batches_tracked']
    b_getattr_l__self___layer2___2___bn2_running_mean = ph['b_getattr_l__self___layer2___2___bn2_running_mean']
    b_getattr_l__self___layer2___2___bn2_running_var = ph['b_getattr_l__self___layer2___2___bn2_running_var']
    b_getattr_l__self___layer2___2___bn2_num_batches_tracked = ph['b_getattr_l__self___layer2___2___bn2_num_batches_tracked']
    b_getattr_l__self___layer2___2___bn3_running_mean = ph['b_getattr_l__self___layer2___2___bn3_running_mean']
    b_getattr_l__self___layer2___2___bn3_running_var = ph['b_getattr_l__self___layer2___2___bn3_running_var']
    b_getattr_l__self___layer2___2___bn3_num_batches_tracked = ph['b_getattr_l__self___layer2___2___bn3_num_batches_tracked']
    b_getattr_l__self___layer2___3___bn1_running_mean = ph['b_getattr_l__self___layer2___3___bn1_running_mean']
    b_getattr_l__self___layer2___3___bn1_running_var = ph['b_getattr_l__self___layer2___3___bn1_running_var']
    b_getattr_l__self___layer2___3___bn1_num_batches_tracked = ph['b_getattr_l__self___layer2___3___bn1_num_batches_tracked']
    b_getattr_l__self___layer2___3___bn2_running_mean = ph['b_getattr_l__self___layer2___3___bn2_running_mean']
    b_getattr_l__self___layer2___3___bn2_running_var = ph['b_getattr_l__self___layer2___3___bn2_running_var']
    b_getattr_l__self___layer2___3___bn2_num_batches_tracked = ph['b_getattr_l__self___layer2___3___bn2_num_batches_tracked']
    b_getattr_l__self___layer2___3___bn3_running_mean = ph['b_getattr_l__self___layer2___3___bn3_running_mean']
    b_getattr_l__self___layer2___3___bn3_running_var = ph['b_getattr_l__self___layer2___3___bn3_running_var']
    b_getattr_l__self___layer2___3___bn3_num_batches_tracked = ph['b_getattr_l__self___layer2___3___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___0___bn1_running_mean = ph['b_getattr_l__self___layer3___0___bn1_running_mean']
    b_getattr_l__self___layer3___0___bn1_running_var = ph['b_getattr_l__self___layer3___0___bn1_running_var']
    b_getattr_l__self___layer3___0___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___0___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___0___bn2_running_mean = ph['b_getattr_l__self___layer3___0___bn2_running_mean']
    b_getattr_l__self___layer3___0___bn2_running_var = ph['b_getattr_l__self___layer3___0___bn2_running_var']
    b_getattr_l__self___layer3___0___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___0___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___0___bn3_running_mean = ph['b_getattr_l__self___layer3___0___bn3_running_mean']
    b_getattr_l__self___layer3___0___bn3_running_var = ph['b_getattr_l__self___layer3___0___bn3_running_var']
    b_getattr_l__self___layer3___0___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___0___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___0___downsample_1_running_mean = ph['b_getattr_l__self___layer3___0___downsample_1_running_mean']
    b_getattr_l__self___layer3___0___downsample_1_running_var = ph['b_getattr_l__self___layer3___0___downsample_1_running_var']
    b_getattr_l__self___layer3___0___downsample_1_num_batches_tracked = ph['b_getattr_l__self___layer3___0___downsample_1_num_batches_tracked']
    b_getattr_l__self___layer3___1___bn1_running_mean = ph['b_getattr_l__self___layer3___1___bn1_running_mean']
    b_getattr_l__self___layer3___1___bn1_running_var = ph['b_getattr_l__self___layer3___1___bn1_running_var']
    b_getattr_l__self___layer3___1___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___1___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___1___bn2_running_mean = ph['b_getattr_l__self___layer3___1___bn2_running_mean']
    b_getattr_l__self___layer3___1___bn2_running_var = ph['b_getattr_l__self___layer3___1___bn2_running_var']
    b_getattr_l__self___layer3___1___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___1___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___1___bn3_running_mean = ph['b_getattr_l__self___layer3___1___bn3_running_mean']
    b_getattr_l__self___layer3___1___bn3_running_var = ph['b_getattr_l__self___layer3___1___bn3_running_var']
    b_getattr_l__self___layer3___1___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___1___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___2___bn1_running_mean = ph['b_getattr_l__self___layer3___2___bn1_running_mean']
    b_getattr_l__self___layer3___2___bn1_running_var = ph['b_getattr_l__self___layer3___2___bn1_running_var']
    b_getattr_l__self___layer3___2___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___2___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___2___bn2_running_mean = ph['b_getattr_l__self___layer3___2___bn2_running_mean']
    b_getattr_l__self___layer3___2___bn2_running_var = ph['b_getattr_l__self___layer3___2___bn2_running_var']
    b_getattr_l__self___layer3___2___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___2___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___2___bn3_running_mean = ph['b_getattr_l__self___layer3___2___bn3_running_mean']
    b_getattr_l__self___layer3___2___bn3_running_var = ph['b_getattr_l__self___layer3___2___bn3_running_var']
    b_getattr_l__self___layer3___2___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___2___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___3___bn1_running_mean = ph['b_getattr_l__self___layer3___3___bn1_running_mean']
    b_getattr_l__self___layer3___3___bn1_running_var = ph['b_getattr_l__self___layer3___3___bn1_running_var']
    b_getattr_l__self___layer3___3___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___3___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___3___bn2_running_mean = ph['b_getattr_l__self___layer3___3___bn2_running_mean']
    b_getattr_l__self___layer3___3___bn2_running_var = ph['b_getattr_l__self___layer3___3___bn2_running_var']
    b_getattr_l__self___layer3___3___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___3___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___3___bn3_running_mean = ph['b_getattr_l__self___layer3___3___bn3_running_mean']
    b_getattr_l__self___layer3___3___bn3_running_var = ph['b_getattr_l__self___layer3___3___bn3_running_var']
    b_getattr_l__self___layer3___3___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___3___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___4___bn1_running_mean = ph['b_getattr_l__self___layer3___4___bn1_running_mean']
    b_getattr_l__self___layer3___4___bn1_running_var = ph['b_getattr_l__self___layer3___4___bn1_running_var']
    b_getattr_l__self___layer3___4___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___4___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___4___bn2_running_mean = ph['b_getattr_l__self___layer3___4___bn2_running_mean']
    b_getattr_l__self___layer3___4___bn2_running_var = ph['b_getattr_l__self___layer3___4___bn2_running_var']
    b_getattr_l__self___layer3___4___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___4___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___4___bn3_running_mean = ph['b_getattr_l__self___layer3___4___bn3_running_mean']
    b_getattr_l__self___layer3___4___bn3_running_var = ph['b_getattr_l__self___layer3___4___bn3_running_var']
    b_getattr_l__self___layer3___4___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___4___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___5___bn1_running_mean = ph['b_getattr_l__self___layer3___5___bn1_running_mean']
    b_getattr_l__self___layer3___5___bn1_running_var = ph['b_getattr_l__self___layer3___5___bn1_running_var']
    b_getattr_l__self___layer3___5___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___5___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___5___bn2_running_mean = ph['b_getattr_l__self___layer3___5___bn2_running_mean']
    b_getattr_l__self___layer3___5___bn2_running_var = ph['b_getattr_l__self___layer3___5___bn2_running_var']
    b_getattr_l__self___layer3___5___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___5___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___5___bn3_running_mean = ph['b_getattr_l__self___layer3___5___bn3_running_mean']
    b_getattr_l__self___layer3___5___bn3_running_var = ph['b_getattr_l__self___layer3___5___bn3_running_var']
    b_getattr_l__self___layer3___5___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___5___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___6___bn1_running_mean = ph['b_getattr_l__self___layer3___6___bn1_running_mean']
    b_getattr_l__self___layer3___6___bn1_running_var = ph['b_getattr_l__self___layer3___6___bn1_running_var']
    b_getattr_l__self___layer3___6___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___6___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___6___bn2_running_mean = ph['b_getattr_l__self___layer3___6___bn2_running_mean']
    b_getattr_l__self___layer3___6___bn2_running_var = ph['b_getattr_l__self___layer3___6___bn2_running_var']
    b_getattr_l__self___layer3___6___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___6___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___6___bn3_running_mean = ph['b_getattr_l__self___layer3___6___bn3_running_mean']
    b_getattr_l__self___layer3___6___bn3_running_var = ph['b_getattr_l__self___layer3___6___bn3_running_var']
    b_getattr_l__self___layer3___6___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___6___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___7___bn1_running_mean = ph['b_getattr_l__self___layer3___7___bn1_running_mean']
    b_getattr_l__self___layer3___7___bn1_running_var = ph['b_getattr_l__self___layer3___7___bn1_running_var']
    b_getattr_l__self___layer3___7___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___7___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___7___bn2_running_mean = ph['b_getattr_l__self___layer3___7___bn2_running_mean']
    b_getattr_l__self___layer3___7___bn2_running_var = ph['b_getattr_l__self___layer3___7___bn2_running_var']
    b_getattr_l__self___layer3___7___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___7___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___7___bn3_running_mean = ph['b_getattr_l__self___layer3___7___bn3_running_mean']
    b_getattr_l__self___layer3___7___bn3_running_var = ph['b_getattr_l__self___layer3___7___bn3_running_var']
    b_getattr_l__self___layer3___7___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___7___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___8___bn1_running_mean = ph['b_getattr_l__self___layer3___8___bn1_running_mean']
    b_getattr_l__self___layer3___8___bn1_running_var = ph['b_getattr_l__self___layer3___8___bn1_running_var']
    b_getattr_l__self___layer3___8___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___8___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___8___bn2_running_mean = ph['b_getattr_l__self___layer3___8___bn2_running_mean']
    b_getattr_l__self___layer3___8___bn2_running_var = ph['b_getattr_l__self___layer3___8___bn2_running_var']
    b_getattr_l__self___layer3___8___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___8___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___8___bn3_running_mean = ph['b_getattr_l__self___layer3___8___bn3_running_mean']
    b_getattr_l__self___layer3___8___bn3_running_var = ph['b_getattr_l__self___layer3___8___bn3_running_var']
    b_getattr_l__self___layer3___8___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___8___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___9___bn1_running_mean = ph['b_getattr_l__self___layer3___9___bn1_running_mean']
    b_getattr_l__self___layer3___9___bn1_running_var = ph['b_getattr_l__self___layer3___9___bn1_running_var']
    b_getattr_l__self___layer3___9___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___9___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___9___bn2_running_mean = ph['b_getattr_l__self___layer3___9___bn2_running_mean']
    b_getattr_l__self___layer3___9___bn2_running_var = ph['b_getattr_l__self___layer3___9___bn2_running_var']
    b_getattr_l__self___layer3___9___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___9___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___9___bn3_running_mean = ph['b_getattr_l__self___layer3___9___bn3_running_mean']
    b_getattr_l__self___layer3___9___bn3_running_var = ph['b_getattr_l__self___layer3___9___bn3_running_var']
    b_getattr_l__self___layer3___9___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___9___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___10___bn1_running_mean = ph['b_getattr_l__self___layer3___10___bn1_running_mean']
    b_getattr_l__self___layer3___10___bn1_running_var = ph['b_getattr_l__self___layer3___10___bn1_running_var']
    b_getattr_l__self___layer3___10___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___10___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___10___bn2_running_mean = ph['b_getattr_l__self___layer3___10___bn2_running_mean']
    b_getattr_l__self___layer3___10___bn2_running_var = ph['b_getattr_l__self___layer3___10___bn2_running_var']
    b_getattr_l__self___layer3___10___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___10___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___10___bn3_running_mean = ph['b_getattr_l__self___layer3___10___bn3_running_mean']
    b_getattr_l__self___layer3___10___bn3_running_var = ph['b_getattr_l__self___layer3___10___bn3_running_var']
    b_getattr_l__self___layer3___10___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___10___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___11___bn1_running_mean = ph['b_getattr_l__self___layer3___11___bn1_running_mean']
    b_getattr_l__self___layer3___11___bn1_running_var = ph['b_getattr_l__self___layer3___11___bn1_running_var']
    b_getattr_l__self___layer3___11___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___11___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___11___bn2_running_mean = ph['b_getattr_l__self___layer3___11___bn2_running_mean']
    b_getattr_l__self___layer3___11___bn2_running_var = ph['b_getattr_l__self___layer3___11___bn2_running_var']
    b_getattr_l__self___layer3___11___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___11___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___11___bn3_running_mean = ph['b_getattr_l__self___layer3___11___bn3_running_mean']
    b_getattr_l__self___layer3___11___bn3_running_var = ph['b_getattr_l__self___layer3___11___bn3_running_var']
    b_getattr_l__self___layer3___11___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___11___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___12___bn1_running_mean = ph['b_getattr_l__self___layer3___12___bn1_running_mean']
    b_getattr_l__self___layer3___12___bn1_running_var = ph['b_getattr_l__self___layer3___12___bn1_running_var']
    b_getattr_l__self___layer3___12___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___12___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___12___bn2_running_mean = ph['b_getattr_l__self___layer3___12___bn2_running_mean']
    b_getattr_l__self___layer3___12___bn2_running_var = ph['b_getattr_l__self___layer3___12___bn2_running_var']
    b_getattr_l__self___layer3___12___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___12___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___12___bn3_running_mean = ph['b_getattr_l__self___layer3___12___bn3_running_mean']
    b_getattr_l__self___layer3___12___bn3_running_var = ph['b_getattr_l__self___layer3___12___bn3_running_var']
    b_getattr_l__self___layer3___12___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___12___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___13___bn1_running_mean = ph['b_getattr_l__self___layer3___13___bn1_running_mean']
    b_getattr_l__self___layer3___13___bn1_running_var = ph['b_getattr_l__self___layer3___13___bn1_running_var']
    b_getattr_l__self___layer3___13___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___13___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___13___bn2_running_mean = ph['b_getattr_l__self___layer3___13___bn2_running_mean']
    b_getattr_l__self___layer3___13___bn2_running_var = ph['b_getattr_l__self___layer3___13___bn2_running_var']
    b_getattr_l__self___layer3___13___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___13___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___13___bn3_running_mean = ph['b_getattr_l__self___layer3___13___bn3_running_mean']
    b_getattr_l__self___layer3___13___bn3_running_var = ph['b_getattr_l__self___layer3___13___bn3_running_var']
    b_getattr_l__self___layer3___13___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___13___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___14___bn1_running_mean = ph['b_getattr_l__self___layer3___14___bn1_running_mean']
    b_getattr_l__self___layer3___14___bn1_running_var = ph['b_getattr_l__self___layer3___14___bn1_running_var']
    b_getattr_l__self___layer3___14___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___14___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___14___bn2_running_mean = ph['b_getattr_l__self___layer3___14___bn2_running_mean']
    b_getattr_l__self___layer3___14___bn2_running_var = ph['b_getattr_l__self___layer3___14___bn2_running_var']
    b_getattr_l__self___layer3___14___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___14___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___14___bn3_running_mean = ph['b_getattr_l__self___layer3___14___bn3_running_mean']
    b_getattr_l__self___layer3___14___bn3_running_var = ph['b_getattr_l__self___layer3___14___bn3_running_var']
    b_getattr_l__self___layer3___14___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___14___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___15___bn1_running_mean = ph['b_getattr_l__self___layer3___15___bn1_running_mean']
    b_getattr_l__self___layer3___15___bn1_running_var = ph['b_getattr_l__self___layer3___15___bn1_running_var']
    b_getattr_l__self___layer3___15___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___15___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___15___bn2_running_mean = ph['b_getattr_l__self___layer3___15___bn2_running_mean']
    b_getattr_l__self___layer3___15___bn2_running_var = ph['b_getattr_l__self___layer3___15___bn2_running_var']
    b_getattr_l__self___layer3___15___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___15___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___15___bn3_running_mean = ph['b_getattr_l__self___layer3___15___bn3_running_mean']
    b_getattr_l__self___layer3___15___bn3_running_var = ph['b_getattr_l__self___layer3___15___bn3_running_var']
    b_getattr_l__self___layer3___15___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___15___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___16___bn1_running_mean = ph['b_getattr_l__self___layer3___16___bn1_running_mean']
    b_getattr_l__self___layer3___16___bn1_running_var = ph['b_getattr_l__self___layer3___16___bn1_running_var']
    b_getattr_l__self___layer3___16___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___16___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___16___bn2_running_mean = ph['b_getattr_l__self___layer3___16___bn2_running_mean']
    b_getattr_l__self___layer3___16___bn2_running_var = ph['b_getattr_l__self___layer3___16___bn2_running_var']
    b_getattr_l__self___layer3___16___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___16___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___16___bn3_running_mean = ph['b_getattr_l__self___layer3___16___bn3_running_mean']
    b_getattr_l__self___layer3___16___bn3_running_var = ph['b_getattr_l__self___layer3___16___bn3_running_var']
    b_getattr_l__self___layer3___16___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___16___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___17___bn1_running_mean = ph['b_getattr_l__self___layer3___17___bn1_running_mean']
    b_getattr_l__self___layer3___17___bn1_running_var = ph['b_getattr_l__self___layer3___17___bn1_running_var']
    b_getattr_l__self___layer3___17___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___17___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___17___bn2_running_mean = ph['b_getattr_l__self___layer3___17___bn2_running_mean']
    b_getattr_l__self___layer3___17___bn2_running_var = ph['b_getattr_l__self___layer3___17___bn2_running_var']
    b_getattr_l__self___layer3___17___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___17___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___17___bn3_running_mean = ph['b_getattr_l__self___layer3___17___bn3_running_mean']
    b_getattr_l__self___layer3___17___bn3_running_var = ph['b_getattr_l__self___layer3___17___bn3_running_var']
    b_getattr_l__self___layer3___17___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___17___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___18___bn1_running_mean = ph['b_getattr_l__self___layer3___18___bn1_running_mean']
    b_getattr_l__self___layer3___18___bn1_running_var = ph['b_getattr_l__self___layer3___18___bn1_running_var']
    b_getattr_l__self___layer3___18___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___18___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___18___bn2_running_mean = ph['b_getattr_l__self___layer3___18___bn2_running_mean']
    b_getattr_l__self___layer3___18___bn2_running_var = ph['b_getattr_l__self___layer3___18___bn2_running_var']
    b_getattr_l__self___layer3___18___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___18___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___18___bn3_running_mean = ph['b_getattr_l__self___layer3___18___bn3_running_mean']
    b_getattr_l__self___layer3___18___bn3_running_var = ph['b_getattr_l__self___layer3___18___bn3_running_var']
    b_getattr_l__self___layer3___18___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___18___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___19___bn1_running_mean = ph['b_getattr_l__self___layer3___19___bn1_running_mean']
    b_getattr_l__self___layer3___19___bn1_running_var = ph['b_getattr_l__self___layer3___19___bn1_running_var']
    b_getattr_l__self___layer3___19___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___19___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___19___bn2_running_mean = ph['b_getattr_l__self___layer3___19___bn2_running_mean']
    b_getattr_l__self___layer3___19___bn2_running_var = ph['b_getattr_l__self___layer3___19___bn2_running_var']
    b_getattr_l__self___layer3___19___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___19___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___19___bn3_running_mean = ph['b_getattr_l__self___layer3___19___bn3_running_mean']
    b_getattr_l__self___layer3___19___bn3_running_var = ph['b_getattr_l__self___layer3___19___bn3_running_var']
    b_getattr_l__self___layer3___19___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___19___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___20___bn1_running_mean = ph['b_getattr_l__self___layer3___20___bn1_running_mean']
    b_getattr_l__self___layer3___20___bn1_running_var = ph['b_getattr_l__self___layer3___20___bn1_running_var']
    b_getattr_l__self___layer3___20___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___20___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___20___bn2_running_mean = ph['b_getattr_l__self___layer3___20___bn2_running_mean']
    b_getattr_l__self___layer3___20___bn2_running_var = ph['b_getattr_l__self___layer3___20___bn2_running_var']
    b_getattr_l__self___layer3___20___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___20___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___20___bn3_running_mean = ph['b_getattr_l__self___layer3___20___bn3_running_mean']
    b_getattr_l__self___layer3___20___bn3_running_var = ph['b_getattr_l__self___layer3___20___bn3_running_var']
    b_getattr_l__self___layer3___20___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___20___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___21___bn1_running_mean = ph['b_getattr_l__self___layer3___21___bn1_running_mean']
    b_getattr_l__self___layer3___21___bn1_running_var = ph['b_getattr_l__self___layer3___21___bn1_running_var']
    b_getattr_l__self___layer3___21___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___21___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___21___bn2_running_mean = ph['b_getattr_l__self___layer3___21___bn2_running_mean']
    b_getattr_l__self___layer3___21___bn2_running_var = ph['b_getattr_l__self___layer3___21___bn2_running_var']
    b_getattr_l__self___layer3___21___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___21___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___21___bn3_running_mean = ph['b_getattr_l__self___layer3___21___bn3_running_mean']
    b_getattr_l__self___layer3___21___bn3_running_var = ph['b_getattr_l__self___layer3___21___bn3_running_var']
    b_getattr_l__self___layer3___21___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___21___bn3_num_batches_tracked']
    b_getattr_l__self___layer3___22___bn1_running_mean = ph['b_getattr_l__self___layer3___22___bn1_running_mean']
    b_getattr_l__self___layer3___22___bn1_running_var = ph['b_getattr_l__self___layer3___22___bn1_running_var']
    b_getattr_l__self___layer3___22___bn1_num_batches_tracked = ph['b_getattr_l__self___layer3___22___bn1_num_batches_tracked']
    b_getattr_l__self___layer3___22___bn2_running_mean = ph['b_getattr_l__self___layer3___22___bn2_running_mean']
    b_getattr_l__self___layer3___22___bn2_running_var = ph['b_getattr_l__self___layer3___22___bn2_running_var']
    b_getattr_l__self___layer3___22___bn2_num_batches_tracked = ph['b_getattr_l__self___layer3___22___bn2_num_batches_tracked']
    b_getattr_l__self___layer3___22___bn3_running_mean = ph['b_getattr_l__self___layer3___22___bn3_running_mean']
    b_getattr_l__self___layer3___22___bn3_running_var = ph['b_getattr_l__self___layer3___22___bn3_running_var']
    b_getattr_l__self___layer3___22___bn3_num_batches_tracked = ph['b_getattr_l__self___layer3___22___bn3_num_batches_tracked']
    b_getattr_l__self___layer4___0___bn1_running_mean = ph['b_getattr_l__self___layer4___0___bn1_running_mean']
    b_getattr_l__self___layer4___0___bn1_running_var = ph['b_getattr_l__self___layer4___0___bn1_running_var']
    b_getattr_l__self___layer4___0___bn1_num_batches_tracked = ph['b_getattr_l__self___layer4___0___bn1_num_batches_tracked']
    b_getattr_l__self___layer4___0___bn2_running_mean = ph['b_getattr_l__self___layer4___0___bn2_running_mean']
    b_getattr_l__self___layer4___0___bn2_running_var = ph['b_getattr_l__self___layer4___0___bn2_running_var']
    b_getattr_l__self___layer4___0___bn2_num_batches_tracked = ph['b_getattr_l__self___layer4___0___bn2_num_batches_tracked']
    b_getattr_l__self___layer4___0___bn3_running_mean = ph['b_getattr_l__self___layer4___0___bn3_running_mean']
    b_getattr_l__self___layer4___0___bn3_running_var = ph['b_getattr_l__self___layer4___0___bn3_running_var']
    b_getattr_l__self___layer4___0___bn3_num_batches_tracked = ph['b_getattr_l__self___layer4___0___bn3_num_batches_tracked']
    b_getattr_l__self___layer4___0___downsample_1_running_mean = ph['b_getattr_l__self___layer4___0___downsample_1_running_mean']
    b_getattr_l__self___layer4___0___downsample_1_running_var = ph['b_getattr_l__self___layer4___0___downsample_1_running_var']
    b_getattr_l__self___layer4___0___downsample_1_num_batches_tracked = ph['b_getattr_l__self___layer4___0___downsample_1_num_batches_tracked']
    b_getattr_l__self___layer4___1___bn1_running_mean = ph['b_getattr_l__self___layer4___1___bn1_running_mean']
    b_getattr_l__self___layer4___1___bn1_running_var = ph['b_getattr_l__self___layer4___1___bn1_running_var']
    b_getattr_l__self___layer4___1___bn1_num_batches_tracked = ph['b_getattr_l__self___layer4___1___bn1_num_batches_tracked']
    b_getattr_l__self___layer4___1___bn2_running_mean = ph['b_getattr_l__self___layer4___1___bn2_running_mean']
    b_getattr_l__self___layer4___1___bn2_running_var = ph['b_getattr_l__self___layer4___1___bn2_running_var']
    b_getattr_l__self___layer4___1___bn2_num_batches_tracked = ph['b_getattr_l__self___layer4___1___bn2_num_batches_tracked']
    b_getattr_l__self___layer4___1___bn3_running_mean = ph['b_getattr_l__self___layer4___1___bn3_running_mean']
    b_getattr_l__self___layer4___1___bn3_running_var = ph['b_getattr_l__self___layer4___1___bn3_running_var']
    b_getattr_l__self___layer4___1___bn3_num_batches_tracked = ph['b_getattr_l__self___layer4___1___bn3_num_batches_tracked']
    b_getattr_l__self___layer4___2___bn1_running_mean = ph['b_getattr_l__self___layer4___2___bn1_running_mean']
    b_getattr_l__self___layer4___2___bn1_running_var = ph['b_getattr_l__self___layer4___2___bn1_running_var']
    b_getattr_l__self___layer4___2___bn1_num_batches_tracked = ph['b_getattr_l__self___layer4___2___bn1_num_batches_tracked']
    b_getattr_l__self___layer4___2___bn2_running_mean = ph['b_getattr_l__self___layer4___2___bn2_running_mean']
    b_getattr_l__self___layer4___2___bn2_running_var = ph['b_getattr_l__self___layer4___2___bn2_running_var']
    b_getattr_l__self___layer4___2___bn2_num_batches_tracked = ph['b_getattr_l__self___layer4___2___bn2_num_batches_tracked']
    b_getattr_l__self___layer4___2___bn3_running_mean = ph['b_getattr_l__self___layer4___2___bn3_running_mean']
    b_getattr_l__self___layer4___2___bn3_running_var = ph['b_getattr_l__self___layer4___2___bn3_running_var']
    b_getattr_l__self___layer4___2___bn3_num_batches_tracked = ph['b_getattr_l__self___layer4___2___bn3_num_batches_tracked']
    x = ph['x']
    conv2d = torch.ops.aten.conv2d.default(x, p_conv1_weight, None, [2, 2], [3, 3])
    add_ = torch.ops.aten.add_.Tensor(b_bn1_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_bn1_weight, p_bn1_bias, b_bn1_running_mean, b_bn1_running_var, True, 0.1, 1e-05, True)
    relu_ = torch.ops.aten.relu_.default(batch_norm)
    max_pool2d = torch.ops.aten.max_pool2d.default(relu_, [3, 3], [2, 2], [1, 1])
    conv2d_1 = torch.ops.aten.conv2d.default(max_pool2d, p_getattr_l__self___layer1___0___conv1_weight)
    add__1 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___0___bn1_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(conv2d_1, p_getattr_l__self___layer1___0___bn1_weight, p_getattr_l__self___layer1___0___bn1_bias, b_getattr_l__self___layer1___0___bn1_running_mean, b_getattr_l__self___layer1___0___bn1_running_var, True, 0.1, 1e-05, True)
    relu__1 = torch.ops.aten.relu_.default(batch_norm_1)
    conv2d_2 = torch.ops.aten.conv2d.default(relu__1, p_getattr_l__self___layer1___0___conv2_weight, None, [1, 1], [1, 1])
    add__2 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___0___bn2_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(conv2d_2, p_getattr_l__self___layer1___0___bn2_weight, p_getattr_l__self___layer1___0___bn2_bias, b_getattr_l__self___layer1___0___bn2_running_mean, b_getattr_l__self___layer1___0___bn2_running_var, True, 0.1, 1e-05, True)
    relu__2 = torch.ops.aten.relu_.default(batch_norm_2)
    conv2d_3 = torch.ops.aten.conv2d.default(relu__2, p_getattr_l__self___layer1___0___conv3_weight)
    add__3 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___0___bn3_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(conv2d_3, p_getattr_l__self___layer1___0___bn3_weight, p_getattr_l__self___layer1___0___bn3_bias, b_getattr_l__self___layer1___0___bn3_running_mean, b_getattr_l__self___layer1___0___bn3_running_var, True, 0.1, 1e-05, True)
    conv2d_4 = torch.ops.aten.conv2d.default(max_pool2d, p_getattr_l__self___layer1___0___downsample_0_weight)
    add__4 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___0___downsample_1_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(conv2d_4, p_getattr_l__self___layer1___0___downsample_1_weight, p_getattr_l__self___layer1___0___downsample_1_bias, b_getattr_l__self___layer1___0___downsample_1_running_mean, b_getattr_l__self___layer1___0___downsample_1_running_var, True, 0.1, 1e-05, True)
    add__5 = torch.ops.aten.add_.Tensor(batch_norm_3, batch_norm_4)
    relu__3 = torch.ops.aten.relu_.default(add__5)
    conv2d_5 = torch.ops.aten.conv2d.default(relu__3, p_getattr_l__self___layer1___1___conv1_weight)
    add__6 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___1___bn1_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(conv2d_5, p_getattr_l__self___layer1___1___bn1_weight, p_getattr_l__self___layer1___1___bn1_bias, b_getattr_l__self___layer1___1___bn1_running_mean, b_getattr_l__self___layer1___1___bn1_running_var, True, 0.1, 1e-05, True)
    relu__4 = torch.ops.aten.relu_.default(batch_norm_5)
    conv2d_6 = torch.ops.aten.conv2d.default(relu__4, p_getattr_l__self___layer1___1___conv2_weight, None, [1, 1], [1, 1])
    add__7 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___1___bn2_num_batches_tracked, 1)
    batch_norm_6 = torch.ops.aten.batch_norm.default(conv2d_6, p_getattr_l__self___layer1___1___bn2_weight, p_getattr_l__self___layer1___1___bn2_bias, b_getattr_l__self___layer1___1___bn2_running_mean, b_getattr_l__self___layer1___1___bn2_running_var, True, 0.1, 1e-05, True)
    relu__5 = torch.ops.aten.relu_.default(batch_norm_6)
    conv2d_7 = torch.ops.aten.conv2d.default(relu__5, p_getattr_l__self___layer1___1___conv3_weight)
    add__8 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___1___bn3_num_batches_tracked, 1)
    batch_norm_7 = torch.ops.aten.batch_norm.default(conv2d_7, p_getattr_l__self___layer1___1___bn3_weight, p_getattr_l__self___layer1___1___bn3_bias, b_getattr_l__self___layer1___1___bn3_running_mean, b_getattr_l__self___layer1___1___bn3_running_var, True, 0.1, 1e-05, True)
    add__9 = torch.ops.aten.add_.Tensor(batch_norm_7, relu__3)
    relu__6 = torch.ops.aten.relu_.default(add__9)
    conv2d_8 = torch.ops.aten.conv2d.default(relu__6, p_getattr_l__self___layer1___2___conv1_weight)
    add__10 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___2___bn1_num_batches_tracked, 1)
    batch_norm_8 = torch.ops.aten.batch_norm.default(conv2d_8, p_getattr_l__self___layer1___2___bn1_weight, p_getattr_l__self___layer1___2___bn1_bias, b_getattr_l__self___layer1___2___bn1_running_mean, b_getattr_l__self___layer1___2___bn1_running_var, True, 0.1, 1e-05, True)
    relu__7 = torch.ops.aten.relu_.default(batch_norm_8)
    conv2d_9 = torch.ops.aten.conv2d.default(relu__7, p_getattr_l__self___layer1___2___conv2_weight, None, [1, 1], [1, 1])
    add__11 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___2___bn2_num_batches_tracked, 1)
    batch_norm_9 = torch.ops.aten.batch_norm.default(conv2d_9, p_getattr_l__self___layer1___2___bn2_weight, p_getattr_l__self___layer1___2___bn2_bias, b_getattr_l__self___layer1___2___bn2_running_mean, b_getattr_l__self___layer1___2___bn2_running_var, True, 0.1, 1e-05, True)
    relu__8 = torch.ops.aten.relu_.default(batch_norm_9)
    conv2d_10 = torch.ops.aten.conv2d.default(relu__8, p_getattr_l__self___layer1___2___conv3_weight)
    add__12 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer1___2___bn3_num_batches_tracked, 1)
    batch_norm_10 = torch.ops.aten.batch_norm.default(conv2d_10, p_getattr_l__self___layer1___2___bn3_weight, p_getattr_l__self___layer1___2___bn3_bias, b_getattr_l__self___layer1___2___bn3_running_mean, b_getattr_l__self___layer1___2___bn3_running_var, True, 0.1, 1e-05, True)
    add__13 = torch.ops.aten.add_.Tensor(batch_norm_10, relu__6)
    relu__9 = torch.ops.aten.relu_.default(add__13)
    conv2d_11 = torch.ops.aten.conv2d.default(relu__9, p_getattr_l__self___layer2___0___conv1_weight)
    add__14 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___0___bn1_num_batches_tracked, 1)
    batch_norm_11 = torch.ops.aten.batch_norm.default(conv2d_11, p_getattr_l__self___layer2___0___bn1_weight, p_getattr_l__self___layer2___0___bn1_bias, b_getattr_l__self___layer2___0___bn1_running_mean, b_getattr_l__self___layer2___0___bn1_running_var, True, 0.1, 1e-05, True)
    relu__10 = torch.ops.aten.relu_.default(batch_norm_11)
    conv2d_12 = torch.ops.aten.conv2d.default(relu__10, p_getattr_l__self___layer2___0___conv2_weight, None, [2, 2], [1, 1])
    add__15 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___0___bn2_num_batches_tracked, 1)
    batch_norm_12 = torch.ops.aten.batch_norm.default(conv2d_12, p_getattr_l__self___layer2___0___bn2_weight, p_getattr_l__self___layer2___0___bn2_bias, b_getattr_l__self___layer2___0___bn2_running_mean, b_getattr_l__self___layer2___0___bn2_running_var, True, 0.1, 1e-05, True)
    relu__11 = torch.ops.aten.relu_.default(batch_norm_12)
    conv2d_13 = torch.ops.aten.conv2d.default(relu__11, p_getattr_l__self___layer2___0___conv3_weight)
    add__16 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___0___bn3_num_batches_tracked, 1)
    batch_norm_13 = torch.ops.aten.batch_norm.default(conv2d_13, p_getattr_l__self___layer2___0___bn3_weight, p_getattr_l__self___layer2___0___bn3_bias, b_getattr_l__self___layer2___0___bn3_running_mean, b_getattr_l__self___layer2___0___bn3_running_var, True, 0.1, 1e-05, True)
    conv2d_14 = torch.ops.aten.conv2d.default(relu__9, p_getattr_l__self___layer2___0___downsample_0_weight, None, [2, 2])
    add__17 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___0___downsample_1_num_batches_tracked, 1)
    batch_norm_14 = torch.ops.aten.batch_norm.default(conv2d_14, p_getattr_l__self___layer2___0___downsample_1_weight, p_getattr_l__self___layer2___0___downsample_1_bias, b_getattr_l__self___layer2___0___downsample_1_running_mean, b_getattr_l__self___layer2___0___downsample_1_running_var, True, 0.1, 1e-05, True)
    add__18 = torch.ops.aten.add_.Tensor(batch_norm_13, batch_norm_14)
    relu__12 = torch.ops.aten.relu_.default(add__18)
    conv2d_15 = torch.ops.aten.conv2d.default(relu__12, p_getattr_l__self___layer2___1___conv1_weight)
    add__19 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___1___bn1_num_batches_tracked, 1)
    batch_norm_15 = torch.ops.aten.batch_norm.default(conv2d_15, p_getattr_l__self___layer2___1___bn1_weight, p_getattr_l__self___layer2___1___bn1_bias, b_getattr_l__self___layer2___1___bn1_running_mean, b_getattr_l__self___layer2___1___bn1_running_var, True, 0.1, 1e-05, True)
    relu__13 = torch.ops.aten.relu_.default(batch_norm_15)
    conv2d_16 = torch.ops.aten.conv2d.default(relu__13, p_getattr_l__self___layer2___1___conv2_weight, None, [1, 1], [1, 1])
    add__20 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___1___bn2_num_batches_tracked, 1)
    batch_norm_16 = torch.ops.aten.batch_norm.default(conv2d_16, p_getattr_l__self___layer2___1___bn2_weight, p_getattr_l__self___layer2___1___bn2_bias, b_getattr_l__self___layer2___1___bn2_running_mean, b_getattr_l__self___layer2___1___bn2_running_var, True, 0.1, 1e-05, True)
    relu__14 = torch.ops.aten.relu_.default(batch_norm_16)
    conv2d_17 = torch.ops.aten.conv2d.default(relu__14, p_getattr_l__self___layer2___1___conv3_weight)
    add__21 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___1___bn3_num_batches_tracked, 1)
    batch_norm_17 = torch.ops.aten.batch_norm.default(conv2d_17, p_getattr_l__self___layer2___1___bn3_weight, p_getattr_l__self___layer2___1___bn3_bias, b_getattr_l__self___layer2___1___bn3_running_mean, b_getattr_l__self___layer2___1___bn3_running_var, True, 0.1, 1e-05, True)
    add__22 = torch.ops.aten.add_.Tensor(batch_norm_17, relu__12)
    relu__15 = torch.ops.aten.relu_.default(add__22)
    conv2d_18 = torch.ops.aten.conv2d.default(relu__15, p_getattr_l__self___layer2___2___conv1_weight)
    add__23 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___2___bn1_num_batches_tracked, 1)
    batch_norm_18 = torch.ops.aten.batch_norm.default(conv2d_18, p_getattr_l__self___layer2___2___bn1_weight, p_getattr_l__self___layer2___2___bn1_bias, b_getattr_l__self___layer2___2___bn1_running_mean, b_getattr_l__self___layer2___2___bn1_running_var, True, 0.1, 1e-05, True)
    relu__16 = torch.ops.aten.relu_.default(batch_norm_18)
    conv2d_19 = torch.ops.aten.conv2d.default(relu__16, p_getattr_l__self___layer2___2___conv2_weight, None, [1, 1], [1, 1])
    add__24 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___2___bn2_num_batches_tracked, 1)
    batch_norm_19 = torch.ops.aten.batch_norm.default(conv2d_19, p_getattr_l__self___layer2___2___bn2_weight, p_getattr_l__self___layer2___2___bn2_bias, b_getattr_l__self___layer2___2___bn2_running_mean, b_getattr_l__self___layer2___2___bn2_running_var, True, 0.1, 1e-05, True)
    relu__17 = torch.ops.aten.relu_.default(batch_norm_19)
    conv2d_20 = torch.ops.aten.conv2d.default(relu__17, p_getattr_l__self___layer2___2___conv3_weight)
    add__25 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___2___bn3_num_batches_tracked, 1)
    batch_norm_20 = torch.ops.aten.batch_norm.default(conv2d_20, p_getattr_l__self___layer2___2___bn3_weight, p_getattr_l__self___layer2___2___bn3_bias, b_getattr_l__self___layer2___2___bn3_running_mean, b_getattr_l__self___layer2___2___bn3_running_var, True, 0.1, 1e-05, True)
    add__26 = torch.ops.aten.add_.Tensor(batch_norm_20, relu__15)
    relu__18 = torch.ops.aten.relu_.default(add__26)
    conv2d_21 = torch.ops.aten.conv2d.default(relu__18, p_getattr_l__self___layer2___3___conv1_weight)
    add__27 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___3___bn1_num_batches_tracked, 1)
    batch_norm_21 = torch.ops.aten.batch_norm.default(conv2d_21, p_getattr_l__self___layer2___3___bn1_weight, p_getattr_l__self___layer2___3___bn1_bias, b_getattr_l__self___layer2___3___bn1_running_mean, b_getattr_l__self___layer2___3___bn1_running_var, True, 0.1, 1e-05, True)
    relu__19 = torch.ops.aten.relu_.default(batch_norm_21)
    conv2d_22 = torch.ops.aten.conv2d.default(relu__19, p_getattr_l__self___layer2___3___conv2_weight, None, [1, 1], [1, 1])
    add__28 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___3___bn2_num_batches_tracked, 1)
    batch_norm_22 = torch.ops.aten.batch_norm.default(conv2d_22, p_getattr_l__self___layer2___3___bn2_weight, p_getattr_l__self___layer2___3___bn2_bias, b_getattr_l__self___layer2___3___bn2_running_mean, b_getattr_l__self___layer2___3___bn2_running_var, True, 0.1, 1e-05, True)
    relu__20 = torch.ops.aten.relu_.default(batch_norm_22)
    conv2d_23 = torch.ops.aten.conv2d.default(relu__20, p_getattr_l__self___layer2___3___conv3_weight)
    add__29 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer2___3___bn3_num_batches_tracked, 1)
    batch_norm_23 = torch.ops.aten.batch_norm.default(conv2d_23, p_getattr_l__self___layer2___3___bn3_weight, p_getattr_l__self___layer2___3___bn3_bias, b_getattr_l__self___layer2___3___bn3_running_mean, b_getattr_l__self___layer2___3___bn3_running_var, True, 0.1, 1e-05, True)
    add__30 = torch.ops.aten.add_.Tensor(batch_norm_23, relu__18)
    relu__21 = torch.ops.aten.relu_.default(add__30)
    conv2d_24 = torch.ops.aten.conv2d.default(relu__21, p_getattr_l__self___layer3___0___conv1_weight)
    add__31 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___0___bn1_num_batches_tracked, 1)
    batch_norm_24 = torch.ops.aten.batch_norm.default(conv2d_24, p_getattr_l__self___layer3___0___bn1_weight, p_getattr_l__self___layer3___0___bn1_bias, b_getattr_l__self___layer3___0___bn1_running_mean, b_getattr_l__self___layer3___0___bn1_running_var, True, 0.1, 1e-05, True)
    relu__22 = torch.ops.aten.relu_.default(batch_norm_24)
    conv2d_25 = torch.ops.aten.conv2d.default(relu__22, p_getattr_l__self___layer3___0___conv2_weight, None, [2, 2], [1, 1])
    add__32 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___0___bn2_num_batches_tracked, 1)
    batch_norm_25 = torch.ops.aten.batch_norm.default(conv2d_25, p_getattr_l__self___layer3___0___bn2_weight, p_getattr_l__self___layer3___0___bn2_bias, b_getattr_l__self___layer3___0___bn2_running_mean, b_getattr_l__self___layer3___0___bn2_running_var, True, 0.1, 1e-05, True)
    relu__23 = torch.ops.aten.relu_.default(batch_norm_25)
    conv2d_26 = torch.ops.aten.conv2d.default(relu__23, p_getattr_l__self___layer3___0___conv3_weight)
    add__33 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___0___bn3_num_batches_tracked, 1)
    batch_norm_26 = torch.ops.aten.batch_norm.default(conv2d_26, p_getattr_l__self___layer3___0___bn3_weight, p_getattr_l__self___layer3___0___bn3_bias, b_getattr_l__self___layer3___0___bn3_running_mean, b_getattr_l__self___layer3___0___bn3_running_var, True, 0.1, 1e-05, True)
    conv2d_27 = torch.ops.aten.conv2d.default(relu__21, p_getattr_l__self___layer3___0___downsample_0_weight, None, [2, 2])
    add__34 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___0___downsample_1_num_batches_tracked, 1)
    batch_norm_27 = torch.ops.aten.batch_norm.default(conv2d_27, p_getattr_l__self___layer3___0___downsample_1_weight, p_getattr_l__self___layer3___0___downsample_1_bias, b_getattr_l__self___layer3___0___downsample_1_running_mean, b_getattr_l__self___layer3___0___downsample_1_running_var, True, 0.1, 1e-05, True)
    add__35 = torch.ops.aten.add_.Tensor(batch_norm_26, batch_norm_27)
    relu__24 = torch.ops.aten.relu_.default(add__35)
    conv2d_28 = torch.ops.aten.conv2d.default(relu__24, p_getattr_l__self___layer3___1___conv1_weight)
    add__36 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___1___bn1_num_batches_tracked, 1)
    batch_norm_28 = torch.ops.aten.batch_norm.default(conv2d_28, p_getattr_l__self___layer3___1___bn1_weight, p_getattr_l__self___layer3___1___bn1_bias, b_getattr_l__self___layer3___1___bn1_running_mean, b_getattr_l__self___layer3___1___bn1_running_var, True, 0.1, 1e-05, True)
    relu__25 = torch.ops.aten.relu_.default(batch_norm_28)
    conv2d_29 = torch.ops.aten.conv2d.default(relu__25, p_getattr_l__self___layer3___1___conv2_weight, None, [1, 1], [1, 1])
    add__37 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___1___bn2_num_batches_tracked, 1)
    batch_norm_29 = torch.ops.aten.batch_norm.default(conv2d_29, p_getattr_l__self___layer3___1___bn2_weight, p_getattr_l__self___layer3___1___bn2_bias, b_getattr_l__self___layer3___1___bn2_running_mean, b_getattr_l__self___layer3___1___bn2_running_var, True, 0.1, 1e-05, True)
    relu__26 = torch.ops.aten.relu_.default(batch_norm_29)
    conv2d_30 = torch.ops.aten.conv2d.default(relu__26, p_getattr_l__self___layer3___1___conv3_weight)
    add__38 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___1___bn3_num_batches_tracked, 1)
    batch_norm_30 = torch.ops.aten.batch_norm.default(conv2d_30, p_getattr_l__self___layer3___1___bn3_weight, p_getattr_l__self___layer3___1___bn3_bias, b_getattr_l__self___layer3___1___bn3_running_mean, b_getattr_l__self___layer3___1___bn3_running_var, True, 0.1, 1e-05, True)
    add__39 = torch.ops.aten.add_.Tensor(batch_norm_30, relu__24)
    relu__27 = torch.ops.aten.relu_.default(add__39)
    conv2d_31 = torch.ops.aten.conv2d.default(relu__27, p_getattr_l__self___layer3___2___conv1_weight)
    add__40 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___2___bn1_num_batches_tracked, 1)
    batch_norm_31 = torch.ops.aten.batch_norm.default(conv2d_31, p_getattr_l__self___layer3___2___bn1_weight, p_getattr_l__self___layer3___2___bn1_bias, b_getattr_l__self___layer3___2___bn1_running_mean, b_getattr_l__self___layer3___2___bn1_running_var, True, 0.1, 1e-05, True)
    relu__28 = torch.ops.aten.relu_.default(batch_norm_31)
    conv2d_32 = torch.ops.aten.conv2d.default(relu__28, p_getattr_l__self___layer3___2___conv2_weight, None, [1, 1], [1, 1])
    add__41 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___2___bn2_num_batches_tracked, 1)
    batch_norm_32 = torch.ops.aten.batch_norm.default(conv2d_32, p_getattr_l__self___layer3___2___bn2_weight, p_getattr_l__self___layer3___2___bn2_bias, b_getattr_l__self___layer3___2___bn2_running_mean, b_getattr_l__self___layer3___2___bn2_running_var, True, 0.1, 1e-05, True)
    relu__29 = torch.ops.aten.relu_.default(batch_norm_32)
    conv2d_33 = torch.ops.aten.conv2d.default(relu__29, p_getattr_l__self___layer3___2___conv3_weight)
    add__42 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___2___bn3_num_batches_tracked, 1)
    batch_norm_33 = torch.ops.aten.batch_norm.default(conv2d_33, p_getattr_l__self___layer3___2___bn3_weight, p_getattr_l__self___layer3___2___bn3_bias, b_getattr_l__self___layer3___2___bn3_running_mean, b_getattr_l__self___layer3___2___bn3_running_var, True, 0.1, 1e-05, True)
    add__43 = torch.ops.aten.add_.Tensor(batch_norm_33, relu__27)
    relu__30 = torch.ops.aten.relu_.default(add__43)
    conv2d_34 = torch.ops.aten.conv2d.default(relu__30, p_getattr_l__self___layer3___3___conv1_weight)
    add__44 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___3___bn1_num_batches_tracked, 1)
    batch_norm_34 = torch.ops.aten.batch_norm.default(conv2d_34, p_getattr_l__self___layer3___3___bn1_weight, p_getattr_l__self___layer3___3___bn1_bias, b_getattr_l__self___layer3___3___bn1_running_mean, b_getattr_l__self___layer3___3___bn1_running_var, True, 0.1, 1e-05, True)
    relu__31 = torch.ops.aten.relu_.default(batch_norm_34)
    conv2d_35 = torch.ops.aten.conv2d.default(relu__31, p_getattr_l__self___layer3___3___conv2_weight, None, [1, 1], [1, 1])
    add__45 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___3___bn2_num_batches_tracked, 1)
    batch_norm_35 = torch.ops.aten.batch_norm.default(conv2d_35, p_getattr_l__self___layer3___3___bn2_weight, p_getattr_l__self___layer3___3___bn2_bias, b_getattr_l__self___layer3___3___bn2_running_mean, b_getattr_l__self___layer3___3___bn2_running_var, True, 0.1, 1e-05, True)
    relu__32 = torch.ops.aten.relu_.default(batch_norm_35)
    conv2d_36 = torch.ops.aten.conv2d.default(relu__32, p_getattr_l__self___layer3___3___conv3_weight)
    add__46 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___3___bn3_num_batches_tracked, 1)
    batch_norm_36 = torch.ops.aten.batch_norm.default(conv2d_36, p_getattr_l__self___layer3___3___bn3_weight, p_getattr_l__self___layer3___3___bn3_bias, b_getattr_l__self___layer3___3___bn3_running_mean, b_getattr_l__self___layer3___3___bn3_running_var, True, 0.1, 1e-05, True)
    add__47 = torch.ops.aten.add_.Tensor(batch_norm_36, relu__30)
    relu__33 = torch.ops.aten.relu_.default(add__47)
    conv2d_37 = torch.ops.aten.conv2d.default(relu__33, p_getattr_l__self___layer3___4___conv1_weight)
    add__48 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___4___bn1_num_batches_tracked, 1)
    batch_norm_37 = torch.ops.aten.batch_norm.default(conv2d_37, p_getattr_l__self___layer3___4___bn1_weight, p_getattr_l__self___layer3___4___bn1_bias, b_getattr_l__self___layer3___4___bn1_running_mean, b_getattr_l__self___layer3___4___bn1_running_var, True, 0.1, 1e-05, True)
    relu__34 = torch.ops.aten.relu_.default(batch_norm_37)
    conv2d_38 = torch.ops.aten.conv2d.default(relu__34, p_getattr_l__self___layer3___4___conv2_weight, None, [1, 1], [1, 1])
    add__49 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___4___bn2_num_batches_tracked, 1)
    batch_norm_38 = torch.ops.aten.batch_norm.default(conv2d_38, p_getattr_l__self___layer3___4___bn2_weight, p_getattr_l__self___layer3___4___bn2_bias, b_getattr_l__self___layer3___4___bn2_running_mean, b_getattr_l__self___layer3___4___bn2_running_var, True, 0.1, 1e-05, True)
    relu__35 = torch.ops.aten.relu_.default(batch_norm_38)
    conv2d_39 = torch.ops.aten.conv2d.default(relu__35, p_getattr_l__self___layer3___4___conv3_weight)
    add__50 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___4___bn3_num_batches_tracked, 1)
    batch_norm_39 = torch.ops.aten.batch_norm.default(conv2d_39, p_getattr_l__self___layer3___4___bn3_weight, p_getattr_l__self___layer3___4___bn3_bias, b_getattr_l__self___layer3___4___bn3_running_mean, b_getattr_l__self___layer3___4___bn3_running_var, True, 0.1, 1e-05, True)
    add__51 = torch.ops.aten.add_.Tensor(batch_norm_39, relu__33)
    relu__36 = torch.ops.aten.relu_.default(add__51)
    conv2d_40 = torch.ops.aten.conv2d.default(relu__36, p_getattr_l__self___layer3___5___conv1_weight)
    add__52 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___5___bn1_num_batches_tracked, 1)
    batch_norm_40 = torch.ops.aten.batch_norm.default(conv2d_40, p_getattr_l__self___layer3___5___bn1_weight, p_getattr_l__self___layer3___5___bn1_bias, b_getattr_l__self___layer3___5___bn1_running_mean, b_getattr_l__self___layer3___5___bn1_running_var, True, 0.1, 1e-05, True)
    relu__37 = torch.ops.aten.relu_.default(batch_norm_40)
    conv2d_41 = torch.ops.aten.conv2d.default(relu__37, p_getattr_l__self___layer3___5___conv2_weight, None, [1, 1], [1, 1])
    add__53 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___5___bn2_num_batches_tracked, 1)
    batch_norm_41 = torch.ops.aten.batch_norm.default(conv2d_41, p_getattr_l__self___layer3___5___bn2_weight, p_getattr_l__self___layer3___5___bn2_bias, b_getattr_l__self___layer3___5___bn2_running_mean, b_getattr_l__self___layer3___5___bn2_running_var, True, 0.1, 1e-05, True)
    relu__38 = torch.ops.aten.relu_.default(batch_norm_41)
    conv2d_42 = torch.ops.aten.conv2d.default(relu__38, p_getattr_l__self___layer3___5___conv3_weight)
    add__54 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___5___bn3_num_batches_tracked, 1)
    batch_norm_42 = torch.ops.aten.batch_norm.default(conv2d_42, p_getattr_l__self___layer3___5___bn3_weight, p_getattr_l__self___layer3___5___bn3_bias, b_getattr_l__self___layer3___5___bn3_running_mean, b_getattr_l__self___layer3___5___bn3_running_var, True, 0.1, 1e-05, True)
    add__55 = torch.ops.aten.add_.Tensor(batch_norm_42, relu__36)
    relu__39 = torch.ops.aten.relu_.default(add__55)
    conv2d_43 = torch.ops.aten.conv2d.default(relu__39, p_getattr_l__self___layer3___6___conv1_weight)
    add__56 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___6___bn1_num_batches_tracked, 1)
    batch_norm_43 = torch.ops.aten.batch_norm.default(conv2d_43, p_getattr_l__self___layer3___6___bn1_weight, p_getattr_l__self___layer3___6___bn1_bias, b_getattr_l__self___layer3___6___bn1_running_mean, b_getattr_l__self___layer3___6___bn1_running_var, True, 0.1, 1e-05, True)
    relu__40 = torch.ops.aten.relu_.default(batch_norm_43)
    conv2d_44 = torch.ops.aten.conv2d.default(relu__40, p_getattr_l__self___layer3___6___conv2_weight, None, [1, 1], [1, 1])
    add__57 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___6___bn2_num_batches_tracked, 1)
    batch_norm_44 = torch.ops.aten.batch_norm.default(conv2d_44, p_getattr_l__self___layer3___6___bn2_weight, p_getattr_l__self___layer3___6___bn2_bias, b_getattr_l__self___layer3___6___bn2_running_mean, b_getattr_l__self___layer3___6___bn2_running_var, True, 0.1, 1e-05, True)
    relu__41 = torch.ops.aten.relu_.default(batch_norm_44)
    conv2d_45 = torch.ops.aten.conv2d.default(relu__41, p_getattr_l__self___layer3___6___conv3_weight)
    add__58 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___6___bn3_num_batches_tracked, 1)
    batch_norm_45 = torch.ops.aten.batch_norm.default(conv2d_45, p_getattr_l__self___layer3___6___bn3_weight, p_getattr_l__self___layer3___6___bn3_bias, b_getattr_l__self___layer3___6___bn3_running_mean, b_getattr_l__self___layer3___6___bn3_running_var, True, 0.1, 1e-05, True)
    add__59 = torch.ops.aten.add_.Tensor(batch_norm_45, relu__39)
    relu__42 = torch.ops.aten.relu_.default(add__59)
    conv2d_46 = torch.ops.aten.conv2d.default(relu__42, p_getattr_l__self___layer3___7___conv1_weight)
    add__60 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___7___bn1_num_batches_tracked, 1)
    batch_norm_46 = torch.ops.aten.batch_norm.default(conv2d_46, p_getattr_l__self___layer3___7___bn1_weight, p_getattr_l__self___layer3___7___bn1_bias, b_getattr_l__self___layer3___7___bn1_running_mean, b_getattr_l__self___layer3___7___bn1_running_var, True, 0.1, 1e-05, True)
    relu__43 = torch.ops.aten.relu_.default(batch_norm_46)
    conv2d_47 = torch.ops.aten.conv2d.default(relu__43, p_getattr_l__self___layer3___7___conv2_weight, None, [1, 1], [1, 1])
    add__61 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___7___bn2_num_batches_tracked, 1)
    batch_norm_47 = torch.ops.aten.batch_norm.default(conv2d_47, p_getattr_l__self___layer3___7___bn2_weight, p_getattr_l__self___layer3___7___bn2_bias, b_getattr_l__self___layer3___7___bn2_running_mean, b_getattr_l__self___layer3___7___bn2_running_var, True, 0.1, 1e-05, True)
    relu__44 = torch.ops.aten.relu_.default(batch_norm_47)
    conv2d_48 = torch.ops.aten.conv2d.default(relu__44, p_getattr_l__self___layer3___7___conv3_weight)
    add__62 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___7___bn3_num_batches_tracked, 1)
    batch_norm_48 = torch.ops.aten.batch_norm.default(conv2d_48, p_getattr_l__self___layer3___7___bn3_weight, p_getattr_l__self___layer3___7___bn3_bias, b_getattr_l__self___layer3___7___bn3_running_mean, b_getattr_l__self___layer3___7___bn3_running_var, True, 0.1, 1e-05, True)
    add__63 = torch.ops.aten.add_.Tensor(batch_norm_48, relu__42)
    relu__45 = torch.ops.aten.relu_.default(add__63)
    conv2d_49 = torch.ops.aten.conv2d.default(relu__45, p_getattr_l__self___layer3___8___conv1_weight)
    add__64 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___8___bn1_num_batches_tracked, 1)
    batch_norm_49 = torch.ops.aten.batch_norm.default(conv2d_49, p_getattr_l__self___layer3___8___bn1_weight, p_getattr_l__self___layer3___8___bn1_bias, b_getattr_l__self___layer3___8___bn1_running_mean, b_getattr_l__self___layer3___8___bn1_running_var, True, 0.1, 1e-05, True)
    relu__46 = torch.ops.aten.relu_.default(batch_norm_49)
    conv2d_50 = torch.ops.aten.conv2d.default(relu__46, p_getattr_l__self___layer3___8___conv2_weight, None, [1, 1], [1, 1])
    add__65 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___8___bn2_num_batches_tracked, 1)
    batch_norm_50 = torch.ops.aten.batch_norm.default(conv2d_50, p_getattr_l__self___layer3___8___bn2_weight, p_getattr_l__self___layer3___8___bn2_bias, b_getattr_l__self___layer3___8___bn2_running_mean, b_getattr_l__self___layer3___8___bn2_running_var, True, 0.1, 1e-05, True)
    relu__47 = torch.ops.aten.relu_.default(batch_norm_50)
    conv2d_51 = torch.ops.aten.conv2d.default(relu__47, p_getattr_l__self___layer3___8___conv3_weight)
    add__66 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___8___bn3_num_batches_tracked, 1)
    batch_norm_51 = torch.ops.aten.batch_norm.default(conv2d_51, p_getattr_l__self___layer3___8___bn3_weight, p_getattr_l__self___layer3___8___bn3_bias, b_getattr_l__self___layer3___8___bn3_running_mean, b_getattr_l__self___layer3___8___bn3_running_var, True, 0.1, 1e-05, True)
    add__67 = torch.ops.aten.add_.Tensor(batch_norm_51, relu__45)
    relu__48 = torch.ops.aten.relu_.default(add__67)
    conv2d_52 = torch.ops.aten.conv2d.default(relu__48, p_getattr_l__self___layer3___9___conv1_weight)
    add__68 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___9___bn1_num_batches_tracked, 1)
    batch_norm_52 = torch.ops.aten.batch_norm.default(conv2d_52, p_getattr_l__self___layer3___9___bn1_weight, p_getattr_l__self___layer3___9___bn1_bias, b_getattr_l__self___layer3___9___bn1_running_mean, b_getattr_l__self___layer3___9___bn1_running_var, True, 0.1, 1e-05, True)
    relu__49 = torch.ops.aten.relu_.default(batch_norm_52)
    conv2d_53 = torch.ops.aten.conv2d.default(relu__49, p_getattr_l__self___layer3___9___conv2_weight, None, [1, 1], [1, 1])
    add__69 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___9___bn2_num_batches_tracked, 1)
    batch_norm_53 = torch.ops.aten.batch_norm.default(conv2d_53, p_getattr_l__self___layer3___9___bn2_weight, p_getattr_l__self___layer3___9___bn2_bias, b_getattr_l__self___layer3___9___bn2_running_mean, b_getattr_l__self___layer3___9___bn2_running_var, True, 0.1, 1e-05, True)
    relu__50 = torch.ops.aten.relu_.default(batch_norm_53)
    conv2d_54 = torch.ops.aten.conv2d.default(relu__50, p_getattr_l__self___layer3___9___conv3_weight)
    add__70 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___9___bn3_num_batches_tracked, 1)
    batch_norm_54 = torch.ops.aten.batch_norm.default(conv2d_54, p_getattr_l__self___layer3___9___bn3_weight, p_getattr_l__self___layer3___9___bn3_bias, b_getattr_l__self___layer3___9___bn3_running_mean, b_getattr_l__self___layer3___9___bn3_running_var, True, 0.1, 1e-05, True)
    add__71 = torch.ops.aten.add_.Tensor(batch_norm_54, relu__48)
    relu__51 = torch.ops.aten.relu_.default(add__71)
    conv2d_55 = torch.ops.aten.conv2d.default(relu__51, p_getattr_l__self___layer3___10___conv1_weight)
    add__72 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___10___bn1_num_batches_tracked, 1)
    batch_norm_55 = torch.ops.aten.batch_norm.default(conv2d_55, p_getattr_l__self___layer3___10___bn1_weight, p_getattr_l__self___layer3___10___bn1_bias, b_getattr_l__self___layer3___10___bn1_running_mean, b_getattr_l__self___layer3___10___bn1_running_var, True, 0.1, 1e-05, True)
    relu__52 = torch.ops.aten.relu_.default(batch_norm_55)
    conv2d_56 = torch.ops.aten.conv2d.default(relu__52, p_getattr_l__self___layer3___10___conv2_weight, None, [1, 1], [1, 1])
    add__73 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___10___bn2_num_batches_tracked, 1)
    batch_norm_56 = torch.ops.aten.batch_norm.default(conv2d_56, p_getattr_l__self___layer3___10___bn2_weight, p_getattr_l__self___layer3___10___bn2_bias, b_getattr_l__self___layer3___10___bn2_running_mean, b_getattr_l__self___layer3___10___bn2_running_var, True, 0.1, 1e-05, True)
    relu__53 = torch.ops.aten.relu_.default(batch_norm_56)
    conv2d_57 = torch.ops.aten.conv2d.default(relu__53, p_getattr_l__self___layer3___10___conv3_weight)
    add__74 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___10___bn3_num_batches_tracked, 1)
    batch_norm_57 = torch.ops.aten.batch_norm.default(conv2d_57, p_getattr_l__self___layer3___10___bn3_weight, p_getattr_l__self___layer3___10___bn3_bias, b_getattr_l__self___layer3___10___bn3_running_mean, b_getattr_l__self___layer3___10___bn3_running_var, True, 0.1, 1e-05, True)
    add__75 = torch.ops.aten.add_.Tensor(batch_norm_57, relu__51)
    relu__54 = torch.ops.aten.relu_.default(add__75)
    conv2d_58 = torch.ops.aten.conv2d.default(relu__54, p_getattr_l__self___layer3___11___conv1_weight)
    add__76 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___11___bn1_num_batches_tracked, 1)
    batch_norm_58 = torch.ops.aten.batch_norm.default(conv2d_58, p_getattr_l__self___layer3___11___bn1_weight, p_getattr_l__self___layer3___11___bn1_bias, b_getattr_l__self___layer3___11___bn1_running_mean, b_getattr_l__self___layer3___11___bn1_running_var, True, 0.1, 1e-05, True)
    relu__55 = torch.ops.aten.relu_.default(batch_norm_58)
    conv2d_59 = torch.ops.aten.conv2d.default(relu__55, p_getattr_l__self___layer3___11___conv2_weight, None, [1, 1], [1, 1])
    add__77 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___11___bn2_num_batches_tracked, 1)
    batch_norm_59 = torch.ops.aten.batch_norm.default(conv2d_59, p_getattr_l__self___layer3___11___bn2_weight, p_getattr_l__self___layer3___11___bn2_bias, b_getattr_l__self___layer3___11___bn2_running_mean, b_getattr_l__self___layer3___11___bn2_running_var, True, 0.1, 1e-05, True)
    relu__56 = torch.ops.aten.relu_.default(batch_norm_59)
    conv2d_60 = torch.ops.aten.conv2d.default(relu__56, p_getattr_l__self___layer3___11___conv3_weight)
    add__78 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___11___bn3_num_batches_tracked, 1)
    batch_norm_60 = torch.ops.aten.batch_norm.default(conv2d_60, p_getattr_l__self___layer3___11___bn3_weight, p_getattr_l__self___layer3___11___bn3_bias, b_getattr_l__self___layer3___11___bn3_running_mean, b_getattr_l__self___layer3___11___bn3_running_var, True, 0.1, 1e-05, True)
    add__79 = torch.ops.aten.add_.Tensor(batch_norm_60, relu__54)
    relu__57 = torch.ops.aten.relu_.default(add__79)
    conv2d_61 = torch.ops.aten.conv2d.default(relu__57, p_getattr_l__self___layer3___12___conv1_weight)
    add__80 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___12___bn1_num_batches_tracked, 1)
    batch_norm_61 = torch.ops.aten.batch_norm.default(conv2d_61, p_getattr_l__self___layer3___12___bn1_weight, p_getattr_l__self___layer3___12___bn1_bias, b_getattr_l__self___layer3___12___bn1_running_mean, b_getattr_l__self___layer3___12___bn1_running_var, True, 0.1, 1e-05, True)
    relu__58 = torch.ops.aten.relu_.default(batch_norm_61)
    conv2d_62 = torch.ops.aten.conv2d.default(relu__58, p_getattr_l__self___layer3___12___conv2_weight, None, [1, 1], [1, 1])
    add__81 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___12___bn2_num_batches_tracked, 1)
    batch_norm_62 = torch.ops.aten.batch_norm.default(conv2d_62, p_getattr_l__self___layer3___12___bn2_weight, p_getattr_l__self___layer3___12___bn2_bias, b_getattr_l__self___layer3___12___bn2_running_mean, b_getattr_l__self___layer3___12___bn2_running_var, True, 0.1, 1e-05, True)
    relu__59 = torch.ops.aten.relu_.default(batch_norm_62)
    conv2d_63 = torch.ops.aten.conv2d.default(relu__59, p_getattr_l__self___layer3___12___conv3_weight)
    add__82 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___12___bn3_num_batches_tracked, 1)
    batch_norm_63 = torch.ops.aten.batch_norm.default(conv2d_63, p_getattr_l__self___layer3___12___bn3_weight, p_getattr_l__self___layer3___12___bn3_bias, b_getattr_l__self___layer3___12___bn3_running_mean, b_getattr_l__self___layer3___12___bn3_running_var, True, 0.1, 1e-05, True)
    add__83 = torch.ops.aten.add_.Tensor(batch_norm_63, relu__57)
    relu__60 = torch.ops.aten.relu_.default(add__83)
    conv2d_64 = torch.ops.aten.conv2d.default(relu__60, p_getattr_l__self___layer3___13___conv1_weight)
    add__84 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___13___bn1_num_batches_tracked, 1)
    batch_norm_64 = torch.ops.aten.batch_norm.default(conv2d_64, p_getattr_l__self___layer3___13___bn1_weight, p_getattr_l__self___layer3___13___bn1_bias, b_getattr_l__self___layer3___13___bn1_running_mean, b_getattr_l__self___layer3___13___bn1_running_var, True, 0.1, 1e-05, True)
    relu__61 = torch.ops.aten.relu_.default(batch_norm_64)
    conv2d_65 = torch.ops.aten.conv2d.default(relu__61, p_getattr_l__self___layer3___13___conv2_weight, None, [1, 1], [1, 1])
    add__85 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___13___bn2_num_batches_tracked, 1)
    batch_norm_65 = torch.ops.aten.batch_norm.default(conv2d_65, p_getattr_l__self___layer3___13___bn2_weight, p_getattr_l__self___layer3___13___bn2_bias, b_getattr_l__self___layer3___13___bn2_running_mean, b_getattr_l__self___layer3___13___bn2_running_var, True, 0.1, 1e-05, True)
    relu__62 = torch.ops.aten.relu_.default(batch_norm_65)
    conv2d_66 = torch.ops.aten.conv2d.default(relu__62, p_getattr_l__self___layer3___13___conv3_weight)
    add__86 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___13___bn3_num_batches_tracked, 1)
    batch_norm_66 = torch.ops.aten.batch_norm.default(conv2d_66, p_getattr_l__self___layer3___13___bn3_weight, p_getattr_l__self___layer3___13___bn3_bias, b_getattr_l__self___layer3___13___bn3_running_mean, b_getattr_l__self___layer3___13___bn3_running_var, True, 0.1, 1e-05, True)
    add__87 = torch.ops.aten.add_.Tensor(batch_norm_66, relu__60)
    relu__63 = torch.ops.aten.relu_.default(add__87)
    conv2d_67 = torch.ops.aten.conv2d.default(relu__63, p_getattr_l__self___layer3___14___conv1_weight)
    add__88 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___14___bn1_num_batches_tracked, 1)
    batch_norm_67 = torch.ops.aten.batch_norm.default(conv2d_67, p_getattr_l__self___layer3___14___bn1_weight, p_getattr_l__self___layer3___14___bn1_bias, b_getattr_l__self___layer3___14___bn1_running_mean, b_getattr_l__self___layer3___14___bn1_running_var, True, 0.1, 1e-05, True)
    relu__64 = torch.ops.aten.relu_.default(batch_norm_67)
    conv2d_68 = torch.ops.aten.conv2d.default(relu__64, p_getattr_l__self___layer3___14___conv2_weight, None, [1, 1], [1, 1])
    add__89 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___14___bn2_num_batches_tracked, 1)
    batch_norm_68 = torch.ops.aten.batch_norm.default(conv2d_68, p_getattr_l__self___layer3___14___bn2_weight, p_getattr_l__self___layer3___14___bn2_bias, b_getattr_l__self___layer3___14___bn2_running_mean, b_getattr_l__self___layer3___14___bn2_running_var, True, 0.1, 1e-05, True)
    relu__65 = torch.ops.aten.relu_.default(batch_norm_68)
    conv2d_69 = torch.ops.aten.conv2d.default(relu__65, p_getattr_l__self___layer3___14___conv3_weight)
    add__90 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___14___bn3_num_batches_tracked, 1)
    batch_norm_69 = torch.ops.aten.batch_norm.default(conv2d_69, p_getattr_l__self___layer3___14___bn3_weight, p_getattr_l__self___layer3___14___bn3_bias, b_getattr_l__self___layer3___14___bn3_running_mean, b_getattr_l__self___layer3___14___bn3_running_var, True, 0.1, 1e-05, True)
    add__91 = torch.ops.aten.add_.Tensor(batch_norm_69, relu__63)
    relu__66 = torch.ops.aten.relu_.default(add__91)
    conv2d_70 = torch.ops.aten.conv2d.default(relu__66, p_getattr_l__self___layer3___15___conv1_weight)
    add__92 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___15___bn1_num_batches_tracked, 1)
    batch_norm_70 = torch.ops.aten.batch_norm.default(conv2d_70, p_getattr_l__self___layer3___15___bn1_weight, p_getattr_l__self___layer3___15___bn1_bias, b_getattr_l__self___layer3___15___bn1_running_mean, b_getattr_l__self___layer3___15___bn1_running_var, True, 0.1, 1e-05, True)
    relu__67 = torch.ops.aten.relu_.default(batch_norm_70)
    conv2d_71 = torch.ops.aten.conv2d.default(relu__67, p_getattr_l__self___layer3___15___conv2_weight, None, [1, 1], [1, 1])
    add__93 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___15___bn2_num_batches_tracked, 1)
    batch_norm_71 = torch.ops.aten.batch_norm.default(conv2d_71, p_getattr_l__self___layer3___15___bn2_weight, p_getattr_l__self___layer3___15___bn2_bias, b_getattr_l__self___layer3___15___bn2_running_mean, b_getattr_l__self___layer3___15___bn2_running_var, True, 0.1, 1e-05, True)
    relu__68 = torch.ops.aten.relu_.default(batch_norm_71)
    conv2d_72 = torch.ops.aten.conv2d.default(relu__68, p_getattr_l__self___layer3___15___conv3_weight)
    add__94 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___15___bn3_num_batches_tracked, 1)
    batch_norm_72 = torch.ops.aten.batch_norm.default(conv2d_72, p_getattr_l__self___layer3___15___bn3_weight, p_getattr_l__self___layer3___15___bn3_bias, b_getattr_l__self___layer3___15___bn3_running_mean, b_getattr_l__self___layer3___15___bn3_running_var, True, 0.1, 1e-05, True)
    add__95 = torch.ops.aten.add_.Tensor(batch_norm_72, relu__66)
    relu__69 = torch.ops.aten.relu_.default(add__95)
    conv2d_73 = torch.ops.aten.conv2d.default(relu__69, p_getattr_l__self___layer3___16___conv1_weight)
    add__96 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___16___bn1_num_batches_tracked, 1)
    batch_norm_73 = torch.ops.aten.batch_norm.default(conv2d_73, p_getattr_l__self___layer3___16___bn1_weight, p_getattr_l__self___layer3___16___bn1_bias, b_getattr_l__self___layer3___16___bn1_running_mean, b_getattr_l__self___layer3___16___bn1_running_var, True, 0.1, 1e-05, True)
    relu__70 = torch.ops.aten.relu_.default(batch_norm_73)
    conv2d_74 = torch.ops.aten.conv2d.default(relu__70, p_getattr_l__self___layer3___16___conv2_weight, None, [1, 1], [1, 1])
    add__97 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___16___bn2_num_batches_tracked, 1)
    batch_norm_74 = torch.ops.aten.batch_norm.default(conv2d_74, p_getattr_l__self___layer3___16___bn2_weight, p_getattr_l__self___layer3___16___bn2_bias, b_getattr_l__self___layer3___16___bn2_running_mean, b_getattr_l__self___layer3___16___bn2_running_var, True, 0.1, 1e-05, True)
    relu__71 = torch.ops.aten.relu_.default(batch_norm_74)
    conv2d_75 = torch.ops.aten.conv2d.default(relu__71, p_getattr_l__self___layer3___16___conv3_weight)
    add__98 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___16___bn3_num_batches_tracked, 1)
    batch_norm_75 = torch.ops.aten.batch_norm.default(conv2d_75, p_getattr_l__self___layer3___16___bn3_weight, p_getattr_l__self___layer3___16___bn3_bias, b_getattr_l__self___layer3___16___bn3_running_mean, b_getattr_l__self___layer3___16___bn3_running_var, True, 0.1, 1e-05, True)
    add__99 = torch.ops.aten.add_.Tensor(batch_norm_75, relu__69)
    relu__72 = torch.ops.aten.relu_.default(add__99)
    conv2d_76 = torch.ops.aten.conv2d.default(relu__72, p_getattr_l__self___layer3___17___conv1_weight)
    add__100 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___17___bn1_num_batches_tracked, 1)
    batch_norm_76 = torch.ops.aten.batch_norm.default(conv2d_76, p_getattr_l__self___layer3___17___bn1_weight, p_getattr_l__self___layer3___17___bn1_bias, b_getattr_l__self___layer3___17___bn1_running_mean, b_getattr_l__self___layer3___17___bn1_running_var, True, 0.1, 1e-05, True)
    relu__73 = torch.ops.aten.relu_.default(batch_norm_76)
    conv2d_77 = torch.ops.aten.conv2d.default(relu__73, p_getattr_l__self___layer3___17___conv2_weight, None, [1, 1], [1, 1])
    add__101 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___17___bn2_num_batches_tracked, 1)
    batch_norm_77 = torch.ops.aten.batch_norm.default(conv2d_77, p_getattr_l__self___layer3___17___bn2_weight, p_getattr_l__self___layer3___17___bn2_bias, b_getattr_l__self___layer3___17___bn2_running_mean, b_getattr_l__self___layer3___17___bn2_running_var, True, 0.1, 1e-05, True)
    relu__74 = torch.ops.aten.relu_.default(batch_norm_77)
    conv2d_78 = torch.ops.aten.conv2d.default(relu__74, p_getattr_l__self___layer3___17___conv3_weight)
    add__102 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___17___bn3_num_batches_tracked, 1)
    batch_norm_78 = torch.ops.aten.batch_norm.default(conv2d_78, p_getattr_l__self___layer3___17___bn3_weight, p_getattr_l__self___layer3___17___bn3_bias, b_getattr_l__self___layer3___17___bn3_running_mean, b_getattr_l__self___layer3___17___bn3_running_var, True, 0.1, 1e-05, True)
    add__103 = torch.ops.aten.add_.Tensor(batch_norm_78, relu__72)
    relu__75 = torch.ops.aten.relu_.default(add__103)
    conv2d_79 = torch.ops.aten.conv2d.default(relu__75, p_getattr_l__self___layer3___18___conv1_weight)
    add__104 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___18___bn1_num_batches_tracked, 1)
    batch_norm_79 = torch.ops.aten.batch_norm.default(conv2d_79, p_getattr_l__self___layer3___18___bn1_weight, p_getattr_l__self___layer3___18___bn1_bias, b_getattr_l__self___layer3___18___bn1_running_mean, b_getattr_l__self___layer3___18___bn1_running_var, True, 0.1, 1e-05, True)
    relu__76 = torch.ops.aten.relu_.default(batch_norm_79)
    conv2d_80 = torch.ops.aten.conv2d.default(relu__76, p_getattr_l__self___layer3___18___conv2_weight, None, [1, 1], [1, 1])
    add__105 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___18___bn2_num_batches_tracked, 1)
    batch_norm_80 = torch.ops.aten.batch_norm.default(conv2d_80, p_getattr_l__self___layer3___18___bn2_weight, p_getattr_l__self___layer3___18___bn2_bias, b_getattr_l__self___layer3___18___bn2_running_mean, b_getattr_l__self___layer3___18___bn2_running_var, True, 0.1, 1e-05, True)
    relu__77 = torch.ops.aten.relu_.default(batch_norm_80)
    conv2d_81 = torch.ops.aten.conv2d.default(relu__77, p_getattr_l__self___layer3___18___conv3_weight)
    add__106 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___18___bn3_num_batches_tracked, 1)
    batch_norm_81 = torch.ops.aten.batch_norm.default(conv2d_81, p_getattr_l__self___layer3___18___bn3_weight, p_getattr_l__self___layer3___18___bn3_bias, b_getattr_l__self___layer3___18___bn3_running_mean, b_getattr_l__self___layer3___18___bn3_running_var, True, 0.1, 1e-05, True)
    add__107 = torch.ops.aten.add_.Tensor(batch_norm_81, relu__75)
    relu__78 = torch.ops.aten.relu_.default(add__107)
    conv2d_82 = torch.ops.aten.conv2d.default(relu__78, p_getattr_l__self___layer3___19___conv1_weight)
    add__108 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___19___bn1_num_batches_tracked, 1)
    batch_norm_82 = torch.ops.aten.batch_norm.default(conv2d_82, p_getattr_l__self___layer3___19___bn1_weight, p_getattr_l__self___layer3___19___bn1_bias, b_getattr_l__self___layer3___19___bn1_running_mean, b_getattr_l__self___layer3___19___bn1_running_var, True, 0.1, 1e-05, True)
    relu__79 = torch.ops.aten.relu_.default(batch_norm_82)
    conv2d_83 = torch.ops.aten.conv2d.default(relu__79, p_getattr_l__self___layer3___19___conv2_weight, None, [1, 1], [1, 1])
    add__109 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___19___bn2_num_batches_tracked, 1)
    batch_norm_83 = torch.ops.aten.batch_norm.default(conv2d_83, p_getattr_l__self___layer3___19___bn2_weight, p_getattr_l__self___layer3___19___bn2_bias, b_getattr_l__self___layer3___19___bn2_running_mean, b_getattr_l__self___layer3___19___bn2_running_var, True, 0.1, 1e-05, True)
    relu__80 = torch.ops.aten.relu_.default(batch_norm_83)
    conv2d_84 = torch.ops.aten.conv2d.default(relu__80, p_getattr_l__self___layer3___19___conv3_weight)
    add__110 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___19___bn3_num_batches_tracked, 1)
    batch_norm_84 = torch.ops.aten.batch_norm.default(conv2d_84, p_getattr_l__self___layer3___19___bn3_weight, p_getattr_l__self___layer3___19___bn3_bias, b_getattr_l__self___layer3___19___bn3_running_mean, b_getattr_l__self___layer3___19___bn3_running_var, True, 0.1, 1e-05, True)
    add__111 = torch.ops.aten.add_.Tensor(batch_norm_84, relu__78)
    relu__81 = torch.ops.aten.relu_.default(add__111)
    conv2d_85 = torch.ops.aten.conv2d.default(relu__81, p_getattr_l__self___layer3___20___conv1_weight)
    add__112 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___20___bn1_num_batches_tracked, 1)
    batch_norm_85 = torch.ops.aten.batch_norm.default(conv2d_85, p_getattr_l__self___layer3___20___bn1_weight, p_getattr_l__self___layer3___20___bn1_bias, b_getattr_l__self___layer3___20___bn1_running_mean, b_getattr_l__self___layer3___20___bn1_running_var, True, 0.1, 1e-05, True)
    relu__82 = torch.ops.aten.relu_.default(batch_norm_85)
    conv2d_86 = torch.ops.aten.conv2d.default(relu__82, p_getattr_l__self___layer3___20___conv2_weight, None, [1, 1], [1, 1])
    add__113 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___20___bn2_num_batches_tracked, 1)
    batch_norm_86 = torch.ops.aten.batch_norm.default(conv2d_86, p_getattr_l__self___layer3___20___bn2_weight, p_getattr_l__self___layer3___20___bn2_bias, b_getattr_l__self___layer3___20___bn2_running_mean, b_getattr_l__self___layer3___20___bn2_running_var, True, 0.1, 1e-05, True)
    relu__83 = torch.ops.aten.relu_.default(batch_norm_86)
    conv2d_87 = torch.ops.aten.conv2d.default(relu__83, p_getattr_l__self___layer3___20___conv3_weight)
    add__114 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___20___bn3_num_batches_tracked, 1)
    batch_norm_87 = torch.ops.aten.batch_norm.default(conv2d_87, p_getattr_l__self___layer3___20___bn3_weight, p_getattr_l__self___layer3___20___bn3_bias, b_getattr_l__self___layer3___20___bn3_running_mean, b_getattr_l__self___layer3___20___bn3_running_var, True, 0.1, 1e-05, True)
    add__115 = torch.ops.aten.add_.Tensor(batch_norm_87, relu__81)
    relu__84 = torch.ops.aten.relu_.default(add__115)
    conv2d_88 = torch.ops.aten.conv2d.default(relu__84, p_getattr_l__self___layer3___21___conv1_weight)
    add__116 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___21___bn1_num_batches_tracked, 1)
    batch_norm_88 = torch.ops.aten.batch_norm.default(conv2d_88, p_getattr_l__self___layer3___21___bn1_weight, p_getattr_l__self___layer3___21___bn1_bias, b_getattr_l__self___layer3___21___bn1_running_mean, b_getattr_l__self___layer3___21___bn1_running_var, True, 0.1, 1e-05, True)
    relu__85 = torch.ops.aten.relu_.default(batch_norm_88)
    conv2d_89 = torch.ops.aten.conv2d.default(relu__85, p_getattr_l__self___layer3___21___conv2_weight, None, [1, 1], [1, 1])
    add__117 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___21___bn2_num_batches_tracked, 1)
    batch_norm_89 = torch.ops.aten.batch_norm.default(conv2d_89, p_getattr_l__self___layer3___21___bn2_weight, p_getattr_l__self___layer3___21___bn2_bias, b_getattr_l__self___layer3___21___bn2_running_mean, b_getattr_l__self___layer3___21___bn2_running_var, True, 0.1, 1e-05, True)
    relu__86 = torch.ops.aten.relu_.default(batch_norm_89)
    conv2d_90 = torch.ops.aten.conv2d.default(relu__86, p_getattr_l__self___layer3___21___conv3_weight)
    add__118 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___21___bn3_num_batches_tracked, 1)
    batch_norm_90 = torch.ops.aten.batch_norm.default(conv2d_90, p_getattr_l__self___layer3___21___bn3_weight, p_getattr_l__self___layer3___21___bn3_bias, b_getattr_l__self___layer3___21___bn3_running_mean, b_getattr_l__self___layer3___21___bn3_running_var, True, 0.1, 1e-05, True)
    add__119 = torch.ops.aten.add_.Tensor(batch_norm_90, relu__84)
    relu__87 = torch.ops.aten.relu_.default(add__119)
    conv2d_91 = torch.ops.aten.conv2d.default(relu__87, p_getattr_l__self___layer3___22___conv1_weight)
    add__120 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___22___bn1_num_batches_tracked, 1)
    batch_norm_91 = torch.ops.aten.batch_norm.default(conv2d_91, p_getattr_l__self___layer3___22___bn1_weight, p_getattr_l__self___layer3___22___bn1_bias, b_getattr_l__self___layer3___22___bn1_running_mean, b_getattr_l__self___layer3___22___bn1_running_var, True, 0.1, 1e-05, True)
    relu__88 = torch.ops.aten.relu_.default(batch_norm_91)
    conv2d_92 = torch.ops.aten.conv2d.default(relu__88, p_getattr_l__self___layer3___22___conv2_weight, None, [1, 1], [1, 1])
    add__121 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___22___bn2_num_batches_tracked, 1)
    batch_norm_92 = torch.ops.aten.batch_norm.default(conv2d_92, p_getattr_l__self___layer3___22___bn2_weight, p_getattr_l__self___layer3___22___bn2_bias, b_getattr_l__self___layer3___22___bn2_running_mean, b_getattr_l__self___layer3___22___bn2_running_var, True, 0.1, 1e-05, True)
    relu__89 = torch.ops.aten.relu_.default(batch_norm_92)
    conv2d_93 = torch.ops.aten.conv2d.default(relu__89, p_getattr_l__self___layer3___22___conv3_weight)
    add__122 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer3___22___bn3_num_batches_tracked, 1)
    batch_norm_93 = torch.ops.aten.batch_norm.default(conv2d_93, p_getattr_l__self___layer3___22___bn3_weight, p_getattr_l__self___layer3___22___bn3_bias, b_getattr_l__self___layer3___22___bn3_running_mean, b_getattr_l__self___layer3___22___bn3_running_var, True, 0.1, 1e-05, True)
    add__123 = torch.ops.aten.add_.Tensor(batch_norm_93, relu__87)
    relu__90 = torch.ops.aten.relu_.default(add__123)
    conv2d_94 = torch.ops.aten.conv2d.default(relu__90, p_getattr_l__self___layer4___0___conv1_weight)
    add__124 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___0___bn1_num_batches_tracked, 1)
    batch_norm_94 = torch.ops.aten.batch_norm.default(conv2d_94, p_getattr_l__self___layer4___0___bn1_weight, p_getattr_l__self___layer4___0___bn1_bias, b_getattr_l__self___layer4___0___bn1_running_mean, b_getattr_l__self___layer4___0___bn1_running_var, True, 0.1, 1e-05, True)
    relu__91 = torch.ops.aten.relu_.default(batch_norm_94)
    conv2d_95 = torch.ops.aten.conv2d.default(relu__91, p_getattr_l__self___layer4___0___conv2_weight, None, [2, 2], [1, 1])
    add__125 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___0___bn2_num_batches_tracked, 1)
    batch_norm_95 = torch.ops.aten.batch_norm.default(conv2d_95, p_getattr_l__self___layer4___0___bn2_weight, p_getattr_l__self___layer4___0___bn2_bias, b_getattr_l__self___layer4___0___bn2_running_mean, b_getattr_l__self___layer4___0___bn2_running_var, True, 0.1, 1e-05, True)
    relu__92 = torch.ops.aten.relu_.default(batch_norm_95)
    conv2d_96 = torch.ops.aten.conv2d.default(relu__92, p_getattr_l__self___layer4___0___conv3_weight)
    add__126 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___0___bn3_num_batches_tracked, 1)
    batch_norm_96 = torch.ops.aten.batch_norm.default(conv2d_96, p_getattr_l__self___layer4___0___bn3_weight, p_getattr_l__self___layer4___0___bn3_bias, b_getattr_l__self___layer4___0___bn3_running_mean, b_getattr_l__self___layer4___0___bn3_running_var, True, 0.1, 1e-05, True)
    conv2d_97 = torch.ops.aten.conv2d.default(relu__90, p_getattr_l__self___layer4___0___downsample_0_weight, None, [2, 2])
    add__127 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___0___downsample_1_num_batches_tracked, 1)
    batch_norm_97 = torch.ops.aten.batch_norm.default(conv2d_97, p_getattr_l__self___layer4___0___downsample_1_weight, p_getattr_l__self___layer4___0___downsample_1_bias, b_getattr_l__self___layer4___0___downsample_1_running_mean, b_getattr_l__self___layer4___0___downsample_1_running_var, True, 0.1, 1e-05, True)
    add__128 = torch.ops.aten.add_.Tensor(batch_norm_96, batch_norm_97)
    relu__93 = torch.ops.aten.relu_.default(add__128)
    conv2d_98 = torch.ops.aten.conv2d.default(relu__93, p_getattr_l__self___layer4___1___conv1_weight)
    add__129 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___1___bn1_num_batches_tracked, 1)
    batch_norm_98 = torch.ops.aten.batch_norm.default(conv2d_98, p_getattr_l__self___layer4___1___bn1_weight, p_getattr_l__self___layer4___1___bn1_bias, b_getattr_l__self___layer4___1___bn1_running_mean, b_getattr_l__self___layer4___1___bn1_running_var, True, 0.1, 1e-05, True)
    relu__94 = torch.ops.aten.relu_.default(batch_norm_98)
    conv2d_99 = torch.ops.aten.conv2d.default(relu__94, p_getattr_l__self___layer4___1___conv2_weight, None, [1, 1], [1, 1])
    add__130 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___1___bn2_num_batches_tracked, 1)
    batch_norm_99 = torch.ops.aten.batch_norm.default(conv2d_99, p_getattr_l__self___layer4___1___bn2_weight, p_getattr_l__self___layer4___1___bn2_bias, b_getattr_l__self___layer4___1___bn2_running_mean, b_getattr_l__self___layer4___1___bn2_running_var, True, 0.1, 1e-05, True)
    relu__95 = torch.ops.aten.relu_.default(batch_norm_99)
    conv2d_100 = torch.ops.aten.conv2d.default(relu__95, p_getattr_l__self___layer4___1___conv3_weight)
    add__131 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___1___bn3_num_batches_tracked, 1)
    batch_norm_100 = torch.ops.aten.batch_norm.default(conv2d_100, p_getattr_l__self___layer4___1___bn3_weight, p_getattr_l__self___layer4___1___bn3_bias, b_getattr_l__self___layer4___1___bn3_running_mean, b_getattr_l__self___layer4___1___bn3_running_var, True, 0.1, 1e-05, True)
    add__132 = torch.ops.aten.add_.Tensor(batch_norm_100, relu__93)
    relu__96 = torch.ops.aten.relu_.default(add__132)
    conv2d_101 = torch.ops.aten.conv2d.default(relu__96, p_getattr_l__self___layer4___2___conv1_weight)
    add__133 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___2___bn1_num_batches_tracked, 1)
    batch_norm_101 = torch.ops.aten.batch_norm.default(conv2d_101, p_getattr_l__self___layer4___2___bn1_weight, p_getattr_l__self___layer4___2___bn1_bias, b_getattr_l__self___layer4___2___bn1_running_mean, b_getattr_l__self___layer4___2___bn1_running_var, True, 0.1, 1e-05, True)
    relu__97 = torch.ops.aten.relu_.default(batch_norm_101)
    conv2d_102 = torch.ops.aten.conv2d.default(relu__97, p_getattr_l__self___layer4___2___conv2_weight, None, [1, 1], [1, 1])
    add__134 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___2___bn2_num_batches_tracked, 1)
    batch_norm_102 = torch.ops.aten.batch_norm.default(conv2d_102, p_getattr_l__self___layer4___2___bn2_weight, p_getattr_l__self___layer4___2___bn2_bias, b_getattr_l__self___layer4___2___bn2_running_mean, b_getattr_l__self___layer4___2___bn2_running_var, True, 0.1, 1e-05, True)
    relu__98 = torch.ops.aten.relu_.default(batch_norm_102)
    conv2d_103 = torch.ops.aten.conv2d.default(relu__98, p_getattr_l__self___layer4___2___conv3_weight)
    add__135 = torch.ops.aten.add_.Tensor(b_getattr_l__self___layer4___2___bn3_num_batches_tracked, 1)
    batch_norm_103 = torch.ops.aten.batch_norm.default(conv2d_103, p_getattr_l__self___layer4___2___bn3_weight, p_getattr_l__self___layer4___2___bn3_bias, b_getattr_l__self___layer4___2___bn3_running_mean, b_getattr_l__self___layer4___2___bn3_running_var, True, 0.1, 1e-05, True)
    add__136 = torch.ops.aten.add_.Tensor(batch_norm_103, relu__96)
    relu__99 = torch.ops.aten.relu_.default(add__136)
    adaptive_avg_pool2d = torch.ops.aten.adaptive_avg_pool2d.default(relu__99, [1, 1])
    flatten = torch.ops.aten.flatten.using_ints(adaptive_avg_pool2d, 1)
    linear = torch.ops.aten.linear.default(flatten, p_fc_weight, p_fc_bias)
    return (linear,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Bottleneck(nn.Module):
        expansion = 4

        def __init__(self, in_channels, out_channels, stride=1, downsample=None):
            """
            :param in_channels: Number of input channels
            :param out_channels: Number of output channels
            :param stride: Stride for the first convolutional layer
            :param downsample: Downsample layer for the shortcut connection
            """
            super(Bottleneck, self).__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
            self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = downsample
            self.stride = stride

        def forward(self, x):
            """
            :param x: Input tensor, shape (batch_size, in_channels, height, width)
            :return: Output tensor, shape (batch_size, out_channels * expansion, height, width)
            """
            identity = x

            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)

            out = self.conv2(out)
            out = self.bn2(out)
            out = self.relu(out)

            out = self.conv3(out)
            out = self.bn3(out)

            if self.downsample is not None:
                identity = self.downsample(x)

            out += identity
            out = self.relu(out)

            return out

    class Model(nn.Module):
        def __init__(self, layers, num_classes=1000):
            """
            :param block: Type of block to use (BasicBlock or Bottleneck)
            :param layers: List of integers specifying the number of blocks in each layer
            :param num_classes: Number of output classes
            """
            super(Model, self).__init__()
            self.in_channels = 64

            self.conv1 = nn.Conv2d(3, self.in_channels, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(self.in_channels)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

            block = Bottleneck

            self.layer1 = self._make_layer(block, 64, layers[0])
            self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
            self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
            self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * block.expansion, num_classes)

        def _make_layer(self, block, out_channels, blocks, stride=1):
            downsample = None
            if stride != 1 or self.in_channels != out_channels * block.expansion:
                downsample = nn.Sequential(
                    nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_channels * block.expansion),
                )

            layers = []
            layers.append(block(self.in_channels, out_channels, stride, downsample))
            self.in_channels = out_channels * block.expansion
            for _ in range(1, blocks):
                layers.append(block(self.in_channels, out_channels))

            return nn.Sequential(*layers)

        def forward(self, x):
            """
            :param x: Input tensor, shape (batch_size, 3, height, width)
            :return: Output tensor, shape (batch_size, num_classes)
            """
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)

            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)

            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)

            return x

    # Test code
    batch_size = 10
    height = 224
    width = 224
    layers = [3, 4, 23, 3]
    num_classes = 1000

    def get_inputs():
        return [torch.rand(batch_size, 3, height, width)]

    def get_init_inputs():
        return [layers, num_classes]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)