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
    _param_map = {'p_layers_0_0_weight': 'layers.0.0.weight', 'p_layers_0_0_bias': 'layers.0.0.bias', 'p_layers_0_2_weight': 'layers.0.2.weight', 'p_layers_1_0_weight': 'layers.1.0.weight', 'p_layers_1_0_bias': 'layers.1.0.bias', 'p_layers_1_2_weight': 'layers.1.2.weight', 'p_layers_2_0_weight': 'layers.2.0.weight', 'p_layers_2_0_bias': 'layers.2.0.bias', 'p_layers_2_2_weight': 'layers.2.2.weight', 'p_layers_3_0_weight': 'layers.3.0.weight', 'p_layers_3_0_bias': 'layers.3.0.bias', 'p_layers_3_2_weight': 'layers.3.2.weight', 'p_layers_4_0_weight': 'layers.4.0.weight', 'p_layers_4_0_bias': 'layers.4.0.bias', 'p_layers_4_2_weight': 'layers.4.2.weight', 'p_layers_5_0_weight': 'layers.5.0.weight', 'p_layers_5_0_bias': 'layers.5.0.bias', 'p_layers_5_2_weight': 'layers.5.2.weight'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_layers_0_0_running_mean': 'layers.0.0.running_mean', 'b_layers_0_0_running_var': 'layers.0.0.running_var', 'b_layers_0_0_num_batches_tracked': 'layers.0.0.num_batches_tracked', 'b_layers_1_0_running_mean': 'layers.1.0.running_mean', 'b_layers_1_0_running_var': 'layers.1.0.running_var', 'b_layers_1_0_num_batches_tracked': 'layers.1.0.num_batches_tracked', 'b_layers_2_0_running_mean': 'layers.2.0.running_mean', 'b_layers_2_0_running_var': 'layers.2.0.running_var', 'b_layers_2_0_num_batches_tracked': 'layers.2.0.num_batches_tracked', 'b_layers_3_0_running_mean': 'layers.3.0.running_mean', 'b_layers_3_0_running_var': 'layers.3.0.running_var', 'b_layers_3_0_num_batches_tracked': 'layers.3.0.num_batches_tracked', 'b_layers_4_0_running_mean': 'layers.4.0.running_mean', 'b_layers_4_0_running_var': 'layers.4.0.running_var', 'b_layers_4_0_num_batches_tracked': 'layers.4.0.num_batches_tracked', 'b_layers_5_0_running_mean': 'layers.5.0.running_mean', 'b_layers_5_0_running_var': 'layers.5.0.running_var', 'b_layers_5_0_num_batches_tracked': 'layers.5.0.num_batches_tracked'}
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
        'p_layers_0_0_weight'
        'p_layers_0_0_bias'
        'p_layers_0_2_weight'
        'p_layers_1_0_weight'
        'p_layers_1_0_bias'
        'p_layers_1_2_weight'
        'p_layers_2_0_weight'
        'p_layers_2_0_bias'
        'p_layers_2_2_weight'
        'p_layers_3_0_weight'
        'p_layers_3_0_bias'
        'p_layers_3_2_weight'
        'p_layers_4_0_weight'
        'p_layers_4_0_bias'
        'p_layers_4_2_weight'
        'p_layers_5_0_weight'
        'p_layers_5_0_bias'
        'p_layers_5_2_weight'
        'b_layers_0_0_running_mean'
        'b_layers_0_0_running_var'
        'b_layers_0_0_num_batches_tracked'
        'b_layers_1_0_running_mean'
        'b_layers_1_0_running_var'
        'b_layers_1_0_num_batches_tracked'
        'b_layers_2_0_running_mean'
        'b_layers_2_0_running_var'
        'b_layers_2_0_num_batches_tracked'
        'b_layers_3_0_running_mean'
        'b_layers_3_0_running_var'
        'b_layers_3_0_num_batches_tracked'
        'b_layers_4_0_running_mean'
        'b_layers_4_0_running_var'
        'b_layers_4_0_num_batches_tracked'
        'b_layers_5_0_running_mean'
        'b_layers_5_0_running_var'
        'b_layers_5_0_num_batches_tracked'
        'x'
    """
    p_layers_0_0_weight = ph['p_layers_0_0_weight']
    p_layers_0_0_bias = ph['p_layers_0_0_bias']
    p_layers_0_2_weight = ph['p_layers_0_2_weight']
    p_layers_1_0_weight = ph['p_layers_1_0_weight']
    p_layers_1_0_bias = ph['p_layers_1_0_bias']
    p_layers_1_2_weight = ph['p_layers_1_2_weight']
    p_layers_2_0_weight = ph['p_layers_2_0_weight']
    p_layers_2_0_bias = ph['p_layers_2_0_bias']
    p_layers_2_2_weight = ph['p_layers_2_2_weight']
    p_layers_3_0_weight = ph['p_layers_3_0_weight']
    p_layers_3_0_bias = ph['p_layers_3_0_bias']
    p_layers_3_2_weight = ph['p_layers_3_2_weight']
    p_layers_4_0_weight = ph['p_layers_4_0_weight']
    p_layers_4_0_bias = ph['p_layers_4_0_bias']
    p_layers_4_2_weight = ph['p_layers_4_2_weight']
    p_layers_5_0_weight = ph['p_layers_5_0_weight']
    p_layers_5_0_bias = ph['p_layers_5_0_bias']
    p_layers_5_2_weight = ph['p_layers_5_2_weight']
    b_layers_0_0_running_mean = ph['b_layers_0_0_running_mean']
    b_layers_0_0_running_var = ph['b_layers_0_0_running_var']
    b_layers_0_0_num_batches_tracked = ph['b_layers_0_0_num_batches_tracked']
    b_layers_1_0_running_mean = ph['b_layers_1_0_running_mean']
    b_layers_1_0_running_var = ph['b_layers_1_0_running_var']
    b_layers_1_0_num_batches_tracked = ph['b_layers_1_0_num_batches_tracked']
    b_layers_2_0_running_mean = ph['b_layers_2_0_running_mean']
    b_layers_2_0_running_var = ph['b_layers_2_0_running_var']
    b_layers_2_0_num_batches_tracked = ph['b_layers_2_0_num_batches_tracked']
    b_layers_3_0_running_mean = ph['b_layers_3_0_running_mean']
    b_layers_3_0_running_var = ph['b_layers_3_0_running_var']
    b_layers_3_0_num_batches_tracked = ph['b_layers_3_0_num_batches_tracked']
    b_layers_4_0_running_mean = ph['b_layers_4_0_running_mean']
    b_layers_4_0_running_var = ph['b_layers_4_0_running_var']
    b_layers_4_0_num_batches_tracked = ph['b_layers_4_0_num_batches_tracked']
    b_layers_5_0_running_mean = ph['b_layers_5_0_running_mean']
    b_layers_5_0_running_var = ph['b_layers_5_0_running_var']
    b_layers_5_0_num_batches_tracked = ph['b_layers_5_0_num_batches_tracked']
    x = ph['x']
    add_ = torch.ops.aten.add_.Tensor(b_layers_0_0_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(x, p_layers_0_0_weight, p_layers_0_0_bias, b_layers_0_0_running_mean, b_layers_0_0_running_var, True, 0.1, 1e-05, True)
    relu_ = torch.ops.aten.relu_.default(batch_norm)
    conv2d = torch.ops.aten.conv2d.default(relu_, p_layers_0_2_weight, None, [1, 1], [1, 1])
    dropout = torch.ops.aten.dropout.default(conv2d, 0.0, True)
    cat = torch.ops.aten.cat.default([x, dropout], 1)
    add__1 = torch.ops.aten.add_.Tensor(b_layers_1_0_num_batches_tracked, 1)
    batch_norm_1 = torch.ops.aten.batch_norm.default(cat, p_layers_1_0_weight, p_layers_1_0_bias, b_layers_1_0_running_mean, b_layers_1_0_running_var, True, 0.1, 1e-05, True)
    relu__1 = torch.ops.aten.relu_.default(batch_norm_1)
    conv2d_1 = torch.ops.aten.conv2d.default(relu__1, p_layers_1_2_weight, None, [1, 1], [1, 1])
    dropout_1 = torch.ops.aten.dropout.default(conv2d_1, 0.0, True)
    cat_1 = torch.ops.aten.cat.default([x, dropout, dropout_1], 1)
    add__2 = torch.ops.aten.add_.Tensor(b_layers_2_0_num_batches_tracked, 1)
    batch_norm_2 = torch.ops.aten.batch_norm.default(cat_1, p_layers_2_0_weight, p_layers_2_0_bias, b_layers_2_0_running_mean, b_layers_2_0_running_var, True, 0.1, 1e-05, True)
    relu__2 = torch.ops.aten.relu_.default(batch_norm_2)
    conv2d_2 = torch.ops.aten.conv2d.default(relu__2, p_layers_2_2_weight, None, [1, 1], [1, 1])
    dropout_2 = torch.ops.aten.dropout.default(conv2d_2, 0.0, True)
    cat_2 = torch.ops.aten.cat.default([x, dropout, dropout_1, dropout_2], 1)
    add__3 = torch.ops.aten.add_.Tensor(b_layers_3_0_num_batches_tracked, 1)
    batch_norm_3 = torch.ops.aten.batch_norm.default(cat_2, p_layers_3_0_weight, p_layers_3_0_bias, b_layers_3_0_running_mean, b_layers_3_0_running_var, True, 0.1, 1e-05, True)
    relu__3 = torch.ops.aten.relu_.default(batch_norm_3)
    conv2d_3 = torch.ops.aten.conv2d.default(relu__3, p_layers_3_2_weight, None, [1, 1], [1, 1])
    dropout_3 = torch.ops.aten.dropout.default(conv2d_3, 0.0, True)
    cat_3 = torch.ops.aten.cat.default([x, dropout, dropout_1, dropout_2, dropout_3], 1)
    add__4 = torch.ops.aten.add_.Tensor(b_layers_4_0_num_batches_tracked, 1)
    batch_norm_4 = torch.ops.aten.batch_norm.default(cat_3, p_layers_4_0_weight, p_layers_4_0_bias, b_layers_4_0_running_mean, b_layers_4_0_running_var, True, 0.1, 1e-05, True)
    relu__4 = torch.ops.aten.relu_.default(batch_norm_4)
    conv2d_4 = torch.ops.aten.conv2d.default(relu__4, p_layers_4_2_weight, None, [1, 1], [1, 1])
    dropout_4 = torch.ops.aten.dropout.default(conv2d_4, 0.0, True)
    cat_4 = torch.ops.aten.cat.default([x, dropout, dropout_1, dropout_2, dropout_3, dropout_4], 1)
    add__5 = torch.ops.aten.add_.Tensor(b_layers_5_0_num_batches_tracked, 1)
    batch_norm_5 = torch.ops.aten.batch_norm.default(cat_4, p_layers_5_0_weight, p_layers_5_0_bias, b_layers_5_0_running_mean, b_layers_5_0_running_var, True, 0.1, 1e-05, True)
    relu__5 = torch.ops.aten.relu_.default(batch_norm_5)
    conv2d_5 = torch.ops.aten.conv2d.default(relu__5, p_layers_5_2_weight, None, [1, 1], [1, 1])
    dropout_5 = torch.ops.aten.dropout.default(conv2d_5, 0.0, True)
    cat_5 = torch.ops.aten.cat.default([x, dropout, dropout_1, dropout_2, dropout_3, dropout_4, dropout_5], 1)
    return (cat_5,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
            """
            :param num_layers: The number of layers in the dense block
            :param num_input_features: The number of input feature maps
            :param growth_rate: The growth rate for the dense block (new features added per layer)
            """
            super(Model, self).__init__()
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
    
    batch_size = 10
    num_layers = 6
    num_input_features = 32
    growth_rate = 32
    height, width = 224, 224

    def get_inputs():
        return [torch.rand(batch_size, num_input_features, height, width)]

    def get_init_inputs():
        return [num_layers, num_input_features , growth_rate]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)