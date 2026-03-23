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
    _param_map = {'p_network_0_weight': 'network.0.weight', 'p_network_0_bias': 'network.0.bias', 'p_network_2_weight': 'network.2.weight', 'p_network_2_bias': 'network.2.bias', 'p_network_4_weight': 'network.4.weight', 'p_network_4_bias': 'network.4.bias', 'p_network_6_weight': 'network.6.weight', 'p_network_6_bias': 'network.6.bias', 'p_network_8_weight': 'network.8.weight', 'p_network_8_bias': 'network.8.bias', 'p_network_10_weight': 'network.10.weight', 'p_network_10_bias': 'network.10.bias', 'p_network_12_weight': 'network.12.weight', 'p_network_12_bias': 'network.12.bias', 'p_network_14_weight': 'network.14.weight', 'p_network_14_bias': 'network.14.bias', 'p_network_16_weight': 'network.16.weight', 'p_network_16_bias': 'network.16.bias', 'p_network_18_weight': 'network.18.weight', 'p_network_18_bias': 'network.18.bias', 'p_network_20_weight': 'network.20.weight', 'p_network_20_bias': 'network.20.bias', 'p_network_22_weight': 'network.22.weight', 'p_network_22_bias': 'network.22.bias', 'p_network_24_weight': 'network.24.weight', 'p_network_24_bias': 'network.24.bias', 'p_network_26_weight': 'network.26.weight', 'p_network_26_bias': 'network.26.bias', 'p_network_28_weight': 'network.28.weight', 'p_network_28_bias': 'network.28.bias', 'p_network_30_weight': 'network.30.weight', 'p_network_30_bias': 'network.30.bias', 'p_network_32_weight': 'network.32.weight', 'p_network_32_bias': 'network.32.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {}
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
        'p_network_0_weight'
        'p_network_0_bias'
        'p_network_2_weight'
        'p_network_2_bias'
        'p_network_4_weight'
        'p_network_4_bias'
        'p_network_6_weight'
        'p_network_6_bias'
        'p_network_8_weight'
        'p_network_8_bias'
        'p_network_10_weight'
        'p_network_10_bias'
        'p_network_12_weight'
        'p_network_12_bias'
        'p_network_14_weight'
        'p_network_14_bias'
        'p_network_16_weight'
        'p_network_16_bias'
        'p_network_18_weight'
        'p_network_18_bias'
        'p_network_20_weight'
        'p_network_20_bias'
        'p_network_22_weight'
        'p_network_22_bias'
        'p_network_24_weight'
        'p_network_24_bias'
        'p_network_26_weight'
        'p_network_26_bias'
        'p_network_28_weight'
        'p_network_28_bias'
        'p_network_30_weight'
        'p_network_30_bias'
        'p_network_32_weight'
        'p_network_32_bias'
        'x'
    """
    p_network_0_weight = ph['p_network_0_weight']
    p_network_0_bias = ph['p_network_0_bias']
    p_network_2_weight = ph['p_network_2_weight']
    p_network_2_bias = ph['p_network_2_bias']
    p_network_4_weight = ph['p_network_4_weight']
    p_network_4_bias = ph['p_network_4_bias']
    p_network_6_weight = ph['p_network_6_weight']
    p_network_6_bias = ph['p_network_6_bias']
    p_network_8_weight = ph['p_network_8_weight']
    p_network_8_bias = ph['p_network_8_bias']
    p_network_10_weight = ph['p_network_10_weight']
    p_network_10_bias = ph['p_network_10_bias']
    p_network_12_weight = ph['p_network_12_weight']
    p_network_12_bias = ph['p_network_12_bias']
    p_network_14_weight = ph['p_network_14_weight']
    p_network_14_bias = ph['p_network_14_bias']
    p_network_16_weight = ph['p_network_16_weight']
    p_network_16_bias = ph['p_network_16_bias']
    p_network_18_weight = ph['p_network_18_weight']
    p_network_18_bias = ph['p_network_18_bias']
    p_network_20_weight = ph['p_network_20_weight']
    p_network_20_bias = ph['p_network_20_bias']
    p_network_22_weight = ph['p_network_22_weight']
    p_network_22_bias = ph['p_network_22_bias']
    p_network_24_weight = ph['p_network_24_weight']
    p_network_24_bias = ph['p_network_24_bias']
    p_network_26_weight = ph['p_network_26_weight']
    p_network_26_bias = ph['p_network_26_bias']
    p_network_28_weight = ph['p_network_28_weight']
    p_network_28_bias = ph['p_network_28_bias']
    p_network_30_weight = ph['p_network_30_weight']
    p_network_30_bias = ph['p_network_30_bias']
    p_network_32_weight = ph['p_network_32_weight']
    p_network_32_bias = ph['p_network_32_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_network_0_weight, p_network_0_bias)
    relu = torch.ops.aten.relu.default(linear)
    linear_1 = torch.ops.aten.linear.default(relu, p_network_2_weight, p_network_2_bias)
    relu_1 = torch.ops.aten.relu.default(linear_1)
    linear_2 = torch.ops.aten.linear.default(relu_1, p_network_4_weight, p_network_4_bias)
    relu_2 = torch.ops.aten.relu.default(linear_2)
    linear_3 = torch.ops.aten.linear.default(relu_2, p_network_6_weight, p_network_6_bias)
    relu_3 = torch.ops.aten.relu.default(linear_3)
    linear_4 = torch.ops.aten.linear.default(relu_3, p_network_8_weight, p_network_8_bias)
    relu_4 = torch.ops.aten.relu.default(linear_4)
    linear_5 = torch.ops.aten.linear.default(relu_4, p_network_10_weight, p_network_10_bias)
    relu_5 = torch.ops.aten.relu.default(linear_5)
    linear_6 = torch.ops.aten.linear.default(relu_5, p_network_12_weight, p_network_12_bias)
    relu_6 = torch.ops.aten.relu.default(linear_6)
    linear_7 = torch.ops.aten.linear.default(relu_6, p_network_14_weight, p_network_14_bias)
    relu_7 = torch.ops.aten.relu.default(linear_7)
    linear_8 = torch.ops.aten.linear.default(relu_7, p_network_16_weight, p_network_16_bias)
    relu_8 = torch.ops.aten.relu.default(linear_8)
    linear_9 = torch.ops.aten.linear.default(relu_8, p_network_18_weight, p_network_18_bias)
    relu_9 = torch.ops.aten.relu.default(linear_9)
    linear_10 = torch.ops.aten.linear.default(relu_9, p_network_20_weight, p_network_20_bias)
    relu_10 = torch.ops.aten.relu.default(linear_10)
    linear_11 = torch.ops.aten.linear.default(relu_10, p_network_22_weight, p_network_22_bias)
    relu_11 = torch.ops.aten.relu.default(linear_11)
    linear_12 = torch.ops.aten.linear.default(relu_11, p_network_24_weight, p_network_24_bias)
    relu_12 = torch.ops.aten.relu.default(linear_12)
    linear_13 = torch.ops.aten.linear.default(relu_12, p_network_26_weight, p_network_26_bias)
    relu_13 = torch.ops.aten.relu.default(linear_13)
    linear_14 = torch.ops.aten.linear.default(relu_13, p_network_28_weight, p_network_28_bias)
    relu_14 = torch.ops.aten.relu.default(linear_14)
    linear_15 = torch.ops.aten.linear.default(relu_14, p_network_30_weight, p_network_30_bias)
    relu_15 = torch.ops.aten.relu.default(linear_15)
    linear_16 = torch.ops.aten.linear.default(relu_15, p_network_32_weight, p_network_32_bias)
    return (linear_16,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, input_size, hidden_layer_sizes, output_size):
            """
            :param input_size: The number of input features
            :param hidden_layer_sizes: A list of ints containing the sizes of each hidden layer
            :param output_size: The number of output features
            """
            super(Model, self).__init__()
        
            layers = []
            current_input_size = input_size
        
            for hidden_size in hidden_layer_sizes:
                layers.append(nn.Linear(current_input_size, hidden_size))
                layers.append(nn.ReLU())
                current_input_size = hidden_size
        
            layers.append(nn.Linear(current_input_size, output_size))
        
            self.network = nn.Sequential(*layers)
    
        def forward(self, x):
            """
            :param x: The input tensor, shape (batch_size, input_size)
            :return: The output tensor, shape (batch_size, output_size)
            """
            return self.network(x)

    # Test code
    batch_size = 1024
    input_size = 8192
    hidden_layer_sizes = [1024] * 16  # deep network with wider layers
    output_size = 8192

    def get_inputs():
        return [torch.rand(batch_size, input_size)]

    def get_init_inputs():
        return [input_size, hidden_layer_sizes, output_size]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)