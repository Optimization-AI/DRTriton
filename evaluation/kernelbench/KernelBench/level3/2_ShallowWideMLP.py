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
    _param_map = {'p_network_0_weight': 'network.0.weight', 'p_network_0_bias': 'network.0.bias', 'p_network_2_weight': 'network.2.weight', 'p_network_2_bias': 'network.2.bias', 'p_network_4_weight': 'network.4.weight', 'p_network_4_bias': 'network.4.bias'}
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
        'x'
    """
    p_network_0_weight = ph['p_network_0_weight']
    p_network_0_bias = ph['p_network_0_bias']
    p_network_2_weight = ph['p_network_2_weight']
    p_network_2_bias = ph['p_network_2_bias']
    p_network_4_weight = ph['p_network_4_weight']
    p_network_4_bias = ph['p_network_4_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_network_0_weight, p_network_0_bias)
    relu = torch.ops.aten.relu.default(linear)
    linear_1 = torch.ops.aten.linear.default(relu, p_network_2_weight, p_network_2_bias)
    relu_1 = torch.ops.aten.relu.default(linear_1)
    linear_2 = torch.ops.aten.linear.default(relu_1, p_network_4_weight, p_network_4_bias)
    return (linear_2,)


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
    batch_size = 128
    input_size = 16384
    hidden_layer_sizes = [32768, 32768]
    output_size = 16384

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