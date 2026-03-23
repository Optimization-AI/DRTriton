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
    _param_map = {'p_transition_0_weight': 'transition.0.weight', 'p_transition_0_bias': 'transition.0.bias', 'p_transition_2_weight': 'transition.2.weight'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_transition_0_running_mean': 'transition.0.running_mean', 'b_transition_0_running_var': 'transition.0.running_var', 'b_transition_0_num_batches_tracked': 'transition.0.num_batches_tracked'}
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
        'p_transition_0_weight'
        'p_transition_0_bias'
        'p_transition_2_weight'
        'b_transition_0_running_mean'
        'b_transition_0_running_var'
        'b_transition_0_num_batches_tracked'
        'x'
    """
    p_transition_0_weight = ph['p_transition_0_weight']
    p_transition_0_bias = ph['p_transition_0_bias']
    p_transition_2_weight = ph['p_transition_2_weight']
    b_transition_0_running_mean = ph['b_transition_0_running_mean']
    b_transition_0_running_var = ph['b_transition_0_running_var']
    b_transition_0_num_batches_tracked = ph['b_transition_0_num_batches_tracked']
    x = ph['x']
    add_ = torch.ops.aten.add_.Tensor(b_transition_0_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(x, p_transition_0_weight, p_transition_0_bias, b_transition_0_running_mean, b_transition_0_running_var, True, 0.1, 1e-05, True)
    relu_ = torch.ops.aten.relu_.default(batch_norm)
    conv2d = torch.ops.aten.conv2d.default(relu_, p_transition_2_weight)
    avg_pool2d = torch.ops.aten.avg_pool2d.default(conv2d, [2, 2], [2, 2])
    return (avg_pool2d,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, num_input_features: int, num_output_features: int):
            """
            :param num_input_features: The number of input feature maps
            :param num_output_features: The number of output feature maps
            """
            super(Model, self).__init__()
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

    batch_size = 128
    num_input_features = 32
    num_output_features = 64
    height, width = 256, 256

    def get_inputs():
        return [torch.rand(batch_size, num_input_features, height, width)]

    def get_init_inputs():
        return [num_input_features, num_output_features]


    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)