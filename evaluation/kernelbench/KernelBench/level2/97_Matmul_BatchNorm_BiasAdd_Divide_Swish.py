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
    _param_map = {'p_bias': 'bias', 'p_matmul_weight': 'matmul.weight', 'p_matmul_bias': 'matmul.bias', 'p_bn_weight': 'bn.weight', 'p_bn_bias': 'bn.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_bn_running_mean': 'bn.running_mean', 'b_bn_running_var': 'bn.running_var', 'b_bn_num_batches_tracked': 'bn.num_batches_tracked'}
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
        'p_bias'
        'p_matmul_weight'
        'p_matmul_bias'
        'p_bn_weight'
        'p_bn_bias'
        'b_bn_running_mean'
        'b_bn_running_var'
        'b_bn_num_batches_tracked'
        'x'
    """
    p_bias = ph['p_bias']
    p_matmul_weight = ph['p_matmul_weight']
    p_matmul_bias = ph['p_matmul_bias']
    p_bn_weight = ph['p_bn_weight']
    p_bn_bias = ph['p_bn_bias']
    b_bn_running_mean = ph['b_bn_running_mean']
    b_bn_running_var = ph['b_bn_running_var']
    b_bn_num_batches_tracked = ph['b_bn_num_batches_tracked']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_matmul_weight, p_matmul_bias)
    add_ = torch.ops.aten.add_.Tensor(b_bn_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(linear, p_bn_weight, p_bn_bias, b_bn_running_mean, b_bn_running_var, True, 0.1, 1e-05, True)
    add = torch.ops.aten.add.Tensor(batch_norm, p_bias)
    div = torch.ops.aten.div.Tensor(add, 1.0)
    sigmoid = torch.ops.aten.sigmoid.default(div)
    mul = torch.ops.aten.mul.Tensor(div, sigmoid)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a matrix multiplication, batch normalization, bias addition, division, and Swish activation.
        """
        def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
            super(Model, self).__init__()
            self.matmul = nn.Linear(in_features, out_features)
            self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
            self.bias = nn.Parameter(torch.randn(bias_shape))
            self.divide_value = divide_value

        def forward(self, x):
            x = self.matmul(x)
            x = self.bn(x)
            x = x + self.bias
            x = x / self.divide_value
            x = x * torch.sigmoid(x)
            return x

    batch_size = 1024
    in_features = 8192
    out_features = 8192
    bn_eps = 1e-5
    bn_momentum = 0.1
    bias_shape = (1,)
    divide_value = 1.0

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, bn_eps, bn_momentum, bias_shape, divide_value]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)