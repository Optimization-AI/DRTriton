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
    _param_map = {'p_scale': 'scale', 'p_gemm_weight': 'gemm.weight', 'p_gemm_bias': 'gemm.bias', 'p_bn_weight': 'bn.weight', 'p_bn_bias': 'bn.bias'}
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
        'p_scale'
        'p_gemm_weight'
        'p_gemm_bias'
        'p_bn_weight'
        'p_bn_bias'
        'b_bn_running_mean'
        'b_bn_running_var'
        'b_bn_num_batches_tracked'
        'x'
    """
    p_scale = ph['p_scale']
    p_gemm_weight = ph['p_gemm_weight']
    p_gemm_bias = ph['p_gemm_bias']
    p_bn_weight = ph['p_bn_weight']
    p_bn_bias = ph['p_bn_bias']
    b_bn_running_mean = ph['b_bn_running_mean']
    b_bn_running_var = ph['b_bn_running_var']
    b_bn_num_batches_tracked = ph['b_bn_num_batches_tracked']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_gemm_weight, p_gemm_bias)
    add_ = torch.ops.aten.add_.Tensor(b_bn_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(linear, p_bn_weight, p_bn_bias, b_bn_running_mean, b_bn_running_var, True, 0.1, 1e-05, True)
    mul = torch.ops.aten.mul.Tensor(p_scale, batch_norm)
    softmax = torch.ops.aten.softmax.int(mul, 1)
    return (softmax,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a matrix multiplication (Gemm), Batch Normalization, scaling, and Softmax.
        """
        def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
            super(Model, self).__init__()
            self.gemm = nn.Linear(in_features, out_features)
            self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
            self.scale = nn.Parameter(torch.ones(scale_shape))
            self.softmax = nn.Softmax(dim=1)

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_features).
            """
            x = self.gemm(x)
            x = self.bn(x)
            x = self.scale * x
            x = self.softmax(x)
            return x

    batch_size = 1024
    in_features = 8192
    out_features = 8192
    bn_eps = 1e-5
    bn_momentum = 0.1
    scale_shape = (1,)

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, bn_eps, bn_momentum, scale_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)