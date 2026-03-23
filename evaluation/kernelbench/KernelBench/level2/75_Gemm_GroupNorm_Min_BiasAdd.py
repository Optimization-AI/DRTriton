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
    _param_map = {'p_bias': 'bias', 'p_gemm_weight': 'gemm.weight', 'p_gemm_bias': 'gemm.bias', 'p_group_norm_weight': 'group_norm.weight', 'p_group_norm_bias': 'group_norm.bias'}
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
        'p_bias'
        'p_gemm_weight'
        'p_gemm_bias'
        'p_group_norm_weight'
        'p_group_norm_bias'
        'x'
    """
    p_bias = ph['p_bias']
    p_gemm_weight = ph['p_gemm_weight']
    p_gemm_bias = ph['p_gemm_bias']
    p_group_norm_weight = ph['p_group_norm_weight']
    p_group_norm_bias = ph['p_group_norm_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_gemm_weight, p_gemm_bias)
    group_norm = torch.ops.aten.group_norm.default(linear, 512, p_group_norm_weight, p_group_norm_bias)
    min_1 = torch.ops.aten.min.dim(group_norm, 1, True)
    getitem = operator.getitem(min_1, 0)
    getitem_1 = operator.getitem(min_1, 1)
    add = torch.ops.aten.add.Tensor(getitem, p_bias)
    return (add,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a GEMM, Group Normalization, Minimum operation, and Bias addition.
        """
        def __init__(self, in_features, out_features, num_groups, bias_shape):
            super(Model, self).__init__()
            self.gemm = nn.Linear(in_features, out_features)
            self.group_norm = nn.GroupNorm(num_groups, out_features)
            self.bias = nn.Parameter(torch.randn(bias_shape))

        def forward(self, x):
            x = self.gemm(x)
            x = self.group_norm(x)
            x = torch.min(x, dim=1, keepdim=True)[0] 
            x = x + self.bias
            return x

    batch_size = 1024
    in_features = 8192
    out_features = 8192
    num_groups = 512
    bias_shape = (1, out_features, 1, 1)

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, num_groups, bias_shape]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)