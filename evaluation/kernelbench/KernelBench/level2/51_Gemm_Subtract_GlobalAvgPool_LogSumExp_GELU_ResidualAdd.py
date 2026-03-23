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
    _param_map = {'p_subtract': 'subtract', 'p_gemm_weight': 'gemm.weight', 'p_gemm_bias': 'gemm.bias'}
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
        'p_subtract'
        'p_gemm_weight'
        'p_gemm_bias'
        'x'
    """
    p_subtract = ph['p_subtract']
    p_gemm_weight = ph['p_gemm_weight']
    p_gemm_bias = ph['p_gemm_bias']
    x = ph['x']
    clone = torch.ops.aten.clone.default(x)
    detach = torch.ops.aten.detach.default(clone)
    linear = torch.ops.aten.linear.default(x, p_gemm_weight, p_gemm_bias)
    sub = torch.ops.aten.sub.Tensor(linear, p_subtract)
    mean = torch.ops.aten.mean.dim(sub, [1], True)
    logsumexp = torch.ops.aten.logsumexp.default(mean, [1], True)
    gelu = torch.ops.aten.gelu.default(logsumexp)
    add = torch.ops.aten.add.Tensor(gelu, detach)
    return (add,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a series of operations: Gemm, Subtract, GlobalAvgPool, LogSumExp, GELU, and ResidualAdd.
        """
        def __init__(self, in_features, out_features, bias=True):
            super(Model, self).__init__()
            self.gemm = nn.Linear(in_features, out_features, bias=bias)
            self.subtract = nn.Parameter(torch.randn(out_features))

        def forward(self, x):
            original_x = x.clone().detach()
            # Gemm
            x = self.gemm(x)

            # Subtract
            x = x - self.subtract

            # GlobalAvgPool
            x = torch.mean(x, dim=1, keepdim=True)

            # LogSumExp
            x = torch.logsumexp(x, dim=1, keepdim=True)

            # GELU
            x = torch.nn.functional.gelu(x)

            # ResidualAdd
            x = x + original_x

            return x

    batch_size = 2048
    in_features = 8192
    out_features = 8192

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)