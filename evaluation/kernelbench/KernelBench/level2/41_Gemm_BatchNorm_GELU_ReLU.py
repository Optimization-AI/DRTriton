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
    _param_map = {'p_gemm_weight': 'gemm.weight', 'p_gemm_bias': 'gemm.bias', 'p_batch_norm_weight': 'batch_norm.weight', 'p_batch_norm_bias': 'batch_norm.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_batch_norm_running_mean': 'batch_norm.running_mean', 'b_batch_norm_running_var': 'batch_norm.running_var', 'b_batch_norm_num_batches_tracked': 'batch_norm.num_batches_tracked'}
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
        'p_gemm_weight'
        'p_gemm_bias'
        'p_batch_norm_weight'
        'p_batch_norm_bias'
        'b_batch_norm_running_mean'
        'b_batch_norm_running_var'
        'b_batch_norm_num_batches_tracked'
        'x'
    """
    p_gemm_weight = ph['p_gemm_weight']
    p_gemm_bias = ph['p_gemm_bias']
    p_batch_norm_weight = ph['p_batch_norm_weight']
    p_batch_norm_bias = ph['p_batch_norm_bias']
    b_batch_norm_running_mean = ph['b_batch_norm_running_mean']
    b_batch_norm_running_var = ph['b_batch_norm_running_var']
    b_batch_norm_num_batches_tracked = ph['b_batch_norm_num_batches_tracked']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_gemm_weight, p_gemm_bias)
    add_ = torch.ops.aten.add_.Tensor(b_batch_norm_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(linear, p_batch_norm_weight, p_batch_norm_bias, b_batch_norm_running_mean, b_batch_norm_running_var, True, 0.1, 1e-05, True)
    gelu = torch.ops.aten.gelu.default(batch_norm)
    relu = torch.ops.aten.relu.default(gelu)
    return (relu,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a GEMM, BatchNorm, GELU, and ReLU in sequence.
        """
        def __init__(self, in_features, out_features):
            super(Model, self).__init__()
            self.gemm = nn.Linear(in_features, out_features)
            self.batch_norm = nn.BatchNorm1d(out_features)

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_features).
            """
            x = self.gemm(x)
            x = self.batch_norm(x)
            x = torch.nn.functional.gelu(x)
            x = torch.relu(x)
            return x

    batch_size = 16384
    in_features = 4096
    out_features = 4096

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