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
    _param_map = {'p_gemm_weight': 'gemm.weight', 'p_gemm_bias': 'gemm.bias'}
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
        'p_gemm_weight'
        'p_gemm_bias'
        'x'
    """
    p_gemm_weight = ph['p_gemm_weight']
    p_gemm_bias = ph['p_gemm_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_gemm_weight, p_gemm_bias)
    max_1 = torch.ops.aten.max.dim(linear, 1, True)
    getitem = operator.getitem(max_1, 0)
    getitem_1 = operator.getitem(max_1, 1)
    mean = torch.ops.aten.mean.dim(getitem, [1], True)
    sub = torch.ops.aten.sub.Tensor(getitem, mean)
    gelu = torch.ops.aten.gelu.default(sub)
    return (gelu,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a GEMM, followed by a max operation, subtraction, and GELU activation.
        """
        def __init__(self, in_features, out_features, max_dim):
            super(Model, self).__init__()
            self.gemm = nn.Linear(in_features, out_features)
            self.max_dim = max_dim

        def forward(self, x):
            """
            Args:
                x: Input tensor of shape (batch_size, in_features)

            Returns:
                Output tensor of shape (batch_size, out_features)
            """
            x = self.gemm(x)
            x = torch.max(x, dim=self.max_dim, keepdim=True).values
            x = x - x.mean(dim=1, keepdim=True)
            x = torch.nn.functional.gelu(x)
            return x

    batch_size = 1024
    in_features = 8192
    out_features = 8192
    max_dim = 1

    def get_inputs():
        return [torch.rand(batch_size, in_features)]

    def get_init_inputs():
        return [in_features, out_features, max_dim]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)