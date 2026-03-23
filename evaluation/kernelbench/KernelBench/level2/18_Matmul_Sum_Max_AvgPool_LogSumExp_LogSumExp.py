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
    _param_map = {'p_linear_weight': 'linear.weight', 'p_linear_bias': 'linear.bias'}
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
        'p_linear_weight'
        'p_linear_bias'
        'x'
    """
    p_linear_weight = ph['p_linear_weight']
    p_linear_bias = ph['p_linear_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_linear_weight, p_linear_bias)
    sum_1 = torch.ops.aten.sum.dim_IntList(linear, [1], True)
    max_1 = torch.ops.aten.max.dim(sum_1, 1, True)
    getitem = operator.getitem(max_1, 0)
    getitem_1 = operator.getitem(max_1, 1)
    mean = torch.ops.aten.mean.dim(getitem, [1], True)
    logsumexp = torch.ops.aten.logsumexp.default(mean, [1], True)
    logsumexp_1 = torch.ops.aten.logsumexp.default(logsumexp, [1], True)
    return (logsumexp_1,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a sequence of operations:
            - Matrix multiplication
            - Summation
            - Max
            - Average pooling
            - LogSumExp
            - LogSumExp
        """
        def __init__(self, in_features, out_features):
            super(Model, self).__init__()
            self.linear = nn.Linear(in_features, out_features)

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            Returns:
                torch.Tensor: Output tensor of shape (batch_size, 1).
            """
            x = self.linear(x)  # (batch_size, out_features)
            x = torch.sum(x, dim=1, keepdim=True) # (batch_size, 1)
            x = torch.max(x, dim=1, keepdim=True)[0] # (batch_size, 1)
            x = torch.mean(x, dim=1, keepdim=True) # (batch_size, 1)
            x = torch.logsumexp(x, dim=1, keepdim=True) # (batch_size, 1)
            x = torch.logsumexp(x, dim=1, keepdim=True) # (batch_size, 1)
            return x

    batch_size = 1024
    in_features  = 8192  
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