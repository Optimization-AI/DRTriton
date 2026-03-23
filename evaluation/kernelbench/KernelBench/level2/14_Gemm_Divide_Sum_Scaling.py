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
    _param_map = {'p_weight': 'weight'}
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
        'p_weight'
        'x'
    """
    p_weight = ph['p_weight']
    x = ph['x']
    numpy_t = torch.ops.aten.numpy_T.default(p_weight)
    matmul = torch.ops.aten.matmul.default(x, numpy_t)
    div = torch.ops.aten.div.Tensor(matmul, 2)
    sum_1 = torch.ops.aten.sum.dim_IntList(div, [1], True)
    mul = torch.ops.aten.mul.Tensor(sum_1, 1.5)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a matrix multiplication, division, summation, and scaling.
        """
        def __init__(self, input_size, hidden_size, scaling_factor):
            super(Model, self).__init__()
            self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
            self.scaling_factor = scaling_factor

        def forward(self, x):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, input_size).
            Returns:
                torch.Tensor: Output tensor of shape (batch_size, hidden_size).
            """
            x = torch.matmul(x, self.weight.T)  # Gemm
            x = x / 2  # Divide
            x = torch.sum(x, dim=1, keepdim=True) # Sum
            x = x * self.scaling_factor  # Scaling
            return x


    batch_size   = 1024  
    input_size   = 8192  
    hidden_size  = 8192 
    scaling_factor = 1.5

    def get_inputs():
        return [torch.rand(batch_size, input_size)]

    def get_init_inputs():
        return [input_size, hidden_size, scaling_factor]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)