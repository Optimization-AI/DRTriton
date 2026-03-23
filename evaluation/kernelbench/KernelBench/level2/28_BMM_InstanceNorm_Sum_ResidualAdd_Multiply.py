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
    _param_map = {'p_bmm_weight': 'bmm.weight', 'p_bmm_bias': 'bmm.bias'}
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
    ph['y'] = inputs[1]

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
        'p_bmm_weight'
        'p_bmm_bias'
        'x'
        'y'
    """
    p_bmm_weight = ph['p_bmm_weight']
    p_bmm_bias = ph['p_bmm_bias']
    x = ph['x']
    y = ph['y']
    linear = torch.ops.aten.linear.default(x, p_bmm_weight, p_bmm_bias)
    unsqueeze = torch.ops.aten.unsqueeze.default(linear, 1)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, 1)
    instance_norm = torch.ops.aten.instance_norm.default(unsqueeze_1, None, None, None, None, True, 0.1, 1e-05, True)
    squeeze = torch.ops.aten.squeeze.dim(instance_norm, 1)
    squeeze_1 = torch.ops.aten.squeeze.dim(squeeze, 1)
    add = torch.ops.aten.add.Tensor(squeeze_1, y)
    mul = torch.ops.aten.mul.Tensor(add, y)
    return (mul,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Model that performs a batch matrix multiplication, instance normalization, summation, residual addition, and multiplication.
        """
        def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
            super(Model, self).__init__()
            self.bmm = nn.Linear(in_features, out_features)
            self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)

        def forward(self, x, y):
            """
            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, in_features).
                y (torch.Tensor): Input tensor of shape (batch_size, out_features).

            Returns:
                torch.Tensor: Output tensor of shape (batch_size, out_features).
            """
            x = self.bmm(x)
            x = self.instance_norm(x.unsqueeze(1).unsqueeze(1)).squeeze(1).squeeze(1)
            x = x + y
            x = x * y
            return x

    batch_size = 1024  # Increased batch size
    in_features = 8192  # Increased input features
    out_features = 8192  # Increased output features

    def get_inputs():
        return [torch.rand(batch_size, in_features), torch.rand(batch_size, out_features)]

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