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
    _param_map = {'p_bn_weight': 'bn.weight', 'p_bn_bias': 'bn.bias'}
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
        'p_bn_weight'
        'p_bn_bias'
        'b_bn_running_mean'
        'b_bn_running_var'
        'b_bn_num_batches_tracked'
        'x'
    """
    p_bn_weight = ph['p_bn_weight']
    p_bn_bias = ph['p_bn_bias']
    b_bn_running_mean = ph['b_bn_running_mean']
    b_bn_running_var = ph['b_bn_running_var']
    b_bn_num_batches_tracked = ph['b_bn_num_batches_tracked']
    x = ph['x']
    add_ = torch.ops.aten.add_.Tensor(b_bn_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(x, p_bn_weight, p_bn_bias, b_bn_running_mean, b_bn_running_var, True, 0.1, 1e-05, True)
    return (batch_norm,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs Batch Normalization.
        """
        def __init__(self, num_features: int):
            """
            Initializes the BatchNorm layer.

            Args:
                num_features (int): Number of features in the input tensor.
            """
            super(Model, self).__init__()
            self.bn = nn.BatchNorm2d(num_features=num_features)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies Batch Normalization to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, num_features, *).

            Returns:
                torch.Tensor: Output tensor with Batch Normalization applied, same shape as input.
            """
            return self.bn(x)

    batch_size = 64
    features = 64
    dim1 = 512
    dim2 = 512

    def get_inputs():
        x = torch.rand(batch_size, features, dim1, dim2)
        return [x]

    def get_init_inputs():
        return [features]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)