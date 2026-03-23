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
    _param_map = {}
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
        'x'
    """
    x = ph['x']
    pow_1 = torch.ops.aten.pow.Tensor_Scalar(x, 2)
    mean = torch.ops.aten.mean.dim(pow_1, [1], True)
    add = torch.ops.aten.add.Tensor(mean, 1e-05)
    sqrt = torch.ops.aten.sqrt.default(add)
    div = torch.ops.aten.div.Tensor(x, sqrt)
    return (div,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        Simple model that performs RMS Normalization.
        """
        def __init__(self, num_features: int, eps: float = 1e-5):
            """
            Initializes the RMSNorm layer.

            Args:
                num_features (int): Number of features in the input tensor.
                eps (float, optional): A small value added to the denominator to avoid division by zero. Defaults to 1e-5.
            """
            super(Model, self).__init__()
            self.num_features = num_features
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Applies RMS Normalization to the input tensor.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, num_features, *).

            Returns:
                torch.Tensor: Output tensor with RMS Normalization applied, same shape as input.
            """
            # Calculate the RMS along the feature dimension
            rms = torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + self.eps)

            # Normalize the input by dividing by the RMS
            return x / rms

    batch_size = 112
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