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
    cumsum = torch.ops.aten.cumsum.default(x, 1)
    return (cumsum,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A simple model that performs a cumulative sum (prefix sum) operation along a specified dimension.

        Parameters:
            dim (int): The dimension along which to perform the scan operation.
        """

        def __init__(self, dim):
            """
            Initialize the Scan model.

            Args:
                dim (int): The dimension along which to perform the cumulative sum.
            """
            super(Model, self).__init__()
            self.dim = dim

        def forward(self, x):
            """
            Forward pass for the Scan model, computing the cumulative sum along the specified dimension.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, *input_shape), where `*input_shape` 
                                  can vary depending on the use case.

            Returns:
                torch.Tensor: Tensor of the same shape as `x` after applying cumulative sum along `dim`.
            """
            return torch.cumsum(x, dim=self.dim)

    # Define input dimensions and parameters
    batch_size = 32768
    input_shape = (32768,)
    dim = 1

    def get_inputs():
        """
        Generates random inputs for testing the Scan model.

        Returns:
            list: A list containing a single randomly generated tensor with shape 
                  (batch_size, *input_shape).
        """
        return [torch.rand(batch_size, *input_shape)]

    def get_init_inputs():
        """
        Returns the initialization parameters for the Scan model.

        Returns:
            list: A list containing the `dim` parameter for model initialization.
        """
        return [dim]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)