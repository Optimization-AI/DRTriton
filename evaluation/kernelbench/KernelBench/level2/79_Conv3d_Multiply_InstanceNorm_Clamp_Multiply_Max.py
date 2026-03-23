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
    _param_map = {'p_multiplier': 'multiplier', 'p_conv_weight': 'conv.weight', 'p_conv_bias': 'conv.bias'}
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
        'p_multiplier'
        'p_conv_weight'
        'p_conv_bias'
        'x'
    """
    p_multiplier = ph['p_multiplier']
    p_conv_weight = ph['p_conv_weight']
    p_conv_bias = ph['p_conv_bias']
    x = ph['x']
    conv3d = torch.ops.aten.conv3d.default(x, p_conv_weight, p_conv_bias)
    mul = torch.ops.aten.mul.Tensor(conv3d, p_multiplier)
    instance_norm = torch.ops.aten.instance_norm.default(mul, None, None, None, None, True, 0.1, 1e-05, True)
    clamp = torch.ops.aten.clamp.default(instance_norm, -1.0, 1.0)
    mul_1 = torch.ops.aten.mul.Tensor(clamp, p_multiplier)
    max_1 = torch.ops.aten.max.dim(mul_1, 1)
    getitem = operator.getitem(max_1, 0)
    getitem_1 = operator.getitem(max_1, 1)
    return (getitem,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        """
        A 3D convolutional layer followed by multiplication, instance normalization, clamping, multiplication, and a max operation.
        """
        def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
            super(Model, self).__init__()
            self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
            self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
            self.instance_norm = nn.InstanceNorm3d(out_channels)
            self.clamp_min = clamp_min
            self.clamp_max = clamp_max

        def forward(self, x):
            x = self.conv(x)
            x = x * self.multiplier
            x = self.instance_norm(x)
            x = torch.clamp(x, self.clamp_min, self.clamp_max)
            x = x * self.multiplier
            x = torch.max(x, dim=1)[0]
            return x

    batch_size = 128
    in_channels = 3
    out_channels = 16
    depth, height, width = 16, 32, 32
    kernel_size = 3
    multiplier_shape = (out_channels, 1, 1, 1)
    clamp_min = -1.0
    clamp_max = 1.0

    def get_inputs():
        return [torch.rand(batch_size, in_channels, depth, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)