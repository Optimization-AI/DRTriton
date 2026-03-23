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
    _param_map = {'p_attn_in_proj_weight': 'attn.in_proj_weight', 'p_attn_in_proj_bias': 'attn.in_proj_bias', 'p_attn_out_proj_weight': 'attn.out_proj.weight', 'p_attn_out_proj_bias': 'attn.out_proj.bias', 'p_norm_weight': 'norm.weight', 'p_norm_bias': 'norm.bias'}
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
        'p_attn_in_proj_weight'
        'p_attn_in_proj_bias'
        'p_attn_out_proj_weight'
        'p_attn_out_proj_bias'
        'p_norm_weight'
        'p_norm_bias'
        'x'
    """
    p_attn_in_proj_weight = ph['p_attn_in_proj_weight']
    p_attn_in_proj_bias = ph['p_attn_in_proj_bias']
    p_attn_out_proj_weight = ph['p_attn_out_proj_weight']
    p_attn_out_proj_bias = ph['p_attn_out_proj_bias']
    p_norm_weight = ph['p_norm_weight']
    p_norm_bias = ph['p_norm_bias']
    x = ph['x']
    view = torch.ops.aten.view.default(x, [2, 128, 16384])
    permute = torch.ops.aten.permute.default(view, [2, 0, 1])
    linear = torch.ops.aten.linear.default(permute, p_attn_in_proj_weight, p_attn_in_proj_bias)
    unflatten = torch.ops.aten.unflatten.int(linear, -1, [3, 128])
    unsqueeze = torch.ops.aten.unsqueeze.default(unflatten, 0)
    transpose = torch.ops.aten.transpose.int(unsqueeze, 0, -2)
    squeeze = torch.ops.aten.squeeze.dim(transpose, -2)
    contiguous = torch.ops.aten.contiguous.default(squeeze)
    select = torch.ops.aten.select.int(contiguous, 0, 0)
    select_1 = torch.ops.aten.select.int(contiguous, 0, 1)
    select_2 = torch.ops.aten.select.int(contiguous, 0, 2)
    view_1 = torch.ops.aten.view.default(select, [16384, 8, 32])
    transpose_1 = torch.ops.aten.transpose.int(view_1, 0, 1)
    view_2 = torch.ops.aten.view.default(select_1, [16384, 8, 32])
    transpose_2 = torch.ops.aten.transpose.int(view_2, 0, 1)
    view_3 = torch.ops.aten.view.default(select_2, [16384, 8, 32])
    transpose_3 = torch.ops.aten.transpose.int(view_3, 0, 1)
    mul = torch.ops.aten.mul.Tensor(transpose_1, 0.1767766952966369)
    transpose_4 = torch.ops.aten.transpose.int(transpose_2, -2, -1)
    bmm = torch.ops.aten.bmm.default(mul, transpose_4)
    softmax = torch.ops.aten.softmax.int(bmm, -1)
    bmm_1 = torch.ops.aten.bmm.default(softmax, transpose_3)
    transpose_5 = torch.ops.aten.transpose.int(bmm_1, 0, 1)
    contiguous_1 = torch.ops.aten.contiguous.default(transpose_5)
    view_4 = torch.ops.aten.view.default(contiguous_1, [32768, 128])
    linear_1 = torch.ops.aten.linear.default(view_4, p_attn_out_proj_weight, p_attn_out_proj_bias)
    view_5 = torch.ops.aten.view.default(linear_1, [16384, 2, 128])
    view_6 = torch.ops.aten.view.default(softmax, [2, 4, 16384, 16384])
    mean = torch.ops.aten.mean.dim(view_6, [1])
    add = torch.ops.aten.add.Tensor(view_5, permute)
    layer_norm = torch.ops.aten.layer_norm.default(add, [128], p_norm_weight, p_norm_bias)
    permute_1 = torch.ops.aten.permute.default(layer_norm, [1, 2, 0])
    view_7 = torch.ops.aten.view.default(permute_1, [2, 128, 128, 128])
    return (view_7,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Model(nn.Module):
        def __init__(self, embed_dim, num_heads):
            """
            Attention Block using Multihead Self-Attention.
            :param embed_dim: Embedding dimension (the number of channels)
            :param num_heads: Number of attention heads
            """
            super(Model, self).__init__()
            self.attn = nn.MultiheadAttention(embed_dim, num_heads)
            self.norm = nn.LayerNorm(embed_dim)

        def forward(self, x):
            """
            Forward pass of the AttentionBlock.
            :param x: Input tensor of shape (B, C, H, W)
            :return: Output tensor of the same shape (B, C, H, W)
            """
            B, C, H, W = x.shape
            x = x.view(B, C, H * W).permute(2, 0, 1)  # (seq_len, batch_size, embed_dim)
            attn_output, _ = self.attn(x, x, x)
            x = self.norm(attn_output + x)  # (seq_len, batch_size, embed_dim)
            x = x.permute(1, 2, 0).view(B, C, H, W)
            return x

    embed_dim = 128
    num_heads = 4
    batch_size = 2
    num_channels = embed_dim
    image_height = 128
    image_width = 128

    def get_inputs():
        return [torch.rand(batch_size, num_channels, image_height, image_width)]

    def get_init_inputs():
        return [embed_dim, num_heads]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)