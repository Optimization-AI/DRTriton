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
    _param_map = {'p_c_attn_weight': 'c_attn.weight', 'p_c_attn_bias': 'c_attn.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_bias': 'bias'}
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
        'p_c_attn_weight'
        'p_c_attn_bias'
        'b_bias'
        'x'
    """
    p_c_attn_weight = ph['p_c_attn_weight']
    p_c_attn_bias = ph['p_c_attn_bias']
    b_bias = ph['b_bias']
    x = ph['x']
    linear = torch.ops.aten.linear.default(x, p_c_attn_weight, p_c_attn_bias)
    split = torch.ops.aten.split.Tensor(linear, 768, 2)
    getitem = operator.getitem(split, 0)
    getitem_1 = operator.getitem(split, 1)
    getitem_2 = operator.getitem(split, 2)
    view = torch.ops.aten.view.default(getitem_1, [16, 1024, 12, 64])
    transpose = torch.ops.aten.transpose.int(view, 1, 2)
    view_1 = torch.ops.aten.view.default(getitem, [16, 1024, 12, 64])
    transpose_1 = torch.ops.aten.transpose.int(view_1, 1, 2)
    view_2 = torch.ops.aten.view.default(getitem_2, [16, 1024, 12, 64])
    transpose_2 = torch.ops.aten.transpose.int(view_2, 1, 2)
    transpose_3 = torch.ops.aten.transpose.int(transpose, -2, -1)
    matmul = torch.ops.aten.matmul.default(transpose_1, transpose_3)
    mul = torch.ops.aten.mul.Tensor(matmul, 0.125)
    slice_1 = torch.ops.aten.slice.Tensor(b_bias, 0, 0, 9223372036854775807)
    slice_2 = torch.ops.aten.slice.Tensor(slice_1, 1, 0, 9223372036854775807)
    eq = torch.ops.aten.eq.Scalar(slice_2, 0)
    masked_fill = torch.ops.aten.masked_fill.Scalar(mul, eq, -inf)
    relu = torch.ops.aten.relu.default(masked_fill)
    matmul_1 = torch.ops.aten.matmul.default(relu, transpose_2)
    transpose_4 = torch.ops.aten.transpose.int(matmul_1, 1, 2)
    contiguous = torch.ops.aten.contiguous.default(transpose_4)
    view_3 = torch.ops.aten.view.default(contiguous, [16, 1024, 768])
    return (view_3,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math

    # From https://github.com/karpathy/minGPT/blob/master/mingpt/model.py

    class NewGELU(nn.Module):
        """
        Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
        Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
        """
        def __init__(self):
            super(NewGELU, self).__init__()
    
        def forward(self, x):
            return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))

    class Model(nn.Module):
        """
        A multi-head masked self-attention layer with a projection at the end that uses ReLU instead of Softmax.
        It is possible to use torch.nn.MultiheadAttention here but I am including an
        explicit implementation here to show that there is nothing too scary here.
        """

        def __init__(self, n_embd, n_head, max_seqlen):
            super().__init__()
            assert n_embd % n_head == 0
            # key, query, value projections for all heads, but in a batch
            self.c_attn = nn.Linear(n_embd, 3 * n_embd)
            # output projection
            self.c_proj = nn.Linear(n_embd, n_embd)
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(max_seqlen, max_seqlen))
                                         .view(1, 1, max_seqlen, max_seqlen))
            self.n_head = n_head
            self.n_embd = n_embd

        def forward(self, x):
            B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

            # calculate query, key, values for all heads in batch and move head forward to be the batch dim
            q, k ,v  = self.c_attn(x).split(self.n_embd, dim=2)
            k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
            q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
            v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

            # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.relu(att)

            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
            y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

            return y

    batch_size = 16
    max_seqlen = 1024
    n_embd = 768  # Hidden dimension, typical for BERT-base size
    n_head = 12   # Number of attention heads, typical for BERT-base size

    def get_inputs():
        return [torch.rand(batch_size, max_seqlen, n_embd)]

    def get_init_inputs():
        return [n_embd, n_head, max_seqlen]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)