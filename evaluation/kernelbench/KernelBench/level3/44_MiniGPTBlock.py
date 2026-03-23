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
    _param_map = {'p_ln_1_weight': 'ln_1.weight', 'p_ln_1_bias': 'ln_1.bias', 'p_attn_c_attn_weight': 'attn.c_attn.weight', 'p_attn_c_attn_bias': 'attn.c_attn.bias', 'p_attn_c_proj_weight': 'attn.c_proj.weight', 'p_attn_c_proj_bias': 'attn.c_proj.bias', 'p_ln_2_weight': 'ln_2.weight', 'p_ln_2_bias': 'ln_2.bias', 'p_mlpf___closure___0_cell_contents_c_fc_weight': 'mlp.c_fc.weight', 'p_mlpf___closure___0_cell_contents_c_fc_bias': 'mlp.c_fc.bias', 'p_mlpf___closure___0_cell_contents_c_proj_weight': 'mlp.c_proj.weight', 'p_mlpf___closure___0_cell_contents_c_proj_bias': 'mlp.c_proj.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_attn_bias': 'attn.bias'}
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
        'p_ln_1_weight'
        'p_ln_1_bias'
        'p_attn_c_attn_weight'
        'p_attn_c_attn_bias'
        'p_attn_c_proj_weight'
        'p_attn_c_proj_bias'
        'p_ln_2_weight'
        'p_ln_2_bias'
        'p_mlpf___closure___0_cell_contents_c_fc_weight'
        'p_mlpf___closure___0_cell_contents_c_fc_bias'
        'p_mlpf___closure___0_cell_contents_c_proj_weight'
        'p_mlpf___closure___0_cell_contents_c_proj_bias'
        'b_attn_bias'
        'x'
    """
    p_ln_1_weight = ph['p_ln_1_weight']
    p_ln_1_bias = ph['p_ln_1_bias']
    p_attn_c_attn_weight = ph['p_attn_c_attn_weight']
    p_attn_c_attn_bias = ph['p_attn_c_attn_bias']
    p_attn_c_proj_weight = ph['p_attn_c_proj_weight']
    p_attn_c_proj_bias = ph['p_attn_c_proj_bias']
    p_ln_2_weight = ph['p_ln_2_weight']
    p_ln_2_bias = ph['p_ln_2_bias']
    p_mlpf___closure___0_cell_contents_c_fc_weight = ph['p_mlpf___closure___0_cell_contents_c_fc_weight']
    p_mlpf___closure___0_cell_contents_c_fc_bias = ph['p_mlpf___closure___0_cell_contents_c_fc_bias']
    p_mlpf___closure___0_cell_contents_c_proj_weight = ph['p_mlpf___closure___0_cell_contents_c_proj_weight']
    p_mlpf___closure___0_cell_contents_c_proj_bias = ph['p_mlpf___closure___0_cell_contents_c_proj_bias']
    b_attn_bias = ph['b_attn_bias']
    x = ph['x']
    layer_norm = torch.ops.aten.layer_norm.default(x, [768], p_ln_1_weight, p_ln_1_bias)
    linear = torch.ops.aten.linear.default(layer_norm, p_attn_c_attn_weight, p_attn_c_attn_bias)
    split = torch.ops.aten.split.Tensor(linear, 768, 2)
    getitem = operator.getitem(split, 0)
    getitem_1 = operator.getitem(split, 1)
    getitem_2 = operator.getitem(split, 2)
    view = torch.ops.aten.view.default(getitem_1, [128, 512, 8, 96])
    transpose = torch.ops.aten.transpose.int(view, 1, 2)
    view_1 = torch.ops.aten.view.default(getitem, [128, 512, 8, 96])
    transpose_1 = torch.ops.aten.transpose.int(view_1, 1, 2)
    view_2 = torch.ops.aten.view.default(getitem_2, [128, 512, 8, 96])
    transpose_2 = torch.ops.aten.transpose.int(view_2, 1, 2)
    transpose_3 = torch.ops.aten.transpose.int(transpose, -2, -1)
    matmul = torch.ops.aten.matmul.default(transpose_1, transpose_3)
    mul = torch.ops.aten.mul.Tensor(matmul, 0.10206207261596577)
    slice_1 = torch.ops.aten.slice.Tensor(b_attn_bias, 0, 0, 9223372036854775807)
    slice_2 = torch.ops.aten.slice.Tensor(slice_1, 1, 0, 9223372036854775807)
    slice_3 = torch.ops.aten.slice.Tensor(slice_2, 2, 0, 512)
    slice_4 = torch.ops.aten.slice.Tensor(slice_3, 3, 0, 512)
    eq = torch.ops.aten.eq.Scalar(slice_4, 0)
    masked_fill = torch.ops.aten.masked_fill.Scalar(mul, eq, -inf)
    softmax = torch.ops.aten.softmax.int(masked_fill, -1)
    dropout = torch.ops.aten.dropout.default(softmax, 0.0, True)
    matmul_1 = torch.ops.aten.matmul.default(dropout, transpose_2)
    transpose_4 = torch.ops.aten.transpose.int(matmul_1, 1, 2)
    contiguous = torch.ops.aten.contiguous.default(transpose_4)
    view_3 = torch.ops.aten.view.default(contiguous, [128, 512, 768])
    linear_1 = torch.ops.aten.linear.default(view_3, p_attn_c_proj_weight, p_attn_c_proj_bias)
    dropout_1 = torch.ops.aten.dropout.default(linear_1, 0.0, True)
    add = torch.ops.aten.add.Tensor(x, dropout_1)
    layer_norm_1 = torch.ops.aten.layer_norm.default(add, [768], p_ln_2_weight, p_ln_2_bias)
    linear_2 = torch.ops.aten.linear.default(layer_norm_1, p_mlpf___closure___0_cell_contents_c_fc_weight, p_mlpf___closure___0_cell_contents_c_fc_bias)
    mul_1 = torch.ops.aten.mul.Tensor(linear_2, 0.5)
    pow_1 = torch.ops.aten.pow.Tensor_Scalar(linear_2, 3.0)
    mul_2 = torch.ops.aten.mul.Tensor(pow_1, 0.044715)
    add_1 = torch.ops.aten.add.Tensor(linear_2, mul_2)
    mul_3 = torch.ops.aten.mul.Tensor(add_1, 0.7978845608028654)
    tanh = torch.ops.aten.tanh.default(mul_3)
    add_2 = torch.ops.aten.add.Tensor(tanh, 1.0)
    mul_4 = torch.ops.aten.mul.Tensor(mul_1, add_2)
    linear_3 = torch.ops.aten.linear.default(mul_4, p_mlpf___closure___0_cell_contents_c_proj_weight, p_mlpf___closure___0_cell_contents_c_proj_bias)
    dropout_2 = torch.ops.aten.dropout.default(linear_3, 0.0, True)
    add_3 = torch.ops.aten.add.Tensor(add, dropout_2)
    return (add_3,)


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

    class CausalSelfAttention(nn.Module):
        """
        A vanilla multi-head masked self-attention layer with a projection at the end.
        It is possible to use torch.nn.MultiheadAttention here but I am including an
        explicit implementation here to show that there is nothing too scary here.
        """

        def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
            super().__init__()
            assert n_embd % n_head == 0
            # key, query, value projections for all heads, but in a batch
            self.c_attn = nn.Linear(n_embd, 3 * n_embd)
            # output projection
            self.c_proj = nn.Linear(n_embd, n_embd)
            # regularization
            self.attn_dropout = nn.Dropout(attn_pdrop)
            self.resid_dropout = nn.Dropout(resid_pdrop)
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
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
            y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

            # output projection
            y = self.resid_dropout(self.c_proj(y))
            return y
    
    class Model(nn.Module):
        """ an unassuming Transformer block """

        def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
            super().__init__()
            self.ln_1 = nn.LayerNorm(n_embd)
            self.attn = CausalSelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
            self.ln_2 = nn.LayerNorm(n_embd)
            self.mlp = nn.ModuleDict(dict(
                c_fc    = nn.Linear(n_embd, 4 * n_embd),
                c_proj  = nn.Linear(4 * n_embd, n_embd),
                act     = NewGELU(),
                dropout = nn.Dropout(resid_pdrop),
            ))
            m = self.mlp
            self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x)))) # MLP forward

        def forward(self, x):
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlpf(self.ln_2(x))
            return x

    batch_size = 128
    max_seqlen = 1024
    seq_len = 512
    n_embd = 768
    n_head = 8
    attn_pdrop = 0.0
    resid_pdrop = 0.0

    def get_inputs():
        return [torch.rand(batch_size, seq_len, n_embd)]

    def get_init_inputs():
        return [n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen]

    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)