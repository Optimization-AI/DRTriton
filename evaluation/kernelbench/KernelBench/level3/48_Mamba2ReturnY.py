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
    _param_map = {'p_a': 'A', 'p_b': 'B', 'p_c': 'C'}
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
        'p_a'
        'p_b'
        'p_c'
        'x'
    """
    p_a = ph['p_a']
    p_b = ph['p_b']
    p_c = ph['p_c']
    x = ph['x']
    reshape = torch.ops.aten.reshape.default(x, [2048, 2, 64, 8, 64])
    reshape_1 = torch.ops.aten.reshape.default(p_a, [2048, 2, 64, 8])
    reshape_2 = torch.ops.aten.reshape.default(p_b, [2048, 2, 64, 8, 16])
    reshape_3 = torch.ops.aten.reshape.default(p_c, [2048, 2, 64, 8, 16])
    permute = torch.ops.aten.permute.default(reshape_1, [0, 3, 1, 2])
    cumsum = torch.ops.aten.cumsum.default(permute, -1)
    cumsum_1 = torch.ops.aten.cumsum.default(permute, -1)
    slice_1 = torch.ops.aten.slice.Tensor(cumsum_1, 3, 0, 9223372036854775807)
    unsqueeze = torch.ops.aten.unsqueeze.default(slice_1, 4)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(cumsum_1, 3)
    slice_2 = torch.ops.aten.slice.Tensor(unsqueeze_1, 4, 0, 9223372036854775807)
    sub = torch.ops.aten.sub.Tensor(unsqueeze, slice_2)
    ones = torch.ops.aten.ones.default([64, 64], dtype=torch.bool, device=device(type='cuda', index=0), pin_memory=False)
    tril = torch.ops.aten.tril.default(ones)
    bitwise_not = torch.ops.aten.bitwise_not.default(tril)
    masked_fill = torch.ops.aten.masked_fill.Scalar(sub, bitwise_not, -inf)
    exp = torch.ops.aten.exp.default(masked_fill)
    einsum = torch.ops.aten.einsum.default('bclhn,bcshn,bhcls,bcshp->bclhp', [reshape_3, reshape_2, exp, reshape])
    slice_3 = torch.ops.aten.slice.Tensor(cumsum, 0, 0, 9223372036854775807)
    slice_4 = torch.ops.aten.slice.Tensor(slice_3, 1, 0, 9223372036854775807)
    slice_5 = torch.ops.aten.slice.Tensor(slice_4, 2, 0, 9223372036854775807)
    slice_6 = torch.ops.aten.slice.Tensor(slice_5, 3, -1, 9223372036854775807)
    sub_1 = torch.ops.aten.sub.Tensor(slice_6, cumsum)
    exp_1 = torch.ops.aten.exp.default(sub_1)
    einsum_1 = torch.ops.aten.einsum.default('bclhn,bhcl,bclhp->bchpn', [reshape_2, exp_1, reshape])
    slice_7 = torch.ops.aten.slice.Tensor(einsum_1, 0, 0, 9223372036854775807)
    slice_8 = torch.ops.aten.slice.Tensor(slice_7, 1, 0, 1)
    zeros_like = torch.ops.aten.zeros_like.default(slice_8, pin_memory=False)
    cat = torch.ops.aten.cat.default([zeros_like, einsum_1], 1)
    slice_9 = torch.ops.aten.slice.Tensor(cumsum, 0, 0, 9223372036854775807)
    slice_10 = torch.ops.aten.slice.Tensor(slice_9, 1, 0, 9223372036854775807)
    slice_11 = torch.ops.aten.slice.Tensor(slice_10, 2, 0, 9223372036854775807)
    select = torch.ops.aten.select.int(slice_11, 3, -1)
    pad = torch.ops.aten.pad.default(select, [1, 0])
    cumsum_2 = torch.ops.aten.cumsum.default(pad, -1)
    slice_12 = torch.ops.aten.slice.Tensor(cumsum_2, 2, 0, 9223372036854775807)
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(slice_12, 3)
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(cumsum_2, 2)
    slice_13 = torch.ops.aten.slice.Tensor(unsqueeze_3, 3, 0, 9223372036854775807)
    sub_2 = torch.ops.aten.sub.Tensor(unsqueeze_2, slice_13)
    ones_1 = torch.ops.aten.ones.default([3, 3], dtype=torch.bool, device=device(type='cuda', index=0), pin_memory=False)
    tril_1 = torch.ops.aten.tril.default(ones_1)
    bitwise_not_1 = torch.ops.aten.bitwise_not.default(tril_1)
    masked_fill_1 = torch.ops.aten.masked_fill.Scalar(sub_2, bitwise_not_1, -inf)
    exp_2 = torch.ops.aten.exp.default(masked_fill_1)
    einsum_2 = torch.ops.aten.einsum.default('bhzc,bchpn->bzhpn', [exp_2, cat])
    slice_14 = torch.ops.aten.slice.Tensor(einsum_2, 0, 0, 9223372036854775807)
    slice_15 = torch.ops.aten.slice.Tensor(slice_14, 1, 0, -1)
    exp_3 = torch.ops.aten.exp.default(cumsum)
    einsum_3 = torch.ops.aten.einsum.default('bclhn,bchpn,bhcl->bclhp', [reshape_3, slice_15, exp_3])
    add = torch.ops.aten.add.Tensor(einsum, einsum_3)
    reshape_4 = torch.ops.aten.reshape.default(add, [2048, 128, 8, 64])
    return (reshape_4,)


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from einops import rearrange

    class Model(nn.Module):
        def __init__(self, batch_size, seq_length, n_heads, d_head, d_state, block_len=64):
            """
            Mamba Structured State Space model implementation for benchmarking.
        
            :param batch_size: Size of the batch
            :param seq_length: Length of the input sequence
            :param n_heads: Number of attention heads
            :param d_head: Dimension of each head
            :param d_state: Dimension of the state space
            :param block_len: Length of each block for chunked computation
            """
            super(Model, self).__init__()
        
            assert seq_length % block_len == 0, "Sequence length must be divisible by block length"
        
            self.batch_size = batch_size
            self.seq_length = seq_length
            self.n_heads = n_heads
            self.d_head = d_head
            self.d_state = d_state
            self.block_len = block_len
        
            # Initialize parameters
            self.A = nn.Parameter(torch.randn(batch_size, seq_length, n_heads))
            self.B = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
            self.C = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        
        def segsum(self, x):
            """Naive segment sum calculation."""
            T = x.size(-1)
            x_cumsum = torch.cumsum(x, dim=-1)
            x_segsum = x_cumsum[..., :, None] - x_cumsum[..., None, :]
            mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=0)
            x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
            return x_segsum
    
        def forward(self, X, initial_states=None):
            """
            Forward pass implementing the SSD operation.
        
            :param X: Input tensor of shape (batch, length, n_heads, d_head)
            :param initial_states: Optional initial states
            :return: Output tensor Y and final state
            """
            # Rearrange into blocks/chunks
            X_blocks, A_blocks, B_blocks, C_blocks = [
                rearrange(x, "b (c l) ... -> b c l ...", l=self.block_len)
                for x in (X, self.A, self.B, self.C)
            ]
        
            A_blocks = rearrange(A_blocks, "b c l h -> b h c l")
            A_cumsum = torch.cumsum(A_blocks, dim=-1)
        
            # 1. Compute diagonal block outputs
            L = torch.exp(self.segsum(A_blocks))
            Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", 
                                 C_blocks, B_blocks, L, X_blocks)
        
            # 2. Compute intra-chunk states
            decay_states = torch.exp((A_cumsum[:, :, :, -1:] - A_cumsum))
            states = torch.einsum("bclhn,bhcl,bclhp->bchpn", 
                                B_blocks, decay_states, X_blocks)
        
            # 3. Compute inter-chunk recurrence
            if initial_states is None:
                initial_states = torch.zeros_like(states[:, :1])
            states = torch.cat([initial_states, states], dim=1)
        
            decay_chunk = torch.exp(self.segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
            new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
            states = new_states[:, :-1]
        
            # 4. Compute state-to-output conversion
            state_decay_out = torch.exp(A_cumsum)
            Y_off = torch.einsum('bclhn,bchpn,bhcl->bclhp', 
                               C_blocks, states, state_decay_out)
        
            # Combine diagonal and off-diagonal terms
            Y = rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")
        
        
            return Y

    # Test parameters
    batch_size = 2048
    seq_length = 128
    n_heads = 8
    d_head = 64
    d_state = 16
    block_len = 64

    def get_inputs():
        return [torch.rand(batch_size, seq_length, n_heads, d_head)]

    def get_init_inputs():
        return [batch_size, seq_length, n_heads, d_head, d_state, block_len]


    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)