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
    _param_map = {'p_clusters': 'clusters', 'p_clusters2': 'clusters2', 'p_batch_norm_weight': 'batch_norm.weight', 'p_batch_norm_bias': 'batch_norm.bias'}
    _params = dict(model.named_parameters(remove_duplicate=False))
    for ph_name, target in _param_map.items():
        ph[ph_name] = _params[target]

    # ── buffers ─────────────────────────────────────────────────
    _buffer_map = {'b_batch_norm_running_mean': 'batch_norm.running_mean', 'b_batch_norm_running_var': 'batch_norm.running_var', 'b_batch_norm_num_batches_tracked': 'batch_norm.num_batches_tracked'}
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
        'p_clusters'
        'p_clusters2'
        'p_batch_norm_weight'
        'p_batch_norm_bias'
        'b_batch_norm_running_mean'
        'b_batch_norm_running_var'
        'b_batch_norm_num_batches_tracked'
        'x'
    """
    p_clusters = ph['p_clusters']
    p_clusters2 = ph['p_clusters2']
    p_batch_norm_weight = ph['p_batch_norm_weight']
    p_batch_norm_bias = ph['p_batch_norm_bias']
    b_batch_norm_running_mean = ph['b_batch_norm_running_mean']
    b_batch_norm_running_var = ph['b_batch_norm_running_var']
    b_batch_norm_num_batches_tracked = ph['b_batch_norm_num_batches_tracked']
    x = ph['x']
    view = torch.ops.aten.view.default(x, [-1, 512])
    matmul = torch.ops.aten.matmul.default(view, p_clusters)
    add_ = torch.ops.aten.add_.Tensor(b_batch_norm_num_batches_tracked, 1)
    batch_norm = torch.ops.aten.batch_norm.default(matmul, p_batch_norm_weight, p_batch_norm_bias, b_batch_norm_running_mean, b_batch_norm_running_var, True, 0.1, 1e-05, True)
    softmax = torch.ops.aten.softmax.int(batch_norm, 1)
    slice_1 = torch.ops.aten.slice.Tensor(softmax, 0, 0, 9223372036854775807)
    slice_2 = torch.ops.aten.slice.Tensor(slice_1, 1, 0, 32)
    view_1 = torch.ops.aten.view.default(slice_2, [-1, 100, 32])
    sum_1 = torch.ops.aten.sum.dim_IntList(view_1, [1], True)
    mul = torch.ops.aten.mul.Tensor(sum_1, p_clusters2)
    transpose = torch.ops.aten.transpose.int(view_1, 1, 2)
    view_2 = torch.ops.aten.view.default(view, [-1, 100, 512])
    matmul_1 = torch.ops.aten.matmul.default(transpose, view_2)
    transpose_1 = torch.ops.aten.transpose.int(matmul_1, 1, 2)
    sub = torch.ops.aten.sub.Tensor(transpose_1, mul)
    linalg_vector_norm = torch.ops.aten.linalg_vector_norm.default(sub, 2.0, [1], True)
    clamp_min = torch.ops.aten.clamp_min.default(linalg_vector_norm, 1e-12)
    expand_as = torch.ops.aten.expand_as.default(clamp_min, sub)
    div = torch.ops.aten.div.Tensor(sub, expand_as)
    reshape = torch.ops.aten.reshape.default(div, [-1, 16384])
    linalg_vector_norm_1 = torch.ops.aten.linalg_vector_norm.default(reshape, 2.0, [1], True)
    clamp_min_1 = torch.ops.aten.clamp_min.default(linalg_vector_norm_1, 1e-12)
    expand_as_1 = torch.ops.aten.expand_as.default(clamp_min_1, reshape)
    div_1 = torch.ops.aten.div.Tensor(reshape, expand_as_1)
    return (div_1,)


if __name__ == "__main__":
    # Copyright 2018 Antoine Miech All Rights Reserved.
    #
    # Licensed under the Apache License, Version 2.0 (the "License");
    # you may not use this file except in compliance with the License.
    # You may obtain a copy of the License at
    #
    #      http://www.apache.org/licenses/LICENSE-2.0
    #
    # Unless required by applicable law or agreed to in writing, software
    # distributed under the License is distributed on an "AS-IS" BASIS,
    # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    # See the License for the specific language governing permissions and
    # limitations under the License.

    """
    Code modified from here
    https://github.com/albanie/collaborative-experts/blob/master/model/net_vlad.py
    """


    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch as th


    class Model(nn.Module):
        def __init__(self, cluster_size, feature_size, ghost_clusters):
            super(Model, self).__init__()

            self.feature_size = feature_size
            self.cluster_size = cluster_size
            self.ghost_clusters = ghost_clusters

            init_sc = (1 / math.sqrt(feature_size))
            clusters = cluster_size + ghost_clusters

            # The `clusters` weights are the `(w,b)` in the paper
            self.clusters = nn.Parameter(init_sc * th.randn(feature_size, clusters))
            self.batch_norm = nn.BatchNorm1d(clusters)
            # The `clusters2` weights are the visual words `c_k` in the paper
            self.clusters2 = nn.Parameter(init_sc * th.randn(1, feature_size, cluster_size))
            self.out_dim = self.cluster_size * feature_size

        def forward(self, x, mask=None):
            """Aggregates feature maps into a fixed size representation.  In the following
            notation, B = batch_size, N = num_features, K = num_clusters, D = feature_size.

            Args:
                x (th.Tensor): B x N x D

            Returns:
                (th.Tensor): B x DK
            """
            max_sample = x.size()[1]
            x = x.view(-1, self.feature_size)  # B x N x D -> BN x D

            if x.device != self.clusters.device:
                msg = f"x.device {x.device} != cluster.device {self.clusters.device}"
                raise ValueError(msg)

            assignment = th.matmul(x, self.clusters)  # (BN x D) x (D x (K+G)) -> BN x (K+G)
            assignment = self.batch_norm(assignment)

            assignment = F.softmax(assignment, dim=1)  # BN x (K+G) -> BN x (K+G)
            # remove ghost assigments
            assignment = assignment[:, :self.cluster_size]
            assignment = assignment.view(-1, max_sample, self.cluster_size)  # -> B x N x K
            a_sum = th.sum(assignment, dim=1, keepdim=True)  # B x N x K -> B x 1 x K
            a = a_sum * self.clusters2

            assignment = assignment.transpose(1, 2)  # B x N x K -> B x K x N

            x = x.view(-1, max_sample, self.feature_size)  # BN x D -> B x N x D
            vlad = th.matmul(assignment, x)  # (B x K x N) x (B x N x D) -> B x K x D
            vlad = vlad.transpose(1, 2)  # -> B x D x K
            vlad = vlad - a

            # L2 intra norm
            vlad = F.normalize(vlad)

            # flattening + L2 norm
            vlad = vlad.reshape(-1, self.cluster_size * self.feature_size)  # -> B x DK
            vlad = F.normalize(vlad)
            return vlad  # B x DK

    batch_size = 2048
    num_features = 100
    num_clusters = 32
    feature_size = 512
    ghost_clusters = 16

    def get_inputs():
      return [torch.rand(batch_size, num_features, feature_size)]

    def get_init_inputs():
      return [num_clusters, feature_size, ghost_clusters]


    model = Model(*get_init_inputs()).cuda()
    inputs = get_inputs()
    inputs = [x.cuda() for x in inputs]
    ph = get_placeholders(model, *inputs)
    a, = graph_forward(ph)
    b  = model(*inputs)
    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()
    print(relative_error)