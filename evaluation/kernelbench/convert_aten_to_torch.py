"""
Convert aten-style ops in fused_operator bodies to their torch equivalents.

The mapping covers every aten op observed in the kernelbench dataset.
Each entry is:
    aten_op_string -> (replacement_template, num_args_consumed_from_call)

For ops that need special handling (getitem, inplace variants, etc.) we use
regex-based rewrite rules.

Usage:
    python convert_aten_to_torch.py \
        --input_file  subproblems.jsonl \
        --output_file subproblems_torch.jsonl
"""

import re
import ast
import json
import argparse
from pathlib import Path


# ── Mapping: aten op string -> torch replacement ─────────────────────────────
#
# Value is either:
#   str  — simple function replacement, e.g. "torch.add"
#   None — handled by a special rewrite rule below
#
# The rewriter replaces:
#   result = torch.ops.aten.FOO.VARIANT(args...)
# with:
#   result = REPLACEMENT(args...)
# adjusting arg order / syntax where needed via special rules.

ATEN_TO_TORCH: dict[str, str | None] = {
    # ── elementwise binary ────────────────────────────────────────────────────
    "torch.ops.aten.add.Tensor":            "torch.add",
    "torch.ops.aten.add_.Tensor":           "torch.add",   # inplace → regular add
    "torch.ops.aten.mul.Tensor":            "torch.mul",
    "torch.ops.aten.mul_.Tensor":           "torch.mul",   # inplace → regular mul
    "torch.ops.aten.multiply.Tensor":       "torch.mul",
    "torch.ops.aten.sub.Tensor":            "torch.sub",
    "torch.ops.aten.div.Tensor":            "torch.div",
    "torch.ops.aten.gt.Tensor":             None,          # → torch.gt + .to(float32)
    "torch.ops.aten.min.other":             "torch.minimum",

    # ── unary elementwise ─────────────────────────────────────────────────────
    "torch.ops.aten.relu.default":          "torch.relu",
    "torch.ops.aten.relu_.default":         "torch.relu",  # inplace → regular
    "torch.ops.aten.sigmoid.default":       "torch.sigmoid",
    "torch.ops.aten.tanh.default":          "torch.tanh",
    "torch.ops.aten.gelu.default":          "torch.nn.functional.gelu",
    "torch.ops.aten.selu.default":          "torch.selu",
    "torch.ops.aten.elu.default":           "torch.nn.functional.elu",
    "torch.ops.aten.leaky_relu.default":    "torch.nn.functional.leaky_relu",
    "torch.ops.aten.hardtanh.default":      "torch.nn.functional.hardtanh",
    "torch.ops.aten.hardtanh_.default":     "torch.nn.functional.hardtanh",  # inplace
    "torch.ops.aten.hardsigmoid.default":   "torch.nn.functional.hardsigmoid",
    "torch.ops.aten.hardswish.default":     "torch.nn.functional.hardswish",
    "torch.ops.aten.mish.default":          "torch.nn.functional.mish",
    "torch.ops.aten.softplus.default":      "torch.nn.functional.softplus",
    "torch.ops.aten.exp.default":           None,          # clamp + exp
    "torch.ops.aten.log.default":           None,          # clamp + log
    "torch.ops.aten.sqrt.default":          None,          # clamp + sqrt
    "torch.ops.aten.abs.default":           "torch.abs",
    "torch.ops.aten.pow.Tensor_Scalar":     "torch.pow",
    "torch.ops.aten.clamp.default":         "torch.clamp",
    "torch.ops.aten.clamp.Tensor":          "torch.clamp",
    "torch.ops.aten.clamp_min.default":     "torch.clamp_min",
    "torch.ops.aten.rsub.Scalar":           None,          # scalar - tensor
    "torch.ops.aten.numpy_T.default":       None,          # tensor.T
    "torch.ops.aten.triu.default":          "torch.triu",
    "torch.ops.aten.tril.default":          "torch.tril",
    "torch.ops.aten.bitwise_not.default":   None,          # cast bool + bitwise_not + float
    "torch.ops.aten.eq.Scalar":             None,          # .eq(val) + float

    # ── reductions ────────────────────────────────────────────────────────────
    "torch.ops.aten.mean.default":          "torch.mean",
    "torch.ops.aten.mean.dim":              "torch.mean",
    "torch.ops.aten.sum.dim_IntList":       "torch.sum",
    "torch.ops.aten.max.dim":              None,           # returns (values, indices)
    "torch.ops.aten.min.dim":              None,           # returns (values, indices)
    "torch.ops.aten.argmax.default":        "torch.argmax",
    "torch.ops.aten.argmin.default":        "torch.argmin",
    "torch.ops.aten.logsumexp.default":     "torch.logsumexp",
    "torch.ops.aten.linalg_vector_norm.default": None,     # torch.linalg.vector_norm
    "torch.ops.aten.all.dim":              None,           # torch.all + float

    # ── softmax / norm ────────────────────────────────────────────────────────
    "torch.ops.aten.softmax.int":           "torch.softmax",
    "torch.ops.aten.log_softmax.int":       "torch.log_softmax",
    "torch.ops.aten.layer_norm.default":    "torch.nn.functional.layer_norm",
    "torch.ops.aten.batch_norm.default":    None,          # torch.nn.functional.batch_norm
    "torch.ops.aten.instance_norm.default": None,          # torch.nn.functional.instance_norm
    "torch.ops.aten.group_norm.default":    "torch.nn.functional.group_norm",

    # ── linear algebra ────────────────────────────────────────────────────────
    "torch.ops.aten.linear.default":        "torch.nn.functional.linear",
    "torch.ops.aten.matmul.default":        "torch.matmul",
    "torch.ops.aten.addmm.default":         "torch.addmm",
    "torch.ops.aten.bmm.default":           "torch.bmm",
    "torch.ops.aten.einsum.default":        "torch.einsum",
    "torch.ops.aten.diag.default":          "torch.diag",

    # ── convolution ───────────────────────────────────────────────────────────
    "torch.ops.aten.conv1d.default":            "torch.nn.functional.conv1d",
    "torch.ops.aten.conv2d.default":            "torch.nn.functional.conv2d",
    "torch.ops.aten.conv3d.default":            "torch.nn.functional.conv3d",
    "torch.ops.aten.conv_transpose1d.default":  "torch.nn.functional.conv_transpose1d",
    "torch.ops.aten.conv_transpose2d.input":    "torch.nn.functional.conv_transpose2d",
    "torch.ops.aten.conv_transpose3d.input":    "torch.nn.functional.conv_transpose3d",

    # ── pooling ───────────────────────────────────────────────────────────────
    "torch.ops.aten.avg_pool1d.default":        "torch.nn.functional.avg_pool1d",
    "torch.ops.aten.avg_pool2d.default":        "torch.nn.functional.avg_pool2d",
    "torch.ops.aten.avg_pool3d.default":        "torch.nn.functional.avg_pool3d",
    "torch.ops.aten.max_pool1d.default":        "torch.nn.functional.max_pool1d",
    "torch.ops.aten.max_pool2d.default":        "torch.nn.functional.max_pool2d",
    "torch.ops.aten.max_pool3d.default":        "torch.nn.functional.max_pool3d",
    "torch.ops.aten.adaptive_avg_pool1d.default": "torch.nn.functional.adaptive_avg_pool1d",
    "torch.ops.aten.adaptive_avg_pool2d.default": "torch.nn.functional.adaptive_avg_pool2d",
    "torch.ops.aten.adaptive_avg_pool3d.default": "torch.nn.functional.adaptive_avg_pool3d",

    # ── shape / view ──────────────────────────────────────────────────────────
    "torch.ops.aten.view.default":          None,          # tensor.view(shape)
    "torch.ops.aten.reshape.default":       "torch.reshape",
    "torch.ops.aten.permute.default":       "torch.permute",
    "torch.ops.aten.transpose.int":         "torch.transpose",
    "torch.ops.aten.select.int":            "torch.select",
    "torch.ops.aten.slice.Tensor":          None,          # tensor[..., s:e, ...]
    "torch.ops.aten.squeeze.dim":           "torch.squeeze",
    "torch.ops.aten.unsqueeze.default":     "torch.unsqueeze",
    "torch.ops.aten.flatten.using_ints":    "torch.flatten",
    "torch.ops.aten.unflatten.int":         "torch.unflatten",
    "torch.ops.aten.expand.default":        None,          # tensor.expand(shape)
    "torch.ops.aten.expand_as.default":     None,          # tensor.expand_as(other)
    "torch.ops.aten.cat.default":           None,          # torch.cat(list, dim=)
    "torch.ops.aten.stack.default":         None,          # torch.stack(list, dim=)
    "torch.ops.aten.contiguous.default":    None,          # tensor.contiguous()
    "torch.ops.aten.unfold.default":        None,          # tensor.unfold(dim, size, step)
    "torch.ops.aten.flip.default":          "torch.flip",
    "torch.ops.aten.roll.default":          "torch.roll",

    # ── type / copy ───────────────────────────────────────────────────────────
    "torch.ops.aten.to.dtype":              None,          # tensor.to(dtype)
    "torch.ops.aten.to.dtype_layout":       None,          # tensor.to(dtype)
    "torch.ops.aten.clone.default":         None,          # tensor.clone()
    "torch.ops.aten.copy_.default":         None,          # tensor.copy_(src)
    "torch.ops.aten.detach.default":        None,          # tensor.detach()
    "torch.ops.aten.detach_.default":       None,          # tensor.detach_() → .detach()
    "torch.ops.aten.contiguous.default":    None,

    # ── creation ──────────────────────────────────────────────────────────────
    "torch.ops.aten.zeros_like.default":    "torch.zeros_like",
    "torch.ops.aten.ones.default":          "torch.ones",
    "torch.ops.aten.full.default":          "torch.full",
    "torch.ops.aten.arange.default":        "torch.arange",
    "torch.ops.aten.arange.start":          "torch.arange",
    "torch.ops.aten.lift_fresh_copy.default": None,        # identity / no-op wrapper

    # ── misc ──────────────────────────────────────────────────────────────────
    "torch.ops.aten.dropout.default":       "torch.nn.functional.dropout",
    "torch.ops.aten.embedding.default":     None,          # clamp indices + embedding
    "torch.ops.aten.where.self":            "torch.where",
    "torch.ops.aten.index.Tensor":          None,          # tensor[index]
    "torch.ops.aten.masked_fill.Scalar":    None,          # tensor.masked_fill(mask, val)
    "torch.ops.aten.pad.default":           "torch.nn.functional.pad",
    "torch.ops.aten.cumsum.default":        "torch.cumsum",
    "torch.ops.aten.cumprod.default":       None,          # clamp + cumprod
    "torch.ops.aten.split.Tensor":          "torch.split",
    "torch.ops.aten.scaled_dot_product_attention.default": "torch.nn.functional.scaled_dot_product_attention",
    "torch.ops.aten.kl_div.default":        "torch.nn.functional.kl_div",
    "torch.ops.aten.smooth_l1_loss.default": "torch.nn.functional.smooth_l1_loss",
    "torch.ops.aten.triplet_margin_loss.default": "torch.nn.functional.triplet_margin_loss",
    "torch.ops.aten.cross_entropy_loss.default": "torch.nn.functional.cross_entropy",
    "torch.ops.aten.broadcast_tensors.default": "torch.broadcast_tensors",

    # ── operator.getitem ──────────────────────────────────────────────────────
    "operator.getitem":                     None,          # x = tup[i]
}


# ── Line-level rewrite rules ──────────────────────────────────────────────────
#
# Each rule is a (pattern, replacement) pair for re.sub.
# Applied in order; first match wins per line.
# $OUT  = the LHS variable name(s)
# $ARGS = everything inside the outer parens after the aten op

def _make_simple_rule(aten_op: str, torch_func: str):
    """Replace  LHS = torch.ops.aten.FOO.BAR(args)  with  LHS = torch_func(args)."""
    escaped = re.escape(aten_op)
    # Full-line match: captures indent, lhs, and all args
    pat = re.compile(rf'^(\s*)(\S+)\s*=\s*{escaped}\((.*)\)\s*$')
    return (
        pat,
        lambda m, tf=torch_func: f"{m.group(1)}{m.group(2)} = {tf}({m.group(3)})",
    )


# Special rewrite rules for ops that need structural changes
# Each is (compiled_pattern, replacement_string_or_callable)
SPECIAL_RULES = [

    # inplace add → regular add
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.add_\.Tensor\((\w+),\s*(.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.add({m.group(3)}, {m.group(4)})"),

    # inplace mul → regular mul
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.mul_\.Tensor\((\w+),\s*(.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.mul({m.group(3)}, {m.group(4)})"),

    # rsub.Scalar:  out = torch.ops.aten.rsub.Scalar(x, scalar)  →  out = scalar - x
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.rsub\.Scalar\((\w+),\s*(.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(4)} - {m.group(3)}"),

    # numpy_T:  out = torch.ops.aten.numpy_T.default(x)  →  out = x.T
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.numpy_T\.default\((\w+)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}.T"),

    # view:  out = torch.ops.aten.view.default(x, shape)  →  out = x.view(shape)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.view\.default\((\w+),\s*(.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}.view({m.group(4)})"),

    # contiguous:  out = torch.ops.aten.contiguous.default(x)  →  out = x.contiguous()
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.contiguous\.default\((\w+).*?\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}.contiguous()"),

    # expand:  out = torch.ops.aten.expand.default(x, shape)  →  out = x.expand(shape)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.expand\.default\((\w+),\s*(.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}.expand({m.group(4)})"),

    # expand_as:  out = torch.ops.aten.expand_as.default(x, other)  →  out = x.expand_as(other)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.expand_as\.default\((\w+),\s*(\w+)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}.expand_as({m.group(4)})"),

    # to.dtype / to.dtype_layout:  out = torch.ops.aten.to.dtype(x, dtype, ...)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.to\.dtype(?:_layout)?\((\w+),\s*([^,)]+).*?\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}.to({m.group(4)})"),

    # clone:  out = torch.ops.aten.clone.default(x, ...)  →  out = x.clone()
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.clone\.default\((\w+).*?\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}.clone()"),

    # copy_:  out = torch.ops.aten.copy_.default(x, src)  →  x.copy_(src)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.copy_\.default\((\w+),\s*(.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(3)}.copy_({m.group(4)})"),

    # detach / detach_:  out = ...detach[_].default(x)  →  out = x.detach()
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.detach_?\.default\((\w+).*?\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}.detach()"),

    # lift_fresh_copy:  out = torch.ops.aten.lift_fresh_copy.default(x)  →  out = x
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.lift_fresh_copy\.default\((\w+)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}"),

    # masked_fill:  out = torch.ops.aten.masked_fill.Scalar(x, mask, val)  →  out = x.masked_fill(mask.bool(), val)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.masked_fill\.Scalar\((\w+),\s*(\w+),\s*(.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}.masked_fill({m.group(4)}.to(torch.bool), {m.group(5)})"),

    # unfold:  out = torch.ops.aten.unfold.default(x, dim, size, step)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.unfold\.default\((\w+),\s*(.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}.unfold({m.group(4)})"),

    # index.Tensor:  out = torch.ops.aten.index.Tensor(x, [idx])  →  out = x[idx]
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.index\.Tensor\((\w+),\s*\[(\w+)\]\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}[{m.group(4)}]"),

    # operator.getitem:  out = operator.getitem(tup, i)  →  out = tup[i]
    (re.compile(r'^(\s*)(\w+)\s*=\s*operator\.getitem\((\w+),\s*(\d+)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}[{m.group(4)}]"),

    # max.dim / min.dim:  out, _ = torch.ops.aten.max.dim(x, dim)  →  out, _ = torch.max(x, dim=dim)
    (re.compile(r'^(\s*)(\w+),\s*_\s*=\s*torch\.ops\.aten\.(max|min)\.dim\((\w+),\s*(\d+).*?\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)}, _ = torch.{m.group(3)}({m.group(4)}, dim={m.group(5)})"),

    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.(max|min)\.dim\((\w+),\s*(\d+).*?\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)}, _ = torch.{m.group(3)}({m.group(4)}, dim={m.group(5)})"),

    # gt.Tensor:  out = torch.ops.aten.gt.Tensor(a, b)  →  out = torch.gt(a, b).to(torch.float32)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.gt\.Tensor\((\w+),\s*(.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.gt({m.group(3)}, {m.group(4)}).to(torch.float32)"),

    # all.dim:  out = torch.ops.aten.all.dim(x, dim)  →  out = torch.all(x, dim=dim).to(float32)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.all\.dim\((\w+),\s*(\d+).*?\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.all({m.group(3)}, dim={m.group(4)}).to(torch.float32)"),

    # eq.Scalar:  out = torch.ops.aten.eq.Scalar(x, val)  →  out = x.eq(val).to(float32)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.eq\.Scalar\((\w+),\s*(.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = {m.group(3)}.eq({m.group(4)}).to(torch.float32)"),

    # linalg_vector_norm:  out = torch.ops.aten.linalg_vector_norm.default(x)
    # or with keyword args like  torch.ops.aten.linalg_vector_norm.default(x, 2, [dim], keepdim)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.linalg_vector_norm\.default\((.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.linalg.vector_norm({m.group(3)})"),

    # exp with clamp guard
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.exp\.default\((\w+)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(3)} = torch.clamp({m.group(3)}, max=80)\n{m.group(1)}{m.group(2)} = torch.exp({m.group(3)})"),

    # log with clamp guard
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.log\.default\((\w+)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(3)} = torch.clamp({m.group(3)}, min=1e-12)\n{m.group(1)}{m.group(2)} = torch.log({m.group(3)})"),

    # sqrt with clamp guard
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.sqrt\.default\((\w+)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(3)} = torch.clamp({m.group(3)}, min=0)\n{m.group(1)}{m.group(2)} = torch.sqrt({m.group(3)})"),

    # cumprod with clamp guard
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.cumprod\.default\((\w+),\s*(.+?)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(3)} = torch.clamp({m.group(3)}, -1.0, 1.0)\n{m.group(1)}{m.group(2)} = torch.cumprod({m.group(3)}, dim={m.group(4)})"),

    # bitwise_not:  cast bool, not, cast float
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.bitwise_not\.default\((\w+)\)\s*$'),
     lambda m: (f"{m.group(1)}{m.group(3)} = {m.group(3)}.to(torch.bool)\n"
                f"{m.group(1)}{m.group(2)} = torch.bitwise_not({m.group(3)})\n"
                f"{m.group(1)}{m.group(2)} = {m.group(2)}.to(torch.float32)")),

    # batch_norm:  torch.ops.aten.batch_norm.default(x, w, b, rm, rv, training, momentum, eps, cudnn)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.batch_norm\.default\((\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*([^,]+),\s*([^,]+),\s*[^)]+\)\s*$'),
     lambda m: (f"{m.group(1)}{m.group(2)} = torch.nn.functional.batch_norm("
                f"{m.group(3)}, {m.group(6)}, {m.group(7)}, {m.group(4)}, {m.group(5)}, "
                f"training={m.group(8)}, momentum={m.group(9)}, eps={m.group(10)})")),

    # instance_norm
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.instance_norm\.default\((\w+).*?\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.nn.functional.instance_norm({m.group(3)}, eps=1e-5)"),

    # cat:  torch.ops.aten.cat.default([a, b, ...], dim)  →  torch.cat([a, b, ...], dim=dim)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.cat\.default\((\[.+?\]),\s*(\d+)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.cat({m.group(3)}, dim={m.group(4)})"),
    # cat without explicit dim
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.cat\.default\((\[.+?\])\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.cat({m.group(3)})"),

    # stack:  torch.ops.aten.stack.default([a, b], dim)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.stack\.default\((\[.+?\]),\s*(\d+)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.stack({m.group(3)}, dim={m.group(4)})"),
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.stack\.default\((\[.+?\])\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.stack({m.group(3)})"),

    # slice.Tensor:  out = torch.ops.aten.slice.Tensor(x, dim, start, end)
    # Match ops.py Slice.render: tensor[(:,)*dim + (start:end,)]
    # INT_MAX end (9223372036854775807) → slice from start to end of dim — must come first
    # slice with INT_MAX end (9223372036854775807) → slice from start to end of dim
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.slice\.Tensor\((\w+),\s*(\d+),\s*(\d+),\s*9223372036854775807(?:,\s*\d+)?\)\s*$'),
     lambda m: (
         f"{m.group(1)}{m.group(2)} = "
         f"{m.group(3)}[(slice(None),) * {m.group(4)} + (slice({m.group(5)}, None),)]"
     )),
    # Regular case: known start and end
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.slice\.Tensor\((\w+),\s*(\d+),\s*(\d+),\s*(\d+)(?:,\s*\d+)?\)\s*$'),
     lambda m: (
         f"{m.group(1)}{m.group(2)} = "
         f"{m.group(3)}[(slice(None),) * {m.group(4)} + (slice({m.group(5)}, {m.group(6)}),)]"
     )),
    # embedding:  out = torch.ops.aten.embedding.default(weight, indices, ...)
    # Note: aten embedding has (weight, indices) order, torch.nn.functional.embedding has (indices, weight)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.embedding\.default\((\w+),\s*(\w+).*?\)\s*$'),
     lambda m: (f"{m.group(1)}{m.group(4)} = {m.group(4)}.to(torch.int64)\n"
                f"{m.group(1)}{m.group(2)} = torch.nn.functional.embedding({m.group(4)}, {m.group(3)})")),

    # mean.dim:  out = torch.ops.aten.mean.dim(x, [dim], keepdim)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.mean\.dim\((\w+),\s*(\[[\d,\s]+\]),\s*(True|False)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.mean({m.group(3)}, dim={m.group(4)}, keepdim={m.group(5)})"),
    # mean.dim without keepdim
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.mean\.dim\((\w+),\s*(\[[\d,\s]+\])\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.mean({m.group(3)}, dim={m.group(4)})"),

    # sum.dim_IntList
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.sum\.dim_IntList\((\w+),\s*(\[[\d,\s]+\]),\s*(True|False)\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.sum({m.group(3)}, dim={m.group(4)}, keepdim={m.group(5)})"),
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.sum\.dim_IntList\((\w+),\s*(\[[\d,\s]+\])\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.sum({m.group(3)}, dim={m.group(4)})"),

    # cross_entropy_loss: aten arg order is (input, target, weight, reduction_int, ignore_index, label_smoothing)
    (re.compile(r'^(\s*)(\w+)\s*=\s*torch\.ops\.aten\.cross_entropy_loss\.default\((\w+),\s*(\w+).*?\)\s*$'),
     lambda m: f"{m.group(1)}{m.group(2)} = torch.nn.functional.cross_entropy({m.group(3)}, {m.group(4)})"),
]

# Build simple rules for all aten ops with a direct torch replacement
for _aten_op, _torch_func in ATEN_TO_TORCH.items():
    if _torch_func is not None:
        SPECIAL_RULES.append(_make_simple_rule(_aten_op, _torch_func))


# ── Line converter ────────────────────────────────────────────────────────────

def convert_line(line: str) -> str:
    """Apply the first matching special rule to a single source line."""
    for pattern, replacement in SPECIAL_RULES:
        m = pattern.match(line)
        if m:
            if callable(replacement):
                return replacement(m)
            else:
                return pattern.sub(replacement, line)
    return line


def convert_fused_operator(src: str) -> str:
    """
    Convert all aten ops in the fused_operator function body.
    Only touches lines inside fused_operator (after 'def fused_operator').
    """
    lines = src.splitlines()
    in_fused = False
    result = []
    for line in lines:
        if re.match(r'\s*def fused_operator\s*\(', line):
            in_fused = True
        if in_fused:
            result.append(convert_line(line))
        else:
            result.append(line)
    return "\n".join(result)


# ── Record processor ──────────────────────────────────────────────────────────

def process_record(record: dict) -> dict:
    pytorch = record.get("pytorch", "")
    if not pytorch:
        return record
    converted = convert_fused_operator(pytorch)
    out = dict(record)
    out["pytorch"] = converted
    return out


# ── Driver ────────────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(
        description="Convert aten-style ops in fused_operator to torch-style"
    )
    parser.add_argument("--input_file",  required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--show_diff",   action="store_true",
                        help="Print before/after for changed records")
    args = parser.parse_args()

    records = load_jsonl(args.input_file)
    print(f"Loaded {len(records)} records from {args.input_file}")

    changed = unchanged = 0
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w") as fout:
        for rec in records:
            out = process_record(rec)
            if out["pytorch"] != rec.get("pytorch", ""):
                changed += 1
                if args.show_diff:
                    print("\n--- BEFORE ---")
                    print(rec["pytorch"])
                    print("--- AFTER ---")
                    print(out["pytorch"])
            else:
                unchanged += 1
            fout.write(json.dumps(out) + "\n")

    print(f"Done: {changed} converted, {unchanged} unchanged → {args.output_file}")


if __name__ == "__main__":
    main()