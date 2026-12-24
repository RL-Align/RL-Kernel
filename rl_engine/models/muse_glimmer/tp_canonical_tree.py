# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Muse Glimmer canonical TP tree (RFC #501, WS2 ``tp_canonical_tree``).

Every TP reduction in a Muse Glimmer decoder layer follows the [G] fixed-leaf tree that the
single-GPU projection (``dense_gemm`` / ``rl_engine.ops.gemm.fixed_leaf_linear``) already
evaluates:

* row-parallel forward sums -- ``self_attn.o_proj`` over 4,096 (8 shards of 512, 4 heads
  each) and ``mlp.down_proj`` over 19,968 (8 shards of 2,496);
* column-parallel input gradients -- ``self_attn.q_proj`` / ``self_attn.gate_proj`` and
  ``mlp.gate_proj`` / ``mlp.up_proj`` reduce over their output dimension;
* LoRA factors (``lora_projection``) -- a row-parallel host's ``lora_A`` forward and a
  column-parallel host's ``lora_B`` input gradient reduce over the host's own dimension.

[G] accumulates each 32-term leaf in FP32, rounds it to BF16, and merges leaves in a mid-split
tree in leaf space, rounding every merge to BF16. Canonical TP is 8 and every canonical shard
is a whole number of 32-term leaves, so the shard that physical TP rank ``r`` owns
(canonical shards ``[r * 8 / tp, (r + 1) * 8 / tp)``) is exactly one subtree of that tree.
Each rank therefore runs [G] on its contiguous shard, which yields its subtree root in BF16,
and the fixed-tree collective folds the rank roots in the same balanced BF16 order::

    ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))

TP1, TP2, TP4 and TP8 all evaluate the single-GPU [G] expression and agree with it byte for
byte. No new kernel is needed.

K/V input gradients and the KV ownership map belong to ``kv_head_replication`` and are not
covered here. Sequence-parallel reduce-scatter is not supported yet and fails closed.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from rl_engine.models.muse_glimmer.workload import (
    CANONICAL_TP,
    OFFICIAL_FINGERPRINT,
    OFFICIAL_PARALLEL_LAYOUT,
    OFFICIAL_PROJECTION_GROUPING,
)

CANONICAL_TP_ENV = "RL_KERNEL_STRICT_CANONICAL_TP"
SUPPORTED_PHYSICAL_TP = (1, 2, 4, 8)
TREE_DTYPE = torch.bfloat16
# [G] leaf size (``rl_engine.reference.gemm.det_gemm._K_TREE_LEAF``).
GEMM_TREE_LEAF = 32

# Collectives that fold rank inputs as the fixed balanced tree in the tensor dtype, so every
# node rounds to BF16. Anything else, including a native NCCL/RCCL all_reduce, is a reducing
# collective with an unspecified tree.
FIXED_TREE_COLLECTIVES = frozenset(
    {"cuda_ipc_fixed_tree", "rocm_ipc_fixed_tree", "torch_distributed_balanced_tree"}
)

ROW_PARALLEL = "row"
COLUMN_PARALLEL = "column"


class CanonicalTreeError(ValueError):
    """Raised when an input would leave the canonical TP tree (strict mode fails closed)."""


@dataclass(frozen=True)
class ProjectionSpec:
    """One TP-sharded projection: weight shape ``[out_features, in_features]``."""

    name: str
    kind: str
    in_features: int
    out_features: int

    @property
    def reduced_features(self) -> int:
        """Size of the dimension the TP tree reduces over."""

        return self.in_features if self.kind == ROW_PARALLEL else self.out_features

    @property
    def canonical_width(self) -> int:
        return self.reduced_features // CANONICAL_TP

    def validate(self) -> None:
        if self.kind not in (ROW_PARALLEL, COLUMN_PARALLEL):
            raise CanonicalTreeError(f"{self.name}: unknown parallel kind {self.kind!r}")
        if self.in_features <= 0 or self.out_features <= 0:
            raise CanonicalTreeError(f"{self.name}: feature sizes must be positive")
        if self.reduced_features % CANONICAL_TP:
            raise CanonicalTreeError(
                f"{self.name}: reduced dimension {self.reduced_features} does not divide into "
                f"{CANONICAL_TP} canonical shards"
            )
        if self.canonical_width % GEMM_TREE_LEAF:
            raise CanonicalTreeError(
                f"{self.name}: canonical shard {self.canonical_width} is not a whole number of "
                f"{GEMM_TREE_LEAF}-term [G] leaves, so a TP shard would not be a subtree of the "
                "single-GPU tree"
            )


def _official_projections() -> dict[str, ProjectionSpec]:
    h = int(OFFICIAL_FINGERPRINT["hidden_size"])
    q = int(OFFICIAL_FINGERPRINT["num_attention_heads"]) * int(OFFICIAL_FINGERPRINT["head_dim"])
    f = int(OFFICIAL_FINGERPRINT["intermediate_size"])
    specs = {
        "self_attn.o_proj": ProjectionSpec("self_attn.o_proj", ROW_PARALLEL, q, h),
        "mlp.down_proj": ProjectionSpec("mlp.down_proj", ROW_PARALLEL, f, h),
        "self_attn.q_proj": ProjectionSpec("self_attn.q_proj", COLUMN_PARALLEL, h, q),
        "self_attn.gate_proj": ProjectionSpec("self_attn.gate_proj", COLUMN_PARALLEL, h, q),
        "mlp.gate_proj": ProjectionSpec("mlp.gate_proj", COLUMN_PARALLEL, h, f),
        "mlp.up_proj": ProjectionSpec("mlp.up_proj", COLUMN_PARALLEL, h, f),
    }
    shards = OFFICIAL_PARALLEL_LAYOUT["row_parallel_shards"]
    for short, width in shards.items():
        spec = next(s for s in specs.values() if s.name.endswith("." + short))
        if spec.canonical_width != width:
            raise CanonicalTreeError(
                f"{spec.name}: canonical shard {spec.canonical_width} disagrees with the "
                f"fingerprint's row_parallel_shards[{short!r}] = {width}"
            )
    for spec in specs.values():
        spec.validate()
    return specs


MUSE_PROJECTIONS: dict[str, ProjectionSpec] = _official_projections()

# Column-parallel projections that read the same input, in the #558 trace order
# (attention: q, k, v, attn_gate; MLP: mlp_gate, up). Each lane's input gradient is reduced on
# its own rank tree; the lanes are then added left to right in this order in FP32 and rounded to
# BF16 once. K/V join the attention group, between q and the gate, with ``kv_head_replication``.
MUSE_COLUMN_GROUPS: dict[str, tuple[str, ...]] = {
    "attention": ("self_attn.q_proj", "self_attn.gate_proj"),
    "mlp": ("mlp.gate_proj", "mlp.up_proj"),
}


def muse_projection(name: str) -> ProjectionSpec:
    """Return the frozen spec for ``name``; fused or unknown projections fail closed."""

    fused = OFFICIAL_PROJECTION_GROUPING["fail_closed"]
    short = name.rsplit(".", 1)[-1]
    if name in fused or short in fused:
        raise CanonicalTreeError(
            f"{name} is a fused projection; strict mode keeps the frozen grouping "
            f"{OFFICIAL_PROJECTION_GROUPING['attention']} / {OFFICIAL_PROJECTION_GROUPING['mlp']}"
        )
    try:
        return MUSE_PROJECTIONS[name]
    except KeyError:
        raise CanonicalTreeError(
            f"{name} is not on the Muse Glimmer canonical TP tree; known: "
            f"{sorted(MUSE_PROJECTIONS)}"
        ) from None


def lora_projection(host: ProjectionSpec, rank: int) -> ProjectionSpec:
    """The LoRA factor of ``host`` whose TP reduction crosses ranks, on the host's tree.

    A row-parallel host's ``lora_A [rank, in]`` is split along ``in`` with the host, so
    ``x @ A.T`` is a row-parallel product over the host's input. A column-parallel host's
    ``lora_B [out, rank]`` is split along ``out`` with the host, so the input gradient of
    ``h @ B.T`` reduces over the host's output. Either way the reduced dimension is the host's,
    and so are its canonical shards. The pair's other factor is replicated.
    """

    if type(rank) is not int or rank < 1:
        raise CanonicalTreeError(f"LoRA rank must be a positive integer, got {rank!r}")
    host.validate()
    if host.kind == ROW_PARALLEL:
        spec = ProjectionSpec(f"{host.name}.lora_A", ROW_PARALLEL, host.in_features, rank)
    else:
        spec = ProjectionSpec(f"{host.name}.lora_B", COLUMN_PARALLEL, rank, host.out_features)
    spec.validate()
    return spec


def muse_lora_a_projection(name: str, rank: int) -> ProjectionSpec:
    """``lora_A`` of a frozen row-parallel host: ``self_attn.o_proj`` (K = 4,096, shards of
    512) or ``mlp.down_proj`` (K = 19,968, shards of 2,496)."""

    host = muse_projection(name)
    if host.kind != ROW_PARALLEL:
        raise CanonicalTreeError(f"{name} is column-parallel; its lora_A is replicated")
    return lora_projection(host, rank)


# --------------------------------------------------------------------------------------------
# Topology and collective checks
# --------------------------------------------------------------------------------------------


def require_canonical_tp() -> int:
    """Check ``RL_KERNEL_STRICT_CANONICAL_TP``; only the frozen value 8 is accepted."""

    raw = os.getenv(CANONICAL_TP_ENV, "").strip()
    if raw and raw != str(CANONICAL_TP):
        raise CanonicalTreeError(
            f"{CANONICAL_TP_ENV}={raw}; Muse Glimmer freezes canonical TP = {CANONICAL_TP}"
        )
    return CANONICAL_TP


def leaves_per_rank(tp_world: int) -> int:
    """Number of canonical shards one physical TP rank owns."""

    require_canonical_tp()
    if tp_world not in SUPPORTED_PHYSICAL_TP:
        raise CanonicalTreeError(f"physical TP {tp_world} is not one of {SUPPORTED_PHYSICAL_TP}")
    return CANONICAL_TP // tp_world


def owned_leaves(tp_rank: int, tp_world: int) -> list[int]:
    per_rank = leaves_per_rank(tp_world)
    if not 0 <= tp_rank < tp_world:
        raise CanonicalTreeError(f"TP rank {tp_rank} is outside TP world {tp_world}")
    return list(range(tp_rank * per_rank, (tp_rank + 1) * per_rank))


def require_fixed_tree_collective(collective: Any) -> int:
    """Return the physical TP size of ``collective`` (``None`` means TP1)."""

    if collective is None:
        return 1
    backend = getattr(collective, "backend_id", None)
    if backend not in FIXED_TREE_COLLECTIVES:
        raise CanonicalTreeError(
            f"collective {type(collective).__name__} (backend_id={backend!r}) is not a "
            f"fixed-tree collective; native reducing collectives are not allowed in strict "
            f"mode. Allowed: {sorted(FIXED_TREE_COLLECTIVES)}"
        )
    world = int(collective.world_size)
    leaves_per_rank(world)
    return world


def _tp_rank(collective: Any) -> int:
    return 0 if collective is None else int(collective.rank)


# --------------------------------------------------------------------------------------------
# [G] fixed-leaf linear
# --------------------------------------------------------------------------------------------

TreeLinear = Callable[[Tensor, Tensor], Tensor]
"""``linear(a, w)`` returns ``a @ w.T`` in BF16 on the [G] tree for ``a: [M, K]``, ``w: [N, K]``.

Every GEMM in this module goes through it: the forward pass, the input gradient
(``linear(g, w.T)``) and the weight gradient (``linear(g.T, x.T)``). Each one is therefore the
[G] tree over its own reduced dimension.
"""

_REFERENCE_OP: Any = None


def reference_tree_linear(a: Tensor, w: Tensor) -> Tensor:
    """``DetGemmTreeReferenceOp``, the [G] gold, on any device. Slow; for CPU and checks."""

    global _REFERENCE_OP
    if _REFERENCE_OP is None:
        from rl_engine.reference.gemm.det_gemm import DetGemmTreeReferenceOp

        _REFERENCE_OP = DetGemmTreeReferenceOp()
    return _REFERENCE_OP(a, w.t())


reference_tree_linear.gemm_id = "det_gemm_tree_reference"  # type: ignore[attr-defined]


def fixed_leaf_tree_linear(backend: str) -> TreeLinear:
    """The qualified [G] kernel, ``rl_engine.ops.gemm.fixed_leaf_linear(backend=...)``."""

    if backend not in ("cuda", "triton"):
        raise CanonicalTreeError(f"unknown fixed-leaf backend {backend!r}")

    def linear(a: Tensor, w: Tensor) -> Tensor:
        from rl_engine.ops.gemm import fixed_leaf_linear

        return fixed_leaf_linear(a, w, backend=backend)  # type: ignore[arg-type]

    linear.gemm_id = f"fixed_leaf_linear[{backend}]"  # type: ignore[attr-defined]
    return linear


def default_tree_linear(device: torch.device | str) -> TreeLinear:
    """CUDA: the CUDA [G] kernel. ROCm: the Triton [G] kernel. CPU: the reference tree."""

    device = torch.device(device)
    if device.type != "cuda":
        return reference_tree_linear
    return fixed_leaf_tree_linear("triton" if torch.version.hip is not None else "cuda")


def gemm_id(linear: TreeLinear) -> str:
    return str(getattr(linear, "gemm_id", getattr(linear, "__qualname__", repr(linear))))


def _tree_gemm(linear: TreeLinear | None, a: Tensor, w: Tensor) -> Tensor:
    if linear is None:
        linear = default_tree_linear(a.device)
    out = linear(a.contiguous(), w.contiguous())
    if out.dtype != TREE_DTYPE or tuple(out.shape) != (a.size(0), w.size(0)):
        raise CanonicalTreeError(
            f"tree linear {gemm_id(linear)} returned {out.dtype} {tuple(out.shape)}; expected "
            f"{TREE_DTYPE} {(a.size(0), w.size(0))}"
        )
    return out


def _reduce_across_ranks(roots: Sequence[Tensor], collective: Any) -> list[Tensor]:
    """Fold each lane's ``[tokens, width]`` subtree root over the TP ranks.

    Lanes share each fixed-tree call. The collective reduces element by element, so every lane
    keeps its own rank tree, and token rows are independent: the call is split into the fewest
    token slices that fit ``collective.max_size_bytes`` (the default 64 MiB holds 2,520 tokens
    of a two-lane Muse dX). Neither changes a byte; a payload that fits is one call, as before.
    """

    if collective is None:
        return list(roots)
    tokens, width = roots[0].shape
    rows = tokens
    capacity = getattr(collective, "max_size_bytes", None)
    if capacity is not None:
        row_bytes = len(roots) * width * roots[0].element_size()
        if capacity < row_bytes:
            raise CanonicalTreeError(
                f"TP staging of {capacity} bytes cannot hold one token row of {row_bytes} bytes"
            )
        rows = min(tokens, int(capacity) // row_bytes)
    slices: list[list[Tensor]] = [[] for _ in roots]
    for start in range(0, tokens, rows):
        lanes = [root[start : start + rows] for root in roots]
        if len(lanes) == 1:
            folded: Sequence[Tensor] = (collective.all_reduce(lanes[0].contiguous()),)
        else:
            folded = collective.all_reduce(torch.stack(lanes)).unbind()
        for pieces, piece in zip(slices, folded, strict=True):
            pieces.append(piece)
    return [pieces[0] if len(pieces) == 1 else torch.cat(pieces) for pieces in slices]


def _check_tokens(name: str, value: Tensor) -> None:
    if value.dim() < 1 or value.numel() == 0:
        raise CanonicalTreeError(f"{name} must hold at least one token")
    if value.dtype != TREE_DTYPE:
        raise CanonicalTreeError(f"{name} must be {TREE_DTYPE}, got {value.dtype}")


# --------------------------------------------------------------------------------------------
# Row-parallel projection (o_proj, down_proj)
# --------------------------------------------------------------------------------------------


def _check_row_shard(spec: ProjectionSpec, x_shard: Tensor, w_shard: Tensor, tp: int) -> None:
    spec.validate()
    if spec.kind != ROW_PARALLEL:
        raise CanonicalTreeError(f"{spec.name} is not row-parallel")
    _check_tokens("input shard", x_shard)
    local_in = spec.in_features // tp
    if x_shard.size(-1) != local_in:
        raise CanonicalTreeError(
            f"{spec.name}: input shard width {x_shard.size(-1)} != {spec.in_features} / TP{tp}"
        )
    if tuple(w_shard.shape) != (spec.out_features, local_in):
        raise CanonicalTreeError(
            f"{spec.name}: weight shard {tuple(w_shard.shape)} != "
            f"{(spec.out_features, local_in)} at TP{tp}"
        )
    if w_shard.dtype != x_shard.dtype:
        raise CanonicalTreeError(f"{spec.name}: weight and input dtypes differ")


def row_parallel_forward(
    x_shard: Tensor,
    w_shard: Tensor,
    spec: ProjectionSpec,
    *,
    collective: Any = None,
    linear: TreeLinear | None = None,
) -> Tensor:
    """``x @ W.T`` for a row-parallel projection, on the single-GPU [G] tree.

    ``x_shard`` is this rank's ``[..., in_features / tp]`` slice and ``w_shard`` the matching
    ``[out_features, in_features / tp]`` weight slice. [G] on the shard gives this rank's
    subtree root, and the fixed-tree collective folds the roots. Returns the full replicated
    output.
    """

    tp = require_fixed_tree_collective(collective)
    _check_row_shard(spec, x_shard, w_shard, tp)
    root = _tree_gemm(linear, x_shard.reshape(-1, x_shard.size(-1)), w_shard)
    total = _reduce_across_ranks([root], collective)[0]
    return total.reshape(*x_shard.shape[:-1], spec.out_features)


def row_parallel_backward(
    grad_out: Tensor,
    x_shard: Tensor,
    w_shard: Tensor,
    spec: ProjectionSpec,
    *,
    tp: int,
    linear: TreeLinear | None = None,
) -> tuple[Tensor, Tensor]:
    """Input and weight gradients of a row-parallel shard; neither reduces across TP.

    ``grad_x`` reduces over ``out_features`` and ``grad_w`` over tokens, so each shard is the
    matching slice of the single-GPU [G] gradient.
    """

    _check_row_shard(spec, x_shard, w_shard, tp)
    _check_tokens("output gradient", grad_out)
    g2d = grad_out.reshape(-1, spec.out_features)
    x2d = x_shard.reshape(-1, x_shard.size(-1))
    grad_x = _tree_gemm(linear, g2d, w_shard.t())
    grad_w = _tree_gemm(linear, g2d.t(), x2d.t())
    return grad_x.reshape(x_shard.shape), grad_w


class _RowParallelLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_shard, w_shard, spec, collective, linear):
        out = row_parallel_forward(x_shard, w_shard, spec, collective=collective, linear=linear)
        ctx.save_for_backward(x_shard, w_shard)
        ctx.spec, ctx.tp, ctx.linear = spec, require_fixed_tree_collective(collective), linear
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x_shard, w_shard = ctx.saved_tensors
        grad_x, grad_w = row_parallel_backward(
            grad_out, x_shard, w_shard, ctx.spec, tp=ctx.tp, linear=ctx.linear
        )
        return grad_x, grad_w, None, None, None


def canonical_row_parallel_linear(
    x_shard: Tensor,
    w_shard: Tensor,
    spec: ProjectionSpec | str,
    *,
    collective: Any = None,
    linear: TreeLinear | None = None,
) -> Tensor:
    """Differentiable row-parallel projection on the canonical tree."""

    if isinstance(spec, str):
        spec = muse_projection(spec)
    return _RowParallelLinear.apply(x_shard, w_shard, spec, collective, linear)


# --------------------------------------------------------------------------------------------
# Column-parallel group (q_proj + attention gate, MLP gate + up)
# --------------------------------------------------------------------------------------------


def _check_column_shard(spec: ProjectionSpec, w_shard: Tensor, x: Tensor, tp: int) -> None:
    spec.validate()
    if spec.kind != COLUMN_PARALLEL:
        raise CanonicalTreeError(f"{spec.name} is not column-parallel")
    local_out = spec.out_features // tp
    if tuple(w_shard.shape) != (local_out, spec.in_features):
        raise CanonicalTreeError(
            f"{spec.name}: weight shard {tuple(w_shard.shape)} != "
            f"{(local_out, spec.in_features)} at TP{tp}"
        )
    if x.size(-1) != spec.in_features:
        raise CanonicalTreeError(f"{spec.name}: input width {x.size(-1)} != {spec.in_features}")
    if w_shard.dtype != x.dtype:
        raise CanonicalTreeError(f"{spec.name}: weight and input dtypes differ")


def _check_group(specs: Sequence[ProjectionSpec], weights: Sequence[Tensor]) -> None:
    if not specs:
        raise CanonicalTreeError("a column group needs at least one projection")
    if len(specs) != len(weights):
        raise CanonicalTreeError("one weight shard per projection is required")
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise CanonicalTreeError(f"duplicate projections in a column group: {names}")
    if len({s.in_features for s in specs}) != 1:
        raise CanonicalTreeError("projections in a column group must read the same input")


def column_parallel_forward(
    x: Tensor,
    w_shards: Sequence[Tensor],
    specs: Sequence[ProjectionSpec],
    *,
    tp: int,
    linear: TreeLinear | None = None,
) -> tuple[Tensor, ...]:
    """Local output shards; each reduces over ``in_features`` only, with no TP reduction."""

    _check_tokens("input", x)
    _check_group(specs, w_shards)
    x2d = x.reshape(-1, x.size(-1))
    outputs = []
    for spec, w_shard in zip(specs, w_shards, strict=True):
        _check_column_shard(spec, w_shard, x, tp)
        out = _tree_gemm(linear, x2d, w_shard)
        outputs.append(out.reshape(*x.shape[:-1], w_shard.size(0)))
    return tuple(outputs)


def column_parallel_input_grad(
    grad_outs: Sequence[Tensor],
    w_shards: Sequence[Tensor],
    specs: Sequence[ProjectionSpec],
    *,
    collective: Any = None,
    linear: TreeLinear | None = None,
) -> Tensor:
    """Input gradient of a column group.

    Each lane is [G] over this rank's output-feature shard, which is a subtree root. The lanes
    share each fixed-tree collective call (sliced over tokens to fit the collective's staging
    buffer); the reduction is element-wise, so each lane keeps its own rank tree. The lanes are
    then added left to right in declared order in FP32 and rounded to BF16 once.
    """

    tp = require_fixed_tree_collective(collective)
    _check_group(specs, w_shards)
    if len(grad_outs) != len(specs):
        raise CanonicalTreeError("one output gradient per projection is required")
    roots = []
    for spec, g, w_shard in zip(specs, grad_outs, w_shards, strict=True):
        _check_tokens(f"{spec.name} gradient", g)
        spec.validate()
        local_out = spec.out_features // tp
        if tuple(w_shard.shape) != (local_out, spec.in_features) or g.size(-1) != local_out:
            raise CanonicalTreeError(f"{spec.name}: gradient or weight shard is not TP{tp}-local")
        roots.append(_tree_gemm(linear, g.reshape(-1, local_out), w_shard.t()))
    if len({tuple(r.shape) for r in roots}) != 1:
        raise CanonicalTreeError("column group lanes cover different token counts")
    reduced = _reduce_across_ranks(roots, collective)
    total = reduced[0].float()
    for lane in reduced[1:]:
        total = total + lane.float()
    return total.to(TREE_DTYPE).reshape(*grad_outs[0].shape[:-1], specs[0].in_features)


def column_parallel_weight_grads(
    grad_outs: Sequence[Tensor],
    x: Tensor,
    w_shards: Sequence[Tensor],
    specs: Sequence[ProjectionSpec],
    *,
    tp: int,
    linear: TreeLinear | None = None,
) -> tuple[Tensor, ...]:
    """Weight-gradient shards; each reduces over tokens only."""

    x2d_t = x.reshape(-1, x.size(-1)).t()
    grads = []
    for spec, g, w_shard in zip(specs, grad_outs, w_shards, strict=True):
        _check_column_shard(spec, w_shard, x, tp)
        _check_tokens(f"{spec.name} gradient", g)
        expected = (*x.shape[:-1], w_shard.size(0))
        if tuple(g.shape) != expected:
            raise CanonicalTreeError(
                f"{spec.name}: gradient {tuple(g.shape)} != TP{tp}-local output {expected}"
            )
        g2d = g.reshape(-1, w_shard.size(0))
        grads.append(_tree_gemm(linear, g2d.t(), x2d_t))
    return tuple(grads)


class _ColumnParallelGroup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, specs, collective, linear, *w_shards):
        tp = require_fixed_tree_collective(collective)
        outputs = column_parallel_forward(x, w_shards, specs, tp=tp, linear=linear)
        ctx.save_for_backward(x, *w_shards)
        ctx.specs, ctx.collective, ctx.linear, ctx.tp = specs, collective, linear, tp
        return outputs

    @staticmethod
    def backward(ctx, *grad_outs):
        x, *w_shards = ctx.saved_tensors
        grads = [
            (
                g
                if g is not None
                else torch.zeros(*x.shape[:-1], w.size(0), dtype=x.dtype, device=x.device)
            )
            for g, w in zip(grad_outs, w_shards, strict=True)
        ]
        grad_x = column_parallel_input_grad(
            grads, w_shards, ctx.specs, collective=ctx.collective, linear=ctx.linear
        )
        grad_ws = column_parallel_weight_grads(
            grads, x, w_shards, ctx.specs, tp=ctx.tp, linear=ctx.linear
        )
        return (grad_x, None, None, None, *grad_ws)


def canonical_column_parallel_group(
    x: Tensor,
    w_shards: Sequence[Tensor],
    specs: Sequence[ProjectionSpec | str],
    *,
    collective: Any = None,
    linear: TreeLinear | None = None,
) -> tuple[Tensor, ...]:
    """Differentiable column-parallel projections that share one input.

    Returns this rank's output shard per projection. In backward, each lane of the input
    gradient is reduced on its own rank tree, then the lanes are summed in declared order in
    FP32 and rounded once.
    """

    resolved = tuple(muse_projection(s) if isinstance(s, str) else s for s in specs)
    return _ColumnParallelGroup.apply(x, resolved, collective, linear, *w_shards)


# --------------------------------------------------------------------------------------------
# Sharding helpers and provenance
# --------------------------------------------------------------------------------------------


def shard_weight(weight: Tensor, spec: ProjectionSpec, tp_rank: int, tp_world: int) -> Tensor:
    """Megatron-style contiguous shard of a full weight for ``tp_rank``."""

    owned_leaves(tp_rank, tp_world)
    if tuple(weight.shape) != (spec.out_features, spec.in_features):
        raise CanonicalTreeError(
            f"{spec.name}: full weight {tuple(weight.shape)} != "
            f"{(spec.out_features, spec.in_features)}"
        )
    if spec.kind == ROW_PARALLEL:
        width = spec.in_features // tp_world
        return weight.narrow(1, tp_rank * width, width).contiguous()
    width = spec.out_features // tp_world
    return weight.narrow(0, tp_rank * width, width).contiguous()


def shard_activation(x: Tensor, spec: ProjectionSpec, tp_rank: int, tp_world: int) -> Tensor:
    """Row-parallel input slice (the column-parallel output layout) for ``tp_rank``."""

    owned_leaves(tp_rank, tp_world)
    if x.dim() < 1 or x.size(-1) != spec.reduced_features:
        raise CanonicalTreeError(
            f"{spec.name}: full activation width {tuple(x.shape)[-1:]} != {spec.reduced_features}"
        )
    width = spec.reduced_features // tp_world
    return x.narrow(-1, tp_rank * width, width).contiguous()


def tp_canonical_provenance(
    collective: Any = None,
    *,
    specs: Sequence[ProjectionSpec] | None = None,
    linear: TreeLinear | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """What a strict run records about its TP tree."""

    tp = require_fixed_tree_collective(collective)
    rank = _tp_rank(collective)
    specs = list(MUSE_PROJECTIONS.values()) if specs is None else list(specs)
    linear = default_tree_linear(device) if linear is None else linear
    return {
        "row": "tp_canonical_tree",
        "contract": "fixed_leaf_tree_subtrees",
        "physical_tp": tp,
        "canonical_tp": CANONICAL_TP,
        "tp_rank": rank,
        "owned_canonical_leaves": owned_leaves(rank, tp),
        "collective_backend": "none" if collective is None else collective.backend_id,
        "reduction_order": "gemm_mid_split_leaf_tree_then_balanced_rank_tree",
        "gemm_leaf_terms": GEMM_TREE_LEAF,
        "node_dtype": str(TREE_DTYPE).replace("torch.", ""),
        "rounding": "every_leaf_and_merge",
        "tree_linear": gemm_id(linear),
        "column_groups": {k: list(v) for k, v in MUSE_COLUMN_GROUPS.items()},
        "column_lane_sum": "declared_order_fp32_round_once",
        "canonical_shards": {s.name: [s.kind, s.canonical_width] for s in specs},
    }


__all__ = [
    "CANONICAL_TP_ENV",
    "COLUMN_PARALLEL",
    "CanonicalTreeError",
    "FIXED_TREE_COLLECTIVES",
    "GEMM_TREE_LEAF",
    "MUSE_COLUMN_GROUPS",
    "MUSE_PROJECTIONS",
    "ProjectionSpec",
    "ROW_PARALLEL",
    "TreeLinear",
    "canonical_column_parallel_group",
    "canonical_row_parallel_linear",
    "column_parallel_forward",
    "column_parallel_input_grad",
    "column_parallel_weight_grads",
    "default_tree_linear",
    "fixed_leaf_tree_linear",
    "leaves_per_rank",
    "lora_projection",
    "muse_lora_a_projection",
    "muse_projection",
    "owned_leaves",
    "reference_tree_linear",
    "require_canonical_tp",
    "require_fixed_tree_collective",
    "row_parallel_backward",
    "row_parallel_forward",
    "shard_activation",
    "shard_weight",
    "tp_canonical_provenance",
]
