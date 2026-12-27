# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Full strict kernel set inside the released Vidu S3 engine (RFC #1015 row 55).

:mod:`native_rlkernel_arm` swaps the engine's attention for the eager golden, a reference
and not a kernel. This module swaps *every* numeric operator of the BF16 backbone for the
strict RL-Kernel kernel, at run time and without editing the upstream source:

============  ==================================  ========================================
family        engine call site                    strict kernel
============  ==================================  ========================================
attention     ``sage_attention``,                 FA4, no split-KV, 1-CTA (rows 11/12)
              ``flash_attn_func``
linear        ``nn.Linear``                       ``dense_mlp.strict_linear`` (row 17)
mlp           ``GatedMLP``, ``MLP``               ``dense_mlp`` SwiGLU / GELU (row 17)
norm          ``RMSNorm`` on the hidden width     ``sandwich_norm`` (row 16)
qk_norm       ``RMSNorm`` on the head width       the same norm on 128 channels
rope          ``apply_rotary``                    ``qk_norm_rope.rotate`` (rows 09/10)
rope_table    ``video_rotary``,                   ``rope_tables`` (row 10)
              ``temporal_rotary``
moe           ``MoE`` (router, experts, combine)  rows 18-20
reduce        ``reduce_scatter_sequence``         rank-ordered FP32 tree, one cast
============  ==================================  ========================================

The set is closed. :func:`install` walks the backbone and raises on any module that owns a
weight and is not in the table (an INT8 or W4A8 layer, for example, needs the BF16 export);
a call with an argument the table does not cover raises too. Byte movement (all-to-all,
all-gather, ``cat``) and elementwise BF16 arithmetic stay the engine's own: neither mixes
rows. ``Audit`` checks that nothing else ran outside the call sites.

Modes: ``native`` leaves the arithmetic alone (used to time the same call sites),
``strict`` replaces it, ``shadow`` replaces it and also runs the native operator on the same
input to record the distance. A shadow run's latency means nothing.

The refiner and the VAE are not touched. The AdaLN tables are built once, on the CPU, by the
released constructor in every arm.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode

Mode = Literal["native", "strict", "shadow"]
FAMILIES = (
    "attention",
    "linear",
    "mlp",
    "norm",
    "qk_norm",
    "rope",
    "rope_table",
    "moe",
    "reduce",
)
# Exact lookups and tables computed by the released constructor.
EXACT_BUFFERS = frozenset({"x_modulation", "a_modulation", "c_modulation", "scale", "y_embedding"})
HEAD_DIM = 128


class ArmError(RuntimeError):
    """The engine did something the strict set does not cover."""


# --------------------------------------------------------------------------------- records


@dataclass
class Distance:
    calls: int = 0
    max_abs: float = 0.0
    max_rel_l2: float = 0.0
    sum_rel_l2: float = 0.0
    min_equal: float = 1.0

    def add(self, out: Tensor, ref: Tensor) -> None:
        if out.shape != ref.shape or out.dtype != ref.dtype:
            raise ArmError(f"strict {out.dtype} {tuple(out.shape)} vs {ref.dtype} {ref.shape}")
        self.calls += 1
        if not out.numel():
            return
        a, b = out.detach().float(), ref.detach().float()
        diff = a - b
        norm = float(b.norm())
        rel = float(diff.norm()) / norm if norm > 0 else float(diff.abs().max())
        self.max_abs = max(self.max_abs, float(diff.abs().max()))
        self.max_rel_l2 = max(self.max_rel_l2, rel)
        self.sum_rel_l2 += rel
        self.min_equal = min(self.min_equal, int((out == ref).sum()) / out.numel())

    def report(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "max_abs": self.max_abs,
            "max_rel_l2": self.max_rel_l2,
            "mean_rel_l2": self.sum_rel_l2 / max(1, self.calls),
            "min_equal_fraction": self.min_equal,
        }


@dataclass
class Arm:
    """Dispatches every call site; one per rank."""

    mode: Mode = "strict"
    timed: bool = False
    current: tuple[str, int] = ("setup", 0)
    calls: dict[str, int] = field(default_factory=dict)
    distances: dict[tuple[str, tuple[str, int]], Distance] = field(default_factory=dict)
    events: list[tuple[str, tuple[str, int], Any, Any]] = field(default_factory=list)
    depth: int = 0
    native_ok: bool = False

    def _timed(self, family: str, fn: Callable[[], Any]) -> Any:
        if not self.timed:
            return fn()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        out = fn()
        end.record()
        self.events.append((family, self.current, start, end))
        return out

    def site(
        self, family: str, native: Callable[..., Any], strict: Callable[..., Any]
    ) -> Callable[..., Any]:
        if family not in FAMILIES:
            raise ArmError(f"unknown family {family!r}")

        @functools.wraps(native)
        def call(*args: Any, **kw: Any) -> Any:
            if self.depth:  # inside another site: only its native reference may come here
                if not self.native_ok:
                    raise ArmError(f"a strict kernel called back into the engine's {family}")
                return native(*args, **kw)
            self.calls[family] = self.calls.get(family, 0) + 1
            self.depth += 1
            try:
                if self.mode == "native":
                    self.native_ok = True
                    return self._timed(family, lambda: native(*args, **kw))
                out = self._timed(family, lambda: strict(*args, **kw))
                if self.mode == "shadow":
                    self.native_ok = True
                    ref = native(*args, **kw)
                    record = self.distances.setdefault((family, self.current), Distance())
                    for a, b in zip(_tensors(out), _tensors(ref), strict=True):
                        record.add(a, b)
                return out
            finally:
                self.depth -= 1
                self.native_ok = False

        return call

    def exact(self, family: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        """A byte-moving engine function: the same in every arm, only timed."""

        @functools.wraps(fn)
        def call(*args: Any, **kw: Any) -> Any:
            if self.depth:
                return fn(*args, **kw)
            return self._timed(family, lambda: fn(*args, **kw))

        return call

    def report(self) -> dict[str, Any]:
        rows = [
            {"family": family, "role": role, "index": index, **d.report()}
            for (family, (role, index)), d in sorted(self.distances.items())
        ]
        ms: dict[tuple[str, int], dict[str, float]] = {}
        if self.events:
            torch.cuda.synchronize()
        for family, key, start, end in self.events:
            per = ms.setdefault(key, {})
            per[family] = per.get(family, 0.0) + start.elapsed_time(end)
        return {
            "mode": self.mode,
            "calls": dict(sorted(self.calls.items())),
            "distances": rows,
            "operator_ms": [
                {"role": role, "index": index, **per} for (role, index), per in sorted(ms.items())
            ],
        }


def _tensors(value: Any) -> list[Tensor]:
    if isinstance(value, Tensor):
        return [value]
    return [t for t in value if isinstance(t, Tensor)]


class Audit(TorchDispatchMode):
    """Names every ATen / c10d operator that ran outside the call sites.

    Allowed there: views and copies, allocation, elementwise arithmetic (each element from
    its own inputs), lookups, and byte-moving collectives. A GEMM, a reduction, a softmax or
    a summing collective outside a site is a hole in the strict set.
    """

    ALLOWED = frozenset(
        """_to_copy _local_scalar_dense _reshape_alias _unsafe_view add add_ alias allgather_
        allgather_into_tensor_coalesced_ _allgather_base_ alltoall_ alltoall_base_ arange as_strided
        barrier broadcast_ cat clone contiguous copy_ detach detach_ div div_ embedding empty empty_like
        empty_strided equal eq expand fill_ flatten full full_like index index_select is_pinned
        isfinite item lift_fresh lt movedim mul mul_ narrow neg new_empty new_zeros numpy_T ones
        permute pin_memory randn random_ repeat reshape resize_ select slice split split_with_sizes
        squeeze stack sub sub_ t tensor_split to transpose unbind unflatten unsqueeze view
        wait zero_ zeros zeros_like _pin_memory _resize_output_ record_stream gt ge le where
        masked_select nonzero""".split()
    )

    def __init__(self, arm: Arm) -> None:
        super().__init__()
        self.arm = arm
        self.outside: dict[str, int] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not self.arm.depth:
            name = func.__name__.split(".")[0]
            self.outside[name] = self.outside.get(name, 0) + 1
        return func(*args, **(kwargs or {}))

    def report(self) -> dict[str, Any]:
        return {
            "outside_sites": dict(sorted(self.outside.items())),
            "not_allowed": sorted(set(self.outside) - self.ALLOWED),
        }


# --------------------------------------------------------------------------------- kernels


@dataclass(frozen=True)
class StrictKernels:
    """The strict operators on the engine's tensor layouts."""

    attention: Callable[[Tensor, Tensor, Tensor], Tensor]  # [T, H, D] x3 -> [T, H, D]
    linear: Callable[[Tensor, Tensor, Tensor | None], Tensor]
    swiglu_mlp: Callable[[Tensor, Tensor, Tensor], Tensor]
    gelu_mlp: Callable[[Tensor, Tensor, Tensor], Tensor]
    norm: Callable[[Tensor, Tensor | None, bool], Tensor]  # (x, weight, mini order)
    rotate: Callable[..., Tensor]
    video_rotary: Callable[..., Any]
    temporal_rotary: Callable[..., Any]
    router: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None  # partial FP32 logits
    route: Callable[[Tensor, Tensor, int], tuple[Tensor, Tensor]] | None = None
    experts: Callable[..., Tensor] | None = None  # (x, fc1, fc2, weights, ids) -> partial


def rl_engine_kernels(*, moe: bool) -> StrictKernels:
    """The RL-Kernel set; ``moe`` additionally needs the compiled ``rl_engine._C``."""
    from rl_engine.backends.cuda.vidu_s3 import dense_mlp as dm
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as rt
    from rl_engine.backends.cuda.vidu_s3 import sandwich_norm as sn
    from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import rotate
    from rl_engine.models.vidu_s3.joint_attention import fa4_attention, fa4_core
    from rl_engine.reference.vidu_s3 import ops

    fa4_core()  # raises here, not in the first chunk, when FA4 cannot be imported

    def norm(x: Tensor, weight: Tensor | None, mini: bool) -> Tensor:
        if mini:
            return ops.rms_norm(x, weight, eps=sn.EPS, weight_in_fp32=True)
        y = sn.rms_norm(x, order="pro")
        return y if weight is None else y * weight.to(y.dtype)

    extra: dict[str, Any] = {}
    if moe:
        from rl_engine.kernels.ops.cuda.moe import vidu_moe as vm
        from rl_engine.kernels.ops.cuda.moe.route_plan import _extension, build_plan_cuda
        from rl_engine.models.vidu_s3 import moe as strict_moe

        for symbol in ("vidu_router_topk", "moe_route_plan", "moe_fma_combine"):
            _extension(symbol)

        def router(x: Tensor, proj: Tensor, gate: Tensor) -> Tensor:
            features = strict_moe._dense(x, proj, activation="gelu")
            return strict_moe._dense(features, gate, out_dtype=torch.float32)

        def route(logits: Tensor, bias: Tensor, top_k: int) -> tuple[Tensor, Tensor]:
            r = vm.route_cuda(logits, bias, top_k)
            return r.weights, r.indices

        def experts(x: Tensor, fc1: Tensor, fc2: Tensor, weights: Tensor, ids: Tensor) -> Tensor:
            plan = build_plan_cuda(ids, fc1.shape[0], ids.shape[1])
            w = strict_moe.MoEWeights(x, x, x, fc1, fc2, ids.shape[1])  # experts only
            return vm.fma_combine_cuda(strict_moe.experts_strict(x, w, plan), plan, weights)

        extra = {"router": router, "route": route, "experts": experts}
    return StrictKernels(
        attention=fa4_attention,
        linear=dm.strict_linear,
        swiglu_mlp=functools.partial(dm.swiglu_mlp, gemm="tma"),
        gelu_mlp=functools.partial(dm.gelu_mlp, gemm="tma"),
        norm=norm,
        rotate=rotate,
        video_rotary=rt.video_rotary,
        temporal_rotary=rt.temporal_rotary,
        **extra,
    )


def rank_tree_sum(parts: Sequence[Tensor]) -> Tensor:
    """``((p0 + p1) + (p2 + p3)) + ...`` in FP32, rounded once to the parts' dtype."""
    if not parts or len(parts) & (len(parts) - 1):
        raise ArmError(f"the rank tree needs a power-of-two group, got {len(parts)}")
    level = [p.float() for p in parts]
    while len(level) > 1:
        level = [level[i] + level[i + 1] for i in range(0, len(level), 2)]
    return level[0].to(parts[0].dtype)


def ordered_reduce_scatter(value: Tensor, counts: Sequence[int], group: Any) -> Tensor:
    """The released ``reduce_scatter_sequence`` with the sum taken in rank order.

    NCCL's reduction order depends on where a row sits in the buffer. Here every rank
    receives the other ranks' partials for its own rows and adds them in a fixed tree, so a
    row's bytes depend on that row only. The traffic is that of a reduce-scatter.
    """
    if group is None or sum(counts) == 0:
        return value
    rank, size = dist.get_rank(group), len(counts)
    tail = value.shape[1:]
    width = math.prod(tail)
    out = value.new_empty((size * counts[rank], *tail))
    dist.all_to_all_single(
        out.view(-1),
        value.contiguous().view(-1),
        output_split_sizes=[counts[rank] * width] * size,
        input_split_sizes=[c * width for c in counts],
        group=group,
    )
    return rank_tree_sum(out.split(counts[rank])) if counts[rank] else out


def ordered_all_reduce(value: Tensor, group: Any) -> Tensor:
    if group is None or not value.numel():
        return value
    size = dist.get_world_size(group)
    out = value.new_empty((size * value.shape[0], *value.shape[1:]))
    dist.all_gather_into_tensor(out, value.contiguous(), group=group)
    return rank_tree_sum(out.split(value.shape[0]))


# ------------------------------------------------------------------------------ call sites


def _attention(kernels: StrictKernels, kind: str) -> Callable[..., Tensor]:
    def strict(q: Tensor, k: Tensor, v: Tensor, **kw: Any) -> Tensor:
        layout = kw.pop("tensor_layout", "NHD") if kind == "sage" else "NHD"
        if kind == "flash" and kw.pop("causal", False):
            raise ArmError("causal attention is not covered")
        if kw or layout != "NHD":
            raise ArmError(f"{kind} attention with layout {layout!r}, arguments {sorted(kw)}")
        if q.ndim != 4 or k.shape != v.shape or q.shape[2:] != k.shape[2:]:
            raise ArmError(f"q {tuple(q.shape)} / k {tuple(k.shape)} / v {tuple(v.shape)}")
        if q.shape[0] != 1 or k.shape[0] != 1:
            raise ArmError("the engine calls attention with one problem per launch")
        return kernels.attention(q[0], k[0], v[0])[None]

    return strict


def _patch(module: nn.Module, arm: Arm, family: str, strict: Callable[..., Any]) -> None:
    module.forward = arm.site(family, module.forward, strict)  # type: ignore[method-assign]


def _mlp(m: Any, kernels: StrictKernels, gather: Callable[..., Tensor]) -> Callable[..., Tensor]:
    def strict(x: Tensor, counts: tuple[int, ...] | None = None) -> Tensor:
        if counts is not None:
            x = gather(x, counts, m.tp_group)
        out = kernels.gelu_mlp(x, m.linear_fc1.weight, m.linear_fc2.weight)
        if counts is not None:
            return ordered_reduce_scatter(out, counts, m.tp_group)
        return ordered_all_reduce(out, m.tp_group)

    return strict


def _moe(m: Any, kernels: StrictKernels, gather: Callable[..., Tensor]) -> Callable[..., Tensor]:
    router, route, experts = kernels.router, kernels.route, kernels.experts
    if router is None or route is None or experts is None:
        raise ArmError("the backbone has MoE layers but the kernel set has none")

    def strict(x: Tensor, counts: tuple[int, ...] | None = None) -> Tensor:
        if counts is not None:
            x = gather(x, counts, m.tp_group)
        if len(x) == 0:
            return x
        r = m.router
        logits = ordered_all_reduce(router(x, r.proj.weight, r.gate.weight), m.tp_group)
        weights, ids = route(logits, r.expert_bias, r.top_k)
        fc1, fc2 = m.experts.linear_fc1.weight, m.experts.linear_fc2.weight
        partial = experts(x, fc1, fc2, weights, ids)
        if counts is not None:
            return ordered_reduce_scatter(partial, counts, m.tp_group)
        return ordered_all_reduce(partial, m.tp_group)

    return strict


def install(model: nn.Module, engine: Any, arm: Arm, kernels: StrictKernels | None) -> list[str]:
    """Route every numeric operator of a BF16 ``model`` through ``arm``.

    ``engine`` names the upstream modules (``dense``, ``moe``, ``layers``, ``dense_backbone``,
    ``moe_backbone``). Returns ``family:site`` for each patched site. ``kernels`` may be
    ``None`` only in ``native`` mode.
    """
    if kernels is None and arm.mode != "native":
        raise ArmError("the strict modes need a kernel set")
    k: Any = kernels if kernels is not None else _NoKernels()
    dense_like = type(model).__module__ == engine.dense_backbone.__name__
    blocks, backbone = (
        (engine.dense, engine.dense_backbone) if dense_like else (engine.moe, engine.moe_backbone)
    )
    patched: list[str] = []
    gather: Any = None if dense_like else blocks.gather_sequence

    claimed: list[str] = []
    for name, m in model.named_modules():
        if any(name.startswith(c + ".") for c in claimed):
            continue  # a child of an MLP or MoE site
        if isinstance(m, blocks.RMSNorm):
            head = m.weight is not None and m.weight.numel() == HEAD_DIM
            family = "qk_norm" if head else "norm"
            _patch(m, arm, family, lambda x, m=m: k.norm(x, m.weight, dense_like))
        elif isinstance(m, engine.layers.GatedMLP):
            family = "mlp"
            _require_bf16(name, m)
            fc1, fc2 = m.linear_fc1, m.linear_fc2
            _patch(m, arm, family, lambda x, a=fc1, b=fc2: k.swiglu_mlp(x, a.weight, b.weight))
        elif isinstance(m, engine.moe.MLP):
            family = "mlp"
            _require_bf16(name, m)
            _patch(m, arm, family, _mlp(m, k, gather))
        elif isinstance(m, engine.moe.MoE):
            family = "moe"
            _require_bf16(name, m)
            strict = _moe(m, k, gather) if kernels is not None else _refuse
            native_targets = m.editing_targets
            _patch(m, arm, family, strict)
            # The release pads the router batch with zero rows to keep its layout; a strict
            # row does not see its neighbours, so the target rows go in alone.
            m.editing_targets = arm.site(family, native_targets, strict)
        elif isinstance(m, nn.Linear):
            family = "linear"
            _require_bf16(name, m)
            _patch(m, arm, family, lambda x, m=m: k.linear(x, m.weight, m.bias))
        elif isinstance(m, nn.Embedding):
            continue  # an exact lookup
        else:
            owned = [n for n, _ in m.named_parameters(recurse=False)]
            owned += [n for n, _ in m.named_buffers(recurse=False) if n not in EXACT_BUFFERS]
            if owned:
                raise ArmError(
                    f"{name or type(m).__name__} ({type(m).__name__}) owns {owned}: not a BF16 "
                    "operator of the strict set (INT8 / W4A8 layers need the BF16 export)"
                )
            continue
        claimed.append(name)
        patched.append(f"{family}:{name}")

    def swap(mod: Any, name: str, family: str, strict: Callable[..., Any]) -> None:
        if not hasattr(mod, name):
            return
        setattr(mod, name, arm.site(family, getattr(mod, name), strict))
        patched.append(f"{family}:{mod.__name__.rsplit('.', 1)[-1]}.{name}")

    swap(blocks, "sage_attention", "attention", _attention(k, "sage"))
    swap(blocks, "flash_attn_func", "attention", _attention(k, "flash"))
    if not any(p.startswith("attention:") for p in patched):
        raise ArmError("no attention call site found")
    # The strict tables come back in the engine's own tuple type.
    phases = backbone.__dict__.get("RotaryPhases") or blocks.RotaryPhases
    swap(blocks, "apply_rotary", "rope", lambda x, p, **kw: k.rotate(x, p, **kw))
    swap(backbone, "video_rotary", "rope_table", lambda *a, **kw: phases(*k.video_rotary(*a, **kw)))
    swap(
        backbone,
        "temporal_rotary",
        "rope_table",
        lambda *a, **kw: phases(*k.temporal_rotary(*a, **kw)),
    )
    swap(blocks, "reduce_scatter_sequence", "reduce", ordered_reduce_scatter)
    for mod in (blocks, backbone):
        for name in ("sequence_to_heads", "heads_to_sequence", "gather_heads", "gather_sequence"):
            if hasattr(mod, name):
                setattr(mod, name, arm.exact("comm", getattr(mod, name)))
    return patched


def disable_editing_graph(backbone_module: Any) -> None:
    """Keep the editing chunks eager: a captured graph runs no Python, so nothing in it can
    be timed or compared per call. The released code takes the eager path itself when the
    group is not on NCCL; only its view of the backend name changes."""

    class Eager:
        def __getattr__(self, name: str) -> Any:
            return getattr(dist, name)

        @staticmethod
        def get_backend(group: Any = None) -> str:
            return "eager"

    backbone_module.dist = Eager()


def _require_bf16(name: str, module: nn.Module) -> None:
    for n, p in module.named_parameters():
        if p.dtype != torch.bfloat16:
            raise ArmError(f"{name}.{n} is {p.dtype}, the strict set takes BF16 weights")
    extra = [n for n, _ in module.named_buffers() if not n.endswith("expert_bias")]
    if extra or not any(True for _ in module.parameters()):
        raise ArmError(f"{name} holds {extra or 'no parameters'}: it needs the BF16 export")


def _refuse(*_: Any, **__: Any) -> Any:
    raise ArmError("strict kernel called in native mode")


class _NoKernels:
    def __getattr__(self, name: str) -> Any:
        return _refuse


# --------------------------------------------------------------------------------- merging


def merge_distances(ranks: list[dict[str, Any]]) -> dict[str, Any]:
    """Worst distance over ranks: per family, and per family and engine call."""
    series: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in ranks:
        for row in r["distances"]:
            key = (row["family"], row["role"], row["index"])
            m = series.get(key)
            if m is None:
                series[key] = dict(row)
                continue
            m["calls"] += row["calls"]
            for name in ("max_abs", "max_rel_l2", "mean_rel_l2"):
                m[name] = max(m[name], row[name])
            m["min_equal_fraction"] = min(m["min_equal_fraction"], row["min_equal_fraction"])
    families: dict[str, dict[str, Any]] = {}
    for (family, _, _), row in sorted(series.items()):
        f = families.setdefault(
            family, {"calls": 0, "max_abs": 0.0, "max_rel_l2": 0.0, "min_equal_fraction": 1.0}
        )
        f["calls"] += row["calls"]
        f["max_abs"] = max(f["max_abs"], row["max_abs"])
        f["max_rel_l2"] = max(f["max_rel_l2"], row["max_rel_l2"])
        f["min_equal_fraction"] = min(f["min_equal_fraction"], row["min_equal_fraction"])
    return {"families": families, "per_engine_call": [series[key] for key in sorted(series)]}


def merge_operator_ms(ranks: list[dict[str, Any]], warmup: int) -> dict[str, float]:
    """Median over the steady backbone calls of the slowest rank's time per family."""
    import statistics

    per_call: dict[int, dict[str, float]] = {}
    for r in ranks:
        for row in r["operator_ms"]:
            if row["role"] != "backbone" or row["index"] < warmup:
                continue
            slot = per_call.setdefault(row["index"], {})
            for family, value in row.items():
                if family not in ("role", "index"):
                    slot[family] = max(slot.get(family, 0.0), value)
    names = sorted({f for slot in per_call.values() for f in slot})
    return {f: statistics.median([s.get(f, 0.0) for s in per_call.values()]) for f in names}
