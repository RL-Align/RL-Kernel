# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 LoRA adapter contract (RFC #1015 row 29).

What this module fixes, so that trainer, replay and rollout engine agree:

* **Targets.** Exactly the base linears that exist as ``*.weight`` matrices in the released
  checkpoint and carry no fused arithmetic of their own: for each of the three streams
  ``x`` (video), ``a`` (audio), ``c`` (caption) the joint-attention ``*_qkv`` and ``*_proj``;
  the dense MLP ``linear_fc1`` / ``linear_fc2`` (Mini: every block; Pro: block 0 and the
  condition streams); and, on Pro MoE blocks, the per-expert ``experts.linear_fc1/fc2``.
  Not targets: AdaLN ``modulate_proj``, norms, ``r_embed``, router, embeddings, the
  final layer. :func:`lora_targets` derives the set from
  :func:`rl_engine.reference.vidu_s3.block.block_weight_shapes`, so it follows the checkpoint.
* **Arithmetic (unmerged, never folded into W).** ``y = bf16(x W^T + s * ((x A^T) B^T))``,
  ``s = alpha / rank``, frozen ``W [N, K]``, ``A [r, K]``, ``B [N, r]``; ``z = x A^T`` stays fp32,
  base and low-rank terms are fp32 GEMM outputs added in fp32, one rounding. This is the row 17
  arithmetic (:mod:`rl_engine.backends.cuda.vidu_s3.dense_mlp`) applied to every dense target.
  Per-expert LoRA arithmetic is row 20's grouped GEMM; here experts are only declared,
  validated and synced.
* **Initialisation.** ``B = 0``, ``A`` Kaiming-style uniform: a fresh adapter is bitwise the base.
* **Sync.** The rollout engine owns fixed device buffers per target
  (:class:`RolloutAdapter`). :meth:`RolloutAdapter.sync` copies a trainer adapter into them
  *in place*: same storage, same pointers, so a captured CUDA graph (row 39) replays the new
  weights without re-capture. A spec change (rank, alpha, key set, shape, dtype) is refused.
* **Fail closed.** :func:`validate_adapter` rejects unknown targets, missing targets, wrong
  shapes or dtypes and non-finite values.

Quantized bases (W4A8 / INT8, rows 21-22) are not covered: the contract is the BF16 base.
Nothing here reads or stores weights.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal, get_args

import torch
from torch import Tensor

from rl_engine.models.vidu_s3.config import ViduS3Config
from rl_engine.reference.vidu_s3.block import block_weight_shapes

# no "torch": cuBLAS is the released MLP path of ``dense_mlp`` and takes no LoRA
Gemm = Literal["tma", "tc", "ieee"]
KINDS = ("qkv", "proj", "mlp_fc1", "mlp_fc2", "expert_fc1", "expert_fc2")
CONTRACT = "y = bf16(x W^T + s * ((x A^T) B^T)); z fp32; fp32 add; one rounding; B=0 at init"


class AdapterError(ValueError):
    """Raised (fail closed) when an adapter does not satisfy the contract."""


@dataclass(frozen=True)
class Target:
    key: str  # full checkpoint key, e.g. ``vidu_blocks.0.self_attention.x_qkv.weight``
    layer: int
    kind: str
    out_features: int
    in_features: int
    experts: int = 0  # > 0: per-expert LoRA, weight layout [E, in, out]


def _kind_of(name: str) -> str | None:
    if name.endswith("_qkv.weight"):
        return "qkv"
    if name.endswith("_proj.weight") and name.startswith("self_attention."):
        return "proj"
    if name.endswith("experts.linear_fc1.weight"):
        return "expert_fc1"
    if name.endswith("experts.linear_fc2.weight"):
        return "expert_fc2"
    if name.endswith("linear_fc1.weight") and "_mlp." in name:
        return "mlp_fc1"
    if name.endswith("linear_fc2.weight") and "_mlp." in name:
        return "mlp_fc2"
    return None


def lora_targets(
    cfg: ViduS3Config,
    layers: Iterable[int] | None = None,
    kinds: Iterable[str] = KINDS,
) -> dict[str, Target]:
    """Every LoRA target of ``layers`` (default: all), keyed by full checkpoint key.

    Editing backbones have no audio stream, so they have no audio targets.
    """
    want = set(kinds)
    unknown = want - set(KINDS)
    if unknown:
        raise AdapterError(f"unknown target kinds {sorted(unknown)}")
    out: dict[str, Target] = {}
    for layer in range(cfg.num_layers) if layers is None else layers:
        if not 0 <= layer < cfg.num_layers:
            raise AdapterError(f"layer {layer} is outside [0, {cfg.num_layers})")
        for name, (shape, _dtype) in block_weight_shapes(cfg, layer).items():
            kind = _kind_of(name)
            if kind is None or kind not in want:
                continue
            if not cfg.is_avatar and name.startswith(("self_attention.a_", "a_mlp.")):
                continue
            key = f"vidu_blocks.{layer}.{name}"
            if kind.startswith("expert"):
                e, k_in, n_out = shape  # [E, in, out]
                out[key] = Target(key, layer, kind, n_out, k_in, experts=e)
            else:
                n_out, k_in = shape
                out[key] = Target(key, layer, kind, n_out, k_in)
    return out


@dataclass(frozen=True)
class LoRASpec:
    rank: int
    alpha: float
    dtype: torch.dtype = torch.bfloat16
    kinds: tuple[str, ...] = KINDS

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise AdapterError("rank must be positive")
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise AdapterError("alpha must be finite and positive")
        if self.dtype not in (torch.bfloat16, torch.float32):
            raise AdapterError(f"adapter dtype {self.dtype} not supported (bf16 or fp32)")

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


@dataclass
class Adapter:
    """Trainer-side adapter: ``tensors[key] = (A, B)``; ``version`` counts optimizer updates."""

    spec: LoRASpec
    tensors: dict[str, tuple[Tensor, Tensor]]
    version: int = 0
    layers: tuple[int, ...] = field(default_factory=tuple)

    def parameters(self) -> list[Tensor]:
        return [t for pair in self.tensors.values() for t in pair]


def _ab_shapes(t: Target, rank: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if t.experts:
        return (t.experts, rank, t.in_features), (t.experts, t.out_features, rank)
    return (rank, t.in_features), (t.out_features, rank)


def init_adapter(
    cfg: ViduS3Config,
    layers: Sequence[int],
    spec: LoRASpec,
    *,
    seed: int,
    device: torch.device | str = "cpu",
    layer_devices: Sequence[torch.device | str] | None = None,
    b_zero: bool = True,
) -> Adapter:
    """``A`` uniform in ``±1/sqrt(K)``, ``B`` zero (``b_zero=False``: small random B, for tests).

    ``layer_devices`` (one per entry of ``layers``) puts each pair on the card of its block, for a
    fixture whose blocks are spread over several cards; the values do not depend on it.
    """
    if layer_devices is not None and len(layer_devices) != len(layers):
        raise AdapterError(f"{len(layer_devices)} layer devices for {len(layers)} layers")
    where = dict(zip(layers, layer_devices)) if layer_devices is not None else {}
    g = torch.Generator(device="cpu").manual_seed(seed)
    tensors: dict[str, tuple[Tensor, Tensor]] = {}
    for key, t in lora_targets(cfg, layers, spec.kinds).items():
        a_shape, b_shape = _ab_shapes(t, spec.rank)
        bound = 1.0 / math.sqrt(t.in_features)
        a = (torch.rand(a_shape, generator=g) * 2 - 1) * bound
        b = torch.zeros(b_shape) if b_zero else torch.randn(b_shape, generator=g) * bound
        tensors[key] = (
            a.to(spec.dtype).to(where.get(t.layer, device)).requires_grad_(True),
            b.to(spec.dtype).to(where.get(t.layer, device)).requires_grad_(True),
        )
    return Adapter(spec, tensors, 0, tuple(layers))


def validate_adapter(
    cfg: ViduS3Config,
    adapter: Adapter,
    *,
    checkpoint_keys: Iterable[str] | None = None,
) -> None:
    """Raise :class:`AdapterError` listing every violation (nothing is repaired)."""
    spec = adapter.spec
    problems: list[str] = []
    want = lora_targets(cfg, adapter.layers, spec.kinds)
    if not want:
        problems.append(f"no target: layers {adapter.layers}, kinds {spec.kinds}")
    for key in sorted(set(want) - set(adapter.tensors)):
        problems.append(f"missing target {key}")
    for key in sorted(set(adapter.tensors) - set(want)):
        problems.append(f"unknown target {key}")
    for key, (a, b) in adapter.tensors.items():
        t = want.get(key)
        if t is None:
            continue
        a_shape, b_shape = _ab_shapes(t, spec.rank)
        for label, x, shape in (("A", a, a_shape), ("B", b, b_shape)):
            if tuple(x.shape) != shape:
                problems.append(f"{key}.{label}: shape {tuple(x.shape)} != {shape}")
            if x.dtype != spec.dtype:
                problems.append(f"{key}.{label}: dtype {x.dtype} != {spec.dtype}")
            if not bool(torch.isfinite(x.detach().float()).all().item()):
                problems.append(f"{key}.{label}: non-finite values")
    if checkpoint_keys is not None:
        have = set(checkpoint_keys)
        for key in sorted(set(want) - have):
            problems.append(f"target {key} is not a key of the checkpoint")
    if problems:
        extra = f" (+{len(problems) - 20} more)" if len(problems) > 20 else ""
        raise AdapterError("; ".join(problems[:20]) + extra)


# ----------------------------------------------------------------------------- arithmetic


def _check_gemm(gemm: str) -> None:
    if gemm not in get_args(Gemm):
        raise AdapterError(f"gemm must be one of {get_args(Gemm)}, got {gemm!r}")


def _dm():
    # imported lazily: the strict dense path needs Triton and a CUDA device
    from rl_engine.backends.cuda.vidu_s3 import dense_mlp as dm

    return dm


class _LoRALinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, a, b, scale, gemm):
        dm = _dm()
        y32, z = dm._linear32(x, w, dm.LoRA(a, b, scale), gemm)
        ctx.save_for_backward(x, w, a, b, z)
        ctx.scale, ctx.gemm = scale, gemm
        return y32.to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        dm = _dm()
        x, w, a, b, z = ctx.saved_tensors
        need_x, _, need_a, need_b = ctx.needs_input_grad[:4]
        dy = dy.contiguous()
        if ctx.gemm in ("tc", "tma") and dy.dtype != torch.bfloat16:
            dy = dy.to(torch.bfloat16)
        low, d_a, d_b = dm._lora_backward(
            dy, x, z, dm.LoRA(a, b, ctx.scale), ctx.gemm, need_a, need_b, need_x
        )
        dx = None
        if need_x:
            dx = (dm._dx(dy, w, ctx.gemm, lora=True) + low).to(x.dtype)
        return dx, None, d_a, d_b, None, None


def lora_linear(
    x: Tensor, w: Tensor, a: Tensor, b: Tensor, scale: float, gemm: Gemm = "tc"
) -> Tensor:
    """Unmerged ``bf16(x W^T + s (x A^T) B^T)``; frozen ``W`` gets no gradient."""
    if w.requires_grad:
        raise AdapterError("the base weight is frozen: set requires_grad_(False)")
    _check_gemm(gemm)
    x2 = x.contiguous().view(-1, x.shape[-1])
    return _LoRALinearFn.apply(x2, w, a, b, scale, gemm).view(*x.shape[:-1], w.shape[0])


def base_linear(x: Tensor, w: Tensor, gemm: Gemm = "tc") -> Tensor:
    """The base ``bf16(x W^T)`` on the same fixed-order GEMM (what ``B = 0`` must reproduce)."""
    _check_gemm(gemm)
    x2 = x.contiguous().view(-1, x.shape[-1])
    y, _ = _dm()._linear32(x2, w, None, gemm)
    return y.to(x.dtype).view(*x.shape[:-1], w.shape[0])


def merged_weight(w: Tensor, a: Tensor, b: Tensor, scale: float) -> Tensor:
    """``bf16(W + s B A)``: what a merge would store. Used only to measure the merge error."""
    return (w.float() + scale * (b.float() @ a.float())).to(w.dtype)


# ----------------------------------------------------------------------------- rollout side


@dataclass(frozen=True)
class SyncRecord:
    version: int
    tensors: int
    bytes: int
    pointers_unchanged: bool
    digest: str


class RolloutAdapter:
    """Fixed device buffers the rollout engine reads; :meth:`sync` overwrites them in place."""

    def __init__(self, template: Adapter, device: torch.device | str | None = None):
        self.spec = template.spec
        self.layers = template.layers
        self.version = -1
        self.buffers: dict[str, tuple[Tensor, Tensor]] = {}
        for key, (a, b) in template.tensors.items():
            dev = device if device is not None else a.device
            self.buffers[key] = (
                torch.zeros(a.shape, dtype=a.dtype, device=dev),
                torch.zeros(b.shape, dtype=b.dtype, device=dev),
            )

    def pointers(self) -> tuple[int, ...]:
        return tuple(t.data_ptr() for pair in self.buffers.values() for t in pair)

    def digest(self) -> str:
        h = hashlib.sha256()
        for key in sorted(self.buffers):
            for t in self.buffers[key]:
                data = t.detach().contiguous().cpu()
                if data.dtype == torch.bfloat16:
                    data = data.view(torch.int16)
                h.update(key.encode())
                h.update(data.numpy().tobytes())
        return h.hexdigest()

    def sync(self, adapter: Adapter) -> SyncRecord:
        """Copy ``adapter`` in. Refuses any spec / key / shape / dtype change."""
        if adapter.spec != self.spec or adapter.layers != self.layers:
            raise AdapterError("adapter spec or layers differ from the rollout buffers")
        if set(adapter.tensors) != set(self.buffers):
            raise AdapterError("adapter target set differs from the rollout buffers")
        # check every target before the first copy: a refused sync leaves the buffers as they were
        for key, pair in adapter.tensors.items():
            for src, dst in zip(pair, self.buffers[key]):
                if src.shape != dst.shape or src.dtype != dst.dtype:
                    raise AdapterError(
                        f"{key}: {tuple(src.shape)}/{src.dtype} vs buffer "
                        f"{tuple(dst.shape)}/{dst.dtype}"
                    )
        before = self.pointers()
        n = size = 0
        with torch.no_grad():
            for key, pair in adapter.tensors.items():
                for src, dst in zip(pair, self.buffers[key]):
                    dst.copy_(src)
                    n += 1
                    size += dst.numel() * dst.element_size()
        self.version = adapter.version
        return SyncRecord(adapter.version, n, size, self.pointers() == before, self.digest())

    def lora(self, key: str) -> tuple[Tensor, Tensor, float]:
        a, b = self.buffers[key]
        return a, b, self.spec.scale
