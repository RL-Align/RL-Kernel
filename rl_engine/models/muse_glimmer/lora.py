# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict unmerged LoRA for the L1 Muse Glimmer model, numeric profile ``muse-lora-v1``.

Trainer and rollout run the same arithmetic over the frozen BF16 base. For a host projection
``y = [G](x, W)`` (BF16), an adapter ``A [r, in]`` and ``B [out, r]`` (FP32 masters or BF16
transport, cast to BF16 here, so both give the same bits) and ``scale = alpha / r``::

    h = [G](x, A)                            BF16 [T, r]; a row-parallel host's sum over its
                                             sharded input runs on the canonical TP tree
    e = [G](-h, B)                           BF16 [T, out], the negated up-projection
    y = BF16(FP32(y) + (-scale) * FP32(e))   one FP32 add (the product is exact), one rounding

Every GEMM is ``fixed_leaf_linear`` ([G]) and ``r`` is whole 32-term leaves. ``scale`` must be
a BF16 value, so ``scale * e`` is exact in FP32 and a kernel may fuse the multiply into the add
without changing a bit. RNE is symmetric, so ``(-scale) * e`` equals ``scale * (h B^T)`` wherever
it is nonzero; an exact GEMM zero is ``+0``, which ``-scale`` turns into ``-0``, the only addend
that leaves every float unchanged (``-0 + +0`` is ``+0``). An all-zero ``B``, the usual
initialization, therefore reproduces the base projection bit for bit, signed zeros included:
the reference policy (adapters disabled) is the policy at initialization. The path always runs
when a target is configured, ``B == 0`` included: no data-dependent branch and no host read, one
operator sequence (and CUDA graph) whatever the adapter values.

Backward (autograd): a column host's ``lora_B`` input gradient folds the rank roots on the
canonical TP tree, as a row host's ``lora_A`` forward does (see ``lora_projection`` in
``tp_canonical_tree``); every other product is local [G]. TP placement follows the strict
weight-sync ``ShardSpec``s: column hosts (``q``, MLP ``gate``/``up``) replicate ``A`` and split
``B`` with their output, ``k``/``v`` split ``B`` by whole KV heads (replicated past TP2, which
is rollout only), row hosts (``o``, ``down``) split ``A`` with their input and replicate ``B``.

Adapters are inputs, not module state: the trainer wraps its parameters
(:meth:`MuseLora.from_tensors`) and the rollout installs BF16 copies of what it receives
(:func:`install_adapters`). Tensors use HF PEFT names, ``<module>.lora_A.weight`` and
``<module>.lora_B.weight`` with ``<module>`` the host's HF name. The default targets are q/k/v/o
and the MLP gate/up/down at rank 32, alpha 64 (scale 2.0); the attention output gate
(``self_attn.gate_proj``), ``lm_head`` and the embeddings are never targets.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import cache
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import torch
from torch import Tensor

from rl_engine.integrations.common.weight_sync_identity import (
    ShardSpec,
    WeightSyncPolicy,
    tensor_logical_sha256,
)
from rl_engine.models.muse_glimmer import gen2_lora
from rl_engine.models.muse_glimmer.tp_canonical_tree import (
    COLUMN_PARALLEL,
    GEMM_TREE_LEAF,
    ROW_PARALLEL,
    CanonicalTreeError,
    ProjectionSpec,
    TreeLinear,
    canonical_column_parallel_group,
    canonical_row_parallel_linear,
    fixed_leaf_tree_linear,
    lora_projection,
    reference_tree_linear,
)
from rl_engine.models.muse_glimmer.weight_sync import (
    muse_glimmer_shard_specs,
    reject_fused_projections,
)
from rl_engine.models.muse_glimmer.workload import (
    CANONICAL_TP,
    MuseGlimmerWorkloadError,
    text_weight_schema,
)
from rl_engine.ops.gemm.det_gemm import fixed_leaf_linear
from rl_engine.utils.logger import logger

if TYPE_CHECKING:
    from rl_engine.models.muse_glimmer.model import MuseConfig, MuseModel

__all__ = [
    "EXCLUDED_TARGETS",
    "LORA_TARGETS",
    "PROFILE",
    "SKIP_ADAPTER_SYNC_ENV",
    "LoraFactors",
    "MuseLayerLora",
    "MuseLora",
    "MuseLoraConfig",
    "MuseLoraSpec",
    "adapter_sha256",
    "export_adapters",
    "init_adapters",
    "install_adapters",
    "lora_delta",
    "lora_profile",
    "muse_lora_specs",
]

PROFILE = "muse-lora-v1"
LORA_TARGETS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
EXCLUDED_TARGETS = ("self_attn.gate_proj", "lm_head", "embed_tokens")
# Negative control: receive and check the adapters but keep the installed ones.
SKIP_ADAPTER_SYNC_ENV = "RL_KERNEL_MUSE_SKIP_ADAPTER_SYNC"
COLUMN, KV, ROW = "column", "kv", "row"
Backend = Literal["cuda", "triton", "reference"]
_FACTORS = ("lora_A", "lora_B")
_LAYERS = "model.language_model.layers."
_PEFT_PREFIX = "base_model.model."
_KINDS = {
    "self_attn.k_proj": KV,
    "self_attn.v_proj": KV,
    "self_attn.o_proj": ROW,
    "mlp.down_proj": ROW,
}


def _check_scale(scale: Any) -> float:
    """``scale`` must be a positive finite BF16 value (so ``scale * e`` is exact in FP32)."""
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise MuseGlimmerWorkloadError(f"LoRA scale must be a number, got {scale!r}")
    scale = float(scale)
    try:
        (bits,) = struct.unpack("<I", struct.pack("<f", scale))
    except OverflowError:
        bits = 0x7F800000
    if (
        not math.isfinite(scale)
        or scale <= 0
        or struct.unpack("<f", struct.pack("<I", bits))[0] != scale
        or bits & 0xFFFF
    ):
        raise MuseGlimmerWorkloadError(
            f"LoRA scale alpha / rank = {scale!r} must be a positive BF16 value (e.g. 64 / 32)"
        )
    return scale


@dataclass(frozen=True)
class MuseLoraConfig:
    """Rank, alpha and targets (fully qualified host names, kept in canonical order)."""

    rank: int = 32
    alpha: float = 64.0
    targets: tuple[str, ...] = LORA_TARGETS

    def __post_init__(self) -> None:
        if type(self.rank) is not int or self.rank < 1 or self.rank % GEMM_TREE_LEAF:
            raise MuseGlimmerWorkloadError(
                f"LoRA rank must be a positive multiple of {GEMM_TREE_LEAF} (whole [G] leaves), "
                f"got {self.rank!r}"
            )
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)):
            raise MuseGlimmerWorkloadError(f"LoRA alpha must be a number, got {self.alpha!r}")
        object.__setattr__(self, "alpha", float(self.alpha))
        _check_scale(self.scale)
        if isinstance(self.targets, str) or not self.targets:
            raise MuseGlimmerWorkloadError("LoRA targets must be a non-empty sequence of names")
        targets = list(self.targets)
        for target in targets:
            if target in EXCLUDED_TARGETS or str(target).rsplit(".", 1)[-1] in EXCLUDED_TARGETS:
                raise MuseGlimmerWorkloadError(
                    f"{target!r} is never a LoRA target (the attention output gate, lm_head and "
                    "the embeddings run unadapted)"
                )
            if target not in LORA_TARGETS:
                raise MuseGlimmerWorkloadError(
                    f"unknown LoRA target {target!r}; use fully qualified names from "
                    f"{LORA_TARGETS}"
                )
        if len(set(targets)) != len(targets):
            raise MuseGlimmerWorkloadError(f"duplicate LoRA targets {targets}")
        object.__setattr__(self, "targets", tuple(t for t in LORA_TARGETS if t in targets))

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def modules(self, num_layers: int) -> list[str]:
        """HF module names of every adapted projection, layer-major in target order."""
        return [f"{_LAYERS}{i}.{t}" for i in range(num_layers) for t in self.targets]

    def adapters(self, num_layers: int) -> list[dict[str, Any]]:
        """Strict weight-sync adapter metadata (``target``, ``rank``, ``alpha`` bits)."""
        alpha = struct.pack("<d", self.alpha).hex()
        return [
            {"target": module, "rank": self.rank, "alpha_ieee754_le_hex": alpha}
            for module in sorted(self.modules(num_layers))
        ]

    def peft_config(self) -> dict[str, Any]:
        """HF PEFT ``LoraConfig`` fields of these adapters."""
        return {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.rank,
            "lora_alpha": self.alpha,
            "target_modules": list(self.targets),
            "lora_dropout": 0.0,
            "bias": "none",
            "use_rslora": False,
            "use_dora": False,
            "rlkernel_profile": PROFILE,
        }

    @classmethod
    def from_peft_config(cls, peft: Mapping[str, Any]) -> MuseLoraConfig:
        """Read an HF PEFT LoRA config; any feature the strict path lacks fails closed.

        A ``target_modules`` entry matches a host as PEFT matches module names (equal, or a
        ``.``-suffix), so a bare ``gate_proj`` also names the attention output gate and fails.
        """
        kind = getattr(peft.get("peft_type", "LORA"), "value", peft.get("peft_type", "LORA"))
        if str(kind).upper() != "LORA":
            raise MuseGlimmerWorkloadError(f"PEFT type {kind!r} is not LoRA")
        if peft.get("rlkernel_profile", PROFILE) != PROFILE:
            raise MuseGlimmerWorkloadError(f"LoRA profile {peft['rlkernel_profile']!r}")
        refused = {
            "lora_dropout": float(peft.get("lora_dropout") or 0.0) != 0.0,
            "bias": peft.get("bias", "none") not in ("none", None),
            "use_rslora": bool(peft.get("use_rslora")),
            "use_dora": bool(peft.get("use_dora")),
            "fan_in_fan_out": bool(peft.get("fan_in_fan_out")),
            "rank_pattern": bool(peft.get("rank_pattern")),
            "alpha_pattern": bool(peft.get("alpha_pattern")),
            "modules_to_save": bool(peft.get("modules_to_save")),
            "layers_to_transform": peft.get("layers_to_transform") is not None,
            "exclude_modules": bool(peft.get("exclude_modules")),
            "target_parameters": bool(peft.get("target_parameters")),
            "lora_bias": bool(peft.get("lora_bias")),
            # pissa / olora / loftq / eva / corda rewrite the base weights.
            "init_lora_weights": peft.get("init_lora_weights", True) is not True,
            "trainable_token_indices": bool(peft.get("trainable_token_indices")),
            "layer_replication": bool(peft.get("layer_replication")),
            "alora_invocation_tokens": bool(peft.get("alora_invocation_tokens")),
        }
        bad = sorted(k for k, v in refused.items() if v)
        if bad:
            raise MuseGlimmerWorkloadError(f"PEFT options the strict LoRA path lacks: {bad}")
        entries = peft.get("target_modules")
        if isinstance(entries, str) or not entries:
            raise MuseGlimmerWorkloadError(
                f"target_modules must list fully qualified projections, got {entries!r}"
            )
        hosts = (*LORA_TARGETS, *EXCLUDED_TARGETS)
        targets: list[str] = []
        for entry in entries:
            matched = [h for h in hosts if h == entry or h.endswith(f".{entry}")]
            if not matched:
                raise MuseGlimmerWorkloadError(f"target_modules entry {entry!r} matches nothing")
            targets += matched
        if "r" not in peft or "lora_alpha" not in peft:
            raise MuseGlimmerWorkloadError("a PEFT LoRA config needs r and lora_alpha")
        return cls(rank=peft["r"], alpha=peft["lora_alpha"], targets=tuple(set(targets)))


@dataclass(frozen=True)
class MuseLoraSpec:
    """Logical placement of one target's adapter; ``tree`` is its factor on the TP tree."""

    target: str
    kind: str
    in_features: int
    out_features: int
    rank: int
    kv_heads: int
    tree: ProjectionSpec

    def local_a_shape(self, world: int) -> tuple[int, int]:
        if self.kind == ROW:
            return (self.rank, self.in_features // world)
        return (self.rank, self.in_features)

    def local_b_shape(self, world: int) -> tuple[int, int]:
        if self.kind == ROW:
            return (self.out_features, self.rank)
        parts = min(world, self.kv_heads) if self.kind == KV else world
        return (self.out_features // parts, self.rank)


def muse_lora_specs(config: MuseConfig, lora: MuseLoraConfig) -> dict[str, MuseLoraSpec]:
    """Per target, from the model's own dimensions (variant, toy and layer cut alike)."""
    schema = text_weight_schema({**config.schema_config(), "num_hidden_layers": 1})
    specs = {}
    for target in lora.targets:
        out_features, in_features = schema[f"{_LAYERS}0.{target}.weight"]
        kind = _KINDS.get(target, COLUMN)
        host = ProjectionSpec(
            target, ROW_PARALLEL if kind == ROW else COLUMN_PARALLEL, in_features, out_features
        )
        try:
            tree = lora_projection(host, lora.rank)
        except CanonicalTreeError as exc:
            raise MuseGlimmerWorkloadError(f"LoRA on {target}: {exc}") from exc
        specs[target] = MuseLoraSpec(
            target, kind, in_features, out_features, lora.rank, config.kv_heads, tree
        )
    return specs


def lora_profile() -> str:
    """The numeric profile adapted projections run: ``muse-lora-v1``, or with the gen-2 switch
    on (``gen2_lora``) ``muse-lora-v1+gen2.lora.seg8_lora_fp32_sm90.v1``."""
    return f"{PROFILE}+{gen2_lora.LORA_TAG}" if gen2_lora.lora_active() else PROFILE


@cache
def _tree_linear(backend: str) -> TreeLinear:
    return reference_tree_linear if backend == "reference" else fixed_leaf_tree_linear(backend)


def _tp(tp: Any) -> tuple[int, int, Any]:
    """``(rank, world, collective)`` of a ``TPContext`` (``None``: TP1)."""
    return (0, 1, None) if tp is None else (tp.rank, tp.world, tp.collective)


def lora_delta(
    x: Tensor,
    a: Tensor,
    b: Tensor,
    scale: float,
    tp: Any,
    spec: MuseLoraSpec,
    *,
    backend: Backend,
    base: Tensor | None = None,
) -> Tensor:
    """The adapter's contribution to ``spec.target`` on this TP rank (module docstring).

    ``x`` is the host's packed BF16 input as this rank holds it (a row host's input shard),
    ``a`` / ``b`` this rank's FP32 or BF16 shards, ``tp`` the model's ``TPContext``. With
    ``base``, the host's BF16 output, returns ``BF16(FP32(base) + delta)``, the one add;
    without it, the FP32 ``delta``.
    """
    if gen2_lora.lora_active():
        raise MuseGlimmerWorkloadError(
            f"{spec.target}: RL_KERNEL_MUSE_GEN2 lora is on; the gen-1 delta must not run "
            "(adapted projections go through gen2_lora.lora_linear)"
        )
    scale = _check_scale(scale)
    _, world, collective = _tp(tp)
    if a.dtype not in (torch.float32, torch.bfloat16) or b.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        raise MuseGlimmerWorkloadError(f"{spec.target}: LoRA factors must be FP32 or BF16")
    a16 = a.to(torch.bfloat16).contiguous()
    b16 = b.to(torch.bfloat16).contiguous()
    local_in = spec.local_a_shape(world)[1]
    if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != local_in:
        raise MuseGlimmerWorkloadError(f"{spec.target}: LoRA input must be BF16 [T, {local_in}]")
    if a16.shape != spec.local_a_shape(world) or b16.shape != spec.local_b_shape(world):
        raise MuseGlimmerWorkloadError(
            f"{spec.target}: LoRA shards A {tuple(a.shape)} / B {tuple(b.shape)} are not "
            f"{spec.local_a_shape(world)} / {spec.local_b_shape(world)} at TP{world}"
        )
    if base is not None and (
        base.dtype != torch.bfloat16 or tuple(base.shape) != (x.shape[0], b16.shape[0])
    ):
        raise MuseGlimmerWorkloadError(f"{spec.target}: base output does not match the adapter")
    linear = _tree_linear(backend)
    if spec.kind == ROW:
        h = canonical_row_parallel_linear(x, a16, spec.tree, collective=collective, linear=linear)
        e = fixed_leaf_linear(h.neg(), b16, backend=backend)
    else:
        h = fixed_leaf_linear(x, a16, backend=backend)
        if b16.shape[0] * world == spec.out_features:
            (e,) = canonical_column_parallel_group(
                h.neg(), [b16], [spec.tree], collective=collective, linear=linear
            )
        else:
            # Whole KV heads replicated across ranks: a rank's dh would count its replicas.
            if torch.is_grad_enabled() and (x.requires_grad or a.requires_grad or b.requires_grad):
                raise NotImplementedError(
                    f"{spec.target}: LoRA gradients with KV heads replicated at TP{world} need "
                    "the trainer's split KV storage; train at TP <= 2"
                )
            e = fixed_leaf_linear(h.neg(), b16, backend=backend)
    if base is None:
        return e.float() * (-scale)
    return torch.add(base, e, alpha=-scale)


class LoraFactors(NamedTuple):
    """One target's adapter on this rank, as :func:`lora_delta` takes it."""

    a: Tensor
    b: Tensor
    scale: float
    spec: MuseLoraSpec


@dataclass(frozen=True)
class MuseLayerLora:
    """One decoder layer's adapters on this TP rank: target -> ``(A, B)``."""

    factors: Mapping[str, tuple[Tensor, Tensor]]
    specs: Mapping[str, MuseLoraSpec]
    scale: float

    def get(self, target: str) -> LoraFactors | None:
        pair = self.factors.get(target)
        return None if pair is None else LoraFactors(*pair, self.scale, self.specs[target])


def _canonical_names(tensors: Mapping[str, Tensor]) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for name, tensor in tensors.items():
        key = name.removeprefix(_PEFT_PREFIX)
        if key in out:
            raise MuseGlimmerWorkloadError(f"adapter tensor {key} is given twice")
        out[key] = tensor
    reject_fused_projections(list(out))
    return out


def _shard_specs(config: MuseConfig, lora: MuseLoraConfig) -> dict[str, ShardSpec]:
    policy = WeightSyncPolicy(muse_glimmer_shard_specs(config.schema_config()), CANONICAL_TP)
    specs, _ = policy.specs("unmerged", lora.adapters(config.num_layers))
    return {name: spec for name, spec in specs.items() if name not in policy.shard_specs}


@dataclass(frozen=True)
class MuseLora:
    """A model's adapters on one TP rank, the per-layer ``lora`` input of the forwards.

    ``sha256`` and ``weight_version`` identify the logical BF16 adapters it was installed from
    (rollout); a trainer's wrapped parameters leave them ``None`` (their values change with every
    optimizer step), so its forward evidence names the digest explicitly.
    """

    config: MuseLoraConfig
    layers: tuple[MuseLayerLora, ...]
    tp: Any = None
    sha256: str | None = None
    weight_version: int | None = None
    shard_specs: Mapping[str, ShardSpec] = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, index: int) -> MuseLayerLora:
        return self.layers[index]

    def __iter__(self) -> Iterator[MuseLayerLora]:
        return iter(self.layers)

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, Tensor],
        model_config: MuseConfig,
        config: MuseLoraConfig,
        tp: Any = None,
        *,
        local_shards: bool = False,
        sha256: str | None = None,
        weight_version: int | None = None,
    ) -> MuseLora:
        """Wrap HF PEFT-named FP32 or BF16 adapters without copying them (a trainer's
        parameters keep their gradients). Logical tensors are cut to this rank's shards with
        the weight-sync ``ShardSpec``s; ``local_shards=True`` takes shards as they are. A
        missing, extra or misshapen tensor raises."""
        rank, world, _ = _tp(tp)
        named = _canonical_names(tensors)
        shard_specs = _shard_specs(model_config, config)
        missing = sorted(set(shard_specs) - set(named))
        extra = sorted(set(named) - set(shard_specs))
        if missing or extra:
            raise MuseGlimmerWorkloadError(
                f"adapter tensors differ from {config.targets} x {model_config.num_layers} "
                f"layers: missing={missing[:4]} extra={extra[:4]}"
            )
        specs = muse_lora_specs(model_config, config)
        layers = []
        for i in range(model_config.num_layers):
            factors = {}
            for target in config.targets:
                pair = []
                for factor in _FACTORS:
                    name = f"{_LAYERS}{i}.{target}.{factor}.weight"
                    t, spec = named[name], shard_specs[name]
                    if not isinstance(t, Tensor) or t.dtype not in (torch.float32, torch.bfloat16):
                        raise MuseGlimmerWorkloadError(f"{name}: expected an FP32 or BF16 tensor")
                    want = spec.local_shape(world) if local_shards else spec.shape
                    if tuple(t.shape) != want:
                        raise MuseGlimmerWorkloadError(
                            f"{name}: shape {tuple(t.shape)} != {want} (TP{world}, "
                            f"{'local' if local_shards else 'logical'})"
                        )
                    pair.append(t if local_shards else spec.shard(t, rank, world))
                factors[target] = (pair[0], pair[1])
            layers.append(MuseLayerLora(factors, specs, config.scale))
        return cls(config, tuple(layers), tp, sha256, weight_version, shard_specs)

    def map(self, fn: Callable[[Tensor], Tensor], **changes: Any) -> MuseLora:
        """The same adapters with ``fn`` applied to every tensor."""
        layers = tuple(
            replace(layer, factors={t: (fn(a), fn(b)) for t, (a, b) in layer.factors.items()})
            for layer in self.layers
        )
        return replace(self, layers=layers, **changes)

    def named_tensors(self) -> dict[str, Tensor]:
        """This rank's shards under HF PEFT names."""
        out = {}
        for i, layer in enumerate(self.layers):
            for target, pair in layer.factors.items():
                for factor, t in zip(_FACTORS, pair, strict=True):
                    out[f"{_LAYERS}{i}.{target}.{factor}.weight"] = t
        return out

    def readback(self) -> list[dict[str, Any]]:
        """``StrictWeightInstallAdapter.readback_installed_lora_adapters`` entries."""
        extra = gen2_lora.lora_readback_fields()
        return [
            {"target": module, "rank": self.config.rank, "scaling": self.config.scale, **extra}
            for module in sorted(self.config.modules(len(self.layers)))
        ]


def adapter_sha256(tensors: Mapping[str, Tensor]) -> str:
    """SHA-256 over BF16 adapters by name, shape and bytes: the identity a trainer's export
    and every rollout install compare (the adapter ack)."""
    records = []
    for name in sorted(tensors):
        t = tensors[name]
        if not isinstance(t, Tensor) or t.dtype != torch.bfloat16:
            raise MuseGlimmerWorkloadError(f"{name}: the adapter digest covers BF16 bytes only")
        records.append([name, list(t.shape), tensor_logical_sha256(t)])
    blob = json.dumps(records, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def init_adapters(
    model_config: MuseConfig,
    config: MuseLoraConfig,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> dict[str, Tensor]:
    """PEFT's default start, logical and HF PEFT-named: ``A`` kaiming-uniform (``a = sqrt 5``,
    so ``U(-1/sqrt(in), 1/sqrt(in))``) from one CPU generator in layer and target order, and
    ``B = 0``. Every rank and both sides draw the same bytes from the same seed."""
    g = torch.Generator().manual_seed(seed)
    specs = muse_lora_specs(model_config, config)
    out = {}
    for i in range(model_config.num_layers):
        for target, spec in specs.items():
            a = torch.empty(spec.rank, spec.in_features)
            torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            module = f"{_LAYERS}{i}.{target}"
            out[f"{module}.lora_A.weight"] = a.to(device=device, dtype=dtype)
            out[f"{module}.lora_B.weight"] = torch.zeros(
                spec.out_features, spec.rank, device=device, dtype=dtype
            )
    return out


def _gather(name: str, local: Tensor, spec: ShardSpec, collective: Any, world: int) -> Tensor:
    gathered = collective.all_gather(local.unsqueeze(0).contiguous())
    parts = spec.parts(world)
    copies = world // parts
    pieces = [gathered[p * copies] for p in range(parts)]
    for r in range(world):
        if not torch.equal(gathered[r].view(torch.int16), pieces[r // copies].view(torch.int16)):
            raise MuseGlimmerWorkloadError(f"{name}: TP rank {r} holds a different replica")
    logical = pieces[0] if parts == 1 else torch.cat(pieces, dim=spec.dim)
    if tuple(logical.shape) != spec.shape:
        raise MuseGlimmerWorkloadError(f"{name}: gathered {tuple(logical.shape)} != {spec.shape}")
    return logical.contiguous()


def export_adapters(lora: MuseLora) -> dict[str, Tensor]:
    """The logical BF16 adapters under HF PEFT names: the bytes every rollout installs.

    At TP > 1 every rank calls this in the same order; each tensor is gathered over the TP
    collective (data movement only, replicas must agree bit for bit) and reassembled.
    """
    _, world, collective = _tp(lora.tp)
    out = {}
    for name, t in lora.named_tensors().items():
        local = t.detach().to(torch.bfloat16, copy=True).contiguous()
        if world > 1:
            local = _gather(name, local, lora.shard_specs[name], collective, world)
        out[name] = local
    return out


def install_adapters(
    model: MuseModel,
    tensors: Mapping[str, Tensor],
    cfg: MuseLoraConfig,
    tp_rank: int = 0,
    tp: int = 1,
    *,
    weight_version: int | None = None,
) -> dict[str, Any]:
    """Install received logical adapters into ``model.lora`` as this rank's BF16 shards.

    All or nothing: the installed adapters change only after every tensor is checked and
    copied. With ``RL_KERNEL_MUSE_SKIP_ADAPTER_SYNC=1`` (negative control) the adapters are
    received and checked, and the previous ones (or none) stay installed; adapters start at
    ``B == 0``, the base bits, so the control shows mismatches only once an optimizer step has
    moved them (from the second step on). Returns the record:
    the digest of the received BF16 bytes, whether they were installed, and the digest of the
    adapters now active.
    """
    rank, world, _ = _tp(model.weights.tp)
    if (tp_rank, tp) != (rank, world):
        raise MuseGlimmerWorkloadError(
            f"install for TP rank {tp_rank} of {tp} into a model loaded as rank {rank} of {world}"
        )
    bf16 = {}
    for name, t in _canonical_names(tensors).items():
        if not isinstance(t, Tensor) or t.dtype not in (torch.float32, torch.bfloat16):
            raise MuseGlimmerWorkloadError(f"{name}: expected an FP32 or BF16 tensor")
        bf16[name] = t.detach().to(torch.bfloat16)
    digest = adapter_sha256(bf16)
    device = model.weights.embed_tokens.device
    lora = MuseLora.from_tensors(
        bf16, model.config, cfg, model.weights.tp, sha256=digest, weight_version=weight_version
    ).map(lambda t: t.to(device=device, copy=True).contiguous())
    record = {
        "profile": lora_profile(),
        **gen2_lora.lora_readback_fields(),
        "sha256": digest,
        "weight_version": weight_version,
        "tensors": len(bf16),
        "tp_rank": tp_rank,
        "tp": tp,
    }
    if os.environ.get(SKIP_ADAPTER_SYNC_ENV) == "1":
        logger.warning("Muse LoRA: %s=1, adapters NOT installed", SKIP_ADAPTER_SYNC_ENV)
        active = None if model.lora is None else model.lora.sha256
        return {**record, "installed": False, "active_sha256": active}
    model.lora = lora
    return {**record, "installed": True, "active_sha256": digest}
