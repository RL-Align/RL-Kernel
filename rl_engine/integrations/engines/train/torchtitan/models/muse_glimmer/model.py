# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""TorchTitan Muse Glimmer model whose forwards run the shared L1 strict model (plan W7, 6.3).

Ported from [I] origin/test-Inkling ae646522b
``rl_engine/integrations/orchestrators/miles/titan_models/inkling2/strict.py`` (strict model
class, fused-head ``lm_head(rows, targets=...)`` scoring seam, ``_skip_lm_head``, per-forward
readback) and shaped after [MI] Miles 95d7d277
``miles/backends/torchtitan_utils/models/glm5_next/{__init__,model}.py`` (a ``Decoder`` subclass
with its own ``state_dict_adapter_cls``). Unlike Inkling, the Miles/torchtitan Muse modules are
NOT reused (plan 0.1 item 3: torchtitan 45e33cd4 fuses wqkv/w13 and RoPE-permutes q/k).

* Module tree: TorchTitan ``Linear`` holders named 1:1 with the HF projections
  (``layers.{i}.self_attn.{q,k,v,gate,o}_proj``, ``layers.{i}.mlp.{gate,up,down}_proj``) and the
  four norm weights, so Miles' ``LoRATransform`` targets each HF projection exactly
  (``miles/backends/torchtitan_utils/lora.py:13-25``) and the HF PEFT names come out of
  ``state_dict_adapter.to_hf`` (``lora_names.py:15-27``).
* Forward: ``MuseStepLayout.from_positions`` (refuses any segment that is not 0..len-1), the L1
  ``embed``, one ``self.layers[i]`` MODULE call per layer (FSDP2 unshard / remat hooks fire), each
  running L1 ``decoder_layer`` over this layer's parameters plus the LoRA tensors read from
  TorchTitan's ``lora_a`` / ``lora_b`` parameters, then L1 ``final_norm``. Returns the final
  hidden ``[1, T, H]`` BF16 (``_skip_lm_head``, [TT] ``models/common/decoder.py:130,264-267``).
* Scoring: ``model.lm_head(rows [R, H], targets [R])`` is L1 ``MuseHead.selected_logprob`` over the
  valid vocabulary rows (padded rows never enter the logsumexp, plan 0.1 item 12). There is no
  logits path: ``targets=None`` raises.
* Dtypes: the frozen base is BF16 (plan 0.1 item 7); only LoRA masters may be FP32. Autocast is
  disabled inside the forward so no torch op is silently re-typed.
* TP: TP1 deployment. ``build_model_config`` raises ``TP>1 not yet qualified (milestone TP-F)``
  before any weight loads; the ``TPContext`` seam stays (``sharding.py``).
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor, nn
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.linear import Linear

from rl_engine.models.muse_glimmer.head import MuseHead
from rl_engine.models.muse_glimmer.lora import (
    EXCLUDED_TARGETS,
    LORA_TARGETS,
    MuseLayerLora,
    MuseLoraConfig,
    adapter_sha256,
    muse_lora_specs,
)
from rl_engine.models.muse_glimmer.model import (
    BACKENDS,
    TP1,
    MuseConfig,
    MuseHidden,
    MuseKernels,
    MuseLayerWeights,
    MuseModel,
    decoder_layer,
    embed,
)
from rl_engine.models.muse_glimmer.paged import MuseStepLayout
from rl_engine.ops.norm.fused_add_norm import final_norm

__all__ = [
    "BACKEND_ENV",
    "ENGINE",
    "READBACK_ENV",
    "MuseGlimmerTitanModel",
    "MuseNorm",
    "MuseTitanAttention",
    "MuseTitanBlock",
    "MuseTitanHead",
    "MuseTitanMlp",
    "TP_NOT_QUALIFIED",
    "lora_tensors",
    "require_tp1",
    "strict_contract",
    "trainer_adapter_sha256",
]

ENGINE = "miles-torchtitan"
READBACK_ENV = "RL_KERNEL_MUSE_READBACK_DIR"
BACKEND_ENV = "RL_KERNEL_MUSE_TITAN_BACKEND"
GEN_ENVS = ("RL_KERNEL_MUSE_OVERLAY", "RL_KERNEL_MUSE_GEN2", "RL_KERNEL_MUSE_GEN2_OPS", "RL_KERNEL_MUSE_OVERLAY_OPS")
TP_NOT_QUALIFIED = "TP>1 not yet qualified (milestone TP-F)"
_HF_PREFIX = "model.language_model."
_ATTN = ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")
_MLP = ("gate_proj", "up_proj", "down_proj")
_NORMS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)
# L1 MuseLayerWeights field -> (container, projection) in this module tree
_PROJECTIONS = {
    "q_proj": ("self_attn", "q_proj"),
    "k_proj": ("self_attn", "k_proj"),
    "v_proj": ("self_attn", "v_proj"),
    "gate_proj": ("self_attn", "gate_proj"),
    "o_proj": ("self_attn", "o_proj"),
    "mlp_gate_proj": ("mlp", "gate_proj"),
    "mlp_up_proj": ("mlp", "up_proj"),
    "mlp_down_proj": ("mlp", "down_proj"),
}


def require_tp1(world: int, where: str) -> None:
    """Plan 0.1 item 23: the one fail-closed TP check of this L2 entry point."""
    if int(world) != 1:
        raise RuntimeError(f"{TP_NOT_QUALIFIED}: {where} asked for TP{world}")


def _backend() -> str:
    raw = os.environ.get(BACKEND_ENV, "cuda")
    if raw not in BACKENDS:
        raise ValueError(f"{BACKEND_ENV}={raw!r} is not one of {BACKENDS}")
    return raw


def _dense(t: Tensor, name: str) -> Tensor:
    """This rank's full value of a parameter inside its own (unsharded) module call."""
    try:
        from torch.distributed.tensor import DTensor, Replicate
    except ImportError:  # pragma: no cover - torch always has it at the pin
        DTensor = ()  # type: ignore[assignment]
    if isinstance(t, DTensor):  # type: ignore[arg-type]
        if all(isinstance(p, Replicate) for p in t.placements):
            return t.to_local()
        raise RuntimeError(
            f"{name}: a sharded DTensor {t.placements} reached the strict forward (TP1 only; "
            "FSDP2 must have unsharded this module)"
        )
    return t


def _gathered(t: Tensor, name: str) -> Tensor:
    """A parameter of ANOTHER FSDP unit (the next layer's input norm): its full value.

    Outside its unit's forward an FSDP2 parameter is a ``Shard(0)`` DTensor; ``full_tensor`` is
    an all-gather (data movement only, every rank runs the same layer sequence)."""
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover
        DTensor = ()  # type: ignore[assignment]
    if isinstance(t, DTensor):  # type: ignore[arg-type]
        return t.full_tensor()
    return t


def _bf16(t: Tensor, name: str, shape: tuple[int, ...]) -> Tensor:
    if t.dtype != torch.bfloat16:
        raise TypeError(f"{name}: the frozen base must be BF16, got {t.dtype} (plan 0.1 item 7)")
    if tuple(t.shape) != shape:
        raise ValueError(f"{name}: shape {tuple(t.shape)} != {shape}")
    return t.detach()


def _is_lora(module: nn.Module) -> bool:
    return hasattr(module, "lora_a") and hasattr(module, "lora_b")


# ------------------------------------------------------------------ modules ---


class MuseNorm(Module):
    """A raw Muse norm weight ``[dim]`` (offset form ``1 + w``; L1 applies it). Never called."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(config.dim), requires_grad=False)

    def reset_parameters(self) -> None:  # torchtitan init hook; the checkpoint overwrites it
        with torch.no_grad():
            self.weight.zero_()

    def forward(self, *_args, **_kw):
        raise RuntimeError("Muse norms run inside the L1 strict layer, never as a module call")


class MuseTitanAttention(Module):
    """``self_attn``: q/k/v/gate/o projections, unfused, HF names."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        q_proj: Linear.Config
        k_proj: Linear.Config
        v_proj: Linear.Config
        gate_proj: Linear.Config
        o_proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        for name in _ATTN:
            setattr(self, name, getattr(config, name).build())

    def forward(self, *_args, **_kw):
        raise RuntimeError("Muse attention runs inside the L1 strict layer")


class MuseTitanMlp(Module):
    """``mlp``: gate/up/down projections, unfused, HF names."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        gate_proj: Linear.Config
        up_proj: Linear.Config
        down_proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        for name in _MLP:
            setattr(self, name, getattr(config, name).build())

    def forward(self, *_args, **_kw):
        raise RuntimeError("the Muse MLP runs inside the L1 strict layer")


class MuseTitanBlock(Module):
    """One decoder layer's parameters; forward = L1 ``decoder_layer`` over them."""

    # torchtitan's apply_fsdp_to_decoder reads ``block.feed_forward`` to find MoE experts
    # ([TT] torchtitan/distributed/fsdp.py:373); a strict Muse layer has none.
    feed_forward = None

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        index: int
        kind: str
        hidden: int
        input_layernorm: MuseNorm.Config
        post_attention_layernorm: MuseNorm.Config
        pre_feedforward_layernorm: MuseNorm.Config
        post_feedforward_layernorm: MuseNorm.Config
        self_attn: MuseTitanAttention.Config
        mlp: MuseTitanMlp.Config

    def __init__(self, config: Config):
        super().__init__()
        self.index = config.index
        self.kind = config.kind
        for name in _NORMS:
            setattr(self, name, getattr(config, name).build())
        self.self_attn = config.self_attn.build()
        self.mlp = config.mlp.build()
        # wired by the model (plain attributes, not submodules): the next layer's input norm,
        # the L1 config/kernels and the LoRA specs
        object.__setattr__(self, "_rlk_next_norm", None)
        object.__setattr__(self, "_rlk_ctx", None)

    def _projection(self, attr: str) -> nn.Module:
        container, name = _PROJECTIONS[attr]
        return getattr(getattr(self, container), name)

    def layer_weights(self, cfg: MuseConfig, schema: dict[str, tuple[int, ...]]) -> MuseLayerWeights:
        base = f"{_HF_PREFIX}layers.{self.index}."
        parts: dict[str, Any] = {}
        for name in _NORMS:
            key = f"{base}{name}.weight"
            parts[name] = _bf16(_dense(getattr(self, name).weight, key), key, schema[key])
        for attr, (container, proj) in _PROJECTIONS.items():
            key = f"{base}{container}.{proj}.weight"
            module = self._projection(attr)
            parts[attr] = _bf16(_dense(module.weight, key), key, schema[key])
        nxt = None
        if self._rlk_next_norm is not None:
            key = f"{_HF_PREFIX}layers.{self.index + 1}.input_layernorm.weight"
            nxt = _bf16(_gathered(self._rlk_next_norm.weight, key), key, schema[key])
        return MuseLayerWeights(
            index=self.index, kind=cfg.layer_types[self.index], next_input_layernorm=nxt, **parts
        )

    def _guarded_tensors(self) -> list[tuple[str, Tensor]]:
        """This layer's base tensors and LoRA factors as the strict layer reads them (FSDP-unsharded inside
        the unit). The optimizer only steps after the backward, so the LoRA factors are fixed between a
        layer's forward and its backward too (FIX_REVIEW M-2: LoRA inside the item-27 guard)."""
        out = []
        for name in _NORMS:
            out.append((name, _dense(getattr(self, name).weight, f"layers.{self.index}.{name}")))
        for attr in _PROJECTIONS:
            out.append((attr, _dense(self._projection(attr).weight, f"layers.{self.index}.{attr}")))
        ctx = self._rlk_ctx
        if ctx is not None and ctx.lora is not None:
            for target in ctx.lora.targets:
                container, proj = target.split(".")
                module = getattr(getattr(self, container), proj)
                for factor in ("lora_a", "lora_b"):
                    key = f"layers.{self.index}.{target}.{factor}"
                    out.append((key, _dense(getattr(module, factor).weight, key)))
        return out

    def _guard_anchor(self) -> Tensor | None:
        """A grad-requiring LoRA parameter of this layer: puts the check into the backward graph even when
        the layer input needs no grad (layer 0)."""
        ctx = self._rlk_ctx
        if ctx.lora is None:
            return None
        container, proj = ctx.lora.targets[0].split(".")
        w = getattr(getattr(self, container), proj).lora_a.weight
        return w if w.requires_grad else None

    def check_weights(self, sums: Tensor) -> None:
        now = _weight_sums(self._guarded_tensors())
        if not torch.equal(now, sums):
            names = [name for name, _ in self._guarded_tensors()]
            moved = [names[i] for i in range(min(len(names), now.numel())) if not torch.equal(now[i], sums[i])]
            raise RuntimeError(
                f"layer {self.index}: weights changed between forward and backward (position-aware digest "
                f"differs for {moved}; plan 0.1 item 27)"
            )

    def layer_lora(self) -> MuseLayerLora | None:
        ctx = self._rlk_ctx
        if ctx.lora is None:
            return None
        factors = {}
        for target in ctx.lora.targets:
            container, proj = target.split(".")
            module = getattr(getattr(self, container), proj)
            a = _dense(module.lora_a.weight, f"layers.{self.index}.{target}.lora_a")
            b = _dense(module.lora_b.weight, f"layers.{self.index}.{target}.lora_b")
            factors[target] = (a, b)
        return MuseLayerLora(factors, ctx.lora_specs, ctx.lora.scale)

    def forward(
        self, residual: Tensor, normed: Tensor, layout: MuseStepLayout
    ) -> tuple[Tensor, Tensor | None]:
        ctx = self._rlk_ctx
        if ctx is None or ctx.kernels is None:
            raise RuntimeError("block is not bound to a strict Muse model")
        w_i = self.layer_weights(ctx.config, ctx.schema)
        if torch.is_grad_enabled():
            # plan 0.1 item 27: record this layer's base-weight content and re-check it inside the
            # layer's backward (after FSDP's pre-backward unshard, before its reshard)
            sums = _weight_sums(self._guarded_tensors())
            ctx.guard.record(self.index, sums)
            anchor = self._guard_anchor()
            if anchor is not None or residual.requires_grad:
                residual = _LayerWeightCheck.apply(residual, anchor, self, sums)
                ctx.guard.armed += 1
            else:
                ctx.guard.skipped += 1  # FIX_REVIEW m-1: counted, and refused by weight_guard_report()
        else:
            ctx.guard.record(self.index, None)
        out = decoder_layer(
            w_i,
            MuseHidden(residual, normed),
            layout,
            TP1,
            None,
            self.layer_lora(),
            kernels=ctx.kernels,
        )
        return out.residual, out.normed


class MuseTitanHead(Linear):
    """``lm_head``: stored ``[padded_vocab, H]`` BF16; forward = L1 ``MuseHead.selected_logprob``
    over the valid rows ``[:vocab]``. No logits path."""

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        vocab: int = 0

    def __init__(self, config: Config):
        super().__init__(config)
        if not 0 < config.vocab <= config.out_features:
            raise ValueError(f"valid vocabulary {config.vocab} outside (0, {config.out_features}]")
        self.vocab = config.vocab
        self.weight.requires_grad_(False)
        object.__setattr__(self, "_rlk_ctx", None)

    def forward(self, x: Tensor, targets: Tensor | None = None) -> Tensor:
        """FP32 ``log p(targets)`` ``[R]`` of final-normed BF16 rows ``x [R, H]``."""
        if targets is None:
            raise RuntimeError(
                "strict Muse lm_head returns selected-token logprobs only: call "
                "lm_head(rows, targets=...) (there are no logits to score)"
            )
        ctx = self._rlk_ctx
        if ctx is None or ctx.kernels is None:
            raise RuntimeError("lm_head is not bound to a strict Muse model")
        if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] != ctx.config.hidden:
            raise ValueError(f"lm_head rows must be BF16 [R, {ctx.config.hidden}], got "
                             f"{x.dtype} {tuple(x.shape)}")
        if targets.shape != x.shape[:1]:
            raise ValueError("one target per row")
        targets = targets.to(device=x.device, dtype=torch.int64)
        weight = _dense(self.weight, "lm_head.weight")
        if weight.dtype != torch.bfloat16:
            raise TypeError(f"lm_head.weight must be BF16, got {weight.dtype}")
        valid = weight[: self.vocab]
        head = MuseHead(SimpleNamespace(lm_head=valid, config=ctx.config, tp=TP1),
                        backend=ctx.logprob_backend)
        with torch.autocast(x.device.type, enabled=False):
            return head.selected_logprob(x.contiguous(), targets)


# ------------------------------------------------------------- model guard ---


def _weight_sums(named: list[tuple[str, Tensor]]) -> Tensor:
    """Exact position-aware integer digest per tensor (``muse_strict.position_digest``: row- and
    column-weighted int32 words, no host sync, <= 128 MiB transient). FIX_REVIEW M-2: the former int16 /
    int32 sums kept their value when a regather permuted or misplaced 4-byte blocks (wrong FSDP2 shard
    order, swapped rows). Version counters are not used: FSDP2 re-gathers storage and NCCL / ``.data``
    writes do not bump them."""
    from rl_engine.integrations.common.muse_strict import position_digests

    return position_digests([t for _, t in named])  # one Triton launch per layer on CUDA, bit-equal


class _LayerWeightCheck(torch.autograd.Function):
    """Identity on the layer input whose backward re-checks the layer's base-weight checksum."""

    @staticmethod
    def forward(ctx, x, anchor, block, sums):  # noqa: ARG004 - anchor only puts us in the graph
        ctx.block = block
        ctx.sums = sums
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        ctx.block.check_weights(ctx.sums)
        ctx.block._rlk_ctx.guard.checked += 1
        return grad, None, None, None


class _WeightGuard:
    """Per forward: the layers that ran (``seen``; forward evidence ``layers``) and, in grad mode, their
    base-weight checksums (plan 0.1 item 27, checked by :class:`_LayerWeightCheck` in each layer's
    backward)."""

    def __init__(self) -> None:
        self.seen: dict[int, Tensor | None] = {}
        self.checked = 0
        # FIX_REVIEW m-1: per train() call (MuseGlimmerTitanModel.weight_guard_report): grad forwards, checks
        # inserted, layers whose check could not be inserted
        self.grad_forwards = 0
        self.armed = 0
        self.skipped = 0

    def reset(self) -> None:
        self.seen = {}

    def record(self, index: int, sums: Tensor | None) -> None:
        if index in self.seen:
            raise RuntimeError(f"layer {index} ran twice in one forward")
        self.seen[index] = sums


# -------------------------------------------------------------------- model ---


@dataclass
class _Ctx:
    config: MuseConfig
    schema: dict[str, tuple[int, ...]]
    backend: str
    logprob_backend: str
    rope_length: int
    lora: MuseLoraConfig | None = None
    lora_specs: dict[str, Any] = field(default_factory=dict)
    kernels: MuseKernels | None = None
    guard: _WeightGuard = field(default_factory=_WeightGuard)


class MuseGlimmerTitanModel(Decoder):
    """The strict Muse Glimmer text decoder as a TorchTitan model (see module docstring)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        rlk_text_config: dict = field(default_factory=dict)
        """The checkpoint's ``text_config`` (L1 ``MuseConfig.from_text_config`` input)."""
        rlk_variant: str = ""
        rlk_layers: int = 0
        rlk_checkpoint: str = ""

        @property
        def first_full_attention(self) -> None:
            # no torchtitan Attention modules: the L1 layer owns attention
            return None

        def get_nparams_and_flops(self, model: nn.Module, seq_len: int) -> tuple[int, int]:
            nparams = sum(p.numel() for p in model.parameters())
            cfg = MuseConfig.from_text_config(
                self.rlk_text_config, self.rlk_variant, layers=self.rlk_layers
            )
            attn = 6 * cfg.num_layers * cfg.q_heads * cfg.head_dim * seq_len
            return nparams, 6 * nparams + attn

    def __init__(self, config: Config):
        require_tp1(_tp_world(), "MuseGlimmerTitanModel")
        super().__init__(config)
        if type(self.lm_head) is not MuseTitanHead:
            raise TypeError("strict Muse config must build MuseTitanHead")
        cfg = MuseConfig.from_text_config(
            config.rlk_text_config, config.rlk_variant, layers=config.rlk_layers
        )
        from rl_engine.models.muse_glimmer.workload import text_weight_schema

        backend = _backend()
        _require_gen2_env()
        self.rlk_config = cfg
        self.rlk_variant = cfg.variant.name
        self.rlk_strict = True
        self._skip_lm_head = True
        ctx = _Ctx(
            config=cfg,
            schema=text_weight_schema(cfg.schema_config()),
            backend=backend,
            logprob_backend=backend,
            rope_length=min(int(config.max_context_length), cfg.max_context),
        )
        self._rlk = ctx
        blocks = list(self.layers.values())
        if len(blocks) != cfg.num_layers:
            raise ValueError(f"{len(blocks)} blocks for {cfg.num_layers} layers")
        for i, block in enumerate(blocks):
            object.__setattr__(block, "_rlk_ctx", ctx)
            nxt = blocks[i + 1].input_layernorm if i + 1 < len(blocks) else None
            object.__setattr__(block, "_rlk_next_norm", nxt)
        object.__setattr__(self.lm_head, "_rlk_ctx", ctx)
        ctx.lora = self._detect_lora(blocks)
        if ctx.lora is not None:
            ctx.lora_specs = muse_lora_specs(cfg, ctx.lora)
        self._to_bf16_base()
        self.rlk_contract: str | None = None  # set once kernels are built (device known)
        self._forwards = 0
        self._digest_cache: tuple[tuple[Any, ...], str] | None = None
        self._base: tuple[str, dict[str, int]] | None = None
        self._trip_seen = 0
        self._marker_written = False
        self._bind_miles_head()

    # ---------------------------------------------------------------- setup ---

    def _detect_lora(self, blocks) -> MuseLoraConfig | None:
        """Read Miles' LoRATransform result; refuse anything the strict path lacks."""
        for name, module in self.named_modules():
            if not _is_lora(module):
                continue
            short = name.split(".", 2)[-1] if name.startswith("layers.") else name
            if short in EXCLUDED_TARGETS or short.rsplit(".", 1)[-1] in ("lm_head", "tok_embeddings") \
                    or short == "self_attn.gate_proj":
                raise ValueError(
                    f"LoRA on {name} is refused: the attention output gate, lm_head and the "
                    "embeddings are never adapted (plan 0.1 item 4)"
                )
            if short not in LORA_TARGETS:
                raise ValueError(f"LoRA on {name} is not a strict Muse target {LORA_TARGETS}")
        per_layer = []
        for block in blocks:
            found = {}
            for target in LORA_TARGETS:
                container, proj = target.split(".")
                module = getattr(getattr(block, container), proj)
                if _is_lora(module):
                    rank = int(module.lora_a.weight.shape[0])
                    found[target] = (rank, float(module._lora_scaling))
            per_layer.append(found)
        if not any(per_layer):
            return None
        first = per_layer[0]
        if any(layer != first for layer in per_layer):
            raise ValueError("every layer must carry the same LoRA targets, rank and alpha")
        ranks = {r for r, _ in first.values()}
        scales = {s for _, s in first.values()}
        if len(ranks) != 1 or len(scales) != 1:
            raise ValueError(f"one LoRA rank/scale for all targets, got {ranks} / {scales}")
        rank, scale = ranks.pop(), scales.pop()
        return MuseLoraConfig(rank=rank, alpha=scale * rank, targets=tuple(first))

    def _to_bf16_base(self) -> None:
        """Frozen base parameters become BF16 (torchtitan builds under its FP32 default dtype,
        ``training.dtype``); LoRA ``lora_a`` / ``lora_b`` masters stay as built."""
        lora_ids = {
            id(p)
            for m in self.modules()
            if _is_lora(m)
            for p in (*m.lora_a.parameters(), *m.lora_b.parameters())
        }
        for module in self.modules():
            for pname, param in list(module.named_parameters(recurse=False)):
                if id(param) in lora_ids:
                    continue
                if param.dtype != torch.bfloat16:
                    setattr(module, pname,
                            nn.Parameter(param.detach().to(torch.bfloat16), requires_grad=False))
                else:
                    param.requires_grad_(False)
        if self.enable_weight_tying:
            raise ValueError("Muse Glimmer checkpoints do not tie lm_head to the embedding")

    def _bind_miles_head(self) -> None:
        """Track M's ``hooks.bind_strict_head`` when that module is on the tree."""
        import importlib
        import importlib.util

        name = "rl_engine.integrations.orchestrators.miles.hooks"
        if importlib.util.find_spec(name) is None:
            return  # standalone tree (no track-M hooks): nothing to bind
        hooks = importlib.import_module(name)  # an import error inside it raises
        bind = getattr(hooks, "bind_strict_head", None)
        if bind is None:
            raise RuntimeError("orchestrators.miles.hooks has no bind_strict_head (API drift)")
        bind(self)

    def init_states(self, *, buffer_device=None) -> None:
        super().init_states(buffer_device=buffer_device)
        self._rlk.kernels = None  # rebuilt on the real device at the first forward

    def _kernels(self, device: torch.device) -> MuseKernels:
        ctx = self._rlk
        if ctx.kernels is None or ctx.kernels.cos.device != device:
            ctx.kernels = MuseKernels.build(
                ctx.config, ctx.backend, device=device, rope_length=ctx.rope_length
            )
            from rl_engine.integrations.common import muse_strict

            muse_strict.install_fixed_leaf_tripwire()
            self._trip_seen = muse_strict.fixed_leaf_calls()
            self.rlk_contract = strict_contract(self)
            self._base_digest()
            self._write_marker()
        return ctx.kernels

    # -------------------------------------------------------------- forward ---

    def forward(
        self,
        tokens: Tensor,
        positions: Tensor | None = None,
        attention_metadata: Any = None,
        **_kw: Any,
    ) -> Tensor:
        if positions is None:
            raise ValueError("strict Muse forward needs packed positions")
        ids = tokens.reshape(-1)
        pos = positions.reshape(-1)
        if ids.shape != pos.shape:
            raise ValueError(f"tokens {tuple(tokens.shape)} and positions {tuple(positions.shape)}")
        if ids.dtype not in (torch.int64, torch.int32):
            raise TypeError(f"tokens must be integer ids, got {ids.dtype}")
        layout = MuseStepLayout.from_positions(pos)
        kernels = self._kernels(ids.device)
        ctx = self._rlk
        ctx.guard.reset()
        cfg = ctx.config
        with torch.autocast(ids.device.type, enabled=False):
            first = list(self.layers.values())[0]
            emb_key = f"{_HF_PREFIX}embed_tokens.weight"
            ln0_key = f"{_HF_PREFIX}layers.0.input_layernorm.weight"
            emb = _bf16(_gathered(self.tok_embeddings.weight, emb_key), emb_key, ctx.schema[emb_key])
            ln0 = _bf16(_gathered(first.input_layernorm.weight, ln0_key), ln0_key, ctx.schema[ln0_key])
            x = embed(
                SimpleNamespace(
                    tp=TP1,
                    config=cfg,
                    embed_tokens=emb,
                    layers=(SimpleNamespace(input_layernorm=ln0),),
                ),
                ids.long(),
            )
            residual, normed = x.residual, x.normed
            for block in self.layers.values():
                residual, normed = block(residual, normed, layout)
            if normed is not None:
                raise RuntimeError("the last layer must close without a next-layer norm")
            norm_key = f"{_HF_PREFIX}norm.weight"
            norm_w = _bf16(_gathered(self.norm.weight, norm_key), norm_key, ctx.schema[norm_key])
            hidden = final_norm(residual, norm_w, eps=cfg.rms_eps)
        self._forwards += 1
        if torch.is_grad_enabled():
            ctx.guard.grad_forwards += 1
        self._write_evidence(rows=int(ids.numel()), layers=len(ctx.guard.seen))
        # a fresh tensor, not a view: FSDP2's pre-backward hook on a view output is dropped by
        # any in-place op downstream
        return hidden.unsqueeze(0).clone()

    # ------------------------------------------------------------- evidence ---

    def evidence_model(self) -> MuseModel:
        """An L1 ``MuseModel`` view over this model's kernels/head (no weights copied), so
        ``kernel_ids`` / ``forward_evidence`` are L1's own definitions."""
        ctx = self._rlk
        if ctx.kernels is None:
            raise RuntimeError("kernels are built at the first forward")
        view = MuseModel.__new__(MuseModel)
        view.weights = SimpleNamespace(  # type: ignore[assignment]
            layers=tuple(range(ctx.config.num_layers)), tp=TP1, embed_tokens=None
        )
        view.config = ctx.config
        view.kernels = ctx.kernels
        view.head = MuseHead(SimpleNamespace(lm_head=None, config=ctx.config, tp=TP1),
                             backend=ctx.logprob_backend)
        view.lora = None
        view._adapters_disabled = False
        return view

    def lora_tensors(self) -> dict[str, Tensor]:
        return lora_tensors(self)

    def weight_guard_report(self, *, reset: bool = True) -> dict[str, Any]:
        """FIX_REVIEW m-1, at runtime: since the last report, every grad forward inserted the item-27 check in
        every layer and every inserted check ran in a backward (``checked == armed == layers x grad
        forwards``, nothing skipped, at least one grad forward). The Miles actor hook calls it after each
        ``train(rollout_id)`` and raises on ``ok`` False; the record goes into the backward evidence."""
        g = self._rlk.guard
        layers = self._rlk.config.num_layers
        rep = {"layers": layers, "grad_forwards": g.grad_forwards, "armed": g.armed, "checked": g.checked,
               "skipped": g.skipped}
        rep["ok"] = (g.grad_forwards >= 1 and g.skipped == 0
                     and g.armed == g.checked == layers * g.grad_forwards)
        if reset:
            g.grad_forwards = g.armed = g.checked = g.skipped = 0
        return rep

    def _base_digest(self) -> str:
        """``base_sha256`` of the frozen base as the strict layers read it: the per-tensor digest of every
        HF-named text weight (``lm_head`` cropped to the vocabulary), the same name table and digest as
        SGLang's weight views (``common.muse_strict``), so the gate compares both sides' base bytes.
        Computed once (the base is frozen; item 27 guards forward->backward)."""
        if self._base is None:
            from rl_engine.integrations.common.muse_strict import digest_table_sha256, tensor_digest

            ctx = self._rlk
            table: dict[str, int] = {}

            def add(name: str, t: Tensor, rows: int | None = None) -> None:
                # gathered (each tensor belongs to its own FSDP unit) and cropped like SGLang's handed views
                t = _gathered(t, name)
                if rows is not None:
                    t = t[:rows]
                table[name] = tensor_digest(_bf16(t, name, ctx.schema[name]))

            vocab = self.lm_head.vocab
            add(f"{_HF_PREFIX}embed_tokens.weight", self.tok_embeddings.weight, vocab)
            add(f"{_HF_PREFIX}norm.weight", self.norm.weight)
            add("lm_head.weight", self.lm_head.weight, vocab)
            for block in self.layers.values():
                base = f"{_HF_PREFIX}layers.{block.index}."
                for name in _NORMS:
                    add(f"{base}{name}.weight", getattr(block, name).weight)
                for attr, (container, proj) in _PROJECTIONS.items():
                    add(f"{base}{container}.{proj}.weight", block._projection(attr).weight)
            self._base = (digest_table_sha256(table), table)
        return self._base[0]

    def _unwrapped_class(self) -> type:
        """The strict model class under FSDP2's dynamic subclass (``abc.FSDP<cls>``)."""
        for cls in type(self).__mro__:
            if cls.__module__ == __name__ and cls.__name__ == "MuseGlimmerTitanModel":
                return cls
        raise RuntimeError(f"{type(self)} does not derive from the strict MuseGlimmerTitanModel")

    def _write_marker(self) -> None:
        root = os.environ.get(READBACK_ENV)
        cls = self._unwrapped_class()
        tp_world = _tp_world()
        record = {
            "schema": "rlk.muse.strict_marker.v1",
            "side": "trainer",
            "engine": ENGINE,
            "module": cls.__module__,
            "cls": cls.__qualname__,
            "wrapper_cls": type(self).__qualname__,
            "strict": bool(self.rlk_strict and self._rlk.kernels is not None),
            "contract": self.rlk_contract,
            "tree": _git_tree(),
            "variant": self.rlk_variant,
            "tp_rank": 0,
            "tp_world": tp_world,
            "gen2": {k: os.environ.get(k) for k in GEN_ENVS},
            "backend": self._rlk.backend,
            "layers": self._rlk.config.num_layers,
            "lora": None if self._rlk.lora is None else self._rlk.lora.peft_config(),
            "base_sha256": self._base[0] if self._base else None,
            "rank": _rank(),
        }
        print(
            f"RLK strict MuseGlimmer contract={record['contract']} tree={record['tree']} "
            f"variant={record['variant']} tp=0/{tp_world} side=trainer module={record['module']}",
            file=sys.stderr,
            flush=True,
        )
        if root and not self._marker_written:
            os.makedirs(root, exist_ok=True)
            path = Path(root) / f"marker-trainer-{socket.gethostname()}-{os.getpid()}.json"
            path.write_text(json.dumps(record, indent=1, sort_keys=True))
        self._marker_written = True

    def _write_evidence(self, *, rows: int, layers: int) -> None:
        from rl_engine.integrations.common import muse_strict

        trip = muse_strict.fixed_leaf_calls()
        fixed_leaf, self._trip_seen = trip - self._trip_seen, trip
        root = os.environ.get(READBACK_ENV)
        if not root:
            # FIX_REVIEW m-6: the fail-closed counters hold with or without a readback dir
            if layers != self._rlk.config.num_layers or not muse_strict.fallback_free(trip - fixed_leaf):
                raise RuntimeError(
                    f"strict trainer forward incomplete: {layers} of {self._rlk.config.num_layers} layers, "
                    f"{fixed_leaf} gen-1 fixed-leaf GEMMs under gen 2"
                )
            return
        view = self.evidence_model()
        lora = None
        rollout_id, weight_version = _miles_step()
        fields: dict[str, Any] = {"base_sha256": self._base_digest(), "weight_version": weight_version}
        if self._rlk.lora is not None:
            lora = [True]  # any non-None layer marks "adapters ran" for L1's evidence rule
            fields["adapter_sha256"] = trainer_adapter_sha256(self, rollout_id)
        record = view.forward_evidence(
            side="trainer",
            engine=ENGINE,
            mode="train" if torch.is_grad_enabled() else "score",
            rows=rows,
            lora=lora,
            **fields,
        )
        # the layers that RAN and a gen-1 fixed-leaf GEMM under gen 2 (review: evidence from counters,
        # not from the configuration)
        record["layers"] = int(layers)
        record["fallback_free"] = bool(record["fallback_free"]) and muse_strict.fallback_free(trip - fixed_leaf)
        rank = _rank()
        os.makedirs(root, exist_ok=True)
        with open(Path(root) / f"trainer-rank{rank}-{os.getpid()}.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "forward": self._forwards, "rollout_id": rollout_id,
                                "fixed_leaf_calls": fixed_leaf, "record": record}) + "\n")
        if not record["fallback_free"] or record["layers"] != self._rlk.config.num_layers:
            raise RuntimeError(
                f"strict trainer forward evidence incomplete: {record['layers']} of "
                f"{self._rlk.config.num_layers} layers, {fixed_leaf} gen-1 fixed-leaf GEMMs under gen 2"
            )


def _miles_step() -> tuple[int | None, int | None]:
    """(rollout id, weight version) from Track M's hooks when they run this process: the weight version
    of rollout ``r`` is the number of adapter exports so far (export k is installed as version k + 1)."""
    hooks = sys.modules.get("rl_engine.integrations.orchestrators.miles.hooks")
    if hooks is None:
        return None, None
    state = hooks.STATE
    exports = len(state["exports"])
    return state["rollout_id"], (exports if exports else None)


def _require_gen2_env() -> None:
    """Under gen 2 the trainer dX runs cuBLASLt without split-K: both values must be set at process
    start (plan 0.1 item 28, out-gen2/REPORT.md)."""
    from rl_engine.integrations.common.muse_strict import gen2_requested

    if not gen2_requested():
        return
    want = {"CUBLASLT_WORKSPACE_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":16:8"}
    bad = {k: os.environ.get(k) for k, v in want.items() if os.environ.get(k) != v}
    if bad:
        raise RuntimeError(f"gen-2 trainer needs {want} at process start, got {bad}")


def _tp_world() -> int:
    # spmd_mesh_size returns 1 when no SPMD mesh is active ([TT] distributed/spmd_types.py:107-115);
    # no exception is swallowed here
    from torchtitan.distributed.spmd_types import spmd_mesh_size

    return int(spmd_mesh_size("tp"))


def _rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _git_tree() -> str:
    root = Path(__file__).resolve().parents[6]
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD^{tree}"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        return out.stdout.strip() + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# ----------------------------------------------------------------- helpers ---


def lora_tensors(model: MuseGlimmerTitanModel) -> dict[str, Tensor]:
    """This model's LoRA parameters under L1 HF PEFT names (no prefix), logical (TP1)."""
    ctx = model._rlk
    if ctx.lora is None:
        return {}
    out = {}
    for block in model.layers.values():
        for target in ctx.lora.targets:
            container, proj = target.split(".")
            module = getattr(getattr(block, container), proj)
            base = f"{_HF_PREFIX}layers.{block.index}.{target}"
            out[f"{base}.lora_A.weight"] = _gathered(module.lora_a.weight, base)
            out[f"{base}.lora_B.weight"] = _gathered(module.lora_b.weight, base)
    return out


def _param_version(p: Tensor) -> tuple[int, ...]:
    """In-place version of a LoRA parameter. Under FSDP2 the parameter is a ``Shard(0)`` DTensor: an
    optimizer step updates its LOCAL shard in place and bumps only the local tensor's counter, not the
    DTensor wrapper's (release mgpu DP2: the cached digest stayed at the pre-step value)."""
    loc = getattr(p, "_local_tensor", None)
    if loc is None:
        return (p._version,)
    return (p._version, id(loc), loc._version)


def trainer_adapter_sha256(model: MuseGlimmerTitanModel, step: Any = None) -> str | None:
    """L1 ``adapter_sha256`` of the BF16 adapters this forward uses. Cached per (``step``, the in-place
    version counters of the LoRA PARAMETERS themselves): the optimizer updates them in place, which bumps
    their versions (the gathered ``full_tensor`` copies the old key used were fresh tensors every call, so
    the digest went stale after an optimizer step: review lens bits 1)."""
    ctx = model._rlk
    if ctx.lora is None:
        return None
    params = []
    for block in model.layers.values():
        for target in ctx.lora.targets:
            container, proj = target.split(".")
            module = getattr(getattr(block, container), proj)
            params += [module.lora_a.weight, module.lora_b.weight]
    key = (step, *(id(p) for p in params), *(_param_version(p) for p in params))
    cached = model._digest_cache
    if cached is not None and cached[0] == key:
        return cached[1]
    tensors = lora_tensors(model)
    digest = adapter_sha256({k: v.detach().to(torch.bfloat16) for k, v in tensors.items()})
    model._digest_cache = (key, digest)
    return digest


def strict_contract(model: MuseGlimmerTitanModel) -> str:
    """The strict-marker contract id: ``"+".join(sorted(kernel ids))`` of the L1 forward
    evidence this model's forwards produce (LoRA profile id included when adapters are
    configured). Read from L1 (``MuseModel.kernel_ids`` / ``forward_evidence``), never a literal.
    ``RL_KERNEL_MUSE_GEN2=1`` without the FULL gen-2 + overlay set raises
    (``common.muse_strict.check_gen2_contract``, plan 0.1 item 28)."""
    view = model.evidence_model()
    ids = list(view.kernel_ids)
    if model._rlk.lora is not None:
        record = view.forward_evidence(
            side="trainer", engine=ENGINE, mode="score", rows=1, lora=[True],
            adapter_sha256="0" * 64,
        )
        ids = list(record["kernel_ids"])
    from rl_engine.integrations.common.muse_strict import check_gen2_contract

    # item 28: under RL_KERNEL_MUSE_GEN2=1 every gen-2 and overlay op of this L1 must be named
    check_gen2_contract(ids)
    return "+".join(sorted(ids))
