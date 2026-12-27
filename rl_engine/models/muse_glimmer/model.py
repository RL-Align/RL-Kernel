# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""L1 strict Muse Glimmer text model: the numeric core every engine adapter calls.

One functional :func:`decoder_layer` over raw HF-named weights; :func:`forward_train`
(autograd, optional recompute) and :func:`forward_paged` (prefill, chunked prefill, decode
over paged KV) are loops over it, so training and rollout run the same operator sequence::

    embed -> weightless norm -> input_layernorm(0)
    per layer: q/k/v/gate [G] -> F2 qk-norm, q scale, RoPE (sliding) -> F3 local window /
               F4 global NoPE gated attention -> o [G] -> F1 post-attn + residual + pre-ff
               -> gate/up [G] -> F5 SwiGLU -> down [G]
               -> F1 post-ff + residual + input_layernorm(i + 1)   (last layer: post-ff + add)
    final norm -> MuseHead (selected log-probability / sampling logits)

With adapters (``lora.py``), each targeted projection adds its strict unmerged LoRA delta once;
the attention output gate, ``lm_head`` and the embeddings are never adapted.

Every operator is reached through ``rl_engine.ops`` with an explicit backend (``"cuda"``,
``"triton"`` or the CPU-capable ``"reference"``); nothing falls back. Because each strict
operator is batch- and layout-invariant, a token's bytes do not depend on whether it was
computed in a training pack, a prefill, a chunked prefill or a decode step.

The configuration comes from the HF ``text_config`` and a registered variant; only the
kernel envelope (head width 128, eps, q scale, RoPE theta, window, softcap) is held to the
pins, so toy and layer-cut weights run the same code. Arithmetic is TP1; :class:`TPContext`
is the seam for the TP canonical-tree work, which raises until it lands.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from rl_engine.backends.cuda.gemm import seg8_sm100 as seg8_sm100_backend
from rl_engine.backends.extension import sm100_build
from rl_engine.contracts.operators.gated_attention import HEAD_DIM, MAX_CONTEXT
from rl_engine.integrations.common.weights import WeightManifestValidationError
from rl_engine.models.muse_glimmer import gen2
from rl_engine.models.muse_glimmer import overlay as _overlay_res_f1
from rl_engine.models.muse_glimmer.loader import (
    LAYER_CUT,
    WeightSource,
    layer_cut_note,
    open_weight_source,
)
from rl_engine.models.muse_glimmer import gen2_lora
from rl_engine.models.muse_glimmer.lora import LoraFactors, MuseLayerLora, MuseLora, lora_delta
from rl_engine.models.muse_glimmer.lora import lora_profile
from rl_engine.models.muse_glimmer.paged import MuseLayerKV, MuseStepKV, MuseStepLayout
from rl_engine.models.muse_glimmer.weight_sync import (
    muse_glimmer_shard_specs,
    reject_fused_projections,
)
from rl_engine.models.muse_glimmer.workload import (
    FULL_ATTENTION,
    SLIDING_ATTENTION,
    MuseGlimmerVariant,
    MuseGlimmerWorkloadError,
    expected_layer_types,
    get_variant,
    text_weight_schema,
)
from rl_engine.ops import muse_overlay
from rl_engine.ops.activation.swiglu import swiglu
from rl_engine.ops.attention.gated_attention import (
    global_gated_attention,
    global_gated_attention_paged,
    write_kv_cache,
)
from rl_engine.ops.attention.local_gated_attention import (
    local_gated_attention,
    local_gated_attention_paged,
)
from rl_engine.ops.gemm.det_gemm import fixed_leaf_linear
from rl_engine.ops.norm.fused_add_norm import (
    boundary_kernel_matches,
    centered_norm,
    embed_norms,
    final_norm,
    fused_add_norm,
    last_norms,
    post_norm_residual,
    weightless_norm,
)
from rl_engine.ops.rope.qknorm_scaled_rope import qknorm_scaled_rope
from rl_engine.ops.rope.rope_table import rope_table_for

__all__ = [
    "BACKENDS",
    "MuseConfig",
    "MuseHidden",
    "MuseKernels",
    "MuseLayerWeights",
    "MuseModel",
    "MuseWeights",
    "TP1",
    "TPContext",
    "attention_inputs",
    "decoder_layer",
    "embed",
    "forward_paged",
    "forward_train",
    "gated_attention",
    "gated_mlp",
    "project_add_norm",
]

Backend = Literal["cuda", "triton", "reference"]
BACKENDS: tuple[str, ...] = ("cuda", "triton", "reference")
_PREFIX = "model.language_model."
# Pins the strict kernels hard-code; dimensions and layer count stay free for toy/cut weights.
_ENVELOPE = (
    "head_dim",
    "sliding_window",
    "rms_norm_eps",
    "post_norm_eps",
    "qk_scale_factor",
    "output_multiplier",
    "final_logit_softcapping",
    "hidden_activation",
    "attention_bias",
    "tie_word_embeddings",
    "rope_parameters",
)


def _hash(t: Tensor) -> str:
    raw: Any = t.detach().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class MuseConfig:
    """Model constants from an HF ``text_config`` and a variant, restricted to loaded layers."""

    variant: MuseGlimmerVariant
    num_layers: int
    hidden: int
    intermediate: int
    q_heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    window: int
    rope_theta: float
    qk_scale: float
    rms_eps: float
    post_eps: float
    output_multiplier: float
    softcap: float
    layer_types: tuple[str, ...]
    max_context: int

    @classmethod
    def from_text_config(
        cls,
        text: Mapping[str, Any],
        variant: MuseGlimmerVariant | str,
        *,
        layers: int | None = None,
    ) -> MuseConfig:
        """Fail closed on anything the strict kernels or the variant pin do not allow."""
        v = get_variant(variant)
        pins = v.fingerprint
        for key in _ENVELOPE:
            if text.get(key) != pins[key]:
                raise MuseGlimmerWorkloadError(
                    f"text_config {key}={text.get(key)!r} is outside the strict kernel "
                    f"envelope {pins[key]!r} of {v.display_name}"
                )
        if text.get("max_position_embeddings") != v.max_position_embeddings:
            raise MuseGlimmerWorkloadError(
                f"max_position_embeddings {text.get('max_position_embeddings')!r} is not the "
                f"{v.display_name} pin {v.max_position_embeddings}"
            )
        if v.pad_token_id is not None and text.get("pad_token_id") != v.pad_token_id:
            raise MuseGlimmerWorkloadError(f"pad_token_id is not the {v.display_name} pin")
        total = int(text["num_hidden_layers"])
        n = total if layers is None else int(layers)
        if not 1 <= n <= total:
            raise MuseGlimmerWorkloadError(f"layers must be in [1, {total}], got {layers!r}")
        types = list(text.get("layer_types") or [])
        thetas = [float(t) for t in text.get("layer_rope_theta") or []]
        theta = float(pins["rope_parameters"]["rope_theta"])
        if types != expected_layer_types(total) or thetas != [
            0.0 if t == FULL_ATTENTION else theta for t in types
        ]:
            raise MuseGlimmerWorkloadError("layer schedule is not 3 sliding (RoPE) + 1 full (NoPE)")
        dims = {
            k: int(text[k])
            for k in (
                "hidden_size",
                "intermediate_size",
                "num_attention_heads",
                "num_key_value_heads",
                "vocab_size",
            )
        }
        if min(dims.values()) < 1 or dims["num_attention_heads"] % dims["num_key_value_heads"]:
            raise MuseGlimmerWorkloadError(f"inconsistent dimensions {dims}")
        return cls(
            variant=v,
            num_layers=n,
            hidden=dims["hidden_size"],
            intermediate=dims["intermediate_size"],
            q_heads=dims["num_attention_heads"],
            kv_heads=dims["num_key_value_heads"],
            head_dim=int(text["head_dim"]),
            vocab=dims["vocab_size"],
            window=int(text["sliding_window"]),
            rope_theta=theta,
            qk_scale=float(text["qk_scale_factor"]),
            rms_eps=float(text["rms_norm_eps"]),
            post_eps=float(text["post_norm_eps"]),
            output_multiplier=float(text["output_multiplier"]),
            softcap=float(text["final_logit_softcapping"]),
            layer_types=tuple(types[:n]),
            max_context=min(v.max_position_embeddings, MAX_CONTEXT),
        )

    def schema_config(self) -> dict[str, int]:
        """The loaded layers' dimensions, as ``text_weight_schema`` and the ShardSpecs read them."""
        return {
            "num_hidden_layers": self.num_layers,
            "hidden_size": self.hidden,
            "intermediate_size": self.intermediate,
            "num_attention_heads": self.q_heads,
            "num_key_value_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab,
        }


@dataclass(frozen=True)
class TPContext:
    """Tensor-parallel seam: ``collective`` is the deterministic TP collective (``None`` at
    TP1), ``kv_layout`` the ``KVHeadLayout`` of a TP rank. Only TP1 arithmetic runs today."""

    collective: Any = None
    rank: int = 0
    world: int = 1
    kv_layout: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.world, int) or self.world < 1:
            raise ValueError("TP world size must be a positive integer")
        if not isinstance(self.rank, int) or not 0 <= self.rank < self.world:
            raise ValueError(f"TP rank {self.rank!r} outside [0, {self.world})")
        if (self.collective is None) != (self.world == 1):
            raise ValueError("a TP collective is required exactly when world > 1")


TP1 = TPContext()


def _require_tp1(tp: TPContext) -> None:
    if tp.world != 1:
        raise NotImplementedError(
            "TP > 1 decoder arithmetic (fixed-tree o/down reductions, KV head layout) is not "
            "wired into the L1 model yet; weights load sharded but the forward is TP1 only"
        )


@dataclass(frozen=True)
class MuseLayerWeights:
    """One decoder layer, HF names, BF16 ``[out, in]`` projections, raw offset norm weights.

    ``next_input_layernorm`` is layer ``i + 1``'s input norm (``None`` on the last loaded
    layer), so the closing F1 also produces the next layer's normed input.
    """

    index: int
    kind: str
    input_layernorm: Tensor
    post_attention_layernorm: Tensor
    pre_feedforward_layernorm: Tensor
    post_feedforward_layernorm: Tensor
    q_proj: Tensor
    k_proj: Tensor
    v_proj: Tensor
    gate_proj: Tensor
    o_proj: Tensor
    mlp_gate_proj: Tensor
    mlp_up_proj: Tensor
    mlp_down_proj: Tensor
    next_input_layernorm: Tensor | None


_LAYER_NAMES = {
    "input_layernorm": "input_layernorm.weight",
    "post_attention_layernorm": "post_attention_layernorm.weight",
    "pre_feedforward_layernorm": "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm": "post_feedforward_layernorm.weight",
    "q_proj": "self_attn.q_proj.weight",
    "k_proj": "self_attn.k_proj.weight",
    "v_proj": "self_attn.v_proj.weight",
    "gate_proj": "self_attn.gate_proj.weight",
    "o_proj": "self_attn.o_proj.weight",
    "mlp_gate_proj": "mlp.gate_proj.weight",
    "mlp_up_proj": "mlp.up_proj.weight",
    "mlp_down_proj": "mlp.down_proj.weight",
}


@dataclass(frozen=True)
class MuseWeights:
    """Loaded text weights (local shards at TP > 1) and their provenance."""

    config: MuseConfig
    embed_tokens: Tensor
    norm: Tensor
    lm_head: Tensor
    layers: tuple[MuseLayerWeights, ...]
    tp: TPContext = TP1
    provenance: Mapping[str, Any] = field(default_factory=dict)

    @property
    def closeout_eligible(self) -> bool:
        return bool(self.provenance.get("closeout_eligible", False))

    @classmethod
    def from_getter(
        cls,
        get: Callable[[str], Tensor] | Mapping[str, Tensor],
        config: MuseConfig,
        tp: TPContext = TP1,
        *,
        device: torch.device | str | None = None,
        provenance: Mapping[str, Any] | None = None,
        local_shards: bool = False,
    ) -> MuseWeights:
        """Build from HF-named tensors, e.g. an engine's state dict.

        A mapping's names are checked for fused projections first. Each tensor must be BF16.
        By default tensors are logical (unsharded) with their schema shape, and at TP > 1 this
        rank's shard is taken with ``muse_glimmer_shard_specs``. ``local_shards=True`` takes
        tensors that are already this rank's shards (SGLang parameter views, TorchTitan
        ``param.to_local()``), each checked against its ``ShardSpec`` local shape and padding.
        """
        if isinstance(get, Mapping):
            reject_fused_projections(list(get))
            getter: Callable[[str], Tensor] = get.__getitem__
        else:
            getter = get
        text = config.schema_config()
        schema = text_weight_schema(text)
        specs = muse_glimmer_shard_specs(text) if tp.world > 1 else None

        def load(name: str) -> Tensor:
            t = getter(name)
            if not isinstance(t, Tensor) or t.dtype != torch.bfloat16:
                raise MuseGlimmerWorkloadError(f"{name}: expected a BF16 tensor")
            if specs is not None and local_shards:
                try:
                    specs[name].check(name, t, tp.rank, tp.world)
                except WeightManifestValidationError as exc:
                    raise MuseGlimmerWorkloadError(f"{name}: not this rank's shard: {exc}") from exc
            elif tuple(t.shape) != schema[name]:
                raise MuseGlimmerWorkloadError(
                    f"{name}: shape {tuple(t.shape)} != schema {schema[name]}"
                )
            elif specs is not None:
                t = specs[name].shard(t, tp.rank, tp.world)
            t = t.detach()
            return (t if device is None else t.to(device)).contiguous()

        ops = gen2.active_ops()
        layers = []
        for i in range(config.num_layers):
            base = f"{_PREFIX}layers.{i}."
            parts = {attr: load(base + suffix) for attr, suffix in _LAYER_NAMES.items()}
            if ops:
                parts = gen2.pack_layer(parts, ops)  # fused gen-2 ops read packed rows
            layers.append(parts)
        built = []
        for i, parts in enumerate(layers):
            nxt = layers[i + 1]["input_layernorm"] if i + 1 < len(layers) else None
            built.append(
                MuseLayerWeights(
                    index=i, kind=config.layer_types[i], next_input_layernorm=nxt, **parts
                )
            )
        return cls(
            config=config,
            embed_tokens=load(f"{_PREFIX}embed_tokens.weight"),
            norm=load(f"{_PREFIX}norm.weight"),
            lm_head=load("lm_head.weight"),
            layers=tuple(built),
            tp=tp,
            provenance=dict(provenance or {"kind": "getter", "closeout_eligible": False}),
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        variant: MuseGlimmerVariant | str,
        *,
        layers: int | None = None,
        tp_rank: int = 0,
        tp: int = 1,
        collective: Any = None,
        device: torch.device | str | None = None,
        fixture: bool = False,
        verify_shard_sha256: bool = False,
    ) -> MuseWeights:
        """Verify ``path`` for ``variant`` (fails closed) and load its first ``layers`` layers.

        Only the full pinned snapshot is closeout eligible; fewer layers, a layer cut or a toy
        fixture (``fixture=True`` required) carry a provenance note saying so. Tensors of a
        layer cut or toy fixture are re-hashed against their recorded SHA-256.
        """
        from safetensors import safe_open

        source: WeightSource = open_weight_source(
            path, variant, fixture=fixture, verify_shard_sha256=verify_shard_sha256
        )
        n = source.layers if layers is None else int(layers)
        config = MuseConfig.from_text_config(source.text_config, source.variant, layers=n)
        root = Path(source.path)
        handles: dict[str, Any] = {}

        def get(name: str) -> Tensor:
            shard = source.weight_map.get(name)
            if shard is None:
                raise MuseGlimmerWorkloadError(f"checkpoint has no tensor {name}")
            if shard not in handles:
                handles[shard] = safe_open(str(root / shard), framework="pt", device="cpu")
            t = handles[shard].get_tensor(name)
            if source.tensor_sha256 is not None and _hash(t) != source.tensor_sha256[name]:
                raise MuseGlimmerWorkloadError(f"{name}: bytes differ from the recorded sha256")
            return t

        full = source.kind == "pinned" and n == source.layers
        if full:
            note = source.note
        elif source.kind in ("pinned", LAYER_CUT):
            note = layer_cut_note(n)
        else:
            note = source.note
        provenance = {
            "kind": source.kind,
            "variant": source.variant,
            "layers": n,
            "path": source.path,
            "note": note,
            "closeout_eligible": full,
        }
        if source.report is not None:
            provenance["revision"] = source.report.revision
            provenance["config_sha256"] = source.report.config_sha256
        context = TPContext(collective, tp_rank, tp)
        return cls.from_getter(get, config, context, device=device, provenance=provenance)


class MuseHidden(NamedTuple):
    """The carry between layers: the BF16 residual stream and its normed next-layer input
    (``None`` after the last layer)."""

    residual: Tensor
    normed: Tensor | None


@dataclass(frozen=True)
class MuseKernels:
    """Explicit backend, config and the shared F2 RoPE tables for one model; ``gen2`` is the
    set of opt-in gen-2 ops (``gen2.py``; empty: gen 1), resolved once at build.
    ``fused_boundary``: the paged forward runs the norms before the first and after the last layer
    as two kernels, checked at build to give the bytes of the PyTorch ones."""

    config: MuseConfig
    backend: Backend
    cos: Tensor
    sin: Tensor
    gen2: frozenset[str] = frozenset()
    fused_boundary: bool = False

    @classmethod
    def build(
        cls,
        config: MuseConfig,
        backend: str,
        *,
        device: torch.device | str,
        rope_length: int | None = None,
    ) -> MuseKernels:
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        length = config.max_context if rope_length is None else int(rope_length)
        if not 1 <= length <= config.max_context:
            raise ValueError(f"rope_length must be in [1, {config.max_context}]")
        cos, sin = rope_table_for(backend, length, device=device)
        ops = gen2.active_ops()
        for op in ("qkvg", "gateup"):
            if op in ops and backend != "cuda":
                raise ValueError(f"gen-2 op {op} fuses the CUDA epilogue; backend {backend!r}")
        return cls(
            config=config,
            backend=cast(Backend, backend),
            cos=cos,
            sin=sin,
            gen2=ops,
            fused_boundary=backend == "cuda"
            and boundary_kernel_matches(
                cos.device, config.hidden, config.rms_eps, config.post_eps
            ),
        )


def _linear(
    x: Tensor,
    weight: Tensor,
    backend: Backend,
    lora: LoraFactors | None = None,
    tp: TPContext = TP1,
    ops: frozenset[str] = frozenset(),
) -> Tensor:
    """[G] seam: every projection. A configured adapter adds its delta once; a fused base +
    LoRA GEMM replaces this whole call. Gen-2 op ``seg8`` runs the base GEMM under
    ``seg8_fp32_sm90.v1`` instead (``gen2.py``); gen-2 op ``lora`` runs an adapted projection as
    one base + LoRA call (``gen2_lora``, contract seg8_lora_fp32_sm90.v1)."""
    if lora is not None and gen2_lora.lora_active():
        # (read per call, as gen2/lora tested it; equals ``"lora" in ops`` when the env is set
        # at process start)
        return gen2_lora.lora_linear(x, weight, lora, tp)
    if "seg8" in ops:
        y = gen2.seg8_dense_linear(x, weight)
    else:
        y = fixed_leaf_linear(x, weight, backend=backend)
    if lora is None:
        return y
    return lora_delta(x, lora.a, lora.b, lora.scale, tp, lora.spec, backend=backend, base=y)


def _factors(lora_i: MuseLayerLora | None, target: str) -> LoraFactors | None:
    return None if lora_i is None else lora_i.get(target)


# Each helper below is one fusion group: the unit a fused SM90 kernel replaces whole.


def attention_inputs(
    w_i: MuseLayerWeights,
    u: Tensor,
    positions: Tensor,
    kernels: MuseKernels,
    lora_i: MuseLayerLora | None = None,
    tp: TPContext = TP1,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """q/k/v/gate projections (q/k/v adapted), then F2 qk-norm, q scale and RoPE (sliding
    layers only). The attention output gate is never adapted."""
    be, d, ops = kernels.backend, kernels.config.head_dim, kernels.gen2
    t = u.shape[0]
    if "qkvg" in ops:
        adapted = any(
            _factors(lora_i, n) is not None
            for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
        )
        if gen2.qkvg_applies(u, adapted):
            # Gen-2 op qkvg: one fused launch, the same bytes as the seg8 composition below.
            fused = gen2.qkvg_attention_inputs(
                u,
                w_i.q_proj,
                w_i.k_proj,
                w_i.v_proj,
                w_i.gate_proj,
                positions,
                kernels.cos,
                kernels.sin,
                is_local=w_i.kind == SLIDING_ATTENTION,
                head_dim=d,
            )
            if fused is not None:
                return fused
    q = _linear(u, w_i.q_proj, be, _factors(lora_i, "self_attn.q_proj"), tp, ops).view(t, -1, d)
    lk, lv = _factors(lora_i, "self_attn.k_proj"), _factors(lora_i, "self_attn.v_proj")
    if lk is not None and lv is not None and gen2_lora.lora_active():
        # Gen-2 op lora: k and v as one 2-slice call (the dX reduction over N needs N % 512 == 0).
        k, v = gen2_lora.lora_linear_pair(u, w_i.k_proj, w_i.v_proj, lk, lv, tp)
        k, v = k.contiguous().view(t, -1, d), v.contiguous().view(t, -1, d)
    else:
        k = _linear(u, w_i.k_proj, be, lk, tp, ops).view(t, -1, d)
        v = _linear(u, w_i.v_proj, be, lv, tp, ops).view(t, -1, d)
    gate = _linear(u, w_i.gate_proj, be, ops=ops)
    if w_i.kind == SLIDING_ATTENTION:
        q, k = qknorm_scaled_rope(
            q, k, positions, kernels.cos, kernels.sin, is_local=True, backend=be
        )
    else:
        q, k = qknorm_scaled_rope(q, k, is_local=False, backend=be)
    return q, k, v, gate


def gated_attention(
    kind: str,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    layout: MuseStepLayout,
    kv: MuseLayerKV | None,
    kernels: MuseKernels,
) -> Tensor:
    """F3 (sliding, window 2048) or F4 (full, NoPE) gated attention, packed or paged."""
    be, local = kernels.backend, kind == SLIDING_ATTENTION
    if kv is None:
        attend = local_gated_attention if local else global_gated_attention
        return attend(q, k, v, gate, layout.cu_seqlens, layout.max_seqlen, backend=be)
    write_kv_cache(k, v, kv.k_cache, kv.v_cache, kv.write_slots, backend=be)
    paged = local_gated_attention_paged if local else global_gated_attention_paged
    return paged(q, gate, kv.k_cache, kv.v_cache, backend=be, metadata=kv.metadata)


def project_add_norm(
    x: Tensor,
    weight: Tensor,
    residual: Tensor,
    post_weight: Tensor,
    pre_weight: Tensor | None,
    kernels: MuseKernels,
    lora: LoraFactors | None = None,
    tp: TPContext = TP1,
    final_weight: Tensor | None = None,
) -> MuseHidden:
    """o or down projection (with its adapter), F1 post-norm + residual add + the next pre-norm.

    ``pre_weight=None`` (after the last layer) only post-norms and adds; with ``final_weight`` the
    result is then the final-normed hidden (:func:`last_norms`)."""
    cfg, be = kernels.config, kernels.backend
    y = _linear(x, weight, be, lora, tp, kernels.gen2)
    if pre_weight is None and final_weight is not None:
        eps = {"post_eps": cfg.post_eps, "eps": cfg.rms_eps}
        return MuseHidden(last_norms(y, residual, post_weight, final_weight, **eps), None)
    if pre_weight is None:
        return MuseHidden(post_norm_residual(y, residual, post_weight, eps=cfg.post_eps), None)
    # Gen-2 op resf1: the res_f1 consumer kernel, the same bytes as F1 (``gen2.py``). Otherwise
    # RL_KERNEL_MUSE_OVERLAY=1 (op res_f1): the same consumer on this projection output; else F1.
    add_norm = gen2.resf1_add_norm if "resf1" in kernels.gen2 else _overlay_res_f1.fused_add_norm
    residual, normed = add_norm(
        y,
        residual,
        post_weight,
        pre_weight,
        post_eps=cfg.post_eps,
        pre_eps=cfg.rms_eps,
        backend=be,
    )
    return MuseHidden(residual, normed)


def gated_mlp(
    w_i: MuseLayerWeights,
    u: Tensor,
    kernels: MuseKernels,
    lora_i: MuseLayerLora | None = None,
    tp: TPContext = TP1,
) -> Tensor:
    """gate/up projections (with adapters) and F5 SwiGLU (the down projection closes the
    layer)."""
    be, ops = kernels.backend, kernels.gen2
    if "gateup" in ops and all(
        _factors(lora_i, n) is None for n in ("mlp.gate_proj", "mlp.up_proj")
    ):
        # Gen-2 op gateup: the strict gate/up + F5 group, the same bytes as the composition below.
        fused = gen2.gateup_mlp(u, w_i.mlp_gate_proj, w_i.mlp_up_proj)
        if fused is not None:
            return fused
    gate = _linear(u, w_i.mlp_gate_proj, be, _factors(lora_i, "mlp.gate_proj"), tp, ops)
    up = _linear(u, w_i.mlp_up_proj, be, _factors(lora_i, "mlp.up_proj"), tp, ops)
    return swiglu(gate, up, backend=be)


def decoder_layer(
    w_i: MuseLayerWeights,
    x: MuseHidden,
    layout: MuseStepLayout,
    tp: TPContext,
    kv: MuseLayerKV | None = None,
    lora_i: MuseLayerLora | None = None,
    *,
    kernels: MuseKernels,
    final_weight: Tensor | None = None,
) -> MuseHidden:
    """One strict decoder layer over the step's packed tokens.

    ``kv=None`` is the training layout (packed whole sequences, autograd); with ``kv`` the new
    tokens' K/V are written to the paged cache and attention reads it (no autograd).
    ``lora_i`` holds this layer's adapters (inputs, see ``lora.py``); every configured target
    adds its delta, ``B == 0`` included. ``final_weight`` (last layer, no autograd): return the
    final-normed hidden in place of the residual.
    """
    _require_tp1(tp)
    if lora_i is not None and not isinstance(lora_i, MuseLayerLora):
        raise TypeError(f"lora_i must be a MuseLayerLora or None, got {type(lora_i).__name__}")
    if x.normed is None:
        raise ValueError("this layer follows the last layer; there is no normed input")
    q, k, v, gate = attention_inputs(w_i, x.normed, layout.positions, kernels, lora_i, tp)
    attn = gated_attention(w_i.kind, q, k, v, gate, layout, kv, kernels)
    mid = project_add_norm(
        attn,
        w_i.o_proj,
        x.residual,
        w_i.post_attention_layernorm,
        w_i.pre_feedforward_layernorm,
        kernels,
        _factors(lora_i, "self_attn.o_proj"),
        tp,
    )
    assert mid.normed is not None
    return project_add_norm(
        gated_mlp(w_i, mid.normed, kernels, lora_i, tp),
        w_i.mlp_down_proj,
        mid.residual,
        w_i.post_feedforward_layernorm,
        w_i.next_input_layernorm,
        kernels,
        _factors(lora_i, "mlp.down_proj"),
        tp,
        final_weight,
    )


def embed(weights: MuseWeights, input_ids: Tensor) -> MuseHidden:
    """Lookup, weightless norm (the residual stream) and layer 0's input norm."""
    _require_tp1(weights.tp)
    cfg = weights.config
    if input_ids.ndim != 1:
        raise ValueError("input_ids must be packed [T]")
    residual = weightless_norm(
        torch.nn.functional.embedding(input_ids, weights.embed_tokens), eps=cfg.rms_eps
    )
    first = weights.layers[0].input_layernorm
    return MuseHidden(residual, centered_norm(residual, first, eps=cfg.rms_eps))


def _check_layout(weights: MuseWeights, input_ids: Tensor, layout: MuseStepLayout) -> None:
    if input_ids.shape != layout.positions.shape:
        raise ValueError("input_ids and the layout disagree on the token count")
    if max(s + n for s, n in zip(layout.starts, layout.q_lens)) > weights.config.max_context:
        raise ValueError(f"sequence exceeds the certified context {weights.config.max_context}")


LayerLora = MuseLora | Sequence[MuseLayerLora | None]


def _check_lora(weights: MuseWeights, lora: LayerLora | None) -> None:
    if lora is None:
        return
    if len(lora) != len(weights.layers):
        raise ValueError("need one MuseLayerLora (or None) per loaded layer")
    if isinstance(lora, MuseLora):
        place = (0, 1) if lora.tp is None else (lora.tp.rank, lora.tp.world)
        if place != (weights.tp.rank, weights.tp.world):
            raise ValueError("adapters and weights are on different TP ranks")


def _layer_outputs(w_i, residual, normed, layout, tp, lora_i, kernels):
    return tuple(
        decoder_layer(w_i, MuseHidden(residual, normed), layout, tp, None, lora_i, kernels=kernels)
    )


def forward_train(
    weights: MuseWeights,
    input_ids: Tensor,
    layout: MuseStepLayout,
    *,
    kernels: MuseKernels,
    recompute: bool = False,
    lora: LayerLora | None = None,
) -> Tensor:
    """Final-normed BF16 hidden ``[T, hidden]`` of packed whole sequences, with autograd.

    ``recompute`` re-runs each layer in backward (non-reentrant activation checkpointing).
    ``lora`` gives each layer's adapters (a :class:`MuseLora` or one entry per layer).
    """
    if not layout.training:
        raise ValueError("training layouts pack whole sequences from position 0")
    _check_layout(weights, input_ids, layout)
    _check_lora(weights, lora)
    x = embed(weights, input_ids)
    for i, w_i in enumerate(weights.layers):
        lora_i = None if lora is None else lora[i]
        if recompute and torch.is_grad_enabled():
            x = MuseHidden(
                *checkpoint(
                    _layer_outputs,
                    w_i,
                    x.residual,
                    x.normed,
                    layout,
                    weights.tp,
                    lora_i,
                    kernels,
                    use_reentrant=False,
                )
            )
        else:
            x = decoder_layer(w_i, x, layout, weights.tp, None, lora_i, kernels=kernels)
    return final_norm(x.residual, weights.norm, eps=weights.config.rms_eps)


@torch.no_grad()
def forward_paged(
    weights: MuseWeights,
    input_ids: Tensor,
    layout: MuseStepLayout,
    kv: MuseStepKV | Sequence[MuseLayerKV],
    *,
    kernels: MuseKernels,
    lora: LayerLora | None = None,
) -> Tensor:
    """Final-normed BF16 hidden of one prefill / chunked-prefill / decode step over paged KV.

    ``kv`` is a :class:`MuseStepKV`, whose groups' metadata is validated once as the step
    opens, or one already opened :class:`MuseLayerKV` per layer (an engine that maps its own
    KV-cache groups, or validates outside a graph capture). The layer loop still reads the
    host: ``write_kv_cache`` checks its slots on every layer, and the Triton F2 checks
    positions on every sliding layer, so this step is not CUDA-graph capturable.
    """
    _check_layout(weights, input_ids, layout)
    _check_lora(weights, lora)
    if isinstance(kv, MuseStepKV):
        if tuple(kv.layer_types) != weights.config.layer_types:
            raise ValueError("KV caches do not match the loaded layers")
        with kv.open(layout, backend=kernels.backend) as layer_kv, _weights_at_rest(kernels):
            return _paged_layers(weights, input_ids, layout, layer_kv, kernels, lora)
    layer_kv = list(kv)
    if len(layer_kv) != len(weights.layers):
        raise ValueError("need one MuseLayerKV per loaded layer")
    if any(not isinstance(kv_i, MuseLayerKV) or kv_i.metadata is None for kv_i in layer_kv):
        raise ValueError("each MuseLayerKV needs its open paged_attention_step metadata")
    with _weights_at_rest(kernels):
        return _paged_layers(weights, input_ids, layout, layer_kv, kernels, lora)


def _weights_at_rest(kernels: MuseKernels) -> AbstractContextManager[None]:
    """A paged step writes no weight and no adapter, and its first kernel (the token embedding) starts
    after everything before it, such as a weight update: SM100 GEMMs may read weights early."""
    if kernels.backend == "cuda" and sm100_build():
        return seg8_sm100_backend.constant_weights()
    return nullcontext()


def _paged_layers(
    weights: MuseWeights,
    input_ids: Tensor,
    layout: MuseStepLayout,
    layer_kv: Sequence[MuseLayerKV],
    kernels: MuseKernels,
    lora: LayerLora | None,
) -> Tensor:
    fused, eps, last = kernels.fused_boundary, weights.config.rms_eps, len(weights.layers) - 1
    if fused and input_ids.ndim == 1:
        _require_tp1(weights.tp)
        first = weights.layers[0].input_layernorm
        x = MuseHidden(*embed_norms(weights.embed_tokens, input_ids, first, eps=eps))
    else:
        x = embed(weights, input_ids)
    for i, (w_i, kv_i) in enumerate(zip(weights.layers, layer_kv, strict=True)):
        lora_i = None if lora is None else lora[i]
        final = weights.norm if fused and i == last else None
        x = decoder_layer(
            w_i, x, layout, weights.tp, kv_i, lora_i, kernels=kernels, final_weight=final
        )
    return x.residual if fused else final_norm(x.residual, weights.norm, eps=eps)


_INSTALLED: Any = object()


class MuseModel:
    """Weights, kernels and head bound together; the object engine adapters hold.

    ``lora`` holds the installed adapters (the rollout's slots, see ``lora.install_adapters``);
    the forwards use them unless given ``lora=`` (a trainer's own parameters, or ``None``).
    Inside :meth:`disable_adapter` every forward runs the base model.
    """

    def __init__(
        self,
        weights: MuseWeights,
        *,
        backend: str,
        rope_length: int | None = None,
        logprob_backend: str | None = None,
    ):
        from rl_engine.models.muse_glimmer.head import MuseHead

        self.weights = weights
        self.config = weights.config
        device = weights.embed_tokens.device
        self.kernels = MuseKernels.build(
            weights.config, backend, device=device, rope_length=rope_length
        )
        self.head = MuseHead(weights, backend=logprob_backend or backend, ops=self.kernels.gen2)
        self.lora: MuseLora | None = None
        self._adapters_disabled = False
        gen2.log_readback(self.kernels.gen2)

    def _lora(self, lora: Any) -> LayerLora | None:
        if self._adapters_disabled:
            return None
        return self.lora if lora is _INSTALLED else lora

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        """The base model (verl's reference policy under LoRA) for the forwards inside."""
        saved, self._adapters_disabled = self._adapters_disabled, True
        try:
            yield
        finally:
            self._adapters_disabled = saved

    def forward_train(
        self, input_ids: Tensor, layout: MuseStepLayout, *, lora: Any = _INSTALLED, **kw
    ) -> Tensor:
        return forward_train(
            self.weights, input_ids, layout, kernels=self.kernels, lora=self._lora(lora), **kw
        )

    def forward_paged(
        self,
        input_ids: Tensor,
        layout: MuseStepLayout,
        kv: MuseStepKV | Sequence[MuseLayerKV],
        *,
        lora: Any = _INSTALLED,
    ) -> Tensor:
        return forward_paged(
            self.weights, input_ids, layout, kv, kernels=self.kernels, lora=self._lora(lora)
        )

    def readback_installed_lora_adapters(self) -> list[dict[str, Any]]:
        """``StrictWeightInstallAdapter`` readback: the installed adapters' target, rank and
        scaling (none when no adapters are installed)."""
        return [] if self.lora is None else self.lora.readback()

    @property
    def kernel_ids(self) -> tuple[str, ...]:
        """The strict base kernel set a forward-evidence record names, the same at every TP size
        (the vocabulary-parallel head is TP1's selected log-probability bit for bit), plus the
        ids of the ``RL_KERNEL_MUSE_OVERLAY`` ops switched on for these backends (none by
        default; ``rl_engine.ops.muse_overlay``) and one id per active gen-2 op (none at
        gen 1; ``gen2.py``)."""
        ids = (
            f"muse_glimmer.l1[{self.kernels.backend}]",
            f"muse_glimmer.head.selected_logprob[{self.head.backend}]",
        )
        # Active Muse overlay ops (RL_KERNEL_MUSE_OVERLAY=1; none by default) name themselves.
        return (
            ids
            + muse_overlay.kernel_ids(backend=self.kernels.backend, head_backend=self.head.backend)
            + gen2.kernel_ids(self.kernels.gen2)
        )

    def strict_contract(self, base: str) -> str:
        """The strict-marker contract id of this model: ``base`` (the gen-1 id) unchanged at
        gen 1, ``base + "+gen2.<op tags>"`` with gen-2 ops (``gen2.strict_contract``)."""
        return gen2.strict_contract(base, self.kernels.gen2)

    def readback_gen2(self) -> list[dict[str, str]]:
        """The active gen-2 ops: tag, kernel id, source commit, backward (empty at gen 1)."""
        return gen2.readback(self.kernels.gen2)

    def forward_evidence(
        self, *, side: str, engine: str, mode: str, rows: int, lora: Any = _INSTALLED, **fields: Any
    ) -> dict[str, Any]:
        """An ``rlk.muse.forward_evidence.v1`` record of one forward of this model, given the
        ``lora`` that forward ran with (resolved as the forwards resolve it: the installed
        adapters by default, none inside :meth:`disable_adapter`). It is fallback free by
        construction (every operator runs on the explicit backend or raises).

        The adapter fields describe those adapters: installed ones carry their digest and weight
        version, and an explicit value that disagrees raises. A trainer's wrapped parameters
        carry none, so it passes ``adapter_sha256`` (that of ``export_adapters`` at the values
        the forward used) and ``weight_version``; adapters without a digest, or a digest without
        adapters, raise ``ValueError``.
        """
        from rl_engine.integrations.common.logprob_gate import forward_evidence

        used = self._lora(lora)
        ran = used is not None and any(layer is not None for layer in used)
        kernel_ids = self.kernel_ids
        if ran:
            kernel_ids += (f"muse_glimmer.lora.{lora_profile()}",)
            for key, own in (
                ("adapter_sha256", getattr(used, "sha256", None)),
                ("weight_version", getattr(used, "weight_version", None)),
            ):
                if own is not None and fields.setdefault(key, own) != own:
                    raise ValueError(f"{key}={fields[key]!r}, but the adapters carry {own!r}")
            if fields.get("adapter_sha256") is None:
                raise ValueError("a forward with adapters needs their adapter_sha256")
        elif fields.get("adapter_sha256") is not None:
            raise ValueError("this forward ran no adapters, so it has no adapter_sha256")
        return forward_evidence(
            side=side,
            engine=engine,
            mode=mode,
            variant=self.config.variant.name,
            rows=rows,
            layers=len(self.weights.layers),
            kernel_ids=kernel_ids,
            fallback_free=True,
            tp_rank=self.weights.tp.rank,
            tp_world=self.weights.tp.world,
            **fields,
        )

    def selected_logprob(self, hidden: Tensor, target_ids: Tensor) -> Tensor:
        return self.head.selected_logprob(hidden, target_ids)

    def new_kv_pool(self, pages: dict[str, int]):
        from rl_engine.models.muse_glimmer.paged import MuseKVPool

        if HEAD_DIM != self.config.head_dim:
            raise ValueError("paged KV stores 128-wide heads")
        return MuseKVPool(
            self.config.layer_types,
            kv_heads=self.config.kv_heads,
            pages=pages,
            device=self.weights.embed_tokens.device,
        )
