# SPDX-License-Identifier: Apache-2.0
"""INK-41 / INK-58 / INK-60 / INK-36: Miles TorchTitan -> SGLang weight sync, checked per update.

Three name spaces meet in the Inkling 2 Mini weight sync:

* TorchTitan (Miles ``Inkling2Model``): ``layers.7.attn.wq_du.weight``,
  ``layers.7.feed_forward.routed_experts.w13.weight`` (``[E, 2, F, D]``) ...
* HF checkpoint (``model.llm.*``), what Miles' state-dict adapter emits and
  sends: ``model.llm.layers.7.attn.wq_du.weight``,
  ``model.llm.layers.7.mlp.experts.w13_weight`` (``[E, 2F, D]``, gate/up rows
  interleaved).
* SGLang ``Inkling2ForConditionalGeneration`` parameters, after
  ``load_weights``: the six attention input projections are packed into one
  ``attn.qkvr.weight`` (merged column parallel, padded to a multiple of 8
  rows), ``embed`` / ``unembed`` become ``embed_tokens`` / ``lm_head``, and
  TP / EP ranks keep only their shard.

:func:`titan_to_hf` / :func:`hf_to_titan` mirror Miles' adapter
(``state_dict_adapter.py`` at Miles 1e1d3fe8); :func:`hf_to_sglang` and
:class:`SGLangLayout` mirror SGLang 99f0be56 ``load_weights`` and the layer
weight loaders, so the tensor an engine rank holds can be rebuilt on the
trainer from the tensors it sends. :class:`WeightSync` then publishes a
weight version only when the engine's device-side digest of every parameter
equals the trainer's digest of that rebuilt tensor.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from rl_engine.distributed.algorithms.tensor_digest import combine_digests

HF_PREFIX = "model.llm."

# --------------------------------------------------------------------------
# TorchTitan <-> HF (Miles Inkling2StateDictAdapter)
# --------------------------------------------------------------------------
TITAN_ROOT_MAP = {
    "tok_embeddings.weight": "embed.weight",
    "embed_norm.weight": "embed_norm.weight",
    "norm.weight": "norm.weight",
    "lm_head.weight": "unembed.weight",
    "output_query.query": "attn_res.output_query",
    "loop_queries.queries": "middle_cycle_cross_pass_queries",
    "loop_queries.kv_queries": "middle_cycle_cross_pass_kv_queries",
}
TITAN_LAYER_RENAMES = (
    ("feed_forward.router.gate.weight", "mlp.gate.weight"),
    ("feed_forward.expert_bias_E", "mlp.gate.bias"),
    ("feed_forward.routed_experts.w13.weight", "mlp.experts.w13_weight"),
    ("feed_forward.routed_experts.w2.weight", "mlp.experts.w2_weight"),
)
_TITAN_LAYER = re.compile(r"layers\.(\d+)\.(.+)")
_HF_LAYER = re.compile(re.escape(HF_PREFIX) + r"layers\.(\d+)\.(.+)")
_HF_QUERY = re.compile(re.escape(HF_PREFIX) + r"attn_res\.(attn|mlp)_queries\.(\d+)")


def titan_to_hf(key: str) -> str | None:
    if key in TITAN_ROOT_MAP:
        return HF_PREFIX + TITAN_ROOT_MAP[key]
    match = _TITAN_LAYER.fullmatch(key)
    if match is None:
        return None
    layer, rest = int(match.group(1)), match.group(2)
    if rest == "attn_query.query":
        return f"{HF_PREFIX}attn_res.attn_queries.{layer - 1}"
    if rest == "mlp_query.query":
        return f"{HF_PREFIX}attn_res.mlp_queries.{layer}"
    for titan, hf in TITAN_LAYER_RENAMES:
        if rest == titan:
            return f"{HF_PREFIX}layers.{layer}.{hf}"
    return f"{HF_PREFIX}layers.{layer}.{rest}"


def hf_to_titan(key: str) -> str | None:
    for titan, hf in TITAN_ROOT_MAP.items():
        if key == HF_PREFIX + hf:
            return titan
    match = _HF_QUERY.fullmatch(key)
    if match is not None:
        kind, index = match.group(1), int(match.group(2))
        if kind == "attn":
            return f"layers.{index + 1}.attn_query.query"
        return f"layers.{index}.mlp_query.query"
    match = _HF_LAYER.fullmatch(key)
    if match is None:
        return None
    layer, rest = int(match.group(1)), match.group(2)
    for titan, hf in TITAN_LAYER_RENAMES:
        if rest == hf:
            return f"layers.{layer}.{titan}"
    return f"layers.{layer}.{rest}"


def w13_titan_to_hf(w13_E2FD: torch.Tensor) -> torch.Tensor:
    """``[E, 2, F, D]`` (gate block, up block) -> ``[E, 2F, D]`` (row 2f gate, 2f+1 up)."""
    experts, _, hidden, dim = w13_E2FD.shape
    return w13_E2FD.permute(0, 2, 1, 3).reshape(experts, 2 * hidden, dim)


def w13_hf_to_titan(w13_E2FD: torch.Tensor) -> torch.Tensor:
    experts, two_hidden, dim = w13_E2FD.shape
    return w13_E2FD.view(experts, two_hidden // 2, 2, dim).permute(0, 2, 1, 3).contiguous()


# --------------------------------------------------------------------------
# HF -> SGLang (Inkling2ForConditionalGeneration.load_weights)
# --------------------------------------------------------------------------
QKVR_PROJECTIONS = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj")
_SKIPPED_PREFIXES = ("audio.", "mtp.")
_VISION_PREFIXES = ("visual.", "vision.")


def hf_to_sglang(checkpoint_name: str) -> tuple[str, int | None] | None:
    """SGLang parameter name and packed-shard index for a checkpoint tensor name.

    ``None`` for tensors SGLang never loads (audio, MTP). Vision tensors map
    to their names; a text-only engine skips them (see
    :meth:`SyncCheck.compare`). Quantized-weight suffix renames are kept.
    """
    name = checkpoint_name.removeprefix("model.")
    if name.startswith(_SKIPPED_PREFIXES):
        return None
    name = name.replace(".embed.weight", ".embed_tokens.weight")
    name = name.replace(".unembed.weight", ".lm_head.weight")
    name = name.replace(".embed_tokens.embed_norm.", ".embed_norm.")
    name = name.replace(".embed.embed_norm.", ".embed_norm.")
    shard = None
    for index, projection in enumerate(QKVR_PROJECTIONS):
        if f".attn.{projection}." in name:
            name = name.replace(f".{projection}.", ".qkvr.")
            shard = index
            break
    for leaf in ("w13_weight", "w2_weight"):
        name = name.replace(f".mlp.{leaf}", f".mlp.experts.{leaf}")
    for suffix in ("scale", "amax", "outer_scale_denominator"):
        name = name.replace(f"_weight_{suffix}", f"_{suffix}")
    return name, shard


@dataclass(frozen=True)
class SGLangPlacement:
    """One SGLang rank's position (``attn`` TP for attention, ``moe`` TP/EP for experts)."""

    attn_tp_rank: int = 0
    attn_tp_size: int = 1
    moe_tp_rank: int = 0
    moe_tp_size: int = 1
    moe_ep_rank: int = 0
    moe_ep_size: int = 1

    def __post_init__(self) -> None:
        for rank, size in (
            (self.attn_tp_rank, self.attn_tp_size),
            (self.moe_tp_rank, self.moe_tp_size),
            (self.moe_ep_rank, self.moe_ep_size),
        ):
            if size < 1 or not 0 <= rank < size:
                raise ValueError(f"invalid placement {self}")

    @classmethod
    def for_tp_rank(cls, rank: int, size: int) -> SGLangPlacement:
        """Rank ``rank`` of ``--tp-size size``: SGLang splits this model's experts by ID over
        the same ranks as the attention heads (EP = TP)."""
        return cls(attn_tp_rank=rank, attn_tp_size=size, moe_ep_rank=rank, moe_ep_size=size)

    @classmethod
    def from_parallelism_info(cls, info: Any, *, ep_size: int = 1) -> SGLangPlacement:
        """From the ``parallelism_info`` SGLang's weights checker returns (attention DP off).

        SGLang 99f0be56 sends a list with one entry per runner role on that GPU
        (``target`` plus any draft runners); the target model's entry is used.
        """
        if isinstance(info, (list, tuple)):
            targets = [entry for entry in info if entry.get("role", "target") == "target"]
            if len(targets) != 1:
                raise ValueError(f"expected one target runner in {info}")
            info = targets[0]
        tp_rank, tp_size = int(info["tp_rank"]), int(info["tp_size"])
        if tp_size % ep_size:
            raise ValueError("EP size must divide TP size")
        moe_tp = tp_size // ep_size
        return cls(
            attn_tp_rank=tp_rank,
            attn_tp_size=tp_size,
            moe_tp_rank=tp_rank % moe_tp,
            moe_tp_size=moe_tp,
            moe_ep_rank=tp_rank // moe_tp,
            moe_ep_size=ep_size,
        )


def _narrow(tensor: torch.Tensor, dim: int, rank: int, size: int) -> torch.Tensor:
    if size == 1:
        return tensor
    if tensor.shape[dim] % size:
        raise ValueError(f"dim {dim} of {tuple(tensor.shape)} does not split {size} ways")
    return tensor.chunk(size, dim=dim)[rank]


# (pattern on the SGLang name, attn-TP-sharded dim) for the non-packed TP loaders
_ATTN_TP_DIMS = (
    (re.compile(r"\.attn\.wo_ud\.weight$"), 1),
    (re.compile(r"\.attn\.(q|rel)_l2_clip\.scale$"), 0),
    (re.compile(r"\.attn\.[kv]_sconv\.(weight|weight_proj)$"), 0),
    (re.compile(r"\.attn\.[kv]_sconv\.static_w$"), 1),
    (re.compile(r"(^|\.)(embed_tokens|lm_head)\.weight$"), 0),
)


def sglang_local(name: str, tensor: torch.Tensor, placement: SGLangPlacement) -> torch.Tensor:
    """The slice of a full (unpacked) parameter that ``placement`` holds."""
    if name.endswith(".mlp.experts.w13_weight") or name.endswith(".mlp.experts.w2_weight"):
        local = _narrow(tensor, 0, placement.moe_ep_rank, placement.moe_ep_size)
        dim = 1 if name.endswith("w13_weight") else 2
        return _narrow(local, dim, placement.moe_tp_rank, placement.moe_tp_size)
    for pattern, dim in _ATTN_TP_DIMS:
        if pattern.search(name):
            return _narrow(tensor, dim, placement.attn_tp_rank, placement.attn_tp_size)
    return tensor


def pack_qkvr(
    projections: Mapping[int, torch.Tensor], placement: SGLangPlacement, *, pad_value: float = 0.0
) -> torch.Tensor:
    """``MergedColumnParallelLinear`` layout: each projection's TP rows, then pad to 8."""
    missing = sorted(set(range(len(QKVR_PROJECTIONS))) - set(projections))
    if missing:
        raise ValueError(f"qkvr is missing projections {missing}")
    rank, size = placement.attn_tp_rank, placement.attn_tp_size
    parts = [_narrow(projections[i], 0, rank, size) for i in range(len(QKVR_PROJECTIONS))]
    rows = sum(part.shape[0] for part in parts)
    pad = -rows % 8
    if pad:
        parts.append(parts[0].new_full((pad, *parts[0].shape[1:]), pad_value))
    return torch.cat(parts, dim=0)


class SGLangLayout:
    """Rebuild, from the HF tensors a trainer sends, the tensors one SGLang rank holds.

    ``feed(name, tensor)`` returns the completed ``(sglang_name, local)``
    pairs (packed ``qkvr`` completes when its sixth projection arrives).
    ``pending()`` lists packed parameters still missing projections.
    """

    def __init__(self, placement: SGLangPlacement = SGLangPlacement()) -> None:
        self.placement = placement
        self._packed: dict[str, dict[int, torch.Tensor]] = {}
        self.skipped: list[str] = []

    def feed(self, hf_name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        mapped = hf_to_sglang(hf_name)
        if mapped is None:
            self.skipped.append(hf_name)
            return []
        name, shard = mapped
        if shard is None:
            return [(name, sglang_local(name, tensor, self.placement))]
        parts = self._packed.setdefault(name, {})
        if shard in parts:
            raise ValueError(f"repeated packed shard {hf_name}")
        parts[shard] = tensor
        if len(parts) < len(QKVR_PROJECTIONS):
            return []
        del self._packed[name]
        return [(name, pack_qkvr(parts, self.placement))]

    def pending(self) -> list[str]:
        return sorted(self._packed)


# --------------------------------------------------------------------------
# digests and the publish protocol
# --------------------------------------------------------------------------
def weight_digest(weights: Mapping[str, torch.Tensor]) -> str:
    """Hash canonical HF-keyed, already-mapped tensors; preserve exact dtypes."""
    if not weights:
        raise ValueError("empty canonical weight map")
    digest = hashlib.sha256()
    for name in sorted(weights):
        value = weights[name]
        if value.dtype not in (torch.bfloat16, torch.float32) or value.layout != torch.strided:
            raise ValueError(f"unsupported canonical tensor: {name}")
        header = json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":"))
        digest.update(header.encode() + b"\0")
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def validate_loop_aliases(aliases: Mapping[int, int]) -> None:
    physical = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    if dict(aliases) != dict(enumerate(physical)):
        raise ValueError("expected 48 logical visits sharing 24 physical weight owners")


def loop_aliases() -> dict[int, int]:
    """Logical visit -> physical layer of Inkling 2 Mini (6 + 12 x 3 + 6)."""
    return dict(enumerate(list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))))


@dataclass
class SyncComparison:
    """Per-parameter comparison of trainer-expected and engine-read digests."""

    matched: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)
    missing_on_engine: list[str] = field(default_factory=list)
    skipped_by_engine: list[str] = field(default_factory=list)
    engine_only: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.matched) and not (self.mismatched or self.missing_on_engine)

    def to_dict(self, limit: int = 20) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "matched": len(self.matched),
            "mismatched": self.mismatched[:limit],
            "n_mismatched": len(self.mismatched),
            "missing_on_engine": self.missing_on_engine[:limit],
            "skipped_by_engine": len(self.skipped_by_engine),
            "engine_only": self.engine_only[:limit],
            "n_engine_only": len(self.engine_only),
        }


def compare_digests(expected: Mapping[str, str], actual: Mapping[str, str]) -> SyncComparison:
    """Every expected parameter must be on the engine with the same digest.

    Vision parameters absent from a text-only engine are recorded as skipped;
    engine-only names (buffers, parameters the trainer does not own) are
    listed, not failed.
    """
    result = SyncComparison()
    for name in sorted(expected):
        if name not in actual:
            # names may carry an engine-rank prefix ("0/visual....")
            vision = name.rsplit("/", 1)[-1].startswith(_VISION_PREFIXES)
            target = result.skipped_by_engine if vision else None
            (target if target is not None else result.missing_on_engine).append(name)
        elif actual[name] == expected[name]:
            result.matched.append(name)
        else:
            result.mismatched.append(name)
    result.engine_only = sorted(set(actual) - set(expected))
    return result


class WeightSync:
    """Fail-closed eager coordinator; engine readback and cache reset are callbacks.

    Call under a quiesced rollout worker. An unsuccessful reload invalidates
    the published version; there is no claim of automatic rollback.

    ``publish`` compares tensors read back from the engine (hashed with
    :func:`weight_digest`); ``publish_digests`` compares per-parameter
    digests the engine computed on its own devices, so only digests cross
    the process boundary.
    """

    def __init__(self, *, platform: str):
        if platform not in ("cuda", "rocm"):
            raise ValueError("expected cuda or rocm")
        self.platform = platform
        self.version: int | None = None
        self.digest: str | None = None
        self._last_version = -1
        self.history: list[dict[str, Any]] = []

    def _begin(self, version) -> None:
        if type(version) is not int or version <= self._last_version:
            raise ValueError("weight version must increase")
        self.version = self.digest = None
        self._last_version = version

    def _check_platform(self) -> None:
        if (torch.version.hip is not None) != (self.platform == "rocm"):
            raise RuntimeError("weight readback platform mismatch")

    def publish(self, version, expected, *, reload, readback, aliases, reset_cache):
        self._begin(version)
        reload()
        weights = readback()
        if not weights or any(not t.is_cuda for t in weights.values()):
            raise RuntimeError("weight readback must come from GPU tensors")
        self._check_platform()
        validate_loop_aliases(aliases())
        actual = weight_digest(weights)
        if actual != expected:
            raise RuntimeError("weight readback digest mismatch")
        if reset_cache() is not True:
            raise RuntimeError("cache reset not acknowledged")
        self.version, self.digest = version, actual

    def publish_digests(
        self,
        version: int,
        expected: Mapping[str, str],
        *,
        reload: Callable[[], Any],
        readback: Callable[[], Mapping[str, str]],
        aliases: Callable[[], Mapping[int, int]],
        reset_cache: Callable[[], bool],
        on_device: Callable[[], bool] = lambda: True,
    ) -> SyncComparison:
        """Reload, read back per-parameter device digests, compare, reset caches, publish."""
        self._begin(version)
        reload()
        actual = readback()
        if not actual:
            raise RuntimeError("engine returned no weight digests")
        if on_device() is not True:
            raise RuntimeError("weight digests must be computed on the accelerator")
        self._check_platform()
        validate_loop_aliases(aliases())
        comparison = compare_digests(expected, actual)
        record = {"version": version, **comparison.to_dict()}
        self.history.append(record)
        if not comparison.ok:
            raise RuntimeError(f"weight readback digest mismatch: {json.dumps(record)}")
        if reset_cache() is not True:
            raise RuntimeError("cache reset not acknowledged")
        matched = {name: expected[name] for name in comparison.matched}
        self.version, self.digest = version, combine_digests(matched)
        record["digest"] = self.digest
        return comparison

    def require_version(self, version):
        if self.version is None or self.version != version:
            raise RuntimeError("rollout weight version is not published")


def expected_engine_digests(
    named_tensors: Iterable[tuple[str, torch.Tensor]],
    placements: Iterable[SGLangPlacement],
    digest_fn: Callable[[torch.Tensor], str],
) -> dict[SGLangPlacement, dict[str, str]]:
    """Digest, per engine rank, the tensors it should hold after loading ``named_tensors``."""
    layouts = {placement: SGLangLayout(placement) for placement in placements}
    out: dict[SGLangPlacement, dict[str, str]] = {p: {} for p in layouts}
    for hf_name, tensor in named_tensors:
        for placement, layout in layouts.items():
            for name, local in layout.feed(hf_name, tensor):
                out[placement][name] = digest_fn(local.contiguous())
    for layout in layouts.values():
        if layout.pending():
            raise ValueError(f"incomplete packed parameters: {layout.pending()[:4]}")
    return out
