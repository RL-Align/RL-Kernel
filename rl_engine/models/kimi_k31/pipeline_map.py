# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 pipeline stage map and validator (RFC #924 item 33, ``k31-pipeline-v1``).

A stage owns a contiguous range of decoder layers ``[lo, hi)``. The first stage also owns the
token embedding; the last stage owns the output AttnRes mix, the final norm and the LM head.

What crosses a stage boundary is the whole AttnRes residual state of NeMo's
``_forward_attn_residual``, not one hidden tensor:

* ``hidden`` ``[T, H]``: the running hidden state ``h`` (the block's partial sum since the last
  push), in the activation dtype;
* ``block_residual`` ``[T, k, H]``: the ``k`` block starts pushed so far (the *unmixed* prefix
  sums of layers ``0, 12, 24, ...``), in the same dtype. ``k`` is fixed by the cut layer: it is
  ``attn_res_layer_schedule(...)[lo].entries_in`` of the receiving stage.

NeMo's ``_partition_attn_residual_blocks`` only cuts at block starts (``lo % 12 == 0``) and
refuses more stages than blocks. Because the whole state above is handed over, a cut anywhere is
exact; ``plan_stages(policy="block_aligned")`` keeps NeMo's split (the default) and
``cuts=`` / ``policy="even_layers"`` place cuts inside a block on purpose. Every boundary records
whether it is mid-block and whether the receiving layer pushes a block start.

``validate_stage_map`` checks coverage, AttnRes entry counts and wire shapes per boundary, and,
with the pinned :class:`KimiK31Config`, assigns every text checkpoint parameter key to exactly one
stage (``assign_checkpoint_keys``). LoRA sync keys (``layers.{i}.<group>.<target>.lora_{A,B}``,
:meth:`K31LayerLoraBundle.export_sync_tensors`) are owned by the stage of layer ``i``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from rl_engine.contracts.operators.attn_res import (
    KERNEL_MAX_BLOCK_ENTRIES,
    attn_res_layer_schedule,
    partition_attn_residual_blocks,
)

__all__ = [
    "CONTRACT",
    "POLICIES",
    "K31Boundary",
    "K31Stage",
    "K31StageMap",
    "StageMapError",
    "assign_checkpoint_keys",
    "lora_key_layer",
    "plan_stages",
    "stage_footprint_bytes",
    "validate_stage_map",
]

CONTRACT = "k31-pipeline-v1"
POLICIES = ("block_aligned", "even_layers", "cuts")
_LAYER_KEY = re.compile(r"^(?:language_model\.model\.)?layers\.(\d+)\.")
_FIRST_STAGE_KEYS = ("language_model.model.embed_tokens.weight",)
_LAST_STAGE_KEYS = (
    "language_model.model.norm.weight",
    "language_model.model.output_attn_res_norm.weight",
    "language_model.model.output_attn_res_proj.weight",
    "language_model.lm_head.weight",
)


class StageMapError(ValueError):
    """A stage map that does not cover the model exactly, or a key no stage owns."""


@dataclass(frozen=True)
class K31Stage:
    """Stage ``pp_rank`` of ``pp``: decoder layers ``lo <= i < hi`` of ``num_layers``."""

    pp: int
    pp_rank: int
    lo: int
    hi: int
    num_layers: int
    entries_in: int  # AttnRes block starts that arrive (0 on the first stage)
    entries_out: int  # block starts handed to the next stage (or to the output mix)

    @property
    def first(self) -> bool:
        return self.pp_rank == 0

    @property
    def last(self) -> bool:
        return self.pp_rank == self.pp - 1

    @property
    def layers(self) -> range:
        return range(self.lo, self.hi)

    def owns_layer(self, index: int) -> bool:
        return self.lo <= index < self.hi

    def owns_key(self, key: str) -> bool:
        """Whether checkpoint key or LoRA sync key ``key`` lives on this stage."""
        layer = lora_key_layer(key)
        if layer is not None:
            if not 0 <= layer < self.num_layers:
                raise StageMapError(f"{key}: layer {layer} is outside 0..{self.num_layers - 1}")
            return self.owns_layer(layer)
        if key in _FIRST_STAGE_KEYS:
            return self.first
        if key in _LAST_STAGE_KEYS:
            return self.last
        raise StageMapError(f"{key}: no pipeline stage owns it")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pp_rank": self.pp_rank,
            "lo": self.lo,
            "hi": self.hi,
            "entries_in": self.entries_in,
            "entries_out": self.entries_out,
            "first": self.first,
            "last": self.last,
        }


@dataclass(frozen=True)
class K31Boundary:
    """The handoff into the stage that starts at decoder layer ``layer``."""

    layer: int  # first layer of the receiving stage
    src: int  # sending pp_rank
    dst: int  # receiving pp_rank
    entries: int  # k of block_residual on the wire
    mid_block: bool  # layer % block_size != 0 (NeMo would refuse this cut)
    receiver_pushes: bool  # the receiving layer pushes the received hidden as block start k

    def wire_shapes(self, tokens: int, hidden: int) -> dict[str, tuple[int, ...]]:
        return {"hidden": (tokens, hidden), "block_residual": (tokens, self.entries, hidden)}

    def wire_bytes_per_token(self, hidden: int, itemsize: int = 2) -> int:
        """Bytes per token in one direction: ``(k + 1) * H * itemsize``."""
        return (self.entries + 1) * hidden * itemsize

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "src": self.src,
            "dst": self.dst,
            "entries": self.entries,
            "mid_block": self.mid_block,
            "receiver_pushes": self.receiver_pushes,
        }


@dataclass(frozen=True)
class K31StageMap:
    """The stages of one pipeline split of ``num_layers`` decoder layers."""

    num_layers: int
    block_size: int
    policy: str
    stages: tuple[K31Stage, ...]

    @property
    def pp(self) -> int:
        return len(self.stages)

    @property
    def cuts(self) -> tuple[int, ...]:
        """First layer of stages ``1 .. pp-1``."""
        return tuple(s.lo for s in self.stages[1:])

    def boundaries(self) -> tuple[K31Boundary, ...]:
        return tuple(
            K31Boundary(
                layer=s.lo,
                src=s.pp_rank - 1,
                dst=s.pp_rank,
                entries=s.entries_in,
                mid_block=s.lo % self.block_size != 0,
                receiver_pushes=s.lo % self.block_size == 0,
            )
            for s in self.stages[1:]
        )

    def stage_of_layer(self, layer: int) -> K31Stage:
        for s in self.stages:
            if s.owns_layer(layer):
                return s
        raise StageMapError(f"no stage owns layer {layer}")

    def owner(self, key: str) -> int:
        """``pp_rank`` of the single stage that owns ``key``."""
        layer = lora_key_layer(key)
        if layer is not None and 0 <= layer < self.num_layers:
            return self.stage_of_layer(layer).pp_rank
        owners = [s.pp_rank for s in self.stages if s.owns_key(key)]
        if len(owners) != 1:
            raise StageMapError(f"{key}: owned by stages {owners}, not exactly one")
        return owners[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": CONTRACT,
            "num_layers": self.num_layers,
            "block_size": self.block_size,
            "policy": self.policy,
            "pp": self.pp,
            "cuts": list(self.cuts),
            "stages": [s.to_dict() for s in self.stages],
            "boundaries": [b.to_dict() for b in self.boundaries()],
        }


def lora_key_layer(key: str) -> int | None:
    """Decoder layer of a checkpoint key (``language_model.model.layers.N.``) or LoRA sync key
    (``layers.N.``); ``None`` for keys outside the decoder layers."""
    m = _LAYER_KEY.match(key)
    return int(m.group(1)) if m else None


def _ranges_from_cuts(num_layers: int, cuts: Sequence[int]) -> list[range]:
    edges = [0, *[int(c) for c in cuts], num_layers]
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise StageMapError(
            f"cuts {list(cuts)} must be strictly increasing inside 1..{num_layers - 1}"
        )
    return [range(a, b) for a, b in zip(edges, edges[1:])]


def plan_stages(
    num_layers: int,
    pp: int,
    *,
    policy: str = "block_aligned",
    cuts: Sequence[int] | None = None,
    block_size: int = 12,
) -> K31StageMap:
    """Split ``num_layers`` layers into ``pp`` stages.

    ``block_aligned``: NeMo's ``_partition_attn_residual_blocks`` (whole blocks per stage; refuses
    ``pp`` > number of blocks). ``even_layers``: ``num_layers // pp`` layers per stage, remainder
    on the first stages (cuts may fall inside a block). ``cuts``: the given first layers of
    stages ``1 .. pp-1`` (``policy`` is then ``"cuts"``).
    """
    if isinstance(pp, bool) or not isinstance(pp, int) or pp < 1:
        raise StageMapError(f"pp must be a positive integer, got {pp!r}")
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
        raise StageMapError(f"num_layers must be a positive integer, got {num_layers!r}")
    if cuts is not None:
        policy = "cuts"
        if len(cuts) != pp - 1:
            raise StageMapError(f"{pp} stages need {pp - 1} cuts, got {list(cuts)}")
        ranges = _ranges_from_cuts(num_layers, cuts)
    elif policy == "block_aligned":
        try:
            ranges = partition_attn_residual_blocks(num_layers, block_size, pp)
        except ValueError as exc:
            raise StageMapError(str(exc)) from exc
    elif policy == "even_layers":
        if pp > num_layers:
            raise StageMapError(f"{num_layers} layers cannot fill {pp} stages")
        base, extra = divmod(num_layers, pp)
        sizes = [base + (s < extra) for s in range(pp)]
        edges = [0]
        for size in sizes:
            edges.append(edges[-1] + size)
        ranges = [range(a, b) for a, b in zip(edges, edges[1:])]
    else:
        raise StageMapError(f"unknown policy {policy!r}; expected one of {POLICIES}")
    schedule = attn_res_layer_schedule(num_layers, block_size)
    stages = tuple(
        K31Stage(
            pp=pp,
            pp_rank=i,
            lo=r.start,
            hi=r.stop,
            num_layers=num_layers,
            entries_in=schedule[r.start].entries_in,
            entries_out=schedule[r.stop - 1].entries_out,
        )
        for i, r in enumerate(ranges)
    )
    stage_map = K31StageMap(num_layers, block_size, policy, stages)
    validate_stage_map(stage_map)
    return stage_map


def validate_stage_map(stage_map: K31StageMap, config: Any = None) -> dict[str, Any]:
    """Refuse a map that is not an exact partition with consistent AttnRes state; report it.

    With ``config`` (a :class:`KimiK31Config`), every text checkpoint key is also assigned to
    exactly one stage, the per-layer roles are checked against the config, and the report adds
    per-stage KDA / DSA / dense layer lists and key counts.
    """
    L, B = stage_map.num_layers, stage_map.block_size
    stages = stage_map.stages
    if not stages:
        raise StageMapError("no stages")
    held = [i for s in stages for i in s.layers]
    if held != list(range(L)):
        raise StageMapError(f"the stages hold layers {held[:8]}..., not 0..{L - 1} once each")
    schedule = attn_res_layer_schedule(L, B)
    for i, s in enumerate(stages):
        if s.pp_rank != i or s.pp != len(stages) or s.num_layers != L:
            raise StageMapError(f"stage {i} is labelled {s.pp_rank}/{s.pp} of {s.num_layers}")
        if s.hi <= s.lo:
            raise StageMapError(f"stage {i} holds no layer")
        if s.entries_in != schedule[s.lo].entries_in:
            raise StageMapError(
                f"stage {i} expects {s.entries_in} block entries at layer {s.lo}, the AttnRes "
                f"schedule has {schedule[s.lo].entries_in}"
            )
        if s.entries_out != schedule[s.hi - 1].entries_out:
            raise StageMapError(
                f"stage {i} hands on {s.entries_out} block entries, schedule differs"
            )
        if i > 0 and stages[i - 1].entries_out != s.entries_in:
            raise StageMapError(
                f"boundary {s.lo}: stage {i - 1} sends {stages[i - 1].entries_out} entries, "
                f"stage {i} expects {s.entries_in}"
            )
        if s.entries_out > KERNEL_MAX_BLOCK_ENTRIES:
            raise StageMapError(f"stage {i} needs {s.entries_out} > {KERNEL_MAX_BLOCK_ENTRIES}")
        if i > 0 and s.entries_in < 1:
            raise StageMapError(f"boundary {s.lo} carries no block entry")
    report: dict[str, Any] = stage_map.to_dict()
    report["mid_block_cuts"] = [b.layer for b in stage_map.boundaries() if b.mid_block]
    report["block_start_cuts"] = [b.layer for b in stage_map.boundaries() if not b.mid_block]
    if config is not None:
        if config.num_hidden_layers != L or config.attn_res_block_size != B:
            raise StageMapError(
                f"the map splits {L} layers / block {B}, the config has "
                f"{config.num_hidden_layers} / {config.attn_res_block_size}"
            )
        owned = assign_checkpoint_keys(stage_map, config)
        per_stage = []
        for s in stages:
            roles = [config.layer_role(i) for i in s.layers]
            per_stage.append(
                {
                    "pp_rank": s.pp_rank,
                    "kda_layers": [r.layer_idx for r in roles if r.attention_type == "kda"],
                    "dsa_layers": [r.layer_idx for r in roles if r.attention_type == "gated_dsa"],
                    "dense_layers": [r.layer_idx for r in roles if r.mlp_type == "dense"],
                    "attn_res_blocks": sorted({r.attn_res_block_id for r in roles}),
                    "checkpoint_keys": len(owned[s.pp_rank]),
                }
            )
        report["per_stage"] = per_stage
        report["checkpoint_keys_total"] = sum(len(v) for v in owned.values())
    return report


def assign_checkpoint_keys(stage_map: K31StageMap, config: Any) -> dict[int, list[str]]:
    """Every text checkpoint key of ``config`` on exactly one stage (``pp_rank -> keys``).

    Vision keys (Phase B) are not part of the text pipeline and are not assigned.
    """
    keys: Iterable[str] = config.iter_expected_parameter_keys(include_vision=False)
    out: dict[int, list[str]] = {s.pp_rank: [] for s in stage_map.stages}
    for key in keys:
        out[stage_map.owner(key)].append(key)
    return out


def stage_footprint_bytes(stage_map: K31StageMap, spec: Any) -> list[dict[str, int]]:
    """Checkpoint bytes per stage from the #970 capacity planner's per-layer formulas.

    ``spec`` is a ``KimiK31Spec``; bytes are split by layer type (KDA / DSA attention, dense /
    MoE MLP incl. MXFP4 routed experts, AttnRes + norms) plus embedding (first) and LM head
    (last). Vision is excluded.
    """
    from rl_engine.validation.k31_capacity_fixture.capacity import (
        KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED,
        compute_checkpoint_footprint,
    )

    full = compute_checkpoint_footprint(spec, include_vision=False)
    n_dense = spec.first_k_dense_replace
    n_moe = spec.num_hidden_layers - n_dense
    per_kda = full.bf16_kda_attn_bytes // spec.num_kda_layers
    per_dsa = full.bf16_dsa_attn_bytes // spec.num_dsa_layers
    per_dense = full.bf16_dense_mlp_bytes // n_dense
    per_moe = (
        full.mxfp4_codes_bytes
        + full.mxfp4_scales_bytes
        + full.bf16_shared_expert_bytes
        + full.bf16_latent_router_bytes
    ) // n_moe
    per_norm = 6 * spec.hidden_size * 2
    embed = spec.vocab_size * spec.hidden_size * 2
    dsa = set(KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED)
    rows = []
    for s in stage_map.stages:
        attn = sum(per_dsa if (i + 1) in dsa else per_kda for i in s.layers)
        mlp = sum(per_dense if i < n_dense else per_moe for i in s.layers)
        norms = per_norm * len(s.layers)
        head = (embed + 3 * spec.hidden_size * 2) if s.last else 0
        first = embed if s.first else 0
        rows.append(
            {
                "pp_rank": s.pp_rank,
                "attention_bytes": attn,
                "mlp_bytes": mlp,
                "norm_attnres_bytes": norms,
                "embedding_bytes": first,
                "head_bytes": head,
                "total_bytes": attn + mlp + norms + first + head,
            }
        )
    return rows
