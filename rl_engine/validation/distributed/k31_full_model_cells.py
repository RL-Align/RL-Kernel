# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1-Pro full-checkpoint topology cell plan (RFC #924 item 38).

Item 38 runs the released checkpoint (``moonshotai/Kimi-K3.1-Pro`` at the pinned
revision, about 1.56 TB with MXFP4 routed experts) through the layouts that items
31/32/33/35/37 qualified on reduced fixtures. This module decides, before any GPU
is allocated, which of those layouts are checked, on how many nodes, and how:

* ``resident``: every weight the rank owns stays in HBM for the whole cell;
* ``streamed_reference``: the TP1/PP1/CP1/EP1 reference runs on one GPU and reads
  each layer's weights again for every forward (node page cache -> HBM), because
  1.47 TB does not fit in HBM. Values are the same bytes as a resident load; only
  the load schedule differs;
* ``rejected``: fail-closed with the code the item 37 matrix uses (plus the
  item 38 codes below);
* ``sm90_only``: a strict kernel the cell needs is SM90-only, so the cell goes to
  the H100 runbook.

Byte accounting is per tensor, with the sharding rule the item 37 chain applies
(column-parallel and row-parallel weights split over TP, latent/router/indexer and
norm weights replicated on every TP rank, routed experts split over EP inside a
pipeline stage, CP and DP replicas holding full copies). The inventory is derived
from the pinned config and is checked tensor by tensor against the safetensors
headers of the downloaded checkpoint (:func:`compare_with_headers`).
"""

from __future__ import annotations

import json
import os
import re
import struct
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from rl_engine.validation.distributed import k31_multinode_matrix as mm

SCHEMA_VERSION = "rlkernel.k31.full_model_cells.v1"
CHECKPOINT_REPO = "moonshotai/Kimi-K3.1-Pro"
CHECKPOINT_REVISION = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
PREFIX = "language_model.model."

#: Usable HBM as torch reports it (``total_memory``) on the cluster cards.
HBM_GIB = {"b200": 178.4, "h100": 93.1}
#: Fixed per-rank reserve: CUDA context, NCCL buffers, allocator slack.
RESERVE_GIB = 6.0
#: Routed experts are dequantized to BF16 for this many local experts at a time.
DEQUANT_CHUNK_EXPERTS = 64
#: Strict full-model fixture: the item 31 packed sequences (DSA sees > 2048 keys).
FIXTURE_SEQLENS = (2304, 416, 128)  # item 29's text fixture

ITEM38_CODES = {
    "sp_with_routed_experts_not_composed": (
        "item 37's SP cells run item 35's chain without the routed-expert term; the "
        "full model has routed experts in 92 of 93 layers"
    ),
    "exceeds_hbm": (
        "the rank's resident share (weights, dequant scratch, activations, reserve) is "
        "larger than HBM; routed experts shard only over EP, so EP1 layouts cannot hold "
        "the 1.45 TB expert bank; streaming it per forward on every rank is not run"
    ),
}


@dataclass(frozen=True)
class K31TextConfig:
    """Pinned Kimi-K3.1-Pro text config (``config.json`` at the pinned revision)."""

    hidden: int = 7168
    vocab: int = 163840
    layers: int = 93
    heads: int = 96
    head_dim: int = 128
    kda_gate_rank: int = 128
    a_log_size: int = 128
    conv: int = 4
    dense_inter: int = 33792
    moe_inter: int = 3072
    latent: int = 3584
    experts: int = 896
    shared_inter: int = 2 * 3072
    q_lora: int = 1536
    kv_lora: int = 512
    nope: int = 128
    rope: int = 64
    v_head: int = 128
    index_heads: int = 32
    index_dim: int = 128
    first_dense: int = 1
    group: int = 32
    dsa_layers_1based: tuple[int, ...] = tuple(list(range(4, 93, 4)) + [93])

    @property
    def width(self) -> int:
        return self.heads * self.head_dim

    def kind(self, layer: int) -> str:
        return "dsa" if (layer + 1) in self.dsa_layers_1based else "kda"


@dataclass(frozen=True)
class TensorEntry:
    name: str
    layer: int  # -1: embedding (first stage), 93: output AttnRes, norm, lm_head (last)
    shape: tuple[int, ...]
    dtype: str  # safetensors dtype
    rule: str  # col | row | rep | expert

    @property
    def nbytes(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n * {"BF16": 2, "F32": 4, "U8": 1}[self.dtype]


def inventory(cfg: K31TextConfig = K31TextConfig()) -> list[TensorEntry]:
    """Every text-decoder tensor of the checkpoint with its item 37 sharding rule."""

    h, w = cfg.hidden, cfg.width
    out: list[TensorEntry] = []

    def add(layer: int, name: str, shape: Sequence[int], dtype: str, rule: str) -> None:
        out.append(TensorEntry(name, layer, tuple(shape), dtype, rule))

    add(-1, "language_model.model.embed_tokens.weight", (cfg.vocab, h), "BF16", "rep")
    for i in range(cfg.layers):
        p = f"{PREFIX}layers.{i}."
        for n in ("input_layernorm", "post_attention_layernorm", "self_attention_res_norm",
                  "mlp_res_norm"):  # fmt: skip
            add(i, f"{p}{n}.weight", (h,), "BF16", "rep")
        for n in ("self_attention_res_proj", "mlp_res_proj"):
            add(i, f"{p}{n}.weight", (1, h), "BF16", "rep")
        a = f"{p}self_attn."
        if cfg.kind(i) == "kda":
            for n in ("q_proj", "k_proj", "v_proj", "g_proj"):
                add(i, f"{a}{n}.weight", (w, h), "BF16", "col")
            add(i, f"{a}f_a_proj.weight", (cfg.kda_gate_rank, h), "BF16", "rep")
            add(i, f"{a}f_b_proj.weight", (w, cfg.kda_gate_rank), "BF16", "col")
            add(i, f"{a}b_proj.weight", (cfg.heads, h), "BF16", "col")
            for n in "qkv":
                add(i, f"{a}{n}_conv1d.weight", (w, 1, cfg.conv), "F32", "col")
            add(i, f"{a}A_log", (cfg.a_log_size,), "F32", "rep")
            add(i, f"{a}dt_bias", (w,), "F32", "col")
            add(i, f"{a}o_norm.weight", (cfg.head_dim,), "F32", "rep")
            add(i, f"{a}o_proj.weight", (h, w), "BF16", "row")
        else:
            qk = cfg.nope + cfg.rope
            add(i, f"{a}q_a_proj.weight", (cfg.q_lora, h), "BF16", "rep")
            add(i, f"{a}q_a_layernorm.weight", (cfg.q_lora,), "BF16", "rep")
            add(i, f"{a}q_b_proj.weight", (cfg.heads * qk, cfg.q_lora), "BF16", "col")
            add(i, f"{a}kv_a_proj_with_mqa.weight", (cfg.kv_lora + cfg.rope, h), "BF16", "rep")
            add(i, f"{a}kv_a_layernorm.weight", (cfg.kv_lora,), "BF16", "rep")
            add(i, f"{a}kv_b_proj.weight", (cfg.heads * (cfg.nope + cfg.v_head), cfg.kv_lora),
                "BF16", "col")  # fmt: skip
            add(i, f"{a}g_proj.weight", (cfg.heads * cfg.v_head, h), "BF16", "col")
            add(i, f"{a}o_proj.weight", (h, cfg.heads * cfg.v_head), "BF16", "row")
            x = f"{a}indexer."
            add(i, f"{x}wq_b.weight", (cfg.index_heads * cfg.index_dim, cfg.q_lora), "BF16", "rep")
            add(i, f"{x}wk.weight", (cfg.index_dim, h), "BF16", "rep")
            add(i, f"{x}k_norm.weight", (cfg.index_dim,), "BF16", "rep")
            add(i, f"{x}k_norm.bias", (cfg.index_dim,), "BF16", "rep")
            add(i, f"{x}weights_proj.weight", (cfg.index_heads, h), "BF16", "rep")
        if i < cfg.first_dense:
            m = f"{p}mlp."
            add(i, f"{m}gate_proj.weight", (cfg.dense_inter, h), "BF16", "col")
            add(i, f"{m}up_proj.weight", (cfg.dense_inter, h), "BF16", "col")
            add(i, f"{m}down_proj.weight", (h, cfg.dense_inter), "BF16", "row")
            continue
        m = f"{p}block_sparse_moe."
        add(i, f"{m}gate.weight", (cfg.experts, h), "BF16", "rep")
        add(i, f"{m}gate.e_score_correction_bias", (cfg.experts,), "F32", "rep")
        add(i, f"{m}routed_expert_down_proj.weight", (cfg.latent, h), "BF16", "rep")
        add(i, f"{m}routed_expert_norm.weight", (cfg.latent,), "BF16", "rep")
        add(i, f"{m}routed_expert_up_proj.weight", (h, cfg.latent), "BF16", "rep")
        s = f"{m}shared_experts."
        add(i, f"{s}gate_proj.weight", (cfg.shared_inter, h), "BF16", "col")
        add(i, f"{s}up_proj.weight", (cfg.shared_inter, h), "BF16", "col")
        add(i, f"{s}down_proj.weight", (h, cfg.shared_inter), "BF16", "row")
        for e in range(cfg.experts):
            x = f"{m}experts.{e}."
            for wn in ("w1", "w3"):
                add(i, f"{x}{wn}.weight_packed", (cfg.moe_inter, cfg.latent // 2), "U8", "expert")
                add(i, f"{x}{wn}.weight_scale", (cfg.moe_inter, cfg.latent // cfg.group), "U8",
                    "expert")  # fmt: skip
            add(i, f"{x}w2.weight_packed", (cfg.latent, cfg.moe_inter // 2), "U8", "expert")
            add(i, f"{x}w2.weight_scale", (cfg.latent, cfg.moe_inter // cfg.group), "U8", "expert")
    add(cfg.layers, f"{PREFIX}output_attn_res_norm.weight", (h,), "BF16", "rep")
    add(cfg.layers, f"{PREFIX}output_attn_res_proj.weight", (1, h), "BF16", "rep")
    add(cfg.layers, "language_model.model.norm.weight", (h,), "BF16", "rep")
    add(cfg.layers, "language_model.lm_head.weight", (cfg.vocab, h), "BF16", "col")
    return out


# ---------------------------------------------------------------------------
# Checkpoint headers
# ---------------------------------------------------------------------------


def read_headers(checkpoint_dir: str) -> dict[str, dict[str, Any]]:
    """``{tensor: {dtype, shape, file}}`` from every ``model-*.safetensors`` header."""

    out: dict[str, dict[str, Any]] = {}
    for f in sorted(os.listdir(checkpoint_dir)):
        if not (f.startswith("model-") and f.endswith(".safetensors")):
            continue
        with open(os.path.join(checkpoint_dir, f), "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        header.pop("__metadata__", None)
        for k, v in header.items():
            out[k] = {"dtype": v["dtype"], "shape": list(v["shape"]), "file": f}
    return out


_TEXT = re.compile(r"^language_model\.(model\.|lm_head)")


def compare_with_headers(
    headers: dict[str, dict[str, Any]],
    inv: Iterable[TensorEntry] | None = None,
    *,
    complete: bool,
) -> dict[str, Any]:
    """Tensor-by-tensor check of the derived inventory against the checkpoint headers.

    ``complete=False`` (download in progress) checks only the layers whose tensors are
    all present and reports the rest as pending; ``complete=True`` also requires that
    the header holds no text tensor the inventory lacks and vice versa.
    """

    inv = list(inventory() if inv is None else inv)
    by_layer: dict[int, list[TensorEntry]] = {}
    for t in inv:
        by_layer.setdefault(t.layer, []).append(t)
    mismatched: list[dict[str, Any]] = []
    checked_layers, pending_layers = [], []
    for layer, entries in sorted(by_layer.items()):
        present = [t for t in entries if t.name in headers]
        if len(present) < len(entries) and not complete:
            pending_layers.append(layer)
            continue
        checked_layers.append(layer)
        for t in entries:
            h = headers.get(t.name)
            if h is None or h["dtype"] != t.dtype or tuple(h["shape"]) != t.shape:
                mismatched.append({"name": t.name, "want": [t.dtype, list(t.shape)], "got": h})
    known = {t.name for t in inv}
    extra = sorted(k for k in headers if _TEXT.match(k) and k not in known)
    if not complete:
        # A header tensor of a layer we did not fully check may still be legitimate.
        extra = [k for k in extra if _layer_of(k) in checked_layers]
    return {
        "complete": complete,
        "checked_layers": checked_layers,
        "pending_layers": pending_layers,
        "mismatched": mismatched,
        "unexpected_text_tensors": extra,
        "ok": not mismatched and not extra and (not complete or not pending_layers),
    }


def _layer_of(name: str) -> int:
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else -2


# ---------------------------------------------------------------------------
# Per-rank bytes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RankBytes:
    stage: int
    layers: tuple[int, int]
    weights: int
    experts: int
    dequant_scratch: int
    activations: int
    reserve: int

    @property
    def total(self) -> int:
        return self.weights + self.dequant_scratch + self.activations + self.reserve


def expert_bf16_bytes(cfg: K31TextConfig = K31TextConfig()) -> int:
    """BF16 bytes of one dequantized expert (w1, w3 ``[F, L]``, w2 ``[L, F]``)."""

    return 3 * cfg.moe_inter * cfg.latent * 2


def stage_rank_bytes(
    layout: mm.K31Layout,
    world: int,
    inv: Sequence[TensorEntry] | None = None,
    cfg: K31TextConfig = K31TextConfig(),
    seqlens: Sequence[int] = FIXTURE_SEQLENS,
) -> list[RankBytes]:
    """Bytes one rank of each pipeline stage holds (every rank of a stage is alike)."""

    inv = list(inventory(cfg) if inv is None else inv)
    stage_map = mm.resolve_stage_map(layout, cfg.layers)
    experts_local = cfg.experts // layout.ep
    tokens_local = sum(seqlens) // layout.cp
    out = []
    last = len(stage_map.stages) - 1
    for s, st in enumerate(stage_map.stages):
        weights = experts = 0
        for t in inv:
            in_stage = st.lo <= t.layer < st.hi
            if t.layer == -1:
                in_stage = s == 0
            elif t.layer == cfg.layers:
                in_stage = s == last
            if not in_stage:
                continue
            if t.rule == "expert":
                b = t.nbytes // layout.ep
                experts += b
            elif t.rule in ("col", "row"):
                b = t.nbytes // layout.tp
            else:
                b = t.nbytes
            weights += b
        moe_here = any(cfg.first_dense <= i for i in range(st.lo, st.hi))
        scratch = min(experts_local, DEQUANT_CHUNK_EXPERTS) * expert_bf16_bytes(cfg)
        scratch = scratch if moe_here else 0
        # Logits (BF16 + two FP32 copies) on the last stage; a working set of ~40
        # hidden-wide FP32 rows per token; the portable DSA layer's FP32 T x T scores.
        act = tokens_local * cfg.hidden * 4 * 40
        if s == last:
            act += tokens_local * (cfg.vocab // layout.tp) * 10
        t_all = sum(seqlens)
        act += 4 * t_all * t_all * 4
        out.append(
            RankBytes(
                stage=s,
                layers=(st.lo, st.hi),
                weights=weights,
                experts=experts,
                dequant_scratch=scratch,
                activations=act,
                reserve=int(RESERVE_GIB * 2**30),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

#: Strict DSA (#956/#957), the MXFP4 expert GEMM (P5 sm90 fused MLP) and the
#: sm_90a det_gemm are SM90-only. The B200 cells use the item 37 portable DSA layer
#: and BF16 grouped GEMM on exactly dequantized MXFP4 weights (W4A16 reference);
#: the H100 runbook runs the same cells with the SM90 kernels on 2 x 4 H100.
SM90_ONLY_KERNELS = ("dsa_strict_956_957", "mxfp4_expert_p5_sm90", "det_gemm_sm90a")


@dataclass
class FullModelCell:
    layout: dict[str, Any]
    layout_name: str
    placement: str
    nodes: int
    world: int
    dp: int
    mode: str  # resident | streamed_reference | rejected
    code: str = ""
    reason: str = ""
    per_rank_gib: list[float] = field(default_factory=list)
    stages: list[list[int]] = field(default_factory=list)

    @property
    def cell_id(self) -> str:
        return f"k31_full93__{self.layout_name}__{self.placement}__n{self.nodes}"


def _gib(b: int) -> float:
    return round(b / 2**30, 1)


def classify(
    layout: mm.K31Layout,
    placement: str,
    nodes: int,
    *,
    gpus_per_node: int = 8,
    hbm_gib: float = HBM_GIB["b200"],
    inv: Sequence[TensorEntry] | None = None,
) -> FullModelCell:
    """Resident, streamed or rejected for this layout on ``nodes`` nodes."""

    world = nodes * gpus_per_node
    cell = FullModelCell(
        layout=asdict(layout), layout_name=layout.name, placement=placement, nodes=nodes,
        world=world, dp=layout.dp(world) if world % layout.model_ranks == 0 else 0,
        mode="rejected",
    )  # fmt: skip
    if layout.sp > 1:
        cell.code = "sp_with_routed_experts_not_composed"
        cell.reason = ITEM38_CODES[cell.code]
        return cell
    try:
        pl = mm.make_placement(placement, world, gpus_per_node, layout=layout)
        mm.validate_layout(layout, mm.FIXTURE_4L, world, gpus_per_node, pl)
    except mm.MeshError as exc:
        cell.code, cell.reason = exc.code, str(exc)
        return cell
    ranks = stage_rank_bytes(layout, world, inv)
    cell.stages = [list(r.layers) for r in ranks]
    cell.per_rank_gib = [_gib(r.total) for r in ranks]
    if layout == mm.REFERENCE_LAYOUT:
        # The single-GPU reference (one rank, DP 1) streams its layers on every forward.
        cell.mode, cell.dp = "streamed_reference", 1
    elif max(r.total for r in ranks) <= hbm_gib * 2**30:
        cell.mode = "resident"
    else:
        cell.code = "exceeds_hbm"
        cell.reason = ITEM38_CODES[cell.code]
    return cell


def item37_layouts(nodes: int, gpus_per_node: int = 8) -> list[tuple[mm.K31Layout, str]]:
    """Strict (layout, placement) pairs of item 37's plan for ``nodes`` nodes."""

    seen: dict[tuple[str, str], tuple[mm.K31Layout, str]] = {}
    for c in mm.default_cells(nodes * gpus_per_node, gpus_per_node):
        if not c.strict or (c.case.chain == "item35" and c.layout.sp == 1):
            continue  # controls, and item 35's TP1 boundary reference
        seen.setdefault((c.layout.name, c.placement), (c.layout, c.placement))
    return list(seen.values())


def plan(nodes_list: Sequence[int] = (2, 4), *, gpus_per_node: int = 8) -> dict[str, Any]:
    """The item 38 cell plan: every item 37 strict layout on 2 and 4 B200 nodes."""

    inv = inventory()
    cells = []
    for nodes in nodes_list:
        for layout, placement in item37_layouts(nodes, gpus_per_node):
            cells.append(classify(layout, placement, nodes, gpus_per_node=gpus_per_node,
                                  inv=inv))  # fmt: skip
    total = sum(t.nbytes for t in inv)
    experts = sum(t.nbytes for t in inv if t.rule == "expert")
    return {
        "schema": SCHEMA_VERSION,
        "checkpoint": {"repo": CHECKPOINT_REPO, "revision": CHECKPOINT_REVISION},
        "text_bytes": total,
        "routed_expert_bytes": experts,
        "hbm_gib": HBM_GIB["b200"],
        "dequant_chunk_experts": DEQUANT_CHUNK_EXPERTS,
        "sm90_only_kernels": list(SM90_ONLY_KERNELS),
        "cells": [asdict(c) | {"cell_id": c.cell_id} for c in cells],
    }


FIXTURE = "k31_full93_ckpt"


def runner_cells(world: int, local_world: int) -> list[tuple[mm.CellSpec, str]]:
    """``(cell, mode)`` the item 38 runner executes on ``world`` ranks.

    One GPU: the streamed TP1/PP1/CP1/EP1 reference, twice (determinism). Two or four
    8-GPU nodes: every resident cell of :func:`plan` plus one bit-flip control.
    """

    if world == 1:
        return [(mm.CellSpec(FIXTURE, mm.REFERENCE_LAYOUT, repeats=2), "streamed_reference")]
    if local_world != 8 or world % local_world:
        raise mm.MeshError("full_model_needs_8_gpu_nodes", f"world {world}, local {local_world}")
    nodes = world // local_world
    out = []
    for c in plan((nodes,), gpus_per_node=local_world)["cells"]:
        if c["mode"] != "resident":
            continue
        layout = mm.K31Layout(**c["layout"])
        out.append((mm.CellSpec(FIXTURE, layout, placement=c["placement"]), "resident"))
    # Negative control: one bit of one rank's o_proj shard in the last stage.
    ctl = mm.K31Layout(tp=8, pp=2, ep=8) if nodes == 2 else mm.K31Layout(tp=8, pp=4, ep=8)
    last_lo = mm.resolve_stage_map(ctl, 93).stages[-1].lo
    fault = mm.FaultSpec(
        layer=last_lo + 1, weight="o_proj",
        logical_rank=mm.logical_rank(ctl, world, tp=ctl.tp - 1, cp=0, dp=0, pp=ctl.pp - 1),
    )  # fmt: skip
    out.append((mm.CellSpec(FIXTURE, ctl, case=mm.CellCase("nc_fault_bitflip", fault=fault)),
                "resident"))  # fmt: skip
    return out


def observed_layout(ranks: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Parallel sizes the ranks actually ran with (from their mesh coordinates)."""

    def size(axis: str) -> int:
        return 1 + max(int(r["coords"][axis]) for r in ranks)

    return {"tp": size("tp"), "cp": size("cp"), "pp": size("pp"), "dp": size("dp"),
            "ep": size("ep"), "ranks": len(ranks)}  # fmt: skip


def ledger_checks(
    layout: mm.K31Layout,
    info: dict[str, Any],
    ranks: Sequence[dict[str, Any]],
    world: int,
    repeats: int,
    num_layers: int = 93,
) -> dict[str, Any]:
    """Item 38 gates of one cell: no silent layout change, complete, fallback-free, provenance."""

    obs = observed_layout(ranks)
    want = {"tp": layout.tp, "cp": layout.cp, "pp": layout.pp, "dp": info["dp"],
            "ep": layout.ep, "ranks": world}  # fmt: skip
    layers_by_stage: dict[int, set[int]] = {}
    complete = len(ranks) == world
    fallback = 0
    for r in ranks:
        runs = r.get("runs", [])
        complete &= sorted(x["repeat"] for x in runs) == list(range(repeats))
        for run in runs:
            ids = {e["layer_id"] for e in run.get("trace", [])}
            stage = int(r["coords"]["pp"])
            prev = layers_by_stage.setdefault(stage, ids)
            complete &= prev == ids
            fallback += sum(1 for e in run.get("trace", []) if e.get("fallback_used"))
    covered = sorted(set().union(*layers_by_stage.values())) if layers_by_stage else []
    complete &= covered == list(range(num_layers))
    stages = [sorted(layers_by_stage[s]) for s in sorted(layers_by_stage)]
    complete &= all(
        st == list(range(lo, hi)) for st, (lo, hi) in zip(stages, info["stages"], strict=False)
    ) and len(stages) == len(info["stages"])
    ledgers = [r.get("ckpt_ledger") or {} for r in ranks]
    revs = {x.get("checkpoint_revision") for x in ledgers}
    tokens = {x.get("token_digest") for x in ledgers}
    return {
        "requested_layout": want,
        "observed_layout": obs,
        "no_silent_layout_change": obs == want,
        "complete": bool(complete),
        "fallback_free": fallback == 0,
        "fallback_events": fallback,
        "checkpoint_revision_ok": revs == {CHECKPOINT_REVISION},
        "token_digest_agree": len(tokens) == 1 and "" not in tokens,
        "token_digest": next(iter(tokens)) if len(tokens) == 1 else None,
        "experts_kernel": sorted({x.get("experts_kernel", "") for x in ledgers}),
        "bytes_read_max_rank": max((x.get("reader_bytes", 0) for x in ledgers), default=0),
    }


# ---------------------------------------------------------------------------
# Per-layer cells (option C: a node that cannot hold the checkpoint, e.g. 4 x H100)
# ---------------------------------------------------------------------------

#: Layers the reference dumps (``k31_full_model.DUMP_LAYERS``); 92 also runs the head.
LAYER_CELL_LAYERS = (0, 1, 3, 11, 12, 91, 92)
LAYER_CELL_GPUS = 4
#: Layer of the per-layer negative control (one bit of one TP rank's ``o_proj`` shard).
LAYER_CELL_CONTROL_LAYER = 1


def layer_cells(world: int = LAYER_CELL_GPUS, local_world: int = LAYER_CELL_GPUS):
    """``CellSpec`` list of one per-layer pass on one 4-GPU node: TP1 reference first.

    TP/CP/EP of one layer (PP and SP do not apply to a single layer); every cell keeps
    the full 896-expert MoE of the layer, sharded over EP only.
    """

    if world != LAYER_CELL_GPUS or local_world < LAYER_CELL_GPUS:
        raise mm.MeshError("layer_cells_world", f"per-layer cells run on 4 ranks, not {world}")
    lay = mm._L
    cells = [mm.CellSpec(FIXTURE, mm.REFERENCE_LAYOUT, repeats=2)]
    for layout in (lay(tp=2), lay(tp=4), lay(cp=2), lay(cp=4), lay(ep=2), lay(ep=4),
                   lay(tp=2, ep=4), lay(tp=4, ep=4), lay(tp=2, cp=2, ep=4)):  # fmt: skip
        cells.append(mm.CellSpec(FIXTURE, layout))
    cells.append(mm.CellSpec(FIXTURE, lay(tp=2, cp=2, ep=4), placement="reverse_local"))
    fault = mm.FaultSpec(
        layer=LAYER_CELL_CONTROL_LAYER, weight="o_proj",
        logical_rank=mm.logical_rank(lay(tp=2), world, tp=1, cp=0, dp=0, pp=0),
    )  # fmt: skip
    cells.append(mm.CellSpec(FIXTURE, lay(tp=2), case=mm.CellCase("nc_fault_bitflip", fault=fault)))
    return cells


def _bits(t: Any) -> Any:
    import torch

    t = t.contiguous()
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def compare_layer_cell(
    reference: dict[str, Any], candidate: dict[str, Any], **localize: Any
) -> dict[str, Any]:
    """Bits of a per-layer cell vs the same node's TP1 cell: output, history, boundaries, logp."""

    out: dict[str, Any] = {}
    equal = True
    for key in ("h_out", "blocks_out", "selected_logp", "lse"):
        ref, got = reference.get(key), candidate.get(key)
        if ref is None and got is None:
            continue
        if ref is None or got is None or ref.shape != got.shape:
            out[f"{key}_mismatched"] = -1
            equal = False
            continue
        mism = int((_bits(ref) != _bits(got)).sum())
        out[f"{key}_mismatched"] = mism
        equal &= mism == 0
    drift = mm.first_drift(reference["boundaries"], candidate["boundaries"], **localize)
    out["boundaries"] = len(candidate["boundaries"])
    out["first_drift"] = drift
    out["bitwise_equal"] = bool(equal and drift is None)
    return out


def compare_with_dump(
    dump: dict[str, Any], candidate: dict[str, Any], head: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Cross-device distance to the reference dump (another GPU architecture): reported only."""

    out: dict[str, Any] = {}
    pairs = [("h_out", dump["h_out"], candidate["h_out"])]
    if head is not None and candidate.get("selected_logp") is not None:
        pairs.append(("selected_logp", head["selected_logp"], candidate["selected_logp"]))
    for key, ref, got in pairs:
        diff = (ref.float() - got.float().to(ref.device)).abs()
        out[key] = {
            "bitwise_equal": bool(int((_bits(ref) != _bits(got.to(ref.device))).sum()) == 0),
            "max_abs_diff": float(diff.max()) if diff.numel() else 0.0,
            "mean_abs_diff": float(diff.mean()) if diff.numel() else 0.0,
            "ref_max_abs": float(ref.float().abs().max()) if ref.numel() else 0.0,
        }
    return out


def layer_ledger(
    layout: mm.K31Layout, info: dict[str, Any], ranks: Sequence[dict[str, Any]], world: int,
    repeats: int,
) -> dict[str, Any]:  # fmt: skip
    """Per-layer gates: requested == observed layout, every rank and repeat ran, provenance."""

    obs = observed_layout(ranks)
    want = {"tp": layout.tp, "cp": layout.cp, "pp": 1, "dp": info["dp"], "ep": layout.ep,
            "ranks": world}  # fmt: skip
    complete = len(ranks) == world and all(
        sorted(x["repeat"] for x in r.get("runs", [])) == list(range(repeats)) for r in ranks
    )
    ledgers = [r.get("ckpt_ledger") or {} for r in ranks]
    dumps = {json.dumps(run["provenance"].get("layer_cell"), sort_keys=True)
             for r in ranks for run in r.get("runs", [])}  # fmt: skip
    return {
        "requested_layout": want,
        "observed_layout": obs,
        "no_silent_layout_change": obs == want,
        "complete": bool(complete),
        "checkpoint_revision_ok": {x.get("checkpoint_revision") for x in ledgers}
        == {CHECKPOINT_REVISION},
        "dump_agree": len(dumps) == 1,
        "experts_kernel": sorted({x.get("experts_kernel", "") for x in ledgers}),
    }


def markdown_table(p: dict[str, Any]) -> str:
    rows = [
        "| nodes | layout | placement | DP | stages | per-rank GiB (by stage) | mode | code |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in p["cells"]:
        rows.append(
            f"| {c['nodes']} | `{c['layout_name']}` | {c['placement']} | {c['dp']} | "
            f"{len(c['stages']) or '-'} | {', '.join(str(x) for x in c['per_rank_gib']) or '-'} "
            f"| {c['mode']} | {c['code'] or ''} |"
        )
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="")
    ap.add_argument("--checkpoint", default="", help="compare the inventory with its headers")
    ap.add_argument("--complete", action="store_true", help="the download is complete")
    args = ap.parse_args(argv)
    p = plan()
    if args.checkpoint:
        p["header_check"] = compare_with_headers(
            read_headers(args.checkpoint), complete=args.complete
        )
    text = json.dumps(p, indent=1, sort_keys=True)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    print(markdown_table(p))
    if "header_check" in p:
        hc = p["header_check"]
        print(f"header check ok={hc['ok']} checked={len(hc['checked_layers'])} "
              f"pending={len(hc['pending_layers'])} mismatched={len(hc['mismatched'])} "
              f"unexpected={len(hc['unexpected_text_tensors'])}")  # fmt: skip


if __name__ == "__main__":
    main()
