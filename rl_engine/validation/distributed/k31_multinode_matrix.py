# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 single-node to multi-node layout matrix (RFC #924 item 37).

``k31-multinode-matrix-v1``: one logical batch, one single-node reference, and every
supported parallel layout x rank placement compared with it bit for bit.

The chain is the item 31 TP chain (KDA, DSA, dense + shared-expert MLP, AttnRes,
vocab-parallel selected logp; full K3.1 widths) with three additions so every
parallel axis has work to shard:

* **PP** (item 33): the layer loop is cut by ``pipeline_map.plan_stages``. A stage
  boundary hands over the whole AttnRes state ``(hidden, block_residual)`` by NCCL
  P2P to the rank with the same (dp, cp, tp) coordinates in the next stage.
* **EP** (item 32): MoE layers add the routed latent experts to the shared-expert
  MLP: router (#958, the same weights as item 31) -> latent down -> NCCL dispatch
  to the owner of each expert -> reference experts -> return -> FP32 slot-order
  combine on the home rank (#960) -> latent up. ``mlp = BF16(shared + routed)``.
  The routed experts and latent projections are the item 32 reference stand-ins
  for items 21/22; the expert bank is shared by every MoE layer of the fixture
  (each layer routes with its own router).
* **CP** (item 34 / #976): tokens are sharded by the #976 zigzag map. Row-local
  ops run on the local rows. The KDA recurrence is relayed: the owner of zigzag
  chunk ``c`` starts from the FP32 final state of chunk ``c - 1`` (NCCL P2P), so
  every token sees the CP1 state sequence. The short convolution and the DSA
  layer run on the CP-gathered sequence; the DSA top-2048 of the local queries is
  the #976 per-shard candidates + exact merge on real NCCL ranks.
* **SP** (item 35): ``sp = tp`` cells run item 35's ``run_sp_chain`` (sequence
  parallelism on the TP group: token-sharded residual stream, rank-ordered
  all-gather at TP-region entry, all-to-all + item 31's fixed tree as the
  reduce-scatter at exit) on this matrix's meshes and placements, so SP groups and
  SP stage hand-offs can span nodes. Item 35's chain has no routed-expert term, so
  SP cells use the item 31 fixtures without routed experts; selected logp and LSE
  are compared with this matrix's single-node reference of the same fixture, and
  boundaries with item 35's TP1 chain on the reference rank.

Rank placement: a layout fixes the *logical* rank of every (pp, dp, cp, tp)
coordinate, with #977's canonical decomposition (tp fastest, then cp, dp, pp;
EP = contiguous blocks of a stage). A placement maps logical ranks to physical
ranks (GPUs on nodes): contiguous, reversed inside each node, node order
reversed, round-robin over nodes (every group spans nodes) and a seeded shuffle.
A TP group that spans nodes cannot use the CUDA-IPC fixed tree; it uses the same
tree evaluated on NCCL-gathered partials (``nccl_gather``), which item 31 checks
bit for bit against the IPC collective.

Comparison: per-boundary row fingerprints (TP chunks at the canonical TP8 grid,
CP rows in global token order), selected logp and LSE. The first drifting boundary
is localized to (layer, op, token row, canonical chunk) and to its owner:
pp/cp/tp coordinates, logical rank, physical rank and node.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from rl_engine.validation.distributed import k31_sp_matrix as spm
from rl_engine.validation.distributed import k31_tp_matrix as tpm

MULTINODE_MATRIX_SCHEMA_VERSION = "rlkernel.k31.multinode_matrix.v1"
CONTRACT = "k31-multinode-matrix-v1"

SUPPORTED_TP = (1, 2, 4, 8)
SUPPORTED_PP = (1, 2, 4, 8)
SUPPORTED_CP = (1, 2, 4, 8)
SUPPORTED_EP = (1, 2, 4, 8, 16, 32)
#: SP (item 35) is sequence parallelism on the TP group: ``sp`` is 1 or equal to ``tp``.
SUPPORTED_SP = (1, 2, 4, 8)
NUM_ROUTED_EXPERTS = 896
TOP_K = 16
PLACEMENTS = ("contiguous", "reverse_local", "node_reversed", "round_robin_nodes", "shuffled")
TP_TRANSPORTS = ("ipc", "nccl_gather")
PP_POLICIES = ("auto", "block_aligned", "even_layers")
CP_KDA_MODES = ("relay", "zero_init")  # zero_init = negative control (drops the relay)
DEFAULT_SHUFFLE_SEED = 924037

#: Fixtures: the item 31 chain fixtures (same seeds, sequences and widths) plus
#: the routed-expert term. ``routed_ffn`` is the routed expert intermediate size.
FIXTURES: dict[str, dict[str, Any]] = {
    "k31_4layer_kda_dsa_moe": {"base": "k31_4layer_kda_dsa", "routed_ffn": 3072},
    "k31_13layer_attnres_boundary_moe": {
        "base": "k31_13layer_attnres_boundary",
        "routed_ffn": 3072,
    },
    # Item 31 chain without routed experts (cross-check against item 31 bits).
    "k31_4layer_kda_dsa": {"base": "k31_4layer_kda_dsa", "routed_ffn": 0},
    "k31_13layer_attnres_boundary": {"base": "k31_13layer_attnres_boundary", "routed_ffn": 0},
    "reduced_4layer_moe": {"base": "reduced_4layer", "routed_ffn": 64},
    "reduced_13layer_moe": {"base": "reduced_13layer", "routed_ffn": 64},
    "reduced_4layer": {"base": "reduced_4layer", "routed_ffn": 0},
    # Item 38: the released checkpoint (all 93 layers, real experts, real tokens).
    "k31_full93_ckpt": {"base": "k31_full93", "routed_ffn": 3072, "checkpoint": True},
}

#: Item 37 comm-order vocabulary: #977's strict set plus the two orders the
#: composite chain needs that #977 does not name (see the contract doc).
COMM_ORDERS = {
    "tp_reduce_ipc": "fixed_tree_fp32_rank_asc",
    "tp_reduce_nccl_gather": "fixed_tree_fp32_rank_asc",
    "cp_gather": "cp_zigzag_canonical_merge",
    "cp_kda_relay": "cp_kda_state_relay_p2p",
    "ep_combine": "ep_slot_asc_fp32_home_rank",
    "pp_handoff": "pp_stage_p2p_ordered",
    "local": "local_only",
}

KERNEL_IDS = dict(tpm.KERNEL_IDS)
KERNEL_IDS.update(
    {
        "routed_experts": "rlk_k31_ref_grouped_bf16_situ_v1",
        "routed_latent": "rlk_k31_ref_latent_bf16_v1",
        "ep_combine": "rlk_k31_moe_combine_slot_asc_fp32",
        "cp_zigzag_map": "rlk_k31_cp_zigzag_index_map",
        "cp_topk_merge": "rlk_k31_cp_exact_topk_merge",
        "row_fingerprint": "rlk_k31_row_fingerprint",
        "provenance_hash": "rlk_k31_rank_slice_provenance_hash",
        "dsa": tpm.KERNEL_IDS["dsa_portable"],
    }
)


class MeshError(ValueError):
    """Fail-closed rejection of an unsupported layout, placement or fixture combination."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


# ---------------------------------------------------------------------------
# Layouts and placements
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class K31Layout:
    """One parallel layout. DP replicas fill the rest of the world."""

    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1
    sp: int = 1
    pp_policy: str = "auto"

    @property
    def name(self) -> str:
        parts = [f"tp{self.tp}", f"pp{self.pp}", f"cp{self.cp}", f"ep{self.ep}"]
        if self.sp > 1:
            parts.append(f"sp{self.sp}")
        return "_".join(parts)

    @property
    def model_ranks(self) -> int:
        return self.tp * self.pp * self.cp

    def dp(self, world: int) -> int:
        return world // self.model_ranks

    def stage_size(self, world: int) -> int:
        return world // self.pp


@dataclass(frozen=True)
class Placement:
    name: str
    logical_to_physical: tuple[int, ...]

    @property
    def physical_to_logical(self) -> tuple[int, ...]:
        inv = [0] * len(self.logical_to_physical)
        for logical, physical in enumerate(self.logical_to_physical):
            inv[physical] = logical
        return tuple(inv)

    def digest(self) -> str:
        raw = json.dumps([self.name, list(self.logical_to_physical)]).encode()
        return hashlib.sha256(raw).hexdigest()[:16]


def make_placement(
    name: str,
    world: int,
    local_world: int,
    *,
    layout: K31Layout | None = None,
    seed: int = DEFAULT_SHUFFLE_SEED,
) -> Placement:
    """Logical -> physical rank map. Fails closed on an incomplete node or an unknown name.

    With ``layout``, every TP group keeps its members but orders them by physical rank:
    ``torch.distributed.new_group`` sorts ranks, so the group rank (and with it the slot of a
    rank in the fixed tree, the gather order and the vocab shard) follows the physical rank,
    as in every framework that builds TP groups. CP order is explicit in this module, and the
    EP coordinate is the group rank (item 32's ownership map).
    """

    if name not in PLACEMENTS:
        raise MeshError("unknown_placement", f"{name!r}; use one of {PLACEMENTS}")
    if local_world < 1 or world % local_world:
        raise MeshError(
            "inhomogeneous_world", f"world {world} is not whole {local_world}-GPU nodes"
        )
    nodes = world // local_world
    if name == "contiguous":
        table = list(range(world))
    elif name == "reverse_local":
        table = [(r // local_world) * local_world + (local_world - 1 - r % local_world)
                 for r in range(world)]  # fmt: skip
    elif name == "node_reversed":
        table = [(nodes - 1 - r // local_world) * local_world + r % local_world
                 for r in range(world)]  # fmt: skip
    elif name == "round_robin_nodes":
        if nodes < 2:
            raise MeshError("placement_needs_nodes", "round_robin_nodes needs >= 2 nodes")
        table = [(r % nodes) * local_world + r // nodes for r in range(world)]
    else:
        table = list(range(world))
        random.Random(seed + world).shuffle(table)
    if sorted(table) != list(range(world)):  # pragma: no cover - construction invariant
        raise MeshError("placement_not_bijective", name)
    if layout is not None and world % layout.model_ranks == 0:
        dp = layout.dp(world)
        for pp in range(layout.pp):
            for d in range(dp):
                for c in range(layout.cp):
                    slots = [logical_rank(layout, world, tp=t, cp=c, dp=d, pp=pp)
                             for t in range(layout.tp)]  # fmt: skip
                    for slot, physical in zip(slots, sorted(table[s_] for s_ in slots)):
                        table[slot] = physical
    return Placement(name, tuple(table))


@dataclass(frozen=True)
class MeshCoords:
    logical: int
    tp: int
    cp: int
    dp: int
    pp: int
    ep: int
    ep_block: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def logical_coords(layout: K31Layout, world: int, logical: int) -> MeshCoords:
    """#977's canonical decomposition: tp fastest, then cp, dp, pp; EP = stage blocks."""

    dp = layout.dp(world)
    tp = logical % layout.tp
    rem = logical // layout.tp
    cp = rem % layout.cp
    rem //= layout.cp
    d = rem % dp
    pp = rem // dp
    local = logical % layout.stage_size(world)
    return MeshCoords(logical, tp, cp, d, pp, local % layout.ep, local // layout.ep)


def logical_rank(layout: K31Layout, world: int, *, tp: int, cp: int, dp: int, pp: int) -> int:
    return ((pp * layout.dp(world) + dp) * layout.cp + cp) * layout.tp + tp


@dataclass(frozen=True)
class MeshGroups:
    """Physical rank lists of every group of one layout x placement (same on all ranks)."""

    tp: tuple[tuple[int, ...], ...]
    cp: tuple[tuple[int, ...], ...]
    ep: tuple[tuple[int, ...], ...]

    def all_groups(self) -> list[tuple[int, ...]]:
        seen: list[tuple[int, ...]] = []
        for g in (*self.tp, *self.cp, *self.ep):
            if len(g) > 1 and g not in seen:
                seen.append(g)
        return seen


def mesh_groups(layout: K31Layout, world: int, placement: Placement) -> MeshGroups:
    phys = placement.logical_to_physical
    dp = layout.dp(world)
    tp_groups, cp_groups, ep_groups = [], [], []
    for pp in range(layout.pp):
        for d in range(dp):
            for c in range(layout.cp):
                tp_groups.append(
                    tuple(phys[logical_rank(layout, world, tp=t, cp=c, dp=d, pp=pp)]
                          for t in range(layout.tp))  # fmt: skip
                )
            for t in range(layout.tp):
                cp_groups.append(
                    tuple(phys[logical_rank(layout, world, tp=t, cp=c, dp=d, pp=pp)]
                          for c in range(layout.cp))  # fmt: skip
                )
        stage = layout.stage_size(world)
        for block in range(stage // layout.ep):
            ep_groups.append(
                tuple(phys[pp * stage + block * layout.ep + e] for e in range(layout.ep))
            )
    return MeshGroups(tuple(tp_groups), tuple(cp_groups), tuple(ep_groups))


def spans_nodes(ranks: Sequence[int], local_world: int) -> bool:
    return len({r // local_world for r in ranks}) > 1


def fixture_spec(fixture: str) -> dict[str, Any]:
    if fixture not in FIXTURES:
        raise MeshError("unknown_fixture", f"{fixture!r}; use one of {sorted(FIXTURES)}")
    spec = dict(FIXTURES[fixture])
    base = tpm.FIXTURES[spec["base"]]
    spec.update(num_layers=base["num_layers"], seqlens=tuple(base["seqlens"]))
    spec["reduced"] = bool(base.get("reduced"))
    spec["checkpoint"] = bool(spec.get("checkpoint"))
    return spec


def set_routed_ffn(ffn: int) -> list[str]:
    """Override the routed-expert FFN width of every full-geometry MoE fixture.

    For GPUs whose memory does not hold the 896-expert bank at FFN 3072 (about 59 GB
    per rank in BF16). A run with an override is its own qualification: its
    reference must come from a run with the same override (the layout agreement
    digest and the manifest carry the width).
    """

    if ffn <= 0:
        raise MeshError("bad_routed_ffn", f"routed FFN must be positive, got {ffn}")
    changed = []
    for name, spec in FIXTURES.items():
        if (
            spec["routed_ffn"]
            and not tpm.FIXTURES[spec["base"]].get("reduced")
            and not spec.get("checkpoint")  # real expert width, never overridden
        ):
            spec["routed_ffn"] = ffn
            changed.append(name)
    return changed


#: Kernel paths of the DSA layer and the routed experts. ``portable`` / ``ref`` are the
#: defaults and run anywhere. ``sm90_strict`` is the #956 gated MLA projections plus the
#: #957 indexer, ``sm90mx`` item 32's MXFP8 x MXFP4 expert kernel: both refuse every
#: device except SM90. ``emulated`` has the ``sm90_strict`` layer structure with native
#: PyTorch ops on full-head weights (sliced to the local heads), so the plumbing can be
#: dry-run off Hopper; it qualifies no kernel.
DSA_PATHS = ("portable", "sm90_strict", "emulated")
EXPERT_PATHS = ("ref", "sm90mx")
KERNEL_PROFILE: dict[str, str] = {"dsa": "portable", "experts": "ref"}
DSA_KERNEL_IDS = {
    "portable": tpm.KERNEL_IDS["dsa_portable"],
    "sm90_strict": "rlk_k31_dsa_sm90_strict(#956 gated_mla + #957 indexer; latent FP32 "
    "masked softmax; fused o_proj replicated over TP)",
    "emulated": "rlk_k31_dsa_latent_native_emulation(plumbing only)",
}


def set_kernel_profile(*, dsa: str = "portable", experts: str = "ref") -> dict[str, str]:
    """Select the DSA and routed-expert kernel paths (``--dsa`` / ``--experts``).

    A run with a non-default profile is its own qualification: its reference must come
    from a run with the same profile (the agreement digest, the manifest and the
    reference JSON carry it). The SM90-only paths need full-geometry fixtures.
    """

    if dsa not in DSA_PATHS:
        raise MeshError("unknown_dsa_path", f"{dsa!r}; use one of {DSA_PATHS}")
    if experts not in EXPERT_PATHS:
        raise MeshError("unknown_expert_path", f"{experts!r}; use one of {EXPERT_PATHS}")
    KERNEL_PROFILE.update(dsa=dsa, experts=experts)
    KERNEL_IDS["dsa"] = DSA_KERNEL_IDS[dsa]
    from rl_engine.models.kimi_k31.moe_ep import EXPERT_BACKENDS

    KERNEL_IDS["routed_experts"] = EXPERT_BACKENDS[experts].kernel_id
    return dict(KERNEL_PROFILE)


def require_profile_device(capability: Sequence[int]) -> None:
    """Fail closed before any cell when an SM90-only path is selected off SM90."""

    sm90 = [k for k, v in KERNEL_PROFILE.items() if v in ("sm90_strict", "sm90mx")]
    if sm90 and tuple(capability) != (9, 0):
        raise MeshError(
            "sm90_required",
            f"{', '.join(f'--{k} {KERNEL_PROFILE[k]}' for k in sm90)} needs an SM90 GPU "
            f"(cc 9.0), not cc {tuple(capability)}",
        )


def resolve_stage_map(layout: K31Layout, num_layers: int) -> Any:
    """Stage map of the layout: NeMo block-aligned when it exists, else even layers."""

    from rl_engine.models.kimi_k31.pipeline_map import StageMapError, plan_stages

    policy = layout.pp_policy
    if policy not in PP_POLICIES:
        raise MeshError("unknown_pp_policy", f"{policy!r}; use one of {PP_POLICIES}")
    if layout.pp > num_layers:
        raise MeshError("pp_exceeds_layers", f"pp={layout.pp} > {num_layers} layers")
    if policy in ("auto", "block_aligned"):
        try:
            return plan_stages(num_layers, layout.pp, policy="block_aligned")
        except StageMapError as exc:
            if policy == "block_aligned":
                raise MeshError("pp_block_aligned_refused", str(exc)) from exc
    return plan_stages(num_layers, layout.pp, policy="even_layers")


def validate_layout(
    layout: K31Layout,
    fixture: str,
    world: int,
    local_world: int,
    placement: Placement,
    *,
    tp_transport: str = "auto",
) -> dict[str, Any]:
    """Fail closed unless the layout x placement x fixture cell is qualified; describe it."""

    spec = fixture_spec(fixture)
    for axis, value, allowed in (
        ("tp", layout.tp, SUPPORTED_TP),
        ("pp", layout.pp, SUPPORTED_PP),
        ("cp", layout.cp, SUPPORTED_CP),
        ("ep", layout.ep, SUPPORTED_EP),
    ):
        if value not in allowed:
            raise MeshError(f"{axis}_unsupported", f"{axis}={value} not in {allowed}")
    if layout.sp not in SUPPORTED_SP:
        raise MeshError("sp_unsupported", f"sp={layout.sp} not in {SUPPORTED_SP}")
    if layout.sp > 1:
        if layout.sp != layout.tp:
            raise MeshError("sp_must_equal_tp", "item 35 runs SP on the TP group (sp = tp)")
        if layout.cp > 1:
            raise MeshError(
                "sp_with_cp_not_qualified",
                "item 35 fails SP x CP closed: #976 provides CP kernels, not an SP x CP chain",
            )
        if layout.ep > 1 or spec["routed_ffn"]:
            raise MeshError(
                "sp_with_routed_experts_not_composed",
                "item 35's SP chain has no routed-expert term; its EP family runs #984's "
                "latent MoE layer on the SP group and is qualified by item 35 alone",
            )
    if len(placement.logical_to_physical) != world:
        raise MeshError("placement_world_mismatch", f"placement for {world} ranks")
    if world % layout.model_ranks:
        raise MeshError(
            "world_not_divisible", f"world {world} not divisible by tp*pp*cp={layout.model_ranks}"
        )
    stage = layout.stage_size(world)
    if stage % layout.ep:
        raise MeshError(
            "ep_spans_pp_stages",
            f"ep={layout.ep} does not divide the {stage} ranks of a pipeline stage",
        )
    if layout.ep > 1 and not spec["routed_ffn"]:
        raise MeshError("ep_without_routed_experts", f"fixture {fixture} has no routed experts")
    geometry = tpm.K31TPGeometry.reduced() if spec["reduced"] else tpm.K31TPGeometry()
    geometry.validate_tp(layout.tp)
    tokens = sum(spec["seqlens"])
    for length in spec["seqlens"]:
        if length % (2 * layout.cp):
            raise MeshError(
                "cp_padding_unsupported",
                f"sequence of {length} tokens is not 2*cp={2 * layout.cp} whole zigzag chunks",
            )
    if (tokens // layout.cp) % layout.tp:
        raise MeshError("ep_token_split", "local rows do not split evenly over TP for EP dispatch")
    stage_map = resolve_stage_map(layout, spec["num_layers"])
    groups = mesh_groups(layout, world, placement)
    tp_inter = any(spans_nodes(g, local_world) for g in groups.tp)
    sp_info: dict[str, Any] = {}
    if layout.sp > 1:
        try:
            # No local_world: item 35's reduce-scatter (all-to-all + fixed tree) and
            # all-gather are NCCL collectives, so an SP group may span nodes here.
            sp_info = spm.validate_sp_layout(
                geometry, tokens=tokens, num_layers=spec["num_layers"], tp=layout.tp,
                sp=True, pp=layout.pp,
            )  # fmt: skip
        except spm.SPLayoutError as exc:
            raise MeshError(f"sp_{exc.code}", str(exc)) from exc
        if tp_transport not in ("auto", "sp_all_to_all_tree"):
            raise MeshError("sp_transport", "SP reduces with item 35's all-to-all + fixed tree")
        tp_transport = "sp_all_to_all_tree"
    elif tp_transport == "auto":
        tp_transport = "nccl_gather" if tp_inter else "ipc"
    if tp_transport not in TP_TRANSPORTS and layout.sp == 1:
        raise MeshError("unknown_tp_transport", f"{tp_transport!r}")
    if tp_transport == "ipc" and tp_inter:
        raise MeshError(
            "tp_ipc_tree_spans_nodes",
            "the CUDA-IPC fixed tree needs every TP rank on one node; use nccl_gather",
        )
    phys = placement.logical_to_physical
    pp_inter = any(
        (phys[r] // local_world)
        != (phys[r + stage] // local_world)
        for r in range(world - stage)
    )  # fmt: skip
    return {
        "layout": layout.name,
        "placement": placement.name,
        "placement_digest": placement.digest(),
        "world": world,
        "nodes": world // local_world,
        "dp": layout.dp(world),
        "stage_policy": stage_map.policy,
        "stages": [[s.lo, s.hi] for s in stage_map.stages],
        "tp_transport": tp_transport if layout.tp > 1 else "none",
        "inter_node": {
            "tp": tp_inter,
            "cp": any(spans_nodes(g, local_world) for g in groups.cp),
            "ep": any(spans_nodes(g, local_world) for g in groups.ep),
            "pp": pp_inter,
        },
        "routed_ffn": spec["routed_ffn"],
        "sp_rows_per_rank": sp_info.get("sp_rows_per_rank"),
    }


def layout_agreement_digest(layout: K31Layout, placement: Placement, fixture: str) -> int:
    """64-bit digest every rank must agree on before any data moves."""

    routed = fixture_spec(fixture)["routed_ffn"]
    raw = json.dumps(
        [asdict(layout), placement.digest(), fixture, routed, CONTRACT, KERNEL_PROFILE],
        sort_keys=True,
    ).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little", signed=True)


# ---------------------------------------------------------------------------
# Per-rank execution context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FaultSpec:
    """Negative control: flip one bit of one rank's row-parallel weight shard."""

    layer: int
    weight: str
    logical_rank: int


@dataclass(frozen=True)
class CellCase:
    name: str = "strict"
    reduce: str = "fixed_tree"  # | "nccl" (negative control)
    cp_kda: str = "relay"
    fault: FaultSpec | None = None
    pp_wire_flip: bool = False  # flip one bit of the hidden received by stage 1
    #: ``item35`` runs item 35's SP chain (always for ``sp > 1``; at TP1 it is the
    #: boundary reference of the SP cells).
    chain: str = "item37"
    sp_case: str = "strict"  # an item 35 SP case (``spm.ALL_SP_CASES``)

    @property
    def strict(self) -> bool:
        return (
            self.reduce == "fixed_tree"
            and self.cp_kda == "relay"
            and self.fault is None
            and not self.pp_wire_flip
            and self.sp_case == "strict"
        )


STRICT = CellCase()


class LayoutTPContext(tpm.TPContext):
    """Item 31 TP context with the fixed tree over NCCL-gathered partials for inter-node TP."""

    tree_transport: str = "ipc"

    def all_reduce(self, partial: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and self.case.reduce == "fixed_tree":
            if self.tree_transport == "nccl_gather":
                gathered = self.all_gather_rank_ordered(partial.contiguous())
                return tpm.software_fixed_tree(list(gathered.unbind(0)))
        return super().all_reduce(partial)


@dataclass
class RankMesh:
    """Everything one rank needs for one cell."""

    layout: K31Layout
    world: int
    local_world: int
    physical: int
    placement: Placement
    coords: MeshCoords
    tp: LayoutTPContext
    cp_group: Any
    cp_ranks: tuple[int, ...]
    ep_group: Any
    ep_ranks: tuple[int, ...]
    stage_map: Any
    case: CellCase = STRICT

    @property
    def stage(self) -> Any:
        return self.stage_map.stages[self.coords.pp]

    def peer(self, *, pp: int) -> int:
        c = self.coords
        logical = logical_rank(self.layout, self.world, tp=c.tp, cp=c.cp, dp=c.dp, pp=pp)
        return self.placement.logical_to_physical[logical]

    def node_of_logical(self, logical: int) -> int:
        return self.placement.logical_to_physical[logical] // self.local_world


# ---------------------------------------------------------------------------
# CP token map
# ---------------------------------------------------------------------------


def cp_rank_token_ids(cu: Sequence[int], cp: int, rank: int) -> list[int]:
    """Global token ids of CP ``rank`` in local row order (#976 zigzag, no padding)."""

    ids: list[int] = []
    for start, end in zip(cu, cu[1:]):
        width = (end - start) // (2 * cp)
        for chunk in (rank, 2 * cp - 1 - rank):
            ids.extend(range(start + chunk * width, start + (chunk + 1) * width))
    return ids


def zigzag_owner(chunk: int, cp: int) -> int:
    return chunk if chunk < cp else 2 * cp - 1 - chunk


def relay_schedule(cp: int) -> list[tuple[int, int, int | None]]:
    """``(chunk, owner, previous owner)``: the KDA state relay order for one CP group."""

    out: list[tuple[int, int, int | None]] = []
    for c in range(2 * cp):
        prev = zigzag_owner(c - 1, cp) if c else None
        out.append((c, zigzag_owner(c, cp), prev))
    return out


def token_owner(cu: Sequence[int], cp: int, token: int) -> int:
    """CP rank that owns ``token`` under the zigzag map."""

    for start, end in zip(cu, cu[1:]):
        if start <= token < end:
            width = (end - start) // (2 * cp)
            return zigzag_owner((token - start) // width, cp)
    raise MeshError("token_out_of_range", f"token {token}")


@dataclass
class CPState:
    """Per-rank CP view of the batch."""

    size: int
    rank: int
    group: Any
    ranks: tuple[int, ...]
    cu: list[int]
    local_ids: torch.Tensor  # int64 [n_local] global token id of each local row
    all_ids: list[list[int]]  # every CP rank's ids (rank order)

    @property
    def n_local(self) -> int:
        return int(self.local_ids.numel())

    def gather_rows(self, x_local: torch.Tensor) -> torch.Tensor:
        """Local rows of every CP rank -> the full sequence in global token order."""

        if self.size == 1:
            return x_local
        parts = self.all_gather(x_local)
        out = x_local.new_empty((self.cu[-1], *x_local.shape[1:]))
        for r, part in enumerate(parts):
            idx = torch.tensor(self.all_ids[r], dtype=torch.long, device=x_local.device)
            out.index_copy_(0, idx, part)
        return out

    def all_gather(self, t: torch.Tensor) -> list[torch.Tensor]:
        """Every CP rank's tensor, indexed by CP coordinate (not by group rank)."""

        import torch.distributed as dist

        parts = [torch.empty_like(t) for _ in range(self.size)]
        dist.all_gather(parts, t.contiguous(), group=self.group)
        by_group_rank = sorted(self.ranks)
        return [parts[by_group_rank.index(self.ranks[c])] for c in range(self.size)]

    def gather_cols(self, fps: torch.Tensor) -> torch.Tensor:
        """``[..., n_local]`` fingerprints -> ``[..., T]`` in global token order."""

        if self.size == 1:
            return fps
        return self.gather_rows(fps.movedim(-1, 0).contiguous()).movedim(0, -1).contiguous()


def build_cp_state(cu: list[int], size: int, rank: int, group: Any, ranks, device) -> CPState:
    from rl_engine.distributed.k31_cp_dsa import cp_zigzag_index_map

    all_ids = [cp_rank_token_ids(cu, size, r) for r in range(size)]
    local = torch.tensor(all_ids[rank], dtype=torch.int64, device=device)
    if size > 1:
        # The #976 map (CUDA kernel when available) must agree with the zigzag used here.
        smap = cp_zigzag_index_map(torch.tensor(cu, dtype=torch.int64, device=device), size, rank)
        if not torch.equal(smap.global_token_ids.to(local.device, torch.int64), local):
            raise MeshError("cp_map_mismatch", "#976 zigzag map differs from the relay order")
    return CPState(size, rank, group, tuple(ranks), list(cu), local, all_ids)


# ---------------------------------------------------------------------------
# Boundary recording in canonical coordinates
# ---------------------------------------------------------------------------


def _fps(x: torch.Tensor) -> torch.Tensor:
    return tpm._row_fingerprints(x)


@dataclass
class LayoutRecorder:
    """Item 31 boundary records, gathered over TP (canonical chunks) and CP (token order)."""

    tp: LayoutTPContext
    cp: CPState
    records: list[tpm.BoundaryRecord] = field(default_factory=list)
    enabled: bool = True

    def full(self, layer: int, op: str, x_full: torch.Tensor) -> None:
        """Rows of the whole sequence, identical on every CP rank."""

        if self.enabled:
            rows = x_full.reshape(x_full.shape[0], -1)
            self.records.append(tpm.BoundaryRecord(layer, op, "replicated", _fps(rows).cpu()))

    def replicated(self, layer: int, op: str, x_local: torch.Tensor) -> None:
        if self.enabled:
            rows = x_local.reshape(x_local.shape[0], -1)
            fps = self.cp.gather_cols(_fps(rows))
            self.records.append(tpm.BoundaryRecord(layer, op, "replicated", fps.cpu()))

    def _tp_chunks(self, op: str, rows: torch.Tensor) -> torch.Tensor:
        local_chunks = tpm.CANONICAL_TP // self.tp.tp_size
        if rows.shape[1] % local_chunks:
            raise MeshError("unchunkable", f"{op}: local width {rows.shape[1]}")
        width = rows.shape[1] // local_chunks
        chunks = rows.reshape(rows.shape[0], local_chunks, width).transpose(0, 1)
        fps = torch.stack([_fps(chunks[c]) for c in range(local_chunks)])
        return self.tp.all_gather_rank_ordered(fps).reshape(tpm.CANONICAL_TP, -1)

    def sharded(self, layer: int, op: str, x_local: torch.Tensor) -> None:
        """TP-sharded last dim over local token rows -> ``[8, T]``."""

        if self.enabled:
            fps = self._tp_chunks(op, x_local.reshape(x_local.shape[0], -1))
            self.records.append(
                tpm.BoundaryRecord(layer, op, "sharded", self.cp.gather_cols(fps).cpu())
            )

    def sharded_full(self, layer: int, op: str, x_full: torch.Tensor) -> None:
        """TP-sharded tensor over the whole sequence (no CP gather)."""

        if self.enabled:
            fps = self._tp_chunks(op, x_full.reshape(x_full.shape[0], -1))
            self.records.append(tpm.BoundaryRecord(layer, op, "sharded", fps.cpu()))

    def weight(self, layer: int, op: str, w_local: torch.Tensor) -> None:
        """A TP-sharded weight (rows are output features, not tokens)."""

        if self.enabled:
            fps = self._tp_chunks(op, w_local)
            self.records.append(tpm.BoundaryRecord(layer, op, "sharded", fps.cpu()))


# ---------------------------------------------------------------------------
# Routed experts (item 32 dispatch, combine and reference experts)
# ---------------------------------------------------------------------------


class ExpertBankCache:
    """One rank's routed expert bank, built once and sliced per EP size (views).

    ``sm90mx`` slices are cached, and each owns an ``Sm90FusedMoeMlp(preexpand=False)``:
    the backend caches prepared weights by data pointer, and the first slice of every EP
    size aliases the full bank, so a backend shared between slices rebuilds (and holds two
    copies of) its about 30 GB weight expansion at every switch. Item 32 hit that on H100
    and fixed it the same way in its own branch (#984).
    """

    def __init__(self) -> None:
        self._full: dict[tuple[int, int, int, str, str], Any] = {}
        self._slices: dict[tuple[int, int], Any] = {}

    def experts(self, *, latent: int, ffn: int, seed: int, lo: int, hi: int, device: Any) -> Any:
        from rl_engine.models.kimi_k31.moe_ep import EXPERT_BACKENDS

        path = KERNEL_PROFILE["experts"]
        key = (latent, ffn, seed, str(device), path)
        full = self._full.get(key)
        if full is None:
            self._full.clear()  # one bank per rank: a new width or path replaces the old one
            self._slices.clear()
            full = EXPERT_BACKENDS[path](
                range(NUM_ROUTED_EXPERTS),
                latent=latent,
                ffn=ffn,
                seed=seed,
                device=device,
                backward=False,
            )
            self._full[key] = full
        if path == "ref":
            return full.subset(lo, hi)
        sub = self._slices.get((lo, hi))
        if sub is None:
            from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp

            sub = full.subset(lo, hi)
            sub.backend = Sm90FusedMoeMlp(preexpand=False)
            self._slices[(lo, hi)] = sub
        return sub


EXPERT_BANK = ExpertBankCache()


def routed_seed(base_seed: int) -> int:
    return tpm._name_seed(base_seed, "block_sparse_moe.routed_experts") & 0x7FFFFFFF


def latent_width(geometry: tpm.K31TPGeometry) -> int:
    return geometry.hidden // 2  # K3.1: routed_expert_hidden_size 3584 = hidden / 2


# ---------------------------------------------------------------------------
# Layers (item 31 arithmetic; CP / EP / PP-aware)
# ---------------------------------------------------------------------------


@dataclass
class ChainCtx:
    mesh: RankMesh
    cp: CPState
    geometry: tpm.K31TPGeometry
    bank: tpm.WeightBank
    rec: LayoutRecorder
    routed_ffn: int
    base_seed: int
    provenance: dict[str, Any] = field(default_factory=dict)
    #: Item 38: weights come from the released checkpoint (real K3.1 structure).
    ckpt: Any = None

    @property
    def tp(self) -> LayoutTPContext:
        return self.mesh.tp


def _row_parallel(c: ChainCtx, x_local, name: str, out_rows: int, k_full: int, layer: int):
    weight = c.bank.cols(name, out_rows, k_full, c.tp)
    fault = c.mesh.case.fault
    if (
        fault is not None
        and fault.layer == layer
        and name.endswith(fault.weight)
        and fault.logical_rank == c.mesh.coords.logical
    ):
        weight = weight.clone()  # a checkpoint bank caches its slices: never flip in place
        tpm._flip_one_bit_(weight)
    c.rec.weight(layer, f"{name}.weight_t", weight)
    partial = tpm.canonical_row_parallel_gemm(x_local, weight, lambda a, b: tpm._gemm(a, b, c.tp))
    return c.tp.all_reduce(partial)


def _kda_layer(c: ChainCtx, x, layer: int) -> torch.Tensor:
    from rl_engine.contracts.operators.kda import KDAContract
    from rl_engine.ops.linear_attn.kda import kda_recurrent

    g, tp, bank, rec, cp = c.geometry, c.tp, c.bank, c.rec, c.cp
    p = f"layers.{layer}.self_attn"
    hd, width = g.kda_head_dim, g.kda_width
    heads_local = g.num_heads // tp.tp_size
    head_start, _ = tp.shard(g.num_heads)
    n = x.shape[0]

    def proj(name, scale=0.02):
        return tpm._gemm(x, bank.rows(f"{p}.{name}", width, g.hidden, tp, unit=hd, scale=scale), tp)

    q, k, v = proj("q_proj"), proj("k_proj"), proj("v_proj")
    conv = {n_: bank.rows(f"{p}.{n_}_conv1d", width, 4, tp, unit=hd, scale=0.5).float()
            for n_ in "qkv"}  # fmt: skip
    local_idx = cp.local_ids.to(x.device)

    def conv_local(t, w):
        # The causal conv reads three earlier tokens of the same sequence: run it on the
        # CP-gathered sequence (elementwise FP32, identical per row) and keep the local rows.
        full = tpm._short_conv_silu(cp.gather_rows(t), w, cp.cu)
        return full.index_select(0, local_idx) if cp.size > 1 else full

    q, k, v = conv_local(q, conv["q"]), conv_local(k, conv["k"]), conv_local(v, conv["v"])
    rec.sharded(layer, "kda.q_conv", q)
    rec.sharded(layer, "kda.k_conv", k)
    rec.sharded(layer, "kda.v_conv", v)
    f_a = tpm._gemm(x, bank.full(f"{p}.f_a_proj", g.kda_gate_rank, g.hidden), tp)
    gate_raw = tpm._gemm(f_a, bank.rows(f"{p}.f_b_proj", width, g.kda_gate_rank, tp, unit=hd), tp)
    beta = tpm._gemm(x, bank.rows(f"{p}.b_proj", g.num_heads, g.hidden, tp), tp)
    a_log = bank.vector(f"{p}.A_log", g.num_heads, offset=0.0, scale=0.5)
    a_log = a_log[head_start : head_start + heads_local].contiguous()
    dt_bias = bank.vector(f"{p}.dt_bias", width, offset=0.0, scale=0.5)
    dt_bias = dt_bias[head_start * hd : (head_start + heads_local) * hd].contiguous()
    contract = KDAContract(
        num_heads=heads_local,
        num_v_heads=heads_local,
        head_k_dim=hd,
        head_v_dim=hd,
        gate_mode="lower_bound_sigmoid",
        lower_bound=g.kda_lower_bound,
    )
    args = (
        q.view(n, heads_local, hd),
        k.view(n, heads_local, hd),
        v.view(n, heads_local, hd),
        gate_raw.view(n, heads_local, hd),
        beta.view(n, heads_local),
    )
    with torch.no_grad():
        if cp.size == 1:
            cu_dev = torch.tensor(cp.cu, dtype=torch.int32, device=x.device)
            o = kda_recurrent(*args, a_log, dt_bias, cu_dev, contract=contract, impl="cuda")
        else:
            o = _kda_relay(c, args, a_log, dt_bias, contract, layer)
    rec.sharded(layer, "kda.recurrence", o.reshape(n, -1))
    if c.ckpt is not None:
        # Released checkpoint: full-rank output gate (``use_full_rank_gate``).
        gate = proj("g_proj")
    else:
        g_a = tpm._gemm(x, bank.full(f"{p}.g_a_proj", g.kda_gate_rank, g.hidden), tp)
        gate = tpm._gemm(g_a, bank.rows(f"{p}.g_b_proj", width, g.kda_gate_rank, tp, unit=hd), tp)
    o_norm = tpm._rmsnorm(
        o.reshape(-1, hd).contiguous(),
        bank.vector(f"{p}.o_norm", hd, offset=1.0, scale=0.1),
        g.rms_eps,
    )
    o = (o_norm.float().view(n, -1) * torch.sigmoid(gate.float())).to(torch.bfloat16)
    rec.sharded(layer, "kda.gated_out", o)
    return _row_parallel(c, o, f"{p}.o_proj", g.hidden, width, layer)


def _chunk_rows(cp: CPState, chunk: int) -> tuple[list[int], list[int]]:
    """Local row indices of zigzag ``chunk`` (all sequences) and the packed cu_seqlens."""

    rows: list[int] = []
    cu = [0]
    offset = 0
    for start, end in zip(cp.cu, cp.cu[1:]):
        width = (end - start) // (2 * cp.size)
        first = chunk == cp.rank
        rows.extend(
            range(offset + (0 if first else width), offset + (width if first else 2 * width))
        )
        cu.append(cu[-1] + width)
        offset += 2 * width
    return rows, cu


def _kda_relay(c: ChainCtx, args, a_log, dt_bias, contract, layer: int) -> torch.Tensor:
    """KDA over zigzag chunks in sequence order; the FP32 state crosses ranks by P2P."""

    import torch.distributed as dist

    from rl_engine.ops.linear_attn.kda import kda_recurrent

    cp = c.cp
    q = args[0]
    out = torch.empty(q.shape[0], contract.num_v_heads, contract.head_v_dim,
                      dtype=q.dtype, device=q.device)  # fmt: skip
    state: torch.Tensor | None = None
    nseq = len(cp.cu) - 1
    state_shape = (nseq, contract.num_v_heads, contract.head_v_dim, contract.head_k_dim)
    relay_log = []
    for chunk, owner, prev in relay_schedule(cp.size):
        if prev is not None and prev != owner:
            if cp.rank == prev:
                assert state is not None
                dist.send(state.contiguous(), dst=cp.ranks[owner])
                relay_log.append({"chunk": chunk, "sent_to_cp": owner})
                state = None
            elif cp.rank == owner:
                state = torch.empty(state_shape, dtype=torch.float32, device=q.device)
                dist.recv(state, src=cp.ranks[prev])
                relay_log.append({"chunk": chunk, "recv_from_cp": prev})
        if cp.rank != owner:
            continue
        rows, cu = _chunk_rows(cp, chunk)
        idx = torch.tensor(rows, dtype=torch.long, device=q.device)
        init = state
        if c.mesh.case.cp_kda == "zero_init" and chunk:
            init = None  # negative control: every chunk restarts from zero
        qc, kc, vc, gc, bc = (t.index_select(0, idx).contiguous() for t in args)
        o, state = kda_recurrent(
            qc,
            kc,
            vc,
            gc,
            bc,
            a_log,
            dt_bias,
            torch.tensor(cu, dtype=torch.int32, device=q.device),
            contract=contract,
            impl="cuda",
            initial_state=init,
            output_final_state=True,
        )
        out.index_copy_(0, idx, o)
    c.provenance.setdefault("cp_kda_relay", {})[str(layer)] = relay_log
    return out


def _dsa_layer(c: ChainCtx, x_local, layer: int) -> torch.Tensor:
    """Item 31 portable DSA on the CP-gathered sequence; #976 top-2048 merge for CP > 1."""

    real = c.ckpt is not None
    if real:
        from rl_engine.validation.distributed import k31_full_model as fm

        if fm.CONFIG.sm90_dsa:
            return _dsa_layer_sm90(c, x_local, layer)
    g, tp, bank, rec, cp = c.geometry, c.tp, c.bank, c.rec, c.cp
    x = cp.gather_rows(x_local)
    cu = cp.cu
    p = f"layers.{layer}.self_attn"
    t = x.shape[0]
    heads_local = g.num_heads // tp.tp_size
    qk_dim = g.qk_nope_head_dim + g.qk_rope_head_dim
    dev = x.device
    # Released checkpoint: KimiRMSNorm default eps on the MLA latents (item 27).
    lat_eps = fm.SMALL_NORM_EPS if real else g.rms_eps

    q_a = tpm._gemm(x, bank.full(f"{p}.q_a_proj", g.q_lora_rank, g.hidden), tp)
    q_a = tpm._rmsnorm(
        q_a, bank.vector(f"{p}.q_a_norm", g.q_lora_rank, offset=1.0, scale=0.1), lat_eps
    )
    q = tpm._gemm(
        q_a, bank.rows(f"{p}.q_b_proj", g.num_heads * qk_dim, g.q_lora_rank, tp, unit=qk_dim), tp
    )
    kv_a = tpm._gemm(
        x, bank.full(f"{p}.kv_a_proj", g.kv_lora_rank + g.qk_rope_head_dim, g.hidden), tp
    )
    c_kv = tpm._rmsnorm(
        kv_a[:, : g.kv_lora_rank].contiguous(),
        bank.vector(f"{p}.kv_a_norm", g.kv_lora_rank, offset=1.0, scale=0.1),
        lat_eps,
    )
    kv_unit = g.qk_nope_head_dim + g.v_head_dim
    kv = tpm._gemm(
        c_kv,
        bank.rows(f"{p}.kv_b_proj", g.num_heads * kv_unit, g.kv_lora_rank, tp, unit=kv_unit),
        tp,
    )
    rec.full(layer, "dsa.q_a+kv_a", torch.cat((q_a, kv_a), dim=1))
    rec.sharded_full(layer, "dsa.q_b", q)
    rec.sharded_full(layer, "dsa.kv_b", kv)

    q = q.view(t, heads_local, qk_dim).float()
    if real:
        # mla_use_nope: the extra Q/K channels are carried un-rotated.
        k_rope = kv_a[:, g.kv_lora_rank :].float()
    else:
        positions = torch.cat([torch.arange(e - s, device=dev) for s, e in zip(cu, cu[1:])])
        cos, sin = tpm._rope_tables(positions, g.qk_rope_head_dim, g.rope_theta)
        q_rope = tpm._rotate_half(q[..., g.qk_nope_head_dim :], cos[:, None], sin[:, None])
        q = torch.cat((q[..., : g.qk_nope_head_dim], q_rope), dim=-1)
        k_rope = tpm._rotate_half(kv_a[:, g.kv_lora_rank :].float(), cos, sin)
    kv = kv.view(t, heads_local, kv_unit).float()

    ih, idim = g.index_heads, g.index_head_dim
    iq = tpm._gemm(q_a, bank.full(f"{p}.indexer.wq_b", ih * idim, g.q_lora_rank), tp)
    ik = tpm._gemm(x, bank.full(f"{p}.indexer.wk", idim, g.hidden), tp).float()
    ik = F.layer_norm(
        ik,
        (idim,),
        bank.vector(f"{p}.indexer.k_norm", idim, offset=1.0, scale=0.1),
        bank.vector(f"{p}.indexer.k_norm_bias", idim, offset=0.0, scale=0.1),
        eps=fm.INDEXER_LN_EPS if real else 1e-5,
    )
    iw = tpm._gemm(x, bank.full(f"{p}.indexer.weights_proj", ih, g.hidden), tp).float()
    iw = iw * (ih**-0.5 * idim**-0.5)
    if real:
        # Item 27: FP8 payload with power-of-two scales, BF16 keys before quantization.
        q8, w_eff = fm.indexer_quantize_q(iq.view(t, ih, idim), iw)
        k8, k_scale = fm.indexer_quantize_k(ik.to(torch.bfloat16))
        scores = fm.indexer_scores(q8, w_eff, k8, k_scale)
    else:
        iq = iq.float().view(t, ih, idim)
        scores = torch.zeros(t, t, dtype=torch.float32, device=dev)
        for h in range(ih):
            scores = scores + torch.relu(iq[:, h] @ ik.t()) * iw[:, h : h + 1]
    rec.full(layer, "dsa.indexer_scores", scores)
    mask = _dsa_select_mask(c, scores, layer)

    scale = qk_dim**-0.5
    outs = []
    for h in range(heads_local):
        k_h = torch.cat((kv[:, h, : g.qk_nope_head_dim], k_rope), dim=-1)
        logits = (q[:, h] @ k_h.t()) * scale
        logits = logits.masked_fill(~mask, float("-inf"))
        prob = torch.softmax(logits, dim=-1)
        outs.append(prob @ kv[:, h, g.qk_nope_head_dim :])
    o = torch.stack(outs, dim=1)
    if real:  # item 27: the sparse attention output is BF16 before the gate
        o = o.to(torch.bfloat16).float()
    gate = tpm._gemm(
        x, bank.rows(f"{p}.g_proj", g.attn_out_width, g.hidden, tp, unit=g.v_head_dim), tp
    )
    o = (o.reshape(t, -1) * torch.sigmoid(gate.float())).to(torch.bfloat16)
    if cp.size > 1:
        o = o.index_select(0, cp.local_ids.to(dev)).contiguous()
    rec.sharded(layer, "dsa.sparse_attn_gated", o)
    return _row_parallel(c, o, f"{p}.o_proj", g.hidden, g.attn_out_width, layer)


def _dsa_layer_latent(c: ChainCtx, x_local, layer: int) -> torch.Tensor:
    """DSA with the strict SM90 kernels (``--dsa sm90_strict``) or their plumbing emulation.

    * Q / KV: #956 ``gated_mla_qkv_proj`` with a heads-local contract on the CP-gathered
      sequence (item 31 probe P1: bitwise against the TP1 heads slice). NoPE, as the
      strict contract requires (``mla_use_nope``).
    * Indexer: #957 ``dsa_indexer_project`` / ``dsa_indexer_scores_prefill``, replicated
      (its contract pins all 32 index heads). Top-2048 and the #976 CP merge as in the
      portable layer.
    * Sparse attention: per-head FP32 masked softmax in the absorbed latent space.
    * Output: #956 ``gated_mla_output_gate_proj`` fuses ``o_proj``; its partials are not
      split consistent over TP (item 31 probe P2), so the latent output is gathered over
      TP (rank order = head order) and every rank runs the fused op on all heads. The
      layer has no TP reduction; its output is replicated.
    """

    from rl_engine.contracts.operators.gated_mla import GatedMLAProjectionContract

    g, tp, bank, rec, cp = c.geometry, c.tp, c.bank, c.rec, c.cp
    if g.hidden != 7168:
        raise MeshError("sm90_dsa_full_geometry_only", "the strict DSA contracts pin K3.1 widths")
    strict = KERNEL_PROFILE["dsa"] == "sm90_strict"
    x = cp.gather_rows(x_local)
    cu = cp.cu
    t, dev = x.shape[0], x.device
    p = f"layers.{layer}.self_attn"
    heads = g.num_heads
    head_start, heads_local = tp.shard(heads)
    qk = g.qk_nope_head_dim + g.qk_rope_head_dim
    kv_unit = g.qk_nope_head_dim + g.v_head_dim

    def norm(name: str, size: int) -> torch.Tensor:
        return bank.full(name, 1, size, scale=0.1).reshape(-1) + 1

    q_a = bank.full(f"{p}.q_a_proj", g.q_lora_rank, g.hidden)
    kv_a = bank.full(f"{p}.kv_a_proj", g.kv_lora_rank + g.qk_rope_head_dim, g.hidden)
    q_norm, kv_norm = norm(f"{p}.q_a_norm", g.q_lora_rank), norm(f"{p}.kv_a_norm", g.kv_lora_rank)
    with torch.no_grad():
        if strict:
            from rl_engine.ops.attention.gated_mla import gated_mla_qkv_proj

            q_b = bank.rows(f"{p}.q_b_proj", heads * qk, g.q_lora_rank, tp, unit=qk)
            kv_b = bank.rows(f"{p}.kv_b_proj", heads * kv_unit, g.kv_lora_rank, tp, unit=kv_unit)
            q_lora, q_abs, kv_c = gated_mla_qkv_proj(
                x, q_a, q_norm, q_b, kv_a, kv_norm, kv_b,
                contract=GatedMLAProjectionContract(num_attention_heads=heads_local),
            )  # fmt: skip
        else:
            from rl_engine.reference.attention.gated_mla import gated_mla_qkv_proj_native

            q_lora, q_abs, kv_c = gated_mla_qkv_proj_native(
                x, q_a, q_norm, bank.full(f"{p}.q_b_proj", heads * qk, g.q_lora_rank),
                kv_a, kv_norm, bank.full(f"{p}.kv_b_proj", heads * kv_unit, g.kv_lora_rank),
                contract=GatedMLAProjectionContract(num_attention_heads=heads),
            )  # fmt: skip
            q_abs = q_abs[:, head_start : head_start + heads_local].contiguous()
    rec.full(layer, "dsa.q_lora+kv_compressed", torch.cat((q_lora, kv_c), dim=1))
    rec.sharded_full(layer, "dsa.q_absorbed", q_abs)

    pi = f"{p}.indexer"
    ih, idim = g.index_heads, g.index_head_dim
    iargs = (
        q_lora,
        x,
        bank.full(f"{pi}.wq_b", ih * idim, g.q_lora_rank),
        bank.full(f"{pi}.wk", idim, g.hidden),
        norm(f"{pi}.k_norm", idim),
        bank.full(f"{pi}.k_norm_bias", 1, idim, scale=0.1).reshape(-1),
        bank.full(f"{pi}.weights_proj", ih, g.hidden),
    )
    if strict:
        from rl_engine.ops.attention.dsa_indexer import (
            dsa_indexer_project,
            dsa_indexer_scores_prefill,
            dsa_indexer_weights_bf16,
        )

        iq, ik, gate = dsa_indexer_project(*iargs)
        scores = dsa_indexer_scores_prefill(
            iq, ik, dsa_indexer_weights_bf16(gate),
            cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=dev),
        )  # fmt: skip
    else:
        scores = _indexer_scores_native(iargs, cu, ih, idim)
    rec.full(layer, "dsa.indexer_scores", scores)
    if cp.size == 1:
        from rl_engine.contracts.operators.dsa_topk import DSATopKContract
        from rl_engine.ops.attention.dsa_topk import dsa_topk_prefill

        cu_host = torch.tensor(cu, dtype=torch.int32)
        selected = dsa_topk_prefill(scores, cu_host, contract=DSATopKContract(top_k=g.index_topk))
    else:
        selected = _cp_topk_merge(c, scores, g.index_topk, layer)
    rec.full(layer, "dsa.top2048_ids_sorted", torch.sort(selected.long(), dim=-1).values)
    mask = torch.zeros(t, t, dtype=torch.bool, device=dev)
    valid = selected >= 0
    rows = torch.arange(t, device=dev)[:, None].expand_as(selected)
    mask[rows[valid], selected[valid].long()] = True

    keys = kv_c.float()
    values = kv_c[:, : g.kv_lora_rank].float()
    scale = qk**-0.5
    outs = []
    for h in range(heads_local):
        logits = (q_abs[:, h].float() @ keys.t()) * scale
        prob = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
        outs.append(prob @ values)
    latent = torch.stack(outs, dim=1).to(torch.bfloat16)  # [T, heads_local, kv_lora]
    rec.sharded_full(layer, "dsa.latent_out", latent)
    gathered = tp.all_gather_rank_ordered(latent.transpose(0, 1).contiguous())
    latent_all = gathered.reshape(heads, t, g.kv_lora_rank).transpose(0, 1).contiguous()

    kv_b_all = bank.full(f"{p}.kv_b_proj", heads * kv_unit, g.kv_lora_rank)
    g_proj = bank.full(f"{p}.g_proj", g.attn_out_width, g.hidden)
    o_proj = bank.full(f"{p}.o_proj", g.hidden, g.attn_out_width)
    fault = c.mesh.case.fault
    if (
        fault is not None
        and fault.layer == layer
        and f"{p}.o_proj".endswith(fault.weight)
        and fault.logical_rank == c.mesh.coords.logical
    ):
        # Flip the lowest exponent bit (x2 or /2), not the mantissa LSB: one LSB of one
        # replicated weight rounds away in every BF16 output row (seen in the dry run).
        o_proj.view(torch.int16).view(-1)[0] ^= 0x0080
    contract = GatedMLAProjectionContract(num_attention_heads=heads)
    with torch.no_grad():
        if strict:
            from rl_engine.ops.attention.gated_mla import gated_mla_output_gate_proj

            out = gated_mla_output_gate_proj(
                x, latent_all, kv_b_all, g_proj, o_proj, contract=contract
            )
        else:
            from rl_engine.reference.attention.gated_mla import gated_mla_output_gate_proj_native

            out = gated_mla_output_gate_proj_native(
                x, latent_all, kv_b_all, g_proj, o_proj, contract=contract
            )
    if cp.size > 1:
        out = out.index_select(0, cp.local_ids.to(dev)).contiguous()
    c.provenance.setdefault("dsa_path", {})[str(layer)] = {
        "path": KERNEL_PROFILE["dsa"],
        "heads": [head_start, head_start + heads_local],
        "o_proj": "replicated_all_heads",
    }
    return out.to(torch.bfloat16)


def _indexer_scores_native(iargs, cu: Sequence[int], ih: int, idim: int) -> torch.Tensor:
    """Native-op indexer scores (``--dsa emulated``): -inf outside each causal range."""

    q_lora, x, wq_b, wk, k_w, k_b, w_p = iargs
    t, dev = x.shape[0], x.device
    iq = F.linear(q_lora, wq_b).view(t, ih, idim).float()
    ik = F.layer_norm(F.linear(x, wk).float(), (idim,), k_w.float(), k_b.float(), eps=1e-5)
    ik = ik.to(torch.bfloat16).float()
    w = F.linear(x, w_p).float() * 0.015625
    scores = torch.zeros(t, t, dtype=torch.float32, device=dev)
    for h in range(ih):
        scores = scores + torch.relu(iq[:, h] @ ik.t()) * w[:, h : h + 1]
    cols = torch.arange(t, device=dev)
    starts = torch.empty(t, dtype=torch.long, device=dev)
    for s, e in zip(cu, cu[1:]):
        starts[s:e] = s
    return scores.masked_fill(
        (cols[None] < starts[:, None]) | (cols[None] > cols[:, None]), -torch.inf
    )


def _dsa_select_mask(c: ChainCtx, scores: torch.Tensor, layer: int) -> torch.Tensor:
    """Top-2048 of the packed causal scores (#976 merge for CP > 1) as a [T, T] key mask."""

    from rl_engine.contracts.operators.dsa_topk import DSATopKContract
    from rl_engine.ops.attention.dsa_topk import dsa_topk_prefill

    cp, g = c.cp, c.geometry
    t, dev = scores.shape[0], scores.device
    if cp.size == 1:
        cu_host = torch.tensor(cp.cu, dtype=torch.int32)
        selected = dsa_topk_prefill(scores, cu_host, contract=DSATopKContract(top_k=g.index_topk))
    else:
        selected = _cp_topk_merge(c, scores, g.index_topk, layer)
    c.rec.full(layer, "dsa.top2048_ids_sorted", torch.sort(selected.long(), dim=-1).values)
    mask = torch.zeros(t, t, dtype=torch.bool, device=dev)
    valid = selected >= 0
    rows = torch.arange(t, device=dev)[:, None].expand_as(selected)
    mask[rows[valid], selected[valid].long()] = True
    return mask


def _dsa_layer_sm90(c: ChainCtx, x_local, layer: int) -> torch.Tensor:
    """Released-checkpoint DSA through the SM90 strict operators (item 38 per-layer cells).

    #956 gated MLA projections (NoPE, absorbed ``q``, compressed ``kv``) with this TP
    rank's head count; #957 indexer projections and Profile B FP8 scoring; item 37's
    top-2048 (#976 merge for CP > 1); absorbed sparse attention in FP32, one head at a
    time; #956 value head projection and output gate; item 37's canonical row-parallel
    ``o_proj``. Hopper only (the operators refuse other devices).
    """

    from rl_engine.backends.cuda.attention import gated_mla as gm_cuda
    from rl_engine.contracts.operators.dsa_indexer import FP8_CACHE_PROFILE, DSAIndexerContract
    from rl_engine.contracts.operators.gated_mla import GatedMLAProjectionContract
    from rl_engine.ops.attention import dsa_indexer as dix
    from rl_engine.ops.attention.gated_mla import gated_mla_qkv_proj
    from rl_engine.validation.distributed import k31_full_model as fm

    g, tp, bank, rec, cp = c.geometry, c.tp, c.bank, c.rec, c.cp
    x = cp.gather_rows(x_local)
    p = f"layers.{layer}.self_attn"
    t = x.shape[0]
    heads_local = g.num_heads // tp.tp_size
    qk_dim = g.qk_nope_head_dim + g.qk_rope_head_dim
    kv_unit = g.qk_nope_head_dim + g.v_head_dim
    dev = x.device

    def bf16(v: torch.Tensor) -> torch.Tensor:
        return v.to(torch.bfloat16).contiguous()

    contract = GatedMLAProjectionContract(
        num_attention_heads=heads_local, rms_norm_eps=fm.SMALL_NORM_EPS
    )
    kv_b = bank.rows(f"{p}.kv_b_proj", g.num_heads * kv_unit, g.kv_lora_rank, tp, unit=kv_unit)
    with torch.no_grad():
        qkv = gated_mla_qkv_proj(
            x,
            bank.full(f"{p}.q_a_proj", g.q_lora_rank, g.hidden),
            bf16(bank.vector(f"{p}.q_a_norm", g.q_lora_rank, offset=1.0, scale=0.1)),
            bank.rows(f"{p}.q_b_proj", g.num_heads * qk_dim, g.q_lora_rank, tp, unit=qk_dim),
            bank.full(f"{p}.kv_a_proj", g.kv_lora_rank + g.qk_rope_head_dim, g.hidden),
            bf16(bank.vector(f"{p}.kv_a_norm", g.kv_lora_rank, offset=1.0, scale=0.1)),
            kv_b,
            contract=contract,
        )
    rec.full(layer, "dsa_sm90.q_lora+kv_compressed", torch.cat((qkv.q_lora, qkv.kv_compressed), 1))
    rec.sharded_full(layer, "dsa_sm90.q_absorbed", qkv.q_absorbed.reshape(t, -1))

    fp8 = DSAIndexerContract.kimi_k31(profile=FP8_CACHE_PROFILE)
    ih, idim = g.index_heads, g.index_head_dim
    iq, ik, raw_gate = dix.dsa_indexer_project(
        qkv.q_lora,
        x,
        bank.full(f"{p}.indexer.wq_b", ih * idim, g.q_lora_rank),
        bank.full(f"{p}.indexer.wk", idim, g.hidden),
        bf16(bank.vector(f"{p}.indexer.k_norm", idim, offset=1.0, scale=0.1)),
        bf16(bank.vector(f"{p}.indexer.k_norm_bias", idim, offset=0.0, scale=0.1)),
        bank.full(f"{p}.indexer.weights_proj", ih, g.hidden),
        contract=fp8,
    )
    q8, _, w8 = dix.dsa_indexer_quantize_q_and_gate_fp8(iq, raw_gate, contract=fp8)
    k8, k_scale = dix.dsa_indexer_quantize_k_fp8(ik, contract=fp8)
    cu_dev = torch.tensor(cp.cu, dtype=torch.int32, device=dev)
    scores = dix.dsa_indexer_scores_prefill(
        q8, k8, w8, cu_seqlens=cu_dev, k_scale=k_scale, contract=fp8
    )
    rec.full(layer, "dsa_sm90.indexer_scores", scores)
    mask = _dsa_select_mask(c, scores, layer)

    q_abs = qkv.q_absorbed.float()
    kvc = qkv.kv_compressed.float()
    scale = qk_dim**-0.5
    outs = []
    for h in range(heads_local):
        logits = (q_abs[:, h] @ kvc.t()) * scale
        prob = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
        outs.append(prob @ kvc[:, : g.kv_lora_rank])
    latent = torch.stack(outs, dim=1).to(torch.bfloat16).contiguous()
    rec.sharded_full(layer, "dsa_sm90.latent_out", latent.reshape(t, -1))

    gm_cuda.require_backend()
    g_proj = bank.rows(f"{p}.g_proj", g.attn_out_width, g.hidden, tp, unit=g.v_head_dim)
    w_vc = kv_b.reshape(heads_local, kv_unit, g.kv_lora_rank)[:, g.qk_nope_head_dim :]
    with torch.no_grad():
        values = gm_cuda.head_linear(
            latent, w_vc, gm_cuda.ParameterReduction(None, f"{p}.w_vc", None)
        ).flatten(1)
        logits = gm_cuda.linear(x, g_proj, gm_cuda.ParameterReduction(None, f"{p}.g_proj", None))
        o = gm_cuda.output_gate(values, logits)
    if cp.size > 1:
        o = o.index_select(0, cp.local_ids.to(dev)).contiguous()
    rec.sharded(layer, "dsa.sparse_attn_gated", o)
    return _row_parallel(c, o, f"{p}.o_proj", g.hidden, g.attn_out_width, layer)


def _cp_topk_merge(c: ChainCtx, scores: torch.Tensor, top_k: int, layer: int) -> torch.Tensor:
    """#976 on real ranks: per-CP-shard candidates, all-gather, exact merge, ids back."""

    from rl_engine.distributed.k31_cp_dsa import cp_exact_topk_merge

    cp = c.cp
    dev = scores.device
    t = scores.shape[0]
    q_min = torch.empty(t, dtype=torch.int64, device=dev)
    for start, end in zip(cp.cu, cp.cu[1:]):
        q_min[start:end] = start
    q_max = torch.arange(t, dtype=torch.int64, device=dev)
    own_keys = torch.tensor(sorted(cp.all_ids[cp.rank]), dtype=torch.int64, device=dev)
    k_local = min(top_k, int(own_keys.numel()))
    cand_s, cand_i = cp_exact_topk_merge(
        scores.index_select(1, own_keys).contiguous(),
        own_keys.unsqueeze(0).expand(t, -1).contiguous(),
        k_local,
        q_min,
        q_max,
    )
    parts_s = cp.all_gather(cand_s)
    parts_i = cp.all_gather(cand_i)
    local = cp.local_ids.to(dev)
    merged_s, merged_i = cp_exact_topk_merge(
        torch.cat([s.index_select(0, local) for s in parts_s], dim=1).contiguous(),
        torch.cat([i.index_select(0, local) for i in parts_i], dim=1).contiguous(),
        top_k,
        q_min.index_select(0, local),
        q_max.index_select(0, local),
    )
    del merged_s
    c.provenance.setdefault("cp_topk_merge", {})[str(layer)] = {
        "candidates_per_rank": k_local,
        "merge_width": k_local * cp.size,
    }
    return cp.gather_rows(merged_i.to(torch.int32).contiguous())


def _routed(c: ChainCtx, x_local: torch.Tensor, ids16, w16, layer: int) -> torch.Tensor:
    """Item 32 routed latent experts for this rank's TP slice of the local rows."""

    import torch.distributed as dist

    from rl_engine.kernels.ops.cuda.moe.k31_combine import k31_moe_combine_cuda
    from rl_engine.models.kimi_k31.moe_ep import (
        K31EPDispatcher,
        K31ExpertOwnership,
        dense_rows_matmul,
    )
    from rl_engine.validation.distributed.k31_ownership_trace import ep_token_ownership_map

    g, tp, mesh = c.geometry, c.tp, c.mesh
    n = x_local.shape[0]
    per = n // tp.tp_size
    sl = slice(tp.tp_rank * per, (tp.tp_rank + 1) * per)
    lat_w = latent_width(g)
    p = f"layers.{layer}.block_sparse_moe"
    unit = math.sqrt(3.0)
    down = c.bank.full(f"{p}.routed_latent_down", lat_w, g.hidden, scale=unit / math.sqrt(g.hidden))
    up = c.bank.full(f"{p}.routed_latent_up", g.hidden, lat_w, scale=unit / math.sqrt(lat_w))
    ep, ep_rank = mesh.layout.ep, mesh.coords.ep
    own = K31ExpertOwnership.contiguous(ep)
    lo, hi = own.local_range(ep_rank)
    if c.ckpt is not None:
        experts = c.ckpt.experts(layer, lo, hi)
    else:
        experts = EXPERT_BANK.experts(
            latent=lat_w, ffn=c.routed_ffn, seed=routed_seed(c.base_seed), lo=lo, hi=hi,
            device=x_local.device,
        )  # fmt: skip
    dispatcher = K31EPDispatcher(own, ep_rank, mesh.ep_group if ep > 1 else None)
    xs = x_local[sl].contiguous()
    x_lat = dense_rows_matmul(xs, down)
    rows, p_s, ex = dispatcher.dispatch(
        x_lat, ids16[sl].contiguous(), w16[sl].contiguous(), ep_rank * per
    )
    y_local, _ = experts.forward(rows, ex.local_ids, p_s)
    y_pairs = dispatcher.to_pairs(dispatcher.ret(y_local, ex), ex)
    ar = torch.arange(per, device=x_local.device)
    inv = ar[:, None] * TOP_K + torch.arange(TOP_K, device=x_local.device)
    lat = k31_moe_combine_cuda(y_pairs, inv, torch.bfloat16) if per else x_lat.new_empty(0, lat_w)
    if c.ckpt is not None:
        # latent_moe_use_norm: RMSNorm on the combined latent before the up projection.
        lat = tpm._rmsnorm(
            lat, c.bank.vector(f"{p}.routed_expert_norm", lat_w, offset=1.0, scale=0.1), g.rms_eps
        ) if per else lat  # fmt: skip
    out = dense_rows_matmul(lat, up)
    own_map = ep_token_ownership_map(ids16[sl].contiguous(), NUM_ROUTED_EXPERTS, ep)
    if own_map.rank_counts.cpu().tolist() != list(ex.send_splits):
        raise MeshError("ep_ownership_count_mismatch", f"layer {layer}: #977 counts != splits")
    c.provenance.setdefault("ep", {})[str(layer)] = {
        "ep_rank": ep_rank,
        "experts": [lo, hi],
        "send_splits": list(ex.send_splits),
        "recv_splits": list(ex.recv_splits),
        "recv_order_sha256": hashlib.sha256(
            torch.stack([ex.recv_experts.long().cpu(), ex.recv_keys.cpu()]).numpy().tobytes()
        ).hexdigest()[:16],
        "routing_digest_u64": [f"0x{v:016x}" for v in own_map.rank_digests_u64],
    }
    if tp.tp_size > 1:
        parts = [torch.empty_like(out) for _ in range(tp.tp_size)]
        dist.all_gather(parts, out.contiguous(), group=tp.group)
        lat_parts = [torch.empty_like(lat) for _ in range(tp.tp_size)]
        dist.all_gather(lat_parts, lat.contiguous(), group=tp.group)
        out, lat = torch.cat(parts), torch.cat(lat_parts)
    c.rec.replicated(layer, "moe.routed_latent_combine", lat)
    c.rec.replicated(layer, "moe.routed_out", out)
    return out


def _mlp(c: ChainCtx, x, layer: int, kind: str) -> torch.Tensor:
    from rl_engine.contracts.operators.k31_router import K31RouterContract
    from rl_engine.ops.activation.situ_glu import situ_glu
    from rl_engine.ops.router.k31_router import k31_router_forward

    g, tp, bank, rec = c.geometry, c.tp, c.bank, c.rec
    routed = None
    if kind == "dense":
        p, inter = f"layers.{layer}.mlp", g.dense_intermediate
    else:
        p, inter = f"layers.{layer}.block_sparse_moe.shared_experts", g.shared_intermediate
        pr = f"layers.{layer}.block_sparse_moe"
        weight = bank.full(f"{pr}.gate", g.num_experts, g.hidden).float()
        bias = bank.vector(f"{pr}.e_score_correction_bias", g.num_experts, offset=0.0, scale=0.05)
        with torch.no_grad():
            w16, ids16, _ = k31_router_forward(
                x, weight, bias, K31RouterContract(hidden_size=g.hidden)
            )
        rec.replicated(layer, "moe.router_ids", ids16)
        rec.replicated(layer, "moe.router_weights", w16)
        if c.routed_ffn:
            routed = _routed(c, x, ids16, w16, layer)
    gate = tpm._gemm(x, bank.rows(f"{p}.gate_proj", inter, g.hidden, tp), tp)
    up = tpm._gemm(x, bank.rows(f"{p}.up_proj", inter, g.hidden, tp), tp)
    act = situ_glu(
        torch.cat((gate, up), dim=-1).contiguous(),
        beta=g.situ_beta,
        linear_beta=g.situ_linear_beta,
        impl="cuda",
    )
    rec.sharded(layer, f"{kind}.situ_glu", act)
    out = _row_parallel(c, act, f"{p}.down_proj", g.hidden, inter, layer)
    if routed is not None:
        out = (out.float() + routed.float()).to(torch.bfloat16)
    return out


# ---------------------------------------------------------------------------
# Stage handoff (PP)
# ---------------------------------------------------------------------------


def _row_digest(t: torch.Tensor) -> str:
    rows = t.reshape(t.shape[0], -1) if t.numel() else t.reshape(0, 1)
    raw = _fps(rows).cpu().numpy().tobytes() if t.shape[0] else b""
    return hashlib.sha256(raw + str(tuple(t.shape)).encode()).hexdigest()[:16]


def _send_state(mesh: RankMesh, h: torch.Tensor, blocks: torch.Tensor) -> dict[str, Any]:
    import torch.distributed as dist

    dst = mesh.peer(pp=mesh.coords.pp + 1)
    dist.send(h.contiguous(), dst=dst)
    if blocks.shape[1]:
        dist.send(blocks.contiguous(), dst=dst)
    return {"to_physical": dst, "hidden": _row_digest(h), "blocks": _row_digest(blocks),
            "entries": int(blocks.shape[1])}  # fmt: skip


def _recv_state(mesh: RankMesh, n: int, hidden: int, device) -> tuple[Any, Any, dict[str, Any]]:
    import torch.distributed as dist

    src = mesh.peer(pp=mesh.coords.pp - 1)
    entries = mesh.stage.entries_in
    h = torch.empty(n, hidden, dtype=torch.bfloat16, device=device)
    dist.recv(h, src=src)
    blocks = torch.empty(n, entries, hidden, dtype=torch.bfloat16, device=device)
    if entries:
        dist.recv(blocks, src=src)
    if mesh.case.pp_wire_flip and mesh.coords.pp == 1:
        # Control: corrupt one received element in transit (top exponent bit, so the
        # change cannot round away in the AttnRes mix). The receive digest sees it too.
        h.view(torch.int16).view(-1)[0] ^= 0x4000
    info = {"from_physical": src, "hidden": _row_digest(h), "blocks": _row_digest(blocks),
            "entries": entries}  # fmt: skip
    return h, blocks, info


# ---------------------------------------------------------------------------
# One rank of one cell
# ---------------------------------------------------------------------------


@dataclass
class StageResult:
    records: list[tpm.BoundaryRecord]
    selected_logp: torch.Tensor | None  # last stage: FP32 [T] in global token order
    lse: torch.Tensor | None
    seconds: float
    provenance: dict[str, Any]
    trace: list[dict[str, Any]]


def _make_mix(bank: Any, geometry: tpm.K31TPGeometry):
    from rl_engine.contracts.operators.attn_res import AttnResContract
    from rl_engine.ops.norm.attn_res import attn_res_mix

    contract = AttnResContract(hidden=geometry.hidden, eps=geometry.rms_eps)

    def mix(prefix, blocks, name):
        norm = bank.vector(f"{name}.attn_res_norm", geometry.hidden, offset=1.0, scale=0.1)
        proj = bank.full(f"{name}.attn_res_query", 1, geometry.hidden, scale=0.1).reshape(-1)
        with torch.no_grad():
            return attn_res_mix(prefix, blocks.contiguous(), norm, proj, contract=contract)

    return mix


def _run_layer(c: ChainCtx, lp: Any, h: torch.Tensor, blocks: torch.Tensor, mix: Any):
    """One decoder layer on this rank's rows: ``(h, blocks) -> (h, blocks)``."""

    geometry, bank, rec = c.geometry, c.bank, c.rec
    i = lp.layer
    x_in = h
    prefix: torch.Tensor | None = x_in
    if blocks.shape[1] > 0:
        h = mix(x_in, blocks, f"layers.{i}.attn")
        rec.replicated(i, "attn_res.attn_mix", h)
    if lp.attn_res_push:
        blocks = torch.cat((blocks, x_in.unsqueeze(1)), dim=1)
        prefix = None
    normed = tpm._rmsnorm(
        h,
        bank.vector(f"layers.{i}.input_layernorm", geometry.hidden, offset=1.0, scale=0.1),
        geometry.rms_eps,
    )
    if lp.attention == "kda":
        attn = _kda_layer(c, normed, i)
    elif c.ckpt is not None or KERNEL_PROFILE["dsa"] == "portable":
        attn = _dsa_layer(c, normed, i)  # released checkpoint: ``fm.CONFIG`` picks the path
    else:
        attn = _dsa_layer_latent(c, normed, i)
    rec.replicated(i, f"{lp.attention}.o_proj_reduced", attn)
    prefix = attn if prefix is None else (prefix.float() + attn.float()).to(torch.bfloat16)
    mlp_in = mix(prefix, blocks, f"layers.{i}.mlp")
    normed = tpm._rmsnorm(
        mlp_in,
        bank.vector(f"layers.{i}.post_attention_layernorm", geometry.hidden, offset=1.0, scale=0.1),
        geometry.rms_eps,
    )
    mlp = _mlp(c, normed, i, lp.mlp)
    rec.replicated(i, f"{lp.mlp}.down_reduced", mlp)
    h = (prefix.float() + mlp.float()).to(torch.bfloat16)
    rec.replicated(i, "layer_out", h)
    return h, blocks


def _head(c: ChainCtx, h: torch.Tensor, blocks: torch.Tensor, targets_full, mix: Any):
    """Output AttnRes, final norm and the selected-token logp, gathered over CP."""

    geometry, cp = c.geometry, c.cp
    out = mix(h, blocks, "output")
    out = tpm._rmsnorm(
        out, c.bank.vector("norm", geometry.hidden, offset=1.0, scale=0.1), geometry.rms_eps
    )
    c.rec.replicated(-1, "final_norm", out)
    local = cp.local_ids.to(targets_full.device)
    targets = targets_full.index_select(0, local) if cp.size > 1 else targets_full
    lp_local, lse_local = tpm._selected_logp(out, targets, geometry, c.mesh.tp, c.bank, _NoRec())
    logp = cp.gather_rows(lp_local.float().contiguous())
    lse = cp.gather_rows(lse_local.float().contiguous())
    c.rec.full(-1, "selected_logp", logp.view(-1, 1))
    return logp, lse


def run_layout_chain(
    fixture: str,
    mesh: RankMesh,
    *,
    base_seed: int = tpm.DEFAULT_BASE_SEED,
    record: bool = True,
    tracer: Any = None,
) -> StageResult:
    """Run this rank's stage of one cell (all ranks of the cell call it together)."""

    spec = fixture_spec(fixture)
    ckpt = None
    dump: frozenset[int] = frozenset()
    if spec["checkpoint"]:
        from rl_engine.validation.distributed import k31_full_model as fm

        ckpt = fm.rank_state(mesh)
        geometry, plan, cu, x_full, targets_full = fm.fixture_inputs(
            spec["base"], base_seed, ckpt, first_stage=mesh.coords.pp == 0
        )
        bank: Any = ckpt.bank
        dump = fm.dump_layers_for(mesh.layout)
    else:
        geometry, plan, cu, x_full, targets_full = tpm.fixture_inputs(spec["base"], base_seed)
        bank = tpm.WeightBank(base_seed)
    geometry.validate_tp(mesh.layout.tp)
    dev = targets_full.device
    cp = build_cp_state(cu, mesh.layout.cp, mesh.coords.cp, mesh.cp_group, mesh.cp_ranks, dev)
    rec = LayoutRecorder(mesh.tp, cp, enabled=record)
    c = ChainCtx(mesh, cp, geometry, bank, rec, spec["routed_ffn"], base_seed, ckpt=ckpt)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    local = cp.local_ids.to(dev)
    mix = _make_mix(bank, geometry)

    stage = mesh.stage
    first, last = mesh.coords.pp == 0, mesh.coords.pp == mesh.layout.pp - 1
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = cp.n_local
    if first:
        h = x_full.index_select(0, local).contiguous() if cp.size > 1 else x_full
        blocks = h.new_zeros(n, 0, geometry.hidden)
        rec.replicated(-1, "input_hidden", h)
    else:
        h, blocks, info = _recv_state(mesh, n, geometry.hidden, dev)
        c.provenance["pp_recv"] = info
    trace = []
    for lp in plan[stage.lo : stage.hi]:
        h_in, blocks_in = h, blocks
        h, blocks = _run_layer(c, lp, h, blocks, mix)
        if lp.layer in dump:
            c.provenance.setdefault("dumps", {})[str(lp.layer)] = fm.write_dump(
                lp.layer, h_in=h_in, blocks_in=blocks_in, h_out=h, blocks_out=blocks, cu=cu,
                targets=targets_full,
            )  # fmt: skip
        if tracer is not None:
            trace.append(_trace_event(tracer, c, lp.layer, lp, h))
    logp = lse = None
    if last:
        logp, lse = _head(c, h, blocks, targets_full, mix)
        if dump and plan[-1].layer in dump:
            fm.write_head_dump(logp, lse)
    else:
        c.provenance["pp_send"] = _send_state(mesh, h, blocks)
    torch.cuda.synchronize()
    return StageResult(rec.records, logp, lse, time.perf_counter() - t0, c.provenance, trace)


@dataclass
class LayerCellResult:
    records: list[tpm.BoundaryRecord]
    h_out: torch.Tensor  # BF16 [T, H], global token order
    blocks_out: torch.Tensor  # BF16 [T, k, H], global token order
    selected_logp: torch.Tensor | None
    lse: torch.Tensor | None
    seconds: float
    provenance: dict[str, Any]


def run_layer_cell(
    mesh: RankMesh, dump: dict[str, Any], *, head: bool = False, record: bool = True
) -> LayerCellResult:
    """Item 38 per-layer cell: one released-checkpoint layer from a reference dump.

    The dump holds the layer's input ``(h, blocks)`` from the one-GPU reference; this
    rank runs the layer (and, with ``head``, the output AttnRes / norm / logp) under
    ``mesh``'s TP/CP/EP layout. PP and SP do not apply to a single layer.
    """

    from rl_engine.validation.distributed import k31_full_model as fm

    if mesh.layout.pp != 1 or mesh.layout.sp != 1:
        raise MeshError("layer_cell_layout", f"per-layer cells take PP1/SP1, not {mesh.layout}")
    layer = int(dump["meta"]["layer"])
    ckpt = fm.rank_state(mesh)
    geometry = tpm.K31TPGeometry()
    geometry.validate_tp(mesh.layout.tp)
    plan = tpm.layer_plan(93, geometry)
    lp = plan[layer]
    if head and layer != plan[-1].layer:
        raise MeshError("layer_cell_head", "the head follows the last layer only")
    cu = [int(x) for x in dump["meta"]["cu"]]
    dev = ckpt.device
    cp = build_cp_state(cu, mesh.layout.cp, mesh.coords.cp, mesh.cp_group, mesh.cp_ranks, dev)
    rec = LayoutRecorder(mesh.tp, cp, enabled=record)
    bank: Any = ckpt.bank
    c = ChainCtx(mesh, cp, geometry, bank, rec, 3072, 0, ckpt=ckpt)
    c.provenance["layer_cell"] = {"layer": layer, "dump": dump["meta"]["digests"],
                                  "sm90_dsa": fm.CONFIG.sm90_dsa}  # fmt: skip
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    local = cp.local_ids.to(dev)
    h = dump["h_in"].to(dev)
    blocks = dump["blocks_in"].to(dev)
    if cp.size > 1:
        h = h.index_select(0, local).contiguous()
        blocks = blocks.index_select(0, local).contiguous()
    targets_full = dump["targets"].to(dev)
    mix = _make_mix(bank, geometry)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    rec.replicated(layer - 1, "layer_cell_input", h)
    h, blocks = _run_layer(c, lp, h, blocks, mix)
    logp = lse = None
    if head:
        logp, lse = _head(c, h, blocks, targets_full, mix)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    h_full = cp.gather_rows(h.contiguous())
    b_full = (
        cp.gather_rows(blocks.contiguous())
        if blocks.shape[1]
        else blocks.new_zeros(cu[-1], 0, blocks.shape[2])
    )
    return LayerCellResult(rec.records, h_full, b_full, logp, lse, seconds, c.provenance)


class _NoRec:
    """Item 31's ``_selected_logp`` records the sharded logits; item 37 records logp only."""

    def sharded(self, *args: Any, **kwargs: Any) -> None:
        return None


def _trace_event(tracer: Any, c: ChainCtx, layer: int, lp: Any, h: torch.Tensor) -> dict:
    mesh = c.mesh
    if mesh.layout.tp > 1:
        order = COMM_ORDERS[f"tp_reduce_{mesh.tp.tree_transport}"]
    else:
        order = COMM_ORDERS["local"]
    if mesh.case.reduce == "nccl":
        order = "native_nccl_sum"
    parts = [order]
    if mesh.layout.cp > 1:
        parts.append(COMM_ORDERS["cp_kda_relay" if lp.attention == "kda" else "cp_gather"])
    if lp.mlp != "dense" and c.routed_ffn:
        parts.append(COMM_ORDERS["ep_combine"])
    ev = tracer.record(
        step=0,
        layer_id=layer,
        op_name=f"{lp.attention}+{lp.mlp}",
        tensor=h,
        comm_order=parts[0],
        kernel_id=KERNEL_IDS["det_gemm_tree"],
    )
    out = ev.to_dict()
    out["comm_orders"] = parts
    return out


# ---------------------------------------------------------------------------
# #977 tracer with the fixture's stage map
# ---------------------------------------------------------------------------


def run_sp_layout_chain(
    fixture: str,
    mesh: RankMesh,
    *,
    base_seed: int = tpm.DEFAULT_BASE_SEED,
    tracer: Any = None,
) -> StageResult:
    """Item 35's SP chain on this rank of an item 37 mesh (any placement, any node span).

    ``sp = tp``: the SP group is the mesh's TP group (canonical order = group rank).
    ``sp = 1`` with ``case.chain == "item35"`` is item 35's TP chain without SP: the
    boundary reference of the SP cells. Stages and the hand-off peers come from the
    mesh, so a stage hand-off may cross nodes.
    """

    spec = fixture_spec(fixture)
    if spec["routed_ffn"]:
        raise MeshError("sp_with_routed_experts_not_composed", f"{fixture} has routed experts")
    layout, c = mesh.layout, mesh.coords
    if layout.cp > 1 or layout.ep > 1:
        raise MeshError("sp_with_cp_not_qualified", "item 35's chain has no CP / routed EP")
    ctx = spm.SPContext(
        tp_size=layout.tp,
        tp_rank=c.tp,
        group=mesh.tp.group,
        case=tpm.TPCase(name=mesh.case.name),
        sequence_parallel=layout.sp > 1,
        sp_case=spm.ALL_SP_CASES[mesh.case.sp_case],
    )
    stage = mesh.stage
    link = None
    if layout.pp > 1:
        link = spm.PPLink(
            prev_rank=mesh.peer(pp=c.pp - 1) if c.pp > 0 else None,
            next_rank=mesh.peer(pp=c.pp + 1) if c.pp < layout.pp - 1 else None,
            entries_in=stage.entries_in,
            entries_out=stage.entries_out,
        )
    result = spm.run_sp_chain(
        spec["base"], ctx, base_seed=base_seed, tracer=tracer,
        stage=(stage.lo, stage.hi) if layout.pp > 1 else None, link=link,
    )  # fmt: skip
    provenance: dict[str, Any] = {"rs_calls": result.rs_calls}
    if link is not None and link.next_rank is not None:
        provenance["pp_send"] = {"to_physical": link.next_rank, "hidden": link.sent_digest,
                                 "blocks": "", "entries": link.entries_out}  # fmt: skip
    if link is not None and link.prev_rank is not None:
        provenance["pp_recv"] = {"from_physical": link.prev_rank, "hidden": link.recv_digest,
                                 "blocks": "", "entries": link.entries_in}  # fmt: skip
    trace = []
    if tracer is not None:
        order = spm.COMM_ORDER["reduce_scatter"] if layout.sp > 1 else COMM_ORDERS["local"]
        for ev in tracer.events:
            d = ev.to_dict()
            d["comm_orders"] = [order]
            trace.append(d)
    return StageResult(
        records=result.boundaries,
        selected_logp=result.selected_logp,
        lse=result.lse,
        seconds=result.seconds,
        provenance=provenance,
        trace=trace,
    )


def make_tracer(layout: K31Layout, world: int, logical: int, stage_map: Any, strict: bool):
    """#977 tracer keyed by the *logical* rank, owning the fixture stage's layers.

    #977's ``pp_layer_range`` hard-codes the even split of 93 layers, so the stage range
    of the reduced fixtures (and of NeMo's block-aligned 93-layer map) is set explicitly.
    Strict comm orders are checked against :data:`COMM_ORDERS` by the runner; the tracer
    runs in ``audit`` mode because #977's strict vocabulary has no CP relay / slot-order
    EP combine entry.
    """

    from rl_engine.validation.distributed.k31_ownership_trace import (
        DistributedOwnershipTracer,
        K31ParallelTopology,
    )

    topo = K31ParallelTopology(
        world_size=world,
        dp_size=layout.dp(world),
        tp_size=layout.tp,
        pp_size=layout.pp,
        ep_size=layout.ep,
        cp_size=layout.cp,
        sequence_parallel=layout.sp > 1,
        mode="audit",
    )
    tracer = DistributedOwnershipTracer(topology=topo, global_rank=logical)
    stage = stage_map.stages[topo.rank_coords(logical)["pp_rank"]]
    tracer._pp_range = (stage.lo, stage.hi)
    tracer.strict_item37 = strict  # type: ignore[attr-defined]
    return tracer


def even_split_93(pp: int) -> list[tuple[int, int]]:
    """#977's 93-layer split (``K31ParallelTopology.pp_layer_range``)."""

    base, rem = divmod(93, pp)
    out, start = [], 0
    for r in range(pp):
        end = start + base + (1 if r < rem else 0)
        out.append((start, end))
        start = end
    return out


def stage_map_vs_977(pp: int) -> dict[str, Any]:
    """Item 33's NeMo block-aligned 93-layer stages vs #977's even split."""

    from rl_engine.models.kimi_k31.pipeline_map import StageMapError, plan_stages

    try:
        nemo = [(s.lo, s.hi) for s in plan_stages(93, pp, policy="block_aligned").stages]
    except StageMapError as exc:
        return {"pp": pp, "block_aligned": f"refused: {exc}", "even_977": even_split_93(pp)}
    return {"pp": pp, "block_aligned": nemo, "even_977": even_split_93(pp),
            "equal": nemo == even_split_93(pp)}  # fmt: skip


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def first_drift(
    reference: list[tpm.BoundaryRecord],
    candidate: list[tpm.BoundaryRecord],
    *,
    layout: K31Layout,
    world: int,
    local_world: int,
    placement: Placement,
    stage_map: Any,
    cu: Sequence[int],
    replica: int = 0,
    sp_rows: int | None = None,
) -> dict[str, Any] | None:
    """Item 31's first drift, localized to the owning rank of this layout x placement.

    With ``sp_rows`` (SP cells) a token-sharded row is owned by the SP rank holding it
    (item 35's ``sp_first_drift``).
    """

    if sp_rows:
        drift = spm.sp_first_drift(reference, candidate, layout.tp, sp_rows)
    else:
        drift = tpm.first_drift(reference, candidate, layout.tp)
    if drift is None or drift.get("kind") != "value_drift":
        return drift
    layer = drift["layer"]
    pp = 0
    if layer >= 0:
        pp = next(s.pp_rank for s in stage_map.stages if s.lo <= layer < s.hi)
    elif drift["op"] in ("final_norm", "selected_logp"):
        pp = layout.pp - 1
    row = drift.get("first_row", 0)
    token_rows = not reference[drift["index"]].op.endswith("weight_t")
    cp_rank = token_owner(cu, layout.cp, row) if token_rows else 0
    tp_rank = drift.get("owner_sp_rank", drift.get("owner_tp_rank", 0))
    logical = logical_rank(layout, world, tp=tp_rank, cp=cp_rank, dp=replica, pp=pp)
    physical = placement.logical_to_physical[logical]
    drift["owner"] = {
        "pp": pp,
        "cp": cp_rank,
        "tp": tp_rank,
        "dp": replica,
        "logical_rank": logical,
        "physical_rank": physical,
        "node": physical // local_world,
        "row_is_token": token_rows,
    }
    return drift


def compare_cell(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    *,
    boundary_reference: dict[str, Any] | None = None,
    **localize: Any,
) -> dict[str, Any]:
    """Logp / LSE bits vs ``reference``; boundaries vs ``boundary_reference`` (SP cells:
    item 35's TP1 chain, whose boundary set differs from this chain's) or ``reference``."""

    ref_logp, got_logp = reference["selected_logp"], candidate["selected_logp"]
    mism = int((ref_logp.view(torch.int32) != got_logp.view(torch.int32)).sum())
    lse_mism = int((reference["lse"].view(torch.int32) != candidate["lse"].view(torch.int32)).sum())
    diff = (ref_logp - got_logp).abs()
    bref = boundary_reference if boundary_reference is not None else reference
    drift = first_drift(bref["boundaries"], candidate["boundaries"], **localize)
    return {
        "tokens": int(ref_logp.numel()),
        "logp_mismatched_tokens": mism,
        "lse_mismatched_tokens": lse_mism,
        "logp_max_abs_diff": float(diff.max()) if diff.numel() else 0.0,
        "boundaries": len(candidate["boundaries"]),
        "bitwise_equal": mism == 0 and lse_mism == 0 and drift is None,
        "first_drift": drift,
    }


def payload_digests(payload: dict[str, Any]) -> dict[str, Any]:
    """Small JSON digest of a reference payload (published next to the .pt)."""

    def sha(t: torch.Tensor) -> str:
        return hashlib.sha256(t.cpu().contiguous().numpy().tobytes()).hexdigest()

    return {
        "selected_logp_sha256": sha(payload["selected_logp"].view(torch.int32)),
        "lse_sha256": sha(payload["lse"].view(torch.int32)),
        "boundaries": [
            {"layer": r.layer, "op": r.op, "placement": r.placement, "digest": r.digest()}
            for r in payload["boundaries"]
        ],
    }


# ---------------------------------------------------------------------------
# Cell plan
# ---------------------------------------------------------------------------

FIXTURE_4L = "k31_4layer_kda_dsa_moe"
FIXTURE_13L = "k31_13layer_attnres_boundary_moe"
#: SP cells: the item 31 fixtures without routed experts (item 35's chain has none).
SP_FIXTURE_4L = "k31_4layer_kda_dsa"
SP_FIXTURE_13L = "k31_13layer_attnres_boundary"
#: Item 35's TP1 chain on the reference rank: the boundary reference of the SP cells.
ITEM35_REFERENCE_CASE = CellCase("item35_tp1_reference", chain="item35")


@dataclass(frozen=True)
class CellSpec:
    fixture: str
    layout: K31Layout
    placement: str = "contiguous"
    case: CellCase = STRICT
    tp_transport: str = "auto"
    repeats: int = 1
    disagree: bool = False  # negative control: one rank announces another layout

    @property
    def cell_id(self) -> str:
        parts = [self.fixture, self.layout.name, self.placement, self.case.name]
        if self.tp_transport != "auto":
            parts.append(self.tp_transport)
        return "__".join(parts)

    @property
    def strict(self) -> bool:
        return self.case.strict and not self.disagree

    @property
    def chain(self) -> str:
        return "item35" if self.layout.sp > 1 else self.case.chain


REFERENCE_LAYOUT = K31Layout()


def _L(tp=1, pp=1, cp=1, ep=1, sp=1) -> K31Layout:  # noqa: N802 - table shorthand
    return K31Layout(tp=tp, pp=pp, cp=cp, ep=ep, sp=sp)


def default_cells(world: int, local_world: int, *, sm90_plan: bool = False) -> list[CellSpec]:
    """The matrix for 1, 2 or 4 homogeneous nodes (``world = nodes * local_world``).

    8 GPUs per node is the main plan; 4 GPUs per node (e.g. 2 x 4 H100) has its own,
    smaller plan with the same kinds of cells and controls. ``sm90_plan`` keeps the cells
    of this module's chain (the SP cells run item 35's chain with the portable DSA, so they
    are left out together with the item 35 cross-check and the SP control).
    """

    cells = _default_cells(world, local_world)
    if sm90_plan:
        sp = (SP_FIXTURE_4L, SP_FIXTURE_13L)
        cells = [c for c in cells if c.fixture not in sp and c.case.chain != "item35"]
        # The DSA layer (layer 3) has no TP reduction on this path: one rank's copy of
        # the replicated o_proj is corrupted (one exponent bit), and the drift must show.
        layout = _L(tp=2) if world < 8 else _L(tp=8)
        fault = FaultSpec(layer=3, weight="o_proj", logical_rank=logical_rank(
            layout, world, tp=1, cp=0, dp=0, pp=0))  # fmt: skip
        cells.append(
            CellSpec(FIXTURE_4L, layout, case=CellCase("nc_dsa_oproj_bitflip", fault=fault))
        )
    return cells


def _default_cells(world: int, local_world: int) -> list[CellSpec]:
    if local_world == 4:
        return _cells_4gpu_nodes(world)
    if local_world != 8:
        raise MeshError("plan_needs_4_or_8_gpus_per_node", f"local world {local_world}")
    nodes = world // local_world
    cells: list[CellSpec] = []
    both = (FIXTURE_4L, FIXTURE_13L)

    def add(layouts, fixtures=both, **kw):
        for fixture in fixtures:
            for layout in layouts:
                cells.append(CellSpec(fixture, layout, **kw))

    add([REFERENCE_LAYOUT], repeats=2)
    sp_both = (SP_FIXTURE_4L, SP_FIXTURE_13L)
    add([REFERENCE_LAYOUT], fixtures=sp_both, repeats=2)
    add([REFERENCE_LAYOUT], fixtures=sp_both, case=ITEM35_REFERENCE_CASE)
    sp_fault = CellCase("nc_sp_fault_rs_row", chain="item35", sp_case="nc_fault_rs_row")
    if nodes == 1:
        add([_L(tp=2, sp=2), _L(tp=4, sp=4), _L(tp=8, sp=8), _L(tp=4, pp=2, sp=4),
             _L(tp=2, pp=4, sp=2)], fixtures=sp_both)  # fmt: skip
        for placement in ("reverse_local", "shuffled"):
            add([_L(tp=8, sp=8), _L(tp=4, pp=2, sp=4)], fixtures=sp_both, placement=placement)
        cells.append(CellSpec(SP_FIXTURE_4L, _L(tp=8, sp=8), case=sp_fault))
    elif nodes == 2:
        add([_L(tp=8, pp=2, sp=8)], fixtures=sp_both)
        add([_L(tp=8, sp=8), _L(tp=4, pp=2, sp=4)], fixtures=sp_both,
            placement="round_robin_nodes")  # fmt: skip
        add([_L(tp=8, pp=2, sp=8)], fixtures=sp_both, placement="node_reversed")
        cells.append(CellSpec(SP_FIXTURE_4L, _L(tp=8, sp=8), placement="round_robin_nodes",
                              case=sp_fault))  # fmt: skip
    else:
        add([_L(tp=8, pp=4, sp=8)], fixtures=sp_both)
        add([_L(tp=8, pp=2, sp=8)], fixtures=sp_both, placement="round_robin_nodes")
        add([_L(tp=4, pp=4, sp=4)], fixtures=sp_both, placement="shuffled")
    if nodes == 1:
        add([_L(tp=2), _L(tp=4), _L(tp=8)])
        add([_L(pp=2), _L(pp=4)])
        add([_L(pp=8)], fixtures=(FIXTURE_13L,))
        add([_L(cp=2), _L(cp=4), _L(cp=8)])
        add([_L(ep=2), _L(ep=4), _L(ep=8)])
        mixed = [
            _L(tp=2, pp=2, ep=4),
            _L(tp=2, cp=2, ep=4),
            _L(tp=2, pp=2, cp=2, ep=2),
            _L(tp=4, pp=2, ep=4),
            _L(tp=2, ep=8),
            _L(pp=2, cp=2, ep=4),
            _L(tp=4, cp=2, ep=8),
        ]
        add(mixed)
        for placement in ("reverse_local", "shuffled"):
            add([_L(tp=2, pp=2, cp=2, ep=2), _L(tp=4, cp=2, ep=8)], placement=placement)
        fault = FaultSpec(layer=2, weight="o_proj", logical_rank=logical_rank(
            _L(tp=4, pp=2), world, tp=3, cp=0, dp=0, pp=1))  # fmt: skip
        nc = [
            CellSpec(FIXTURE_4L, _L(tp=4, pp=2), case=CellCase("nc_fault_bitflip", fault=fault)),
            CellSpec(FIXTURE_4L, _L(tp=8), case=CellCase("nc_nccl_reduce", reduce="nccl")),
            CellSpec(FIXTURE_4L, _L(pp=2), case=CellCase("nc_pp_wire_flip", pp_wire_flip=True)),
            CellSpec(
                FIXTURE_4L, _L(cp=2), case=CellCase("nc_cp_kda_zero_init", cp_kda="zero_init")
            ),
            CellSpec(FIXTURE_4L, _L(tp=2), case=CellCase("nc_layout_disagree"), disagree=True),
        ]
        cells.extend(nc)
    elif nodes == 2:
        add([_L(tp=8)])
        add([_L(tp=8), _L(tp=4)], placement="round_robin_nodes")
        add([_L(tp=8, pp=2, ep=8), _L(pp=2, ep=8)])
        add([_L(cp=2, ep=16), _L(tp=2, cp=8)])
        add([_L(cp=8)], placement="round_robin_nodes")
        add([_L(ep=16), _L(tp=2, ep=16), _L(tp=4, cp=2, ep=16), _L(tp=2, pp=2, cp=2, ep=8)])
        add([_L(tp=8, pp=2, ep=8)], placement="node_reversed")
        for placement in ("shuffled", "round_robin_nodes"):
            add([_L(tp=2, pp=2, cp=2, ep=8)], placement=placement)
        fault = FaultSpec(layer=2, weight="o_proj", logical_rank=logical_rank(
            _L(tp=8, pp=2), world, tp=7, cp=0, dp=0, pp=1))  # fmt: skip
        cells.extend([
            CellSpec(FIXTURE_4L, _L(tp=8, pp=2), case=CellCase("nc_fault_bitflip", fault=fault)),
            CellSpec(FIXTURE_4L, _L(tp=8), placement="round_robin_nodes",
                     case=CellCase("nc_nccl_reduce", reduce="nccl")),
            CellSpec(FIXTURE_4L, _L(tp=8, pp=2),
                     case=CellCase("nc_pp_wire_flip", pp_wire_flip=True)),
            CellSpec(FIXTURE_4L, _L(cp=8), placement="round_robin_nodes",
                     case=CellCase("nc_cp_kda_zero_init", cp_kda="zero_init")),
        ])  # fmt: skip
    else:
        add([_L(ep=32), _L(tp=2, cp=4, ep=32), _L(tp=8, pp=4, ep=8), _L(tp=4, pp=2, cp=2, ep=16)])
        add([_L(tp=8, pp=2, cp=2, ep=16)])
        add([_L(tp=8), _L(cp=8)], placement="round_robin_nodes")
        add([_L(tp=8, pp=4, ep=8)], placement="node_reversed")
        add([_L(tp=4, pp=2, cp=2, ep=16)], placement="shuffled")
        fault = FaultSpec(layer=3, weight="o_proj", logical_rank=logical_rank(
            _L(tp=8, pp=4), world, tp=5, cp=0, dp=0, pp=3))  # fmt: skip
        cells.append(
            CellSpec(FIXTURE_4L, _L(tp=8, pp=4), case=CellCase("nc_fault_bitflip", fault=fault))
        )
    return cells


def _cells_4gpu_nodes(world: int) -> list[CellSpec]:
    """The plan for 1 or 2 nodes with 4 GPUs each (world 4 or 8)."""

    nodes = world // 4
    if nodes not in (1, 2) or world % 4:
        raise MeshError(
            "plan_4gpu_nodes", f"4-GPU-node plan covers 1 or 2 nodes, not {world} ranks"
        )
    cells: list[CellSpec] = []
    both = (FIXTURE_4L, FIXTURE_13L)
    sp_both = (SP_FIXTURE_4L, SP_FIXTURE_13L)

    def add(layouts, fixtures=both, **kw):
        for fixture in fixtures:
            for layout in layouts:
                cells.append(CellSpec(fixture, layout, **kw))

    add([REFERENCE_LAYOUT], repeats=2)
    add([REFERENCE_LAYOUT], fixtures=sp_both, repeats=2)
    add([REFERENCE_LAYOUT], fixtures=sp_both, case=ITEM35_REFERENCE_CASE)
    sp_fault = CellCase("nc_sp_fault_rs_row", chain="item35", sp_case="nc_fault_rs_row")
    if nodes == 1:
        add([_L(tp=2), _L(tp=4), _L(pp=2), _L(pp=4), _L(cp=2), _L(cp=4), _L(ep=2), _L(ep=4)])
        add([_L(tp=2, pp=2, ep=2), _L(tp=2, cp=2, ep=4), _L(pp=2, cp=2, ep=2), _L(tp=2, ep=4)])
        for placement in ("reverse_local", "shuffled"):
            add([_L(tp=2, cp=2, ep=4), _L(tp=2, pp=2, ep=2)], placement=placement)
        add([_L(tp=2, sp=2), _L(tp=4, sp=4), _L(tp=2, pp=2, sp=2)], fixtures=sp_both)
        add([_L(tp=4, sp=4)], fixtures=sp_both, placement="reverse_local")
        add([_L(tp=2, pp=2, sp=2)], fixtures=sp_both, placement="shuffled")
        fault = FaultSpec(layer=2, weight="o_proj", logical_rank=logical_rank(
            _L(tp=2, pp=2), world, tp=1, cp=0, dp=0, pp=1))  # fmt: skip
        cells.extend([
            CellSpec(FIXTURE_4L, _L(tp=2, pp=2), case=CellCase("nc_fault_bitflip", fault=fault)),
            CellSpec(FIXTURE_4L, _L(tp=4), case=CellCase("nc_nccl_reduce", reduce="nccl")),
            CellSpec(FIXTURE_4L, _L(pp=2), case=CellCase("nc_pp_wire_flip", pp_wire_flip=True)),
            CellSpec(FIXTURE_4L, _L(cp=2),
                     case=CellCase("nc_cp_kda_zero_init", cp_kda="zero_init")),
            CellSpec(FIXTURE_4L, _L(tp=2), case=CellCase("nc_layout_disagree"), disagree=True),
            CellSpec(SP_FIXTURE_4L, _L(tp=4, sp=4), case=sp_fault),
        ])  # fmt: skip
    else:
        add([_L(tp=8), _L(cp=8), _L(ep=8)])
        add([_L(tp=4), _L(cp=4)], placement="round_robin_nodes")
        add([_L(tp=4, pp=2, ep=4), _L(pp=2, ep=4), _L(cp=2, ep=8), _L(tp=2, cp=4)])
        add([_L(tp=2, pp=2, cp=2, ep=4)])
        add([_L(tp=4, pp=2, ep=4)], placement="node_reversed")
        for placement in ("shuffled", "round_robin_nodes"):
            add([_L(tp=2, pp=2, cp=2, ep=4)], placement=placement)
        add([_L(tp=4, pp=2, sp=4), _L(tp=8, sp=8)], fixtures=sp_both)
        add([_L(tp=4, sp=4)], fixtures=sp_both, placement="round_robin_nodes")
        add([_L(tp=4, pp=2, sp=4)], fixtures=sp_both, placement="node_reversed")
        fault = FaultSpec(layer=2, weight="o_proj", logical_rank=logical_rank(
            _L(tp=4, pp=2), world, tp=3, cp=0, dp=0, pp=1))  # fmt: skip
        cells.extend([
            CellSpec(FIXTURE_4L, _L(tp=4, pp=2), case=CellCase("nc_fault_bitflip", fault=fault)),
            CellSpec(FIXTURE_4L, _L(tp=8), case=CellCase("nc_nccl_reduce", reduce="nccl")),
            CellSpec(FIXTURE_4L, _L(tp=4, pp=2),
                     case=CellCase("nc_pp_wire_flip", pp_wire_flip=True)),
            CellSpec(FIXTURE_4L, _L(cp=4), placement="round_robin_nodes",
                     case=CellCase("nc_cp_kda_zero_init", cp_kda="zero_init")),
            CellSpec(SP_FIXTURE_4L, _L(tp=4, sp=4), placement="round_robin_nodes",
                     case=sp_fault),
        ])  # fmt: skip
    return cells


def rejected_layouts(world: int, local_world: int) -> list[dict[str, Any]]:
    """Unsupported combinations, each rejected fail-closed with its code."""

    probes: list[tuple[str, K31Layout, str, str]] = [
        (FIXTURE_4L, _L(tp=3), "contiguous", "auto"),
        (FIXTURE_4L, _L(tp=16), "contiguous", "auto"),
        (FIXTURE_4L, _L(ep=64), "contiguous", "auto"),
        (FIXTURE_4L, _L(ep=3), "contiguous", "auto"),
        (FIXTURE_4L, _L(cp=16), "contiguous", "auto"),
        (FIXTURE_4L, _L(cp=3), "contiguous", "auto"),
        (FIXTURE_4L, _L(pp=8), "contiguous", "auto"),
        (FIXTURE_4L, K31Layout(pp=2, pp_policy="block_aligned"), "contiguous", "auto"),
        (FIXTURE_4L, _L(pp=2, ep=world), "contiguous", "auto"),
        (FIXTURE_4L, _L(tp=2, sp=2), "contiguous", "auto"),
        (SP_FIXTURE_4L, _L(tp=4, sp=2), "contiguous", "auto"),
        (SP_FIXTURE_4L, _L(tp=2, cp=2, sp=2), "contiguous", "auto"),
        ("k31_4layer_kda_dsa", _L(ep=2), "contiguous", "auto"),
        (
            (FIXTURE_4L, _L(tp=8, pp=4), "contiguous", "auto")
            if world < 32
            else (FIXTURE_4L, _L(tp=8, pp=8), "contiguous", "auto")
        ),
    ]
    if world > local_world:
        probes.append((FIXTURE_4L, _L(tp=8), "round_robin_nodes", "ipc"))
    else:
        probes.append((FIXTURE_4L, _L(tp=2), "round_robin_nodes", "auto"))
    out = []
    for fixture, layout, placement_name, transport in probes:
        entry = {"fixture": fixture, "layout": asdict(layout), "placement": placement_name,
                 "tp_transport": transport}  # fmt: skip
        try:
            placement = make_placement(placement_name, world, local_world, layout=layout)
            validate_layout(layout, fixture, world, local_world, placement,
                            tp_transport=transport)  # fmt: skip
            entry["result"] = "ACCEPTED (unexpected)"
        except MeshError as exc:
            entry["result"] = "rejected"
            entry["code"] = exc.code
            entry["reason"] = str(exc)
        except tpm.TPMatrixError as exc:
            entry["result"] = "rejected"
            entry["code"] = "tp_geometry"
            entry["reason"] = str(exc)
        out.append(entry)
    return out


def manifest() -> dict[str, Any]:
    return {
        "schema": MULTINODE_MATRIX_SCHEMA_VERSION,
        "contract": CONTRACT,
        "supported": {
            "tp": list(SUPPORTED_TP),
            "pp": list(SUPPORTED_PP),
            "cp": list(SUPPORTED_CP),
            "ep": list(SUPPORTED_EP),
            "sp": list(SUPPORTED_SP),
        },
        "placements": list(PLACEMENTS),
        "tp_transports": list(TP_TRANSPORTS),
        "comm_orders": dict(COMM_ORDERS),
        "kernels": dict(KERNEL_IDS),
        "kernel_profile": dict(KERNEL_PROFILE),
        "fixtures": {k: dict(v) for k, v in FIXTURES.items()},
        "stage_map_vs_977_93_layers": [stage_map_vs_977(pp) for pp in (2, 4, 8)],
        "pending": {
            "sp_x_routed_ep": "item 35's EP family (#984 latent MoE layer on the SP group) is "
            "qualified by item 35 on 1-2 nodes; it is not composed with this chain's shared + "
            "routed MLP (rejected: sp_with_routed_experts_not_composed)",
            "full_checkpoint": "93-layer real-checkpoint cells follow item 29 (unclaimed)",
            "cp_query_sharded_dsa": "needs an M-invariant DSA attention; strict #956/#957 are "
            "SM90-only (H100 runbook)",
        },
    }


def stable_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, default=str)


__all__ = [
    "CONTRACT",
    "COMM_ORDERS",
    "FIXTURES",
    "MULTINODE_MATRIX_SCHEMA_VERSION",
    "PLACEMENTS",
    "STRICT",
    "CellCase",
    "CellSpec",
    "FaultSpec",
    "K31Layout",
    "LayoutRecorder",
    "LayoutTPContext",
    "MeshCoords",
    "MeshError",
    "MeshGroups",
    "Placement",
    "RankMesh",
    "StageResult",
    "build_cp_state",
    "compare_cell",
    "cp_rank_token_ids",
    "default_cells",
    "rejected_layouts",
    "even_split_93",
    "first_drift",
    "fixture_spec",
    "layout_agreement_digest",
    "logical_coords",
    "logical_rank",
    "make_placement",
    "make_tracer",
    "manifest",
    "mesh_groups",
    "payload_digests",
    "relay_schedule",
    "resolve_stage_map",
    "run_layout_chain",
    "run_sp_layout_chain",
    "spans_nodes",
    "stage_map_vs_977",
    "token_owner",
    "validate_layout",
    "zigzag_owner",
]
