# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 sequence parallelism on the qualified TP/PP/EP layouts (RFC #924 item 35).

Sequence parallelism (SP) runs on the TP group of item 31 (SP size = TP size). Between two TP
regions the residual stream is sharded along the token axis: rank ``r`` of a TP group of size
``n`` holds rows ``[r * T / n, (r + 1) * T / n)`` of every residual-stream tensor (rank-major,
contiguous, across packed-sequence boundaries). ``SP_PLACEMENT`` lists every tensor family.

Where the collectives sit (``sp_comm_schedule``)::

    h, blocks (SP shard)  --AttnRes mix, RMSNorm (rows)-->  all-gather (rank order)
        --> KDA / DSA (TP region, heads sharded, item 31) --> o_proj partial [T, H]
        --> reduce-scatter --> + prefix (SP shard)
        --> AttnRes mix, RMSNorm, MoE router (rows) --> all-gather
        --> dense / shared-expert MLP (TP region) --> down partial --> reduce-scatter --> + prefix
    final: AttnRes mix, RMSNorm on the shard --> all-gather --> lm_head (vocab-parallel)
        --> WS2 selected logp (64 global vocab tiles, item 31)

Reduction order (``SP_REDUCTION_ORDER``):

* reduce-scatter = NCCL all-to-all (transport only) + the rank-ascending balanced tree with an
  FP32 add and a BF16 rounding at every node. That is the arithmetic of item 31's IPC fixed-tree
  all-reduce (``software_fixed_tree``, checked bit for bit against the collective), so the
  received rows are exactly the rows of the TP all-reduce, and those equal TP1's whole-K tree.
* the residual add follows the reduction (``prefix + RS(partial)``, FP32 add, one rounding);
  it is never folded into the tree.
* RMSNorm, AttnRes and the router are row-local kernels; a row's bytes must not depend on the
  number of rows a rank holds. The matrix checks this on every boundary.
* the selected-token logp path gathers the normed shard before ``lm_head``, so the vocab tiles
  and their merge order are item 31's, independent of SP.

Composition with the other qualified layouts:

* PP (item 33): every stage is a TP-SP group; a stage boundary hands over the SP shard of
  ``hidden [T/n, H]`` and ``block_residual [T/n, k, H]`` from sp_rank ``r`` of stage ``s`` to
  sp_rank ``r`` of stage ``s + 1``. Both ends must declare the same SP layout
  (``pp_wire_problems``).
* EP (item 32): the routed experts of a MoE layer run through #984's EP layer on the same group
  (EP = TP = SP); each rank routes and dispatches its own SP shard (global token base
  ``r * T / n``). #984 is token-split invariant, so no extra collective is needed.
* CP (item 34): not qualified. #976 provides the CP DSA index merge and KDA state handoff
  kernels, not a CP chain; SP x CP fails closed (``sp_cp_layout`` only checks that the token
  maps compose).

Unsupported combinations fail closed in ``validate_sp_layout`` (``SPLayoutError.code``).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from rl_engine.validation.distributed import k31_tp_matrix as tpm

SP_MATRIX_SCHEMA_VERSION = "rlkernel.k31.sp_matrix.v1"
#: SP runs on an item-31 TP group, so its sizes are the qualified TP sizes above 1.
SUPPORTED_SP_SIZES = (2, 4, 8)
#: Item 33 qualified PP2/PP4/PP8 (one node and two nodes).
SUPPORTED_PP_SIZES = (1, 2, 4, 8)
FAMILIES = ("core", "ep")

SP_PLACEMENT: dict[str, str] = {
    "residual_stream.hidden": "sequence_sharded(rows T/n, rank-major)",
    "residual_stream.prefix": "sequence_sharded",
    "attn_res.block_residual": "sequence_sharded([T/n, k, H])",
    "attn_res.mix": "sequence_sharded(row-local kernel)",
    "norm.input_layernorm/post_attention_layernorm/final": "sequence_sharded(row-local kernel)",
    "tp_region.entry": "all_gather(tokens, rank order) before q/k/v, indexer, gate/up, lm_head",
    "kda/dsa/mlp internals": "item 31 TP placement on the gathered rows",
    "tp_region.exit": "reduce_scatter(tokens) = all_to_all + fixed tree (rank asc)",
    "moe.router": "sequence_sharded(row-local kernel)",
    "moe.routed_experts": "EP dispatch from the SP shard (item 32, EP = SP group)",
    "selected_logp": "normed shard -> all_gather -> vocab-parallel 64 global tiles",
    "pp.handoff": "SP shard of hidden + block_residual, same sp_rank on adjacent stages",
}

SP_REDUCTION_ORDER: dict[str, str] = {
    "reduce_scatter": "fixed_tree_fp32_rank_asc (FP32 add, BF16 round per node)",
    "residual_add": "after the reduce-scatter: BF16(FP32(prefix) + FP32(rs_out))",
    "rmsnorm": "row-local, rlk_cuda_strict_rmsnorm_rows on the shard",
    "attn_res": "row-local, rlk_k31_attn_res_cuda_v1 on the shard",
    "router": "row-local, rlk_k31_router_fma_v1 on the shard",
    "selected_logp": "all_gather then item 31 global 64-tile vocab-parallel merge",
    "pp_handoff": "point-to-point, same sp_rank, no arithmetic",
}

#: ``nccl`` = ``torch.distributed.reduce_scatter_tensor`` on the TP group, the call behind
#: Megatron-Core's ``reduce_scatter_to_sequence_parallel_region``. ``fp32_tree_975`` = #975's
#: fixed tree on the gathered partials: one FP32 tree, one rounding (:func:`fp32_tree`).
#: ``rotated_tree`` = the fixed tree starting at the receiving rank (ring-like order).
RS_IMPLS = ("fixed_tree", "rotated_tree", "nccl", "fp32_tree_975")
RESIDUAL_MODES = ("after_reduce", "fused_into_reduce")
NORM_MODES = ("strict_rows", "split_by_sp")

COMM_ORDER = {
    "reduce_scatter": "fixed_tree_fp32_rank_asc",
    "all_gather": "rank_ordered_all_gather",
    "pp_handoff": "pp_stage_p2p_ordered",
}

#: Fault control: flip one bit of one row of one rank's reduce-scatter output.
FAULT_RS_CALL = 2  # third reduce-scatter of a chain: layer 1 KDA o_proj
FAULT_LOCAL_ROW = 7


class SPLayoutError(ValueError):
    """Fail-closed error for an unsupported SP layout (``code`` names the rule)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


# ---------------------------------------------------------------------------
# Layout validation
# ---------------------------------------------------------------------------


def validate_sp_layout(
    geometry: tpm.K31TPGeometry,
    *,
    tokens: int,
    num_layers: int,
    tp: int,
    sp: bool,
    pp: int = 1,
    ep: int = 1,
    cp: int = 1,
    local_world: int | None = None,
) -> dict[str, Any]:
    """Accept only SP layouts built from qualified item 31-33 configs; raise otherwise."""

    try:
        checks = geometry.validate_tp(tp)
    except tpm.TPMatrixError as exc:
        raise SPLayoutError("tp_not_qualified", str(exc)) from exc
    if sp and tp == 1:
        raise SPLayoutError("sp_requires_tp", "sequence parallelism needs a TP group (tp > 1)")
    if local_world is not None and tp > local_world:
        raise SPLayoutError(
            "tp_group_crosses_node",
            f"TP/SP group of {tp} exceeds {local_world} GPUs per node; item 31 qualifies TP "
            "groups inside one node",
        )
    if cp > 1:
        raise SPLayoutError(
            "sp_cp_not_qualified" if sp else "cp_not_in_harness",
            "CP is not qualified here: #976 (item 34) provides the CP DSA index merge and KDA "
            "state handoff kernels, not a CP chain",
        )
    if pp not in SUPPORTED_PP_SIZES:
        raise SPLayoutError("pp_not_qualified", f"PP={pp}; qualified: {SUPPORTED_PP_SIZES}")
    if pp > num_layers:
        raise SPLayoutError("pp_exceeds_layers", f"PP={pp} > {num_layers} layers")
    if ep > 1:
        if not sp:
            raise SPLayoutError(
                "ep_needs_sp_token_layout",
                "EP dispatch needs distinct tokens per rank; without SP the TP ranks hold the "
                "same tokens",
            )
        if ep != tp:
            raise SPLayoutError(
                "ep_must_equal_sp_group", f"EP={ep} must equal the SP group size {tp}"
            )
        if geometry.hidden != 7168:
            raise SPLayoutError(
                "ep_needs_full_geometry", "the #984 EP layer is built for hidden 7168"
            )
    if sp:
        if tp not in SUPPORTED_SP_SIZES:
            raise SPLayoutError("sp_not_qualified", f"SP={tp}; qualified: {SUPPORTED_SP_SIZES}")
        if tokens % tp:
            raise SPLayoutError(
                "sp_tokens_not_divisible", f"T={tokens} does not split into {tp} equal shards"
            )
        checks["sp_rows_per_rank"] = tokens // tp
    return checks


def sp_cp_layout(cu_seqlens: list[int], cp: int, tp: int) -> dict[str, Any]:
    """Token ownership of SP inside #976's CP zigzag shards (layout only, no compute).

    For every CP rank the #976 zigzag map gives the CP-local rows (with pad rows); SP would split
    those rows into ``tp`` contiguous shards. Returns whether every real token is owned exactly
    once. SP x CP cells still fail closed in :func:`validate_sp_layout`.
    """

    from rl_engine.distributed.k31_cp_dsa import cp_zigzag_index_map_ref

    cu = torch.tensor(cu_seqlens, dtype=torch.int32)
    owner: dict[int, tuple[int, int]] = {}
    duplicate = 0
    local_rows = []
    divisible = True
    for c in range(cp):
        ids = cp_zigzag_index_map_ref(cu, cp, c).global_token_ids.tolist()
        local_rows.append(len(ids))
        if len(ids) % tp:
            divisible = False
            continue
        per = len(ids) // tp
        for s in range(tp):
            for gid in ids[s * per : (s + 1) * per]:
                if gid < 0:
                    continue
                if gid in owner:
                    duplicate += 1
                owner[gid] = (c, s)
    total = int(cu_seqlens[-1])
    return {
        "cp": cp,
        "sp": tp,
        "cp_local_rows": local_rows,
        "sp_divisible": divisible,
        "owned_tokens": len(owner),
        "total_tokens": total,
        "duplicates": duplicate,
        "exact_cover": divisible and duplicate == 0 and len(owner) == total,
    }


# ---------------------------------------------------------------------------
# Cases and context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SPCase:
    """One SP cell configuration (strict, a negative control, or a prior-art collective)."""

    name: str = "strict"
    reduce_scatter: str = "fixed_tree"
    residual: str = "after_reduce"
    norm: str = "strict_rows"
    logp: str = "global_tile"
    fault_row: bool = False

    def __post_init__(self) -> None:
        if self.reduce_scatter not in RS_IMPLS:
            raise SPLayoutError("bad_case", f"reduce_scatter must be one of {RS_IMPLS}")
        if self.residual not in RESIDUAL_MODES:
            raise SPLayoutError("bad_case", f"residual must be one of {RESIDUAL_MODES}")
        if self.norm not in NORM_MODES:
            raise SPLayoutError("bad_case", f"norm must be one of {NORM_MODES}")
        if self.logp not in tpm.LOGP_IMPLS:
            raise SPLayoutError("bad_case", f"logp must be one of {tpm.LOGP_IMPLS}")

    @property
    def strict(self) -> bool:
        return (
            self.reduce_scatter == "fixed_tree"
            and self.residual == "after_reduce"
            and self.norm == "strict_rows"
            and self.logp == "global_tile"
            and not self.fault_row
        )

    def tp_case(self) -> tpm.TPCase:
        return tpm.TPCase(name=self.name, logp=self.logp)


STRICT_SP_CASE = SPCase()
SP_NEGATIVE_CONTROLS: tuple[SPCase, ...] = (
    SPCase(name="nc_rs_rotated", reduce_scatter="rotated_tree"),
    SPCase(name="nc_residual_fused", residual="fused_into_reduce"),
    SPCase(name="nc_norm_split", norm="split_by_sp"),
    SPCase(name="nc_rank_lse", logp="rank_lse"),
    SPCase(name="nc_fault_rs_row", fault_row=True),
)
SP_PRIOR_ART_CASES: tuple[SPCase, ...] = (
    SPCase(name="pa_nccl_rs", reduce_scatter="nccl"),
    SPCase(name="pa_975_fp32_tree", reduce_scatter="fp32_tree_975"),
)
ALL_SP_CASES = {c.name: c for c in (STRICT_SP_CASE,) + SP_NEGATIVE_CONTROLS + SP_PRIOR_ART_CASES}


def fp32_tree(parts: list[torch.Tensor]) -> torch.Tensor:
    """Pairwise FP32 tree over the partials in rank order, rounded once to their dtype."""
    cur = [p.float() for p in parts]
    while len(cur) > 1:
        pairs = [a + b for a, b in zip(cur[::2], cur[1::2], strict=False)]
        cur = pairs + cur[len(pairs) * 2 :]
    return cur[0].to(parts[0].dtype)


@dataclass
class SPContext(tpm.TPContext):
    """Item 31 TP context plus sequence parallelism.

    With ``sequence_parallel`` the TP-region exit becomes a reduce-scatter: the inherited
    ``all_reduce`` (called by item 31's row-parallel GEMMs) returns this rank's token shard of
    the reduced tensor instead of the whole tensor.
    """

    sequence_parallel: bool = False
    sp_case: SPCase = STRICT_SP_CASE
    rs_calls: int = 0
    _residual: torch.Tensor | None = None
    _fused: bool = False
    _fused_plain: torch.Tensor | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sequence_parallel and self.tp_size == 1:
            raise SPLayoutError("sp_requires_tp", "sequence parallelism needs tp > 1")

    # -- token shards --------------------------------------------------------
    def rows(self, tokens: int) -> tuple[int, int]:
        """``(first row, rows)`` of this rank's token shard (whole range without SP)."""

        if not self.sequence_parallel:
            return 0, tokens
        if tokens % self.tp_size:
            raise SPLayoutError("sp_tokens_not_divisible", f"T={tokens}, SP={self.tp_size}")
        per = tokens // self.tp_size
        return self.tp_rank * per, per

    def local_rows(self, x: torch.Tensor) -> torch.Tensor:
        start, per = self.rows(x.shape[0])
        return x[start : start + per].contiguous()

    def gather_rows(self, x_local: torch.Tensor) -> torch.Tensor:
        """All-gather the token shards in rank order (transport only)."""

        if not self.sequence_parallel:
            return x_local
        import torch.distributed as dist

        out = x_local.new_empty((x_local.shape[0] * self.tp_size,) + tuple(x_local.shape[1:]))
        dist.all_gather_into_tensor(out, x_local.contiguous(), group=self.group)
        return out

    # -- residual fusion (negative control only) ------------------------------
    def arm_residual(self, prefix: torch.Tensor | None) -> None:
        self._fused = False
        if (
            self.sequence_parallel
            and self.sp_case.residual == "fused_into_reduce"
            and prefix is not None
        ):
            self._residual = prefix

    def take_fused(self) -> torch.Tensor | None:
        """The plain reduction (without the residual) if the last reduce-scatter fused it."""

        strict = self._fused_plain if self._fused else None
        self._fused, self._residual, self._fused_plain = False, None, None
        return strict

    # -- TP-region exit -------------------------------------------------------
    def all_reduce(self, partial: torch.Tensor) -> torch.Tensor:
        if not self.sequence_parallel:
            return super().all_reduce(partial)
        return self.reduce_scatter(partial)

    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        """Reduce ``partial [T, ...]`` over the group and keep this rank's token shard."""

        import torch.distributed as dist

        n = self.tp_size
        if partial.shape[0] % n:
            raise SPLayoutError("sp_tokens_not_divisible", f"T={partial.shape[0]}, SP={n}")
        per = partial.shape[0] // n
        impl = self.sp_case.reduce_scatter
        call = self.rs_calls
        self.rs_calls += 1
        partial = partial.contiguous()
        if impl == "nccl":
            out = partial.new_empty((per,) + tuple(partial.shape[1:]))
            dist.reduce_scatter_tensor(out, partial, op=dist.ReduceOp.SUM, group=self.group)
            if self._residual is not None:
                self._fused_plain = out
                out = (self._residual.float() + out.float()).to(out.dtype)
                self._fused = True
                self._residual = None
        else:
            recv = torch.empty_like(partial)
            dist.all_to_all_single(recv, partial, group=self.group)
            parts = list(recv.view((n, per) + tuple(partial.shape[1:])).unbind(0))
            if self._residual is not None:
                # Negative control: the residual enters the tree as part of the first leaf.
                self._fused_plain = tpm.software_fixed_tree(parts)
                parts[0] = (self._residual.float() + parts[0].float()).to(parts[0].dtype)
                self._fused = True
                self._residual = None
            if impl == "fixed_tree":
                out = tpm.software_fixed_tree(parts)
            elif impl == "rotated_tree":
                r = self.tp_rank
                out = tpm.software_fixed_tree(parts[r:] + parts[:r])
            else:  # fp32_tree_975
                out = fp32_tree(parts)
        if self.sp_case.fault_row and call == FAULT_RS_CALL and self.tp_rank == n - 1:
            out = out.clone()
            out.view(torch.int16)[FAULT_LOCAL_ROW, 0] ^= 1
        return out


# ---------------------------------------------------------------------------
# Boundary records and first drift
# ---------------------------------------------------------------------------


@dataclass
class SPRecorder(tpm.BoundaryRecorder):
    """Item 31 recorder plus ``seq``: a token-sharded tensor recorded at full-row order."""

    def seq(self, layer: int, op: str, x_local: torch.Tensor) -> None:
        if not self.enabled:
            return
        ctx = self.ctx
        rows = x_local.reshape(x_local.shape[0], -1)
        fps = tpm._row_fingerprints(rows)
        if isinstance(ctx, SPContext) and ctx.sequence_parallel:
            fps = ctx.all_gather_rank_ordered(fps).reshape(-1)
            placement = "seq_sharded"
        else:
            placement = "replicated"
        self.records.append(tpm.BoundaryRecord(layer, op, placement, fps.cpu()))


#: Boundaries the SP chain records that item 31's chain does not.
SP_EXTRA_OPS = frozenset({"norm.input_layernorm", "norm.post_attention_layernorm"})


def sp_first_drift(
    reference: list[tpm.BoundaryRecord],
    candidate: list[tpm.BoundaryRecord],
    tp_size: int,
    rows_per_rank: int | None,
) -> dict[str, Any] | None:
    """Item 31 first drift plus the owning SP rank of the first drifted row."""

    drift = tpm.first_drift(reference, candidate, tp_size)
    if drift is None or drift.get("kind") != "value_drift":
        return drift
    got = candidate[drift["index"]]
    if got.placement == "seq_sharded" and rows_per_rank:
        drift["placement"] = "seq_sharded"
        drift["owner_sp_rank"] = int(drift["first_row"]) // rows_per_rank
        drift["local_row"] = int(drift["first_row"]) % rows_per_rank
    return drift


def strip_extra(records: list[tpm.BoundaryRecord]) -> list[tpm.BoundaryRecord]:
    return [r for r in records if r.op not in SP_EXTRA_OPS]


def sp_compare(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    tp_size: int,
    rows_per_rank: int | None,
) -> dict[str, Any]:
    """Bitwise comparison of two saved SP cell payloads (item 31 fields + SP owner)."""

    out = tpm.compare_to_reference(reference, candidate, tp_size)
    drift = sp_first_drift(reference["boundaries"], candidate["boundaries"], tp_size, rows_per_rank)
    out["first_drift"] = drift
    out["bitwise_equal"] = (
        out["logp_mismatched_tokens"] == 0 and out["lse_mismatched_tokens"] == 0 and drift is None
    )
    return out


# ---------------------------------------------------------------------------
# Row-local ops on the shard
# ---------------------------------------------------------------------------


def _norm(x: torch.Tensor, weight: torch.Tensor, eps: float, ctx: SPContext) -> torch.Tensor:
    if ctx.sp_case.norm == "strict_rows":
        return tpm._rmsnorm(x, weight, eps)
    # Negative control: the sum of squares split into SP-size hidden chunks, summed in order.
    chunks = ctx.tp_size if ctx.sequence_parallel else 1
    xf = x.float()
    width = x.shape[-1] // chunks
    ss = xf[..., :width].pow(2).sum(-1)
    for c in range(1, chunks):
        ss = ss + xf[..., c * width : (c + 1) * width].pow(2).sum(-1)
    inv = torch.rsqrt(ss / x.shape[-1] + eps)
    return (xf * inv[..., None] * weight).to(x.dtype)


def _add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.float() + b.float()).to(torch.bfloat16)


def _sp_router(x_local, layer, g: tpm.K31TPGeometry, bank, rec: SPRecorder) -> None:
    from rl_engine.contracts.operators.k31_router import K31RouterContract
    from rl_engine.ops.router.k31_router import k31_router_forward

    p = f"layers.{layer}.block_sparse_moe"
    weight = bank.full(f"{p}.gate", g.num_experts, g.hidden).float()
    bias = bank.vector(f"{p}.e_score_correction_bias", g.num_experts, offset=0.0, scale=0.05)
    with torch.no_grad():
        weights, ids, _ = k31_router_forward(
            x_local, weight, bias, K31RouterContract(hidden_size=g.hidden)
        )
    rec.seq(layer, "moe.router_ids", ids)
    rec.seq(layer, "moe.router_weights", weights)


def _sp_mlp(x_local, layer, kind, g: tpm.K31TPGeometry, ctx: SPContext, bank, rec) -> torch.Tensor:
    """Item 31 MLP with the router on the shard and the TP region on the gathered rows."""

    from rl_engine.ops.activation.situ_glu import situ_glu

    if kind == "dense":
        p, inter = f"layers.{layer}.mlp", g.dense_intermediate
    else:
        p, inter = f"layers.{layer}.block_sparse_moe.shared_experts", g.shared_intermediate
        _sp_router(x_local, layer, g, bank, rec)
    x = ctx.gather_rows(x_local)
    gate = tpm._gemm(x, bank.rows(f"{p}.gate_proj", inter, g.hidden, ctx), ctx)
    up = tpm._gemm(x, bank.rows(f"{p}.up_proj", inter, g.hidden, ctx), ctx)
    act = situ_glu(
        torch.cat((gate, up), dim=-1).contiguous(),
        beta=g.situ_beta,
        linear_beta=g.situ_linear_beta,
        impl="cuda",
    )
    rec.sharded(layer, f"{kind}.situ_glu", act)
    return tpm._row_parallel(act, f"{p}.down_proj", g.hidden, inter, layer, ctx, bank, rec)


class SPExpertParallel:
    """#984's latent-MoE EP layer on the SP group: routed + shared latent experts per token."""

    def __init__(self, ctx: SPContext, *, ffn: int = 3072, vocab: int = 32768) -> None:
        from rl_engine.models.kimi_k31.moe_ep import (
            K31EPFixtureConfig,
            K31ExpertOwnership,
            K31LatentMoEEP,
            check_group_ownership,
        )

        self.ep_size = ctx.tp_size
        own = K31ExpertOwnership.contiguous(self.ep_size)
        group = ctx.group if self.ep_size > 1 else None
        if group is not None:
            check_group_ownership(own, group)
        self.layer = K31LatentMoEEP(
            K31EPFixtureConfig(ffn=ffn, vocab=vocab),
            own,
            ctx.tp_rank,
            group,
            layer_idx=1,
            backward=False,
        )

    def forward(self, x_local: torch.Tensor, token_base: int) -> Any:
        targets = torch.zeros(x_local.shape[0], dtype=torch.int64, device=x_local.device)
        return self.layer.forward(x_local.contiguous(), targets, token_base=token_base)


def _sp_moe_ep(x_local, layer, ctx: SPContext, ep: SPExpertParallel, rec, tokens) -> torch.Tensor:
    start, _ = ctx.rows(tokens)
    res = ep.forward(x_local, start)
    rec.seq(layer, "moe.router_ids", res.ids16)
    rec.seq(layer, "moe.router_weights", res.weights16)
    return res.out


# ---------------------------------------------------------------------------
# Pipeline link
# ---------------------------------------------------------------------------


@dataclass
class PPLink:
    """Point-to-point handoff of the SP shard between adjacent stages (same sp_rank)."""

    prev_rank: int | None
    next_rank: int | None
    entries_in: int
    entries_out: int
    sent_digest: str | None = None
    recv_digest: str | None = None

    @staticmethod
    def _digest(h: torch.Tensor, blocks: torch.Tensor) -> str:
        fps = torch.cat(
            (
                tpm._row_fingerprints(h.reshape(h.shape[0], -1)),
                tpm._row_fingerprints(blocks.reshape(blocks.shape[0], -1)),
            )
        )
        return hashlib.sha256(fps.cpu().numpy().tobytes()).hexdigest()[:16]

    def recv(self, rows: int, hidden: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        import torch.distributed as dist

        h = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        blocks = torch.empty(rows, self.entries_in, hidden, dtype=torch.bfloat16, device=device)
        dist.recv(h, src=self.prev_rank)
        dist.recv(blocks, src=self.prev_rank)
        self.recv_digest = self._digest(h, blocks)
        return h, blocks

    def send(self, h: torch.Tensor, blocks: torch.Tensor) -> None:
        import torch.distributed as dist

        if blocks.shape[1] != self.entries_out:
            raise SPLayoutError(
                "pp_entries_mismatch",
                f"sending {blocks.shape[1]} blocks, map says {self.entries_out}",
            )
        self.sent_digest = self._digest(h, blocks)
        dist.send(h.contiguous(), dst=self.next_rank)
        dist.send(blocks.contiguous(), dst=self.next_rank)


def pp_wire_spec(
    stage_lo: int,
    stage_hi: int,
    num_layers: int,
    entries_in: int,
    entries_out: int,
    rows: int,
    sp: bool,
    tp: int,
) -> dict[str, Any]:
    """What a stage sends and expects across its boundaries (agreed before the first send)."""

    return {
        "lo": stage_lo,
        "hi": stage_hi,
        "recv": (
            None if stage_lo == 0 else {"rows": rows, "entries": entries_in, "sp": sp, "tp": tp}
        ),
        "send": (
            None
            if stage_hi == num_layers
            else {"rows": rows, "entries": entries_out, "sp": sp, "tp": tp}
        ),
    }


def pp_wire_problems(specs: list[dict[str, Any]]) -> list[str]:
    """Mismatches between stage ``s``'s send and stage ``s + 1``'s receive declaration."""

    problems = []
    for s in range(len(specs) - 1):
        sent, want = specs[s]["send"], specs[s + 1]["recv"]
        if sent is None or want is None:
            problems.append(f"boundary {s}->{s + 1}: missing declaration")
        elif sent != want:
            problems.append(f"boundary {s}->{s + 1}: send {sent} != recv {want}")
        if specs[s]["hi"] != specs[s + 1]["lo"]:
            problems.append(f"boundary {s}->{s + 1}: layer gap")
    return problems


# ---------------------------------------------------------------------------
# Chain
# ---------------------------------------------------------------------------


@dataclass
class SPChainResult:
    selected_logp: torch.Tensor | None
    lse: torch.Tensor | None
    boundaries: list[tpm.BoundaryRecord]
    seconds: float
    layer_seconds: list[float]
    rs_calls: int = 0
    handoff: dict[str, str | None] = field(default_factory=dict)


def run_sp_chain(
    fixture: str,
    ctx: SPContext,
    *,
    base_seed: int = tpm.DEFAULT_BASE_SEED,
    record: bool = True,
    tracer: Any = None,
    stage: tuple[int, int] | None = None,
    link: PPLink | None = None,
    ep: SPExpertParallel | None = None,
) -> SPChainResult:
    """Run layers ``stage = [lo, hi)`` (all by default) of a fixture on this rank.

    Without SP and EP this is item 31's ``run_tp_chain`` plus two norm boundaries.
    """

    from rl_engine.contracts.operators.attn_res import AttnResContract
    from rl_engine.ops.norm.attn_res import attn_res_mix

    geometry, plan, cu, x_full, targets = tpm.fixture_inputs(fixture, base_seed)
    tokens = x_full.shape[0]
    lo, hi = stage if stage is not None else (0, len(plan))
    if not (0 <= lo < hi <= len(plan)):
        raise SPLayoutError("bad_stage", f"stage [{lo}, {hi}) of {len(plan)} layers")
    validate_sp_layout(
        geometry,
        tokens=tokens,
        num_layers=len(plan),
        tp=ctx.tp_size,
        sp=ctx.sequence_parallel,
        ep=ep.ep_size if ep is not None else 1,
    )
    if ep is not None and ep.ep_size != ctx.tp_size:
        raise SPLayoutError("ep_must_equal_sp_group", "EP layer built for another group size")
    if (lo > 0 or hi < len(plan)) and link is None:
        raise SPLayoutError("pp_needs_link", "a partial stage needs a PP link")
    bank = tpm.WeightBank(base_seed)
    rec = SPRecorder(ctx, enabled=record)
    cu_dev = torch.tensor(cu, dtype=torch.int32, device=x_full.device)
    contract = AttnResContract(hidden=geometry.hidden, eps=geometry.rms_eps)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ctx.rs_calls = 0
    _, rows = ctx.rows(tokens)

    def mix(prefix, blocks, name):
        norm = bank.vector(f"{name}.attn_res_norm", geometry.hidden, offset=1.0, scale=0.1)
        proj = bank.full(f"{name}.attn_res_query", 1, geometry.hidden, scale=0.1).reshape(-1)
        with torch.no_grad():
            return attn_res_mix(prefix, blocks.contiguous(), norm, proj, contract=contract)

    def nvec(name):
        return bank.vector(name, geometry.hidden, offset=1.0, scale=0.1)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    layer_seconds = []
    if lo == 0:
        h = ctx.local_rows(x_full)
        rec.seq(-1, "input_hidden", h)
        blocks = h.new_zeros(h.shape[0], 0, h.shape[1])
    else:
        assert link is not None
        h, blocks = link.recv(rows, geometry.hidden, x_full.device)
    for lp in plan[lo:hi]:
        tl = time.perf_counter()
        i = lp.layer
        prefix: torch.Tensor | None = h
        if blocks.shape[1] > 0:
            h = mix(prefix, blocks, f"layers.{i}.attn")
            rec.seq(i, "attn_res.attn_mix", h)
        if lp.attn_res_push:
            assert prefix is not None
            blocks = torch.cat((blocks, prefix.unsqueeze(1)), dim=1)
            prefix = None
        normed = _norm(h, nvec(f"layers.{i}.input_layernorm"), geometry.rms_eps, ctx)
        rec.seq(i, "norm.input_layernorm", normed)
        ctx.arm_residual(prefix)
        full = ctx.gather_rows(normed)
        if lp.attention == "kda":
            attn = tpm._kda_attention(full, i, cu, cu_dev, geometry, ctx, bank, rec)
        else:
            attn = tpm._dsa_attention(full, i, cu, geometry, ctx, bank, rec)
        plain = ctx.take_fused()
        rec.seq(i, f"{lp.attention}.o_proj_reduced", attn if plain is None else plain)
        prefix = attn if (prefix is None or plain is not None) else _add(prefix, attn)
        mlp_in = mix(prefix, blocks, f"layers.{i}.mlp")
        normed = _norm(mlp_in, nvec(f"layers.{i}.post_attention_layernorm"), geometry.rms_eps, ctx)
        rec.seq(i, "norm.post_attention_layernorm", normed)
        plain = None
        if lp.mlp == "moe_shared" and ep is not None:
            mlp = _sp_moe_ep(normed, i, ctx, ep, rec, tokens)
            name = "moe_ep"
        else:
            ctx.arm_residual(prefix)
            mlp = _sp_mlp(normed, i, lp.mlp, geometry, ctx, bank, rec)
            plain = ctx.take_fused()
            name = lp.mlp
        rec.seq(i, f"{name}.down_reduced", mlp if plain is None else plain)
        h = mlp if plain is not None else _add(prefix, mlp)
        rec.seq(i, "layer_out", h)
        if tracer is not None:
            tracer.record(
                step=0,
                layer_id=i,
                op_name=f"{lp.attention}+{name}",
                tensor=h,
                comm_order=(
                    COMM_ORDER["reduce_scatter"]
                    if ctx.sequence_parallel
                    else "fixed_tree_fp32_rank_asc"
                ),
                kernel_id=tpm.KERNEL_IDS[ctx.case.gemm],
            )
        torch.cuda.synchronize()
        layer_seconds.append(time.perf_counter() - tl)
    handoff: dict[str, str | None] = {}
    if hi < len(plan):
        assert link is not None
        link.send(h, blocks)
        torch.cuda.synchronize()
        handoff = {"sent": link.sent_digest, "recv": link.recv_digest}
        return SPChainResult(
            None, None, rec.records, time.perf_counter() - t0, layer_seconds, ctx.rs_calls, handoff
        )
    if link is not None:
        handoff = {"sent": None, "recv": link.recv_digest}
    out = mix(h, blocks, "output")
    out = _norm(out, nvec("norm"), geometry.rms_eps, ctx)
    rec.seq(-1, "final_norm", out)
    logp, lse = tpm._selected_logp(ctx.gather_rows(out), targets, geometry, ctx, bank, rec)
    rec.replicated(-1, "selected_logp", logp.float().view(-1, 1))
    torch.cuda.synchronize()
    return SPChainResult(
        logp.float(),
        lse.float(),
        rec.records,
        time.perf_counter() - t0,
        layer_seconds,
        ctx.rs_calls,
        handoff,
    )


# ---------------------------------------------------------------------------
# Communication schedule
# ---------------------------------------------------------------------------


def sp_comm_schedule(fixture: str, tp: int, sp: bool, *, ep: bool = False) -> dict[str, Any]:
    """Collectives per layer and bytes each rank sends (BF16), TP all-reduce vs SP AG + RS."""

    spec = tpm.FIXTURES[fixture]
    g = tpm.K31TPGeometry.reduced() if spec.get("reduced") else tpm.K31TPGeometry()
    plan = tpm.layer_plan(spec["num_layers"], g)
    tokens = sum(spec["seqlens"])
    full = tokens * g.hidden * 2
    shard = full // tp
    ops: list[dict[str, Any]] = []
    for lp in plan:
        regions = [lp.attention]
        if not (ep and lp.mlp == "moe_shared"):
            regions.append(lp.mlp)
        for region in regions:
            if sp:
                ops.append(
                    {
                        "layer": lp.layer,
                        "region": region,
                        "op": "all_gather",
                        "bytes": shard * (tp - 1),
                    }
                )
                ops.append(
                    {
                        "layer": lp.layer,
                        "region": region,
                        "op": "reduce_scatter",
                        "bytes": shard * (tp - 1),
                    }
                )
            else:
                # Ring all-reduce volume: 2 (n - 1) / n of the tensor per rank.
                ops.append(
                    {
                        "layer": lp.layer,
                        "region": region,
                        "op": "all_reduce",
                        "bytes": 2 * shard * (tp - 1),
                    }
                )
        if ep and lp.mlp == "moe_shared":
            ops.append({"layer": lp.layer, "region": "moe", "op": "ep_all_to_all", "bytes": None})
    if sp:
        ops.append(
            {"layer": -1, "region": "lm_head", "op": "all_gather", "bytes": shard * (tp - 1)}
        )
    return {
        "fixture": fixture,
        "tp": tp,
        "sp": sp,
        "tokens": tokens,
        "collectives": len(ops),
        "bytes_per_rank": sum(o["bytes"] or 0 for o in ops),
        "residual_bytes_per_rank": (shard if sp else full) * 2,  # h + prefix kept live
        "ops": ops,
    }


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SPCell:
    family: str
    fixture: str
    case: str
    tp: int
    sp: bool
    pp: int = 1
    pp_policy: str = "even_layers"

    @property
    def ep(self) -> int:
        return self.tp if self.family == "ep" else 1

    @property
    def group_size(self) -> int:
        return self.tp * self.pp

    @property
    def key(self) -> str:
        sp = "sp" if self.sp else "nosp"
        pp = f"pp{self.pp}{self.pp_policy[0]}" if self.pp > 1 else "pp1"
        return f"{self.family}__{self.fixture}__{self.case}__tp{self.tp}{sp}__{pp}"

    def reference(self) -> SPCell:
        return SPCell(self.family, self.fixture, "strict", 1, False)


FIXTURES_MAIN = ("k31_4layer_kda_dsa", "k31_13layer_attnres_boundary")


PRESETS = ("node1", "node2", "node1x4", "node2x4")


def preset_cells(preset: str, fixtures: tuple[str, ...] = FIXTURES_MAIN) -> list[SPCell]:
    """Cells of one launch.

    * ``node1``: one 8-GPU node; ``node2``: two 8-GPU nodes (PP stages cross the node boundary).
    * ``node1x4`` / ``node2x4``: the same questions on 4-GPU nodes (e.g. 4 x H100). SP groups
      must stay inside a node, so SP8 is not covered there; SP4 is the largest group and the
      first size where the reduce-scatter association (not just operand order) matters.
    """

    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    cells: list[SPCell] = []
    for fx in fixtures:
        if preset == "node1x4":
            cells.append(SPCell("core", fx, "strict", 1, False))
            for tp in (2, 4):
                cells.append(SPCell("core", fx, "strict", tp, False))
                cells.append(SPCell("core", fx, "strict", tp, True))
            for case in SP_NEGATIVE_CONTROLS + SP_PRIOR_ART_CASES:
                for tp in (2, 4):
                    cells.append(SPCell("core", fx, case.name, tp, True))
            cells.append(SPCell("core", fx, "strict", 2, True, pp=2))
            cells.append(SPCell("ep", fx, "strict", 1, False))
            for tp in (2, 4):
                cells.append(SPCell("ep", fx, "strict", tp, True))
            cells.append(SPCell("ep", fx, "strict", 2, True, pp=2))
        elif preset == "node2x4":
            cells.append(SPCell("core", fx, "strict", 1, False))
            cells.append(SPCell("core", fx, "strict", 4, True))
            cells.append(SPCell("core", fx, "strict", 4, True, pp=2))
            cells.append(SPCell("core", fx, "strict", 2, True, pp=4))
            cells.append(SPCell("ep", fx, "strict", 1, False))
            cells.append(SPCell("ep", fx, "strict", 4, True, pp=2))
        elif preset == "node1":
            cells.append(SPCell("core", fx, "strict", 1, False))
            for tp in (2, 4, 8):
                cells.append(SPCell("core", fx, "strict", tp, False))
                cells.append(SPCell("core", fx, "strict", tp, True))
            for case in SP_NEGATIVE_CONTROLS + SP_PRIOR_ART_CASES:
                for tp in (2, 8):
                    cells.append(SPCell("core", fx, case.name, tp, True))
            cells.append(SPCell("core", fx, "strict", 4, True, pp=2))
            cells.append(SPCell("core", fx, "strict", 2, True, pp=4))
            cells.append(SPCell("ep", fx, "strict", 1, False))
            for tp in (2, 4, 8):
                cells.append(SPCell("ep", fx, "strict", tp, True))
            cells.append(SPCell("ep", fx, "strict", 4, True, pp=2))
        else:
            cells.append(SPCell("core", fx, "strict", 1, False))
            cells.append(SPCell("core", fx, "strict", 8, True))
            cells.append(SPCell("core", fx, "strict", 8, True, pp=2))
            cells.append(SPCell("core", fx, "strict", 4, True, pp=4))
            cells.append(SPCell("ep", fx, "strict", 1, False))
            cells.append(SPCell("ep", fx, "strict", 8, True, pp=2))
    if preset in ("node1", "node1x4") and "k31_13layer_attnres_boundary" in fixtures:
        cells.append(
            SPCell(
                "core",
                "k31_13layer_attnres_boundary",
                "strict",
                4 if preset == "node1" else 2,
                True,
                pp=2,
                pp_policy="block_aligned",
            )
        )
    return cells


def manifest() -> dict[str, Any]:
    return {
        "schema": SP_MATRIX_SCHEMA_VERSION,
        "supported_sp": list(SUPPORTED_SP_SIZES),
        "supported_pp": list(SUPPORTED_PP_SIZES),
        "placement": dict(SP_PLACEMENT),
        "reduction_order": dict(SP_REDUCTION_ORDER),
        "tp_placement": dict(tpm.TP_PLACEMENT),
        "kernels": dict(tpm.KERNEL_IDS),
        "cases": [asdict(c) for c in ALL_SP_CASES.values()],
        "fault": {"rs_call": FAULT_RS_CALL, "local_row": FAULT_LOCAL_ROW, "rank": "last"},
        "comm_schedule": {
            f"{fx}__tp{tp}{'sp' if sp else ''}": {
                k: v for k, v in sp_comm_schedule(fx, tp, sp).items() if k != "ops"
            }
            for fx in FIXTURES_MAIN
            for tp in SUPPORTED_SP_SIZES
            for sp in (False, True)
        },
    }


__all__ = [
    "ALL_SP_CASES",
    "COMM_ORDER",
    "FIXTURES_MAIN",
    "PPLink",
    "PRESETS",
    "SPCase",
    "SPCell",
    "SPChainResult",
    "SPContext",
    "SPExpertParallel",
    "SPLayoutError",
    "SPRecorder",
    "SP_MATRIX_SCHEMA_VERSION",
    "SP_NEGATIVE_CONTROLS",
    "SP_PLACEMENT",
    "SP_PRIOR_ART_CASES",
    "SP_REDUCTION_ORDER",
    "STRICT_SP_CASE",
    "SUPPORTED_PP_SIZES",
    "SUPPORTED_SP_SIZES",
    "manifest",
    "pp_wire_problems",
    "pp_wire_spec",
    "preset_cells",
    "run_sp_chain",
    "sp_comm_schedule",
    "sp_compare",
    "sp_cp_layout",
    "sp_first_drift",
    "strip_extra",
    "validate_sp_layout",
]
