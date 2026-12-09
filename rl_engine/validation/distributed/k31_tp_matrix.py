# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 TP2/TP4/TP8 placement-invariance matrix (RFC #924 item 31).

Runs the reduced K3.1 layer schedule (the #970 4-layer KDA+DSA and 13-layer
AttnRes-boundary fixtures) with real tensor-parallel placement on NCCL ranks and
compares every topology against TP1 bit for bit: per-boundary row fingerprints,
the vocab-parallel selected-token logprob and its LSE.

TP placement, one row per tensor family (``TP_PLACEMENT``):

* column-parallel GEMMs (q/k/v/gate/up, ``q_b``/``kv_b``, ``lm_head``): each rank
  owns a contiguous slice of output rows (whole heads, whole vocab shards). The
  canonical K-tree GEMM computes every output element with the same K tree, so
  the slice is independent of TP.
* row-parallel GEMMs (``o_proj``, MLP ``down``): each rank owns a contiguous
  K-slice. With ``K % (32 * TP) == 0`` the slice is one subtree of the
  midpoint K tree, and ``DeterministicCollective.all_reduce`` evaluates the
  remaining top levels of that tree in a fixed order. TP1 runs the whole tree
  inside one GEMM.
* attention heads (KDA recurrence, DSA sparse attention core): heads are
  sharded, every head runs the same per-head arithmetic.
* replicated: RMSNorm, AttnRes mix, KDA ``f_a``/``g_a`` low-rank, MLA
  ``q_a``/``kv_a``, DSA indexer + top-2048, MoE router.
* vocab-parallel selected logp: WS2 ``CudaVocabParallelLogprobOp`` with 64 global
  vocab tiles merged in global tile order (the tile grid is TP independent).

Routed experts are placed by EP (item 32) and are not part of this matrix; MoE
layers run the router (replicated) and the two shared experts (TP-sharded).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

TP_MATRIX_SCHEMA_VERSION = "rlkernel.k31.tp_matrix.v1"
SUPPORTED_TP_SIZES = (1, 2, 4, 8)
#: Finest TP the canonical digests are taken at; every supported TP divides it.
CANONICAL_TP = 8
#: K-tree leaf width of the canonical deterministic GEMM.
K_TREE_LEAF = 32
#: det_gemm TMA kernel limits (csrc/cuda/gemm/det_gemm_kernel.cu): BN = 64 and
#: TREE_DEPTH = 10, so K / 32 <= 1024. Outside them the call silently takes the
#: naive kernel, whose leaves differ once K / 2**n is not a multiple of 32.
DET_GEMM_TMA_BN = 64
DET_GEMM_TMA_MAX_K = K_TREE_LEAF * (1 << 10)
DEFAULT_BASE_SEED = 20261207

#: ``vllm_bi`` = vLLM ``matmul_persistent`` (VLLM_BATCH_INVARIANT GEMM, sequential
#: K loop). ``rank_linear_fp32`` = the arithmetic of the SGLang deterministic
#: 1-shot custom all-reduce (``reduce_vec`` with FP32 accumulation) and of the
#: vLLM one-shot custom all-reduce: rank-ordered left-to-right FP32 sum, one
#: rounding. It is evaluated on gathered partials (transport by NCCL).
GEMM_IMPLS = ("det_gemm_tree", "cublas", "vllm_bi")
REDUCE_IMPLS = ("fixed_tree", "nccl", "rank_linear_fp32")
LOGP_IMPLS = ("global_tile", "rank_lse")

#: Arithmetic contract per GEMM impl. The det_gemm tree is NOT FP32 accumulation
#: over K: each 32-wide leaf accumulates in FP32 and rounds to BF16, every merge
#: node is BF16 (naive: FP32 add + round; TMA: ``__hadd2``). TP invariance holds
#: within one contract on one architecture; B200 (sm_100a TMA) and H100 (sm_90a
#: TMA, cuBLASLt) cells are separate qualifications, never compared bit for bit.
GEMM_CONTRACTS = {
    "det_gemm_tree": "bf16_leaf_det_tree(leaf=32, fp32_in_leaf, bf16_nodes, midpoint)",
    "cublas": "cublas_default(fp32_accum, heuristic_split_k)",
    "vllm_bi": "triton_persistent(fp32_accum, sequential_k, block_k=64)",
}

KERNEL_IDS = {
    "det_gemm_tree": "rlk_k31_det_gemm_midpoint_ktree",
    "cublas": "native_cublas_linear",
    "vllm_bi": "priorart_vllm_matmul_persistent",
    "fixed_tree": "rlk_cuda_strict_ipc_fixed_tree_all_reduce",
    "nccl": "native_nccl_all_reduce_sum",
    "rank_linear_fp32": "priorart_rank_linear_fp32_sum",
    "global_tile": "rlk_cuda_strict_vocab_parallel_logp_ws2",
    "rank_lse": "native_rank_lse_merge",
    "kda": "rlk_k31_kda_recurrent_cuda_v1",
    "attn_res": "rlk_k31_attn_res_cuda_v1",
    "situ_glu": "rlk_k31_situ_glu_cuda",
    "router": "rlk_k31_router_fma_v1",
    "topk": "rlk_k31_dsa_topk_stable_cuda",
    "rmsnorm": "rlk_cuda_strict_rmsnorm_rows",
    "dsa_portable": "rlk_k31_dsa_portable_per_head_fp32",
}

TP_PLACEMENT: dict[str, str] = {
    "attn_res.mix": "replicated",
    "norm.rmsnorm": "replicated",
    "kda.q_proj/k_proj/v_proj": "column_parallel(heads)",
    "kda.short_conv": "channel_sharded(heads)",
    "kda.f_a_proj/g_a_proj": "replicated(low_rank_128)",
    "kda.f_b_proj/g_b_proj/b_proj": "column_parallel(heads)",
    "kda.recurrence": "head_sharded",
    "kda.o_proj": "row_parallel(heads)+fixed_tree_all_reduce",
    "dsa.q_a_proj/kv_a_proj": "replicated(low_rank)",
    "dsa.q_b_proj/kv_b_proj/g_proj": "column_parallel(heads)",
    "dsa.indexer+top2048": "replicated(32_heads)",
    "dsa.sparse_attention": "head_sharded",
    "dsa.o_proj": "row_parallel(heads)+fixed_tree_all_reduce",
    "mlp.gate_proj/up_proj": "column_parallel(intermediate)",
    "mlp.down_proj": "row_parallel(intermediate)+fixed_tree_all_reduce",
    "moe.router": "replicated",
    "moe.routed_experts": "not_in_scope(EP item 32)",
    "lm_head": "column_parallel(vocab)",
    "selected_logp": "vocab_parallel(global_64_tile_order)",
}


class TPMatrixError(ValueError):
    """Fail-closed error for unsupported TP layouts or misaligned geometry."""


# ---------------------------------------------------------------------------
# Geometry and layer schedule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class K31TPGeometry:
    """Dimensions used by the TP matrix (defaults: pinned Kimi-K3.1-Pro text config)."""

    hidden: int = 7168
    vocab: int = 163840
    num_heads: int = 96
    kda_head_dim: int = 128
    kda_gate_rank: int = 128
    dense_intermediate: int = 33792
    shared_intermediate: int = 2 * 3072
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    num_experts: int = 896
    rms_eps: float = 1e-5
    attn_res_block_size: int = 12
    situ_beta: float = 4.0
    situ_linear_beta: float = 25.0
    kda_lower_bound: float = -5.0
    rope_theta: float = 10000.0
    dsa_layers_1based: tuple[int, ...] = tuple(list(range(4, 93, 4)) + [93])
    first_k_dense: int = 1

    @classmethod
    def reduced(cls) -> K31TPGeometry:
        """Small geometry with the same divisibility structure (unit tests)."""

        return cls(
            hidden=1024,
            vocab=8192,
            num_heads=16,
            kda_head_dim=64,
            kda_gate_rank=64,
            dense_intermediate=1024,
            shared_intermediate=512,
            q_lora_rank=256,
            kv_lora_rank=128,
            qk_nope_head_dim=32,
            qk_rope_head_dim=32,
            v_head_dim=32,
            index_heads=8,
            index_head_dim=32,
            index_topk=64,
        )

    @property
    def kda_width(self) -> int:
        return self.num_heads * self.kda_head_dim

    @property
    def attn_out_width(self) -> int:
        return self.num_heads * self.v_head_dim

    def row_parallel_k(self) -> dict[str, int]:
        return {
            "kda.o_proj": self.kda_width,
            "dsa.o_proj": self.attn_out_width,
            "dense.down_proj": self.dense_intermediate,
            "shared.down_proj": self.shared_intermediate,
        }

    def validate_tp(self, tp_size: int) -> dict[str, Any]:
        """Fail closed unless ``tp_size`` gives exact canonical shards everywhere."""

        if tp_size not in SUPPORTED_TP_SIZES:
            raise TPMatrixError(
                f"TP={tp_size} is not a qualified topology; supported: {SUPPORTED_TP_SIZES}"
            )
        checks: dict[str, Any] = {}
        for name, value in (
            ("heads", self.num_heads),
            ("vocab", self.vocab),
            ("dense_intermediate", self.dense_intermediate),
            ("shared_intermediate", self.shared_intermediate),
        ):
            if value % CANONICAL_TP:
                raise TPMatrixError(f"{name}={value} does not split into {CANONICAL_TP} shards")
            checks[f"{name}_per_rank"] = value // tp_size
        for name, k_size in self.row_parallel_k().items():
            # Each rank's K slice must be one subtree of the midpoint K tree at
            # every supported TP: K / 8 halvings stay exact and leaf aligned.
            if k_size % (K_TREE_LEAF * CANONICAL_TP):
                raise TPMatrixError(
                    f"{name} K={k_size} is not a multiple of {K_TREE_LEAF * CANONICAL_TP}; "
                    "its TP slices are not canonical K-subtrees"
                )
            checks[f"{name}.k_per_rank"] = k_size // tp_size
        if self.vocab % (64 * CANONICAL_TP):
            raise TPMatrixError("vocab must split into 64 global logp tiles at TP8")
        return checks


@dataclass(frozen=True)
class LayerPlan:
    layer: int  # 0-based
    attention: str  # "kda" | "dsa"
    mlp: str  # "dense" | "moe_shared"
    attn_res_push: bool


def layer_plan(num_layers: int, geometry: K31TPGeometry) -> tuple[LayerPlan, ...]:
    """Pinned K3.1 schedule: DSA at 4, 8, ..., 92, 93; dense layer 1 then MoE."""

    dsa = set(geometry.dsa_layers_1based)
    return tuple(
        LayerPlan(
            layer=i,
            attention="dsa" if (i + 1) in dsa else "kda",
            mlp="dense" if (i + 1) <= geometry.first_k_dense else "moe_shared",
            attn_res_push=i % geometry.attn_res_block_size == 0,
        )
        for i in range(num_layers)
    )


FIXTURES: dict[str, dict[str, Any]] = {
    # #970 fixtures: same layer count and packed sequence lengths.
    "k31_4layer_kda_dsa": {"num_layers": 4, "seqlens": (2560, 512)},
    "k31_13layer_attnres_boundary": {"num_layers": 13, "seqlens": (2560, 512)},
    # Unit-test fixture on the reduced geometry.
    # Item 38: the released 93-layer text decoder (weights from the checkpoint).
    # Item 38: item 29's text fixture (3 requests; 2304 > the 2048 DSA top-k).
    "k31_full93": {"num_layers": 93, "seqlens": (2304, 416, 128)},
    "reduced_4layer": {"num_layers": 4, "seqlens": (96, 32), "reduced": True},
    "reduced_13layer": {"num_layers": 13, "seqlens": (96, 32), "reduced": True},
}


# ---------------------------------------------------------------------------
# Execution context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FaultSpec:
    """Negative control: flip one bit of one rank's weight shard."""

    layer: int
    weight: str
    tp_rank: int


@dataclass(frozen=True)
class TPCase:
    """One cell configuration (strict or a negative control)."""

    name: str = "strict"
    gemm: str = "det_gemm_tree"
    reduce: str = "fixed_tree"
    logp: str = "global_tile"
    fault: FaultSpec | None = None
    #: Split a rank's row-parallel K into the fewest power-of-two halves that
    #: stay on one det_gemm route (K <= DET_GEMM_TMA_MAX_K), combined with the
    #: same fixed tree. Off = negative control for the silent route switch.
    canonical_chunking: bool = True

    def __post_init__(self) -> None:
        if self.gemm not in GEMM_IMPLS:
            raise TPMatrixError(f"gemm must be one of {GEMM_IMPLS}")
        if self.reduce not in REDUCE_IMPLS:
            raise TPMatrixError(f"reduce must be one of {REDUCE_IMPLS}")
        if self.logp not in LOGP_IMPLS:
            raise TPMatrixError(f"logp must be one of {LOGP_IMPLS}")

    @property
    def strict(self) -> bool:
        return (
            self.gemm == "det_gemm_tree"
            and self.reduce == "fixed_tree"
            and self.logp == "global_tile"
            and self.fault is None
            and self.canonical_chunking
        )


STRICT_CASE = TPCase()
NEGATIVE_CONTROLS: tuple[TPCase, ...] = (
    TPCase(name="nc_nccl_reduce", reduce="nccl"),
    TPCase(name="nc_cublas_gemm", gemm="cublas"),
    TPCase(name="nc_rank_lse", logp="rank_lse"),
    TPCase(name="nc_fault_oproj", fault=FaultSpec(layer=1, weight="o_proj", tp_rank=-1)),
    TPCase(name="nc_route_switch", canonical_chunking=False),
)

#: Existing TP building blocks measured in the same matrix (reuse-if-BI survey).
#: Neither library chunks K, so canonical chunking is off for both.
PRIOR_ART_CASES: tuple[TPCase, ...] = (
    TPCase(name="pa_sglang_det_reduce", reduce="rank_linear_fp32", canonical_chunking=False),
    TPCase(name="pa_vllm_bi_gemm", gemm="vllm_bi", reduce="nccl", canonical_chunking=False),
)


@dataclass
class TPContext:
    """Per-rank TP execution state for one cell."""

    tp_size: int
    tp_rank: int
    group: Any
    case: TPCase
    _collective: Any = None

    def __post_init__(self) -> None:
        if self.tp_size not in SUPPORTED_TP_SIZES:
            raise TPMatrixError(f"TP={self.tp_size} is not qualified")
        if not 0 <= self.tp_rank < self.tp_size:
            raise TPMatrixError("tp_rank out of range")
        if self.tp_size > 1 and self.group is None:
            raise TPMatrixError("TP>1 needs a process group")

    def shard(self, size: int) -> tuple[int, int]:
        per = size // self.tp_size
        return self.tp_rank * per, per

    def collective(self) -> Any:
        if self._collective is None:
            from rl_engine.distributed.algorithms.collectives import collective_for_group

            self._collective = collective_for_group(
                self.group, minimum_capacity_bytes=256 * 1024 * 1024
            )
        return self._collective

    def all_reduce(self, partial: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return partial
        if self.case.reduce == "fixed_tree":
            collective = self.collective()
            out = torch.empty_like(partial)
            # The staging buffer bounds one call; chunk over rows (independent outputs).
            rows_per_call = max(1, collective.max_size_bytes // 2 // max(1, partial[0].nbytes))
            for start in range(0, partial.shape[0], rows_per_call):
                stop = min(partial.shape[0], start + rows_per_call)
                collective.all_reduce(partial[start:stop].contiguous(), out=out[start:stop])
            return out
        if self.case.reduce == "rank_linear_fp32":
            gathered = self.all_gather_rank_ordered(partial)
            acc = gathered[0].float()
            for r in range(1, self.tp_size):
                acc = acc + gathered[r].float()
            return acc.to(partial.dtype)
        import torch.distributed as dist

        out = partial.clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.group)
        return out

    def all_gather_rank_ordered(self, tensor: torch.Tensor) -> torch.Tensor:
        """Stack every TP rank's tensor in rank order (transport only)."""

        if self.tp_size == 1:
            return tensor.unsqueeze(0)
        import torch.distributed as dist

        parts = [torch.empty_like(tensor) for _ in range(self.tp_size)]
        dist.all_gather(parts, tensor.contiguous(), group=self.group)
        return torch.stack(parts, dim=0)


def software_fixed_tree(parts: list[torch.Tensor]) -> torch.Tensor:
    """Rank-ordered balanced tree, FP32 add + output-dtype rounding at every node.

    This is the arithmetic ``DeterministicCollective.all_reduce`` evaluates for
    TP 1/2/4/8; the B200 matrix checks the two bit for bit
    (``collective_tree_check``) so single-device probes may use this one.
    """

    if len(parts) not in SUPPORTED_TP_SIZES:
        raise TPMatrixError("fixed tree needs 1, 2, 4 or 8 parts")
    level = list(parts)
    while len(level) > 1:
        level = [
            (level[i].float() + level[i + 1].float()).to(level[i].dtype)
            for i in range(0, len(level), 2)
        ]
    return level[0]


# (rows, cols) per message size class of the IPC collective: a tiny message, the
# single-block fused path (8 KiB .. 256 KiB, 1024 threads for bf16) and the
# multi-block path used by full-geometry partials.
TREE_CHECK_SHAPES = ((4, 256), (128, 1024), (257, 7168))


def collective_tree_check(
    ctx: TPContext, shapes: tuple[tuple[int, int], ...] = TREE_CHECK_SHAPES
) -> dict[str, Any]:
    """Compare the IPC fixed-tree all-reduce with :func:`software_fixed_tree`."""

    out: dict[str, Any] = {"tp": ctx.tp_size}
    for rows, cols in shapes:
        for dtype in (torch.bfloat16, torch.float32):
            gen = torch.Generator(device="cuda").manual_seed(1000 + ctx.tp_rank)
            partial = torch.randn(rows, cols, device="cuda", generator=gen).to(dtype)
            reduced = ctx.all_reduce(partial)
            expected = software_fixed_tree(list(ctx.all_gather_rank_ordered(partial).unbind(0)))
            key = f"{str(dtype).replace('torch.', '')}[{rows}x{cols}]"
            out[key] = bool(torch.equal(reduced, expected))
    return out


# ---------------------------------------------------------------------------
# Deterministic weights (the #970 synthesis kernel and seeding scheme)
# ---------------------------------------------------------------------------


def _name_seed(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little", signed=True)


class WeightBank:
    """Synthesizes exactly the bytes of the #970 fixture tensors, shard by shard.

    ``synth_bf16`` hashes (seed, global row, global column), so a shard made with
    ``row_offset``/``col_offset`` equals the slice of the full tensor.
    """

    def __init__(self, base_seed: int = DEFAULT_BASE_SEED) -> None:
        self.base_seed = base_seed

    def _synth(self, name, rows, cols, row_offset, col_offset, scale) -> torch.Tensor:
        from rl_engine.validation.k31_capacity_fixture.fixtures import synth_bf16

        return synth_bf16(
            rows,
            cols,
            _name_seed(self.base_seed, name),
            row_offset=row_offset,
            col_offset=col_offset,
            scale=scale,
        )

    def full(self, name: str, rows: int, cols: int, scale: float = 0.02) -> torch.Tensor:
        return self._synth(name, rows, cols, 0, 0, scale)

    def rows(self, name, rows, cols, ctx: TPContext, *, unit: int = 1, scale=0.02):
        """Rows ``[r * rows / TP, (r + 1) * rows / TP)`` (column-parallel shard)."""

        start, per = ctx.shard(rows // unit)
        return self._synth(name, per * unit, cols, start * unit, 0, scale)

    def cols(self, name, rows, cols, ctx: TPContext, scale=0.02):
        """Columns ``[r * cols / TP, ...)`` (row-parallel shard)."""

        start, per = ctx.shard(cols)
        return self._synth(name, rows, per, 0, start, scale)

    def vector(self, name: str, size: int, *, offset: float, scale: float) -> torch.Tensor:
        """FP32 ``offset + synth`` vector (norm weights, gate biases)."""

        return self._synth(name, 1, size, 0, 0, scale).float().reshape(size) + offset


def _flip_one_bit_(weight: torch.Tensor) -> None:
    view = weight.view(torch.int16)
    view.view(-1)[0] ^= 1


# ---------------------------------------------------------------------------
# Boundary digests and first-drift localization
# ---------------------------------------------------------------------------


def _row_fingerprints(x: torch.Tensor) -> torch.Tensor:
    from rl_engine.ops.validation.k31_row_fingerprint import k31_row_fingerprint

    return k31_row_fingerprint(x.contiguous(), allow_fallback=False)


@dataclass
class BoundaryRecord:
    layer: int
    op: str
    placement: str  # "replicated" | "sharded"
    fingerprints: torch.Tensor  # int64 [rows] or [8, rows] (canonical chunks)

    def digest(self) -> str:
        return hashlib.sha256(self.fingerprints.cpu().numpy().tobytes()).hexdigest()[:16]


@dataclass
class BoundaryRecorder:
    ctx: TPContext
    records: list[BoundaryRecord] = field(default_factory=list)
    enabled: bool = True

    def replicated(self, layer: int, op: str, x: torch.Tensor) -> None:
        if not self.enabled:
            return
        rows = x.reshape(x.shape[0], -1)
        self.records.append(BoundaryRecord(layer, op, "replicated", _row_fingerprints(rows).cpu()))

    def sharded(self, layer: int, op: str, x_local: torch.Tensor) -> None:
        """Digest a TP-sharded last dimension at the canonical TP8 chunk grid.

        Every rank fingerprints its ``8 / TP`` chunks per row; the chunks are
        gathered in rank order, so the record is ``[8, rows]`` at every TP.
        """

        if not self.enabled:
            return
        rows = x_local.reshape(x_local.shape[0], -1)
        local_chunks = CANONICAL_TP // self.ctx.tp_size
        if rows.shape[1] % local_chunks:
            raise TPMatrixError(f"{op}: local width {rows.shape[1]} not chunkable")
        width = rows.shape[1] // local_chunks
        chunks = rows.reshape(rows.shape[0], local_chunks, width).transpose(0, 1)
        fps = torch.stack([_row_fingerprints(chunks[c]) for c in range(local_chunks)])
        gathered = self.ctx.all_gather_rank_ordered(fps)
        self.records.append(
            BoundaryRecord(layer, op, "sharded", gathered.reshape(CANONICAL_TP, -1).cpu())
        )


def first_drift(
    reference: list[BoundaryRecord], candidate: list[BoundaryRecord], tp_size: int
) -> dict[str, Any] | None:
    """First boundary (in execution order) whose fingerprints differ.

    For a sharded boundary the differing canonical chunk names the TP rank that
    owns it under ``tp_size``.
    """

    if len(reference) != len(candidate):
        return {"kind": "boundary_count_mismatch", "ref": len(reference), "got": len(candidate)}
    for index, (ref, got) in enumerate(zip(reference, candidate)):
        if (ref.layer, ref.op) != (got.layer, got.op):
            return {"kind": "schedule_mismatch", "index": index, "ref": ref.op, "got": got.op}
        if torch.equal(ref.fingerprints, got.fingerprints):
            continue
        diff = (ref.fingerprints != got.fingerprints).nonzero()
        out: dict[str, Any] = {
            "kind": "value_drift",
            "index": index,
            "layer": ref.layer,
            "op": ref.op,
            "placement": ref.placement,
            "mismatched_rows": int(
                diff[:, -1].unique().numel() if ref.placement == "sharded" else diff.numel()
            ),
        }
        if ref.placement == "sharded":
            chunk, row = (int(v) for v in diff[0])
            out.update(
                first_chunk=chunk,
                first_row=row,
                owner_tp_rank=chunk // (CANONICAL_TP // tp_size),
                drifted_chunks=sorted({int(c) for c in diff[:, 0].tolist()}),
            )
        else:
            out["first_row"] = int(diff[0, 0])
        return out
    return None


# ---------------------------------------------------------------------------
# TP-sharded building blocks
# ---------------------------------------------------------------------------


def canonical_k_chunks(k_local: int) -> int:
    """Fewest power-of-two K chunks that keep every chunk on the TMA route."""

    chunks = 1
    while k_local // chunks > DET_GEMM_TMA_MAX_K:
        chunks *= 2
    if chunks > CANONICAL_TP or k_local % (chunks * K_TREE_LEAF):
        raise TPMatrixError(f"K={k_local} has no canonical chunking within {CANONICAL_TP}")
    return chunks


def canonical_row_parallel_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    gemm: Any,
    *,
    chunking: bool = True,
) -> torch.Tensor:
    """Row-parallel partial ``x [M, K] @ weight[N, K]^T`` as one midpoint-tree subtree.

    A K above the TMA kernel's tree depth is split into the top tree levels
    (halves, quarters) and combined with :func:`software_fixed_tree`, the same
    nodes a larger TP evaluates in the IPC collective.
    """

    chunks = canonical_k_chunks(x.shape[1]) if chunking else 1
    if chunks == 1:
        return gemm(x, weight)
    width = x.shape[1] // chunks
    parts = [
        gemm(
            x[:, i * width : (i + 1) * width].contiguous(),
            weight[:, i * width : (i + 1) * width].contiguous(),
        )
        for i in range(chunks)
    ]
    return software_fixed_tree(parts)


def det_gemm_route(n: int, k: int, *, tma_compiled: bool, sm_major: int) -> str:
    """Which det_gemm kernel ``_C.det_gemm_fwd_rhs_transposed`` runs (M is padded)."""

    if (
        tma_compiled
        and sm_major >= 9
        and n % DET_GEMM_TMA_BN == 0
        and k % K_TREE_LEAF == 0
        and k <= DET_GEMM_TMA_MAX_K
    ):
        return "tma_midpoint_tree"
    return "naive_midpoint_tree"


def gemm_route_table(
    geometry: K31TPGeometry, tp: int, *, tma_compiled: bool = True, sm_major: int = 10
) -> dict[str, dict[str, Any]]:
    """Per-rank (N, K, route, K chunks) of every GEMM family at one TP size."""

    g = geometry
    qk = g.qk_nope_head_dim + g.qk_rope_head_dim
    kv_unit = g.qk_nope_head_dim + g.v_head_dim
    shapes = {
        "kda.q/k/v_proj": (g.kda_width // tp, g.hidden, "column"),
        "kda.f_a/g_a_proj": (g.kda_gate_rank, g.hidden, "replicated"),
        "kda.f_b/g_b_proj": (g.kda_width // tp, g.kda_gate_rank, "column"),
        "kda.b_proj": (g.num_heads // tp, g.hidden, "column"),
        "kda.o_proj": (g.hidden, g.kda_width // tp, "row"),
        "dsa.q_a_proj": (g.q_lora_rank, g.hidden, "replicated"),
        "dsa.kv_a_proj": (g.kv_lora_rank + g.qk_rope_head_dim, g.hidden, "replicated"),
        "dsa.q_b_proj": (g.num_heads // tp * qk, g.q_lora_rank, "column"),
        "dsa.kv_b_proj": (g.num_heads // tp * kv_unit, g.kv_lora_rank, "column"),
        "dsa.g_proj": (g.attn_out_width // tp, g.hidden, "column"),
        "dsa.indexer.wq_b": (g.index_heads * g.index_head_dim, g.q_lora_rank, "replicated"),
        "dsa.indexer.wk": (g.index_head_dim, g.hidden, "replicated"),
        "dsa.indexer.weights_proj": (g.index_heads, g.hidden, "replicated"),
        "dsa.o_proj": (g.hidden, g.attn_out_width // tp, "row"),
        "dense.gate/up_proj": (g.dense_intermediate // tp, g.hidden, "column"),
        "dense.down_proj": (g.hidden, g.dense_intermediate // tp, "row"),
        "shared.gate/up_proj": (g.shared_intermediate // tp, g.hidden, "column"),
        "shared.down_proj": (g.hidden, g.shared_intermediate // tp, "row"),
        "lm_head": (g.vocab // tp, g.hidden, "column"),
    }
    table = {}
    for name, (n, k, kind) in shapes.items():
        chunks = canonical_k_chunks(k) if kind == "row" else 1
        table[name] = {
            "placement": kind,
            "n_per_rank": n,
            "k_per_rank": k,
            "k_chunks": chunks,
            "route": det_gemm_route(n, k // chunks, tma_compiled=tma_compiled, sm_major=sm_major),
            "route_without_chunking": det_gemm_route(
                n, k, tma_compiled=tma_compiled, sm_major=sm_major
            ),
        }
    return table


def _gemm(x: torch.Tensor, weight: torch.Tensor, ctx: TPContext) -> torch.Tensor:
    """``x [M, K] @ weight[N, K]^T`` in BF16 through the case's GEMM."""

    x = x.contiguous()
    if ctx.case.gemm == "cublas":
        return F.linear(x, weight)
    if ctx.case.gemm == "vllm_bi":
        from vllm.model_executor.determinism.batch_invariant import matmul_persistent

        return matmul_persistent(x, weight.t().contiguous())
    from rl_engine.backends.extension import _C

    return _C.det_gemm_fwd_rhs_transposed(x, weight.contiguous())


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    from rl_engine.backends.extension import _C

    shape = x.shape
    y, _ = _C.rmsnorm_forward(x.reshape(-1, shape[-1]).contiguous(), weight, float(eps))
    return y.reshape(shape)


def _row_parallel(
    x_local: torch.Tensor,
    name: str,
    out_rows: int,
    k_full: int,
    layer: int,
    ctx: TPContext,
    bank: WeightBank,
    rec: BoundaryRecorder,
) -> torch.Tensor:
    weight = bank.cols(name, out_rows, k_full, ctx)
    fault = ctx.case.fault
    if (
        fault is not None
        and ctx.tp_size > 1
        and fault.layer == layer
        and name.endswith(fault.weight)
        and ctx.tp_rank == (fault.tp_rank % ctx.tp_size)
    ):
        _flip_one_bit_(weight)
    rec.sharded(layer, f"{name}.weight_t", weight)
    partial = canonical_row_parallel_gemm(
        x_local, weight, lambda a, b: _gemm(a, b, ctx), chunking=ctx.case.canonical_chunking
    )
    return ctx.all_reduce(partial)


def _short_conv_silu(x: torch.Tensor, weight: torch.Tensor, cu: list[int]) -> torch.Tensor:
    """Causal depthwise conv (kernel 4) + SiLU per sequence, fixed FP32 tap order."""

    out = torch.empty_like(x, dtype=torch.float32)
    taps = weight.shape[1]
    xf = x.float()
    for start, end in zip(cu, cu[1:]):
        seq = xf[start:end]
        acc = torch.zeros_like(seq)
        for j in range(taps):
            shift = taps - 1 - j
            if shift == 0:
                acc = acc + seq * weight[:, j]
            else:
                acc[shift:] = acc[shift:] + seq[:-shift] * weight[:, j]
        out[start:end] = acc
    return F.silu(out).to(x.dtype)


def _kda_attention(x, layer, cu, cu_dev, g: K31TPGeometry, ctx, bank, rec) -> torch.Tensor:
    from rl_engine.contracts.operators.kda import KDAContract
    from rl_engine.ops.linear_attn.kda import kda_recurrent

    p = f"layers.{layer}.self_attn"
    hd, width = g.kda_head_dim, g.kda_width
    heads_local = g.num_heads // ctx.tp_size
    head_start, _ = ctx.shard(g.num_heads)
    t = x.shape[0]

    def proj(name, scale=0.02):
        return _gemm(x, bank.rows(f"{p}.{name}", width, g.hidden, ctx, unit=hd, scale=scale), ctx)

    q, k, v = proj("q_proj"), proj("k_proj"), proj("v_proj")
    conv = {
        n: bank.rows(f"{p}.{n}_conv1d", width, 4, ctx, unit=hd, scale=0.5).float() for n in "qkv"
    }
    q = _short_conv_silu(q, conv["q"], cu)
    k = _short_conv_silu(k, conv["k"], cu)
    v = _short_conv_silu(v, conv["v"], cu)
    rec.sharded(layer, "kda.q_conv", q)
    rec.sharded(layer, "kda.k_conv", k)
    rec.sharded(layer, "kda.v_conv", v)
    f_a = _gemm(x, bank.full(f"{p}.f_a_proj", g.kda_gate_rank, g.hidden), ctx)
    gate_raw = _gemm(f_a, bank.rows(f"{p}.f_b_proj", width, g.kda_gate_rank, ctx, unit=hd), ctx)
    beta = _gemm(x, bank.rows(f"{p}.b_proj", g.num_heads, g.hidden, ctx), ctx)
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
    with torch.no_grad():
        o = kda_recurrent(
            q.view(t, heads_local, hd),
            k.view(t, heads_local, hd),
            v.view(t, heads_local, hd),
            gate_raw.view(t, heads_local, hd),
            beta.view(t, heads_local),
            a_log,
            dt_bias,
            cu_dev,
            contract=contract,
            impl="cuda",
        )
    rec.sharded(layer, "kda.recurrence", o.reshape(t, -1))
    g_a = _gemm(x, bank.full(f"{p}.g_a_proj", g.kda_gate_rank, g.hidden), ctx)
    gate = _gemm(g_a, bank.rows(f"{p}.g_b_proj", width, g.kda_gate_rank, ctx, unit=hd), ctx)
    o_norm = _rmsnorm(
        o.reshape(-1, hd).contiguous(),
        bank.vector(f"{p}.o_norm", hd, offset=1.0, scale=0.1),
        g.rms_eps,
    )
    o = (o_norm.float().view(t, -1) * torch.sigmoid(gate.float())).to(torch.bfloat16)
    rec.sharded(layer, "kda.gated_out", o)
    return _row_parallel(o, f"{p}.o_proj", g.hidden, width, layer, ctx, bank, rec)


def _rope_tables(
    positions: torch.Tensor, dim: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    inv = theta ** (-torch.arange(0, dim, 2, dtype=torch.float64, device=positions.device) / dim)
    ang = positions.to(torch.float64)[:, None] * inv[None, :]
    ang = torch.cat((ang, ang), dim=-1)
    return ang.cos().float(), ang.sin().float()


def _rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


def _dsa_attention(x, layer, cu, g: K31TPGeometry, ctx, bank, rec) -> torch.Tensor:
    """Portable DSA layer: strict #956/#957 kernels are SM90-only (H100 runbook)."""

    from rl_engine.contracts.operators.dsa_topk import DSATopKContract
    from rl_engine.ops.attention.dsa_topk import dsa_topk_prefill

    p = f"layers.{layer}.self_attn"
    t = x.shape[0]
    heads_local = g.num_heads // ctx.tp_size
    qk_dim = g.qk_nope_head_dim + g.qk_rope_head_dim
    dev = x.device

    q_a = _gemm(x, bank.full(f"{p}.q_a_proj", g.q_lora_rank, g.hidden), ctx)
    q_a = _rmsnorm(
        q_a, bank.vector(f"{p}.q_a_norm", g.q_lora_rank, offset=1.0, scale=0.1), g.rms_eps
    )
    q = _gemm(
        q_a, bank.rows(f"{p}.q_b_proj", g.num_heads * qk_dim, g.q_lora_rank, ctx, unit=qk_dim), ctx
    )
    kv_a = _gemm(x, bank.full(f"{p}.kv_a_proj", g.kv_lora_rank + g.qk_rope_head_dim, g.hidden), ctx)
    c_kv = _rmsnorm(
        kv_a[:, : g.kv_lora_rank].contiguous(),
        bank.vector(f"{p}.kv_a_norm", g.kv_lora_rank, offset=1.0, scale=0.1),
        g.rms_eps,
    )
    kv_unit = g.qk_nope_head_dim + g.v_head_dim
    kv = _gemm(
        c_kv,
        bank.rows(f"{p}.kv_b_proj", g.num_heads * kv_unit, g.kv_lora_rank, ctx, unit=kv_unit),
        ctx,
    )
    rec.replicated(layer, "dsa.q_a+kv_a", torch.cat((q_a, kv_a), dim=1))
    rec.sharded(layer, "dsa.q_b", q)
    rec.sharded(layer, "dsa.kv_b", kv)

    positions = torch.cat([torch.arange(e - s, device=dev) for s, e in zip(cu, cu[1:])])
    cos, sin = _rope_tables(positions, g.qk_rope_head_dim, g.rope_theta)
    q = q.view(t, heads_local, qk_dim).float()
    q_rope = _rotate_half(q[..., g.qk_nope_head_dim :], cos[:, None], sin[:, None])
    q = torch.cat((q[..., : g.qk_nope_head_dim], q_rope), dim=-1)
    k_rope = _rotate_half(kv_a[:, g.kv_lora_rank :].float(), cos, sin)
    kv = kv.view(t, heads_local, kv_unit).float()

    # Indexer, replicated on every TP rank: the strict #957 contract pins all 32
    # heads, so it is never TP-sharded. Same structure as #957: query from the
    # normalized q_lora, LayerNorm'd key from the hidden state, per-head gate.
    ih, idim = g.index_heads, g.index_head_dim
    iq = _gemm(q_a, bank.full(f"{p}.indexer.wq_b", ih * idim, g.q_lora_rank), ctx).float()
    ik = _gemm(x, bank.full(f"{p}.indexer.wk", idim, g.hidden), ctx).float()
    ik = F.layer_norm(
        ik,
        (idim,),
        bank.vector(f"{p}.indexer.k_norm", idim, offset=1.0, scale=0.1),
        bank.vector(f"{p}.indexer.k_norm_bias", idim, offset=0.0, scale=0.1),
        eps=1e-5,
    )
    iw = _gemm(x, bank.full(f"{p}.indexer.weights_proj", ih, g.hidden), ctx).float()
    iw = iw * (ih**-0.5 * idim**-0.5)
    iq = iq.view(t, ih, idim)
    scores = torch.zeros(t, t, dtype=torch.float32, device=dev)
    for h in range(ih):  # fixed head order
        scores = scores + torch.relu(iq[:, h] @ ik.t()) * iw[:, h : h + 1]
    rec.replicated(layer, "dsa.indexer_scores", scores)
    cu_host = torch.tensor(cu, dtype=torch.int32)  # the top-k contract takes host offsets
    selected = dsa_topk_prefill(scores, cu_host, contract=DSATopKContract(top_k=g.index_topk))
    rec.replicated(layer, "dsa.top2048_ids", selected)
    mask = torch.zeros(t, t, dtype=torch.bool, device=dev)
    valid = selected >= 0
    rows = torch.arange(t, device=dev)[:, None].expand_as(selected)
    mask[rows[valid], selected[valid].long()] = True

    scale = qk_dim**-0.5
    outs = []
    for h in range(heads_local):
        k_h = torch.cat((kv[:, h, : g.qk_nope_head_dim], k_rope), dim=-1)
        logits = (q[:, h] @ k_h.t()) * scale
        logits = logits.masked_fill(~mask, float("-inf"))
        prob = torch.softmax(logits, dim=-1)
        outs.append(prob @ kv[:, h, g.qk_nope_head_dim :])
    o = torch.stack(outs, dim=1)
    gate = _gemm(
        x, bank.rows(f"{p}.g_proj", g.attn_out_width, g.hidden, ctx, unit=g.v_head_dim), ctx
    )
    o = (o.reshape(t, -1) * torch.sigmoid(gate.float())).to(torch.bfloat16)
    rec.sharded(layer, "dsa.sparse_attn_gated", o)
    return _row_parallel(o, f"{p}.o_proj", g.hidden, g.attn_out_width, layer, ctx, bank, rec)


def _mlp(x, layer, kind, g: K31TPGeometry, ctx, bank, rec) -> torch.Tensor:
    from rl_engine.ops.activation.situ_glu import situ_glu

    if kind == "dense":
        p, inter = f"layers.{layer}.mlp", g.dense_intermediate
    else:
        p, inter = f"layers.{layer}.block_sparse_moe.shared_experts", g.shared_intermediate
        _router(x, layer, g, ctx, bank, rec)
    gate = _gemm(x, bank.rows(f"{p}.gate_proj", inter, g.hidden, ctx), ctx)
    up = _gemm(x, bank.rows(f"{p}.up_proj", inter, g.hidden, ctx), ctx)
    act = situ_glu(
        torch.cat((gate, up), dim=-1).contiguous(),
        beta=g.situ_beta,
        linear_beta=g.situ_linear_beta,
        impl="cuda",
    )
    rec.sharded(layer, f"{kind}.situ_glu", act)
    return _row_parallel(act, f"{p}.down_proj", g.hidden, inter, layer, ctx, bank, rec)


def _router(x, layer, g: K31TPGeometry, ctx, bank, rec) -> None:
    from rl_engine.contracts.operators.k31_router import K31RouterContract
    from rl_engine.ops.router.k31_router import k31_router_forward

    p = f"layers.{layer}.block_sparse_moe"
    weight = bank.full(f"{p}.gate", g.num_experts, g.hidden).float()
    bias = bank.vector(f"{p}.e_score_correction_bias", g.num_experts, offset=0.0, scale=0.05)
    contract = K31RouterContract(hidden_size=g.hidden)
    with torch.no_grad():
        weights, ids, _ = k31_router_forward(x, weight, bias, contract)
    rec.replicated(layer, "moe.router_ids", ids)
    rec.replicated(layer, "moe.router_weights", weights)


# ---------------------------------------------------------------------------
# Chain
# ---------------------------------------------------------------------------


@dataclass
class ChainResult:
    selected_logp: torch.Tensor
    lse: torch.Tensor
    boundaries: list[BoundaryRecord]
    seconds: float
    layer_seconds: list[float]


def _selected_logp(hidden, targets, g: K31TPGeometry, ctx, bank, rec):
    t = hidden.shape[0]
    lm_head = bank.rows("lm_head", g.vocab, g.hidden, ctx)
    logits = _gemm(hidden, lm_head, ctx)
    rec.sharded(-1, "lm_head.logits", logits)
    if ctx.case.logp == "rank_lse":
        z = logits.float()
        local_lse = torch.logsumexp(z, dim=-1)
        lse = torch.logsumexp(ctx.all_gather_rank_ordered(local_lse), dim=0)
        start, per = ctx.shard(g.vocab)
        owns = (targets >= start) & (targets < start + per)
        local_idx = (targets - start).clamp(0, per - 1)
        contrib = torch.where(owns, z[torch.arange(t, device=z.device), local_idx], 0.0)
        target_logit = ctx.all_gather_rank_ordered(contrib).sum(dim=0)
        return target_logit - lse, lse

    from rl_engine.backends.cuda.logprob.vocab_parallel_logp import CudaVocabParallelLogprobOp
    from rl_engine.contracts.operators.logprob import (
        LogprobContract,
        LogprobDType,
        LogprobRole,
        MaskSpec,
        ReductionSpec,
        ShardingSpec,
    )

    per = g.vocab // ctx.tp_size
    contract = LogprobContract(
        role=LogprobRole.TRAIN,
        dtype=LogprobDType.BF16,
        mask=MaskSpec(num_tokens=t, active_mask=(True,) * t),
        sharding=ShardingSpec(
            tp_rank=ctx.tp_rank,
            tp_world_size=ctx.tp_size,
            vocab_shard_bounds=tuple((r * per, (r + 1) * per) for r in range(ctx.tp_size)),
            real_vocab_size=g.vocab,
            padded_vocab_size=g.vocab,
        ),
        reduction=ReductionSpec(),
    )
    with torch.no_grad():
        logp, lse = CudaVocabParallelLogprobOp().apply(
            logits,
            targets,
            contract=contract,
            tp_group=ctx.group if ctx.tp_size > 1 else None,
            num_vocab_tiles=64,
        )
    return logp, lse


def fixture_inputs(fixture: str, base_seed: int = DEFAULT_BASE_SEED, device=None):
    """``(geometry, plan, cu_seqlens, input_hidden, target_ids)`` of a fixture."""

    from rl_engine.validation.k31_capacity_fixture.fixtures import synth_bf16

    spec = FIXTURES[fixture]
    geometry = K31TPGeometry.reduced() if spec.get("reduced") else K31TPGeometry()
    plan = layer_plan(spec["num_layers"], geometry)
    cu = [0]
    for length in spec["seqlens"]:
        cu.append(cu[-1] + length)
    # Same name/seed/scale as the #970 fixture's ``input_hidden``.
    hidden = synth_bf16(cu[-1], geometry.hidden, _name_seed(base_seed, "input_hidden"), scale=0.5)
    generator = torch.Generator().manual_seed(base_seed)
    targets = torch.randint(0, geometry.vocab, (cu[-1],), generator=generator)
    if device is not None:
        hidden, targets = hidden.to(device), targets.to(device)
    else:
        targets = targets.to(hidden.device)
    return geometry, plan, cu, hidden, targets


def run_tp_chain(
    fixture: str,
    ctx: TPContext,
    *,
    base_seed: int = DEFAULT_BASE_SEED,
    record: bool = True,
    tracer: Any = None,
) -> ChainResult:
    """Run one fixture chain on this TP rank; returns logp/LSE and boundary digests."""

    from rl_engine.contracts.operators.attn_res import AttnResContract
    from rl_engine.ops.norm.attn_res import attn_res_mix

    geometry, plan, cu, x, targets = fixture_inputs(fixture, base_seed)
    geometry.validate_tp(ctx.tp_size)
    bank = WeightBank(base_seed)
    rec = BoundaryRecorder(ctx, enabled=record)
    cu_dev = torch.tensor(cu, dtype=torch.int32, device=x.device)
    contract = AttnResContract(hidden=geometry.hidden, eps=geometry.rms_eps)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def mix(prefix, blocks, name):
        norm = bank.vector(f"{name}.attn_res_norm", geometry.hidden, offset=1.0, scale=0.1)
        proj = bank.full(f"{name}.attn_res_query", 1, geometry.hidden, scale=0.1).reshape(-1)
        with torch.no_grad():
            return attn_res_mix(prefix, blocks.contiguous(), norm, proj, contract=contract)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    layer_seconds = []
    rec.replicated(-1, "input_hidden", x)
    h = x
    blocks = x.new_zeros(x.shape[0], 0, x.shape[1])
    for lp in plan:
        tl = time.perf_counter()
        i = lp.layer
        prefix = h
        if blocks.shape[1] > 0:
            h = mix(prefix, blocks, f"layers.{i}.attn")
            rec.replicated(i, "attn_res.attn_mix", h)
        if lp.attn_res_push:
            blocks = torch.cat((blocks, prefix.unsqueeze(1)), dim=1)
            prefix = None
        normed = _rmsnorm(
            h,
            bank.vector(f"layers.{i}.input_layernorm", geometry.hidden, offset=1.0, scale=0.1),
            geometry.rms_eps,
        )
        if lp.attention == "kda":
            attn = _kda_attention(normed, i, cu, cu_dev, geometry, ctx, bank, rec)
        else:
            attn = _dsa_attention(normed, i, cu, geometry, ctx, bank, rec)
        rec.replicated(i, f"{lp.attention}.o_proj_reduced", attn)
        prefix = attn if prefix is None else (prefix.float() + attn.float()).to(torch.bfloat16)
        mlp_in = mix(prefix, blocks, f"layers.{i}.mlp")
        normed = _rmsnorm(
            mlp_in,
            bank.vector(
                f"layers.{i}.post_attention_layernorm", geometry.hidden, offset=1.0, scale=0.1
            ),
            geometry.rms_eps,
        )
        mlp = _mlp(normed, i, lp.mlp, geometry, ctx, bank, rec)
        rec.replicated(i, f"{lp.mlp}.down_reduced", mlp)
        h = (prefix.float() + mlp.float()).to(torch.bfloat16)
        rec.replicated(i, "layer_out", h)
        if tracer is not None:
            tracer.record(
                step=0,
                layer_id=i,
                op_name=f"{lp.attention}+{lp.mlp}",
                tensor=h,
                comm_order={
                    "fixed_tree": "fixed_tree_fp32_rank_asc",
                    "nccl": "native_nccl_sum",
                    "rank_linear_fp32": "linear_fp32_rank_asc",
                }[ctx.case.reduce],
                kernel_id=KERNEL_IDS[ctx.case.gemm],
            )
        torch.cuda.synchronize()
        layer_seconds.append(time.perf_counter() - tl)
    out = mix(h, blocks, "output")
    out = _rmsnorm(
        out, bank.vector("norm", geometry.hidden, offset=1.0, scale=0.1), geometry.rms_eps
    )
    rec.replicated(-1, "final_norm", out)
    logp, lse = _selected_logp(out, targets, geometry, ctx, bank, rec)
    rec.replicated(-1, "selected_logp", logp.float().view(-1, 1))
    torch.cuda.synchronize()
    return ChainResult(
        logp.float(), lse.float(), rec.records, time.perf_counter() - t0, layer_seconds
    )


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------


def compare_to_reference(
    reference: dict[str, Any], candidate: dict[str, Any], tp_size: int
) -> dict[str, Any]:
    """Bitwise comparison of two saved cell results."""

    ref_logp, got_logp = reference["selected_logp"], candidate["selected_logp"]
    diff = (ref_logp - got_logp).abs()
    mismatched = int((ref_logp.view(torch.int32) != got_logp.view(torch.int32)).sum())
    lse_mismatch = int(
        (reference["lse"].view(torch.int32) != candidate["lse"].view(torch.int32)).sum()
    )
    drift = first_drift(reference["boundaries"], candidate["boundaries"], tp_size)
    return {
        "tokens": int(ref_logp.numel()),
        "logp_mismatched_tokens": mismatched,
        "logp_max_abs_diff": float(diff.max()) if diff.numel() else 0.0,
        "logp_mean_abs_diff": float(diff.mean()) if diff.numel() else 0.0,
        "lse_mismatched_tokens": lse_mismatch,
        "boundaries": len(candidate["boundaries"]),
        "bitwise_equal": mismatched == 0 and lse_mismatch == 0 and drift is None,
        "first_drift": drift,
    }


def result_to_payload(result: ChainResult, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "selected_logp": result.selected_logp.cpu(),
        "lse": result.lse.cpu(),
        "boundaries": result.boundaries,
        "seconds": result.seconds,
        "layer_seconds": result.layer_seconds,
        "meta": meta,
    }


def manifest() -> dict[str, Any]:
    """Static description of the matrix (placement table, kernels, cases)."""

    return {
        "schema": TP_MATRIX_SCHEMA_VERSION,
        "supported_tp": list(SUPPORTED_TP_SIZES),
        "canonical_tp": CANONICAL_TP,
        "k_tree_leaf": K_TREE_LEAF,
        "placement": dict(TP_PLACEMENT),
        "kernels": dict(KERNEL_IDS),
        "gemm_contracts": dict(GEMM_CONTRACTS),
        "cases": [asdict(STRICT_CASE)] + [asdict(c) for c in NEGATIVE_CONTROLS + PRIOR_ART_CASES],
        "gemm_routes_sm100": {
            f"tp{tp}": gemm_route_table(K31TPGeometry(), tp) for tp in SUPPORTED_TP_SIZES
        },
        "fixtures": {
            k: {kk: list(vv) if isinstance(vv, tuple) else vv for kk, vv in v.items()}
            for k, v in FIXTURES.items()
        },
    }


def stable_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, default=str)


__all__ = [
    "CANONICAL_TP",
    "FIXTURES",
    "GEMM_CONTRACTS",
    "NEGATIVE_CONTROLS",
    "PRIOR_ART_CASES",
    "STRICT_CASE",
    "SUPPORTED_TP_SIZES",
    "TP_MATRIX_SCHEMA_VERSION",
    "TP_PLACEMENT",
    "BoundaryRecord",
    "BoundaryRecorder",
    "ChainResult",
    "FaultSpec",
    "K31TPGeometry",
    "LayerPlan",
    "TPCase",
    "TPContext",
    "TPMatrixError",
    "WeightBank",
    "canonical_k_chunks",
    "canonical_row_parallel_gemm",
    "collective_tree_check",
    "compare_to_reference",
    "det_gemm_route",
    "gemm_route_table",
    "first_drift",
    "fixture_inputs",
    "layer_plan",
    "manifest",
    "result_to_payload",
    "run_tp_chain",
    "software_fixed_tree",
]
