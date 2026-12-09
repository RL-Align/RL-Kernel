# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 latent-MoE expert parallelism (RFC #924 item 32 ``ep4_ep8_ep16_ep32``).

One latent-MoE layer (896 routed experts, top-16, 2 shared experts) over an NCCL expert-parallel
group of ``R`` ranks. Every rank holds its own tokens (attention-DP x EP layout, global token id
rank-major) and the experts it owns::

    hidden x [T, 7168] --router (#958)--> ids/weights [T, 16]           (replicated gate)
             --latent down (item 21 ref)--> x_lat [T, 3584]
             --dispatch: all-to-all of (x_lat row, p_s, token/slot key) to the expert owner
             --owner: routed experts (item 22 ref) on rows in (expert, global token, slot) order
             --return: reverse all-to-all, rows land in the sender's plan order
             + 2 shared experts (local, replicated)                      slots 16, 17
             --combine (#960 k31_moe_combine): FP32, ascending slot, on the token's home rank
             --latent up (item 21 ref)--> out [T, 7168] --head (Triton det. linear_logp)--> logp

Contract (``K31_EP_PROFILE``):

* Ownership: routed expert ``e`` lives on rank ``e // (896 / R)`` for ``R`` in
  :data:`SUPPORTED_EP_SIZES`; shared experts and the dense first layer are replicated, never
  expert parallel. Any other map (interleaved, rotated, unbalanced, gaps, duplicates, shared
  experts in the map, a dense layer, ranks that disagree) is rejected before any data moves.
* Dispatch order: every owner computes its rows sorted by (expert, global token, slot), the
  EP = 1 order; the receiver checks it (fail closed).
* Combine: on the token's home rank, ascending slot (16 routed in router slot order, then the
  2 shared), FP32, one cast. Byte-for-byte independent of ``R`` and of the token split.
* Router replay (R3): replayed ids replace the top-16 selection; their weights are recomputed
  from this run's logits (#960 ``strict_weights_for_ids``).
* Backward: an upstream gradient ``dout`` goes the same way back (dispatch splits, expert
  backward on the owner, return, slot-order fan-in) plus the router's ``dx`` (#958).

The routed-expert MLP and the latent projections are **reference paths** standing in for RFC
#924 items 22 (``mxfp4_grouped_expert_gemm``) and 21 (``latent_expert_mapping``), both claimed
elsewhere: MXFP4 weights from the #970 shard-invariant synthesizer, dequantized exactly to BF16,
multiplied by the #968 batch-invariant grouped GEMM, SiTU-GLU from #931 with ``p_s`` as its
per-row weight. Each row's bytes depend only on that row and its expert, which is all the EP
contract needs from the expert kernel; :class:`K31ExpertCompute` is the interface an item-22
kernel plugs into.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
import torch.distributed as dist
from torch import Tensor

K31_NUM_ROUTED_EXPERTS = 896
K31_TOP_K = 16
K31_NUM_SHARED_EXPERTS = 2
K31_SLOTS = K31_TOP_K + K31_NUM_SHARED_EXPERTS
K31_HIDDEN = 7168
K31_LATENT = 3584  # routed_expert_hidden_size
K31_MOE_FFN = 3072  # moe_intermediate_size
K31_FIRST_K_DENSE = 1
SUPPORTED_EP_SIZES = (1, 2, 4, 8, 16, 32)

K31_EP_PROFILE = "k31-ep-nccl-a2a-v1"
OWNERSHIP_PROFILE = "k31-ep-ownership-contiguous-v1"
DISPATCH_ORDER = "expert_asc,global_token_asc,slot_asc"
STRICT_COMBINE_ORDER = "slot_asc_fp32_home_rank"
# Non-strict combine orders, kept only as negative controls (the trace must flag them).
CONTROL_COMBINE_ORDERS = ("expert_id_asc_fp32", "ep_rank_partials_fp32")
COMBINE_ORDERS = (STRICT_COMBINE_ORDER, *CONTROL_COMBINE_ORDERS)

REF_EXPERT_KERNEL = "rlk_k31_ref_grouped_bf16_situ_v1"  # item 22 reference, not MXFP4 GEMM
REF_LATENT_KERNEL = "rlk_k31_ref_latent_bf16_v1"  # item 21 reference
KERNEL_IDS = {
    "router": "rlk_k31_router_top16_fma (#958)",
    "dispatch": "nccl_all_to_all_single (byte movement)",
    "experts": REF_EXPERT_KERNEL,
    "latent": REF_LATENT_KERNEL,
    "combine": "rlk_k31_moe_combine (#960)",
    "head": "triton-fused-linear-logp-contract-v1",
    "router_dx": "rlk_k31_router_backward_dx (#958)",
}


class K31EPError(ValueError):
    """An unsupported or inconsistent expert-parallel configuration (fail closed)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


def _ext():
    try:
        return importlib.import_module("rl_engine._C")
    except ImportError as exc:  # pragma: no cover - depends on the build
        raise RuntimeError("rl_engine._C is not built; build the CUDA extension first") from exc


def _sha256(t: Tensor) -> str:
    t = t.detach().contiguous().cpu()
    raw = t if t.dtype == torch.bool else t.view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


# --------------------------------------------------------------------------- ownership


@dataclass(frozen=True)
class K31ExpertOwnership:
    """Owner rank of every routed expert; only the canonical contiguous map is supported."""

    ep_size: int
    owner: tuple[int, ...]

    def __post_init__(self) -> None:
        if isinstance(self.ep_size, bool) or self.ep_size not in SUPPORTED_EP_SIZES:
            raise K31EPError(
                "unsupported_ep_size",
                f"EP size {self.ep_size!r} is not qualified; supported: {SUPPORTED_EP_SIZES}",
            )
        if len(self.owner) != K31_NUM_ROUTED_EXPERTS:
            raise K31EPError(
                "wrong_map_length",
                f"ownership map has {len(self.owner)} entries, expected {K31_NUM_ROUTED_EXPERTS}",
            )
        bad = [r for r in self.owner if not 0 <= r < self.ep_size]
        if bad:
            raise K31EPError(
                "owner_out_of_range", f"owner rank {bad[0]} not in [0, {self.ep_size})"
            )
        per = K31_NUM_ROUTED_EXPERTS // self.ep_size
        counts = [0] * self.ep_size
        for r in self.owner:
            counts[r] += 1
        if any(c != per for c in counts):
            raise K31EPError(
                "unbalanced_map", f"ranks own {sorted(set(counts))} experts, expected {per} each"
            )
        for e, r in enumerate(self.owner):
            if r != e // per:
                raise K31EPError(
                    "non_canonical_map",
                    f"expert {e} is on rank {r}; the strict map puts it on rank {e // per} "
                    "(contiguous ascending blocks)",
                )

    @classmethod
    def contiguous(cls, ep_size: int) -> K31ExpertOwnership:
        if isinstance(ep_size, bool) or ep_size not in SUPPORTED_EP_SIZES:
            raise K31EPError(
                "unsupported_ep_size",
                f"EP size {ep_size!r} is not qualified; supported: {SUPPORTED_EP_SIZES}",
            )
        per = K31_NUM_ROUTED_EXPERTS // ep_size
        return cls(ep_size, tuple(e // per for e in range(K31_NUM_ROUTED_EXPERTS)))

    @classmethod
    def from_owner(cls, owner: Sequence[int]) -> K31ExpertOwnership:
        """From an owner-per-expert list; ``ep_size`` = number of distinct ranks named."""
        owner = tuple(int(r) for r in owner)
        return cls(max(owner) + 1 if owner else 0, owner)

    @classmethod
    def from_rank_experts(cls, rank_experts: Sequence[Sequence[int]]) -> K31ExpertOwnership:
        """From the experts each rank claims; duplicates, gaps and non-routed ids are rejected."""
        owner: list[int | None] = [None] * K31_NUM_ROUTED_EXPERTS
        for rank, experts in enumerate(rank_experts):
            for e in experts:
                e = int(e)
                if K31_NUM_ROUTED_EXPERTS <= e < K31_NUM_ROUTED_EXPERTS + K31_NUM_SHARED_EXPERTS:
                    raise K31EPError(
                        "shared_expert_in_ep_map",
                        f"shared expert {e} is replicated on every rank, not expert parallel",
                    )
                if not 0 <= e < K31_NUM_ROUTED_EXPERTS:
                    raise K31EPError("invalid_expert_id", f"expert id {e} is not a routed expert")
                if owner[e] is not None:
                    raise K31EPError(
                        "duplicate_owner", f"expert {e} claimed by ranks {owner[e]} and {rank}"
                    )
                owner[e] = rank
        missing = [e for e, r in enumerate(owner) if r is None]
        if missing:
            raise K31EPError(
                "unowned_expert", f"{len(missing)} experts have no owner (first: {missing[0]})"
            )
        return cls(len(rank_experts), tuple(int(r) for r in owner if r is not None))

    @property
    def experts_per_rank(self) -> int:
        return K31_NUM_ROUTED_EXPERTS // self.ep_size

    def local_range(self, rank: int) -> tuple[int, int]:
        if not 0 <= rank < self.ep_size:
            raise K31EPError("rank_out_of_range", f"rank {rank} not in [0, {self.ep_size})")
        per = self.experts_per_rank
        return rank * per, (rank + 1) * per

    def owner_tensor(self, device: torch.device | str) -> Tensor:
        return torch.tensor(self.owner, dtype=torch.int32, device=device)

    def digest(self) -> str:
        payload = f"{OWNERSHIP_PROFILE}|{self.ep_size}|" + ",".join(map(str, self.owner))
        return hashlib.sha256(payload.encode()).hexdigest()

    def digest64(self) -> int:
        return int.from_bytes(bytes.fromhex(self.digest())[:8], "little", signed=True)


def check_group_ownership(own: K31ExpertOwnership, group=None) -> None:
    """Every rank's map must match the group: same EP size = world size, same digest.

    All ranks exchange ``(ep_size, digest)`` first and then judge, so a mismatch makes every
    rank raise together instead of leaving some in a later collective.
    """
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    dev = torch.device("cuda", torch.cuda.current_device())
    mine = torch.tensor([own.ep_size, own.digest64()], dtype=torch.int64, device=dev)
    allv = torch.empty(world, 2, dtype=torch.int64, device=dev)
    dist.all_gather_into_tensor(allv, mine, group=group)
    host = allv.cpu().tolist()
    sizes = sorted({s for s, _ in host})
    if sizes != [world]:
        raise K31EPError(
            "ep_world_mismatch",
            f"ranks declare EP sizes {sizes} for a group of {world} (this rank: {rank})",
        )
    if len({d for _, d in host}) != 1:
        bad = [r for r, (_, d) in enumerate(host) if d != host[0][1]]
        raise K31EPError("ownership_digest_mismatch", f"ranks {bad} hold a different map")


def k31_ep_layer_role(layer_idx: int, first_k_dense_replace: int = K31_FIRST_K_DENSE) -> str:
    """``dense_replicated`` for the dense first layer(s), else ``latent_moe_ep``."""
    if layer_idx < 0:
        raise K31EPError("invalid_layer_index", f"layer index {layer_idx} < 0")
    return "dense_replicated" if layer_idx < first_k_dense_replace else "latent_moe_ep"


def require_ep_layer(layer_idx: int, first_k_dense_replace: int = K31_FIRST_K_DENSE) -> None:
    if k31_ep_layer_role(layer_idx, first_k_dense_replace) != "latent_moe_ep":
        raise K31EPError(
            "dense_layer_not_expert_parallel",
            f"layer {layer_idx} is the dense first layer; it is replicated, not expert parallel",
        )


# --------------------------------------------------------------------------- reference kernels


def grouped_rows_matmul(x: Tensor, w: Tensor, ids: Tensor) -> Tensor:
    """``out[m] = BF16(x[m] @ w[ids[m]].T)``: #968's batch-invariant grouped row GEMM.

    ``x`` BF16 ``[M, K]``, ``w`` BF16 ``[E, N, K]``, ``ids`` int32 ``[M]``. Every output element
    is one fixed-order FP32 dot product of its own row (``k31_grouped_expert_lora_down``), so a
    row's bytes do not depend on the other rows, the row count or their order.
    """
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError("grouped_rows_matmul takes BF16 x and w")
    if x.shape[1] % 8 or w.shape[1] % 4:
        raise ValueError("K must be a multiple of 8 and N of 4 (the kernel's vector path)")
    return _ext().k31_grouped_expert_lora_down(x.contiguous(), w, ids.contiguous())


def dense_rows_matmul(x: Tensor, w: Tensor) -> Tensor:
    """``BF16(x @ w.T)`` for one ``[N, K]`` weight (``w`` viewed as one expert)."""
    ids = torch.zeros(x.shape[0], dtype=torch.int32, device=x.device)
    return grouped_rows_matmul(x, w.unsqueeze(0), ids)


def _mx_shift(k: int) -> int:
    """E8M0 exponent shift that brings the synthesized MXFP4 rows to std ~ 1 / sqrt(k)."""
    return max(0, round(math.log2(1.2 * math.sqrt(k))))


def synth_expert_weights(
    experts: Sequence[int], n: int, k: int, seed: int, device: torch.device | str, chunk: int = 8
) -> Tensor:
    """BF16 ``[len(experts), n, k]``: exact dequantization of #970-synthesized MXFP4 weights.

    Expert ``e`` is rows ``[e * n, (e + 1) * n)`` of one shard-invariant MXFP4 matrix, so every
    rank synthesizes its own experts and gets the same bytes as an EP = 1 process would.
    """
    from rl_engine.moe.mx_format import MXTensor, mx_dequantize
    from rl_engine.validation.k31_capacity_fixture.fixtures import synth_mxfp4

    experts = list(experts)
    out = torch.empty(len(experts), n, k, dtype=torch.bfloat16, device=device)
    shift = _mx_shift(k)
    i = 0
    while i < len(experts):
        j = i + 1  # runs of consecutive expert ids are one synth call
        while j < len(experts) and j - i < chunk and experts[j] == experts[j - 1] + 1:
            j += 1
        codes, scales = synth_mxfp4(j - i, n * k, seed, row_offset=experts[i])
        scales = scales - shift  # 120..127 -> 2^-7..2^0, minus the shift: no underflow
        mx = MXTensor(codes, scales, "e2m1", (j - i, n * k))
        out[i:j] = mx_dequantize(mx).view(j - i, n, k).to(torch.bfloat16)
        i = j
    return out


class K31ExpertCompute(Protocol):
    """Row-local expert MLP: what an item-22 kernel must provide to run under this EP path."""

    kernel_id: str

    def forward(self, x_rows: Tensor, local_ids: Tensor, p_s: Tensor) -> tuple[Tensor, Any]:
        """``x_rows`` BF16 ``[M, D]``, ``local_ids`` int32 ``[M]``, ``p_s`` FP32 ``[M]``.

        Rows arrive grouped by local expert, ascending (``require_grouped_rows``)."""
        ...

    def backward(self, ctx: Any, dy_rows: Tensor) -> tuple[Tensor, Tensor]:
        """``(dx_rows BF16 or FP32 [M, D], dp_s FP32 [M])``."""
        ...


class K31ReferenceExperts:
    """REFERENCE routed/shared expert MLP (stands in for RFC #924 item 22; not MXFP4 GEMM).

    ``y = BF16(SiTU-GLU(BF16(x @ W1[e].T), p_s) @ W2[e].T)`` with W1 ``[2F, D]`` (gate rows then
    up rows) and W2 ``[D, F]`` the exact BF16 values of MXFP4 weights. Backward:
    ``dh = BF16(dy @ W2)``, SiTU-GLU backward (``dz``, ``dp_s``), ``dx = BF16(dz @ W1)``.
    """

    kernel_id = REF_EXPERT_KERNEL

    def __init__(
        self,
        experts: Sequence[int],
        *,
        latent: int,
        ffn: int,
        seed: int,
        device: torch.device | str,
        beta: float = 4.0,
        linear_beta: float | None = 25.0,
        backward: bool = True,
        weights: tuple[Tensor, Tensor] | None = None,
    ) -> None:
        self.experts = tuple(int(e) for e in experts)
        self.latent, self.ffn = latent, ffn
        self.beta, self.linear_beta = beta, linear_beta
        if weights is None:
            w1 = synth_expert_weights(self.experts, 2 * ffn, latent, seed, device)
            w2 = synth_expert_weights(self.experts, latent, ffn, seed + 1, device)
        else:
            w1, w2 = weights
        self.w1, self.w2 = w1, w2
        self.w1t: Tensor | None = None
        self.w2t: Tensor | None = None
        if backward:
            self.w1t = w1.transpose(1, 2).contiguous()  # [E, D, 2F]
            self.w2t = w2.transpose(1, 2).contiguous()  # [E, F, D]

    def subset(self, lo: int, hi: int) -> K31ReferenceExperts:
        """Experts ``[lo, hi)`` of this object (positions, not ids) as views: no new memory."""
        sub = object.__new__(K31ReferenceExperts)
        sub.experts = self.experts[lo:hi]
        sub.latent, sub.ffn = self.latent, self.ffn
        sub.beta, sub.linear_beta = self.beta, self.linear_beta
        sub.w1, sub.w2 = self.w1[lo:hi], self.w2[lo:hi]
        sub.w1t = None if self.w1t is None else self.w1t[lo:hi]
        sub.w2t = None if self.w2t is None else self.w2t[lo:hi]
        return sub

    def forward(self, x_rows: Tensor, local_ids: Tensor, p_s: Tensor) -> tuple[Tensor, Any]:
        from rl_engine.ops.activation.situ_glu import situ_glu

        if x_rows.shape[0] == 0:
            return x_rows.new_empty(0, self.latent), None
        z = grouped_rows_matmul(x_rows, self.w1, local_ids)
        h = situ_glu(
            z, beta=self.beta, linear_beta=self.linear_beta, routing_weights=p_s.contiguous()
        )
        return grouped_rows_matmul(h, self.w2, local_ids), (z, p_s, local_ids)

    def backward(self, ctx: Any, dy_rows: Tensor) -> tuple[Tensor, Tensor]:
        from rl_engine.ops.activation.situ_glu import situ_glu

        if ctx is None:
            return dy_rows.new_empty(0, self.latent), dy_rows.new_empty(0, dtype=torch.float32)
        if self.w1t is None or self.w2t is None:
            raise RuntimeError("these experts were built without backward weights")
        z, p_s, ids = ctx
        dh = grouped_rows_matmul(dy_rows.to(torch.bfloat16), self.w2t, ids)
        zz = z.detach().requires_grad_(True)
        ww = p_s.detach().contiguous().requires_grad_(True)
        with torch.enable_grad():
            h = situ_glu(zz, beta=self.beta, linear_beta=self.linear_beta, routing_weights=ww)
            dz, dp = torch.autograd.grad(h, (zz, ww), dh)
        return grouped_rows_matmul(dz.contiguous(), self.w1t, ids), dp.float()


SM90_MX_EXPERT_KERNEL = "rlk_cuda_strict_p5_sm90_fused_mlp (DSv4 clamp-SwiGLU stand-in)"


def synth_expert_mx(
    experts: Sequence[int], n: int, k: int, seed: int, device: torch.device | str
) -> Any:
    """The MXFP4 weights :func:`synth_expert_weights` dequantizes, kept as an ``MXTensor``."""
    from rl_engine.moe.mx_format import MXTensor
    from rl_engine.validation.k31_capacity_fixture.fixtures import synth_mxfp4

    experts = list(experts)
    codes = torch.empty(len(experts), n, k // 2, dtype=torch.uint8, device=device)
    scales = torch.empty(len(experts), n, k // 32, dtype=torch.uint8, device=device)
    shift = _mx_shift(k)
    for i, e in enumerate(experts):
        c, sc = synth_mxfp4(1, n * k, seed, row_offset=e)
        codes[i] = c.view(n, k // 2)
        scales[i] = (sc - shift).view(n, k // 32)
    return MXTensor(codes, scales, "e2m1", (len(experts), n, k))


class K31Sm90MxExperts:
    """SM90-only MXFP4 expert path for the H100 handoff (``Sm90FusedMoeMlp``, P5 profile).

    Same synthesized MXFP4 weights as :class:`K31ReferenceExperts`, run by the repo's strict
    MXFP8 x MXFP4 WGMMA kernel. Its activation is DSv4 clamp-SwiGLU, not SiTU-GLU, so this is
    an EP qualification of the existing strict MXFP4 kernel family, not the item-22 kernel.
    Needs an SM90 device and a ``KERNEL_ALIGN_MOE_SM90=1`` build; fails closed elsewhere.

    Every instance owns its backend. The backend caches prepared weights by data pointer,
    and an EP slice made by :meth:`subset` is a view whose first slice starts at the same
    address as the full set; a shared backend would rebuild its caches on every switch
    between the slice and the full set (rank 0 holds both). The backend runs with
    ``preexpand=False``: no per-call or persisted E4M3 / BF16 weight scratch (898 experts
    at FFN 3072 would persist about 30 GB per instance), and one kernel path for every
    batch size. The backend documents the expanded and in-kernel paths as byte-identical.
    """

    kernel_id = SM90_MX_EXPERT_KERNEL

    def __init__(
        self,
        experts: Sequence[int],
        *,
        latent: int,
        ffn: int,
        seed: int,
        device: torch.device | str,
        backward: bool = True,
        weights: tuple[Any, Any] | None = None,
    ) -> None:
        dev = torch.device(device)
        if torch.cuda.get_device_capability(dev) != (9, 0):
            raise K31EPError("sm90_required", "the P5 MXFP4 expert kernel is SM90-only")
        self.experts = tuple(int(e) for e in experts)
        self.latent, self.ffn = latent, ffn
        if weights is None:
            weights = (
                synth_expert_mx(self.experts, 2 * ffn, latent, seed, dev),
                synth_expert_mx(self.experts, latent, ffn, seed + 1, dev),
            )
        self.w1, self.w2 = weights
        self.backend = self._make_backend()

    @staticmethod
    def _make_backend() -> Any:
        from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp

        return Sm90FusedMoeMlp(preexpand=False)

    def subset(self, lo: int, hi: int) -> K31Sm90MxExperts:
        from rl_engine.moe.mx_format import MXTensor

        def cut(w: Any) -> Any:
            return MXTensor(w.codes[lo:hi], w.scales[lo:hi], w.elem_format, (hi - lo, *w.shape[1:]))

        sub = object.__new__(K31Sm90MxExperts)
        sub.experts = self.experts[lo:hi]
        sub.latent, sub.ffn = self.latent, self.ffn
        sub.w1, sub.w2 = cut(self.w1), cut(self.w2)
        sub.backend = self._make_backend()  # own caches: the slice aliases the full set
        return sub

    def _batch(self, x_rows: Tensor, local_ids: Tensor, p_s: Tensor) -> Any:
        from rl_engine.moe.backends.sm90_fused_mlp import PROFILE
        from rl_engine.moe.contract import ExpertBatch

        bounds = torch.arange(len(self.experts) + 1, device=x_rows.device, dtype=local_ids.dtype)
        offsets = torch.searchsorted(local_ids.contiguous(), bounds).to(torch.int32)
        m = x_rows.shape[0]
        return ExpertBatch(
            x=x_rows,
            expert_offsets=offsets,
            p_s=p_s.float().contiguous(),
            w1=self.w1,
            w2=self.w2,
            lora=None,
            output_slot=torch.arange(m, device=x_rows.device, dtype=torch.int32),
            numeric_profile=PROFILE,
        )

    def forward(self, x_rows: Tensor, local_ids: Tensor, p_s: Tensor) -> tuple[Tensor, Any]:
        from rl_engine.kernels.ops.cuda.moe.mxfp8_act_quant import mxfp8_act_quant_fwd_cuda

        if x_rows.shape[0] == 0:
            return x_rows.new_empty(0, self.latent), None
        batch = self._batch(x_rows, local_ids, p_s)
        x_q = mxfp8_act_quant_fwd_cuda(x_rows)
        return self.backend.forward(batch, x_q), (batch, x_q)

    def backward(self, ctx: Any, dy_rows: Tensor) -> tuple[Tensor, Tensor]:
        if ctx is None:
            return dy_rows.new_empty(0, self.latent, dtype=torch.float32), dy_rows.new_empty(
                0, dtype=torch.float32
            )
        batch, x_q = ctx
        dx, dp = self.backend.backward(batch, x_q, dy_rows.to(torch.bfloat16))
        return dx, dp.float()


EXPERT_BACKENDS: dict[str, Any] = {"ref": K31ReferenceExperts, "sm90mx": K31Sm90MxExperts}


# --------------------------------------------------------------------------- exchange


def _all_to_all(src: Tensor, out_rows: int, out_splits, in_splits, group) -> Tensor:
    out = torch.empty((out_rows, *src.shape[1:]), dtype=src.dtype, device=src.device)
    dist.all_to_all_single(
        out,
        src.contiguous(),
        output_split_sizes=out_splits,
        input_split_sizes=in_splits,
        group=group,
    )
    return out


@dataclass
class K31EPExchange:
    """One dispatch: what the return trip and the backward need."""

    perm: Tensor  # int64 [Q]: plan row q is routed pair perm[q] (= token * 16 + slot)
    local_perm: Tensor  # int64 [Q_in]: computed row i is arrival row local_perm[i]
    send_splits: list[int]
    recv_splits: list[int]
    local_ids: Tensor  # int32 [Q_in], expert index inside this rank
    recv_keys: Tensor  # int64 [Q_in], global token * 16 + slot of each computed row
    recv_experts: Tensor  # int32 [Q_in], global expert id of each computed row
    send_counts: Tensor  # int32 [896] rows this rank sends per expert
    recv_counts: Tensor  # int32 [R * E_local] rows received per (source, local expert)


class K31EPDispatcher:
    """NCCL all-to-all dispatch/return for one ownership map (``group=None``: EP = 1, local)."""

    def __init__(self, own: K31ExpertOwnership, rank: int, group=None) -> None:
        self.own, self.rank, self.group = own, rank, group
        self.lo, self.hi = own.local_range(rank)
        if own.ep_size > 1 and group is None and not dist.is_initialized():
            raise K31EPError("no_process_group", f"EP {own.ep_size} needs a process group")
        if own.ep_size > 1 and dist.get_world_size(group) != own.ep_size:
            raise K31EPError(
                "ep_world_mismatch",
                f"EP {own.ep_size} map on a group of {dist.get_world_size(group)} ranks",
            )

    def _a2a(self, t: Tensor, out_splits, in_splits) -> Tensor:
        if self.own.ep_size == 1:
            return t
        return _all_to_all(t, sum(out_splits), out_splits, in_splits, self.group)

    def dispatch(
        self, x_lat: Tensor, ids16: Tensor, p16: Tensor, token_base: int
    ) -> tuple[Tensor, Tensor, K31EPExchange]:
        """Send each routed pair's row to its owner; return ``(rows, p_s, exchange)``.

        ``rows``/``p_s`` are in this rank's compute order: (local expert, global token, slot).
        """
        world, per = self.own.ep_size, self.own.experts_per_rank
        dev = x_lat.device
        t = ids16.shape[0]
        flat = ids16.reshape(-1).long()
        sorted_e, perm = torch.sort(flat, stable=True)  # (expert, token, slot)
        send_counts = torch.bincount(flat, minlength=K31_NUM_ROUTED_EXPERTS).to(torch.int32)
        if world > 1:
            recv_counts = torch.empty_like(send_counts)
            dist.all_to_all_single(recv_counts, send_counts, group=self.group)
        else:
            recv_counts = send_counts.clone()
        host = torch.stack([send_counts, recv_counts]).cpu()  # the one host sync
        send_splits = host[0].view(world, per).sum(1).tolist()
        recv_splits = host[1].view(world, per).sum(1).tolist()

        token = torch.div(perm, K31_TOP_K, rounding_mode="floor")
        keys = perm + token_base * K31_TOP_K  # global token * 16 + slot
        rows = self._a2a(x_lat.index_select(0, token), recv_splits, send_splits)
        p_s = self._a2a(p16.reshape(-1).float().index_select(0, perm), recv_splits, send_splits)
        keys_in = self._a2a(keys, recv_splits, send_splits)

        total = sum(recv_splits)
        expert_of_arrival = torch.repeat_interleave(
            torch.arange(per, device=dev).repeat(world),
            recv_counts.to(dev, torch.int64),
            output_size=total,
        )
        local_e, local_perm = torch.sort(expert_of_arrival, stable=True)
        keys_l = keys_in[local_perm]
        if total > 1:  # the (expert, global token, slot) order is part of the contract
            step_e = local_e[1:] - local_e[:-1]
            ok = (step_e > 0) | ((step_e == 0) & (keys_l[1:] > keys_l[:-1]))
            if not bool(ok.all()):
                raise K31EPError("dispatch_order_violation", f"rank {self.rank}: rows out of order")
        del t
        ex = K31EPExchange(
            perm=perm,
            local_perm=local_perm,
            send_splits=send_splits,
            recv_splits=recv_splits,
            local_ids=local_e.to(torch.int32),
            recv_keys=keys_l,
            recv_experts=(local_e + self.lo).to(torch.int32),
            send_counts=send_counts,
            recv_counts=recv_counts,
        )
        return rows[local_perm], p_s[local_perm], ex

    def send(self, t: Tensor, ex: K31EPExchange) -> Tensor:
        """A per-plan-row tensor to the owners, in their compute order."""
        return self._a2a(t, ex.recv_splits, ex.send_splits)[ex.local_perm]

    def ret(self, y_local: Tensor, ex: K31EPExchange) -> Tensor:
        """Owner outputs back to the senders, in each sender's plan order."""
        arrival = torch.empty_like(y_local)
        arrival[ex.local_perm] = y_local
        return self._a2a(arrival, ex.send_splits, ex.recv_splits)

    @staticmethod
    def to_pairs(plan_rows: Tensor, ex: K31EPExchange) -> Tensor:
        """Plan order -> routed-pair order (``token * 16 + slot``)."""
        out = torch.empty_like(plan_rows)
        out[ex.perm] = plan_rows
        return out


# --------------------------------------------------------------------------- the layer


@dataclass(frozen=True)
class K31EPFixtureConfig:
    """Deterministic EP fixture. Real K3.1 shapes except ``ffn`` / ``vocab`` when reduced."""

    latent: int = K31_LATENT
    ffn: int = K31_MOE_FFN
    vocab: int = 32768
    seed: int = 20261206
    logit_std: float = 1.5
    head_scale: float = 0.02

    @property
    def seeds(self) -> dict[str, int]:
        s = self.seed
        return {
            "gate": s,
            "bias": s + 1,
            "down": s + 2,
            "up": s + 3,
            "head": s + 4,
            "experts": s + 16,
            "tokens": s + 32,
            "dout": s + 33,
        }


@dataclass
class K31EPRankTrace:
    """What one rank did, for the per-rank record and the cross-EP comparison."""

    rank: int
    ep_size: int
    token_base: int
    n_tokens: int
    ownership_digest: str
    ids16: Tensor  # int32 [T, 16] selected experts, router slot order
    owner_ranks: Tensor  # int32 [T, 18] owner of each combine slot (-1: replicated shared)
    combine_order: str
    combine_seq: Tensor  # int32 [T, 18] expert ids in the order they were summed
    recv_keys: Tensor  # int64 [Q_in] (global token * 16 + slot) computed here, in order
    recv_experts: Tensor  # int32 [Q_in]
    send_splits: list[int]
    recv_splits: list[int]
    routing_digest_u64: list[int]  # #977 ep_token_ownership_map per-owner digest
    timings_ms: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "ep_size": self.ep_size,
            "token_base": self.token_base,
            "n_tokens": self.n_tokens,
            "ownership_digest": self.ownership_digest,
            "selected_ids_sha256": _sha256(self.ids16),
            "combine_order": self.combine_order,
            "combine_seq_sha256": _sha256(self.combine_seq),
            "owner_ranks_sha256": _sha256(self.owner_ranks),
            "received_rows": int(self.recv_keys.numel()),
            "received_order_sha256": _sha256(
                torch.stack([self.recv_experts.long().cpu(), self.recv_keys.cpu()])
            ),
            "send_splits": list(self.send_splits),
            "recv_splits": list(self.recv_splits),
            "routing_digest_u64": [f"0x{v:016x}" for v in self.routing_digest_u64],
            "timings_ms": dict(self.timings_ms),
        }


@dataclass
class K31EPResult:
    out: Tensor  # BF16 [T, 7168]
    logp: Tensor  # FP32 [T]
    ids16: Tensor  # int32 [T, 16]
    weights16: Tensor  # FP32 [T, 16]
    dx: Tensor | None  # FP32 [T, 7168]
    trace: K31EPRankTrace
    lat_fp32: Tensor | None = None  # diagnostic: the latent combine in FP32, before the cast


def require_grouped_rows(local_ids: Tensor, what: str) -> None:
    """The ``K31ExpertCompute`` input contract: rows grouped by local expert, ascending.

    Grouped backends (the SM90 kernel) read one contiguous segment per expert from
    offsets; unsorted ids would silently give rows to the wrong expert. One device sync.
    """
    if local_ids.numel() > 1 and bool((local_ids[1:] < local_ids[:-1]).any()):
        raise K31EPError("ungrouped_expert_rows", f"{what} expert rows are not grouped by expert")


class K31LatentMoEEP:
    """One K3.1 latent-MoE layer on an expert-parallel group (see the module docstring)."""

    def __init__(
        self,
        cfg: K31EPFixtureConfig,
        own: K31ExpertOwnership,
        rank: int,
        group=None,
        *,
        layer_idx: int = 1,
        device: torch.device | str = "cuda",
        backward: bool = True,
        experts: Any = None,
        shared: Any = None,
        expert_backend: str = "ref",
        replicated: dict[str, Tensor] | None = None,
    ) -> None:
        from rl_engine.contracts.operators.k31_router import K31RouterContract

        require_ep_layer(layer_idx)
        self.cfg, self.own, self.rank, self.layer_idx = cfg, own, rank, layer_idx
        self.device = torch.device(device)
        self.dispatcher = K31EPDispatcher(own, rank, group)
        self.contract = K31RouterContract()
        self.replicated = replicated or self.build_replicated(cfg, self.device, backward)
        lo, hi = own.local_range(rank)

        if expert_backend not in EXPERT_BACKENDS:
            raise K31EPError(
                "unknown_expert_backend", f"{expert_backend!r}; use {list(EXPERT_BACKENDS)}"
            )
        expert_cls = EXPERT_BACKENDS[expert_backend]

        def build(ids: Sequence[int]) -> Any:
            return expert_cls(
                ids,
                latent=cfg.latent,
                ffn=cfg.ffn,
                seed=cfg.seeds["experts"],
                device=self.device,
                backward=backward,
            )

        self.experts = experts or build(range(lo, hi))
        if self.experts.experts != tuple(range(lo, hi)):
            raise K31EPError(
                "local_experts_mismatch", f"rank {rank} must hold experts [{lo}, {hi})"
            )
        shared_ids = range(K31_NUM_ROUTED_EXPERTS, K31_NUM_ROUTED_EXPERTS + K31_NUM_SHARED_EXPERTS)
        self.shared = shared or build(shared_ids)
        self.owner_t = own.owner_tensor(self.device)

    @staticmethod
    def build_replicated(
        cfg: K31EPFixtureConfig, device: torch.device, backward: bool = True
    ) -> dict[str, Tensor]:
        """Gate, bias, latent projections and LM head: identical bytes on every rank."""
        from rl_engine.validation.k31_capacity_fixture.fixtures import synth_bf16

        s = cfg.seeds
        unit = math.sqrt(3.0)  # synth_bf16 is uniform in [-scale, scale): std scale / sqrt(3)
        with torch.cuda.device(device):
            gate = (
                synth_bf16(
                    K31_NUM_ROUTED_EXPERTS,
                    K31_HIDDEN,
                    s["gate"],
                    scale=unit * cfg.logit_std / math.sqrt(K31_HIDDEN),
                )
                .float()
                .contiguous()
            )
            bias = synth_bf16(1, K31_NUM_ROUTED_EXPERTS, s["bias"], scale=0.01).float().view(-1)
            down = synth_bf16(cfg.latent, K31_HIDDEN, s["down"], scale=unit / math.sqrt(K31_HIDDEN))
            up = synth_bf16(K31_HIDDEN, cfg.latent, s["up"], scale=unit / math.sqrt(cfg.latent))
            head = synth_bf16(cfg.vocab, K31_HIDDEN, s["head"], scale=cfg.head_scale)
        rep = {"gate": gate, "bias": bias.contiguous(), "down": down, "up": up, "head": head}
        if backward:
            rep["down_t"] = down.t().contiguous()
            rep["up_t"] = up.t().contiguous()
        return rep

    # ---------------------------------------------------------------- inputs
    def make_tokens(self, token_base: int, n: int) -> tuple[Tensor, Tensor, Tensor]:
        """``(x BF16 [n, 7168], targets int64 [n], dout BF16 [n, 7168])`` of global tokens
        ``[token_base, token_base + n)``: the same bytes whichever rank synthesizes them."""
        from rl_engine.validation.k31_capacity_fixture.fixtures import synth_bf16

        s = self.cfg.seeds
        with torch.cuda.device(self.device):
            x = synth_bf16(n, K31_HIDDEN, s["tokens"], row_offset=token_base, scale=math.sqrt(3))
            dout = synth_bf16(n, K31_HIDDEN, s["dout"], row_offset=token_base, scale=0.05)
        g = torch.arange(token_base, token_base + n, dtype=torch.int64, device=self.device)
        targets = (g * 2654435761 + s["tokens"]) % self.cfg.vocab
        return x, targets, dout

    # ---------------------------------------------------------------- stages
    def route(self, x: Tensor, replay_ids: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        from rl_engine.ops.moe.k31_moe_layer import strict_weights_for_ids
        from rl_engine.ops.router.k31_router import k31_gate_logits, k31_router_forward

        rep = self.replicated
        if x.shape[0] == 0:  # a rank without tokens still joins every collective
            dev = x.device
            return (
                torch.empty(0, K31_TOP_K, dtype=torch.float32, device=dev),
                torch.empty(0, K31_TOP_K, dtype=torch.int32, device=dev),
                torch.empty(0, K31_NUM_ROUTED_EXPERTS, dtype=torch.float32, device=dev),
            )
        if replay_ids is None:
            w16, ids16, logits = k31_router_forward(x, rep["gate"], rep["bias"], self.contract)
            return w16, ids16, logits
        ids = replay_ids.to(device=x.device, dtype=torch.int32).contiguous()
        if ids.shape != (x.shape[0], K31_TOP_K):
            raise K31EPError(
                "replay_shape", f"replay ids {tuple(ids.shape)} for {x.shape[0]} tokens"
            )
        if ids.numel():
            if bool(((ids < 0) | (ids >= K31_NUM_ROUTED_EXPERTS)).any()):
                raise K31EPError("replay_invalid_expert", "replayed id outside [0, 896)")
            srt = ids.sort(1).values
            if bool((srt[:, 1:] == srt[:, :-1]).any()):
                raise K31EPError("replay_duplicate_expert", "a token replays one expert twice")
        logits = k31_gate_logits(x, rep["gate"])
        return strict_weights_for_ids(logits, ids, self.contract.routed_scaling_factor), ids, logits

    def _combine(self, rows: Tensor, inv: Tensor, all_ids: Tensor, order: str, dtype) -> Tensor:
        from rl_engine.kernels.ops.cuda.moe.k31_combine import k31_moe_combine_cuda
        from rl_engine.kernels.ops.pytorch.moe.k31_combine import ep_rank_combine

        if inv.shape[0] == 0:
            return torch.empty(0, rows.shape[1], dtype=dtype, device=rows.device)
        if order == STRICT_COMBINE_ORDER:
            return k31_moe_combine_cuda(rows, inv, dtype)
        if order == "expert_id_asc_fp32":
            by_e = torch.argsort(all_ids, dim=1, stable=True)
            return k31_moe_combine_cuda(rows, inv.gather(1, by_e).contiguous(), dtype)
        if order == "ep_rank_partials_fp32":
            return ep_rank_combine(rows, inv, all_ids, self.own.experts_per_rank, dtype)
        raise K31EPError(
            "unsupported_combine_order", f"combine order {order!r}; use {COMBINE_ORDERS}"
        )

    def forward(
        self,
        x: Tensor,
        targets: Tensor,
        *,
        token_base: int,
        replay_ids: Tensor | None = None,
        combine_order: str = STRICT_COMBINE_ORDER,
        dout: Tensor | None = None,
        diag: bool = False,
    ) -> K31EPResult:
        """Forward (and with ``dout``, the backward to ``x``) of this rank's ``T`` tokens."""
        from rl_engine.backends.shared.triton.logprob.linear_logp import (
            triton_deterministic_linear_logp,
        )
        from rl_engine.ops.router.k31_router import k31_router_backward_dx
        from rl_engine.validation.distributed.k31_ownership_trace import ep_token_ownership_map

        if combine_order not in COMBINE_ORDERS:
            raise K31EPError("unsupported_combine_order", f"combine order {combine_order!r}")
        rep, d = self.replicated, self.dispatcher
        t_n = x.shape[0]
        tm: dict[str, float] = {}

        def tick(name: str, t0: float) -> float:
            torch.cuda.synchronize(self.device)
            now = time.perf_counter()
            tm[name] = tm.get(name, 0.0) + (now - t0) * 1e3
            return now

        with torch.no_grad():
            t0 = time.perf_counter()
            w16, ids16, logits = self.route(x, replay_ids)
            x_lat = dense_rows_matmul(x, rep["down"])
            t0 = tick("router_latent", t0)
            rows, p_s, ex = d.dispatch(x_lat, ids16, w16, token_base)
            t0 = tick("dispatch", t0)
            require_grouped_rows(ex.local_ids, "routed")
            y_local, ctx = self.experts.forward(rows, ex.local_ids, p_s)
            t0 = tick("experts", t0)
            y_pairs = d.to_pairs(d.ret(y_local, ex), ex)
            t0 = tick("return", t0)
            # Shared rows expert-major (every token for shared expert 0, then 1), like the
            # routed rows: grouped backends (SM90) take one contiguous segment per expert.
            sh_ids = torch.arange(K31_NUM_SHARED_EXPERTS, device=x.device, dtype=torch.int32)
            sh_ids = sh_ids.repeat_interleave(t_n)
            sh_rows = x_lat.repeat(K31_NUM_SHARED_EXPERTS, 1)
            sh_ps = torch.ones(sh_rows.shape[0], dtype=torch.float32, device=x.device)
            require_grouped_rows(sh_ids, "shared")
            y_sh, sh_ctx = self.shared.forward(sh_rows, sh_ids, sh_ps)
            all_rows = torch.cat([y_pairs, y_sh]) if t_n else y_pairs
            ar = torch.arange(t_n, device=x.device)
            inv = torch.cat(
                [
                    ar[:, None] * K31_TOP_K + torch.arange(K31_TOP_K, device=x.device),
                    t_n * K31_TOP_K
                    + torch.arange(K31_NUM_SHARED_EXPERTS, device=x.device) * t_n
                    + ar[:, None],
                ],
                1,
            )
            sh_glob = torch.arange(
                K31_NUM_ROUTED_EXPERTS,
                K31_NUM_ROUTED_EXPERTS + K31_NUM_SHARED_EXPERTS,
                device=x.device,
                dtype=torch.int32,
            ).expand(t_n, -1)
            all_ids = torch.cat([ids16.int(), sh_glob], 1)
            lat_out = self._combine(all_rows, inv, all_ids, combine_order, torch.bfloat16)
            lat_fp32 = (
                self._combine(all_rows, inv, all_ids, combine_order, torch.float32)
                if diag
                else None
            )
            out = dense_rows_matmul(lat_out, rep["up"])
            t0 = tick("combine_up", t0)
            if t_n:
                logp, _ = triton_deterministic_linear_logp(out, rep["head"], targets)
            else:
                logp = torch.empty(0, dtype=torch.float32, device=x.device)
            t0 = tick("head", t0)

            dx = None
            if dout is not None:
                d_lat = dense_rows_matmul(dout.to(torch.bfloat16), rep["up_t"])
                token = torch.div(ex.perm, K31_TOP_K, rounding_mode="floor")
                dy_local = d.send(d_lat.index_select(0, token), ex)
                dx_local, dp_local = self.experts.backward(ctx, dy_local)
                dx_pairs = d.to_pairs(d.ret(dx_local, ex), ex)
                dp_pairs = d.to_pairs(d.ret(dp_local, ex), ex)
                dx_sh, _ = self.shared.backward(sh_ctx, d_lat.repeat(K31_NUM_SHARED_EXPERTS, 1))
                if t_n and dx_sh.dtype != dx_pairs.dtype:
                    dx_sh = dx_sh.float()
                    dx_pairs = dx_pairs.float()
                fan_rows = torch.cat([dx_pairs, dx_sh]) if t_n else dx_pairs
                dx_lat = self._combine(fan_rows, inv, all_ids, combine_order, torch.float32)
                dx = dense_rows_matmul(dx_lat.to(torch.bfloat16), rep["down_t"]).float()
                if t_n:
                    dx = dx + k31_router_backward_dx(
                        logits, ids16, dp_pairs.view(t_n, K31_TOP_K), rep["gate"], self.contract
                    )
                tick("backward", t0)

            own_map = (
                ep_token_ownership_map(ids16, K31_NUM_ROUTED_EXPERTS, self.own.ep_size)
                if t_n
                else None
            )
            if own_map is not None:
                sent = own_map.rank_counts.cpu().tolist()
                if sent != ex.send_splits:
                    raise K31EPError(
                        "ownership_count_mismatch",
                        f"rank {self.rank}: #977 owner counts {sent} != send splits",
                    )
            owner_slots = torch.cat([self.owner_t[ids16.long()], torch.full_like(sh_glob, -1)], 1)
            if combine_order == STRICT_COMBINE_ORDER:
                seq = all_ids
            else:
                seq = all_ids.gather(1, torch.argsort(all_ids, dim=1, stable=True))
        trace = K31EPRankTrace(
            rank=self.rank,
            ep_size=self.own.ep_size,
            token_base=token_base,
            n_tokens=t_n,
            ownership_digest=self.own.digest(),
            ids16=ids16.int().cpu(),
            owner_ranks=owner_slots.int().cpu(),
            combine_order=combine_order,
            combine_seq=seq.int().cpu(),
            recv_keys=ex.recv_keys.cpu(),
            recv_experts=ex.recv_experts.cpu(),
            send_splits=list(ex.send_splits),
            recv_splits=list(ex.recv_splits),
            routing_digest_u64=[] if own_map is None else list(own_map.rank_digests_u64),
            timings_ms=tm,
        )
        return K31EPResult(out, logp, ids16, w16, dx, trace, lat_fp32)


# --------------------------------------------------------------------------- validation


def reference_owner_rows(ids16_global: Tensor, own: K31ExpertOwnership) -> list[Tensor]:
    """For each owner rank, the EP = 1 row order it must compute: ``(expert, token * 16 + s)``."""
    flat = ids16_global.reshape(-1).long()
    _, perm = torch.sort(flat, stable=True)
    experts = flat[perm]
    out = []
    for r in range(own.ep_size):
        lo, hi = own.local_range(r)
        m = (experts >= lo) & (experts < hi)
        out.append(torch.stack([experts[m], perm[m]]))
    return out


def validate_ep_traces(
    traces: Sequence[K31EPRankTrace], ref_ids16: Tensor, own: K31ExpertOwnership
) -> dict[str, Any]:
    """Cross-rank check of one EP run against the EP = 1 routing of the same global tokens.

    Selected ids, owners, combine sequence and order tag, and every owner's computed-row order
    must match exactly. Returns the verdicts and the first mismatch of each.
    """
    traces = sorted(traces, key=lambda tr: tr.rank)
    res: dict[str, Any] = {}
    ids = torch.cat([tr.ids16 for tr in traces]) if traces else ref_ids16[:0]
    res["selected_ids_equal"] = bool(torch.equal(ids, ref_ids16.int().cpu()))
    per = own.experts_per_rank
    owners = torch.cat([tr.owner_ranks for tr in traces])
    want_owner = torch.cat(
        [
            ref_ids16.long().cpu() // per,
            torch.full((ref_ids16.shape[0], K31_NUM_SHARED_EXPERTS), -1),
        ],
        1,
    ).int()
    res["owners_equal"] = bool(torch.equal(owners, want_owner))
    shared = torch.arange(
        K31_NUM_ROUTED_EXPERTS, K31_NUM_ROUTED_EXPERTS + K31_NUM_SHARED_EXPERTS, dtype=torch.int32
    ).expand(ref_ids16.shape[0], -1)
    want_seq = torch.cat([ref_ids16.int().cpu(), shared], 1)
    seq = torch.cat([tr.combine_seq for tr in traces])
    res["combine_seq_equal"] = bool(torch.equal(seq, want_seq))
    if not res["combine_seq_equal"] and seq.shape == want_seq.shape:
        bad = (seq != want_seq).any(1).nonzero().flatten()
        res["combine_seq_first_bad_token"] = int(bad[0]) if bad.numel() else -1
        res["combine_seq_bad_tokens"] = int(bad.numel())
    res["combine_order_tags"] = sorted({tr.combine_order for tr in traces})
    res["combine_order_strict"] = res["combine_order_tags"] == [STRICT_COMBINE_ORDER]
    want_rows = reference_owner_rows(ref_ids16.cpu(), own)
    row_ok = []
    for tr in traces:
        got = torch.stack([tr.recv_experts.long(), tr.recv_keys.long()])
        row_ok.append(bool(torch.equal(got, want_rows[tr.rank])))
    res["owner_row_order_equal"] = all(row_ok) and len(row_ok) == own.ep_size
    res["owner_row_order_per_rank"] = row_ok
    res["ownership_digests_equal"] = len({tr.ownership_digest for tr in traces}) == 1
    res["pass"] = all(
        res[k]
        for k in (
            "selected_ids_equal",
            "owners_equal",
            "combine_seq_equal",
            "combine_order_strict",
            "owner_row_order_equal",
            "ownership_digests_equal",
        )
    )
    return res


def bitwise_report(name: str, got: Tensor, want: Tensor) -> dict[str, Any]:
    """Byte comparison of two tensors (same shape and dtype) as the report records it."""
    got, want = got.detach().cpu(), want.detach().cpu()
    if got.shape != want.shape or got.dtype != want.dtype:
        return {
            "name": name,
            "equal": False,
            "reason": "shape/dtype",
            "got": [list(got.shape), str(got.dtype)],
            "want": [list(want.shape), str(want.dtype)],
        }
    a = got.contiguous().view(torch.uint8).view(got.numel(), -1) if got.numel() else got
    b = want.contiguous().view(torch.uint8).view(want.numel(), -1) if want.numel() else want
    diff = (a != b).any(-1) if got.numel() else torch.zeros(0, dtype=torch.bool)
    rows_bad = diff.view(got.shape[0], -1).any(1) if got.dim() and got.numel() else diff
    out: dict[str, Any] = {
        "name": name,
        "equal": not bool(diff.any()),
        "mismatched_elements": int(diff.sum()),
        "elements": got.numel(),
        "mismatched_rows": int(rows_bad.sum()) if rows_bad.numel() else 0,
        "sha256": _sha256(got),
    }
    if not out["equal"]:
        g, w = got.double(), want.double()
        out["max_abs_diff"] = float((g - w).abs().max())
        out["first_bad_row"] = int(rows_bad.nonzero()[0]) if rows_bad.numel() else -1
    return out


__all__ = [
    "COMBINE_ORDERS",
    "CONTROL_COMBINE_ORDERS",
    "DISPATCH_ORDER",
    "K31EPDispatcher",
    "K31EPError",
    "K31EPExchange",
    "K31EPFixtureConfig",
    "K31EPRankTrace",
    "K31EPResult",
    "K31ExpertCompute",
    "K31ExpertOwnership",
    "K31LatentMoEEP",
    "K31ReferenceExperts",
    "K31Sm90MxExperts",
    "EXPERT_BACKENDS",
    "K31_EP_PROFILE",
    "KERNEL_IDS",
    "OWNERSHIP_PROFILE",
    "STRICT_COMBINE_ORDER",
    "SUPPORTED_EP_SIZES",
    "bitwise_report",
    "check_group_ownership",
    "dense_rows_matmul",
    "grouped_rows_matmul",
    "k31_ep_layer_role",
    "reference_owner_rows",
    "require_ep_layer",
    "synth_expert_weights",
    "validate_ep_traces",
]
