# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1-Pro LoRA adapter sync & staleness ablation suite (RFC #924 item 50).

Separates adapter synchronization lag (stale policy version, partial streamed
896-expert slices, in-transit slice corruption) from kernel numerical mismatch
before and after real optimizer updates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

_MASK32 = 0xFFFFFFFF
_MASK64 = 0xFFFFFFFFFFFFFFFF


class LoRASliceIntegrityError(RuntimeError):
    """Raised when a streamed expert LoRA slice fails 64-bit integrity verification."""


def _require_cuda_ext():
    from rl_engine import _C

    for sym in (
        "k31_lora_pack_expert_slice",
        "k31_lora_unpack_verify_expert_slice",
        "k31_lora_delta_diff_stats",
    ):
        if not hasattr(_C, sym):
            raise RuntimeError(f"rl_engine._C missing required CUDA symbol: {sym}")
    return _C


def _mix_u32_py(acc: int, word: int, mult: int) -> int:
    acc = ((acc ^ word) * mult) & _MASK32
    acc ^= acc >> 16
    return acc & _MASK32


def _combine_u64_py(a: int, b: int) -> int:
    x = a ^ ((b + 0x9E3779B97F4A7C15 + ((a << 6) & _MASK64) + (a >> 2)) & _MASK64)
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & _MASK64
    x ^= x >> 33
    return x & _MASK64


def _golden_block_digest_u64(raw_bytes: np.ndarray, seed: int, eid: int) -> int:
    """Bit-exact Python reference for CUDA ``block_digest_u64`` (256 threads / 8 warps)."""
    n_bytes = int(raw_bytes.size)
    u_seed = int(seed) & _MASK64
    seed_lo = (u_seed & _MASK32) ^ (int(eid) & _MASK32)
    seed_hi = (u_seed >> 32) & _MASK32

    n_vec = n_bytes >> 4
    tail_start = n_vec << 4

    warp_hashes = [0] * 8
    for warp_id in range(8):
        lane_hashes = [0] * 32
        for lane in range(32):
            tid = warp_id * 32 + lane
            a0 = (0x243F6A88 ^ seed_lo ^ ((tid * 0x9E3779B1) & _MASK32)) & _MASK32
            a1 = (0x85A308D3 ^ seed_hi ^ ((tid * 0x85EBCA6B) & _MASK32)) & _MASK32
            a2 = (0x13198A2E ^ seed_lo ^ ((tid * 0xC2B2AE35) & _MASK32)) & _MASK32
            a3 = (0x03707344 ^ seed_hi ^ ((tid * 0x27D4EB2D) & _MASK32)) & _MASK32

            for i in range(tid, n_vec, 256):
                p = i << 4
                w0 = int.from_bytes(raw_bytes[p : p + 4].tobytes(), "little")
                w1 = int.from_bytes(raw_bytes[p + 4 : p + 8].tobytes(), "little")
                w2 = int.from_bytes(raw_bytes[p + 8 : p + 12].tobytes(), "little")
                w3 = int.from_bytes(raw_bytes[p + 12 : p + 16].tobytes(), "little")
                a0 = _mix_u32_py(a0, w0, 0x85EBCA6B)
                a1 = _mix_u32_py(a1, w1, 0xC2B2AE35)
                a2 = _mix_u32_py(a2, w2, 0x27D4EB2D)
                a3 = _mix_u32_py(a3, w3, 0x165667B1)

            if tid == 0 and tail_start < n_bytes:
                rem = n_bytes - tail_start
                t = [0, 0, 0, 0]
                for k in range(rem):
                    t[k >> 2] |= int(raw_bytes[tail_start + k]) << ((k & 3) * 8)
                a0 = _mix_u32_py(a0, (t[0] ^ rem) & _MASK32, 0x85EBCA6B)
                a1 = _mix_u32_py(a1, t[1], 0xC2B2AE35)
                a2 = _mix_u32_py(a2, t[2], 0x27D4EB2D)
                a3 = _mix_u32_py(a3, t[3], 0x165667B1)

            lh = (((a0 ^ a2) & _MASK32) << 32) | ((a1 ^ a3) & _MASK32)
            lane_hashes[lane] = _combine_u64_py(lh, n_bytes)

        offset = 16
        while offset >= 1:
            next_h = list(lane_hashes)
            for lane in range(32):
                src = lane + offset if (lane + offset) < 32 else lane
                next_h[lane] = _combine_u64_py(lane_hashes[lane], lane_hashes[src])
            lane_hashes = next_h
            offset >>= 1
        warp_hashes[warp_id] = lane_hashes[0]

    w0 = _combine_u64_py(warp_hashes[0], warp_hashes[4])
    w1 = _combine_u64_py(warp_hashes[1], warp_hashes[5])
    w2 = _combine_u64_py(warp_hashes[2], warp_hashes[6])
    w3 = _combine_u64_py(warp_hashes[3], warp_hashes[7])
    val_u64 = _combine_u64_py(_combine_u64_py(w0, w2), _combine_u64_py(w1, w3))
    return val_u64 if val_u64 < (1 << 63) else val_u64 - (1 << 64)


def golden_pack_expert_slice(
    lora_a: Tensor, lora_b: Tensor, expert_ids: Tensor, seed: int = 0
) -> tuple[Tensor, Tensor]:
    """Bit-exact Python reference for ``k31_lora_pack_expert_slice``."""
    a_cpu = lora_a.detach().cpu().contiguous()
    b_cpu = lora_b.detach().cpu().contiguous()
    eids = expert_ids.detach().cpu().tolist()
    a_elems = a_cpu.shape[1] * a_cpu.shape[2]
    b_elems = b_cpu.shape[1] * b_cpu.shape[2]
    m_cnt = len(eids)

    packed = torch.empty((m_cnt, a_elems + b_elems), dtype=torch.bfloat16)
    digests = torch.empty((m_cnt,), dtype=torch.int64)
    for m, eid in enumerate(eids):
        row = torch.cat([a_cpu[eid].reshape(-1), b_cpu[eid].reshape(-1)], dim=0)
        packed[m] = row
        raw = row.contiguous().view(torch.uint8).numpy()
        digests[m] = _golden_block_digest_u64(raw, seed, int(eid))
    return packed, digests


def golden_delta_diff_stats(
    train_out: Tensor, rollout_out: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact Python reference for ``k31_lora_delta_diff_stats``."""
    a = train_out.detach().cpu().contiguous().reshape(train_out.shape[0], -1)
    b = rollout_out.detach().cpu().contiguous().reshape(rollout_out.shape[0], -1)
    bit_m = (a.view(torch.int16) != b.view(torch.int16)).sum(dim=-1, dtype=torch.int32)
    abs_d = (a.float() - b.float()).abs()
    max_d = abs_d.max(dim=-1).values if a.shape[1] > 0 else torch.zeros(a.shape[0])
    sum_d = abs_d.sum(dim=-1)
    return bit_m, max_d, sum_d


def _to_i64(val: int) -> int:
    u = int(val) & _MASK64
    return u if u < (1 << 63) else u - (1 << 64)


def pack_expert_slice(
    lora_a: Tensor, lora_b: Tensor, expert_ids: Tensor, *, seed: int = 0
) -> tuple[Tensor, Tensor]:
    """Strict CUDA fused pack + 64-bit digest for streamed K3.1 expert LoRA slices."""
    ext = _require_cuda_ext()
    packed, digests = ext.k31_lora_pack_expert_slice(lora_a, lora_b, expert_ids, _to_i64(seed))
    return packed, digests


def unpack_verify_expert_slice(
    packed_in: Tensor,
    expected_digests: Tensor,
    expert_ids: Tensor,
    dst_a: Tensor,
    dst_b: Tensor,
    *,
    seed: int = 0,
    fail_closed: bool = True,
) -> tuple[Tensor, Tensor]:
    """Strict CUDA digest-verified scatter into rollout expert LoRA pools."""
    ext = _require_cuda_ext()
    mismatch, actual = ext.k31_lora_unpack_verify_expert_slice(
        packed_in, expected_digests, expert_ids, dst_a, dst_b, _to_i64(seed)
    )
    if fail_closed and int(mismatch.sum().item()) > 0:
        bad_idx = torch.nonzero(mismatch != 0, as_tuple=False).flatten().tolist()
        bad_eids = [int(expert_ids[i].item()) for i in bad_idx]
        raise LoRASliceIntegrityError(
            f"Streamed LoRA expert slice integrity failure on experts {bad_eids}"
        )
    return mismatch, actual


def delta_diff_stats(train_out: Tensor, rollout_out: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Strict CUDA per-row bitwise mismatch, max_abs_diff, and sum_abs_diff."""
    ext = _require_cuda_ext()
    bit_m, max_d, sum_d = ext.k31_lora_delta_diff_stats(train_out, rollout_out)
    return bit_m, max_d, sum_d


@dataclass
class K31RoutedLoRAAdapterState:
    """Unmerged BF16 LoRA adapter state for a K3.1 MoE + dense/attention projection layer."""

    policy_version: int
    dense_a: Tensor  # [R, H] BF16
    dense_b: Tensor  # [H, R] BF16
    expert_a: Tensor  # [E, R, D_in] BF16
    expert_b: Tensor  # [E, D_out, R] BF16
    alpha: float
    rank: int

    @property
    def scaling(self) -> float:
        return self.alpha / float(self.rank)

    def clone(self) -> "K31RoutedLoRAAdapterState":
        return K31RoutedLoRAAdapterState(
            policy_version=self.policy_version,
            dense_a=self.dense_a.detach().clone(),
            dense_b=self.dense_b.detach().clone(),
            expert_a=self.expert_a.detach().clone(),
            expert_b=self.expert_b.detach().clone(),
            alpha=self.alpha,
            rank=self.rank,
        )


def _strict_unmerged_forward(
    x: Tensor,  # [T, D_in] BF16
    base_dense: Tensor,  # [D_out, D_in] BF16 (frozen)
    topk_ids: Tensor,  # [T, K] int32
    topk_weights: Tensor,  # [T, K] FP32
    state: K31RoutedLoRAAdapterState,
    *,
    kernel_mode: str = "strict",
) -> Tensor:
    """Deterministic unmerged LoRA forward (strict vs perturbed native kernel contract)."""
    scale = state.scaling
    if kernel_mode == "strict":
        # Pinned FP32 matmul + fixed slot-order top-k expert accumulation + single BF16 cast
        xf = x.to(torch.float32)
        base_out = torch.matmul(xf, base_dense.to(torch.float32).t())
        dense_mid = torch.matmul(xf, state.dense_a.to(torch.float32).t())
        dense_delta = torch.matmul(dense_mid, state.dense_b.to(torch.float32).t()) * scale

        t_len, k_sel = topk_ids.shape
        routed_acc = torch.zeros_like(base_out)
        for s in range(k_sel):
            eids = topk_ids[:, s].long()
            w_s = topk_weights[:, s : s + 1]
            ea = state.expert_a[eids].to(torch.float32)  # [T, R, D_in]
            eb = state.expert_b[eids].to(torch.float32)  # [T, D_out, R]
            mid = torch.bmm(ea, xf.unsqueeze(-1)).squeeze(-1)  # [T, R]
            delta = torch.bmm(eb, mid.unsqueeze(-1)).squeeze(-1) * scale  # [T, D_out]
            routed_acc = routed_acc + delta * w_s
        return (base_out + dense_delta + routed_acc).to(torch.bfloat16)

    if kernel_mode == "native_bf16_accum":
        # Simulated native fast-path mismatch: intermediate BF16 casts + reversed reduction order
        base_out = torch.matmul(x, base_dense.t())
        dense_mid = torch.matmul(x, state.dense_a.t())
        dense_delta = (torch.matmul(dense_mid, state.dense_b.t()).float() * scale).to(
            torch.bfloat16
        )
        acc = base_out + dense_delta
        k_sel = topk_ids.shape[1]
        for s in range(k_sel - 1, -1, -1):
            eids = topk_ids[:, s].long()
            w_s = topk_weights[:, s : s + 1].to(torch.bfloat16)
            ea = state.expert_a[eids]
            eb = state.expert_b[eids]
            mid = torch.bmm(ea, x.unsqueeze(-1)).squeeze(-1)
            delta = (torch.bmm(eb, mid.unsqueeze(-1)).squeeze(-1).float() * scale).to(
                torch.bfloat16
            )
            acc = acc + (delta * w_s)
        return acc

    raise ValueError(f"Unsupported kernel_mode: {kernel_mode!r}")


@dataclass(frozen=True)
class SyncStreamStats:
    """Telemetry from streaming 896-expert LoRA slices from trainer to rollout."""

    policy_version: int
    total_experts: int
    synced_experts: int
    chunk_size: int
    num_chunks: int
    corrupted_experts: tuple[int, ...]
    sync_verified: bool


def stream_sync_adapter(
    src: K31RoutedLoRAAdapterState,
    dst: K31RoutedLoRAAdapterState,
    *,
    chunk_size: int = 128,
    sync_expert_count: int | None = None,
    sync_dense: bool = True,
    corrupt_expert_id: int | None = None,
    fail_closed: bool = False,
) -> SyncStreamStats:
    """Stream LoRA adapter slices from trainer ``src`` to rollout ``dst`` via CUDA kernels."""
    num_experts = src.expert_a.shape[0]
    target_experts = num_experts if sync_expert_count is None else sync_expert_count
    if target_experts < 0 or target_experts > num_experts:
        raise ValueError(f"Invalid sync_expert_count={target_experts} for E={num_experts}")

    if sync_dense:
        dst.dense_a.copy_(src.dense_a)
        dst.dense_b.copy_(src.dense_b)

    corrupted: list[int] = []
    num_chunks = 0
    seed = 0x50500000 + src.policy_version

    for start in range(0, target_experts, chunk_size):
        end = min(start + chunk_size, target_experts)
        num_chunks += 1
        eids = torch.arange(start, end, dtype=torch.int32, device=src.expert_a.device)
        packed, digests = pack_expert_slice(src.expert_a, src.expert_b, eids, seed=seed)

        if corrupt_expert_id is not None and start <= corrupt_expert_id < end:
            # Flip 1 bit in transit on the targeted expert slice
            local_m = corrupt_expert_id - start
            raw_i16 = packed.view(torch.int16)
            raw_i16[local_m, 7] ^= 1

        mismatch, _ = unpack_verify_expert_slice(
            packed,
            digests,
            eids,
            dst.expert_a,
            dst.expert_b,
            seed=seed,
            fail_closed=fail_closed,
        )
        bad_local = torch.nonzero(mismatch != 0, as_tuple=False).flatten().tolist()
        for idx in bad_local:
            corrupted.append(start + idx)

    verified = (len(corrupted) == 0) and (target_experts == num_experts) and sync_dense
    if verified:
        dst.policy_version = src.policy_version
    return SyncStreamStats(
        policy_version=src.policy_version,
        total_experts=num_experts,
        synced_experts=target_experts - len(corrupted),
        chunk_size=chunk_size,
        num_chunks=num_chunks,
        corrupted_experts=tuple(corrupted),
        sync_verified=verified,
    )


@dataclass(frozen=True)
class LoRASyncAblationArm:
    """Structured ablation outcome separating adapter sync lag from kernel mismatch."""

    arm_name: str
    step: int
    trainer_version: int
    rollout_version: int
    version_delta: int
    rollout_kernel_mode: str
    sync_verified: bool
    corrupted_experts: tuple[int, ...]
    bit_mismatches: int
    total_elements: int
    max_abs_diff: float
    mean_abs_diff: float
    # Attribution decomposition:
    lag_component_max_abs_diff: float
    kernel_component_max_abs_diff: float
    root_cause: str


def _summarize_diff(train_out: Tensor, rollout_out: Tensor) -> tuple[int, float, float]:
    bit_m, max_d, sum_d = delta_diff_stats(train_out, rollout_out)
    total_bits = int(bit_m.sum().item())
    max_abs = float(max_d.max().item()) if max_d.numel() > 0 else 0.0
    mean_abs = float(sum_d.sum().item()) / float(max(train_out.numel(), 1))
    return total_bits, max_abs, mean_abs


def _classify_root_cause(
    *,
    bit_mismatches: int,
    corrupted_experts: tuple[int, ...],
    lag_diff: float,
    kernel_diff: float,
    synced_experts: int,
    total_experts: int,
) -> str:
    if len(corrupted_experts) > 0:
        return "slice_corruption"
    if bit_mismatches == 0:
        return "aligned"
    has_lag = lag_diff > 0.0
    has_kernel = kernel_diff > 0.0
    if has_lag and has_kernel:
        return "combined_lag_and_kernel"
    if has_lag:
        return "partial_slice_lag" if synced_experts < total_experts else "sync_lag"
    if has_kernel:
        return "kernel_mismatch"
    return "unknown"


def run_lora_sync_ablation_matrix(
    *,
    num_tokens: int = 32,
    num_experts: int = 896,
    top_k: int = 16,
    d_in: int = 256,
    d_out: int = 256,
    rank: int = 16,
    chunk_size: int = 128,
    num_updates: int = 3,
    seed: int = 202650,
) -> list[LoRASyncAblationArm]:
    """Run full pre-update and post-update K3.1 LoRA sync vs kernel-mismatch ablation matrix."""
    if not torch.cuda.is_available():
        raise RuntimeError("K3.1 LoRA sync ablation requires CUDA")

    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((num_tokens, d_in), generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    base_w = torch.randn((d_out, d_in), generator=g, device="cuda", dtype=torch.bfloat16) * 0.04
    # Deterministic top-16 routing covering both low and high expert IDs across the 896 pool
    logits = torch.randn((num_tokens, num_experts), generator=g, device="cuda", dtype=torch.float32)
    top_vals, top_ids_i64 = torch.topk(logits, k=top_k, dim=-1)
    topk_ids = top_ids_i64.to(torch.int32)
    topk_w = torch.softmax(top_vals, dim=-1)

    # Ensure at least one high-index expert (> num_experts // 2) is routed so partial sync shows up
    topk_ids[0, 0] = num_experts - 1

    # Trainer trainable parameters (FP32 master optimized with real AdamW, cast to BF16 adapter)
    dense_a_p = torch.nn.Parameter(
        torch.randn((rank, d_in), generator=g, device="cuda", dtype=torch.float32) * 0.05
    )
    dense_b_p = torch.nn.Parameter(
        torch.randn((d_out, rank), generator=g, device="cuda", dtype=torch.float32) * 0.05
    )
    exp_a_p = torch.nn.Parameter(
        torch.randn((num_experts, rank, d_in), generator=g, device="cuda", dtype=torch.float32)
        * 0.05
    )
    exp_b_p = torch.nn.Parameter(
        torch.randn((num_experts, d_out, rank), generator=g, device="cuda", dtype=torch.float32)
        * 0.05
    )
    optimizer = torch.optim.AdamW([dense_a_p, dense_b_p, exp_a_p, exp_b_p], lr=5e-2)

    def _snapshot(ver: int) -> K31RoutedLoRAAdapterState:
        return K31RoutedLoRAAdapterState(
            policy_version=ver,
            dense_a=dense_a_p.detach().to(torch.bfloat16).contiguous(),
            dense_b=dense_b_p.detach().to(torch.bfloat16).contiguous(),
            expert_a=exp_a_p.detach().to(torch.bfloat16).contiguous(),
            expert_b=exp_b_p.detach().to(torch.bfloat16).contiguous(),
            alpha=32.0,
            rank=rank,
        )

    history: list[K31RoutedLoRAAdapterState] = [_snapshot(0)]
    target_y = torch.randn((num_tokens, d_out), generator=g, device="cuda", dtype=torch.float32)

    for step in range(1, num_updates + 1):
        optimizer.zero_grad(set_to_none=True)
        xf = x.to(torch.float32)
        out = torch.matmul(xf, base_w.to(torch.float32).t())
        out = out + torch.matmul(torch.matmul(xf, dense_a_p.t()), dense_b_p.t()) * (32.0 / rank)
        for s in range(top_k):
            eids = topk_ids[:, s].long()
            ea = exp_a_p[eids]
            eb = exp_b_p[eids]
            mid = torch.bmm(ea, xf.unsqueeze(-1)).squeeze(-1)
            out = (
                out
                + torch.bmm(eb, mid.unsqueeze(-1)).squeeze(-1)
                * (32.0 / rank)
                * topk_w[:, s : s + 1]
            )
        loss = torch.nn.functional.mse_loss(out, target_y)
        loss.backward()
        optimizer.step()
        history.append(_snapshot(step))

    results: list[LoRASyncAblationArm] = []

    def _eval_arm(
        arm_name: str,
        step: int,
        trainer_state: K31RoutedLoRAAdapterState,
        rollout_state: K31RoutedLoRAAdapterState,
        rollout_kernel_mode: str,
        sync_stats: SyncStreamStats,
    ) -> None:
        train_out = _strict_unmerged_forward(
            x, base_w, topk_ids, topk_w, trainer_state, kernel_mode="strict"
        )
        rollout_out = _strict_unmerged_forward(
            x, base_w, topk_ids, topk_w, rollout_state, kernel_mode=rollout_kernel_mode
        )
        bits, max_d, mean_d = _summarize_diff(train_out, rollout_out)

        # Orthogonal decomposition:
        # 1) Lag component = strict(trainer_state) vs strict(rollout_state)
        strict_on_rollout_weights = _strict_unmerged_forward(
            x, base_w, topk_ids, topk_w, rollout_state, kernel_mode="strict"
        )
        _, lag_max_d, _ = _summarize_diff(train_out, strict_on_rollout_weights)

        # 2) Kernel component = strict(trainer_state) vs rollout_kernel(trainer_state)
        rollout_kernel_on_synced = _strict_unmerged_forward(
            x, base_w, topk_ids, topk_w, trainer_state, kernel_mode=rollout_kernel_mode
        )
        _, kern_max_d, _ = _summarize_diff(train_out, rollout_kernel_on_synced)

        cause = _classify_root_cause(
            bit_mismatches=bits,
            corrupted_experts=sync_stats.corrupted_experts,
            lag_diff=lag_max_d,
            kernel_diff=kern_max_d,
            synced_experts=sync_stats.synced_experts,
            total_experts=sync_stats.total_experts,
        )
        results.append(
            LoRASyncAblationArm(
                arm_name=arm_name,
                step=step,
                trainer_version=trainer_state.policy_version,
                rollout_version=rollout_state.policy_version,
                version_delta=trainer_state.policy_version - rollout_state.policy_version,
                rollout_kernel_mode=rollout_kernel_mode,
                sync_verified=sync_stats.sync_verified,
                corrupted_experts=sync_stats.corrupted_experts,
                bit_mismatches=bits,
                total_elements=train_out.numel(),
                max_abs_diff=max_d,
                mean_abs_diff=mean_d,
                lag_component_max_abs_diff=lag_max_d,
                kernel_component_max_abs_diff=kern_max_d,
                root_cause=cause,
            )
        )

    # Pre-update (step 0): same-version strict vs kernel mismatch
    t0 = history[0]
    r0 = t0.clone()
    s0 = stream_sync_adapter(t0, r0, chunk_size=chunk_size)
    _eval_arm("pre_update_same_version_strict", 0, t0, r0, "strict", s0)
    _eval_arm("pre_update_kernel_mismatch", 0, t0, r0, "native_bf16_accum", s0)

    # Post-update (steps 1..num_updates): full ablation matrix at final step + strict sync each step
    for step in range(1, num_updates + 1):
        ts = history[step]
        rs = history[step - 1].clone()
        st = stream_sync_adapter(ts, rs, chunk_size=chunk_size)
        _eval_arm(f"post_update_step{step}_same_version_strict", step, ts, rs, "strict", st)

    t_last = history[num_updates]
    # Stale lag-1 and lag-N
    for lag in sorted({1, num_updates}):
        stale_state = history[num_updates - lag].clone()
        st_stale = SyncStreamStats(
            policy_version=stale_state.policy_version,
            total_experts=num_experts,
            synced_experts=num_experts,
            chunk_size=chunk_size,
            num_chunks=0,
            corrupted_experts=(),
            sync_verified=False,
        )
        _eval_arm(
            f"post_update_stale_lag{lag}", num_updates, t_last, stale_state, "strict", st_stale
        )

    # Partial streamed expert slice (only first half of 896 experts synced)
    r_partial = history[0].clone()
    st_partial = stream_sync_adapter(
        t_last,
        r_partial,
        chunk_size=chunk_size,
        sync_expert_count=num_experts // 2,
        sync_dense=True,
    )
    _eval_arm(
        "post_update_partial_expert_slice", num_updates, t_last, r_partial, "strict", st_partial
    )

    # Corrupted slice in transit (expert num_experts - 1 bit-flipped; fail-closed skips write)
    r_corrupt = history[0].clone()
    st_corrupt = stream_sync_adapter(
        t_last,
        r_corrupt,
        chunk_size=chunk_size,
        corrupt_expert_id=num_experts - 1,
        fail_closed=False,
    )
    _eval_arm("post_update_corrupted_slice", num_updates, t_last, r_corrupt, "strict", st_corrupt)

    # Pure kernel mismatch on synced post-update weights
    r_synced = history[0].clone()
    st_synced = stream_sync_adapter(t_last, r_synced, chunk_size=chunk_size)
    _eval_arm(
        "post_update_kernel_mismatch_only",
        num_updates,
        t_last,
        r_synced,
        "native_bf16_accum",
        st_synced,
    )

    # Combined stale lag + kernel mismatch (tests orthogonal attribution separation)
    r_comb = history[0].clone()
    st_comb = SyncStreamStats(
        policy_version=0,
        total_experts=num_experts,
        synced_experts=num_experts,
        chunk_size=chunk_size,
        num_chunks=0,
        corrupted_experts=(),
        sync_verified=False,
    )
    _eval_arm(
        "post_update_combined_lag_and_kernel",
        num_updates,
        t_last,
        r_comb,
        "native_bf16_accum",
        st_comb,
    )

    return results
