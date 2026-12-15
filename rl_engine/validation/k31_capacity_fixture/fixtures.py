# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic GPU fixture synthesizer and 4L / 13L AttnRes fixtures (RFC #924 item 07).

Provides:
- Pure bit-exact PyTorch/NumPy golden references for BF16 synthesis, MXFP4
  (codes, scales) synthesis, and 64-bit per-row tensor checksums.
- Strict CUDA bindings to ``rl_engine._C.k31_fixture_synth_{bf16,mxfp4}`` and
  ``rl_engine._C.k31_fixture_checksum_u64`` with 0-bit diff parity.
- Reproducible 4-layer KDA+DSA fixture and >=13-layer AttnRes-boundary fixture
  preserving original Kimi-K3.1-Pro tensor shapes and >2048 sparse-history
  sequence layouts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from rl_engine.validation.k31_capacity_fixture.capacity import (
    KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED,
    KimiK31Spec,
)

_MASK32 = 0xFFFFFFFF
_MASK64 = 0xFFFFFFFFFFFFFFFF


def _to_i64(val: int) -> int:
    u = int(val) & _MASK64
    return u if u < (1 << 63) else u - (1 << 64)


def _require_cuda_ext():
    from rl_engine import _C

    for fn in (
        "k31_fixture_synth_bf16",
        "k31_fixture_synth_mxfp4",
        "k31_fixture_checksum_u64",
    ):
        if not hasattr(_C, fn):
            raise RuntimeError(f"rl_engine._C missing required CUDA symbol: {fn}")
    return _C


def _fmix32_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32, copy=True)
    x ^= x >> np.uint32(16)
    x = (x.astype(np.uint64) * np.uint64(0x85EBCA6B)).astype(np.uint32)
    x ^= x >> np.uint32(13)
    x = (x.astype(np.uint64) * np.uint64(0xC2B2AE35)).astype(np.uint32)
    x ^= x >> np.uint32(16)
    return x


def golden_synth_bf16(
    num_rows: int,
    cols: int,
    seed: int,
    *,
    row_offset: int = 0,
    col_offset: int = 0,
    scale: float = 0.02,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Bit-exact reference for ``k31_fixture_synth_bf16``."""
    if num_rows < 0 or cols < 0:
        raise ValueError("num_rows and cols must be non-negative")
    if row_offset < 0 or col_offset < 0:
        raise ValueError("row_offset and col_offset must be non-negative")
    if num_rows == 0 or cols == 0:
        return torch.empty((num_rows, cols), dtype=torch.bfloat16, device=device)

    u_seed = int(seed) & _MASK64
    seed_lo = np.uint32(u_seed & _MASK32)
    seed_hi = np.uint32((u_seed >> 32) & _MASK32)

    rows = (np.arange(num_rows, dtype=np.uint64) + np.uint64(row_offset)).astype(np.uint32)
    col_idx = (np.arange(cols, dtype=np.uint64) + np.uint64(col_offset)).astype(np.uint32)

    row_mix = seed_lo ^ ((rows.astype(np.uint64) * np.uint64(0x9E3779B1)).astype(np.uint32))
    col_mix = _fmix32_np(
        seed_hi ^ ((col_idx.astype(np.uint64) * np.uint64(0x7F4A7C15)).astype(np.uint32))
    )
    h = _fmix32_np(row_mix[:, None] ^ col_mix[None, :])

    signed_q = (h >> np.uint32(16)).astype(np.int32) - np.int32(32768)
    inv_scale = np.float32(scale) * np.float32(1.0 / 32768.0)
    vals_f32 = signed_q.astype(np.float32) * inv_scale
    return torch.from_numpy(vals_f32).to(dtype=torch.bfloat16).to(device=device)


def golden_synth_mxfp4(
    num_rows: int,
    cols: int,
    seed: int,
    *,
    row_offset: int = 0,
    col_offset: int = 0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact reference for ``k31_fixture_synth_mxfp4``."""
    if num_rows < 0 or cols < 0:
        raise ValueError("num_rows and cols must be non-negative")
    if cols % 32 != 0 or col_offset % 32 != 0:
        raise ValueError("MXFP4 cols and col_offset must be multiples of 32")
    num_groups = cols // 32
    if num_rows == 0 or cols == 0:
        return (
            torch.empty((num_rows, cols // 2), dtype=torch.uint8, device=device),
            torch.empty((num_rows, num_groups), dtype=torch.uint8, device=device),
        )

    u_seed = int(seed) & _MASK64
    seed_lo = np.uint32(u_seed & _MASK32)
    seed_hi = np.uint32((u_seed >> 32) & _MASK32)

    rows = (np.arange(num_rows, dtype=np.uint64) + np.uint64(row_offset)).astype(np.uint32)
    grps = (np.arange(num_groups, dtype=np.uint64) + np.uint64(col_offset // 32)).astype(np.uint32)

    row_salt = (rows.astype(np.uint64) * np.uint64(0x9E3779B1)).astype(np.uint32)[:, None]
    grp_salt = (grps.astype(np.uint64) * np.uint64(0x7F4A7C15)).astype(np.uint32)[None, :]
    base = seed_hi ^ row_salt ^ grp_salt

    words = np.stack(
        [
            _fmix32_np(base ^ np.uint32(0x11111111)),
            _fmix32_np(base ^ np.uint32(0x22222222)),
            _fmix32_np(base ^ np.uint32(0x33333333)),
            _fmix32_np(base ^ np.uint32(0x44444444)),
        ],
        axis=-1,
    )
    codes_np = np.ascontiguousarray(words).view(np.uint8).reshape(num_rows, cols // 2)
    sh = _fmix32_np(seed_lo ^ row_salt ^ grp_salt ^ np.uint32(0x517CC1B7))
    scales_np = (np.uint32(120) + (sh & np.uint32(7))).astype(np.uint8)
    return (
        torch.from_numpy(codes_np.copy()).to(device=device),
        torch.from_numpy(scales_np.copy()).to(device=device),
    )


def _mix_word_u32_py(acc: int, word: int, mult: int) -> int:
    acc = ((acc ^ word) * mult) & _MASK32
    acc ^= acc >> 16
    return acc & _MASK32


def _combine_u64_py(a: int, b: int) -> int:
    x = a ^ ((b + 0x9E3779B97F4A7C15 + ((a << 6) & _MASK64) + (a >> 2)) & _MASK64)
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & _MASK64
    x ^= x >> 33
    return x & _MASK64


def golden_checksum_u64(tensor: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Bit-exact Python reference for ``k31_fixture_checksum_u64``."""
    contig = tensor.detach().cpu().contiguous()
    num_rows = contig.shape[0]
    if num_rows == 0:
        return torch.empty((0,), dtype=torch.int64)

    raw_bytes = contig.view(torch.uint8).numpy().reshape(num_rows, -1)
    row_bytes = raw_bytes.shape[1]
    u_seed = int(seed) & _MASK64
    seed_lo = u_seed & _MASK32
    seed_hi = (u_seed >> 32) & _MASK32

    n_vec16 = row_bytes >> 4
    tail_start = n_vec16 << 4
    out = np.empty((num_rows,), dtype=np.int64)

    for r in range(num_rows):
        row_b = raw_bytes[r]
        lane_hashes = [0] * 32
        for lane in range(32):
            a0 = (0x243F6A88 ^ seed_lo ^ ((lane * 0x9E3779B1) & _MASK32)) & _MASK32
            a1 = (0x85A308D3 ^ seed_hi ^ ((lane * 0x85EBCA6B) & _MASK32)) & _MASK32
            a2 = (0x13198A2E ^ seed_lo ^ ((lane * 0xC2B2AE35) & _MASK32)) & _MASK32
            a3 = (0x03707344 ^ seed_hi ^ ((lane * 0x27D4EB2D) & _MASK32)) & _MASK32

            for i in range(lane, n_vec16, 32):
                p = i << 4
                w0 = int.from_bytes(row_b[p : p + 4].tobytes(), "little")
                w1 = int.from_bytes(row_b[p + 4 : p + 8].tobytes(), "little")
                w2 = int.from_bytes(row_b[p + 8 : p + 12].tobytes(), "little")
                w3 = int.from_bytes(row_b[p + 12 : p + 16].tobytes(), "little")
                a0 = _mix_word_u32_py(a0, w0, 0x85EBCA6B)
                a1 = _mix_word_u32_py(a1, w1, 0xC2B2AE35)
                a2 = _mix_word_u32_py(a2, w2, 0x27D4EB2D)
                a3 = _mix_word_u32_py(a3, w3, 0x165667B1)

            if lane == 0 and tail_start < row_bytes:
                rem = row_bytes - tail_start
                t = [0, 0, 0, 0]
                for k in range(rem):
                    t[k >> 2] |= int(row_b[tail_start + k]) << ((k & 3) * 8)
                a0 = _mix_word_u32_py(a0, (t[0] ^ rem) & _MASK32, 0x85EBCA6B)
                a1 = _mix_word_u32_py(a1, t[1], 0xC2B2AE35)
                a2 = _mix_word_u32_py(a2, t[2], 0x27D4EB2D)
                a3 = _mix_word_u32_py(a3, t[3], 0x165667B1)

            lh = (((a0 ^ a2) & _MASK32) << 32) | ((a1 ^ a3) & _MASK32)
            lane_hashes[lane] = _combine_u64_py(lh, row_bytes)

        # 5-step balanced binary tree fold matching __shfl_down_sync
        offset = 16
        while offset >= 1:
            next_h = list(lane_hashes)
            for lane in range(32):
                src = lane + offset if (lane + offset) < 32 else lane
                next_h[lane] = _combine_u64_py(lane_hashes[lane], lane_hashes[src])
            lane_hashes = next_h
            offset >>= 1

        val_u64 = lane_hashes[0]
        out[r] = val_u64 if val_u64 < (1 << 63) else val_u64 - (1 << 64)

    return torch.from_numpy(out)


def synth_bf16(
    num_rows: int,
    cols: int,
    seed: int,
    *,
    row_offset: int = 0,
    col_offset: int = 0,
    scale: float = 0.02,
) -> torch.Tensor:
    """Strict CUDA deterministic BF16 fixture tensor synthesis."""
    ext = _require_cuda_ext()
    return ext.k31_fixture_synth_bf16(
        int(num_rows),
        int(cols),
        _to_i64(seed),
        int(row_offset),
        int(col_offset),
        float(scale),
    )


def synth_mxfp4(
    num_rows: int,
    cols: int,
    seed: int,
    *,
    row_offset: int = 0,
    col_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strict CUDA deterministic MXFP4 (codes, scales) fixture synthesis."""
    ext = _require_cuda_ext()
    codes, scales = ext.k31_fixture_synth_mxfp4(
        int(num_rows),
        int(cols),
        _to_i64(seed),
        int(row_offset),
        int(col_offset),
    )
    return codes, scales


def fixture_checksum_u64(tensor: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Strict CUDA per-row 64-bit fixture tensor checksum."""
    if not tensor.is_cuda:
        raise ValueError("fixture_checksum_u64 requires a CUDA tensor (fail-closed)")
    ext = _require_cuda_ext()
    return ext.k31_fixture_checksum_u64(tensor, _to_i64(seed))


def _name_seed(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("ascii")).digest()
    val = int.from_bytes(digest[:8], "little", signed=True)
    return val


@dataclass(frozen=True)
class K31FixtureTensor:
    """Materialized fixture tensor paired with its canonical shape and GPU checksum."""

    name: str
    full_shape: tuple[int, ...]
    materialized_shape: tuple[int, ...]
    dtype: str
    tensor: torch.Tensor
    row_checksums: torch.Tensor
    scales: torch.Tensor | None = None
    scale_checksums: torch.Tensor | None = None


@dataclass(frozen=True)
class K31FixtureLayerSpec:
    """Per-layer architectural identity inside a K3.1 reduced fixture."""

    layer_idx_1based: int
    attention_kind: str  # "kda" or "dsa"
    mlp_kind: str  # "dense" or "latent_mxfp4_moe"
    attn_res_block_id: int
    is_attn_res_boundary: bool


@dataclass(frozen=True)
class K31FixtureBundle:
    """Reproducible Kimi-K3.1 reduced fixture bundle with original tensor shapes."""

    fixture_name: str
    num_layers: int
    active_expert_slice: int
    spec: KimiK31Spec
    layer_specs: tuple[K31FixtureLayerSpec, ...]
    tensors: dict[str, K31FixtureTensor]
    packed_cu_seqlens: tuple[int, ...]
    has_dsa_sparse_eviction: bool
    crosses_attn_res_boundary: bool
    base_seed: int = 20261207

    @property
    def total_materialized_bytes(self) -> int:
        total = 0
        for item in self.tensors.values():
            total += item.tensor.numel() * item.tensor.element_size()
            if item.scales is not None:
                total += item.scales.numel() * item.scales.element_size()
        return total


def _make_bf16_entry(
    name: str,
    rows: int,
    cols: int,
    base_seed: int,
    *,
    full_shape: tuple[int, ...] | None = None,
    scale: float = 0.02,
) -> K31FixtureTensor:
    seed = _name_seed(base_seed, name)
    t = synth_bf16(rows, cols, seed, scale=scale)
    chk = fixture_checksum_u64(t, seed=seed)
    return K31FixtureTensor(
        name=name,
        full_shape=full_shape or (rows, cols),
        materialized_shape=(rows, cols),
        dtype="bfloat16",
        tensor=t,
        row_checksums=chk,
    )


def _make_mxfp4_entry(
    name: str,
    num_experts_mat: int,
    out_dim: int,
    in_dim: int,
    base_seed: int,
    *,
    full_num_experts: int,
) -> K31FixtureTensor:
    seed = _name_seed(base_seed, name)
    rows = num_experts_mat * out_dim
    codes, scales = synth_mxfp4(rows, in_dim, seed)
    chk_c = fixture_checksum_u64(codes, seed=seed)
    chk_s = fixture_checksum_u64(scales, seed=seed)
    return K31FixtureTensor(
        name=name,
        full_shape=(full_num_experts, out_dim, in_dim),
        materialized_shape=(num_experts_mat, out_dim, in_dim),
        dtype="mxfp4",
        tensor=codes.view(num_experts_mat, out_dim, in_dim // 2),
        row_checksums=chk_c,
        scales=scales.view(num_experts_mat, out_dim, in_dim // 32),
        scale_checksums=chk_s,
    )


_DEFAULT_SPEC = KimiK31Spec()


def _build_fixture(
    fixture_name: str,
    num_layers: int,
    *,
    base_seed: int = 20261207,
    active_expert_slice: int = 4,
    packed_seqlens: tuple[int, ...] = (2560, 512),
    spec: KimiK31Spec = _DEFAULT_SPEC,
    materialize_weights: bool = True,
) -> K31FixtureBundle:
    if not torch.cuda.is_available():
        raise RuntimeError("K3.1 GPU fixture synthesis requires CUDA")
    if active_expert_slice <= 0 or active_expert_slice > spec.num_experts:
        raise ValueError(
            f"active_expert_slice must be in [1, {spec.num_experts}], got {active_expert_slice}"
        )

    cu = [0]
    for sl in packed_seqlens:
        if sl <= 0:
            raise ValueError(f"Sequence lengths must be positive, got {packed_seqlens}")
        cu.append(cu[-1] + sl)
    total_tokens = cu[-1]

    layer_specs: list[K31FixtureLayerSpec] = []
    tensors: dict[str, K31FixtureTensor] = {}

    # Packed hidden input [T, 7168] with original K3.1 hidden_size
    tensors["input_hidden"] = _make_bf16_entry(
        "input_hidden", total_tokens, spec.hidden_size, base_seed, scale=0.5
    )

    dsa_set = set(KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED)
    for layer_1b in range(1, num_layers + 1):
        attn_kind = "dsa" if layer_1b in dsa_set else "kda"
        mlp_kind = "dense" if layer_1b <= spec.first_k_dense_replace else "latent_mxfp4_moe"
        block_id = (layer_1b - 1) // spec.attn_res_block_size
        is_boundary = (layer_1b % spec.attn_res_block_size) == 0
        layer_specs.append(
            K31FixtureLayerSpec(
                layer_idx_1based=layer_1b,
                attention_kind=attn_kind,
                mlp_kind=mlp_kind,
                attn_res_block_id=block_id,
                is_attn_res_boundary=is_boundary,
            )
        )
        if not materialize_weights:
            continue

        prefix = f"layers.{layer_1b - 1}"
        # AttnRes query vector [1, 7168] + RMSNorm weights [1, 7168]
        tensors[f"{prefix}.attn_res_query"] = _make_bf16_entry(
            f"{prefix}.attn_res_query", 1, spec.hidden_size, base_seed, scale=0.1
        )
        if attn_kind == "kda":
            # Original K3.1 KDA projection shape [q_dim=12288, hidden=7168] (q/o sample)
            kda_dim = spec.num_attention_heads * spec.kda_head_dim
            tensors[f"{prefix}.self_attn.q_proj"] = _make_bf16_entry(
                f"{prefix}.self_attn.q_proj", kda_dim, spec.hidden_size, base_seed
            )
        else:
            # Original K3.1 Gated MLA + 32-head DSA indexer shapes
            tensors[f"{prefix}.self_attn.q_a_proj"] = _make_bf16_entry(
                f"{prefix}.self_attn.q_a_proj", spec.q_lora_rank, spec.hidden_size, base_seed
            )
            tensors[f"{prefix}.self_attn.kv_a_proj"] = _make_bf16_entry(
                f"{prefix}.self_attn.kv_a_proj",
                spec.kv_lora_rank + spec.qk_rope_head_dim,
                spec.hidden_size,
                base_seed,
            )
            tensors[f"{prefix}.self_attn.indexer_q_proj"] = _make_bf16_entry(
                f"{prefix}.self_attn.indexer_q_proj",
                spec.dsa_index_num_heads * spec.dsa_index_head_dim,
                spec.hidden_size,
                base_seed,
            )

        if mlp_kind == "dense":
            # Original layer-0 dense MLP shape [33792, 7168]
            tensors[f"{prefix}.mlp.gate_proj"] = _make_bf16_entry(
                f"{prefix}.mlp.gate_proj",
                spec.dense_intermediate_size,
                spec.hidden_size,
                base_seed,
            )
        else:
            # Original MoE router [896, 7168], latent down [3584, 7168], and MXFP4 routed experts
            tensors[f"{prefix}.block_sparse_moe.gate"] = _make_bf16_entry(
                f"{prefix}.block_sparse_moe.gate", spec.num_experts, spec.hidden_size, base_seed
            )
            tensors[f"{prefix}.block_sparse_moe.routed_expert_down_proj"] = _make_bf16_entry(
                f"{prefix}.block_sparse_moe.routed_expert_down_proj",
                spec.routed_expert_hidden_size,
                spec.hidden_size,
                base_seed,
            )
            tensors[f"{prefix}.block_sparse_moe.experts.w1"] = _make_mxfp4_entry(
                f"{prefix}.block_sparse_moe.experts.w1",
                active_expert_slice,
                spec.moe_intermediate_size,
                spec.routed_expert_hidden_size,
                base_seed,
                full_num_experts=spec.num_experts,
            )

    has_dsa = any(ls.attention_kind == "dsa" for ls in layer_specs)
    has_eviction = has_dsa and any(sl > spec.dsa_index_topk for sl in packed_seqlens)
    crosses_boundary = num_layers > spec.attn_res_block_size

    return K31FixtureBundle(
        fixture_name=fixture_name,
        num_layers=num_layers,
        active_expert_slice=active_expert_slice,
        spec=spec,
        layer_specs=tuple(layer_specs),
        tensors=tensors,
        packed_cu_seqlens=tuple(cu),
        has_dsa_sparse_eviction=has_eviction,
        crosses_attn_res_boundary=crosses_boundary,
        base_seed=base_seed,
    )


def build_4layer_kda_dsa_fixture(
    *,
    base_seed: int = 20261207,
    active_expert_slice: int = 4,
    packed_seqlens: tuple[int, ...] = (2560, 512),
    spec: KimiK31Spec = _DEFAULT_SPEC,
) -> K31FixtureBundle:
    """Build the canonical 4-layer K3.1 KDA+DSA fixture (3 KDA + 1 DSA, dense-0 + 3 MoE)."""
    return _build_fixture(
        "k31_4layer_kda_dsa",
        4,
        base_seed=base_seed,
        active_expert_slice=active_expert_slice,
        packed_seqlens=packed_seqlens,
        spec=spec,
    )


def build_13layer_attnres_fixture(
    *,
    base_seed: int = 20261207,
    active_expert_slice: int = 2,
    packed_seqlens: tuple[int, ...] = (2560, 512),
    spec: KimiK31Spec = _DEFAULT_SPEC,
) -> K31FixtureBundle:
    """Build the canonical >=13-layer AttnRes-boundary fixture (crosses 12-layer block edge)."""
    return _build_fixture(
        "k31_13layer_attnres_boundary",
        13,
        base_seed=base_seed,
        active_expert_slice=active_expert_slice,
        packed_seqlens=packed_seqlens,
        spec=spec,
    )


def verify_fixture_checksums(bundle: K31FixtureBundle, base_seed: int | None = None) -> int:
    """Recompute GPU checksums for every tensor in the bundle and fail closed on any drift."""
    if base_seed is None:
        base_seed = bundle.base_seed
    checked = 0
    for name, entry in bundle.tensors.items():
        seed = _name_seed(base_seed, name)
        flat = (
            entry.tensor.reshape(-1, entry.tensor.shape[-1])
            if entry.tensor.dim() == 3
            else entry.tensor
        )
        recomputed = fixture_checksum_u64(flat, seed=seed)
        if not torch.equal(recomputed, entry.row_checksums):
            raise AssertionError(f"Fixture tensor checksum mismatch on {name}")
        if entry.scales is not None and entry.scale_checksums is not None:
            flat_s = entry.scales.reshape(-1, entry.scales.shape[-1])
            recomputed_s = fixture_checksum_u64(flat_s, seed=seed)
            if not torch.equal(recomputed_s, entry.scale_checksums):
                raise AssertionError(f"Fixture MXFP4 scale checksum mismatch on {name}")
        checked += 1
    return checked
