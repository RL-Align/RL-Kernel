# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Kimi-K3.1-Pro capacity planner & deterministic fixtures (RFC #924 item 07)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.validation.k31_capacity_fixture import (
    KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED,
    KIMI_K31_OFFICIAL_KDA_LAYERS_1BASED,
    KimiK31Spec,
    TopologyConfig,
    build_4layer_kda_dsa_fixture,
    build_13layer_attnres_fixture,
    compute_checkpoint_footprint,
    compute_lora_sync_budget,
    default_hardware_matrix,
    fixture_checksum_u64,
    golden_checksum_u64,
    golden_synth_bf16,
    golden_synth_mxfp4,
    plan_k31_capacity,
    synth_bf16,
    synth_mxfp4,
    verify_fixture_checksums,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA fixture kernels require an NVIDIA build",
)


# ---------------------------------------------------------------------------
# 1. Capacity planner & 1.56 TB checkpoint footprint tests
# ---------------------------------------------------------------------------


def test_checkpoint_footprint_matches_published_scale() -> None:
    spec = KimiK31Spec()
    assert len(KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED) == 24
    assert len(KIMI_K31_OFFICIAL_KDA_LAYERS_1BASED) == 69
    assert KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED[-2:] == (92, 93)

    fp = compute_checkpoint_footprint(spec, include_vision=True)
    # Published moonshotai/Kimi-K3.1-Pro checkpoint is ~1.56 TB (decimal)
    assert 1.50 <= fp.total_tb_decimal <= 1.65, f"Unexpected TB: {fp.total_tb_decimal}"
    assert fp.mxfp4_routed_params == 92 * 896 * 3 * 3584 * 3072
    assert fp.mxfp4_codes_bytes == fp.mxfp4_routed_params // 2
    assert fp.mxfp4_scales_bytes == fp.mxfp4_routed_params // 32
    assert fp.bf16_vision_bytes > 500_000_000


def test_lora_sync_budget_and_topology_feasibility() -> None:
    budget = compute_lora_sync_budget(rank=16, include_routed_experts=True)
    assert budget.routed_expert_lora_params > budget.attention_lora_params
    assert budget.adamw_fp32_state_bytes == budget.total_lora_params * 12
    assert budget.estimated_sync_ms(400.0) > 0.0

    matrix = default_hardware_matrix()
    by_name = {p.topology.name: p for p in matrix}
    assert by_name["1xH20-96GB (4L fixture)"].feasible
    assert by_name["1xH20-96GB (13L AttnRes fixture, offload)"].feasible
    assert by_name["32xH200-141GB (93L EP32 TP4)"].feasible
    assert by_name["16xMI355X-288GB (93L EP16 TP4)"].feasible

    # Fail-closed check: single 96 GB GPU cannot fit un-offloaded 93-layer 1.56 TB checkpoint
    impossible = plan_k31_capacity(
        TopologyConfig(
            name="1xH20-96GB-full-no-offload",
            num_nodes=1,
            gpus_per_node=1,
            hbm_per_gpu_gib=96.0,
            host_ram_per_node_gib=256.0,
            tp=1,
            ep=1,
            pp=1,
        )
    )
    assert not impossible.feasible
    assert any("headroom" in r for r in impossible.reasons)

    # Fail-closed check: invalid EP divisibility (896 not divisible by 12)
    bad_ep = plan_k31_capacity(
        TopologyConfig(
            name="bad-ep",
            num_nodes=2,
            gpus_per_node=8,
            hbm_per_gpu_gib=141.0,
            host_ram_per_node_gib=2048.0,
            tp=4,
            ep=12,
            pp=1,
        )
    )
    assert not bad_ep.feasible
    assert any("not divisible by ep=12" in r for r in bad_ep.reasons)


# ---------------------------------------------------------------------------
# 2. Bit-exact CUDA vs golden parity & shard-invariance tests
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("cols", [1, 3, 7, 8, 16, 17, 257, 512, 3584, 7168])
def test_synth_bf16_cuda_vs_golden_zero_bit_diff(cols: int) -> None:
    seed = 0x123456789ABCDEF0
    rows = 19
    cuda_out = synth_bf16(rows, cols, seed, row_offset=5, col_offset=3, scale=0.02)
    gold_out = golden_synth_bf16(rows, cols, seed, row_offset=5, col_offset=3, scale=0.02)
    assert torch.equal(cuda_out.cpu().view(torch.int16), gold_out.view(torch.int16))


@requires_cuda
@pytest.mark.parametrize("cols", [32, 64, 512, 3072, 3584])
def test_synth_mxfp4_cuda_vs_golden_zero_bit_diff(cols: int) -> None:
    seed = 0x0FEDCBA987654321
    rows = 17
    c_cuda, s_cuda = synth_mxfp4(rows, cols, seed, row_offset=11, col_offset=64)
    c_gold, s_gold = golden_synth_mxfp4(rows, cols, seed, row_offset=11, col_offset=64)
    assert torch.equal(c_cuda.cpu(), c_gold)
    assert torch.equal(s_cuda.cpu(), s_gold)
    assert int(s_cuda.min().item()) >= 120 and int(s_cuda.max().item()) <= 127


@requires_cuda
def test_synth_shard_invariance_row_and_col_splits() -> None:
    """TP/EP/PP sharded synthesis must equal full synthesis with 0 bit diff."""
    seed = 424242
    full_bf16 = synth_bf16(64, 7168, seed, scale=0.02)
    # Irregular row + col shards (simulating TP + PP + odd splits)
    row_splits = [0, 7, 23, 64]
    col_splits = [0, 128, 1536, 3584, 7168]
    reconstructed = torch.empty_like(full_bf16)
    for r0, r1 in zip(row_splits[:-1], row_splits[1:], strict=True):
        for c0, c1 in zip(col_splits[:-1], col_splits[1:], strict=True):
            shard = synth_bf16(r1 - r0, c1 - c0, seed, row_offset=r0, col_offset=c0, scale=0.02)
            reconstructed[r0:r1, c0:c1] = shard
    assert torch.equal(full_bf16.view(torch.int16), reconstructed.view(torch.int16))

    # MXFP4 expert-sharded synthesis
    full_c, full_s = synth_mxfp4(48, 3584, seed)
    shards_c, shards_s = [], []
    for r0, r1 in ((0, 13), (13, 31), (31, 48)):
        sc, ss = synth_mxfp4(r1 - r0, 3584, seed, row_offset=r0)
        shards_c.append(sc)
        shards_s.append(ss)
    assert torch.equal(full_c, torch.cat(shards_c, dim=0))
    assert torch.equal(full_s, torch.cat(shards_s, dim=0))


@requires_cuda
@pytest.mark.parametrize("row_bytes", [1, 7, 15, 16, 17, 31, 64, 513, 14336])
def test_fixture_checksum_cuda_vs_golden_zero_bit_diff(row_bytes: int) -> None:
    g = torch.Generator(device="cpu").manual_seed(row_bytes + 99)
    raw = torch.randint(0, 256, (11, row_bytes), generator=g, dtype=torch.uint8)
    seed = 0xCAFEBABE12345678
    cuda_chk = fixture_checksum_u64(raw.cuda(), seed=seed).cpu()
    gold_chk = golden_checksum_u64(raw, seed=seed)
    assert torch.equal(cuda_chk, gold_chk)

    # Single-bit flip must change the exact affected row digest and no other row
    corrupted = raw.clone()
    corrupted[4, row_bytes // 2] ^= 0x01
    cuda_chk_corrupt = fixture_checksum_u64(corrupted.cuda(), seed=seed).cpu()
    diff_rows = torch.nonzero(cuda_chk != cuda_chk_corrupt, as_tuple=False).flatten().tolist()
    assert diff_rows == [4]


# ---------------------------------------------------------------------------
# 3. 4-layer KDA+DSA & 13-layer AttnRes-boundary fixture tests
# ---------------------------------------------------------------------------


@requires_cuda
def test_4layer_kda_dsa_fixture_original_shapes_and_determinism() -> None:
    b1 = build_4layer_kda_dsa_fixture(base_seed=777, active_expert_slice=2)
    b2 = build_4layer_kda_dsa_fixture(base_seed=777, active_expert_slice=2)

    assert b1.num_layers == 4
    assert not b1.crosses_attn_res_boundary
    assert b1.has_dsa_sparse_eviction
    assert [ls.attention_kind for ls in b1.layer_specs] == ["kda", "kda", "kda", "dsa"]
    assert [ls.mlp_kind for ls in b1.layer_specs] == [
        "dense",
        "latent_mxfp4_moe",
        "latent_mxfp4_moe",
        "latent_mxfp4_moe",
    ]
    # Verify exact original K3.1 tensor shapes
    assert b1.tensors["input_hidden"].full_shape == (3072, 7168)
    assert b1.tensors["layers.0.mlp.gate_proj"].full_shape == (33792, 7168)
    assert b1.tensors["layers.1.block_sparse_moe.experts.w1"].full_shape == (896, 3072, 3584)
    assert b1.tensors["layers.3.self_attn.indexer_q_proj"].full_shape == (4096, 7168)

    assert b1.base_seed == 777
    checked = verify_fixture_checksums(b1)
    assert checked == len(b1.tensors)
    for k in b1.tensors:
        assert torch.equal(b1.tensors[k].row_checksums, b2.tensors[k].row_checksums)


@requires_cuda
def test_13layer_attnres_boundary_fixture() -> None:
    bundle = build_13layer_attnres_fixture(base_seed=888, active_expert_slice=2)
    assert bundle.num_layers == 13
    assert bundle.crosses_attn_res_boundary
    assert bundle.has_dsa_sparse_eviction

    # Official 1-based DSA layers in 1..13 are 4, 8, 12
    dsa_layers = [ls.layer_idx_1based for ls in bundle.layer_specs if ls.attention_kind == "dsa"]
    assert dsa_layers == [4, 8, 12]

    # Layer 12 closes AttnRes block 0; Layer 13 opens AttnRes block 1
    assert bundle.layer_specs[11].attn_res_block_id == 0
    assert bundle.layer_specs[11].is_attn_res_boundary
    assert bundle.layer_specs[12].attn_res_block_id == 1
    assert not bundle.layer_specs[12].is_attn_res_boundary

    # Verify checksum integrity + fail-closed detection of single-bit corruption
    assert bundle.base_seed == 888
    assert verify_fixture_checksums(bundle) == len(bundle.tensors)
    entry = bundle.tensors["layers.12.attn_res_query"]
    raw_i16 = entry.tensor.view(torch.int16)
    raw_i16[0, 17] ^= 1
    with pytest.raises(AssertionError, match="checksum mismatch"):
        verify_fixture_checksums(bundle, base_seed=888)


@requires_cuda
def test_device_checksum_and_transfer_preserve_rows():
    x = synth_bf16(3, 128, 99)
    host = torch.empty_like(x, device="cpu", pin_memory=True)
    host.copy_(x)
    assert torch.equal(fixture_checksum_u64(x, 99).cpu(), golden_checksum_u64(host, 99))


@pytest.mark.parametrize("seed", [0, 777])
def test_checksum_uses_recorded_seed(monkeypatch, seed):
    from rl_engine.validation.k31_capacity_fixture import fixtures

    monkeypatch.setattr(fixtures, "fixture_checksum_u64", golden_checksum_u64)
    monkeypatch.setattr(fixtures, "synth_bf16", golden_synth_bf16)
    entry = fixtures._make_bf16_entry("probe", 2, 16, seed)
    bundle = fixtures.K31FixtureBundle(
        fixture_name="probe",
        num_layers=0,
        active_expert_slice=1,
        spec=KimiK31Spec(),
        layer_specs=(),
        tensors={entry.name: entry},
        packed_cu_seqlens=(0, 2),
        has_dsa_sparse_eviction=False,
        crosses_attn_res_boundary=False,
        base_seed=seed,
    )
    assert verify_fixture_checksums(bundle) == 1
    assert verify_fixture_checksums(bundle, base_seed=seed) == 1
    with pytest.raises(AssertionError, match="checksum mismatch on probe"):
        verify_fixture_checksums(bundle, base_seed=seed + 1)
