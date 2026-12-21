# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 31: Kimi-K3.1 TP2/TP4/TP8 placement-invariance matrix."""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch

from rl_engine.validation.distributed import k31_tp_matrix as tpm


def _has_ext(*symbols: str) -> bool:
    try:
        from rl_engine.backends.extension import _C, _EXT_AVAILABLE
    except ImportError:
        return False
    return bool(_EXT_AVAILABLE) and all(hasattr(_C, s) for s in symbols)


_KERNELS = (
    "det_gemm_fwd_rhs_transposed",
    "rmsnorm_forward",
    "k31_fixture_synth_bf16",
    "k31_row_fingerprint",
    "deterministic_logp_tile_stats",
    "k31_gate_gemm",
)
_GPU = torch.cuda.is_available() and torch.version.hip is None and _has_ext(*_KERNELS)


# --------------------------------------------------------------------------- CPU


@pytest.mark.unit
@pytest.mark.parametrize(
    "tp_sizes,cases,world,local_world",
    [
        ([1, 3], ["strict"], 8, 8),  # not a qualified topology
        ([1, 8], ["strict"], 8, 4),  # a TP group would span two nodes
        ([1, 4], ["strict"], 12, 6),  # does not divide the ranks of a node
        ([2, 4], ["strict"], 8, 8),  # no TP1 reference
        ([1, 2], ["nc_nccl_reduce"], 8, 8),  # no strict reference
    ],
)
def test_matrix_request_fails_closed(tp_sizes, cases, world, local_world):
    from benchmarks.kimi_k31_tp_matrix import _check_request

    _check_request([1, 2, 4], ["strict", "nc_nccl_reduce"], 16, 8)
    with pytest.raises(tpm.TPMatrixError):
        _check_request(tp_sizes, cases, world, local_world)


@pytest.mark.unit
@pytest.mark.parametrize("geometry", [tpm.K31TPGeometry(), tpm.K31TPGeometry.reduced()])
@pytest.mark.parametrize("tp", tpm.SUPPORTED_TP_SIZES)
def test_supported_tp_sizes_give_canonical_shards(geometry, tp):
    checks = geometry.validate_tp(tp)
    assert checks["heads_per_rank"] * tp == geometry.num_heads
    for name, k_size in geometry.row_parallel_k().items():
        # Each rank's K slice is a whole subtree of the midpoint K tree.
        assert checks[f"{name}.k_per_rank"] * tp == k_size
        assert (k_size // tp) % tpm.K_TREE_LEAF == 0


@pytest.mark.unit
@pytest.mark.parametrize("tp", [3, 6, 16, 32])
def test_unqualified_tp_sizes_fail_closed(tp):
    with pytest.raises(tpm.TPMatrixError, match="not a qualified topology"):
        tpm.K31TPGeometry().validate_tp(tp)


@pytest.mark.unit
def test_misaligned_row_parallel_k_fails_closed():
    geometry = tpm.K31TPGeometry(dense_intermediate=8 * 100)
    with pytest.raises(tpm.TPMatrixError, match="canonical K-subtrees"):
        geometry.validate_tp(2)


@pytest.mark.unit
def test_full_geometry_matches_pinned_release_config():
    import json
    from pathlib import Path

    import rl_engine.models.kimi_k31 as k31

    cfg = json.loads((Path(k31.__file__).parent / "release_config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    g = tpm.K31TPGeometry()
    assert g.hidden == cfg["hidden_size"]
    assert g.vocab == cfg["vocab_size"]
    assert g.num_heads == cfg["num_attention_heads"]
    assert g.dense_intermediate == cfg["intermediate_size"]
    assert g.shared_intermediate == cfg["num_shared_experts"] * cfg["moe_intermediate_size"]
    assert g.q_lora_rank == cfg["q_lora_rank"] and g.kv_lora_rank == cfg["kv_lora_rank"]
    assert g.index_topk == cfg["dsa_config"]["index_topk"]
    assert list(g.dsa_layers_1based) == cfg["dsa_config"]["dsa_layers"]
    assert g.situ_beta == cfg["activation_situ_beta"]
    assert g.situ_linear_beta == cfg["activation_situ_linear_beta"]


@pytest.mark.unit
def test_canonical_k_chunks_keep_one_det_gemm_route():
    assert tpm.canonical_k_chunks(12288) == 1
    assert tpm.canonical_k_chunks(32768) == 1
    assert tpm.canonical_k_chunks(33792) == 2  # K3.1 layer-0 dense down_proj at TP1
    assert tpm.canonical_k_chunks(16896) == 1
    with pytest.raises(tpm.TPMatrixError):
        tpm.canonical_k_chunks(32768 * 8 + 32)


@pytest.mark.unit
@pytest.mark.parametrize("tp", tpm.SUPPORTED_TP_SIZES)
def test_route_table_is_tp_invariant_only_with_chunking(tp):
    table = tpm.gemm_route_table(tpm.K31TPGeometry(), tp)
    assert {row["route"] for name, row in table.items() if row["placement"] == "row"} == {
        "tma_midpoint_tree"
    }
    dense = table["dense.down_proj"]
    if tp == 1:
        assert dense["k_chunks"] == 2
        assert dense["route_without_chunking"] == "naive_midpoint_tree"
    else:
        assert dense["k_chunks"] == 1 and dense["route_without_chunking"] == dense["route"]
    # Column-parallel shards never cross the BN boundary differently from TP1.
    tp1 = tpm.gemm_route_table(tpm.K31TPGeometry(), 1)
    for name, row in table.items():
        if row["placement"] in ("column", "replicated"):
            assert row["route"] == tp1[name]["route"], name


@pytest.mark.unit
def test_layer_plan_follows_pinned_schedule():
    g = tpm.K31TPGeometry()
    four = tpm.layer_plan(4, g)
    assert [lp.attention for lp in four] == ["kda", "kda", "kda", "dsa"]
    assert [lp.mlp for lp in four] == ["dense", "moe_shared", "moe_shared", "moe_shared"]
    thirteen = tpm.layer_plan(13, g)
    assert [lp.layer for lp in thirteen if lp.attention == "dsa"] == [3, 7, 11]
    assert [lp.layer for lp in thirteen if lp.attn_res_push] == [0, 12]


@pytest.mark.unit
def test_cases_and_manifest():
    assert tpm.STRICT_CASE.strict
    assert not any(c.strict for c in tpm.NEGATIVE_CONTROLS + tpm.PRIOR_ART_CASES)
    assert {c.name for c in tpm.PRIOR_ART_CASES} == {"pa_sglang_det_reduce", "pa_vllm_bi_gemm"}
    with pytest.raises(tpm.TPMatrixError):
        tpm.TPCase(gemm="split_k")
    manifest = tpm.manifest()
    assert manifest["placement"]["moe.routed_experts"].startswith("not_in_scope")
    assert manifest["supported_tp"] == [1, 2, 4, 8]
    # The strict GEMM is a BF16-node tree, never labeled FP32 accumulation.
    assert manifest["gemm_contracts"]["det_gemm_tree"].startswith("bf16_leaf_det_tree")


def _record(layer, op, placement, values):
    return tpm.BoundaryRecord(layer, op, placement, torch.tensor(values, dtype=torch.int64))


@pytest.mark.unit
@pytest.mark.parametrize("tp,chunk,owner", [(2, 5, 1), (4, 5, 2), (8, 5, 5), (8, 0, 0)])
def test_first_drift_names_the_owning_rank(tp, chunk, owner):
    ref = [
        _record(0, "a", "replicated", [1, 2, 3]),
        _record(0, "b", "sharded", [[c * 10 + r for r in range(3)] for c in range(8)]),
    ]
    bad = [tpm.BoundaryRecord(r.layer, r.op, r.placement, r.fingerprints.clone()) for r in ref]
    bad[1].fingerprints[chunk, 2] += 1
    assert tpm.first_drift(ref, ref, tp) is None
    drift = tpm.first_drift(ref, bad, tp)
    assert drift["op"] == "b" and drift["first_chunk"] == chunk and drift["first_row"] == 2
    assert drift["owner_tp_rank"] == owner


@pytest.mark.unit
def test_first_drift_reports_first_replicated_row_and_schedule_mismatch():
    ref = [_record(1, "x", "replicated", [1, 2, 3]), _record(1, "y", "replicated", [4])]
    bad = [_record(1, "x", "replicated", [1, 9, 3]), _record(1, "y", "replicated", [5])]
    drift = tpm.first_drift(ref, bad, 4)
    assert (drift["op"], drift["first_row"], drift["mismatched_rows"]) == ("x", 1, 1)
    other = [_record(1, "z", "replicated", [1, 2, 3]), ref[1]]
    assert tpm.first_drift(ref, other, 2)["kind"] == "schedule_mismatch"
    assert tpm.first_drift(ref, ref[:1], 2)["kind"] == "boundary_count_mismatch"


# --------------------------------------------------------------------------- GPU


@pytest.mark.ws2
@pytest.mark.skipif(not _GPU, reason="needs a CUDA build of rl_engine._C with the K3.1 kernels")
def test_weight_bank_shards_equal_slices_of_the_full_tensor():
    bank = tpm.WeightBank()
    full = bank.full("probe", 64, 96)
    for tp in tpm.SUPPORTED_TP_SIZES:
        for rank in range(tp):
            ctx = tpm.TPContext(tp_size=tp, tp_rank=rank, group=object(), case=tpm.STRICT_CASE)
            rows = bank.rows("probe", 64, 96, ctx)
            cols = bank.cols("probe", 64, 96, ctx)
            assert torch.equal(rows, full[rank * 64 // tp : (rank + 1) * 64 // tp])
            assert torch.equal(cols, full[:, rank * 96 // tp : (rank + 1) * 96 // tp])


@pytest.mark.ws2
@pytest.mark.skipif(not _GPU, reason="needs a CUDA build of rl_engine._C with the K3.1 kernels")
def test_reduced_tp1_chain_is_run_to_run_bitwise():
    ctx = tpm.TPContext(tp_size=1, tp_rank=0, group=None, case=tpm.STRICT_CASE)
    a = tpm.run_tp_chain("reduced_4layer", ctx)
    b = tpm.run_tp_chain("reduced_4layer", ctx)
    payload = {"selected_logp": a.selected_logp, "lse": a.lse, "boundaries": a.boundaries}
    again = {"selected_logp": b.selected_logp, "lse": b.lse, "boundaries": b.boundaries}
    cmp = tpm.compare_to_reference(payload, again, 1)
    assert cmp["bitwise_equal"], cmp
    assert torch.isfinite(a.selected_logp).all()
    assert (a.selected_logp <= 0).all()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _worker(rank: int, world: int, port: int, fixture: str, queue) -> None:
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=10),
    )
    try:
        results = {}
        tree = {}
        fault = next(c for c in tpm.NEGATIVE_CONTROLS if c.name == "nc_fault_oproj")
        cases = (tpm.STRICT_CASE, fault)
        for tp in [t for t in tpm.SUPPORTED_TP_SIZES if t <= world]:
            groups = [
                dist.new_group(list(range(r, r + tp))) if tp > 1 else None
                for r in range(0, world, tp)
            ]
            group = groups[rank // tp]
            strict_ctx = tpm.TPContext(
                tp_size=tp, tp_rank=rank % tp, group=group, case=tpm.STRICT_CASE
            )
            tree[tp] = tpm.collective_tree_check(strict_ctx)
            for case in cases:
                ctx = tpm.TPContext(tp_size=tp, tp_rank=rank % tp, group=group, case=case)
                res = tpm.run_tp_chain(fixture, ctx)
                results[(tp, case.name)] = {
                    "selected_logp": res.selected_logp.cpu(),
                    "lse": res.lse.cpu(),
                    "boundaries": res.boundaries,
                }
        if rank == world - 1:
            ref = results[(1, "strict")]
            out = {}
            for (tp, name), payload in results.items():
                out[(tp, name)] = tpm.compare_to_reference(ref, payload, tp)
            queue.put((out, tree))
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(not _GPU, reason="needs a CUDA build of rl_engine._C with the K3.1 kernels")
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1, reason="spawns its own worker processes"
)
@pytest.mark.parametrize("fixture", ["reduced_4layer", "reduced_13layer"])
def test_reduced_chain_tp_matrix_bitwise_and_fault_localized(fixture):
    import torch.multiprocessing as mp

    world = 8 if torch.cuda.device_count() >= 8 else (4 if torch.cuda.device_count() >= 4 else 2)
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    mp.spawn(_worker, args=(world, _free_port(), fixture, queue), nprocs=world, join=True)
    out, tree = queue.get(timeout=60)
    for tp, check in tree.items():
        assert all(v for k, v in check.items() if k != "tp"), (tp, check)
    for (tp, name), cmp in out.items():
        if name == "strict":
            assert cmp["bitwise_equal"], (tp, cmp)
            assert cmp["logp_mismatched_tokens"] == 0 and cmp["logp_max_abs_diff"] == 0.0
        elif tp == 1:
            assert cmp["bitwise_equal"], (tp, name, cmp)  # faults only fire at TP > 1
        else:
            drift = cmp["first_drift"]
            assert drift["layer"] == 1 and drift["op"].endswith("o_proj.weight_t"), drift
            assert drift["owner_tp_rank"] == tp - 1, drift
