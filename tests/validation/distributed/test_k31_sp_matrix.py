# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 35: Kimi-K3.1 sequence parallelism on the qualified TP/PP/EP layouts."""

from __future__ import annotations

import os
import socket
from datetime import timedelta
from typing import Any

import pytest
import torch

from rl_engine.validation.distributed import k31_sp_matrix as spm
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
_FULL = tpm.K31TPGeometry()
_REDUCED = tpm.K31TPGeometry.reduced()


# --------------------------------------------------------------------------- CPU


def test_fp32_tree_adds_pairs_and_rounds_once():
    parts = [torch.tensor([v], dtype=torch.bfloat16) for v in (256.0, 1.0, 1.0, -256.0, 0.5)]
    # ((256 + 1) + (1 - 256)) + 0.5 in FP32; rounding 256 + 1 to BF16 first would lose the 1.
    assert spm.fp32_tree(parts).tolist() == [2.5]
    assert spm.fp32_tree(parts).dtype == torch.bfloat16
    assert spm.fp32_tree(parts[:1]).tolist() == [256.0]


def _layout(**kw):
    kw.setdefault("geometry", _FULL)
    kw.setdefault("tokens", 3072)
    kw.setdefault("num_layers", 13)
    kw.setdefault("local_world", 8)
    return spm.validate_sp_layout(**kw)


@pytest.mark.unit
@pytest.mark.parametrize("tp", spm.SUPPORTED_SP_SIZES)
@pytest.mark.parametrize("pp", [1, 2, 4])
def test_qualified_sp_layouts_are_accepted(tp, pp):
    checks = _layout(tp=tp, sp=True, pp=pp)
    assert checks["sp_rows_per_rank"] * tp == 3072
    assert _layout(tp=tp, sp=True, pp=pp, ep=tp)["sp_rows_per_rank"] == 3072 // tp


@pytest.mark.unit
@pytest.mark.parametrize(
    "kw,code",
    [
        (dict(tp=1, sp=True), "sp_requires_tp"),
        (dict(tp=3, sp=True), "tp_not_qualified"),
        (dict(tp=16, sp=True, local_world=16), "tp_not_qualified"),
        (dict(tp=8, sp=True, local_world=4), "tp_group_crosses_node"),
        (dict(tp=8, sp=True, tokens=3070), "sp_tokens_not_divisible"),
        (dict(tp=4, sp=True, cp=2), "sp_cp_not_qualified"),
        (dict(tp=4, sp=False, cp=2), "cp_not_in_harness"),
        (dict(tp=4, sp=False, ep=4), "ep_needs_sp_token_layout"),
        (dict(tp=4, sp=True, ep=8), "ep_must_equal_sp_group"),
        (dict(tp=2, sp=True, ep=2, geometry=_REDUCED), "ep_needs_full_geometry"),
        (dict(tp=2, sp=True, pp=3), "pp_not_qualified"),
        (dict(tp=2, sp=True, pp=8, num_layers=4), "pp_exceeds_layers"),
    ],
)
def test_unsupported_sp_layouts_fail_closed(kw, code):
    with pytest.raises(spm.SPLayoutError) as err:
        _layout(**kw)
    assert err.value.code == code


@pytest.mark.unit
@pytest.mark.parametrize("cp", [2, 4, 8])
@pytest.mark.parametrize("tp", spm.SUPPORTED_SP_SIZES)
def test_sp_inside_cp_zigzag_shards_covers_every_token_once(cp, tp):
    layout = spm.sp_cp_layout([0, 2560, 3072], cp, tp)
    assert layout["exact_cover"], layout
    # Still not a qualified compute layout.
    with pytest.raises(spm.SPLayoutError, match="sp_cp_not_qualified"):
        _layout(tp=tp, sp=True, cp=cp)


@pytest.mark.unit
def test_pp_wire_agreement_rejects_an_sp_mismatch():
    a = spm.pp_wire_spec(0, 7, 13, 1, 1, 768, True, 4)
    b = spm.pp_wire_spec(7, 13, 13, 1, 1, 768, True, 4)
    assert spm.pp_wire_problems([a, b]) == []
    nosp = spm.pp_wire_spec(7, 13, 13, 1, 1, 3072, False, 4)
    assert any("send" in p for p in spm.pp_wire_problems([a, nosp]))
    gap = spm.pp_wire_spec(8, 13, 13, 1, 1, 768, True, 4)
    assert any("gap" in p for p in spm.pp_wire_problems([a, gap]))


@pytest.mark.unit
@pytest.mark.parametrize("tp", spm.SUPPORTED_SP_SIZES)
def test_sp_moves_the_same_bytes_as_the_tp_all_reduce(tp):
    for fixture in spm.FIXTURES_MAIN:
        tp_only = spm.sp_comm_schedule(fixture, tp, False)
        sp = spm.sp_comm_schedule(fixture, tp, True)
        lm_head_ag = sp["ops"][-1]
        assert lm_head_ag["region"] == "lm_head"
        # AG + RS per TP region carries the volume of one ring all-reduce.
        assert sp["bytes_per_rank"] - lm_head_ag["bytes"] == tp_only["bytes_per_rank"]
        assert sp["residual_bytes_per_rank"] * tp == tp_only["residual_bytes_per_rank"]
        assert sp["collectives"] == 2 * tp_only["collectives"] + 1


@pytest.mark.unit
def test_cases_cells_and_manifest():
    assert spm.STRICT_SP_CASE.strict
    assert not any(c.strict for c in spm.SP_NEGATIVE_CONTROLS + spm.SP_PRIOR_ART_CASES)
    with pytest.raises(spm.SPLayoutError):
        spm.SPCase(reduce_scatter="ring_bf16")
    node_gpus = {"node1": 8, "node2": 8, "node1x4": 4, "node2x4": 4}
    for preset in spm.PRESETS:
        cells = spm.preset_cells(preset)
        keys = [c.key for c in cells]
        assert len(keys) == len(set(keys))
        world = node_gpus[preset] * (2 if preset.startswith("node2") else 1)
        for cell in cells:
            assert cell.reference().key in keys, cell
            assert cell.case in spm.ALL_SP_CASES
            assert world % cell.group_size == 0, (preset, cell)
            spec = tpm.FIXTURES[cell.fixture]
            spm.validate_sp_layout(
                tpm.K31TPGeometry(),
                tokens=sum(spec["seqlens"]),
                num_layers=spec["num_layers"],
                tp=cell.tp,
                sp=cell.sp,
                pp=cell.pp,
                local_world=node_gpus[preset],
            )
    # The 8-GPU presets do not fit 4-GPU nodes: TP8/SP8 must fail closed there.
    with pytest.raises(spm.SPLayoutError) as err:
        spm.validate_sp_layout(
            tpm.K31TPGeometry(), tokens=3072, num_layers=13, tp=8, sp=True, local_world=4
        )
    assert err.value.code == "tp_group_crosses_node"
    with pytest.raises(ValueError):
        spm.preset_cells("node3")
    manifest = spm.manifest()
    assert manifest["reduction_order"]["reduce_scatter"].startswith("fixed_tree_fp32_rank_asc")
    assert manifest["placement"]["tp_region.exit"].startswith("reduce_scatter")


def _rec(layer, op, placement, values):
    return tpm.BoundaryRecord(layer, op, placement, torch.tensor(values, dtype=torch.int64))


@pytest.mark.unit
@pytest.mark.parametrize("tp,row,owner", [(2, 5, 1), (4, 2, 1), (8, 7, 7)])
def test_first_drift_names_the_owning_sp_rank(tp, row, owner):
    ref = [_rec(0, "a", "replicated", list(range(8))), _rec(0, "b", "replicated", [1])]
    got = [
        _rec(0, "a", "seq_sharded", list(range(8))),
        _rec(0, "b", "replicated", [1]),
    ]
    assert spm.sp_first_drift(ref, got, tp, 8 // tp) is None
    got[0].fingerprints[row] += 1
    drift = spm.sp_first_drift(ref, got, tp, 8 // tp)
    assert drift["op"] == "a" and drift["first_row"] == row
    assert drift["owner_sp_rank"] == owner and drift["placement"] == "seq_sharded"


@pytest.mark.unit
def test_strip_extra_drops_only_the_norm_boundaries():
    records = [_rec(0, op, "replicated", [1]) for op in ("x", *sorted(spm.SP_EXTRA_OPS), "y")]
    assert [r.op for r in spm.strip_extra(records)] == ["x", "y"]


# --------------------------------------------------------------------------- GPU


@pytest.mark.ws2
@pytest.mark.skipif(not _GPU, reason="needs a CUDA build of rl_engine._C with the K3.1 kernels")
def test_sp_chain_without_sp_matches_item31_chain():
    ctx31 = tpm.TPContext(tp_size=1, tp_rank=0, group=None, case=tpm.STRICT_CASE)
    a = tpm.run_tp_chain("reduced_13layer", ctx31)
    ctx = spm.SPContext(tp_size=1, tp_rank=0, group=None, case=tpm.STRICT_CASE)
    b = spm.run_sp_chain("reduced_13layer", ctx)
    ref = {"selected_logp": a.selected_logp, "lse": a.lse, "boundaries": a.boundaries}
    got = {
        "selected_logp": b.selected_logp,
        "lse": b.lse,
        "boundaries": spm.strip_extra(b.boundaries),
    }
    cmp = tpm.compare_to_reference(ref, got, 1)
    assert cmp["bitwise_equal"], cmp


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _payload(res):
    return {
        "selected_logp": res.selected_logp.cpu(),
        "lse": res.lse.cpu(),
        "boundaries": res.boundaries,
    }


def _worker(rank: int, world: int, port: int, fixture: str, queue) -> None:
    import torch.distributed as dist

    from rl_engine.models.kimi_k31.pipeline_map import plan_stages

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=10),
    )
    try:
        results: dict[Any, Any] = {}
        ref_ctx = spm.SPContext(tp_size=1, tp_rank=0, group=None, case=tpm.STRICT_CASE)
        results[(1, False, 1, "strict")] = _payload(spm.run_sp_chain(fixture, ref_ctx))
        cases = [spm.STRICT_SP_CASE] + [
            c
            for c in spm.SP_NEGATIVE_CONTROLS
            if c.name in ("nc_fault_rs_row", "nc_residual_fused", "nc_rs_rotated")
        ]
        for tp in [t for t in spm.SUPPORTED_SP_SIZES if t <= world]:
            groups = [dist.new_group(list(range(r, r + tp))) for r in range(0, world, tp)]
            group = groups[rank // tp]
            for case in cases:
                ctx = spm.SPContext(
                    tp_size=tp,
                    tp_rank=rank % tp,
                    group=group,
                    case=case.tp_case(),
                    sequence_parallel=True,
                    sp_case=case,
                )
                res = spm.run_sp_chain(fixture, ctx)
                results[(tp, True, 1, case.name)] = _payload(res)
        # PP2 x TP2-SP on the first four ranks, stage cut inside an AttnRes block.
        if world >= 4:
            groups = [dist.new_group(list(range(r, r + 2))) for r in range(0, world, 2)]
            in_pipe = rank < 4
            stage = rank // 2
            smap = plan_stages(tpm.FIXTURES[fixture]["num_layers"], 2, policy="even_layers")
            if in_pipe:
                st = smap.stages[stage]
                link = spm.PPLink(
                    prev_rank=rank - 2 if stage else None,
                    next_rank=rank + 2 if stage == 0 else None,
                    entries_in=st.entries_in,
                    entries_out=st.entries_out,
                )
                ctx = spm.SPContext(
                    tp_size=2,
                    tp_rank=rank % 2,
                    group=groups[rank // 2],
                    case=tpm.STRICT_CASE,
                    sequence_parallel=True,
                )
                res = spm.run_sp_chain(fixture, ctx, stage=(st.lo, st.hi), link=link)
                part = {
                    "stage": stage,
                    "tp_rank": rank % 2,
                    "records": res.boundaries,
                    "handoff": res.handoff,
                    "logp": None if res.selected_logp is None else res.selected_logp.cpu(),
                    "lse": None if res.lse is None else res.lse.cpu(),
                }
            else:
                part = None
            parts: list[Any] = [None] * world
            dist.all_gather_object(parts, part)
            if rank == world - 1:
                lead = sorted(
                    (p for p in parts if p and p["tp_rank"] == 0), key=lambda p: p["stage"]
                )
                results[(2, True, 2, "strict")] = {
                    "selected_logp": lead[-1]["logp"],
                    "lse": lead[-1]["lse"],
                    "boundaries": [b for p in lead for b in p["records"]],
                }
                sent = {p["tp_rank"]: p["handoff"]["sent"] for p in parts if p and p["stage"] == 0}
                got = {p["tp_rank"]: p["handoff"]["recv"] for p in parts if p and p["stage"] == 1}
                results["handoff_equal"] = sent == got
        if rank == world - 1:
            ref = results[(1, False, 1, "strict")]
            tokens = sum(tpm.FIXTURES[fixture]["seqlens"])
            out = {}
            for key, payload in results.items():
                if key == "handoff_equal":
                    out[key] = payload
                    continue
                tp = key[0]
                out[key] = spm.sp_compare(ref, payload, tp, tokens // tp if key[1] else None)
            queue.put(out)
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(not _GPU, reason="needs a CUDA build of rl_engine._C with the K3.1 kernels")
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1, reason="spawns its own worker processes"
)
@pytest.mark.parametrize("fixture", ["reduced_4layer", "reduced_13layer"])
def test_reduced_sp_chain_bitwise_and_controls_localized(fixture):
    import torch.multiprocessing as mp

    world = 8 if torch.cuda.device_count() >= 8 else (4 if torch.cuda.device_count() >= 4 else 2)
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    mp.spawn(_worker, args=(world, _free_port(), fixture, queue), nprocs=world, join=True)
    out = queue.get(timeout=60)
    tokens = sum(tpm.FIXTURES[fixture]["seqlens"])
    for key, cmp in out.items():
        if key == "handoff_equal":
            assert cmp is True
            continue
        tp, _, pp, name = key
        if name == "strict":
            assert cmp["bitwise_equal"], (key, cmp)
        elif name == "nc_fault_rs_row":
            drift = cmp["first_drift"]
            assert (drift["layer"], drift["op"]) == (1, "kda.o_proj_reduced"), drift
            assert drift["owner_sp_rank"] == tp - 1, drift
            assert drift["first_row"] == (tp - 1) * (tokens // tp) + spm.FAULT_LOCAL_ROW
        elif name == "nc_residual_fused":
            # The reduction itself is recorded unfused: only the rounding of the fused residual
            # can move the residual stream.
            assert not cmp["bitwise_equal"], (key, cmp)
            assert (cmp["first_drift"]["layer"], cmp["first_drift"]["op"]) == (0, "layer_out")
        elif name == "nc_rs_rotated":
            # Two operands commute: the rotated tree only differs from SP4 on.
            assert cmp["bitwise_equal"] == (tp == 2), (key, cmp)
