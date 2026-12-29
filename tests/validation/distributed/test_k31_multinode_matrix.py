# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 single-node to multi-node layout matrix (RFC #924 item 37).

CPU tests: layout registry, placements, mesh groups, fail-closed rejections, the CP
zigzag/relay schedule and drift localization. GPU tests (single device): the item 37
chain reproduces the item 31 chain bit for bit at TP1, and the KDA state relay over
zigzag chunks reproduces the unsharded recurrence bit for bit.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.validation.distributed import k31_multinode_matrix as mm
from rl_engine.validation.distributed import k31_tp_matrix as tpm

WORLDS = (8, 16, 32)


def _has_ext() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from rl_engine.backends.extension import _C

        return all(
            hasattr(_C, n)
            for n in ("k31_row_fingerprint", "k31_cp_zigzag_index_map", "k31_moe_combine")
        )
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_ext(), reason="needs CUDA and the built _C extension")


# ---------------------------------------------------------------------------
# Placements and mesh
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("name", mm.PLACEMENTS)
def test_placements_are_bijections(world, name):
    if name == "round_robin_nodes" and world == 8:
        with pytest.raises(mm.MeshError, match="placement_needs_nodes"):
            mm.make_placement(name, world, 8)
        return
    p = mm.make_placement(name, world, 8)
    assert sorted(p.logical_to_physical) == list(range(world))
    assert all(p.logical_to_physical[p.physical_to_logical[r]] == r for r in range(world))


def test_placement_shapes():
    rr = mm.make_placement("round_robin_nodes", 16, 8)
    assert rr.logical_to_physical[:4] == (0, 8, 1, 9)
    rev = mm.make_placement("reverse_local", 16, 8)
    assert rev.logical_to_physical[:2] == (7, 6) and rev.logical_to_physical[8] == 15
    nr = mm.make_placement("node_reversed", 16, 8)
    assert nr.logical_to_physical[0] == 8 and nr.logical_to_physical[8] == 0
    assert mm.make_placement("shuffled", 8, 8) == mm.make_placement("shuffled", 8, 8)
    with pytest.raises(mm.MeshError, match="inhomogeneous_world"):
        mm.make_placement("contiguous", 12, 8)


@pytest.mark.parametrize("name", ["reverse_local", "shuffled", "round_robin_nodes"])
def test_tp_groups_follow_group_rank_order(name):
    layout = mm.K31Layout(tp=4, pp=2, cp=2)
    p = mm.make_placement(name, 16, 8, layout=layout)
    groups = mm.mesh_groups(layout, 16, p)
    assert all(list(g) == sorted(g) for g in groups.tp)
    assert sorted(r for g in groups.tp for r in g) == list(range(16))


def test_logical_coords_match_977_decomposition():
    from rl_engine.validation.distributed.k31_ownership_trace import K31ParallelTopology

    layout = mm.K31Layout(tp=2, pp=2, cp=2, ep=4)
    topo = K31ParallelTopology(world_size=16, dp_size=2, tp_size=2, pp_size=2, ep_size=4,
                               cp_size=2)  # fmt: skip
    for r in range(16):
        c = mm.logical_coords(layout, 16, r)
        t = topo.rank_coords(r)
        assert (c.tp, c.cp, c.dp, c.pp, c.ep) == (
            t["tp_rank"], t["cp_rank"], t["dp_rank"], t["pp_rank"], t["ep_rank"]
        )  # fmt: skip
        assert mm.logical_rank(layout, 16, tp=c.tp, cp=c.cp, dp=c.dp, pp=c.pp) == r


def test_mesh_groups_partition_world():
    layout = mm.K31Layout(tp=2, pp=2, cp=2, ep=8)
    g = mm.mesh_groups(layout, 32, mm.make_placement("contiguous", 32, 8))
    for groups, size in ((g.tp, 2), (g.cp, 2), (g.ep, 8)):
        flat = sorted(r for grp in groups for r in grp)
        assert flat == list(range(32)) and all(len(x) == size for x in groups)
    # EP blocks never cross a pipeline stage.
    assert all(len({r // 16 for r in grp}) == 1 for grp in g.ep)


# ---------------------------------------------------------------------------
# Plan and fail-closed rejections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world,local", [(8, 8), (16, 8), (32, 8), (4, 4), (8, 4)])
def test_default_plan_validates(world, local):
    cells = mm.default_cells(world, local)
    assert len({c.cell_id for c in cells}) == len(cells)
    for c in cells:
        p = mm.make_placement(c.placement, world, local, layout=c.layout)
        info = mm.validate_layout(c.layout, c.fixture, world, local, p,
                                  tp_transport=c.tp_transport)  # fmt: skip
        assert info["dp"] * c.layout.model_ranks == world
    refs = [c for c in cells if c.layout == mm.REFERENCE_LAYOUT and c.chain == "item37"]
    sp_fixtures = {mm.SP_FIXTURE_4L, mm.SP_FIXTURE_13L}
    assert {c.fixture for c in refs} == {mm.FIXTURE_4L, mm.FIXTURE_13L} | sp_fixtures
    item35_refs = [c for c in cells if c.case == mm.ITEM35_REFERENCE_CASE]
    assert {c.fixture for c in item35_refs} == sp_fixtures
    sp = [c for c in cells if c.layout.sp > 1]
    assert sp and all(c.chain == "item35" and c.fixture in sp_fixtures for c in sp)


@pytest.mark.parametrize("world", (16, 32))
def test_sp_groups_span_nodes(world):
    crossing = []
    for c in mm.default_cells(world, 8):
        if c.layout.sp == 1:
            continue
        p = mm.make_placement(c.placement, world, 8, layout=c.layout)
        info = mm.validate_layout(c.layout, c.fixture, world, 8, p)
        assert info["tp_transport"] == "sp_all_to_all_tree"
        assert info["sp_rows_per_rank"] * c.layout.tp == 3072
        if info["inter_node"]["tp"]:
            crossing.append(c.cell_id)
    assert crossing


def test_sp_rules_fail_closed():
    p = mm.make_placement("contiguous", 8, 8)
    for layout, fixture, code in (
        (mm.K31Layout(tp=4, sp=2), mm.SP_FIXTURE_4L, "sp_must_equal_tp"),
        (mm.K31Layout(sp=2), mm.SP_FIXTURE_4L, "sp_must_equal_tp"),
        (mm.K31Layout(tp=2, cp=2, sp=2), mm.SP_FIXTURE_4L, "sp_with_cp_not_qualified"),
        (mm.K31Layout(tp=2, sp=2), mm.FIXTURE_4L, "sp_with_routed_experts_not_composed"),
    ):
        with pytest.raises(mm.MeshError, match=code):
            mm.validate_layout(layout, fixture, 8, 8, p)


def test_multinode_plan_crosses_nodes():
    for world, local in ((16, 8), (32, 8), (8, 4)):
        flags = {"tp": False, "cp": False, "ep": False, "pp": False}
        for c in mm.default_cells(world, local):
            p = mm.make_placement(c.placement, world, local, layout=c.layout)
            info = mm.validate_layout(c.layout, c.fixture, world, local, p)
            for k, v in info["inter_node"].items():
                flags[k] |= v
        assert all(flags.values()), (world, flags)


@pytest.mark.parametrize("world,local", [(8, 8), (16, 8), (32, 8), (4, 4), (8, 4)])
def test_rejected_layouts_fail_closed(world, local):
    rows = mm.rejected_layouts(world, local)
    assert rows and all(r["result"] == "rejected" for r in rows), rows
    codes = {r["code"] for r in rows}
    for code in (
        "tp_unsupported",
        "ep_unsupported",
        "cp_unsupported",
        "sp_with_routed_experts_not_composed",
        "sp_must_equal_tp",
        "sp_with_cp_not_qualified",
        "ep_spans_pp_stages",
        "ep_without_routed_experts",
        "pp_block_aligned_refused",
    ):
        assert code in codes, code  # fmt: skip


def test_ipc_tree_refused_across_nodes():
    layout = mm.K31Layout(tp=8)
    p = mm.make_placement("round_robin_nodes", 16, 8, layout=layout)
    with pytest.raises(mm.MeshError, match="tp_ipc_tree_spans_nodes"):
        mm.validate_layout(layout, mm.FIXTURE_4L, 16, 8, p, tp_transport="ipc")
    info = mm.validate_layout(layout, mm.FIXTURE_4L, 16, 8, p)
    assert info["tp_transport"] == "nccl_gather" and info["inter_node"]["tp"]


def test_plan_refuses_other_node_sizes():
    with pytest.raises(mm.MeshError, match="plan_needs_4_or_8_gpus_per_node"):
        mm.default_cells(12, 6)
    with pytest.raises(mm.MeshError, match="plan_4gpu_nodes"):
        mm.default_cells(16, 4)


def test_routed_ffn_override_changes_agreement_digest():
    p = mm.make_placement("contiguous", 8, 8)
    saved = {k: v["routed_ffn"] for k, v in mm.FIXTURES.items()}
    before = mm.layout_agreement_digest(mm.K31Layout(ep=2), p, mm.FIXTURE_4L)
    try:
        changed = mm.set_routed_ffn(1024)
        assert set(changed) == {mm.FIXTURE_4L, mm.FIXTURE_13L}
        assert mm.fixture_spec("reduced_4layer_moe")["routed_ffn"] == 64
        assert before != mm.layout_agreement_digest(mm.K31Layout(ep=2), p, mm.FIXTURE_4L)
        with pytest.raises(mm.MeshError, match="bad_routed_ffn"):
            mm.set_routed_ffn(0)
    finally:
        for k, v in saved.items():
            mm.FIXTURES[k]["routed_ffn"] = v


@pytest.fixture
def default_profile():
    yield
    mm.set_kernel_profile()


def test_kernel_profile_validates_and_changes_digest(default_profile):
    p = mm.make_placement("contiguous", 8, 8)
    before = mm.layout_agreement_digest(mm.K31Layout(tp=2), p, mm.FIXTURE_4L)
    assert mm.manifest()["kernel_profile"] == {"dsa": "portable", "experts": "ref"}
    assert mm.set_kernel_profile(dsa="sm90_strict", experts="sm90mx") == {
        "dsa": "sm90_strict",
        "experts": "sm90mx",
    }
    assert before != mm.layout_agreement_digest(mm.K31Layout(tp=2), p, mm.FIXTURE_4L)
    assert mm.manifest()["kernels"]["dsa"].startswith("rlk_k31_dsa_sm90_strict")
    assert mm.manifest()["kernels"]["routed_experts"].startswith("rlk_cuda_strict_p5_sm90")
    for bad, code in (
        ({"dsa": "fa3"}, "unknown_dsa_path"),
        ({"experts": "fp8"}, "unknown_expert_path"),
    ):
        with pytest.raises(mm.MeshError, match=code):
            mm.set_kernel_profile(**bad)
    mm.set_kernel_profile()
    assert before == mm.layout_agreement_digest(mm.K31Layout(tp=2), p, mm.FIXTURE_4L)


@pytest.mark.parametrize("dsa,experts", [("sm90_strict", "ref"), ("portable", "sm90mx")])
def test_sm90_paths_fail_closed_off_hopper(default_profile, dsa, experts):
    mm.set_kernel_profile(dsa=dsa, experts=experts)
    with pytest.raises(mm.MeshError, match="sm90_required"):
        mm.require_profile_device((10, 0))
    mm.require_profile_device((9, 0))
    mm.set_kernel_profile(dsa="emulated")
    mm.require_profile_device((10, 0))  # the emulation runs anywhere


@pytest.mark.parametrize("world,local", [(4, 4), (8, 4), (8, 8), (16, 8)])
def test_sm90_plan_keeps_item37_chain_and_adds_dsa_control(world, local):
    full = mm.default_cells(world, local)
    cells = mm.default_cells(world, local, sm90_plan=True)
    sp = {mm.SP_FIXTURE_4L, mm.SP_FIXTURE_13L}
    assert not [c for c in cells if c.fixture in sp or c.case.chain == "item35"]
    kept = [c.cell_id for c in full if c.fixture not in sp and c.case.chain != "item35"]
    assert [c.cell_id for c in cells[:-1]] == kept
    control = cells[-1]
    assert control.case.name == "nc_dsa_oproj_bitflip" and not control.case.strict
    assert control.case.fault is not None and control.case.fault.layer == 3
    assert tpm.layer_plan(4, tpm.K31TPGeometry())[3].attention == "dsa"
    assert len({c.cell_id for c in cells}) == len(cells)
    for c in cells:
        p = mm.make_placement(c.placement, world, local, layout=c.layout)
        mm.validate_layout(c.layout, c.fixture, world, local, p, tp_transport=c.tp_transport)


def test_native_indexer_scores_mask_outside_causal_ranges():
    torch.manual_seed(0)
    t, ih, idim, q_rank, hidden = 7, 2, 8, 6, 5
    bf = torch.bfloat16
    iargs = (
        torch.randn(t, q_rank).to(bf),
        torch.randn(t, hidden).to(bf),
        torch.randn(ih * idim, q_rank).to(bf),
        torch.randn(idim, hidden).to(bf),
        torch.ones(idim).to(bf),
        torch.zeros(idim).to(bf),
        torch.randn(ih, hidden).to(bf),
    )
    cu = (0, 4, 7)
    scores = mm._indexer_scores_native(iargs, cu, ih, idim)
    for row in range(t):
        start = 0 if row < 4 else 4
        for col in range(t):
            inside = start <= col <= row
            assert torch.isfinite(scores[row, col]).item() == inside, (row, col)


def test_layout_agreement_digest_changes():
    p = mm.make_placement("contiguous", 8, 8)
    a = mm.layout_agreement_digest(mm.K31Layout(tp=2), p, mm.FIXTURE_4L)
    assert a == mm.layout_agreement_digest(mm.K31Layout(tp=2), p, mm.FIXTURE_4L)
    assert a != mm.layout_agreement_digest(mm.K31Layout(tp=4), p, mm.FIXTURE_4L)
    assert a != mm.layout_agreement_digest(mm.K31Layout(tp=2), p, mm.FIXTURE_13L)


def test_stage_map_policy():
    assert mm.resolve_stage_map(mm.K31Layout(pp=2), 13).policy == "block_aligned"
    assert mm.resolve_stage_map(mm.K31Layout(pp=2), 4).policy == "even_layers"
    assert [(s.lo, s.hi) for s in mm.resolve_stage_map(mm.K31Layout(pp=4), 4).stages] == [
        (0, 1), (1, 2), (2, 3), (3, 4)
    ]  # fmt: skip


def test_977_even_split_differs_from_block_aligned():
    rows = [mm.stage_map_vs_977(pp) for pp in (2, 4, 8)]
    assert all(r["equal"] is False for r in rows)
    assert rows[0]["block_aligned"][0] == (0, 48) and rows[0]["even_977"][0] == (0, 47)


# ---------------------------------------------------------------------------
# CP zigzag and relay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cp", [1, 2, 4, 8])
def test_cp_token_ids_partition(cp):
    cu = [0, 2560, 3072]
    ids = [mm.cp_rank_token_ids(cu, cp, r) for r in range(cp)]
    assert sorted(i for x in ids for i in x) == list(range(3072))
    for r in range(cp):
        assert all(mm.token_owner(cu, cp, t) == r for t in ids[r])


@pytest.mark.parametrize("cp", [1, 2, 4, 8])
def test_cp_map_matches_976_reference(cp):
    from rl_engine.distributed.k31_cp_dsa import cp_zigzag_index_map_ref

    cu = [0, 96, 128]
    for r in range(cp):
        ref = cp_zigzag_index_map_ref(torch.tensor(cu), cp, r).global_token_ids.tolist()
        assert ref == mm.cp_rank_token_ids(cu, cp, r)


@pytest.mark.parametrize("cp", [2, 4, 8])
def test_relay_schedule_visits_chunks_in_order(cp):
    sched = mm.relay_schedule(cp)
    assert [c for c, _, _ in sched] == list(range(2 * cp))
    owners = [o for _, o, _ in sched]
    assert owners == list(range(cp)) + list(range(cp - 1, -1, -1))
    p2p = [(prev, o) for _, o, prev in sched if prev is not None and prev != o]
    assert len(p2p) == 2 * cp - 2


def test_chunk_rows_cover_local_rows():
    cu = [0, 96, 128]
    for cp in (2, 4):
        for r in range(cp):
            st = mm.CPState(cp, r, None, tuple(range(cp)), cu,
                            torch.tensor(mm.cp_rank_token_ids(cu, cp, r)),
                            [mm.cp_rank_token_ids(cu, cp, x) for x in range(cp)])  # fmt: skip
            got = []
            for chunk in (r, 2 * cp - 1 - r):
                rows, ccu = mm._chunk_rows(st, chunk)
                ids = st.local_ids[rows].tolist()
                assert ids == sorted(ids)
                assert ccu[-1] == len(rows)
                got += rows
            assert sorted(got) == list(range(st.n_local))


# ---------------------------------------------------------------------------
# Drift localization
# ---------------------------------------------------------------------------


def _records(n_rows=16):
    rec = [
        tpm.BoundaryRecord(-1, "input_hidden", "replicated", torch.arange(n_rows)),
        tpm.BoundaryRecord(
            2, "layers.2.self_attn.o_proj.weight_t", "sharded", torch.arange(8 * 4).view(8, 4)
        ),  # fmt: skip
        tpm.BoundaryRecord(3, "layer_out", "replicated", torch.arange(n_rows)),
    ]
    return rec


def test_first_drift_names_owner_rank_and_node():
    layout = mm.K31Layout(tp=4, pp=2)
    placement = mm.make_placement("node_reversed", 16, 8, layout=layout)
    stage_map = mm.resolve_stage_map(layout, 4)
    ref = _records()
    bad = _records()
    bad[1] = tpm.BoundaryRecord(bad[1].layer, bad[1].op, "sharded", bad[1].fingerprints.clone())
    bad[1].fingerprints[7, 0] += 1  # canonical chunk 7 -> TP rank 3 at TP4
    drift = mm.first_drift(ref, bad, layout=layout, world=16, local_world=8,
                           placement=placement, stage_map=stage_map, cu=[0, 12, 16])  # fmt: skip
    assert drift["owner"]["tp"] == 3 and drift["owner"]["pp"] == 1
    logical = mm.logical_rank(layout, 16, tp=3, cp=0, dp=0, pp=1)
    assert drift["owner"]["logical_rank"] == logical
    assert drift["owner"]["physical_rank"] == placement.logical_to_physical[logical]
    assert drift["owner"]["node"] == placement.logical_to_physical[logical] // 8
    assert drift["owner"]["row_is_token"] is False


def test_first_drift_token_row_owner_under_cp():
    layout = mm.K31Layout(cp=4)
    placement = mm.make_placement("contiguous", 8, 8, layout=layout)
    stage_map = mm.resolve_stage_map(layout, 4)
    cu = [0, 96, 128]
    ref = [tpm.BoundaryRecord(3, "layer_out", "replicated", torch.arange(128))]
    bad = [tpm.BoundaryRecord(3, "layer_out", "replicated", torch.arange(128))]
    bad[0].fingerprints[100] = -1
    drift = mm.first_drift(ref, bad, layout=layout, world=8, local_world=8,
                           placement=placement, stage_map=stage_map, cu=cu)  # fmt: skip
    assert drift["first_row"] == 100
    assert drift["owner"]["cp"] == mm.token_owner(cu, 4, 100)


def test_manifest_lists_pending():
    man = mm.manifest()
    assert "sp_x_routed_ep" in man["pending"] and man["supported"]["sp"] == [1, 2, 4, 8]
    assert man["comm_orders"]["ep_combine"] == "ep_slot_asc_fp32_home_rank"


# ---------------------------------------------------------------------------
# GPU (single device)
# ---------------------------------------------------------------------------


def _single_mesh(fixture: str) -> mm.RankMesh:
    layout = mm.K31Layout()
    placement = mm.make_placement("contiguous", 1, 1, layout=layout)
    tp = mm.LayoutTPContext(tp_size=1, tp_rank=0, group=None, case=tpm.TPCase())
    return mm.RankMesh(
        layout=layout, world=1, local_world=1, physical=0, placement=placement,
        coords=mm.logical_coords(layout, 1, 0), tp=tp, cp_group=None, cp_ranks=(0,),
        ep_group=None, ep_ranks=(0,),
        stage_map=mm.resolve_stage_map(layout, mm.fixture_spec(fixture)["num_layers"]),
    )  # fmt: skip


@gpu
def test_item37_chain_reproduces_item31_tp1():
    torch.cuda.set_device(0)
    got = mm.run_layout_chain("reduced_4layer", _single_mesh("reduced_4layer"))
    ctx = tpm.TPContext(tp_size=1, tp_rank=0, group=None, case=tpm.STRICT_CASE)
    ref = tpm.run_tp_chain("reduced_4layer", ctx)
    assert torch.equal(got.selected_logp.view(torch.int32), ref.selected_logp.view(torch.int32))
    assert torch.equal(got.lse.view(torch.int32), ref.lse.view(torch.int32))


@gpu
def test_routed_chain_is_run_to_run_bitwise():
    torch.cuda.set_device(0)
    a = mm.run_layout_chain("reduced_4layer_moe", _single_mesh("reduced_4layer_moe"))
    b = mm.run_layout_chain("reduced_4layer_moe", _single_mesh("reduced_4layer_moe"))
    assert torch.equal(a.selected_logp.view(torch.int32), b.selected_logp.view(torch.int32))
    assert tpm.first_drift(a.records, b.records, 1) is None
    ops = {r.op for r in a.records}
    assert {"moe.routed_out", "moe.routed_latent_combine"} <= ops


@gpu
@pytest.mark.parametrize("cp", [2, 4])
def test_kda_relay_equals_unsharded_recurrence(cp):
    """The CP relay assumption: chunked KDA with the FP32 state handed on == one pass."""

    from rl_engine.contracts.operators.kda import KDAContract
    from rl_engine.ops.linear_attn.kda import kda_recurrent

    torch.manual_seed(0)
    dev = torch.device("cuda", 0)
    h, d = 4, 64
    cu = [0, 96, 128]
    t = cu[-1]
    q, k, v, g = (torch.randn(t, h, d, device=dev).to(torch.bfloat16) for _ in range(4))
    beta = torch.randn(t, h, device=dev).to(torch.bfloat16)
    a_log = torch.randn(h, device=dev) * 0.5
    dt_bias = torch.randn(h * d, device=dev) * 0.5
    contract = KDAContract(num_heads=h, num_v_heads=h, head_k_dim=d, head_v_dim=d,
                           gate_mode="lower_bound_sigmoid", lower_bound=-5.0)  # fmt: skip
    cu_dev = torch.tensor(cu, dtype=torch.int32, device=dev)
    full = kda_recurrent(q, k, v, g, beta, a_log, dt_bias, cu_dev, contract=contract)
    out = torch.empty_like(full)
    state = None
    for chunk in range(2 * cp):
        rows: list[int] = []
        ccu = [0]
        for s, e in zip(cu, cu[1:]):
            w = (e - s) // (2 * cp)
            rows += list(range(s + chunk * w, s + (chunk + 1) * w))
            ccu.append(ccu[-1] + w)
        idx = torch.tensor(rows, device=dev)
        o, state = kda_recurrent(
            *(x.index_select(0, idx).contiguous() for x in (q, k, v, g, beta)),
            a_log, dt_bias, torch.tensor(ccu, dtype=torch.int32, device=dev),
            contract=contract, initial_state=state, output_final_state=True,
        )  # fmt: skip
        out.index_copy_(0, idx, o)
    assert torch.equal(out.view(torch.int16), full.view(torch.int16))


@gpu
def test_item35_tp1_chain_matches_item37_reference_bits():
    """The SP cells' two references agree: item 35's TP1 chain = item 37's TP1 chain."""

    torch.cuda.set_device(0)
    a = mm.run_layout_chain("reduced_4layer", _single_mesh("reduced_4layer"))
    b = mm.run_sp_layout_chain("reduced_4layer", _single_mesh("reduced_4layer"))
    assert torch.equal(a.selected_logp.view(torch.int32), b.selected_logp.view(torch.int32))
    assert torch.equal(a.lse.view(torch.int32), b.lse.view(torch.int32))
