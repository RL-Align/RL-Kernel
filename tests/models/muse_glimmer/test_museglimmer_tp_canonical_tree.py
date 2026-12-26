# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer canonical TP tree (RFC #501, WS2 ``tp_canonical_tree``).

These tests run on CPU, where the [G] linear is ``DetGemmTreeReferenceOp``. Cross-TP equality
uses one thread per TP rank and the production balanced-tree reduction (see
``tools/validation/models/museglimmer_tp_canonical_tree.py``); the 8-GPU run of the same script
with the [G] CUDA kernel is the hardware evidence.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path

import pytest
import torch

from rl_engine.models.muse_glimmer import tp_canonical_tree as tct
from rl_engine.models.muse_glimmer import workload as w
from rl_engine.reference.gemm import det_gemm as det_gemm_reference

REPO = Path(__file__).resolve().parents[3]
TOOL = REPO / "tools/validation/models/museglimmer_tp_canonical_tree.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("museglimmer_tp_canonical_tree_tool", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _canonical_env(monkeypatch):
    monkeypatch.delenv(tct.CANONICAL_TP_ENV, raising=False)


class _FakeCollective:
    def __init__(self, backend_id: str, world_size: int = 2, rank: int = 0) -> None:
        self.backend_id, self.world_size, self.rank = backend_id, world_size, rank

    def all_reduce(self, value):  # pragma: no cover - must never be reached
        raise AssertionError("a rejected collective was used")


# --- frozen layout --------------------------------------------------------------------------


def test_official_shards_match_fingerprint():
    shards = w.OFFICIAL_PARALLEL_LAYOUT["row_parallel_shards"]
    assert tct.muse_projection("self_attn.o_proj").canonical_width == shards["o_proj"] == 512
    assert tct.muse_projection("mlp.down_proj").canonical_width == shards["down_proj"] == 2496
    assert tct.muse_projection("self_attn.q_proj").canonical_width == 512
    assert tct.muse_projection("mlp.up_proj").canonical_width == 2496
    # 512 = 4 heads of 128 per canonical shard.
    assert 512 // int(w.OFFICIAL_FINGERPRINT["head_dim"]) == 4


def test_official_shards_are_whole_gemm_leaves():
    assert tct.GEMM_TREE_LEAF == det_gemm_reference._K_TREE_LEAF
    # o_proj / q / attention gate: 16 leaves per canonical shard; down / MLP gate / up: 78.
    assert tct.muse_projection("self_attn.o_proj").canonical_width // tct.GEMM_TREE_LEAF == 16
    assert tct.muse_projection("mlp.down_proj").canonical_width // tct.GEMM_TREE_LEAF == 78
    for spec in tct.MUSE_PROJECTIONS.values():
        spec.validate()


def test_cpu_uses_reference_tree_linear():
    assert tct.default_tree_linear("cpu") is tct.reference_tree_linear


def test_owned_leaves_are_contiguous_subtrees():
    assert tct.owned_leaves(0, 1) == list(range(8))
    assert tct.owned_leaves(1, 2) == [4, 5, 6, 7]
    assert tct.owned_leaves(2, 4) == [4, 5]
    assert tct.owned_leaves(7, 8) == [7]


# --- fail closed ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["self_attn.qkv_proj", "mlp.gate_up_proj", "linear_qkv", "linear_fc1", "qkvg_proj"]
)
def test_fused_projection_fails_closed(name):
    with pytest.raises(tct.CanonicalTreeError, match="fused projection"):
        tct.muse_projection(name)


def test_unknown_projection_fails_closed():
    with pytest.raises(tct.CanonicalTreeError, match="not on the Muse Glimmer canonical TP tree"):
        tct.muse_projection("self_attn.k_proj")


@pytest.mark.parametrize("value", ["4", "16", "1"])
def test_canonical_tp_env_other_than_8_fails_closed(monkeypatch, value):
    monkeypatch.setenv(tct.CANONICAL_TP_ENV, value)
    with pytest.raises(tct.CanonicalTreeError, match="freezes canonical TP = 8"):
        tct.leaves_per_rank(2)


def test_canonical_tp_env_8_is_accepted(monkeypatch):
    monkeypatch.setenv(tct.CANONICAL_TP_ENV, "8")
    assert tct.leaves_per_rank(4) == 2


@pytest.mark.parametrize("tp", [3, 6, 16])
def test_unsupported_physical_tp_fails_closed(tp):
    with pytest.raises(tct.CanonicalTreeError, match="physical TP"):
        tct.leaves_per_rank(tp)


@pytest.mark.parametrize("g_shape", [(2, 1024), (4, 2048)])
def test_column_weight_grad_with_wrong_gradient_shape_fails_closed(g_shape):
    # Both shapes reshape cleanly to [-1, 2048], so only the explicit check can catch them.
    spec = tct.muse_projection("self_attn.q_proj")
    x = torch.zeros(2, spec.in_features, dtype=torch.bfloat16)
    w = torch.zeros(spec.out_features // 2, spec.in_features, dtype=torch.bfloat16)
    g = torch.zeros(*g_shape, dtype=torch.bfloat16)
    with pytest.raises(tct.CanonicalTreeError, match="TP2-local output"):
        tct.column_parallel_weight_grads([g], x, [w], [spec], tp=2)


@pytest.mark.parametrize(
    ("shard", "shape"),
    [("shard_activation", (2, 4096 + 512)), ("shard_weight", (6656, 4096 + 512))],
)
def test_sharding_a_tensor_of_the_wrong_width_fails_closed(shard, shape):
    spec = tct.muse_projection("self_attn.o_proj")
    value = torch.zeros(*shape, dtype=torch.bfloat16)
    with pytest.raises(tct.CanonicalTreeError, match="full"):
        getattr(tct, shard)(value, spec, 0, 2)


def test_merge_provenance_keeps_every_rank(tool):
    base = {"collective_backend": "x", "physical_tp": 2}
    per_rank = [{"TP2": dict(base, tp_rank=r, owned_canonical_leaves=[4 * r])} for r in (1, 0)]
    merged = tool.merge_provenance(per_rank)
    assert merged["TP2"]["ranks"] == {"0": [0], "1": [4]}
    assert merged["TP2"]["collective_backend"] == "x"
    with pytest.raises(SystemExit, match="disagree"):
        tool.merge_provenance(
            per_rank + [{"TP2": dict(base, physical_tp=4, tp_rank=0, owned_canonical_leaves=[0])}]
        )


@pytest.mark.parametrize("shard", ["shard_activation", "shard_weight"])
@pytest.mark.parametrize(("rank", "tp", "match"), [(0, 3, "physical TP"), (2, 2, "outside")])
def test_sharding_helpers_fail_closed(shard, rank, tp, match):
    spec = tct.muse_projection("self_attn.o_proj")
    value = torch.zeros(6656, 4096, dtype=torch.bfloat16)
    with pytest.raises(tct.CanonicalTreeError, match=match):
        getattr(tct, shard)(value, spec, rank, tp)


@pytest.mark.parametrize("backend", ["nccl", "rccl", None])
def test_native_reducing_collective_fails_closed(backend):
    spec = tct.muse_projection("self_attn.o_proj")
    x = torch.zeros(2, 2048, dtype=torch.bfloat16)
    weight = torch.zeros(6656, 2048, dtype=torch.bfloat16)
    with pytest.raises(tct.CanonicalTreeError, match="not a fixed-tree collective"):
        tct.row_parallel_forward(x, weight, spec, collective=_FakeCollective(backend))


def test_non_bf16_tree_linear_fails_closed():
    spec = tct.ProjectionSpec("p", tct.ROW_PARALLEL, 8 * 32, 4)

    def fp32_linear(a, b):
        return a.float() @ b.float().t()

    x = torch.ones(2, spec.in_features, dtype=torch.bfloat16)
    weight = torch.ones(4, spec.in_features, dtype=torch.bfloat16)
    with pytest.raises(tct.CanonicalTreeError, match="tree linear"):
        tct.row_parallel_forward(x, weight, spec, linear=fp32_linear)


def test_non_bf16_input_fails_closed():
    spec = tct.ProjectionSpec("p", tct.ROW_PARALLEL, 8 * 32, 4)
    x = torch.ones(2, spec.in_features)
    with pytest.raises(tct.CanonicalTreeError, match="must be torch.bfloat16"):
        tct.row_parallel_forward(x, torch.ones(4, spec.in_features), spec)


def test_shard_shape_mismatch_fails_closed():
    spec = tct.muse_projection("mlp.down_proj")
    x = torch.zeros(2, 19968 // 2, dtype=torch.bfloat16)  # a TP2 shard used as TP1
    weight = torch.zeros(6656, 19968 // 2, dtype=torch.bfloat16)
    with pytest.raises(tct.CanonicalTreeError, match="input shard width"):
        tct.row_parallel_forward(x, weight, spec)


def test_reduced_dimension_must_split_into_8_leaves():
    with pytest.raises(tct.CanonicalTreeError, match="canonical shards"):
        tct.ProjectionSpec("p", tct.ROW_PARALLEL, 12, 4).validate()


def test_canonical_shard_must_be_whole_gemm_leaves():
    with pytest.raises(tct.CanonicalTreeError, match="32-term"):
        tct.ProjectionSpec("p", tct.ROW_PARALLEL, 8 * 48, 4).validate()


def test_rank_tree_rounds_every_node_to_bf16():
    from rl_engine.distributed.transports.rccl import TorchDistributedDeterministicCollective

    values = torch.tensor([256.0, 1.0, 1.0, -256.0], dtype=torch.bfloat16)
    # BF16: (256 + 1) -> 256 and (1 - 256) -> -255, so the balanced tree gives 1;
    # a left fold gives ((256 + 1) + 1) - 256 = 0.
    tree = TorchDistributedDeterministicCollective._balanced_tree_sum(values.clone()[:, None])
    assert tree.item() == 1.0
    assert (((values[0] + values[1]) + values[2]) + values[3]).item() == 0.0


# --- numerics -------------------------------------------------------------------------------


def _tiny(tool):
    return tool.Inputs(tool.TINY, 12, torch.device("cpu"), seed=7)


def test_tp1_matches_fp64_and_repeats(tool):
    inp = _tiny(tool)
    reference = tool.tp1_reference(inp)
    failed = [c for c in tool.tp1_checks(inp, reference) if not c["pass"]]
    assert not failed, failed


def test_gold_checks_each_column_lane_and_label_the_lane_sum(tool):
    inp = _tiny(tool)
    checks = tool.gold_checks(inp, tool.tp1_reference(inp), tokens=4)
    assert all(c["pass"] for c in checks), [c for c in checks if not c["pass"]]
    labels = {c["check"] for c in checks}
    for names in tct.MUSE_COLUMN_GROUPS.values():
        for n in names:
            assert f"TP1 {n} grad_input vs gold" in labels
    group_labels = [label for label in labels if "group grad_input" in label]
    assert group_labels and all(tool.LANE_SUM in label for label in group_labels)


def _bf16_balanced(values):
    while len(values) > 1:
        values = [values[i] + values[i + 1] for i in range(0, len(values), 2)]
    return values[0]


@pytest.mark.parametrize("name", ["self_attn.o_proj", "mlp.down_proj"])
def test_tp_shards_are_subtrees_of_the_single_gpu_tree(tool, name):
    """[G] per rank shard, then a BF16 balanced rank tree, is single-GPU [G] at every TP."""

    inp = _tiny(tool)
    spec = inp.specs[name]
    x, weight = inp.inputs[name], inp.weights[name]
    single_gpu = tct.reference_tree_linear(x, weight)
    assert torch.equal(tct.row_parallel_forward(x, weight, spec), single_gpu)
    for tp in (2, 4, 8):
        roots = [
            tct.reference_tree_linear(
                tct.shard_activation(x, spec, r, tp), tct.shard_weight(weight, spec, r, tp)
            )
            for r in range(tp)
        ]
        assert torch.equal(_bf16_balanced(roots), single_gpu), tp


def test_fp32_partial_contract_differs_from_single_gpu_tree(tool):
    """Negative control: FP32 canonical partials rounded once do not reproduce [G]."""

    inp = _tiny(tool)
    spec = inp.specs["mlp.down_proj"]
    x, weight = inp.inputs["mlp.down_proj"], inp.weights["mlp.down_proj"]
    width = spec.canonical_width
    partials = [
        x[:, i * width : (i + 1) * width].float()
        @ weight[:, i * width : (i + 1) * width].float().t()
        for i in range(8)
    ]
    fp32_once = _bf16_balanced(partials).to(torch.bfloat16)
    assert not torch.equal(fp32_once, tct.reference_tree_linear(x, weight))


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_cross_tp_equals_tp1(tool, tp):
    inp = _tiny(tool)
    reference = tool.tp1_reference(inp)
    tct_allowed = tct.FIXED_TREE_COLLECTIVES
    tct.FIXED_TREE_COLLECTIVES = tct_allowed | {tool.SIMULATED_BACKEND_ID}
    try:
        shared = {"world": tp, "barrier": threading.Barrier(tp), "slots": {}}
        results = {}

        def worker(rank):
            try:
                collective = tool.ThreadedBalancedTreeCollective(shared, rank)
                results[rank] = tool.check_tp(inp, tp, rank, collective, reference)
            except BaseException as exc:
                shared["barrier"].abort()
                results[rank] = exc

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        tct.FIXED_TREE_COLLECTIVES = tct_allowed
    for rank in range(tp):
        assert not isinstance(results[rank], BaseException), results[rank]
        failed = [c for c in results[rank] if not c["pass"]]
        assert not failed, (rank, failed)
        # 2 row projections x 3 tensors + 4 column outputs + 2 group input grads + 4 weight grads
        assert len(results[rank]) == 16


def test_column_lanes_sum_in_fp32_and_round_once():
    """Lanes add left to right in FP32 with one rounding, not a BF16 rounding per add."""

    specs = [tct.ProjectionSpec(f"lane{i}", tct.COLUMN_PARALLEL, 16, 8 * 32) for i in range(3)]
    lane_values = iter([256.0, 1.0, 1.0])

    def constant_linear(a, w):
        return torch.full((a.size(0), w.size(0)), next(lane_values), dtype=torch.bfloat16)

    grads = [torch.zeros(2, 8 * 32, dtype=torch.bfloat16) for _ in specs]
    weights = [torch.zeros(8 * 32, 16, dtype=torch.bfloat16) for _ in specs]
    total = tct.column_parallel_input_grad(grads, weights, specs, linear=constant_linear)
    # FP32: 256 + 1 + 1 = 258, exact in BF16. A BF16 add per step gives 256 + 1 -> 256 twice.
    assert torch.all(total == 258.0)


def test_left_fold_collective_is_detected(tool, monkeypatch):
    """Negative control: a native-style left fold over ranks must not match TP1."""

    class LeftFold(tool.ThreadedBalancedTreeCollective):
        def all_reduce(self, input):
            barrier, slots = self.shared["barrier"], self.shared["slots"]
            slots[self.rank] = input.detach().clone()
            barrier.wait()
            total = slots[0].clone()
            for r in range(1, self.world_size):
                total = total + slots[r]
            barrier.wait()
            return total

    monkeypatch.setattr(
        tct, "FIXED_TREE_COLLECTIVES", tct.FIXED_TREE_COLLECTIVES | {tool.SIMULATED_BACKEND_ID}
    )
    spec = tct.ProjectionSpec("p", tct.ROW_PARALLEL, 8 * 64, 256)
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(32, spec.in_features, generator=gen).to(torch.bfloat16)
    weight = torch.randn(spec.out_features, spec.in_features, generator=gen).to(torch.bfloat16)
    tp1 = tct.row_parallel_forward(x, weight, spec)
    shared = {"world": 8, "barrier": threading.Barrier(8), "slots": {}}
    outs = {}

    def worker(rank):
        outs[rank] = tct.row_parallel_forward(
            tct.shard_activation(x, spec, rank, 8),
            tct.shard_weight(weight, spec, rank, 8),
            spec,
            collective=LeftFold(shared, rank),
        )

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not torch.equal(outs[0], tp1)


# --- bounded collective staging -------------------------------------------------------------


def _bounded_collective(tool, capacity):
    """The simulated fixed-tree collective with the production ``max_size_bytes`` check."""

    class Bounded(tool.ThreadedBalancedTreeCollective):
        max_size_bytes = capacity

        def __init__(self, shared, rank):
            super().__init__(shared, rank)
            self.calls = []

        def all_reduce(self, input):
            nbytes = input.numel() * input.element_size()
            if nbytes > self.max_size_bytes:
                # Same check as TorchDistributedDeterministicCollective / DeterministicCollective.
                raise ValueError(
                    f"input requires {nbytes} bytes but max_size_bytes={self.max_size_bytes}"
                )
            self.calls.append(tuple(input.shape))
            return super().all_reduce(input)

    return Bounded


def _run_ranks(tp, fn):
    shared = {"world": tp, "barrier": threading.Barrier(tp), "slots": {}}
    results = {}

    def worker(rank):
        try:
            results[rank] = fn(rank, shared)
        except BaseException as exc:
            shared["barrier"].abort()
            results[rank] = exc

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for rank in range(tp):
        if isinstance(results[rank], BaseException):
            raise results[rank]
    return [results[rank] for rank in range(tp)]


def _single_call_input_grad(grads, weights, collective, linear):
    """The pre-slicing column dX: all lanes stacked into ONE all_reduce, FP32 lane sum."""

    roots = [linear(g, w.t()) for g, w in zip(grads, weights, strict=True)]
    reduced = collective.all_reduce(torch.stack(roots))
    total = reduced[0].float()
    for lane in range(1, reduced.size(0)):
        total = total + reduced[lane].float()
    return total.to(torch.bfloat16)


@pytest.mark.parametrize("tp", [2, 8])
def test_token_slices_match_the_single_call_bytewise(tool, monkeypatch, tp):
    """A staging buffer of 3 two-lane rows forces slices; bytes equal one call and TP1."""

    monkeypatch.setattr(
        tct, "FIXED_TREE_COLLECTIVES", tct.FIXED_TREE_COLLECTIVES | {tool.SIMULATED_BACKEND_ID}
    )
    tokens, hidden = 10, 64
    specs = [tct.ProjectionSpec(f"lane{i}", tct.COLUMN_PARALLEL, hidden, 8 * 32) for i in (0, 1)]
    row = tct.ProjectionSpec("row", tct.ROW_PARALLEL, 8 * 32, hidden)
    gen = torch.Generator().manual_seed(11)

    def randn(*shape):
        return torch.randn(*shape, generator=gen).to(torch.bfloat16)

    grads = [randn(tokens, s.out_features) for s in specs]
    weights = [randn(s.out_features, hidden) for s in specs]
    x, w_row = randn(tokens, row.in_features), randn(hidden, row.in_features)
    tp1_dx = tct.column_parallel_input_grad(grads, weights, specs)
    tp1_y = tct.row_parallel_forward(x, w_row, row)
    bounded = _bounded_collective(tool, 3 * 2 * hidden * 2)
    linear = tct.reference_tree_linear

    def rank_fn(rank, shared):
        g = [tct.shard_activation(t, s, rank, tp) for t, s in zip(grads, specs, strict=True)]
        ws = [tct.shard_weight(t, s, rank, tp) for t, s in zip(weights, specs, strict=True)]
        sliced = bounded(shared, rank)
        dx = tct.column_parallel_input_grad(g, ws, specs, collective=sliced)
        y = tct.row_parallel_forward(
            tct.shard_activation(x, row, rank, tp),
            tct.shard_weight(w_row, row, rank, tp),
            row,
            collective=sliced,
        )
        single = _single_call_input_grad(
            g, ws, tool.ThreadedBalancedTreeCollective(shared, rank), linear
        )
        with pytest.raises(ValueError, match="max_size_bytes"):
            _single_call_input_grad(g, ws, sliced, linear)
        return dx, y, single, sliced.calls

    for dx, y, single, calls in _run_ranks(tp, rank_fn):
        assert torch.equal(dx, single)
        assert torch.equal(dx, tp1_dx)
        assert torch.equal(y, tp1_y)
        # Column dX: 3 + 3 + 3 + 1 token rows of two lanes; row output: 6 + 4 token rows.
        assert calls == [(2, 3, hidden)] * 3 + [(2, 1, hidden), (6, hidden), (4, hidden)]


def _exact_leaf_tree_linear(a, w):
    """[G] for small-integer inputs: FP32 32-term leaves are exact in any order, so a matmul
    per leaf gives the gold leaf; leaves and merges round to BF16 on the leaf-space mid-split."""

    leaf = tct.GEMM_TREE_LEAF
    leaves = [
        (a[:, k : k + leaf].float() @ w[:, k : k + leaf].float().t()).to(torch.bfloat16)
        for k in range(0, a.size(1), leaf)
    ]

    def merge(lo, hi):
        if hi - lo == 1:
            return leaves[lo]
        mid = lo + (hi - lo) // 2
        return merge(lo, mid) + merge(mid, hi)

    return merge(0, len(leaves))


def test_column_group_above_default_staging_matches_tp1(tool, monkeypatch):
    """Muse width at the first token count whose stacked two-lane dX exceeds 64 MiB."""

    from rl_engine.distributed.transports.rccl import _DEFAULT_MAX_SIZE_BYTES

    monkeypatch.setattr(
        tct, "FIXED_TREE_COLLECTIVES", tct.FIXED_TREE_COLLECTIVES | {tool.SIMULATED_BACKEND_ID}
    )
    hidden = int(w.OFFICIAL_FINGERPRINT["hidden_size"])
    two_lane_row = 2 * hidden * 2
    tokens = _DEFAULT_MAX_SIZE_BYTES // two_lane_row + 1
    assert tokens == 2521 and tokens * two_lane_row > _DEFAULT_MAX_SIZE_BYTES
    specs = [tct.ProjectionSpec(f"lane{i}", tct.COLUMN_PARALLEL, hidden, 8 * 32) for i in (0, 1)]
    gen = torch.Generator().manual_seed(5)

    def randint(*shape):
        return torch.randint(-8, 9, shape, generator=gen).to(torch.bfloat16)

    grads = [randint(tokens, s.out_features) for s in specs]
    weights = [randint(s.out_features, hidden) for s in specs]
    linear = _exact_leaf_tree_linear
    # Pin the fast linear to the [G] gold on these inputs; leaves and merges do round.
    head = grads[0][:4], weights[0].t()
    assert torch.equal(linear(*head), tct.reference_tree_linear(*head))
    tp1 = tct.column_parallel_input_grad(grads, weights, specs, linear=linear)
    bounded = _bounded_collective(tool, _DEFAULT_MAX_SIZE_BYTES)

    def rank_fn(rank, shared):
        g = [tct.shard_activation(t, s, rank, 2) for t, s in zip(grads, specs, strict=True)]
        ws = [tct.shard_weight(t, s, rank, 2) for t, s in zip(weights, specs, strict=True)]
        collective = bounded(shared, rank)
        with pytest.raises(ValueError, match="max_size_bytes"):
            _single_call_input_grad(g, ws, collective, linear)
        dx = tct.column_parallel_input_grad(g, ws, specs, collective=collective, linear=linear)
        return dx, collective.calls

    for dx, calls in _run_ranks(2, rank_fn):
        assert torch.equal(dx, tp1)
        assert calls == [(2, tokens - 1, hidden), (2, 1, hidden)]


def test_staging_below_one_token_row_fails_closed():
    spec = tct.ProjectionSpec("p", tct.ROW_PARALLEL, 8 * 32, 64)
    collective = _FakeCollective("torch_distributed_balanced_tree")
    collective.max_size_bytes = 64 * 2 - 1
    x = torch.zeros(3, spec.in_features // 2, dtype=torch.bfloat16)
    weight = torch.zeros(spec.out_features, spec.in_features // 2, dtype=torch.bfloat16)
    with pytest.raises(tct.CanonicalTreeError, match="one token row"):
        tct.row_parallel_forward(x, weight, spec, collective=collective)


def test_validation_tool_threads_end_to_end(tool, tmp_path):
    allowed = tct.FIXED_TREE_COLLECTIVES
    report = tmp_path / "report.json"
    code = tool.main(
        [
            "--device",
            "cpu",
            "--launcher",
            "threads",
            "--shapes",
            "tiny",
            "--tokens",
            "8",
            "--tp",
            "2",
            "4",
            "8",
            "--report",
            str(report),
        ]
    )
    assert code == 0
    assert report.exists()
    # The simulated collective is admitted only for the run.
    assert tct.FIXED_TREE_COLLECTIVES == allowed
    assert tool.SIMULATED_BACKEND_ID not in tct.FIXED_TREE_COLLECTIVES
    data = json.loads(report.read_text())
    assert data["process_group_backend"] == "threads"
    assert data["collective_backend"] == [tool.SIMULATED_BACKEND_ID]
    assert "transport" not in data
    for tp in (2, 4, 8):
        ranks = data["provenance"][f"TP{tp}"]["ranks"]
        per_rank = 8 // tp
        assert ranks == {str(r): list(range(r * per_rank, (r + 1) * per_rank)) for r in range(tp)}


def test_provenance_records_topology(tool):
    shared = {"world": 4, "barrier": threading.Barrier(4), "slots": {}}
    allowed = tct.FIXED_TREE_COLLECTIVES
    tct.FIXED_TREE_COLLECTIVES = allowed | {tool.SIMULATED_BACKEND_ID}
    try:
        prov = tct.tp_canonical_provenance(tool.ThreadedBalancedTreeCollective(shared, 3))
    finally:
        tct.FIXED_TREE_COLLECTIVES = allowed
    assert prov["physical_tp"] == 4
    assert prov["canonical_tp"] == 8
    assert prov["owned_canonical_leaves"] == [6, 7]
    assert prov["contract"] == "fixed_leaf_tree_subtrees"
    assert prov["node_dtype"] == "bfloat16"
    assert prov["rounding"] == "every_leaf_and_merge"
    assert prov["tree_linear"] == "det_gemm_tree_reference"
    assert prov["column_lane_sum"] == "declared_order_fp32_round_once"
    assert prov["canonical_shards"]["mlp.down_proj"] == ["row", 2496]
    assert prov["collective_backend"] == tool.SIMULATED_BACKEND_ID
