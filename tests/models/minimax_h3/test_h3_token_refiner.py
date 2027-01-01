# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #420 ``token_refiner_block``: the two text-refiner blocks and their final norm.

CPU tests pin the graph to the architecture fingerprint. CUDA tests replay both refiner
blocks of the pinned checkpoint (shard 14) node by node and check:

* every node is bitwise repeatable and batch-row invariant;
* nodes that promise it equal diffusers on diffusers' inputs;
* every node, the block output and the whole refiner stack are about as close to the FP32
  golden as diffusers itself; gradients reaching the input and every parameter likewise;
* the operator trace of a replay equals the declared bindings and covers the fingerprint's
  refiner paths.
"""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from rl_engine.models.minimax_h3 import fingerprint as fp
from rl_engine.models.minimax_h3 import operator_trace as ot
from rl_engine.validation.models import h3_block as hb
from rl_engine.validation.models import h3_refiner as hr
from rl_engine.validation.models.h3_weights import load_h3_tensors

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="needs an SM80+ CUDA device",
)
FORWARD_FACTOR, FORWARD_FLOOR = 1.25, 1e-3
BACKWARD_FACTOR, BACKWARD_FLOOR = 1.5, 5e-3


def test_graph_equals_the_fingerprint_vocabulary():
    assert hr.graph_matches_fingerprint()
    assert hr.NODE_NAMES == tuple(name for name, _ in fp.REFINER_NODES)
    assert len(hr.NODES) == 14


def test_graph_is_well_formed_and_owners_are_declared():
    seen = {"hidden"}
    for node in hr.NODES:
        assert set(node.inputs) <= seen, node.name
        assert node.name not in seen, node.name
        assert node.binding.status in ("row", "interim", "reference")
        seen.add(node.name)
    assert hr.OUTPUT == "residual_mlp"
    own = {n.name for n in hr.NODES if n.binding.rfc_row == "token_refiner_block"}
    assert own == {"residual_attn", "residual_mlp"}  # the row owns only the plain adds
    rows_with_kernels = {n.binding.rfc_row for n in hr.NODES if n.binding.status == "row"}
    assert rows_with_kernels == {
        "h3_rmsnorm",
        "h3_qk_rmsnorm_d128",
        "h3_qkv_gemm",
        "token_refiner_block",
        "h3_full_attention",
        "h3_attention_o_gemm",
        "h3_ffn_gate_up_gemm",
        "h3_ffn_down_gemm",
    }


def test_refiner_has_no_adaln_and_no_rope_nodes():
    assert not any("adaln" in n.binding.rfc_row or "rope" in n.binding.rfc_row for n in hr.NODES)


@pytest.fixture(scope="module")
def refiner_weights():
    names = [f"{hr.PREFIX}.{b}.{leaf}" for b in (0, 1) for leaf in hr.PARAM_LEAVES]
    names.append(hr.FINAL_NORM)
    try:
        weights = load_h3_tensors(names, "cuda")
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    table = fp.expected_tensor_table(fp.transformer_config())
    for name, tensor in weights.items():
        dtype, shape = table[name]
        assert tuple(tensor.shape) == shape and dtype == "BF16", name
    return weights


@needs_gpu
@pytest.mark.parametrize("tokens", [1, 64, 257])
@pytest.mark.parametrize("block", [0, 1])
def test_nodes_accuracy_repeat_batch_and_isolated(refiner_weights, block, tokens):
    """The accuracy limit holds for the mean over seeds: BF16 rounding moves the ratio of the two
    errors between 0.6 and 1.7 from one input to the next."""

    ours, provider = Counter(), Counter()
    for seed in range(8):
        report = hr.run_refiner_case(refiner_weights, block=block, tokens=tokens, seed=seed)
        assert report["first_repeat_drift"] is None
        assert report["first_batch_drift"] is None
        for entry in report["nodes"]:
            if entry["provider_bitwise_isolated_promised"]:
                assert entry["isolated_vs_provider"]["bitwise_equal"], entry["node"]
        for entry in (*report["nodes"], {"node": "output", **report["output"]}):
            ours[entry["node"]] += entry["candidate_rel_err_vs_golden"] / 8
            provider[entry["node"]] += entry["provider_rel_err_vs_golden"] / 8
    for node, error in ours.items():
        assert error <= FORWARD_FACTOR * provider[node] + FORWARD_FLOOR, node


@needs_gpu
def test_report_names_rows_status_and_backend_per_node(refiner_weights):
    ops = hb.CandidateOps()
    report = hr.run_refiner_case(refiner_weights, block=0, tokens=16, ops=ops)
    assert [e["node"] for e in report["nodes"]] == list(hr.NODE_NAMES)
    by = {e["node"]: e for e in report["nodes"]}
    assert by["q_proj"]["status"] == "row" and by["q_proj"]["rfc_row"] == "h3_qkv_gemm"
    # what CandidateOps loaded, not hb.bindings (the function under test)
    assert by["attention"]["status"] == ("row" if ops.attention_h3 is not None else "interim")
    for name, row in hb.GEMM_ROWS.items():
        assert by[name]["status"] == ("row" if ops.gemm_op(row) is not None else "interim")
    assert by["residual_attn"]["rfc_row"] == "token_refiner_block"
    assert all(len(e["candidate_sha256"]) == 64 for e in report["nodes"])


@needs_gpu
def test_full_refiner_stack_against_golden_and_provider(refiner_weights):
    ops = hb.CandidateOps()
    gen = torch.Generator("cpu").manual_seed(11)
    hidden = torch.randn(1, 130, hr.HIDDEN, generator=gen).bfloat16().cuda()
    with torch.no_grad():
        cand = hr.run_refiner("candidate", refiner_weights, hidden, ops)
        again = hr.run_refiner("candidate", refiner_weights, hidden, ops)
        provider = hr.run_refiner("provider", refiner_weights, hidden)
        golden = hr.run_refiner("golden", refiner_weights, hidden)
    assert torch.equal(cand, again)
    assert cand.dtype == torch.bfloat16 and cand.shape == hidden.shape
    assert hb.rel_err(cand, golden) <= FORWARD_FACTOR * hb.rel_err(provider, golden) + FORWARD_FLOOR


@needs_gpu
def test_refiner_rows_do_not_depend_on_batch_neighbours(refiner_weights):
    ops = hb.CandidateOps()
    gen = torch.Generator("cpu").manual_seed(5)
    hidden = torch.randn(2, 65, hr.HIDDEN, generator=gen).bfloat16().cuda()
    with torch.no_grad():
        both = hr.run_refiner("candidate", refiner_weights, hidden, ops)
        first = hr.run_refiner("candidate", refiner_weights, hidden[:1].contiguous(), ops)
    assert torch.equal(both[:1], first)


@needs_gpu
def test_backward_against_fp32_golden(refiner_weights):
    ops = hb.CandidateOps()
    block = 0
    leaves = [f"{hr.PREFIX}.{block}.{leaf}" for leaf in hr.PARAM_LEAVES]
    gen = torch.Generator("cpu").manual_seed(2)
    hidden0 = torch.randn(1, 33, hr.HIDDEN, generator=gen).bfloat16().cuda()
    grad_out = torch.randn(1, 33, hr.HIDDEN, generator=gen).bfloat16().cuda()

    def grads(mode, dtype):
        weights = {
            n: refiner_weights[n].detach().to(dtype).clone().requires_grad_() for n in leaves
        }
        hidden = hidden0.detach().to(dtype).clone().requires_grad_()
        ctx = {"weights": weights, "prefix": f"{hr.PREFIX}.{block}", "hidden": hidden}
        # the GEMM rows' weight gradients need a canonical session (opened when they are bound)
        with hb.gemm_session(ops if mode == "candidate" else None):
            out = hr.run_graph(mode, ctx, ops)[hr.OUTPUT]
            out.backward(grad_out.to(out.dtype))
        return {"hidden": hidden.grad, **{n: weights[n].grad for n in leaves}}

    cand = grads("candidate", torch.bfloat16)
    again = grads("candidate", torch.bfloat16)
    provider = grads("provider", torch.bfloat16)
    golden = grads("golden", torch.float32)
    for name in cand:
        assert torch.equal(cand[name], again[name]), f"{name}: backward is not repeatable"
        c_err = hb.rel_err(cand[name], golden[name])
        p_err = hb.rel_err(provider[name], golden[name])
        assert c_err <= BACKWARD_FACTOR * p_err + BACKWARD_FLOOR, (name, c_err, p_err)


@needs_gpu
def test_operator_trace_covers_the_refiner_paths(refiner_weights):
    ops = hb.CandidateOps()
    gen = torch.Generator("cpu").manual_seed(1)
    hidden = torch.randn(1, 17, hr.HIDDEN, generator=gen).bfloat16().cuda()
    bound = hb.bindings(ops, hr.NODES)  # what this run binds, not the static NODES table
    trace = ot.OperatorTrace(metadata={"stage": "token_refiner"})
    with torch.no_grad():
        hr.run_refiner(
            "candidate",
            refiner_weights,
            hidden,
            ops,
            observer_factory=lambda b: ot.block_observer(
                trace, block_index=b, bindings=bound, stage="token_refiner"
            ),
        )
    paths = [
        n.path
        for n in fp.build_graph()
        if n.path.startswith("token_refiner.refiner_blocks.") and n.stage == "token_refiner"
    ]
    assert [c.path for c in trace.calls] == paths
    assert trace.coverage(paths=paths) == {"wrong_count": [], "unexpected": []}
    # what CandidateOps loaded, derived here rather than from ``bound`` (which the observer copies)
    expected = {n.name: (n.binding.status, n.binding.backend) for n in hr.NODES}
    for name, row in hb.GEMM_ROWS.items():
        if name in expected:
            loaded = ops.gemm_op(row) is not None
            expected[name] = (
                ("row", hb.GEMM_ROW_OPS[row]) if loaded else ("interim", hb.INTERIM_GEMM)
            )
    if ops.attention_h3 is None:
        expected["attention"] = ("interim", hb.INTERIM_ATTENTION)
    # the rows from the fingerprint's own table, not from ``bound``
    graph_rows = {n.path: n.row for n in fp.build_graph()}
    for call in trace.calls:
        node = call.path.rsplit(".", 1)[1]
        assert (call.status, call.backend) == expected[node], node
        assert call.row == graph_rows[call.path]
    assert trace.violations(paths=paths)  # the hook does not observe fallback state
    assert (
        trace.violations(paths=paths, allowed_statuses=("row", "interim"), require_observed=False)
        == []
    )


@needs_gpu
def test_text_path_context_projection_then_refiner(refiner_weights):
    """context_embedder (row) feeding the refiner, against the provider chain."""

    names = ["context_embedder.weight", "context_embedder.bias"]
    ctxw = load_h3_tensors(names, "cuda")
    from rl_engine.runtime.registry import KernelRegistry

    proj = KernelRegistry().get_op("text_context_projection", device="cuda")
    gen = torch.Generator("cpu").manual_seed(9)
    text = torch.randn(70, 5120, generator=gen).bfloat16().cuda()
    ops = hb.CandidateOps()
    with torch.no_grad():
        h_cand = proj.forward(text, ctxw[names[0]], ctxw[names[1]]).unsqueeze(0)
        out = hr.run_refiner("candidate", refiner_weights, h_cand, ops)
        h_prov = torch.nn.functional.linear(text, ctxw[names[0]], ctxw[names[1]]).unsqueeze(0)
        provider = hr.run_refiner("provider", refiner_weights, h_prov)
        golden = hr.run_refiner("golden", refiner_weights, h_prov)
    assert hb.rel_err(out, golden) <= 2 * hb.rel_err(provider, golden) + 2e-3


def test_refiner_qkv_nodes_share_one_combined_row_call():
    """As in the block graph: one ``h3_qkv_gemm`` call for q/k/v (fused input gradient)."""

    calls = []

    class _Ops:
        @staticmethod
        def qkv(flat, wq, wk, wv, *, logical_keys):
            """Record the keys of a fused QKV call and return the three projections."""
            calls.append(logical_keys.shape)
            return tuple(flat @ w.t() for w in (wq, wk, wv))

    nodes = {n.name: n for n in hr.NODES}
    prefix = "token_refiner.refiner_blocks.0"
    names = ("attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight")
    ctx = hb.evaluation_ctx(
        {"prefix": prefix, "weights": {f"{prefix}.{w}": torch.randn(4, 6) for w in names}}
    )
    x = torch.randn(1, 3, 6)
    outs = [nodes[n].candidate(_Ops, ctx, x) for n in ("q_proj", "k_proj", "v_proj")]
    assert len(calls) == 1
    for out, w in zip(outs, names):
        assert torch.equal(
            out, (x.reshape(3, 6) @ ctx["weights"][f"{prefix}.{w}"].t()).view(1, 3, 4)
        )
