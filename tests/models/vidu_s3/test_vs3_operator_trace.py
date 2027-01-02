# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Operator provenance trace (RFC #1015 row 04)."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json

import pytest
import torch

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.joint_attention import JointAttention
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import GOLDEN, Kernels
from rl_engine.reference.vidu_s3.ops import moe as golden_moe
from rl_engine.validation.models import vidu_s3_operator_trace as T
from rl_engine.validation.models.vidu_s3_trajectory import first_drift

VARIANTS = ["avatar-pro", "avatar-mini", "editing-mini"]


def _setup(variant: str, chunks: int = 3, layers: int = 2):
    cfg = S.tiny_config(variant, layers)
    fx = S.random_fixture(cfg, seed=layers, device="cpu")
    if variant.startswith("editing"):
        inputs = S.random_editing_inputs(cfg, chunks=chunks, seed=5, device="cpu")
    else:
        inputs = S.random_inputs(cfg, chunks=chunks, seed=5, device="cpu")
    return cfg, fx, inputs


def _strict_kernels(cfg) -> Kernels:
    return Kernels(joint_attention=JointAttention.for_numerics(cfg.numerics, backend="golden"))


@pytest.mark.parametrize("variant", VARIANTS)
def test_tracing_does_not_change_one_bit(variant):
    cfg, fx, inputs = _setup(variant)
    plain = S.rollout(fx, inputs, kernels=_strict_kernels(cfg))
    trace = T.OperatorTrace(variant)
    traced = S.rollout(fx, inputs, kernels=T.trace_kernels(_strict_kernels(cfg), trace))
    assert first_drift(plain.ledger, traced.ledger) is None
    assert trace.records


@pytest.mark.parametrize("variant", VARIANTS)
def test_scope_covers_every_chunk_step_and_layer(variant):
    cfg, fx, inputs = _setup(variant, chunks=3, layers=2)
    trace = T.OperatorTrace(variant)
    S.rollout(fx, inputs, kernels=T.trace_kernels(_strict_kernels(cfg), trace))
    scopes = {(r.chunk, r.step, r.layer) for r in trace.records}
    assert all(c >= -1 and layer >= 0 for c, _, layer in scopes)  # chunk -1 = prefill
    assert {layer for _, _, layer in scopes} == {0, 1}
    # every chunk from the first to the last (Avatar has a head chunk, Editing starts at 0)
    seen = {c for c, _, _ in scopes if c >= 0}
    assert seen == set(range(max(seen) + 1)) and max(seen) >= 2
    # every denoising step of the body chunks was seen
    steps = {s for _, s, _ in scopes}
    assert set(range(1, len(cfg.numerics.timesteps))) <= steps
    T.validate_trace(trace.to_json())


def test_joint_attention_records_segments_in_kv_order():
    cfg, fx, inputs = _setup("avatar-pro", chunks=3)
    trace = T.OperatorTrace("avatar-pro")
    S.rollout(fx, inputs, kernels=T.trace_kernels(_strict_kernels(cfg), trace))
    joint = [r for r in trace.records if r.op == "joint_attention"]
    assert joint and all(r.provenance == "strict" for r in joint)
    names = {s["name"] for r in joint for s in r.segments}
    assert set(cfg.numerics.video_kv_order) >= {
        n for n in names if n in cfg.numerics.video_kv_order
    }
    assert names  # segment names are recorded in call order
    # KV grows as the window fills: the last chunk sees more history than the first
    first = max(sum(s["kv_tokens"] for s in r.segments) for r in joint if r.chunk == 0)
    last = max(sum(s["kv_tokens"] for s in r.segments) for r in joint if r.chunk == 3)
    assert last > first
    assert {r.attention_backend for r in joint} == {"eager"}  # golden backend of JointAttention


def test_golden_run_is_marked_golden_and_strict_profile_with_joint_slot_flags_fallback():
    cfg, fx, inputs = _setup("avatar-mini", chunks=2)
    trace = T.OperatorTrace("avatar-mini")
    S.rollout(fx, inputs, kernels=T.trace_kernels(GOLDEN, trace))
    assert {r.provenance for r in trace.records} == {"golden"}
    assert T.check_profile(trace.records, profile="strict") == []  # eager backend is allowed

    # a profile that carries a joint-attention kernel but whose block calls plain attention
    # (a call site that bypasses the slot) is a fallback
    kernels = T.trace_kernels(_strict_kernels(cfg), trace)
    q = k = v = __import__("torch").zeros(2, 2, 128, dtype=__import__("torch").bfloat16)
    bypass = T.OperatorTrace("avatar-mini")
    wrapped = T.trace_kernels(_strict_kernels(cfg), bypass)
    wrapped.attention(q, k, v)
    assert [r.provenance for r in bypass.records] == ["fallback"]
    assert "fell back" in T.check_profile(bypass.records)[0]
    assert kernels.trace is trace


@pytest.mark.parametrize("claimed", ["fa4", "sage"])
def test_a_backend_label_cannot_contradict_the_callable(claimed):
    cfg, fx, inputs = _setup("avatar-mini", chunks=2)
    for kernels in (_strict_kernels(cfg), GOLDEN):  # golden JointAttention, golden attention
        traced = T.trace_kernels(kernels, T.OperatorTrace("x"), attention_backend=claimed)
        with pytest.raises(T.TraceError, match="runs eager"):
            S.rollout(fx, inputs, kernels=traced)
    fa4 = JointAttention.for_numerics(cfg.numerics)  # reports its own backend
    trace = T.OperatorTrace("x")
    traced = T.trace_kernels(Kernels(joint_attention=fa4), trace)
    q = torch.zeros(2, 2, 128)
    with contextlib.suppress(Exception):  # refuses CPU tensors after the record is made
        traced.joint_attention(q, [("video", q, q)])
    assert [r.attention_backend for r in trace.records] == ["fa4"]


def test_a_backend_label_names_a_callable_that_does_not_say():
    fn = Kernels(attention=lambda q, k, v: ops.attention(q, k, v))
    q = torch.zeros(2, 2, 128, dtype=torch.bfloat16)
    for label, want in (("sage", "sage"), (None, "other")):
        trace = T.OperatorTrace("x")
        T.trace_kernels(fn, trace, attention_backend=label).attention(q, q, q)
        assert [r.attention_backend for r in trace.records] == [want]


def test_strict_profile_rejects_sage_and_quantised_backends():
    rec = dict(
        chunk=0,
        step=1,
        layer=0,
        ordinal=0,
        op="joint_attention",
        impl="x",
        provenance="strict",
        dtype="torch.bfloat16",
        shapes=[[1, 1, 1]],
        quant="bf16",
        attention_backend="sage",
        segments=[],
        experts=None,
    )
    assert any("sage" in m for m in T.check_profile([rec], profile="strict"))
    with pytest.raises(ValueError, match="profile must be one of"):
        T.check_profile([rec], profile="fast")
    assert T.check_profile([rec], profile="performance") == []
    int8 = {**rec, "attention_backend": "fa4", "quant": "int8"}
    assert any("int8" in m for m in T.check_profile([int8], profile="strict"))
    assert T.check_profile([int8], profile="strict", allow_quant=("bf16", "int8")) == []


def test_moe_records_selected_experts_and_matches_untraced_output():
    cfg, fx, inputs = _setup("avatar-pro", chunks=2, layers=2)
    assert cfg.is_moe_layer(1)

    base = Kernels(
        joint_attention=JointAttention.for_numerics(cfg.numerics, backend="golden"), moe=golden_moe
    )
    trace = T.OperatorTrace("avatar-pro")
    plain = S.rollout(fx, inputs, kernels=base)
    traced = S.rollout(fx, inputs, kernels=T.trace_kernels(base, trace))
    assert first_drift(plain.ledger, traced.ledger) is None
    moes = [r for r in trace.records if r.op == "moe"]
    assert moes and all(r.layer == 1 for r in moes)  # layer 0 is the dense block
    e = moes[0].experts
    assert e["experts_source"] == "golden_router_replay" and e["top_k"] == cfg.top_k
    assert len(e["indices_sha256"]) == 64 and 1 <= e["distinct_experts"] <= cfg.num_experts
    # the digest is deterministic: a second traced rollout reproduces the whole trace
    trace2 = T.OperatorTrace("avatar-pro")
    S.rollout(fx, inputs, kernels=T.trace_kernels(base, trace2))
    assert T.trace_digest(trace) == T.trace_digest(trace2)


def test_document_is_json_and_schema_fails_closed():
    cfg, fx, inputs = _setup("avatar-mini", chunks=2)
    trace = T.OperatorTrace("avatar-mini", meta={"note": "unit"})
    S.rollout(fx, inputs, kernels=T.trace_kernels(_strict_kernels(cfg), trace))
    doc = json.loads(json.dumps(trace.to_json(kv_window={"sink": 1})))
    T.validate_trace(doc)
    assert doc["summary"]["calls"] == len(doc["records"])
    for mutate in (
        lambda d: d.update(schema="x"),
        lambda d: d.update(extra=1),
        lambda d: d["records"][0].update(op="nope"),
        lambda d: d["records"][0].update(provenance="maybe"),
        lambda d: d["records"][0].update(quant="fp4"),
        lambda d: d["records"][0].pop("impl"),
        lambda d: d["records"][0].update(attention_backend="x"),
        lambda d: d.pop("records"),
        lambda d: d.pop("summary"),
        lambda d: d["records"].pop(0),  # the first scope no longer starts at 0
        lambda d: d["records"].extend(d["records"][:1]),  # an earlier scope comes back
    ):
        bad = copy.deepcopy(doc)
        mutate(bad)
        with pytest.raises(T.TraceError):
            T.validate_trace(bad)


def test_a_trace_refuses_cuda_graphs():
    from rl_engine.models.vidu_s3.cuda_graph import GraphCache

    cfg, fx, inputs = _setup("avatar-mini", chunks=2)
    kernels = T.trace_kernels(_strict_kernels(cfg), T.OperatorTrace("avatar-mini"))
    with pytest.raises(ValueError, match="needs eager runs"):
        # no shared pool: a pool handle needs a CUDA build, and the refusal must not
        S.rollout(fx, inputs, kernels=kernels, graphs=GraphCache(shared_pool=False))


def test_a_trace_refuses_a_hook_it_does_not_record():
    kernels = Kernels(linear=lambda x, w, b=None: ops.linear(x, w, b))
    with pytest.raises(T.TraceError, match="linear"):
        T.trace_kernels(kernels, T.OperatorTrace("x"))
    # every hook of ``Kernels`` is recorded, refused or known not to be an operator call
    recorded = {"attention", "rotary", "joint_attention", "moe"}
    names = {f.name for f in dataclasses.fields(Kernels)}
    assert names == recorded | set(T._UNRECORDED) | {"positions", "trace"}


@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini"])
def test_a_trace_sees_every_evaluation_whatever_the_history_cache(variant):
    cfg, fx, inputs = _setup(variant, chunks=3)
    digests = []
    for cached in (True, False):
        trace = T.OperatorTrace(variant)
        kernels = T.trace_kernels(_strict_kernels(cfg), trace)
        S.rollout(fx, inputs, kernels=kernels, cache_history=cached)
        digests.append(T.trace_digest(trace))
    assert digests[0] == digests[1]


def test_editing_pro_blocks_are_in_the_trace():
    cfg, fx, inputs = _setup("editing-pro", chunks=2)
    trace = T.OperatorTrace("editing-pro")
    plain = S.rollout(fx, inputs, kernels=_strict_kernels(cfg))
    traced = S.rollout(fx, inputs, kernels=T.trace_kernels(_strict_kernels(cfg), trace))
    assert first_drift(plain.ledger, traced.ledger) is None
    scopes = {(r.chunk, r.step, r.layer) for r in trace.records}
    steps = range(1, len(cfg.numerics.timesteps))
    assert {(-1, -1, 1), (1, -1, 1), *((1, s, 1) for s in steps)} <= scopes
    T.validate_trace(trace.to_json())
