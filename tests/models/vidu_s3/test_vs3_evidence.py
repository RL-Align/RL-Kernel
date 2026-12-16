# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 07 ``trajectory_evidence_schema``: frozen schema and validator."""

from __future__ import annotations

import copy
import json

import pytest
import torch

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.validation.models import vidu_s3_evidence as ev
from rl_engine.validation.models.vidu_s3_trajectory import Ledger, gate_report

VARIANTS = ["avatar-pro", "avatar-mini"]


def _rollout_replay(variant: str, chunks: int = 7):
    cfg = S.tiny_config(variant, 2)
    fx = S.random_fixture(cfg, seed=2)
    inputs = S.random_inputs(cfg, chunks=chunks, seed=5, prompt_changes=[4])
    ro = S.rollout(fx, inputs, keep=True)
    window = (3, 5)
    rp = S.replay(fx.trainable(), inputs, ro.trace, window, keep=True)
    return cfg, ro, rp, window


@pytest.fixture(scope="module", params=VARIANTS)
def run(request):
    variant = request.param
    cfg, ro, rp, window = _rollout_replay(variant)
    report = S.parity_report(ro.ledger, rp.ledger, window)
    doc = ev.evidence_document(
        ro.ledger,
        variant=variant,
        kv_window=ev.kv_window_identity(ro.cache),
        report=report,
        meta={"window_a": window[0], "window_b": window[1], "tp": 1},
    )
    return variant, ro, rp, window, doc


def test_real_rollout_document_validates_and_survives_json(run):
    _, ro, _, _, doc = run
    ev.validate_evidence(doc)
    again = json.loads(json.dumps(doc))
    ev.validate_evidence(again)
    assert again == doc
    assert doc["schema"] == ev.SCHEMA_VERSION == "vidu_s3.trajectory_evidence/1"
    assert (
        len(doc["entries"]) == len(ro.ledger.entries) and len(doc["noise"]) == 7
    )  # one draw per body chunk


def test_documents_cover_the_frozen_content(run):
    variant, _, _, _, doc = run
    kinds = {(r["key"]["stream"], r["key"]["name"]) for r in doc["entries"]}
    assert {("video", "velocity"), ("video", "latent"), ("kv", "k"), ("kv", "audio_v")} <= kinds
    assert ("video", "hidden") in kinds
    assert all(k in ev.VOCAB for k in kinds)
    steps = {r["key"]["step"] for r in doc["entries"] if r["key"]["name"] == "velocity"}
    assert steps == {1, 2, 3}  # per-step velocities of the three Euler steps
    assert all(r["key"]["name"] == "chunk_noise" for r in doc["noise"])
    kv = doc["kv_window"]
    assert kv["layout"] == variant
    assert set(kv["kept_chunks"]).isdisjoint(kv["evicted_chunks"])
    assert kv["evicted_chunks"], "7 chunks overflow the cache window"


def test_report_in_document_is_the_gate_verdict(run):
    _, _, _, window, doc = run
    assert doc["report"]["pass"] and doc["report"]["first_drift"] is None
    assert doc["report"]["window"] == list(window)
    assert ev.first_drift_locator(doc) is None


def test_ledger_roundtrip_and_cross_document_comparison(run):
    variant, ro, rp, window, doc = run
    back = ev.ledger_from_document(doc)
    assert gate_report(ro.ledger, back)["pass"]
    cand = ev.evidence_document(rp.ledger, variant=variant)
    keys = S.window_keys(ro.ledger, window)
    rep = ev.compare_documents(
        doc | {"noise": [n for n in doc["noise"] if n["key"]["chunk"] <= window[1]]},
        cand,
        keys=keys,
    )
    assert rep["pass"], rep


def test_first_drift_is_located_in_a_document(run):
    variant, ro, rp, window, doc = run
    cand = ev.evidence_document(rp.ledger, variant=variant)
    tampered = copy.deepcopy(cand)
    victim = next(
        r for r in tampered["entries"] if r["key"]["name"] == "velocity" and r["key"]["chunk"] == 4
    )
    victim["digest"] = "0" * 64
    rep = ev.compare_documents(
        doc | {"noise": [n for n in doc["noise"] if n["key"]["chunk"] <= window[1]]},
        tampered,
        keys=S.window_keys(ro.ledger, window),
    )
    assert not rep["pass"]
    d = rep["first_drift"]
    assert (d["chunk"], d["stream"], d["name"]) == (4, "video", "velocity")
    flagged = ev.evidence_document(ro.ledger, variant=variant, report=rep)
    assert "chunk=4" in ev.first_drift_locator(flagged)  # type: ignore[operator]


# --------------------------------------------------------------------------- rejection


def _mut(doc, fn):
    d = copy.deepcopy(doc)
    fn(d)
    return d


@pytest.mark.parametrize(
    "name,fn",
    [
        ("version", lambda d: d.update(schema="vidu_s3.trajectory_evidence/2")),
        ("no-version", lambda d: d.pop("schema")),
        ("unknown-top-field", lambda d: d.update(tensors=[1])),
        ("missing-entries", lambda d: d.pop("entries")),
        ("bad-variant", lambda d: d.update(variant="avatar-huge")),
        ("empty-label", lambda d: d.update(label="")),
        ("short-digest", lambda d: d["entries"][0].update(digest="abc")),
        ("upper-digest", lambda d: d["entries"][0].update(digest="A" * 64)),
        ("bad-dtype", lambda d: d["entries"][0].update(dtype="bfloat16")),
        ("bad-shape", lambda d: d["entries"][0].update(shape=[-1])),
        ("extra-record-field", lambda d: d["entries"][0].update(values=[0.0])),
        ("unknown-stream", lambda d: d["entries"][0]["key"].update(stream="mystery")),
        ("unknown-name", lambda d: d["entries"][0]["key"].update(name="logits")),
        ("key-extra-field", lambda d: d["entries"][0]["key"].update(rank=1)),
        ("duplicate-entry", lambda d: d["entries"].append(copy.deepcopy(d["entries"][-1]))),
        ("chunk-order", lambda d: d["entries"].reverse()),
        ("noise-stream", lambda d: d["noise"][0]["key"].update(stream="video")),
        ("noise-order", lambda d: d["noise"].reverse()),
        ("noise-step", lambda d: d["noise"][0]["key"].update(step=2)),
        ("meta-nested", lambda d: d.update(meta={"x": [1]})),
        ("kv-extra", lambda d: d["kv_window"].update(tensors=1)),
        (
            "kv-overlap",
            lambda d: d["kv_window"]["evicted_chunks"].append(d["kv_window"]["kept_chunks"][0]),
        ),
        ("kv-layout", lambda d: d["kv_window"].update(layout="avatar-huge")),
        ("kv-commit-chunk", lambda d: d["kv_window"]["commit_steps"].update({"99": 1})),
        ("report-pass-lies", lambda d: d["report"].update(**{"pass": False})),
        ("report-compared", lambda d: d["report"].update(compared_entries=10**9)),
        (
            "report-drift-unknown-entry",
            lambda d: d["report"].update(
                first_drift=dict(
                    chunk=999,
                    step=1,
                    layer=-1,
                    stream="video",
                    name="velocity",
                    reason="bytes differ",
                    max_abs_diff=None,
                ),
                **{"pass": False},
            ),
        ),
    ],
)
def test_malformed_documents_are_rejected(run, name, fn):
    doc = run[4]
    with pytest.raises(ev.EvidenceSchemaError):
        ev.validate_evidence(_mut(doc, fn))


def test_step_and_layer_rules_per_name(run):
    doc = run[4]

    def velocity_with_layer(d):
        r = next(r for r in d["entries"] if r["key"]["name"] == "velocity")
        r["key"]["layer"] = 0

    with pytest.raises(ev.EvidenceSchemaError, match="layer"):
        ev.validate_evidence(_mut(doc, velocity_with_layer))

    def kv_without_layer(d):
        r = next(r for r in d["entries"] if r["key"]["stream"] == "kv")
        r["key"]["layer"] = -1

    with pytest.raises(ev.EvidenceSchemaError, match="layer"):
        ev.validate_evidence(_mut(doc, kv_without_layer))


def test_every_violation_is_listed(run):
    bad = _mut(
        run[4],
        lambda d: (
            d["entries"][0].update(digest="x"),
            d.update(variant="nope"),
            d.update(label=""),
        ),
    )
    with pytest.raises(ev.EvidenceSchemaError) as e:
        ev.validate_evidence(bad)
    assert len(e.value.violations) >= 3


def test_non_object_and_empty_documents():
    for junk in (None, [], "doc", {}):
        with pytest.raises(ev.EvidenceSchemaError):
            ev.validate_evidence(junk)


def test_hand_built_ledger_with_noise_ledger_of_row26():
    """The sealed-noise ledger of row 26 (chunk_noise draws + one renoise) is schema-valid."""
    led = Ledger("avatar-mini.stream")
    led.record_noise(torch.zeros(4, 3), chunk=0, name="renoise_avatar_head")
    for c in (1, 2, 3):
        led.record_noise(torch.full((4, 3), float(c)), chunk=c)
    doc = ev.evidence_document(led, variant="avatar-mini")
    assert [n["key"]["name"] for n in doc["noise"]][0] == "renoise_avatar_head"
    twice = copy.deepcopy(doc)
    twice["noise"].append(copy.deepcopy(twice["noise"][0]))
    with pytest.raises(ev.EvidenceSchemaError, match="renoise"):
        ev.validate_evidence(twice)


def test_documents_carry_no_tensor_payloads(run):
    text = json.dumps(run[4])
    assert len(text) < 5_000_000
    assert not any(isinstance(r.get("values"), list) for r in run[4]["entries"])
