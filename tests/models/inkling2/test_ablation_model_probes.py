# SPDX-License-Identifier: Apache-2.0
"""INK-43..53 / INK-23: ablation probes as strict-model mutations (tiny random model)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + Triton")


@pytest.fixture(scope="module")
def model():
    from rl_engine.models.inkling2.strict import (
        StrictInkling2Config,
        StrictInkling2Model,
        random_weights,
    )

    cfg = StrictInkling2Config(
        hidden=64,
        vocab_size=512,
        valid_vocab=500,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_rel=4,
        rel_extent=24,
        sliding_window=40,
        num_experts=16,
        moe_hidden=32,
        gate_rank=8,
    )
    return StrictInkling2Model(random_weights(cfg, device="cuda", seed=3))


@pytest.fixture(scope="module")
def data():
    from rl_engine.validation.ablation.inkling2.model_probes import ProbeInput

    g = torch.Generator().manual_seed(0)
    return ProbeInput.pack([torch.randint(0, 500, (n,), generator=g) for n in (60, 30)], "cuda")


@pytest.fixture(scope="module")
def reference(model, data):
    from rl_engine.validation.ablation.inkling2.model_probes import run_full

    return run_full(model, data)


def _probe(model, fault):
    from rl_engine.validation.ablation.inkling2.model_probes import probe_catalog

    (probe,) = [p for p in probe_catalog(model) if p.fault == fault]
    return probe


def test_catalog_covers_every_overlay_probe(model):
    from rl_engine.validation.ablation.inkling2.model_probes import probe_catalog
    from rl_engine.validation.ablation.inkling2.overlay import PROBES

    covered = {(p.task, p.row, p.name, p.expected) for p in probe_catalog(model)}
    assert {(p.task, p.row, p.name, p.expected) for p in PROBES} <= covered


def test_recorder_without_fault_is_bitwise_identical(model, data, reference):
    from rl_engine.validation.ablation.inkling2.model_probes import ProbeMutation, run_full

    with torch.no_grad():
        plain = model.forward_full(data.tokens, data.positions, targets=data.targets)
    ref_out, ref_rec = reference
    assert torch.equal(plain.logprob.view(torch.int32), ref_out.logprob.view(torch.int32))
    out, rec = run_full(model, data, ProbeMutation())
    assert torch.equal(out.logprob.view(torch.int32), ref_out.logprob.view(torch.int32))
    assert len(rec.boundaries()) == 48 * 3 and rec.order == list(range(48))


@pytest.mark.parametrize(
    "fault, first_visit",
    [("bypass_attn", 19), ("zero_relative_bias", 19), ("full_visit_local_window", 29)],
)
def test_targeted_probe_first_drift_is_its_visit(model, data, reference, fault, first_visit):
    from rl_engine.validation.ablation.inkling2.model_probes import run_full_probe

    row = run_full_probe(model, _probe(model, fault), data, reference)
    assert row["status"] == "measured"
    assert row["boundaries"]["first_drift_visit"] == first_visit
    assert row["logprob"]["mismatches"] > 0


def test_pass_order_changes_visit_boundaries_only(model, data, reference):
    from rl_engine.validation.ablation.inkling2.model_probes import run_full_probe

    row = run_full_probe(model, _probe(model, "order_0_2_1"), data, reference)
    # Passes share weights and messages depend only on the previous executed pass,
    # so swapping passes 1 and 2 relabels visits 18-41 but leaves the output alone.
    assert row["boundaries"]["first_drift_visit"] == 18
    assert row["logprob"]["mismatches"] == 0


def test_document_boundary_leak_changes_only_the_second_document(model, data, reference):
    from rl_engine.validation.ablation.inkling2.model_probes import run_full_probe

    row = run_full_probe(model, _probe(model, "history_crosses_documents"), data, reference)
    assert row["per_document_mismatches"][0] == 0 and row["per_document_mismatches"][1] > 0


@pytest.mark.parametrize("fault", ["two_passes", "visit30_runs_layer7", "ep_owner_swap"])
def test_rejected_probes_are_rejected(model, data, reference, fault):
    from rl_engine.validation.ablation.inkling2.model_probes import (
        run_full_probe,
        run_ownership_probe,
    )

    probe = _probe(model, fault)
    if probe.mode == "metadata":
        row = run_ownership_probe(model, probe)
    else:
        row = run_full_probe(model, probe, data, reference)
    assert probe.expected == "rejected" and row["status"].startswith("rejected")


def test_cross_visit_kv_alias_drifts_in_decode(model):
    from rl_engine.validation.ablation.inkling2.model_probes import run_cached, run_cached_probe

    doc = torch.randint(0, 500, (24,), generator=torch.Generator().manual_seed(2)).cuda()
    reference = run_cached(model, doc, 20)
    row = run_cached_probe(model, _probe(model, "visit18_uses_visit6_kv"), doc, 20, reference[:2])
    assert row["prefill_mismatches"] == 0 and row["decode_mismatches"] > 0
    assert row["boundaries"]["kind"] == "decode"


def test_recompute_order_and_bitwise_backward(model):
    from rl_engine.validation.ablation.inkling2.model_probes import ProbeInput, run_recompute_check

    g = torch.Generator().manual_seed(4)
    data = ProbeInput.pack([torch.randint(0, 500, (n,), generator=g) for n in (24, 16)], "cuda")
    res = run_recompute_check(model, data)
    assert res["forward_order_matches_schedule"] and res["recompute_order_matches_lifo"]
    assert res["recomputed_visits"] == 48 and res["recomputed_partial_differs_at"] == []
    assert res["logprob_ckpt_vs_plain_mismatches"] == 0
    assert res["input_grad_ckpt_vs_plain_mismatches"] == 0
    assert res["input_grad_plain_vs_plain_mismatches"] == 0
