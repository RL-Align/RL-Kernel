# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Single-GPU K3.1 pipeline split (RFC #924 item 33): every stage in one process.

The stages exchange detached copies (the wire) and the backward is driven stage by stage, with
the same ``StageModule`` as the ``torch.distributed.pipelining`` run. Bitwise against the unsplit
model for cuts at and inside an AttnRes block; negative controls are refused or localized.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.kimi_k31.pipeline_map import plan_stages
from rl_engine.validation.models import k31_pipeline as kp

pytestmark = [pytest.mark.ws2]

LAYERS = 13
SEQLENS = [[96, 32], [64, 64], [128]]


def _strict_kernels_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from rl_engine import _C
    except ImportError:
        return False
    need = ("attn_res_fwd", "kda_recurrent_fwd", "situ_glu_fwd", "k31_lora_epilogue_add",
            "k31_grouped_expert_lora_down", "k31_fixture_checksum_u64")  # fmt: skip
    return all(hasattr(_C, n) for n in need)


requires_kernels = pytest.mark.skipif(
    not _strict_kernels_available(), reason="needs CUDA and rl_engine._C with the K3.1 kernels"
)


def _run(cuts, train=True, control=None, layers=LAYERS):
    torch.use_deterministic_algorithms(True)
    dims = kp.FixtureDims.tiny()
    m = plan_stages(layers, len(cuts) + 1, cuts=cuts or None)
    fixtures = [kp.K31PipelineFixture(dims, s, device="cuda") for s in m.stages]
    passes = kp.make_requests(SEQLENS, dims.vocab, "cuda")
    logp, reports, traces = kp.run_serial(fixtures, passes, train=train, control=control)
    grads = {}
    for f in fixtures:
        for k, p in f.lora_named_parameters():
            if p.grad is not None:
                grads[k] = p.grad.detach().clone()
    return m, logp, reports, traces, grads


@pytest.fixture(scope="module")
def reference():
    if not _strict_kernels_available():
        pytest.skip("needs CUDA and rl_engine._C with the K3.1 kernels")
    return _run(())


@pytest.fixture(scope="module")
def reference25():
    if not _strict_kernels_available():
        pytest.skip("needs CUDA and rl_engine._C with the K3.1 kernels")
    return _run((), layers=25)


@requires_kernels
@pytest.mark.parametrize("cuts", [(12,), (6,), (3, 7, 12), (4, 8, 11), (2, 4, 6, 8, 10, 11, 12)])
def test_split_is_bitwise(reference, cuts):
    _, ref_logp, _, _, ref_grads = reference
    m, logp, reports, _, grads = _run(cuts)
    assert all(torch.equal(a, b) for a, b in zip(ref_logp, logp))
    assert set(grads) == set(ref_grads) == set(kp.expected_lora_keys(LAYERS, kp.FixtureDims.tiny()))
    assert all(torch.equal(ref_grads[k], grads[k]) for k in grads)
    assert any(g.abs().sum() > 0 for g in grads.values())
    assert kp.handoff_problems(reports, len(SEQLENS), train=True) == []
    for b in m.boundaries():
        rep = reports[b.dst]
        assert f"0|{b.layer}|block_residual" in rep["forward"]["received"]


@requires_kernels
@pytest.mark.parametrize("cuts", [(12, 24), (18,), (6, 13, 18, 24)])
def test_25_layers_block_residual_gradient_crosses(reference25, cuts):
    """Cuts inside block 1 hand back a partial ``block_residual`` gradient (k = 2)."""
    _, ref_logp, _, _, ref_grads = reference25
    m, logp, reports, _, grads = _run(cuts, layers=25)
    assert all(torch.equal(a, b) for a, b in zip(ref_logp, logp))
    assert set(grads) == set(ref_grads)
    assert all(torch.equal(ref_grads[k], grads[k]) for k in grads)
    assert kp.handoff_problems(reports, len(SEQLENS), train=True) == []
    k2 = [b for b in m.boundaries() if b.entries >= 2]
    assert k2
    for b in k2:
        assert f"0|{b.layer}|block_residual" in reports[b.dst]["backward"]["sent"]
        assert f"0|{b.layer}|block_residual" in reports[b.src]["backward"]["received"]


@requires_kernels
def test_eval_equals_train_forward(reference):
    _, ref_logp, _, _, _ = reference
    _, logp, _, _, _ = _run((3, 7, 12), train=False)
    assert all(torch.equal(a, b) for a, b in zip(ref_logp, logp))


@requires_kernels
def test_wire_drift_refused():
    _, _, reports, _, _ = _run((3, 7, 12), control=kp.Control("wire_hidden", 7, row=5))
    problems = kp.handoff_problems(reports, len(SEQLENS), train=True)
    assert problems and all("1<->2" in p for p in problems)


@requires_kernels
def test_stage_drift_localized(reference):
    _, ref_logp, _, ref_traces, _ = reference
    _, logp, reports, traces, _ = _run((3, 7, 12), control=kp.Control("stage_hidden", 7, row=5))
    assert kp.handoff_problems(reports, len(SEQLENS), train=True) == []
    assert not all(torch.equal(a, b) for a, b in zip(ref_logp, logp))
    ref_rows = ref_traces[0].rows
    first = None
    for i in range(LAYERS):
        stage = sum(1 for c in (3, 7, 12) if c <= i)
        got = traces[stage].rows[(0, f"layer.{i}")]
        if not torch.equal(got, ref_rows[(0, f"layer.{i}")]):
            first = i
            break
    assert first == 7


@requires_kernels
def test_grad_drift(reference):
    _, _, _, _, ref_grads = reference
    _, _, reports, _, _ = _run((3, 7, 12), control=kp.Control("wire_grad", 12, row=3))
    assert any("backward" in p for p in kp.handoff_problems(reports, len(SEQLENS), train=True))
    _, _, reports, _, grads = _run((3, 7, 12), control=kp.Control("stage_grad", 12, row=3))
    assert kp.handoff_problems(reports, len(SEQLENS), train=True) == []
    bad = {int(k.split(".")[1]) for k in grads if not torch.equal(grads[k], ref_grads[k])}
    assert bad and max(bad) < 12  # only the stages before the perturbed boundary drift


@requires_kernels
def test_missing_attn_res_state_refused():
    with pytest.raises(kp.AttnResStateError):
        _run((3, 7, 12), control=kp.Control("drop_state", 12))
