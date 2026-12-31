# SPDX-License-Identifier: Apache-2.0

import json
import sys

import pytest
import torch

from rl_engine.reference.logprob.logp import NativeLogpOp
from rl_engine.validation.ablation import rollout_correction as ablation

pytestmark = pytest.mark.unit


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and (torch.version.cuda is None or not torch.cuda.is_available()):
        pytest.skip("requires CUDA-enabled PyTorch and an NVIDIA GPU")
    return request.param


@pytest.mark.parametrize("token_is", [False, True])
@pytest.mark.parametrize("score_centering", [False, True])
def test_full_support_loss_and_gradient(device, token_is, score_centering):
    p = torch.tensor([0.65, 0.25, 0.10], dtype=torch.float64, device=device)
    q = torch.tensor([0.05, 0.25, 0.70], dtype=torch.float64, device=device)
    train = p.log().float().unsqueeze(0).requires_grad_()
    rollout = q.log().float().unsqueeze(0).requires_grad_()
    adv = torch.ones(1, device=device, requires_grad=True)
    selected = NativeLogpOp().apply_fp32
    action = torch.tensor([0], device=device)
    loss = ablation._reinforce(
        train,
        rollout,
        selected(train, action),
        selected(rollout, action),
        adv,
        token_is=token_is,
        score_centering=score_centering,
    )
    gradient, rollout_grad, advantage_grad = torch.autograd.grad(
        loss, (train, rollout, adv), allow_unused=True
    )
    assert rollout_grad is None
    assert advantage_grad is None

    # Action zero has ratio 13 and must use the cap. Enumerate each action's score.
    scores = torch.eye(3, dtype=p.dtype, device=device) - p
    weights = (p / q).clamp(max=2) if token_is else torch.ones_like(p)
    expected_loss = -weights[0] * p[0].log()
    expected_grad = -weights[0] * scores[0]
    if score_centering:
        weighted_q = q * weights
        expected_loss += ((weighted_q - weighted_q.sum() * p) * p.log()).sum()
        expected_grad += weighted_q @ scores
    torch.testing.assert_close(loss.double(), expected_loss, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(gradient[0].double(), expected_grad, atol=1e-7, rtol=1e-6)


def test_sampled_ratio_has_verl_safety_floor():
    train = torch.tensor([[-45.0, 0.0]], requires_grad=True)
    rollout = torch.zeros_like(train)
    selected = NativeLogpOp().apply_fp32
    action = torch.tensor([0])
    loss = ablation._reinforce(
        train,
        rollout,
        selected(train, action),
        selected(rollout, action),
        torch.ones(1),
        token_is=True,
        score_centering=False,
    )
    assert loss.item() == pytest.approx(45 * torch.exp(torch.tensor(-20.0)).item(), rel=1e-6, abs=0)


def test_raw_detects_one_bit_and_signed_zero():
    train = torch.tensor([-1.0, 0.0])
    rollout = train.clone()
    rollout.view(torch.int32)[0] ^= 1
    assert ablation.compare_raw(train, rollout) == {
        "bit_mismatches": 1,
        "first_mismatch_active_index": 0,
        "max_abs_dlogp": 2**-23,
    }
    assert ablation.compare_raw(torch.tensor([0.0]), torch.tensor([-0.0]))["bit_mismatches"] == 1


def test_ablation_preserves_raw_scores_and_ignores_padding(device):
    train = torch.tensor(
        [[[2.0, 0.0], [float("nan"), 0.0]], [[0.0, 1.0], [0.0, 0.0]]], device=device
    )
    rollout = train.clone()
    actions = torch.tensor([[0, -1], [0, -1]], device=device)
    mask = torch.tensor([[True, False], [True, False]], device=device)
    rewards = torch.tensor([1.0, 0.0], device=device)
    matched = ablation.run_ablation(train, rollout, actions, mask, rewards, samples_per_prompt=2)
    assert matched["raw_before"]["bit_mismatches"] == 0
    for row in matched["rows"]:
        assert row["raw_after"] == matched["raw_before"]
        assert row["loss"] == pytest.approx(matched["rows"][0]["loss"])
        assert row["logit_gradient_delta_l2"] == pytest.approx(0, abs=1e-7)
    rollout[1, 0, 1] += 2
    drift = ablation.run_ablation(train, rollout, actions, mask, rewards, samples_per_prompt=2)
    assert drift["raw_before"]["first_mismatch_position"] == [1, 0]
    for row in drift["rows"]:
        assert row["raw_after"] == drift["raw_before"]
    for row in drift["rows"][1:]:
        assert row["logit_gradient_delta_l2"] > 1e-3
    rollout[0, 0, 1] = -torch.inf
    with pytest.raises(ValueError, match="finite active logits"):
        ablation.run_ablation(train, rollout, actions, mask, rewards, samples_per_prompt=2)


def test_post_correction_parity_check_detects_matching_mutations(monkeypatch):
    reinforce = ablation._reinforce

    def change_raw_scores(*args, **kwargs):
        loss = reinforce(*args, **kwargs)
        if kwargs["score_centering"]:
            # Changing both scores leaves the pairwise parity metrics identical.
            args[2].detach().view(torch.int32)[0] ^= 1
            args[3].view(torch.int32)[0] ^= 1
        return loss

    monkeypatch.setattr(ablation, "_reinforce", change_raw_scores)
    logits = torch.tensor([[[0.0, 1.0]], [[0.0, 1.0]]])
    with pytest.raises(RuntimeError, match="modified raw selected"):
        ablation.run_ablation(
            logits,
            logits,
            torch.zeros((2, 1), dtype=torch.long),
            torch.ones((2, 1), dtype=torch.bool),
            torch.tensor([0.0, 1.0]),
            samples_per_prompt=2,
        )


def test_cli_reports_bf16_control_failure(monkeypatch, capsys):
    synthetic_logits = ablation._synthetic_logits

    def fixture_with_bf16_drift(*args):
        train, bf16, rollout, actions, mask, rewards, shape = synthetic_logits(*args)
        bf16[0, 0, actions[0, 0]] += 1
        return train, bf16, rollout, actions, mask, rewards, shape

    monkeypatch.setattr(sys, "argv", ["rollout_correction"])
    monkeypatch.setattr(ablation, "_synthetic_logits", fixture_with_bf16_drift)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda _: None)
    with pytest.raises(SystemExit, match="BF16 control failed"):
        ablation.main()
    result = json.loads(capsys.readouterr().out)
    assert result["bf16_control"]["raw_before"]["first_mismatch_position"] == [0, 0]


def test_expert_round_trip_exposes_drift_across_all_toggles(device):
    train, bf16, mx, actions, mask, rewards, _ = ablation._synthetic_logits(47, device, False)
    for logits, expect_drift in ((bf16, False), (mx, True)):
        report = ablation.run_ablation(train, logits, actions, mask, rewards, samples_per_prompt=4)
        assert report["active_tokens"] == 68
        assert (report["raw_before"]["bit_mismatches"] > 0) == expect_drift
        rows = report["rows"]
        assert [(r["token_is"], r["score_centering"]) for r in rows] == [
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ]
        for row in rows:
            assert row["raw_after"] == report["raw_before"]
        if expect_drift:
            assert rows[1]["loss"] != pytest.approx(rows[0]["loss"])
            assert rows[2]["relative_logit_gradient_delta"] > 1e-4
            # With no active cap, q * (p / q) = p, so the residual vanishes.
            assert rows[3]["loss"] == pytest.approx(rows[1]["loss"], abs=1e-6)
            assert rows[3]["relative_logit_gradient_delta"] == pytest.approx(
                rows[1]["relative_logit_gradient_delta"], abs=1e-6
            )
        else:
            assert all(row["relative_logit_gradient_delta"] < 1e-6 for row in rows)


def test_reject_misaligned_inputs_before_scoring():
    logits = torch.zeros(2, 1, 3)
    mask = torch.ones(2, 1, dtype=torch.bool)
    actions = torch.zeros_like(mask, dtype=torch.long)
    rewards = torch.tensor([1.0, 0.0])

    def run(rollout=logits, ids=actions, active=mask, scores=rewards):
        ablation.run_ablation(logits, rollout, ids, active, scores, samples_per_prompt=2)

    with pytest.raises(ValueError, match="aligned"):
        run(rollout=logits[..., :1])
    with pytest.raises(ValueError, match="one reward"):
        run(scores=rewards[:1])
    with pytest.raises(ValueError, match="active token"):
        run(active=~mask)
    with pytest.raises(ValueError, match="integer"):
        run(ids=actions.float())
    with pytest.raises(ValueError, match="outside vocabulary"):
        run(ids=actions - 1)
