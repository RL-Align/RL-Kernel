# SPDX-License-Identifier: Apache-2.0
"""Task 62 CPU coverage. No model checkpoint or device implementation required."""

from dataclasses import replace

import pytest
import torch

from rl_engine.contracts.operators.moe_numerical import (
    MoECombineInputs,
    MoEContractError,
    MoENumericalContract,
)
from rl_engine.layers.moe import _topk
from rl_engine.models.qwen3_moe.spec import HIDDEN_SIZE, NUM_EXPERTS, NUM_EXPERTS_PER_TOK
from rl_engine.reference.activation.swiglu import NativeSwiGLUOp
from rl_engine.reference.moe_numerical import (
    combine_accuracy_reference,
    combine_fixed_tree,
    route_accuracy_reference,
    route_fixed_tree,
)
from rl_engine.validation.operators.moe_regression import (
    PROJECTIONS,
    check_expert_swiglu,
    check_projection,
    check_tensor,
    regression_case,
)

pytestmark = pytest.mark.unit
PROFILE = MoENumericalContract(NUM_EXPERTS, NUM_EXPERTS_PER_TOK, HIDDEN_SIZE)
RUN = "qwen36-regression"


@pytest.mark.parametrize("tokens", [0, 1, 3, 4, 5, 33])
def test_expert_swiglu(tokens):
    check_expert_swiglu(NativeSwiGLUOp(), "cpu", tokens)


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_projection_fixture(projection):
    # Independent level-by-level evaluation for the power-of-two Qwen projection widths.
    def linear(x, w):
        def tree(a, b):
            partials = [
                left.float().matmul(right.float()).bfloat16()
                for left, right in zip(a.split(32, 1), b.split(32, 0), strict=True)
            ]
            while len(partials) > 1:
                partials = [
                    left + right for left, right in zip(partials[::2], partials[1::2], strict=True)
                ]
            return partials[0]

        class Linear(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, w):
                ctx.save_for_backward(x, w)
                return tree(x, w.T)

            @staticmethod
            def backward(ctx, dy):
                x, w = ctx.saved_tensors
                return tree(dy, w), tree(dy.T, x)

        return Linear.apply(x, w)

    check_projection(linear, "cpu", projection)


def _logits(tokens):
    # A tie across the top-k cutoff, the last expert, and repeated tokens.
    scores = torch.zeros(tokens, NUM_EXPERTS, dtype=torch.bfloat16)
    scores[1::2, -1] = 3
    scores[1::2, 0] = -2
    return scores


@pytest.mark.parametrize("tokens", [0, 1, 5])
@pytest.mark.parametrize("assembly", [False, True], ids=["fixed_ties", "layer_topk"])
def test_router_selection_normalization_and_gradient(tokens, assembly):
    # The layer uses torch.topk, which does not promise stable tie-breaking.
    # Exercise its actual FP32 path on distinct scores and the fixed profile on ties.
    if assembly:
        profile = replace(PROFILE, input_dtype="float32")
        logits = torch.arange(NUM_EXPERTS, dtype=torch.float32).repeat(tokens, 1) / 64
        logits[1::2] = logits[1::2].flip(1)
    else:
        profile = PROFILE
        logits = _logits(tokens)

    def route(x):
        if assembly:
            return _topk(x, profile.top_k)
        result = route_fixed_tree(profile, x)
        return result.weights, result.expert_ids

    dy = torch.arange(profile.top_k, dtype=torch.float32).repeat(tokens, 1) * 2
    with regression_case("layer_topk" if assembly else "router", {"logits": logits, "dy": dy}):
        gold = route_accuracy_reference(profile, logits)
        weights, ids = route(logits.requires_grad_())
        assert torch.equal(ids, gold.expert_ids)
        assert ids.dtype == torch.int64 and weights.dtype == torch.float32
        if not tokens:
            assert weights.shape == (0, profile.top_k)
            return
        # Single-token executions hold the logical input fixed across batch changes.
        fixed = torch.cat([route(row)[0] for row in logits.split(1)])
        check_tensor("weights", weights, accuracy=gold.weights, fixed=fixed)
        (actual,) = torch.autograd.grad(weights, logits, dy)
        (baseline,) = torch.autograd.grad(fixed, logits, dy)
        # VJP of the selected softmax with discrete expert IDs held constant.
        w = gold.weights
        selected = w * (dy.double() - (dy * w).sum(1, keepdim=True))
        expected = torch.zeros_like(logits, dtype=torch.float64).scatter_(
            1, gold.expert_ids, selected
        )
        check_tensor("dlogits", actual, accuracy=expected, fixed=baseline, gradient=True)


def _inputs(tokens):
    route = route_fixed_tree(PROFILE, _logits(tokens))
    pairs = torch.arange(tokens * PROFILE.top_k)
    rng = torch.Generator().manual_seed(62)
    return MoECombineInputs(
        num_tokens=tokens,
        expert_outputs=torch.randn(tokens * PROFILE.top_k, HIDDEN_SIZE, generator=rng).bfloat16(),
        token_indices=pairs // PROFILE.top_k,
        slot_indices=pairs % PROFILE.top_k,
        expert_indices=route.expert_ids.flatten(),
        routing_expert_ids=route.expert_ids,
        routing_weights=route.weights,
        mapping_run_id=RUN,
    )


def _combine(inputs, dy):
    rows = inputs.expert_outputs.detach().requires_grad_()
    weights = inputs.routing_weights.detach().requires_grad_()
    data = replace(inputs, expert_outputs=rows, routing_weights=weights)
    y = combine_fixed_tree(PROFILE, data, expected_mapping_run_id=RUN)
    return y, *torch.autograd.grad(y, (rows, weights), dy)


@pytest.mark.parametrize("tokens", [0, 1, 5])
def test_combine_shuffled_returns_and_gradients(tokens):
    inputs = _inputs(tokens)
    counts = inputs.expert_indices.bincount(minlength=NUM_EXPERTS)
    assert counts.sum() == tokens * PROFILE.top_k
    assert counts.max() == tokens and (counts == 0).any()
    rng = torch.Generator().manual_seed(563)
    perm = torch.randperm(tokens * PROFILE.top_k, generator=rng)
    dy = torch.randn(tokens, HIDDEN_SIZE, generator=rng).bfloat16()
    physical = replace(
        inputs,
        expert_outputs=inputs.expert_outputs[perm],
        token_indices=inputs.token_indices[perm],
        slot_indices=inputs.slot_indices[perm],
        expert_indices=inputs.expert_indices[perm],
    )
    with regression_case(
        "combine",
        {
            "rows": inputs.expert_outputs,
            "ids": inputs.routing_expert_ids,
            "weights": inputs.routing_weights,
            "perm": perm,
            "dy": dy,
        },
    ):
        high = combine_accuracy_reference(PROFILE, inputs, expected_mapping_run_id=RUN)
        fixed, fixed_rows, fixed_weights = _combine(inputs, dy)
        y, drows, dweights = _combine(physical, dy)
        check_tensor("output", y, accuracy=high, fixed=fixed)
        # Derive the VJPs directly in FP64, independent of the autograd graph and tree.
        rows = inputs.expert_outputs.double().reshape(tokens, PROFILE.top_k, HIDDEN_SIZE)
        d = dy.double().unsqueeze(1)
        grad_rows = (d * inputs.routing_weights.double().unsqueeze(-1)).flatten(0, 1)
        check_tensor(
            "drows", drows, accuracy=grad_rows[perm], fixed=fixed_rows[perm], gradient=True
        )
        check_tensor(
            "dweights", dweights, accuracy=(rows * d).sum(-1), fixed=fixed_weights, gradient=True
        )


@pytest.mark.parametrize("bad", ["rank", "width", "dtype", "nan", "inf"])
def test_invalid_logits(bad):
    x = _logits(2)
    if bad == "rank":
        x = x.flatten()
    elif bad == "width":
        x = x[:, :-1]
    elif bad == "dtype":
        x = x.float()
    else:
        x[0, 0] = float(bad)
    for route in (route_accuracy_reference, route_fixed_tree):
        with pytest.raises(MoEContractError):
            route(PROFILE, x)


@pytest.mark.parametrize(
    "bad", ["duplicate", "missing", "negative", "overflow", "wrong_expert", "stale"]
)
def test_invalid_expert_returns(bad):
    data = _inputs(2)
    if bad == "duplicate":
        data.slot_indices[1] = 0
    elif bad == "missing":
        data = replace(data, expert_outputs=data.expert_outputs[:-1])
    elif bad == "negative":
        data.token_indices[0] = -1
    elif bad == "overflow":
        data.slot_indices[0] = PROFILE.top_k
    elif bad == "wrong_expert":
        data = replace(data, expert_indices=data.expert_indices.roll(1))
    else:
        data = replace(data, mapping_run_id="old")
    for combine in (combine_accuracy_reference, combine_fixed_tree):
        with pytest.raises(MoEContractError):
            combine(PROFILE, data, expected_mapping_run_id=RUN)


def test_retain_inputs_and_detect_signed_zero(tmp_path):
    x = torch.tensor([0.0])
    with pytest.raises(AssertionError, match="accuracy_mismatches=0, bit_mismatches=1"):
        with regression_case("signed_zero", {"x": x}, directory=tmp_path):
            x.neg_()
            check_tensor("y", x, accuracy=torch.zeros(1).double(), fixed=torch.zeros(1))
    (path,) = tmp_path.glob("*.pt")
    record = torch.load(path, weights_only=True)
    assert record["case"] == "signed_zero"
    assert not record["inputs"]["x"].signbit().any()
    assert "first=[0]" in record["error"]


def test_bitwise_success_cannot_hide_inaccuracy():
    x = torch.ones(1)
    with pytest.raises(AssertionError, match="accuracy_mismatches=1, bit_mismatches=0"):
        check_tensor("dx", x, accuracy=torch.zeros(1).double(), fixed=x, gradient=True)


def test_one_ulp_in_gradient_fails_even_when_accurate():
    fixed = torch.ones(2, 3, dtype=torch.bfloat16)
    actual = fixed.clone()
    actual[1, 2] = torch.nextafter(fixed[1, 2], fixed.new_tensor(2.0))
    with pytest.raises(
        AssertionError, match=r"accuracy_mismatches=0, bit_mismatches=1, first=\[1, 2\]"
    ):
        check_tensor("dw", actual, accuracy=fixed.double(), fixed=fixed, gradient=True)


@pytest.mark.parametrize("bad", ["nonfinite", "shape", "dtype"])
def test_invalid_candidate_output(bad):
    expected = torch.ones(2, 3)
    actual = {
        "nonfinite": expected * float("inf"),
        "shape": expected[:1],
        "dtype": expected.bfloat16(),
    }[bad]
    with pytest.raises(AssertionError, match="output"):
        check_tensor("output", actual, accuracy=expected.double(), fixed=expected)
