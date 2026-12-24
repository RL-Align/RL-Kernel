# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import argparse

import pytest
import torch

from rl_engine.contracts.operators.activation import SwiGLUPackedOrder
from rl_engine.validation.operators.fused_add_norm_tolerance import assert_within
from rl_engine.validation.operators.operator_inputs import make_operator_inputs, operator_shape_name
from rl_engine.validation.operators.operator_specs import (
    make_candidate,
    make_operator_case,
    operator_names,
)


def _args(**overrides):
    values = {
        "batch": 1,
        "seq": 2,
        "vocab": 17,
        "seed": 123,
        "input_mode": "constant",
        "constant_value": 0.5,
        "token_value": 3,
        "normalized_dim": 128,
        "n_heads": 32,
        "head_dim": 128,
        "k_dim": 16,
        "n_dim": 32,
        "theta": 1.0e6,
        "eps": 1.0e-6,
        "arch_key": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


@pytest.mark.parametrize(
    "op_name",
    [
        "rms_norm",
        "qk_norm",
        "fused_post_norm_residual_pre_norm",
        "pack",
        "matmul",
        "det_gemm",
        "attention",
        "logp",
        "linear_logp",
        "batch_invariant_logp",
        "rope",
        "silu",
        "swiglu",
        "embedding",
        "lm_head",
        "kv_cache_attention",
    ],
)
def test_operator_inputs_support_all_issue_108_ops(op_name):
    args = _args()
    inputs = make_operator_inputs(op_name, args, torch.float32, torch.device("cpu"))

    assert inputs
    assert operator_shape_name(op_name, args)


@pytest.mark.parametrize("op", ["global_gated_attention", "local_gated_attention"])
def test_gated_attention_uses_contract_head_counts(op, monkeypatch):
    from rl_engine.contracts.operators import gated_attention as contract

    monkeypatch.setattr(contract, "NUM_Q_HEADS", 8)
    monkeypatch.setattr(contract, "NUM_KV_HEADS", 4)
    args = _args(batch=2, seq=3)
    inputs = make_operator_inputs(op, args, torch.bfloat16, torch.device("cpu"))
    assert inputs["q"].shape == (6, 8, contract.HEAD_DIM)
    assert inputs["k"].shape == inputs["v"].shape == (6, 4, contract.HEAD_DIM)
    assert inputs["gate"].shape == (6, 8 * contract.HEAD_DIM)
    assert operator_shape_name(op, args) == f"2x3x8x4x{contract.HEAD_DIM}"


@pytest.mark.parametrize("op", ["global_gated_attention", "local_gated_attention"])
def test_gated_attention_gold_is_independent_of_eager_softmax(op, monkeypatch):
    from rl_engine.reference.attention.gated_attention import gated_attention_fp64
    from rl_engine.runtime.registry import kernel_registry

    args = _args(op=op, candidate="pytorch", batch=2, seq=3, input_mode="random")
    case = make_operator_case(args, torch.bfloat16, torch.device("cpu"))
    candidate = make_candidate(args).fn
    assert type(candidate) is type(kernel_registry.get_op(op, device="cpu"))
    assert type(candidate) is not type(case.gold_fn.__self__)
    inputs = case.inputs
    expected = gated_attention_fp64(**{k: v for k, v in inputs.items() if k != "max_seqlen"})
    assert candidate(**inputs).dtype == torch.bfloat16

    # A broken eager softmax must change only the candidate, even on the same packed inputs.
    monkeypatch.setattr(torch, "softmax", lambda x, *args, **kwargs: torch.zeros_like(x))
    assert not candidate(**inputs).any()
    gold = case.gold_fn(**inputs)
    assert gold.dtype == torch.float32
    torch.testing.assert_close(gold.double(), expected, rtol=0, atol=1e-5)


def test_constant_logp_inputs_are_deterministic():
    args = _args(input_mode="constant", constant_value=0.5, token_value=3)
    inputs = make_operator_inputs("logp", args, torch.float32, torch.device("cpu"))

    assert torch.equal(inputs["logits"], torch.full((1, 2, 17), 0.5))
    assert torch.equal(inputs["token_ids"], torch.full((1, 2), 3, dtype=torch.long))


def test_constant_batch_invariant_logp_inputs_match_operator_contract():
    args = _args(input_mode="constant", constant_value=0.5, token_value=3)
    inputs = make_operator_inputs("batch_invariant_logp", args, torch.float32, torch.device("cpu"))

    assert torch.equal(inputs["logits"], torch.full((1, 2, 17), 0.5))
    assert torch.equal(inputs["target_ids"], torch.full((1, 2), 3, dtype=torch.long))


def test_random_logp_inputs_are_seeded():
    args = _args(input_mode="random", seed=7)
    first = make_operator_inputs("logp", args, torch.float32, torch.device("cpu"))
    second = make_operator_inputs("logp", args, torch.float32, torch.device("cpu"))

    assert torch.equal(first["logits"], second["logits"])
    assert torch.equal(first["token_ids"], second["token_ids"])


@pytest.mark.parametrize("order", tuple(SwiGLUPackedOrder))
@pytest.mark.parametrize("input_mode", ("random", "constant"))
def test_swiglu_packed_case_preserves_operands_and_declares_input_gradient(order, input_mode):
    """Keep seeded operands intact when packing and declare one packed input gradient."""
    args = _args(op="swiglu", input_mode=input_mode)
    separate = make_operator_case(args, torch.float32, torch.device("cpu"))
    args.packed_order = order.value
    packed = make_operator_case(args, torch.float32, torch.device("cpu"))

    assert separate.grad_input_names == ("gate", "up")
    assert packed.grad_input_names == ("packed_input",)
    assert packed.inputs.keys() == {"packed_input", "packed_order"}
    assert packed.inputs["packed_order"] is order
    packed_input = packed.inputs["packed_input"]
    gate, up = separate.inputs["gate"], separate.inputs["up"]
    assert packed_input.shape == (*gate.shape[:-1], 2 * gate.shape[-1])
    assert packed_input.is_contiguous()
    first, second = packed_input.chunk(2, dim=-1)
    if order is SwiGLUPackedOrder.GATE_UP:
        assert torch.equal(first, gate)
        assert torch.equal(second, up)
    else:
        assert torch.equal(first, up)
        assert torch.equal(second, gate)
    shape = "x".join(str(size) for size in packed_input.shape)
    assert packed.name.endswith(f"{shape}-packed-{order.value}")
    assert packed.name != separate.name


@pytest.mark.parametrize("candidate", ("cuda", "ascend"))
def test_swiglu_packed_rejects_candidates_without_packed_support(candidate):
    """Reject CUDA/Ascend wrappers that expose only the separate-input interface."""
    args = _args(op="swiglu", candidate=candidate, packed_order="up_gate")
    with pytest.raises(ValueError, match="packed SwiGLU requires a pytorch or triton candidate"):
        make_candidate(args)


def test_cp_attention_operator_spec_registers_backward_grad_inputs():
    args = _args(op="cp_attention", input_mode="constant", batch=1, seq=2)

    assert "cp_attention" in operator_names()
    case = make_operator_case(args, torch.float32, torch.device("cpu"))
    candidate = make_candidate(argparse.Namespace(**{**vars(args), "candidate": "pytorch"}))

    assert case.op_class == "attention"
    assert case.grad_input_names == ("q", "k", "v")
    assert candidate.name == "pytorch-cp_attention"


def test_constant_linear_logp_inputs_match_operator_contract():
    args = _args(input_mode="constant", constant_value=0.5, token_value=3)
    inputs = make_operator_inputs("linear_logp", args, torch.float32, torch.device("cpu"))

    assert torch.equal(inputs["hidden"], torch.full((1, 2, 128), 0.5))
    assert torch.equal(inputs["lm_head_weight"], torch.full((17, 128), 0.51))
    assert torch.equal(inputs["target_ids"], torch.full((1, 2), 3, dtype=torch.long))
    assert inputs["bias"] is None


def test_constant_embedding_inputs_match_operator_contract():
    args = _args(input_mode="constant", constant_value=0.5, token_value=3)
    inputs = make_operator_inputs("embedding", args, torch.float32, torch.device("cpu"))

    assert torch.equal(inputs["token_ids"], torch.full((1, 2), 3, dtype=torch.long))
    assert inputs["weight"].shape == (17, 128)
    assert inputs["weight"].dtype is torch.float32
    assert torch.equal(inputs["weight"], torch.full((17, 128), 0.5))
    assert operator_shape_name("embedding", args) == "1x2x17x128"


def test_constant_lm_head_inputs_match_operator_contract():
    args = _args(input_mode="constant", constant_value=0.5)
    inputs = make_operator_inputs("lm_head", args, torch.float32, torch.device("cpu"))

    assert inputs["hidden"].shape == (1, 2, 128)
    assert inputs["weight"].shape == (17, 128)
    assert inputs["hidden"].dtype is torch.float32
    assert inputs["weight"].dtype is torch.float32
    assert torch.equal(inputs["hidden"], torch.full((1, 2, 128), 0.5))
    assert torch.equal(inputs["weight"], torch.full((17, 128), 0.51))
    assert inputs["bias"] is None
    assert operator_shape_name("lm_head", args) == "1x2x128x17"


def test_the_harness_eps_defaults_match_the_reference_constants():
    """The two eps live in two files and must not drift apart.

    ``operator_inputs.py`` carries its own ``MUSE_POST_NORM_EPS`` and
    ``MUSE_RMS_NORM_EPS`` rather than importing them, so the harness and the
    operator each hold a copy of a value that comes from the #558 fingerprint.
    Nothing tied them together. They are equal today; if the reference's value were
    corrected and this one were not, the harness would keep validating at an eps the
    model does not use, and every candidate would agree with the gold while all of
    them were measured at the wrong number. Found by reading the file rather than by
    a failure, which is why the check is cheap and the comment is long.
    """
    from rl_engine.reference.norm.fused_add_norm import POST_NORM_EPS, RMS_NORM_EPS
    from rl_engine.validation.operators.operator_inputs import MUSE_POST_NORM_EPS, MUSE_RMS_NORM_EPS

    assert (MUSE_POST_NORM_EPS, MUSE_RMS_NORM_EPS) == (POST_NORM_EPS, RMS_NORM_EPS), (
        f"harness eps {(MUSE_POST_NORM_EPS, MUSE_RMS_NORM_EPS)} against reference "
        f"{(POST_NORM_EPS, RMS_NORM_EPS)}"
    )
    # And the builder actually uses them, rather than naming them and passing
    # something else.
    inputs = make_operator_inputs(
        "fused_post_norm_residual_pre_norm",
        _args(),
        torch.float32,
        torch.device("cpu"),
    )
    assert inputs["post_eps"] == POST_NORM_EPS
    assert inputs["pre_eps"] == RMS_NORM_EPS


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_the_fused_add_norm_gold_is_checked_against_an_independent_recomputation(dtype):
    """The harness's gold for [F1] is the pytorch candidate, so this checks it elsewhere.

    Many specs in ``operator_specs.py`` name the same class as their gold and as their
    ``pytorch`` candidate, and the others get an independent comparison out of it by
    setting ``gold_method="forward_fp32"`` while the candidate is called through
    ``forward``. This operator cannot: ``forward_fp32`` is a different computation
    rather than ``forward`` widened, because the frozen semantics narrow twice and
    ``forward_fp32`` skips both, so the gold is ``forward`` and the ``pytorch`` row
    of the harness compares that method against itself. That row is a tautology and
    saying so is better than implying otherwise.

    What it would miss is a bug in the narrowing, the ``1 + w`` gain or the eps
    pair, which would then only surface as a CUDA or Triton mismatch against a gold
    that is itself wrong. So that is checked here, against an FP64 recomputation
    written out in this file, on the harness's own inputs rather than on shapes
    chosen by a unit test. ``tests/ops/norm/test_fused_add_norm.py`` holds the same
    comparison with negative controls; this is the part that follows the harness.

    The second comparison exists because the first one cannot see the eps. At the
    model's values, 1e-8 and 1e-5 against a mean of squares near 1, swapping them
    moves ``rstd`` by about five parts in a million, which is well inside the
    forward row: measured, the swap leaves this test green. Running the same
    comparison again with 0.5 and 1e-9 makes the two distinguishable, and the swap
    then fails it.
    """
    from rl_engine.reference.norm.fused_add_norm import NativeFusedAddNormOp

    inputs = make_operator_inputs(
        "fused_post_norm_residual_pre_norm",
        _args(input_mode="random", normalized_dim=128, seq=8),
        dtype,
        torch.device("cpu"),
    )
    got_res, got_pre = NativeFusedAddNormOp().forward(
        inputs["hidden"],
        inputs["residual"],
        inputs["post_weight"],
        inputs["pre_weight"],
        post_eps=inputs["post_eps"],
        pre_eps=inputs["pre_eps"],
    )

    # Written out rather than borrowed: mean of squares in FP64, rsqrt, the 1 + w
    # gain, and a cast at each of the two declared narrowing points.
    def norm64(x, weight, eps):
        rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return x * rstd * (1.0 + weight.double())

    hidden64 = inputs["hidden"].double()
    post = norm64(hidden64, inputs["post_weight"], inputs["post_eps"])
    residual_out = (inputs["residual"].double() + post.to(dtype).double()).to(dtype)
    pre_normed = norm64(residual_out.double(), inputs["pre_weight"], inputs["pre_eps"]).to(dtype)

    assert_within("forward_accuracy", dtype, got_res, residual_out.double(), "residual_out: ")
    assert_within("forward_accuracy", dtype, got_pre, pre_normed.double(), "pre_normed: ")

    post_eps, pre_eps = 0.5, 1e-9
    got_res2, got_pre2 = NativeFusedAddNormOp().forward(
        inputs["hidden"],
        inputs["residual"],
        inputs["post_weight"],
        inputs["pre_weight"],
        post_eps=post_eps,
        pre_eps=pre_eps,
    )
    post2 = norm64(hidden64, inputs["post_weight"], post_eps)
    residual_out2 = (inputs["residual"].double() + post2.to(dtype).double()).to(dtype)
    pre_normed2 = norm64(residual_out2.double(), inputs["pre_weight"], pre_eps).to(dtype)
    assert_within(
        "forward_accuracy", dtype, got_res2, residual_out2.double(), "residual_out, wide eps: "
    )
    assert_within(
        "forward_accuracy", dtype, got_pre2, pre_normed2.double(), "pre_normed, wide eps: "
    )

    # Negative controls, in the test rather than in a commit message, because a
    # comparison that cannot fail is the thing this test exists to replace. Each
    # mutation is applied to the recomputation, not to the operator, so the
    # assertion is that the oracle does *not* match a wrong reading of the frozen
    # semantics.
    def missing_offset(x, weight, eps):
        rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return x * rstd * weight.double()  # w, not 1 + w

    wrong_post = missing_offset(hidden64, inputs["post_weight"], inputs["post_eps"])
    wrong_res = (inputs["residual"].double() + wrong_post.to(dtype).double()).to(dtype)
    with pytest.raises(AssertionError):
        assert_within("forward_accuracy", dtype, got_res, wrong_res.double(), "no offset: ")

    swapped_post = norm64(hidden64, inputs["post_weight"], pre_eps)
    swapped_res = (inputs["residual"].double() + swapped_post.to(dtype).double()).to(dtype)
    with pytest.raises(AssertionError):
        assert_within("forward_accuracy", dtype, got_res2, swapped_res.double(), "swapped eps: ")

    # And the builder's own defaults, not only the overrides above, since the point
    # is to follow the harness's inputs wherever they go.
    default_inputs = make_operator_inputs(
        "fused_post_norm_residual_pre_norm", _args(), dtype, torch.device("cpu")
    )
    d_res, d_pre = NativeFusedAddNormOp().forward(
        default_inputs["hidden"],
        default_inputs["residual"],
        default_inputs["post_weight"],
        default_inputs["pre_weight"],
        post_eps=default_inputs["post_eps"],
        pre_eps=default_inputs["pre_eps"],
    )
    d_hidden64 = default_inputs["hidden"].double()
    d_post = norm64(d_hidden64, default_inputs["post_weight"], default_inputs["post_eps"])
    d_residual_out = (default_inputs["residual"].double() + d_post.to(dtype).double()).to(dtype)
    d_pre_normed = norm64(
        d_residual_out.double(), default_inputs["pre_weight"], default_inputs["pre_eps"]
    ).to(dtype)
    assert_within("forward_accuracy", dtype, d_res, d_residual_out.double(), "default shape: ")
    assert_within("forward_accuracy", dtype, d_pre, d_pre_normed.double(), "default shape pre: ")


def test_the_harness_calls_the_gold_method_the_spec_names():
    """``gold_method`` has to be read, not just declared.

    This row is the only spec whose gold is ``forward`` rather than ``forward_fp32``,
    for the reason in that file, and the whole comparison depends on the harness
    honouring it: if it called ``forward_fp32`` anyway, the narrowed candidates would
    be measured against the widened reference, which that spec's own comment puts at
    1.8e-01 on BF16. Asked as a question in review, so it is a test now rather than
    an answer: both gold resolution paths, ``make_operator_case`` here and
    ``load_adapter_gold`` for the gradient adapters, read ``spec.gold_method``.
    """
    import argparse

    from rl_engine.validation.operators.operator_specs import OP_SPECS, make_operator_case

    spec = OP_SPECS["fused_post_norm_residual_pre_norm"]
    assert spec.gold_method == "forward", "this row's gold is forward on purpose"

    args = _args()
    args.op = "fused_post_norm_residual_pre_norm"
    args.candidate = "pytorch"
    case = make_operator_case(args, torch.float32, torch.device("cpu"))
    assert case.gold_fn.__name__ == "forward", (
        f"the harness resolved the gold to {case.gold_fn.__name__}, not the "
        f"{spec.gold_method} the spec names"
    )
    assert type(case.gold_fn.__self__).__name__ == "NativeFusedAddNormOp"
    assert isinstance(args, argparse.Namespace)


@pytest.mark.parametrize("layer", ["local", "global"])
def test_f2_operator_case(layer):
    from rl_engine.validation.operators.op_checks import run_operator_suite

    args = _args(
        op="qknorm_scaled_rope",
        candidate="pytorch",
        batch=2,
        seq=4,
        input_mode="random",
        f2_layer=layer,
    )
    case = make_operator_case(args, torch.bfloat16, torch.device("cpu"))
    assert case.grad_input_names == ("q", "k")
    assert case.inputs["q"].shape == (8, 32, 128)
    assert case.inputs["k"].shape == (8, 2, 128)
    assert case.name.endswith(layer)
    if layer == "local":
        assert case.inputs["positions"].tolist() == [0, 1, 2, 3] * 2
        assert all(t.shape == (4, 64) for t in case.inputs["table"])
    else:
        assert case.inputs["positions"] is case.inputs["table"] is None
    assert all(t.dtype == torch.float64 for t in case.gold_fn(**case.inputs))
    report = run_operator_suite(
        args.op,
        candidates=[make_candidate(args)],
        cases=[case],
        check_grad=True,
        grad_mode="random",
    )
    assert report.passed, report
    for backend in ("cuda", "triton"):
        args.candidate = backend
        assert make_candidate(args).fn.backend == backend


def test_f2_rejects_non_bf16():
    with pytest.raises(ValueError, match="BF16"):
        make_operator_inputs("qknorm_scaled_rope", _args(), torch.float32, torch.device("cpu"))
