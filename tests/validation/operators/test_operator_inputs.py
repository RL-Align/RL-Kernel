# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import argparse

import pytest
import torch

from rl_engine.contracts.operators.activation import SwiGLUPackedOrder
from rl_engine.validation.operators.op_checks import run_operator_suite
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


def test_video_input_projection_contract_and_logical_keys():
    args = _args(batch=2, seq=3)
    inputs = make_operator_inputs(
        "video_input_projection_fp32", args, torch.float32, torch.device("cpu")
    )
    assert inputs["x"].shape == (2, 3, 96)
    assert inputs["weight"].shape == (5376, 96)
    assert inputs["bias"].shape == (5376,)
    assert inputs["logical_keys"].tolist() == [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
    assert operator_shape_name("video_input_projection_fp32", args) == "2x3x96x5376"
    with pytest.raises(TypeError, match="FP32"):
        make_operator_inputs(
            "video_input_projection_fp32", args, torch.bfloat16, torch.device("cpu")
        )


def test_video_output_projection_contract_and_logical_keys():
    args = _args(batch=2, seq=3)
    inputs = make_operator_inputs(
        "video_output_projection_fp32", args, torch.float32, torch.device("cpu")
    )
    assert inputs["x"].shape == (2, 3, 5376)
    assert inputs["weight"].shape == (96, 5376)
    assert inputs["bias"].shape == (96,)
    assert inputs["logical_keys"].tolist() == [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
    assert operator_shape_name("video_output_projection_fp32", args) == "2x3x5376x96"
    with pytest.raises(TypeError, match="FP32"):
        make_operator_inputs(
            "video_output_projection_fp32", args, torch.bfloat16, torch.device("cpu")
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_random_packed_index_copy_inputs_are_seeded_and_valid(dtype):
    args = _args(input_mode="random", batch=2, seq=11, normalized_dim=17, seed=420)
    device = torch.device("cpu")
    first = make_operator_inputs("packed_index_copy", args, dtype, device)
    repeated = make_operator_inputs("packed_index_copy", args, dtype, device)
    assert isinstance(first["sequence_length"], int)
    assert first["sequence_length"] == repeated["sequence_length"]
    indices = []
    for modality in ("text", "video", "audio"):
        source, positions = first[modality], first[f"{modality}_indices"]
        assert torch.equal(source, repeated[modality])
        assert torch.equal(positions, repeated[f"{modality}_indices"])
        assert source.ndim == 3 and source.shape[0] == args.batch
        assert source.shape[2] == args.normalized_dim and source.dtype == dtype
        assert source.device == device and source.is_contiguous()
        assert positions.ndim == 1 and positions.numel() == source.shape[1]
        assert positions.dtype == torch.int64 and positions.device == device
        assert positions.is_contiguous()
        indices.append(positions)
    packed_indices = torch.cat(indices)
    assert packed_indices.unique().numel() == packed_indices.numel()
    assert ((packed_indices >= 0) & (packed_indices < first["sequence_length"])).all()
    assert 0 < packed_indices.numel() < first["sequence_length"]

    args.seed += 1
    changed = make_operator_inputs("packed_index_copy", args, dtype, device)
    for modality in ("text", "video", "audio"):
        assert not torch.equal(first[modality], changed[modality])


@pytest.mark.parametrize("shape,dim", [((2, 7, 32), 1), ((7, 32), 0), ((7, 4, 8), 0), ((2, 7), -1)])
def test_index_select_validation_entry(shape, dim):
    """Run WS1 through the public API using the supplied axis and unsorted indices."""
    from rl_engine.validation.operators.op_checks import run_operator_suite

    args = _args(
        op="index_select",
        candidate="pytorch",
        select_shape=shape,
        select_dim=dim,
        input_mode="random",
    )
    inputs = make_operator_inputs("index_select", args, torch.float32, torch.device("cpu"))
    assert inputs["x"].shape == shape
    assert inputs["dim"] == dim
    assert inputs["unique_indices"] is True
    assert inputs["index"].tolist() == [6, 4, 2, 0]
    assert operator_shape_name("index_select", args) == f"{'x'.join(map(str, shape))}-dim{dim}"
    report = run_operator_suite(
        "index_select",
        candidates=[make_candidate(args)],
        cases=[make_operator_case(args, torch.float32, torch.device("cpu"))],
        check_grad=True,
    )
    assert report.passed


@pytest.mark.parametrize(
    "op_name",
    [
        "rms_norm",
        "qk_norm",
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_random_conditioning_noise_mix_inputs_are_seeded_and_per_sample(dtype):
    args = _args(input_mode="random", batch=8, seed=420)
    first = make_operator_inputs("conditioning_noise_mix", args, dtype, torch.device("cpu"))
    repeated = make_operator_inputs("conditioning_noise_mix", args, dtype, torch.device("cpu"))
    for name in first:
        assert torch.equal(first[name], repeated[name])

    timestep = first["timestep"]
    assert timestep.shape == (args.batch,)
    assert timestep.dtype == dtype
    assert torch.isfinite(timestep).all()
    assert ((timestep >= 0) & (timestep <= 1)).all()
    assert timestep.unique().numel() > 1

    args.seed += 1
    changed = make_operator_inputs("conditioning_noise_mix", args, dtype, torch.device("cpu"))
    assert not torch.equal(timestep, changed["timestep"])


def test_cp_attention_operator_spec_registers_backward_grad_inputs():
    args = _args(op="cp_attention", input_mode="constant", batch=1, seq=2)

    assert "cp_attention" in operator_names()
    case = make_operator_case(args, torch.float32, torch.device("cpu"))
    candidate = make_candidate(argparse.Namespace(**{**vars(args), "candidate": "pytorch"}))

    assert case.op_class == "attention"
    assert case.grad_input_names == ("q", "k", "v")
    assert candidate.name == "pytorch-cp_attention"


@pytest.mark.parametrize(
    ("dtype", "expected_sum"), [(torch.bfloat16, 389 / 512), (torch.float32, 1549 / 2048)]
)
def test_h3_mm_rope_checker_uses_forward_fp32(dtype, expected_sum):
    from rl_engine.validation.models.h3_provider import provider_apply_rotary

    args = _args(op="h3_mm_rope_3axis_partial", candidate="pytorch", n_heads=14)
    case = make_operator_case(args, dtype, torch.device("cpu"))
    candidate = make_candidate(args)
    x, cos, sin = (case.inputs[name] for name in ("x", "cos", "sin"))
    assert x.shape == (1, 2, 14, 128) and x.dtype == dtype
    assert cos.shape == sin.shape == (2, 96)
    assert cos.dtype == sin.dtype == torch.float32
    assert not cos.requires_grad and not sin.requires_grad
    assert case.grad_input_names == ("x",)
    assert operator_shape_name(args.op, args) == "1x2x14x128"

    # In BF16 the direct product rounds to 388/512. Adding 1/512 in FP32
    # distinguishes the reference's pre-store sum from the provider's stored output.
    x[0, 0, 0, 0], x[0, 0, 0, 48] = 1.5, -1.0
    cos[0, 0], sin[0, 0] = 515 / 1024, 1 / 512
    output = case.gold_fn(**case.inputs)
    assert output.dtype == torch.float32
    assert case.name == f"h3_mm_rope_3axis_partial-{dtype}-1x2x14x128"
    assert output[0, 0, 0, 0].item() == expected_sum
    provider = provider_apply_rotary(x, cos, sin)
    assert torch.equal(output.to(dtype), provider)
    assert torch.equal(candidate.fn(**case.inputs), provider)
    report = run_operator_suite(args.op, candidates=[candidate], cases=[case], check_grad=True)
    assert report.passed, report.to_dict()
    assert {entry.judgment for entry in report.candidates[0].cases[0].outputs} == {
        "forward_accuracy",
        "gradient_accuracy",
    }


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
