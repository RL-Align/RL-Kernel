# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json

import pytest
import torch

from rl_engine.validation.ablation.gemma4_weight_sharing import (
    run_global_k_eq_v_ablation,
    run_tied_weight_ablation,
)

from . import test_gemma4_overlay

gemma_device = test_gemma4_overlay.device


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_global_k_eq_v_alias_and_mapping(gemma_device, dtype):
    hidden = torch.eye(2, device=gemma_device, dtype=dtype, requires_grad=True)
    weight = torch.tensor([[1, 2], [3, 4]], device=gemma_device, dtype=dtype, requires_grad=True)
    dk = torch.eye(2, device=gemma_device, dtype=dtype)
    dv = torch.ones_like(dk)
    with torch.no_grad():
        result = run_global_k_eq_v_ablation(hidden, weight, dk, dv)
    assert result["probe"]["task"] == "ablation_global_k_eq_v"
    assert result["probe"]["row"] == "A2"
    assert result["first_drift"] == "k_weight_grad"
    # Identity hidden gives dW_shared = (dk + dv).T with independent roles dk.T and dv.T.
    assert result["mismatches"] == {
        "k_proj": 0,
        "v_proj": 0,
        "k_weight_grad": 4,
        "v_weight_grad": 2,
    }
    changed = weight.detach().clone()
    changed[0, 0] = 8
    fault = run_global_k_eq_v_ablation(hidden, weight, dk, dv, independent_v_weight=changed)
    assert fault["first_drift"] == "v_proj"
    assert fault["mismatches"]["v_proj"] == 1
    assert hidden.grad is None and weight.grad is None
    assert json.loads(json.dumps(result)) == result


def test_global_k_eq_v_zero_and_one_sided_grads(gemma_device):
    hidden = torch.ones(1, 4, device=gemma_device)
    weight = torch.ones(4 * 512, 4, device=gemma_device)
    zero = torch.zeros(1, weight.size(0), device=gemma_device)
    assert run_global_k_eq_v_ablation(hidden, weight, zero, zero)["first_drift"] is None
    result = run_global_k_eq_v_ablation(hidden, weight, torch.ones_like(zero), zero)
    assert result["first_drift"] == "v_weight_grad"
    assert result["mismatches"]["v_weight_grad"] == weight.numel()


def test_repeated_tokens_and_tied_gradient_order(gemma_device):
    ids = torch.tensor([1, 1], device=gemma_device, dtype=torch.int32)
    weight = torch.zeros((3, 4), device=gemma_device, requires_grad=True)
    weight.grad = torch.ones_like(weight)
    hidden = torch.ones(2, 4, device=gemma_device)
    grad_rows = torch.full_like(hidden, -(2.0**22))
    grad_logits = torch.zeros(2, 3, device=gemma_device)
    grad_logits[0, 1] = 1.0
    prior = torch.full_like(weight, 2.0**24)
    result = run_tied_weight_ablation(ids, weight, hidden, grad_rows, grad_logits, prior_grad=prior)
    assert result["probe"]["task"] == "ablation_tied_weight"
    assert result["probe"]["row"] == "A6"
    # Scale 2 and two occurrences produce -2**24. Adding 1 to the prior first loses it.
    assert result["mismatches"] == {
        "embedding": 0,
        "lm_head": 0,
        "embedding_grad": 4,
        "head_grad": 4,
    }
    assert result["first_drift"] == "embedding_grad"
    order = result["gradient_order"]
    assert order["probe"]["task"] == "ablation_tied_weight"
    assert order["probe"]["row"] == "A7"
    assert order["mismatches"] == {"shared_grad": 4}
    assert order["vs_autograd"]["embedding_first"]["bitwise_equal"]
    assert order["vs_autograd"]["head_first"]["mismatches"] == {"shared_grad": 4}
    assert torch.equal(weight.grad, torch.ones_like(weight))
    assert torch.count_nonzero(weight) == 0
    assert torch.all(prior == 2.0**24)
    assert json.loads(json.dumps(result)) == result


def test_tied_weight_exact_and_one_sided(gemma_device):
    ids = torch.tensor([0, 0, 3], device=gemma_device)
    w = torch.ones(4, 4, device=gemma_device)
    x = torch.ones(3, 4, device=gemma_device)
    zero = torch.zeros_like(x)
    control = run_tied_weight_ablation(ids, w, x, zero, zero)
    assert control["first_drift"] is None and "gradient_order" not in control
    report = run_tied_weight_ablation(ids, w, x, x, zero, prior_grad=w)
    assert report["first_drift"] == "head_grad"
    assert report["mismatches"]["head_grad"] == 8
    assert report["gradient_order"]["first_drift"] is None


def test_bf16_gemma_hidden_width(gemma_device):
    ids = torch.tensor([0, 0, 127], device=gemma_device)
    weight = torch.ones(128, 5376, dtype=torch.bfloat16, device=gemma_device)
    hidden = torch.ones(3, 5376, dtype=weight.dtype, device=gemma_device)
    grad_logits = torch.ones(3, 128, dtype=weight.dtype, device=gemma_device)
    on_gpu = gemma_device.type == "cuda"
    if on_gpu:
        pytest.importorskip("triton")
    result = run_tied_weight_ablation(ids, weight, hidden, hidden, grad_logits, use_triton=on_gpu)
    if on_gpu:
        assert result["operators"] == ["TritonScaledTokenEmbeddingOp", "TritonLMHeadOp"]
    assert result["mismatches"] == {
        "embedding": 0,
        "lm_head": 0,
        "embedding_grad": weight.numel(),
        "head_grad": 2 * 5376,
    }


def test_inference_captures_with_expanded_weights(gemma_device):
    with torch.inference_mode():
        w = torch.ones(1, 8, device=gemma_device).expand(3, 8)
        x = torch.ones(8, 2, device=gemma_device).T
        g = torch.ones(2, 3, device=gemma_device)
        ids = torch.tensor([0, 2], device=gemma_device)
        kv = run_global_k_eq_v_ablation(x, w, g, g)
        tied = run_tied_weight_ablation(ids, w, x, x, g)
        assert kv["first_drift"] == "k_weight_grad"
        assert tied["first_drift"] == "embedding_grad"
        assert not w.requires_grad and not x.requires_grad
        assert torch.is_inference_mode_enabled()


def test_weight_sharing_rejects_bad_inputs():
    x = torch.ones(2, 2)
    ids = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="weight"):
        run_global_k_eq_v_ablation(x, x.T[:, :1], x, x)
    with pytest.raises(ValueError, match="independent_v_weight"):
        run_global_k_eq_v_ablation(x, x, x, x, independent_v_weight=x.half())
    with pytest.raises(ValueError, match="grad_v"):
        run_global_k_eq_v_ablation(x, x, x, x * torch.nan)
    with pytest.raises(ValueError, match="projection gradient"):
        run_tied_weight_ablation(ids, x, x, x, x[:1])
    with pytest.raises(ValueError, match="prior_grad"):
        run_tied_weight_ablation(ids, x, x, x, x, prior_grad=x.half())
    with pytest.raises(ValueError, match="Triton"):
        run_tied_weight_ablation(ids, x, x, x, x, use_triton=True)
    for bad in (ids.float(), ids[None], ids - 1, ids + 1, ids.to("meta")):
        with pytest.raises(ValueError, match="token_ids"):
            run_tied_weight_ablation(bad, x, x, x, x)


@pytest.mark.parametrize(
    "dtype,exponent", [(torch.float32, 24), (torch.bfloat16, 8), (torch.float16, 11)]
)
def test_retied_weight_gemm_rounding(gemma_device, dtype, exponent):
    # One GEMM sees [big+1,-big] rounded to [big,-big]. Split GEMMs produce 0 and 1.
    x = torch.ones(2, 1, device=gemma_device, dtype=dtype)
    w = x[:1]
    k = x.new_tensor([[2**exponent], [-(2**exponent)]])
    v = x.new_tensor([[1.0], [0.0]])
    name = "retied_global_kv_gradient"
    result = run_global_k_eq_v_ablation(x, w, k, v, checks=[name])
    assert list(result["arms"]) == [name] and result["repeat_control"] is None
    arm = result["arms"][name]
    assert arm["probe"]["row"] == "A7"
    assert arm["mismatches"] == {"shared_grad": 1, "shared_grad_fp32": 1}
    exact = run_global_k_eq_v_ablation(x, w, k, torch.zeros_like(v))
    assert exact["arms"][name]["first_drift"] is None
    assert exact["repeat_control"]["bitwise_equal"]


@pytest.mark.parametrize("triton", [False, True])
def test_embedding_order_against_shared_autograd(gemma_device, triton):
    if triton and gemma_device.type != "cuda":
        pytest.skip("requires Triton on a GPU")
    if triton:
        pytest.importorskip("triton")
    ids = torch.tensor([1, 1], device=gemma_device)
    w = torch.zeros(128, 64, device=gemma_device, dtype=torch.bfloat16)
    x = w.new_ones(2, 64)
    g = w.new_zeros(2, 128)
    g[0, 1] = 1
    prior = torch.full_like(w, 2.0**24, dtype=torch.float32)
    r = run_tied_weight_ablation(
        ids,
        w,
        x,
        x * (-(2.0**20)),
        g,
        prior_grad=prior,
        use_triton=triton,
        checks=["shared_gradient_order"],
    )
    assert list(r["arms"]) == ["shared_gradient_order"]
    order = r["gradient_order"]
    assert order["mismatches"] == {"shared_grad": 64}
    assert order["vs_autograd"]["embedding_first"]["mismatches"] == {"shared_grad": 64}
    assert order["vs_autograd"]["head_first"]["bitwise_equal"]


def test_stored_weight_controls_and_runtime_gradients():
    x = torch.eye(2)
    w = torch.ones_like(x)
    ids = torch.arange(2)
    for run, args in [
        (run_global_k_eq_v_ablation, (x, w, x, w)),
        (run_tied_weight_ablation, (ids, w, x, x, w)),
    ]:
        expected = (x + w).T if run is run_global_k_eq_v_ablation else x * 2**0.5 + w
        value = expected.clone()
        for row, side, tag in [
            ("C0", ("baseline", "repartitioned"), ("partition_id", "a", "b")),
            ("C1", ("alone", "batch"), ("batch_size", 1, 2)),
            ("C2", ("prefill", "decode"), ("query_count", 2, 1)),
        ]:
            meta = dict(replay_id="grad", position=1, sample_id=4)
            if row == "C0":
                meta["ownership_id"] = "same"
            pair = {
                s: dict(meta, shared_grad=value.clone(), **{tag[0]: t})
                for s, t in zip(side, tag[1:])
            }
            pair[side[1]]["shared_grad"][1, 0] += 1
            result = run(control_pairs={row: pair})["control_pairs"][row]
            assert result["first_mismatch_index"] == {"shared_grad": [1, 0]}
        clean = run(*args, runtime_outputs={"shared_grad": value})
        assert (
            clean["runtime_outputs"]["bitwise_equal"] and clean["repeat_control"]["bitwise_equal"]
        )
        value[1, 1] += 1
        bad = run(*args, runtime_outputs={"shared_grad": value}, checks=["runtime_outputs"])
        assert not bad["arms"] and bad["runtime_outputs"]["first_mismatch_index"] == {
            "shared_grad": [1, 1]
        }
        with pytest.raises(ValueError):
            run(*args, checks=["C0"])
        with pytest.raises(ValueError, match="subset"):
            run(*args, runtime_outputs={"typo": value})
    with pytest.raises(ValueError, match="shared_gradient_order"):
        run_tied_weight_ablation(ids, w, x, x, w, checks=["shared_gradient_order"])
    with pytest.raises(ValueError, match="backend"):
        run_tied_weight_ablation(ids, w, x, x, w, use_registry=True, use_triton=True)
    assert run_tied_weight_ablation(ids, w, x, x, w, use_registry=True)["repeat_control"][
        "bitwise_equal"
    ]


def test_retie_uses_the_original_mapping_and_separates_add_precision():
    w = torch.ones(1, 1, dtype=torch.bfloat16)
    k = w * 256
    result = run_global_k_eq_v_ablation(w, w, k, w, independent_v_weight=w + 1)
    assert result["first_drift"] == "v_proj"
    # The BF16 add rounds to 256 just like the shared projection. The FP32 sum is 257.
    assert result["arms"]["retied_global_kv_gradient"]["mismatches"] == {
        "shared_grad": 0,
        "shared_grad_fp32": 1,
    }
    assert result["repeat_control"]["bitwise_equal"]


def test_runtime_only_skips_split_gemms(monkeypatch):
    import torch.nn.functional as functional

    linear = functional.linear
    calls = []

    def record(*args):
        calls.append(1)
        return linear(*args)

    monkeypatch.setattr(functional, "linear", record)
    x = torch.eye(2)
    result = run_global_k_eq_v_ablation(
        x, x, x, x, runtime_outputs={"v_proj": x, "k_proj": x}, checks=["runtime_outputs"]
    )
    assert len(calls) == 1 and result["runtime_outputs"]["bitwise_equal"]


def test_fp32_replay_isolates_tf32_through_backward(monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires an NVIDIA GPU")
    x, w = torch.ones(2, 4, device="cuda"), torch.ones(2, 4, device="cuda")
    ids, grad = torch.arange(2, device="cuda"), torch.eye(2, device="cuda")
    original = torch.autograd.grad
    states = []

    def observe(*args, **kwargs):
        states.append(torch.backends.cuda.matmul.allow_tf32)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", observe)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        run_global_k_eq_v_ablation(x, w, grad, grad)
        assert torch.get_float32_matmul_precision() == "high"
        run_tied_weight_ablation(ids, w, x, x, grad)
        assert torch.get_float32_matmul_precision() == "high"
        assert states and not any(states)
        with pytest.raises(ValueError, match="subset"):
            run_global_k_eq_v_ablation(x, w, grad, grad, runtime_outputs={"bad": grad})
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize("missing", ["scaled_token_embedding", "lm_head"])
def test_tied_rejects_wrong_registry_operator(monkeypatch, missing):
    from rl_engine.runtime.registry import kernel_registry

    monkeypatch.delitem(kernel_registry._priority_map["cpu"], missing)
    x = torch.eye(2)
    with pytest.raises(RuntimeError, match=missing):
        run_tied_weight_ablation(torch.arange(2), x, x, x, x, use_registry=True)


def test_tied_runtime_uses_independent_native_operators(monkeypatch):
    from rl_engine.runtime.registry import kernel_registry

    head = kernel_registry.get_op("lm_head", device="cpu")
    forward = head.forward
    monkeypatch.setattr(head, "forward", lambda h, w, **kw: forward(h, w, **kw) + 1)
    x, w = torch.eye(2), torch.ones(2, 2)
    args = (torch.arange(2), w, x, x, w)
    actual = {"lm_head": head(x, w)}
    mixed = run_tied_weight_ablation(*args, use_registry=True, runtime_outputs=actual)
    assert mixed["repeat_control"]["bitwise_equal"]
    check = mixed["runtime_outputs"]
    assert check["mismatches"] == {"lm_head": 4}
    assert check["reference_operators"] == ["NativeScaledTokenEmbeddingOp", "NativeLMHeadOp"]

    def unexpected(*args, **kwargs):
        pytest.fail("a runtime-only comparison should not dispatch the selected backend")

    monkeypatch.setattr(kernel_registry, "get_op", unexpected)
    only = run_tied_weight_ablation(
        *args, runtime_outputs=actual, checks=["runtime_outputs"], use_registry=True
    )
    assert only["runtime_outputs"] == check
