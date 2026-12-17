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
