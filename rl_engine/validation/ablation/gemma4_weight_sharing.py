# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-device Gemma 4 probes for shared projection and embedding parameters."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.reference.embedding.lm_head import NativeLMHeadOp
from rl_engine.reference.embedding.scaled_embedding import NativeScaledTokenEmbeddingOp
from rl_engine.validation.ablation._gemma4_replay import (
    FLOATS,
    Capture,
    ControlPairs,
    Outputs,
    Schema,
    compare,
    dimension,
    plan,
    reference,
)
from rl_engine.validation.ablation.gemma4_overlay import compare_gemma4_boundaries


def _matrix(
    name: str, x: Tensor, like: Tensor, shape: tuple[int, ...], *, dtype: torch.dtype | None = None
) -> None:
    expected = like.dtype if dtype is None else dtype
    if (
        not isinstance(x, Tensor)
        or x.shape != shape
        or x.dtype != expected
        or x.device != like.device
        or x.layout != torch.strided
        or not bool(torch.isfinite(x).all())
    ):
        raise ValueError(f"{name} must be finite with shape {shape}, {expected} on {like.device}")


def _check_projection(hidden: Tensor, weight: Tensor, grad: Tensor) -> None:
    if (
        not isinstance(hidden, Tensor)
        or not isinstance(weight, Tensor)
        or hidden.ndim != 2
        or weight.ndim != 2
        or not hidden.numel()
        or not weight.numel()
        or hidden.device.type not in ("cpu", "cuda")
        or hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError("expected real nonempty [tokens, hidden] and [rows, hidden] matrices")
    _matrix("hidden", hidden, hidden, hidden.shape)
    _matrix("weight", weight, hidden, (weight.size(0), hidden.size(1)))
    _matrix("projection gradient", grad, hidden, (hidden.size(0), weight.size(0)))


@contextmanager
def _replay_math(device: torch.device) -> Iterator[None]:
    """Keep the same FP32 policy through forward and weight backward."""
    previous = torch.get_float32_matmul_precision()
    change = device.type == "cuda" and previous != "highest"
    if change:
        torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            yield
    finally:
        if change:
            torch.set_float32_matmul_precision(previous)


def _replay(x: Tensor) -> Tensor:
    # Autograd may need to save captures made during inference. Keep both arms
    # contiguous so untying an expanded or strided table cannot change the layout.
    if x.is_inference():
        return x.clone(memory_format=torch.contiguous_format)
    return x.detach().contiguous()


_SPLIT = "independent_global_v_projection"
_RETIED = "retied_global_kv_gradient"
_UNTIED = "untied_lm_head"
_ORDER = "shared_gradient_order"


def _kv_schema(c: Capture) -> Schema:
    width = dimension(c, "shared_grad", 0) or dimension(c, "k_proj", 1)
    return {
        "k_proj": ((1, width), FLOATS),
        "v_proj": ((1, width), FLOATS),
        "shared_grad": ((width, None), FLOATS),
    }


def _tied_schema(c: Capture) -> Schema:
    vocab = dimension(c, "shared_grad", 0)
    width = dimension(c, "shared_grad", 1)
    return {
        "embedding": ((1, width), FLOATS),
        "lm_head": ((1, vocab), FLOATS),
        "shared_grad": ((vocab, width), FLOATS),
    }


@torch.inference_mode(False)
def run_global_k_eq_v_ablation(
    hidden: Tensor | None = None,
    kv_weight: Tensor | None = None,
    grad_k: Tensor | None = None,
    grad_v: Tensor | None = None,
    *,
    independent_v_weight: Tensor | None = None,
    runtime_outputs: Outputs | None = None,
    control_pairs: ControlPairs | None = None,
    checks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Replay the raw shared projection before K/V norms and K-only RoPE.

    Compare split roles (A2) and the rounding of re-tied gradients (A7).
    For external runs, supply k_proj, v_proj and/or shared_grad.
    """
    report, selected = plan(
        (hidden, kv_weight, grad_k, grad_v),
        {_SPLIT, _RETIED},
        _kv_schema,
        runtime_outputs,
        control_pairs,
        checks,
        local_options=independent_v_weight is not None,
    )
    if not selected:
        return report
    assert (
        hidden is not None and kv_weight is not None and grad_k is not None and grad_v is not None
    )
    _check_projection(hidden, kv_weight, grad_k)
    _matrix("grad_v", grad_v, grad_k, grad_k.shape)
    if independent_v_weight is not None:
        _matrix("independent_v_weight", independent_v_weight, kv_weight, kv_weight.shape)
    inputs = _replay(hidden)
    shared = _replay(kv_weight).requires_grad_()
    gradients = (_replay(grad_k), _replay(grad_v))

    def tied() -> dict[str, Tensor]:
        kv = F.linear(inputs, shared)
        (grad,) = torch.autograd.grad((kv, kv), shared, gradients)
        return {"k_proj": kv, "v_proj": kv, "shared_grad": grad}

    with _replay_math(hidden.device):
        base = reference(report, selected, tied, runtime_outputs)
        if not selected & {_SPLIT, _RETIED}:
            return report
        k_weight = shared.detach().requires_grad_()
        # A changed V mapping belongs only to A2. A7 always starts with identical weights.
        v_weight = shared.detach().clone().requires_grad_()
        k, v = F.linear(inputs, k_weight), F.linear(inputs, v_weight)
        dk, dv = torch.autograd.grad((k, v), (k_weight, v_weight), gradients)
        if _SPLIT in selected and independent_v_weight is not None:
            v = F.linear(inputs, _replay(independent_v_weight))

    grad = base["shared_grad"]
    arms = report["arms"]
    if _SPLIT in selected:
        arms[_SPLIT] = compare_gemma4_boundaries(
            _SPLIT,
            {
                "k_proj": base["k_proj"],
                "v_proj": base["v_proj"],
                "k_weight_grad": grad,
                "v_weight_grad": grad,
            },
            {"k_proj": k, "v_proj": v, "k_weight_grad": dk, "v_weight_grad": dv},
        )
        report.update(arms[_SPLIT])  # Preserve the original single-probe fields.
    if _RETIED in selected:
        # Casting after each GEMM preserves its rounding. Only the add changes precision.
        arms[_RETIED] = compare_gemma4_boundaries(
            _RETIED,
            {"shared_grad": grad, "shared_grad_fp32": grad.float()},
            {"shared_grad": dk + dv, "shared_grad_fp32": dk.float() + dv.float()},
        )
    return report


def _operators(weight: Tensor, use_triton: bool, use_registry: bool) -> tuple[Any, Any]:
    if use_registry:
        from rl_engine.runtime.provenance.identity import stable_operator_path
        from rl_engine.runtime.registry import kernel_registry
        from rl_engine.validation.operators.operator_specs import OP_SPECS

        def checked(name: str) -> Any:
            op = kernel_registry.get_op(name, device=weight.device)
            if stable_operator_path(op) not in OP_SPECS[name].candidate_paths.values():
                raise RuntimeError(f"Unexpected backend for {name}: {type(op).__name__}")
            return op

        return checked("scaled_token_embedding"), checked("lm_head")
    if not use_triton:
        return NativeScaledTokenEmbeddingOp(), NativeLMHeadOp()
    if weight.device.type != "cuda" or weight.dtype != torch.bfloat16:
        raise ValueError("the Triton pair requires BF16 on CUDA or ROCm")
    from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp
    from rl_engine.backends.shared.triton.embedding.scaled_embedding import (
        TritonScaledTokenEmbeddingOp,
    )

    return TritonScaledTokenEmbeddingOp(), TritonLMHeadOp()


@torch.inference_mode(False)
def run_tied_weight_ablation(
    token_ids: Tensor | None = None,
    weight: Tensor | None = None,
    hidden: Tensor | None = None,
    grad_embedding: Tensor | None = None,
    grad_logits: Tensor | None = None,
    *,
    prior_grad: Tensor | None = None,
    use_triton: bool = False,
    use_registry: bool = False,
    runtime_outputs: Outputs | None = None,
    control_pairs: ControlPairs | None = None,
    checks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare tied/untied gradients and optional FP32 accumulation orders.

    Supply embedding, lm_head or shared_grad in runtime_outputs. The latter
    is autograd's parameter gradient before adding an optional prior_grad.
    Runtime captures always use native references, even with a different local backend.
    """
    if (
        type(use_registry) is not bool
        or type(use_triton) is not bool
        or (use_registry and use_triton)
    ):
        raise ValueError("choose at most one boolean backend option: use_triton or use_registry")
    probes = {_UNTIED}
    if prior_grad is not None:
        probes.add(_ORDER)
    report, selected = plan(
        (token_ids, weight, hidden, grad_embedding, grad_logits),
        probes,
        _tied_schema,
        runtime_outputs,
        control_pairs,
        checks,
        local_options=use_triton or use_registry or prior_grad is not None,
    )
    if not selected:
        return report
    assert token_ids is not None and weight is not None and hidden is not None
    assert grad_embedding is not None and grad_logits is not None
    _check_projection(hidden, weight, grad_logits)
    _matrix("grad_embedding", grad_embedding, hidden, hidden.shape)
    if (
        not isinstance(token_ids, Tensor)
        or token_ids.shape != hidden.shape[:1]
        or token_ids.device != weight.device
        or token_ids.layout != torch.strided
        or token_ids.dtype not in (torch.int32, torch.int64)
        or bool(((token_ids < 0) | (token_ids >= weight.size(0))).any())
    ):
        raise ValueError("token_ids must be valid integer vocabulary indices for each token")
    if prior_grad is not None:
        _matrix("prior_grad", prior_grad, weight, weight.shape, dtype=torch.float32)

    experiments = selected - {"runtime_outputs"}
    if experiments:
        embedding, head = _operators(weight, use_triton, use_registry)
    else:
        embedding, head = NativeScaledTokenEmbeddingOp(), NativeLMHeadOp()
    report["operators"] = [type(embedding).__name__, type(head).__name__]
    scale = math.sqrt(weight.size(1))
    ids, inputs = _replay(token_ids), _replay(hidden)
    shared = _replay(weight).requires_grad_()
    gradients = (_replay(grad_embedding), _replay(grad_logits))

    def tied(embed: Any = embedding, project: Any = head) -> dict[str, Tensor]:
        rows, logits = embed(ids, shared, scale), project(inputs, shared)
        (grad,) = torch.autograd.grad((rows, logits), shared, gradients)
        return {"embedding": rows, "lm_head": logits, "shared_grad": grad}

    with _replay_math(weight.device):
        # A selected backend may be the very implementation that produced the capture.
        if "runtime_outputs" in selected and experiments and (use_triton or use_registry):
            assert runtime_outputs is not None
            report["runtime_outputs"] = compare(
                tied(NativeScaledTokenEmbeddingOp(), NativeLMHeadOp()), runtime_outputs
            )
            selected = experiments
        base = reference(report, selected, tied, runtime_outputs)
        if report["runtime_outputs"] is not None:
            report["runtime_outputs"]["reference_operators"] = [
                NativeScaledTokenEmbeddingOp.__name__,
                NativeLMHeadOp.__name__,
            ]
        if not selected & {_UNTIED, _ORDER}:
            return report
        table = shared.detach().requires_grad_()
        output = shared.detach().clone().requires_grad_()
        rows, logits = embedding(ids, table, scale), head(inputs, output)
        d_table, d_head = torch.autograd.grad((rows, logits), (table, output), gradients)

    grad = base["shared_grad"]
    arms = report["arms"]
    if _UNTIED in selected:
        arms[_UNTIED] = compare_gemma4_boundaries(
            _UNTIED,
            {
                "embedding": base["embedding"],
                "lm_head": base["lm_head"],
                "embedding_grad": grad,
                "head_grad": grad,
            },
            {"embedding": rows, "lm_head": logits, "embedding_grad": d_table, "head_grad": d_head},
        )
        report.update(arms[_UNTIED])
    if _ORDER in selected:
        assert prior_grad is not None
        prior = prior_grad.detach()
        table_first = {"shared_grad": (prior + d_table.float()) + d_head.float()}
        head_first = {"shared_grad": (prior + d_head.float()) + d_table.float()}
        actual = {"shared_grad": prior + grad.float()}
        order = compare_gemma4_boundaries(_ORDER, table_first, head_first)
        order["vs_autograd"] = {
            "embedding_first": compare(actual, table_first),
            "head_first": compare(actual, head_first),
        }
        arms[_ORDER] = report["gradient_order"] = order
    return report
