# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-26 golden against vLLM's own ``topk_softmax`` op, byte for byte (GPU).

Skipped unless CUDA and a vLLM build with ``_moe_C`` are present. The golden
runs on the same device so ``torch.exp`` is libdevice ``expf``, as in
``topkGating``. Pinned arithmetic: ``VLLM_TOPK_SOFTMAX_COMMIT``.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.reference.moe import QWEN4_NUM_EXPERTS, QWEN4_TOP_K, route_topk

E = QWEN4_NUM_EXPERTS
K = QWEN4_TOP_K

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)
try:
    import vllm
    from vllm import _custom_ops as vllm_ops
except ImportError:
    pytest.skip("needs vLLM", allow_module_level=True)

_VLLM = getattr(vllm, "__version__", "unknown")


def _vllm_topk(logits: torch.Tensor, renormalize: bool) -> tuple[torch.Tensor, torch.Tensor]:
    t = logits.shape[0]
    weights = torch.empty(t, K, dtype=torch.float32, device=logits.device)
    ids = torch.empty(t, K, dtype=torch.int32, device=logits.device)
    token_expert = torch.empty(t, K, dtype=torch.int32, device=logits.device)
    vllm_ops.topk_softmax(weights, ids, token_expert, logits.contiguous(), renormalize)
    return weights, ids


def _random(t: int, spread: float, seed: int, dtype: torch.dtype) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(t, E, generator=g) * spread).to(dtype).cuda()


def _near_ties(t: int, seed: int, dtype: torch.dtype) -> torch.Tensor:
    # A coarse grid makes many logits, and so many probabilities, exactly equal.
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(-8, 9, (t, E), generator=g).float() * 0.25).to(dtype).cuda()


def _special(dtype: torch.dtype) -> torch.Tensor:
    rows = torch.zeros(6, E)
    rows[1, 37] = float("inf")
    rows[2, :] = float("-inf")
    rows[2, 200] = 0.0
    rows[3, 5] = float("nan")
    rows[4, :] = float("nan")
    rows[5, ::2] = 40.0
    return rows.to(dtype).cuda()


def _cases(dtype: torch.dtype):
    yield "single", _random(1, 3.0, 0, dtype)
    yield "small-spread", _random(64, 0.5, 1, dtype)
    yield "spread", _random(1000, 3.0, 2, dtype)
    yield "wide-spread", _random(257, 30.0, 3, dtype)
    yield "near-ties", _near_ties(512, 4, dtype)
    yield "all-equal", torch.zeros(7, E, dtype=dtype, device="cuda")
    yield "special", _special(dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("renormalize", [True, False])
def test_matches_vllm_topk_softmax_bitwise(dtype, renormalize):
    for name, logits in _cases(dtype):
        want_w, want_ids = _vllm_topk(logits, renormalize)
        got_w, got_ids = route_topk(logits, K, renormalize=renormalize)
        where = f"{name}, {dtype}, renormalize={renormalize}, vLLM {_VLLM}"
        assert torch.equal(got_ids, want_ids), f"expert ids differ ({where})"
        same_bits = torch.equal(got_w.view(torch.int32), want_w.view(torch.int32))
        assert same_bits, f"weight bits differ ({where})"
