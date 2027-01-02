# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import os
from importlib.util import find_spec

import pytest
import torch

from rl_engine.backends.cuda.attention.flash_attn import (
    _FA4_API_SOURCES,
    StrictFlashAttention4Core,
    StrictFlashAttentionUnavailable,
)
from rl_engine.contracts.numerical import load_contract, resolve_tolerance


def require_packed_core(*, gqa=False):
    """Skip missing optional providers, but surface broken installations and kernel errors."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    for module in _FA4_API_SOURCES:
        try:
            if find_spec(module) is not None:
                break
        except ModuleNotFoundError as exc:
            if not module.startswith(f"{exc.name}."):
                raise
    else:
        pytest.skip("requires a FlashAttention CuTe provider")
    core = StrictFlashAttention4Core()
    if gqa:
        try:
            core._packed_backward_fold(core.api_source)
        except StrictFlashAttentionUnavailable as exc:
            if os.environ.get("RL_KERNEL_REQUIRE_PACKED_GQA") == "1":
                raise
            pytest.skip(str(exc))
    return core


def check_accuracy(actual, reference):
    contract = load_contract()
    for i, (x, y) in enumerate(zip(actual, reference, strict=True)):
        tol = resolve_tolerance(
            contract,
            judgment="gradient_accuracy" if i else "forward_accuracy",
            op_class="attention",
            dtype="bfloat16",
        )
        assert x.dtype == torch.bfloat16 and torch.isfinite(x).all()
        torch.testing.assert_close(x.double(), y, atol=tol.atol, rtol=tol.rtol)


def check_packed(call, *, heads, kv_heads, lengths, prefix=(), causal=False, seed=1475):
    """Check THD outputs and every input gradient against independent per-sample attention."""
    torch.manual_seed(seed)

    def rand(n, h):
        return torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16)

    # Stand in for a prefix producer. Recompute from the same hidden states
    # during training and read a separate snapshot during cached execution.
    hidden = [rand(n, kv_heads) for n in prefix]

    def produce(i):
        return [hidden[i].roll(1, -1), hidden[i].flip(-1)]

    stored = [produce(i) for i in range(len(prefix))]
    samples = []
    for n in lengths:
        sample = [rand(n, heads), rand(n, kv_heads), rand(n, kv_heads)]
        samples.append(sample)
    dy = [rand(n, heads) for n in lengths]

    def run(indices, *, reference=False, cached=False):
        batch = [
            [
                x.detach().to(torch.float64 if reference else torch.bfloat16).requires_grad_()
                for x in samples[i] + ((stored[i] if cached else produce(i)) if prefix else [])
            ]
            for i in indices
        ]
        if reference:
            # Limit temporary FP64 scores to a slice of the query axis. Keep the
            # full key axis and sum partial KV gradients in FP64.
            results = []
            for index, row in zip(indices, batch, strict=True):
                outputs = []
                grads = [torch.zeros_like(x) for x in row]
                for start in range(0, len(row[0]), 256):
                    q, k, v, *prior = row
                    if prior:
                        k = torch.cat([prior[0], k])
                        v = torch.cat([prior[1], v])
                    if heads != kv_heads:
                        k, v = [x.repeat_interleave(heads // kv_heads, 1) for x in (k, v)]
                    stop = start + 256
                    scores = q[start:stop].transpose(0, 1) @ k.permute(1, 2, 0) / 128**0.5
                    if causal:
                        scores = scores.masked_fill(
                            torch.ones_like(scores, dtype=torch.bool).triu(start + 1), -torch.inf
                        )
                    out = (scores.softmax(-1) @ v.transpose(0, 1)).transpose(0, 1)
                    outputs.append(out.detach())
                    for total, grad in zip(
                        grads,
                        torch.autograd.grad(out, row, dy[index][start:stop].double()),
                        strict=True,
                    ):
                        total.add_(grad)
                results.append((torch.cat(outputs), *grads))
            return tuple(torch.cat(xs) for xs in zip(*results, strict=True))
        out = call(batch)
        inputs = [t for row in batch for t in row]
        grads = torch.autograd.grad(out, inputs, torch.cat([dy[i] for i in indices]).to(out.dtype))
        width = len(batch[0])
        return (out.detach(), *(torch.cat(grads[j::width]) for j in range(width)))

    def exact(a, b):
        for x, y in zip(a, b, strict=True):
            assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))

    indices = range(len(samples))
    result = run(indices)
    check_accuracy(result, run(indices, reference=True))
    exact(result, run(indices))
    exact(result, tuple(torch.cat(xs) for xs in zip(*(run([i]) for i in indices), strict=True)))
    if prefix:
        exact(result, run(indices, cached=True))
