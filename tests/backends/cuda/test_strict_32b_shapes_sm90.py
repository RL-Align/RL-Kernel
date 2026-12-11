# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict SM90 kernels at Qwen3-32B per-rank shapes: rollout rows = training rows (#872 T24).

Rollout computes a few rows at a time (decode batch, prefill chunk); training computes
the same rows inside one packed batch. Strict needs both bitwise equal, so each kernel
must be batch-invariant at the shapes it runs. Qwen3-8B TP4 shapes run as controls next
to the Qwen3-32B TP4 (and TP8 head) shapes, so an 8B pass with a 32B fail points at the
shape, not the environment.

* GEMM: ``DetGemmOp.linear`` for the q/k/v, o, gate/up and down projections, both
  strict backends (cuBLASLt no-split-K needs ``CUBLAS_WORKSPACE_CONFIG=:16:8`` and
  ``CUBLASLT_WORKSPACE_SIZE=1`` at process start).
* RoPE: ``RoPESM90Op`` with 16 / 8 / 2 / 1 heads per rank (8B TP4: 8 / 2; 32B TP4:
  16 / 2; 32B TP8: 8 / 1), decode token, prefill chunk and batch row vs the full
  training sequence.
* Linear logp: ``sm90_deterministic_linear_logp`` with hidden 5,120 over the TP4 vocab
  shard and the full vocab; rollout entry (``return_logits=True``, few rows) vs training
  entry (packed rows).
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] != 9,
    reason="strict SM90 kernels",
)

# Weight [N, K] per rank at TP4. 8B: 32/8 heads, hidden 4,096, intermediate 12,288.
# 32B: 64/8 heads, hidden 5,120, intermediate 25,600. head_dim 128 for both.
_GEMM_SHAPES = {
    "8b-qkv": (1536, 4096),
    "8b-o": (4096, 1024),
    "8b-gate_up": (6144, 4096),
    "8b-down": (4096, 3072),
    "32b-qkv": (2560, 5120),
    "32b-o": (5120, 2048),
    "32b-gate_up": (12800, 5120),
    "32b-down": (5120, 6400),
}
_TRAIN_ROWS = 2048
_OFFSET = 37  # rollout rows start inside the training batch, not at row 0
_THETA = 1_000_000.0
_VOCAB = 151936


def _bits(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    return x.view(torch.int16) if x.element_size() == 2 else x.view(torch.int32)


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor, what: str) -> None:
    assert actual.shape == expected.shape, what
    diff = (actual.float() - expected.float()).abs().max().item()
    assert torch.equal(_bits(actual), _bits(expected)), f"{what}: max|diff| {diff:.3e}"


@pytest.mark.parametrize("rows", [1, 4, 64, 513])
@pytest.mark.parametrize("backend", ["cublaslt_nosplitk", "sm90"])
@pytest.mark.parametrize("shape", list(_GEMM_SHAPES), ids=str)
def test_gemm_rollout_rows_match_training_rows(shape, backend, rows, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", backend)
    from rl_engine.backends.cuda.gemm.det_gemm import DetGemmOp, det_gemm_backend

    assert det_gemm_backend() == backend
    n, k = _GEMM_SHAPES[shape]
    gen = torch.Generator(device="cuda").manual_seed(n + k + rows)
    x = torch.randn(_TRAIN_ROWS, k, device="cuda", dtype=torch.bfloat16, generator=gen)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=gen) * k**-0.5
    op = DetGemmOp()
    with torch.no_grad():
        train = op.linear(x, w)
        rollout = op.linear(x[_OFFSET : _OFFSET + rows].clone(), w)
    _assert_bitwise(rollout, train[_OFFSET : _OFFSET + rows], f"{shape} {backend} rows={rows}")


@pytest.mark.parametrize("part", ["decode", "chunk", "batch"])
@pytest.mark.parametrize("length", [513, 4097])
@pytest.mark.parametrize("heads", [1, 2, 8, 16], ids=lambda h: f"h{h}")
def test_rope_rollout_rows_match_training_rows(heads, length, part):
    from rl_engine.backends.cuda.rope.rope import RoPESM90Op

    op = RoPESM90Op()
    gen = torch.Generator(device="cuda").manual_seed(heads * length)
    if part == "batch":
        # [B, H, S, D] with [B, S] positions: one sequence of a training batch of 4.
        x = torch.randn(4, heads, length, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
        pos = torch.arange(length, device="cuda").expand(4, length) + torch.tensor(
            [[0], [3], [11], [29]], device="cuda"
        )
        train = op.forward(x, pos, theta=_THETA)
        rollout = op.forward(x[2:3].clone(), pos[2:3].clone(), theta=_THETA)
        _assert_bitwise(rollout, train[2:3], f"rope h{heads} L{length} batch")
        return
    # [H, S, D] with [S] positions: training sequence vs decode token / prefill chunk.
    x = torch.randn(heads, length, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
    pos = torch.arange(length, device="cuda")
    train = op.forward(x, pos, theta=_THETA)
    lo, hi = (length - 1, length) if part == "decode" else (100, 100 + 256)
    rollout = op.forward(x[:, lo:hi].clone(), pos[lo:hi].clone(), theta=_THETA)
    _assert_bitwise(rollout, train[:, lo:hi], f"rope h{heads} L{length} {part}")


@pytest.mark.parametrize("rows", [1, 4, 64])
@pytest.mark.parametrize("vocab", [_VOCAB // 4, _VOCAB], ids=lambda v: f"v{v}")
@pytest.mark.parametrize("hidden", [4096, 5120], ids=lambda h: f"k{h}")
def test_linear_logp_rollout_rows_match_training_rows(hidden, vocab, rows):
    from rl_engine.backends.cuda.logprob.linear_logp import sm90_deterministic_linear_logp

    gen = torch.Generator(device="cuda").manual_seed(hidden + vocab + rows)
    h = torch.randn(1024, hidden, device="cuda", dtype=torch.bfloat16, generator=gen)
    w = torch.randn(vocab, hidden, device="cuda", dtype=torch.bfloat16, generator=gen)
    w = (w * hidden**-0.5).to(torch.bfloat16)
    target = torch.randint(0, vocab, (1024,), device="cuda", generator=gen)
    with torch.no_grad():
        train = sm90_deterministic_linear_logp(h, w, target)
        rollout = sm90_deterministic_linear_logp(
            h[_OFFSET : _OFFSET + rows].clone(),
            w,
            target[_OFFSET : _OFFSET + rows].clone(),
            return_logits=True,
        )
    what = f"logp k{hidden} v{vocab} rows={rows}"
    _assert_bitwise(rollout[0], train[0][_OFFSET : _OFFSET + rows], what + " logp")
    _assert_bitwise(rollout[1], train[1][_OFFSET : _OFFSET + rows], what + " lse")
