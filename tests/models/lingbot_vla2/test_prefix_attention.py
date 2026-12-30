# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Prefix attention of LingBot-VLA 2.0 (RFC #1539 row 16)."""

from __future__ import annotations

from typing import NamedTuple

import pytest
import torch

from rl_engine.models.lingbot_vla2 import prefix_attention as module
from rl_engine.models.lingbot_vla2.prefix_attention import prefix_attention
from tests.models.lingbot_vla2.test_action_attention import (
    BF16,
    FP32,
    IMAGE,
    KV_HEADS,
    PREFIX,
    QUERY_HEADS,
    SECOND_CAMERA,
    TEXT,
    WIDTH,
    needs_kernel,
    same_bytes,
    within,
)


class Case(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    valid: torch.Tensor

    def samples(self, rows) -> Case:
        return Case(*(t[rows] for t in self))


def make_case(seed: int, batch: int, missing_camera: bool = False) -> Case:
    generator = torch.Generator("cuda").manual_seed(seed)

    def randn(heads, scale=1.0):
        shape = (batch, heads, PREFIX, WIDTH)
        return torch.randn(shape, device="cuda", generator=generator) * scale

    text_lengths = 10 + 3 * torch.arange(batch, device="cuda")[:, None]
    valid = torch.ones(batch, PREFIX, dtype=torch.bool, device="cuda")
    valid[:, IMAGE : IMAGE + TEXT] = torch.arange(TEXT, device="cuda") < text_lengths
    if missing_camera:
        valid[:, SECOND_CAMERA] = False
    return Case(randn(QUERY_HEADS), randn(KV_HEADS), randn(KV_HEADS, 8), valid)


def run(case: Case, output_dtype: torch.dtype = FP32) -> torch.Tensor:
    return prefix_attention(*case, output_dtype=output_dtype)


def token_rows(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2)[valid]


def upstream_mask(valid: torch.Tensor, causal: bool = True) -> torch.Tensor:
    """``embed_prefix`` and ``make_att_2d_masks`` of RLinf/lingbot-vla-v2 at c1a56c5968d3."""
    cumsum = torch.full(valid.shape, causal, device=valid.device).cumsum(dim=1)
    pad = valid[:, None, :] & valid[:, :, None]
    return (cumsum[:, None, :] <= cumsum[:, :, None]) & pad


def fp64_reference(case: Case, mask: torch.Tensor, head_shift: int = 0) -> torch.Tensor:
    k, v = (
        t.double().roll(head_shift, 1).repeat_interleave(QUERY_HEADS // KV_HEADS, 1)
        for t in (case.k, case.v)
    )
    scores = (case.q.double() @ k.transpose(-1, -2)) * WIDTH**-0.5
    out = scores.masked_fill(~mask[:, None], float("-inf")).softmax(-1) @ v
    return token_rows(out, case.valid)


@needs_kernel
@pytest.mark.parametrize("dtype", [FP32, BF16])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_fp64_reference(seed, dtype):
    case = make_case(seed, batch=3)
    mask = upstream_mask(case.valid)
    expected = fp64_reference(case, mask)
    out = run(case, dtype)

    assert out.dtype == dtype
    assert not out.transpose(1, 2)[~case.valid].count_nonzero()
    assert 0.5 < expected.square().mean().sqrt() < 4
    assert within(token_rows(out, case.valid), expected, "out", dtype)

    blind_to_itself = mask & ~torch.eye(PREFIX, dtype=torch.bool, device="cuda")
    blind_to_itself[:, 0, 0] = True
    padded_key_visible = upstream_mask(torch.ones_like(case.valid)) & case.valid[:, :, None]
    wrong = [
        fp64_reference(case, upstream_mask(case.valid, causal=False)),
        fp64_reference(case, padded_key_visible),
        fp64_reference(case, blind_to_itself),
        fp64_reference(case, mask, head_shift=1),
        *(expected * scale for scale in (0, 0.5, 1.1)),
    ]
    if dtype == FP32:
        rounded = Case(*(t.to(BF16) for t in case[:3]), case.valid)
        wrong.append(fp64_reference(rounded, mask))
    for number, other in enumerate(wrong):
        assert other.isfinite().all(), number
        assert not within(other.to(dtype), expected, "out", dtype), number


def strided(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2).contiguous().transpose(1, 2)


@needs_kernel
def test_repeats_and_output_dtypes():
    case = make_case(0, batch=4)
    hidden = ~case.valid[:, None, :, None]
    q = strided(case.q)
    k, v = (strided(t.masked_fill(hidden, float("nan"))) for t in (case.k, case.v))
    stored = Case(q, k, v, case.valid)
    before = k.clone(), v.clone()
    contiguous = [t.clone() for t in case]

    first = run(stored)
    for _ in range(4):
        assert same_bytes(first, run(stored))
    assert same_bytes(first.to(BF16), run(stored, BF16))
    assert same_bytes(k, before[0]) and same_bytes(v, before[1])
    assert same_bytes(first, run(case))
    assert all(map(same_bytes, case, contiguous))
    with torch.no_grad():
        assert same_bytes(first, run(stored._replace(q=q.clone().requires_grad_())))

    flipped = case.q.clone()
    flipped.view(torch.int32)[0, 0, -1, 0] ^= 1 << 20
    assert not same_bytes(first, run(case._replace(q=flipped)))


def with_other_padding(case: Case, slots: torch.Tensor, content: float) -> Case:
    hidden = ~case.valid[:, None, :, None]
    q, k, v = (t.masked_fill(hidden, content)[:, :, slots] for t in case[:3])
    return Case(q, k, v, case.valid[:, slots])


def valid_output(case: Case) -> torch.Tensor:
    return token_rows(run(case), case.valid)


@needs_kernel
@pytest.mark.parametrize("missing_camera", [False, True])
def test_padding_and_batch_do_not_change_bytes(missing_camera, monkeypatch):
    case = make_case(2, batch=16, missing_camera=missing_camera)
    every = torch.ones(PREFIX, dtype=torch.bool, device="cuda")
    fewer = every.clone()
    fewer[IMAGE + 60 : IMAGE + TEXT] = False
    if missing_camera:
        fewer[SECOND_CAMERA] = False

    expected = valid_output(case)
    for slots in (every, fewer):
        for content in (float("nan"), -9.0):
            assert same_bytes(expected, valid_output(with_other_padding(case, slots, content)))
    for chunk in (1, 2, 4, 8, 16):
        parts = [valid_output(case.samples(slice(i, i + chunk))) for i in range(0, 16, chunk)]
        assert same_bytes(expected, torch.cat(parts)), chunk

    correct_mask = module._prefix_mask
    for wrong_mask, slots in (
        (lambda valid: correct_mask(valid) | torch.diag_embed(~valid), fewer),
        (lambda valid: correct_mask(torch.ones_like(valid)) & valid[:, :, None], every),
    ):
        monkeypatch.setattr(module, "_prefix_mask", wrong_mask)
        changed = with_other_padding(case, slots, -9.0)
        assert not same_bytes(valid_output(case), valid_output(changed))


GOOD = {
    "q": torch.zeros(2, QUERY_HEADS, 5, WIDTH),
    "k": torch.zeros(2, KV_HEADS, 5, WIDTH),
    "v": torch.zeros(2, KV_HEADS, 5, WIDTH),
    "valid": torch.ones(2, 5, dtype=torch.bool),
    "output_dtype": FP32,
}


def trainable(name: str):
    changed = {name: GOOD[name].clone().requires_grad_()}
    return pytest.param(changed, "forward only", id=f"trainable-{name}")


@pytest.mark.parametrize(
    "changed, message",
    [
        pytest.param({"q": GOOD["q"].transpose(1, 2)}, "q must be", id="upstream-layout"),
        pytest.param({"q": GOOD["q"][0]}, "q must be", id="no-batch"),
        pytest.param({"q": GOOD["q"][..., :64]}, "q must be", id="head-width"),
        pytest.param(
            {n: GOOD[n][:0] for n in GOOD if n != "output_dtype"}, "q must be", id="empty"
        ),
        pytest.param(
            {n: GOOD[n][:, :, :0] for n in "qkv"} | {"valid": GOOD["valid"][:, :0]},
            "q must be a nonempty",
            id="no-tokens",
        ),
        pytest.param({"k": GOOD["q"]}, "k must be", id="repeated-kv-heads"),
        pytest.param({"k": GOOD["k"][:1]}, "k must be", id="k-batch"),
        pytest.param({"v": GOOD["v"][:, :, :4]}, "v must be", id="v-token-count"),
        pytest.param({"q": GOOD["q"].to(BF16)}, "q must be", id="bf16-q"),
        pytest.param({"k": GOOD["k"].double()}, "k must be", id="fp64-k"),
        pytest.param({"v": GOOD["v"].to("meta")}, "v must be", id="device"),
        pytest.param({"valid": GOOD["valid"].long()}, "valid must be", id="int-mask"),
        pytest.param({"valid": GOOD["valid"][:, :4]}, "valid must be", id="mask-length"),
        pytest.param({"valid": GOOD["valid"][:1]}, "valid must be", id="mask-batch"),
        pytest.param({"valid": torch.tensor(True)}, "valid must be", id="mask-scalar"),
        pytest.param({"valid": GOOD["valid"].to("meta")}, "valid must be", id="mask-device"),
        pytest.param({"output_dtype": torch.float16}, "output_dtype", id="fp16-output"),
        trainable("q"),
        trainable("k"),
        trainable("v"),
        pytest.param({}, "tensors must be on a CUDA device, got cpu", id="cpu"),
    ],
)
def test_rejects(changed, message):
    with pytest.raises(ValueError, match=f"^prefix_attention: {message}"):
        prefix_attention(**(GOOD | changed))
