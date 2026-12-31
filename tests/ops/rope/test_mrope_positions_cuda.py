# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for the QW4-59 CUDA Qwen4 mRoPE vision position ids.

The kernel must return the golden's positions and deltas on packed batches,
including runs that cross its 1024-token tiles, whatever else is in the batch,
and reject what the golden rejects. Fed to the QW4-20 ``mrope_cuda`` kernel,
its positions must rotate a sequence the same in vLLM's packed layout, verl's
packed layout and a padded transformers batch.
"""

from __future__ import annotations

import importlib
import os

import pytest
import torch

from rl_engine.backends.cuda.rope import mrope_cuda, mrope_vision_positions_cuda
from rl_engine.reference.rope import NativeMRoPEOp, mrope_vision_positions
from tests.ops.rope.test_mrope_positions import (
    IMG,
    INVALID_INPUTS,
    PAD,
    SCENARIOS,
    TEXT,
    VID,
    Prompt,
    grids,
    pack,
)


def _kernels_available() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if os.environ.get("RL_KERNEL_REQUIRE_EXT") == "1":
        return True  # a required build must fail the tests, not skip them
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError:
        return False
    return hasattr(ext, "mrope_vision_positions_cuda") and hasattr(ext, "mrope_apply_cuda")


pytestmark = [
    pytest.mark.ws1,
    pytest.mark.skipif(not _kernels_available(), reason="CUDA mRoPE kernels not built"),
]


def _raw_prompt(ids, image_grids=(), video_grids=()) -> Prompt:
    """A prompt whose pad runs have no vision delimiters around them."""
    prompt = Prompt()
    prompt.ids = list(ids)
    prompt.image_grids = list(image_grids)
    prompt.video_grids = list(video_grids)
    return prompt


# Runs that cross, start or fill the kernel's 1024-token tiles, or that start
# and end their sequence.
EDGE_PROMPTS = {
    "image_across_tiles": lambda: Prompt().text(1000).image(64, 80).text(30),
    "frame_across_tile": lambda: Prompt().text(5).video(4, 32, 32).text(3),
    "run_fills_tile": lambda: Prompt().text(1023).image(64, 64).text(1),
    "runs_at_sequence_edges": lambda: _raw_prompt(
        [IMG] * 4 + [TEXT] * 2 + [VID] * 6 + [TEXT] + [VID] * 6 + [IMG] * 8,
        image_grids=[(1, 4, 4), (1, 4, 8)],
        video_grids=[(2, 4, 6)],
    ),
    "only_long_runs": lambda: _raw_prompt(
        [VID] * 1024 + [IMG] * 1280, image_grids=[(1, 64, 80)], video_grids=[(1, 64, 64)]
    ),
    "one_token": lambda: _raw_prompt([TEXT]),
}
ALL_PROMPTS = {**SCENARIOS, **EDGE_PROMPTS}


def _assert_matches_golden(prompts: list[Prompt]) -> tuple[torch.Tensor, torch.Tensor]:
    ids, cu_seqlens = pack(*prompts)
    image_grid, video_grid = grids(*prompts)
    want_positions, want_deltas = mrope_vision_positions(
        ids, image_grid, video_grid, cu_seqlens=cu_seqlens
    )
    positions, deltas = mrope_vision_positions_cuda(
        ids.cuda(), image_grid, video_grid, cu_seqlens=cu_seqlens.cuda()
    )
    assert positions.is_cuda and positions.dtype == deltas.dtype == torch.long
    assert torch.equal(positions.cpu(), want_positions)
    assert torch.equal(deltas.cpu(), want_deltas)
    return positions, deltas


@pytest.mark.parametrize("name", ALL_PROMPTS)
def test_sequence_matches_golden(name):
    _assert_matches_golden([ALL_PROMPTS[name]()])


def test_packed_batch_matches_golden_and_each_sequence_alone():
    prompts = [make() for make in ALL_PROMPTS.values()]
    positions, deltas = _assert_matches_golden(prompts)
    _, cu_seqlens = pack(*prompts)
    for i, prompt in enumerate(prompts):
        alone, alone_delta = mrope_vision_positions_cuda(
            torch.tensor(prompt.ids, device="cuda"), *grids(prompt)
        )
        assert torch.equal(alone, positions[:, cu_seqlens[i] : cu_seqlens[i + 1]]), prompt
        assert torch.equal(alone_delta, deltas[i : i + 1])


def test_int32_inputs_and_host_tensors():
    prompts = [SCENARIOS["image_video_image"](), SCENARIOS["video"]()]
    ids, cu_seqlens = pack(*prompts)
    image_grid, video_grid = grids(*prompts)
    want = mrope_vision_positions_cuda(
        ids.cuda(), image_grid.cuda(), video_grid.cuda(), cu_seqlens=cu_seqlens.cuda()
    )
    got = mrope_vision_positions_cuda(
        ids.int().cuda(), image_grid.int(), video_grid.int(), cu_seqlens=cu_seqlens.int()
    )
    assert all(torch.equal(g, w) for g, w in zip(got, want, strict=True))


@pytest.mark.parametrize("merge", [1, 3])
def test_other_token_ids_and_merge_sizes_match_golden(merge):
    # Image grid (1, 2m, 3m) merges to 2 x 3 and each video frame (m, 2m) to 1 x 2.
    image_id, video_id = 7, 8
    ids = torch.tensor([TEXT, *[image_id] * 6, TEXT, *[video_id] * 2, TEXT, *[video_id] * 2])
    image_grid = torch.tensor([[1, 2 * merge, 3 * merge]])
    video_grid = torch.tensor([[2, merge, 2 * merge]])
    kwargs = dict(image_token_id=image_id, video_token_id=video_id, spatial_merge_size=merge)
    want = mrope_vision_positions(ids, image_grid, video_grid, **kwargs)
    got = mrope_vision_positions_cuda(ids.cuda(), image_grid, video_grid, **kwargs)
    assert all(torch.equal(g.cpu(), w) for g, w in zip(got, want, strict=True))


@pytest.mark.parametrize("name", INVALID_INPUTS)
def test_rejects_what_the_golden_rejects(name):
    kwargs, match = INVALID_INPUTS[name]
    kwargs = {key: value.cuda() for key, value in kwargs.items()}
    with pytest.raises(ValueError, match=match):
        mrope_vision_positions_cuda(kwargs.pop("input_ids"), **kwargs)


@pytest.mark.parametrize(
    "cu_seqlens",
    [
        [0, 4, 2, 6],  # overlapping [0, 4) and [2, 6)
        [0, 6, 3, 6],  # overlapping [0, 6) and [3, 6)
        [0, 6, 0, 6],  # duplicated [0, 6) ranges
        [6, 0],  # reversed bounds
    ],
)
def test_invalid_cu_seqlens_skips_positions_kernel(cu_seqlens):
    # Pair invalid/overlapping cu_seqlens with a valid grid whose pad run length
    # mismatches (3 image pads vs 2x2=4). If positions_kernel executed, it would
    # both write concurrently to overlapping slots and set stage-2 error bits.
    ids = torch.tensor([IMG, IMG, IMG, TEXT, TEXT, TEXT], device="cuda", dtype=torch.long)
    cu = torch.tensor(cu_seqlens, device="cuda", dtype=torch.long)
    image_grid = torch.tensor([[1, 4, 4]], device="cuda", dtype=torch.long)
    empty_video = torch.empty((0, 3), device="cuda", dtype=torch.long)

    ext = importlib.import_module("rl_engine._C")
    _, _, error = ext.mrope_vision_positions_cuda(ids, cu, image_grid, empty_video, IMG, VID, 2)
    assert int(error.item()) == 1  # kBadCuSeqlens only; no stage-2 error bits

    with pytest.raises(ValueError, match="cu_seqlens must") as exc_info:
        mrope_vision_positions_cuda(ids, image_grid_thw=image_grid, cu_seqlens=cu)
    msg = str(exc_info.value)
    assert "does not match" not in msg
    assert "more image pad runs" not in msg
    assert "image grids have no pad run" not in msg


@pytest.mark.parametrize(
    ("make_ids", "error", "match"),
    [
        (lambda: torch.tensor([TEXT]), ValueError, "CUDA tensor"),
        (lambda: torch.tensor([[TEXT]], device="cuda"), ValueError, "dims"),
        (lambda: torch.tensor([1.0], device="cuda"), TypeError, "integer dtype"),
        (lambda: torch.empty(0, dtype=torch.long, device="cuda"), ValueError, "at least one"),
    ],
)
def test_rejects_invalid_arguments(make_ids, error, match):
    with pytest.raises(error, match=match):
        mrope_vision_positions_cuda(make_ids())


def test_rejects_floating_grid_before_cast_to_long():
    ids = torch.tensor([TEXT], device="cuda")
    grid = torch.tensor([[1, 4, 4]], dtype=torch.float32)
    with pytest.raises(TypeError, match="integer dtype"):
        mrope_vision_positions_cuda(ids, image_grid_thw=grid)


def test_positions_rotate_alike_in_rollout_and_training_layouts():
    prompts = [SCENARIOS["image"](), SCENARIOS["video"](), SCENARIOS["text_only"]()]
    ids, cu_seqlens = pack(*prompts)
    image_grid, video_grid = grids(*prompts)
    positions, _ = mrope_vision_positions_cuda(
        ids.cuda(), image_grid, video_grid, cu_seqlens=cu_seqlens.cuda()
    )
    generator = torch.Generator(device="cuda").manual_seed(0)
    # Qwen4-35B-A3B query: 16 heads of head_dim 256.
    q = torch.randn(ids.numel(), 16, 256, device="cuda", dtype=torch.bfloat16, generator=generator)

    # vLLM: token-major [T, H, D] with positions [3, T].
    rollout = mrope_cuda(q, positions)
    # verl, padding removed: one head-major [1, H, T, D] row, rows 1-3 of its (4, 1, T) ids.
    verl = mrope_cuda(q.transpose(0, 1)[None], positions[:, None])[0].transpose(0, 1)
    # transformers: a right-padded [B, H, S, D] batch with positions [3, B, S].
    width = max(len(p.ids) for p in prompts)
    padded_ids = torch.tensor([p.ids + [PAD] * (width - len(p.ids)) for p in prompts])
    mask = padded_ids != PAD
    padded_positions, _ = mrope_vision_positions(
        padded_ids, image_grid, video_grid, attention_mask=mask.long()
    )
    padded_q = q.new_zeros(len(prompts), width, *q.shape[1:])
    padded_q[mask.cuda()] = q
    padded = mrope_cuda(padded_q.transpose(1, 2), padded_positions.cuda()).transpose(1, 2)

    for got in (verl, padded[mask.cuda()], NativeMRoPEOp()(q, positions)):
        assert torch.equal(got.view(torch.int16), rollout.view(torch.int16))
