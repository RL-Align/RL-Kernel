# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for the QW4-59 Qwen4 mRoPE vision position ids golden.

RL training needs the positions vLLM gives a rollout and the positions the
trainer gives the same tokens to agree. The golden is compared with the
upstream code copied in ``upstream_vllm_mrope.py`` (vLLM 937ab383) and
``upstream_training_mrope.py`` (transformers v5.26.0, verl c32d2e92,
VeOmni v0.1.12) on prompts laid out like the Qwen4 processor's.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest
import torch

from rl_engine.backends.cuda.rope import mrope_vision_positions_cuda
from rl_engine.reference.rope import (
    QWEN4_IMAGE_TOKEN_ID,
    QWEN4_VIDEO_TOKEN_ID,
    mrope_vision_positions,
)
from tests.ops.rope import upstream_training_mrope as training
from tests.ops.rope import upstream_vllm_mrope as vllm

pytestmark = pytest.mark.unit

IMG = QWEN4_IMAGE_TOKEN_ID
VID = QWEN4_VIDEO_TOKEN_ID
TEXT = 1000  # any token that is not an image or video pad
PAD = 0


class Prompt:
    """Token ids in the Qwen4 processor's layout, with the media vLLM tracks."""

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.image_grids: list[tuple[int, int, int]] = []
        self.video_grids: list[tuple[int, int, int]] = []
        self.features: list[SimpleNamespace] = []  # vLLM MultiModalFeatureSpec

    def text(self, n: int) -> Prompt:
        self.ids += [TEXT] * n
        return self

    def image(self, h: int, w: int) -> Prompt:
        self.ids.append(vllm.QWEN4_VISION_START_TOKEN_ID)
        self._track("image", (1, h, w))
        self.ids += [IMG] * (h // 2 * w // 2)
        self.ids.append(vllm.QWEN4_VISION_END_TOKEN_ID)
        self.image_grids.append((1, h, w))
        return self

    def video(self, t: int, h: int, w: int) -> Prompt:
        # The chat template wraps <|video_pad|> in vision delimiters; the
        # processor expands it to "<x.y seconds><|vision_start|>pads<|vision_end|>"
        # for each of the t frames.
        self.ids.append(vllm.QWEN4_VISION_START_TOKEN_ID)
        self._track("video", (t, h, w))
        for _ in range(t):
            self.ids += [TEXT] * 3  # the timestamp
            self.ids.append(vllm.QWEN4_VISION_START_TOKEN_ID)
            self.ids += [VID] * (h // 2 * w // 2)
            self.ids.append(vllm.QWEN4_VISION_END_TOKEN_ID)
        self.ids.append(vllm.QWEN4_VISION_END_TOKEN_ID)
        self.video_grids.append((t, h, w))
        return self

    def _track(self, modality: str, grid: tuple[int, int, int]) -> None:
        # vLLM's placeholder starts where the processor's expansion starts.
        self.features.append(
            SimpleNamespace(
                modality=modality,
                mm_position=SimpleNamespace(offset=len(self.ids)),
                data={f"{modality}_grid_thw": SimpleNamespace(data=torch.tensor(grid))},
            )
        )


SCENARIOS = {
    "text_only": lambda: Prompt().text(7),
    "image": lambda: Prompt().text(3).image(16, 24).text(4),
    "tall_image": lambda: Prompt().text(2).image(28, 8).text(3),
    "two_images": lambda: Prompt().text(2).image(4, 4).text(3).image(8, 6).text(1),
    "video": lambda: Prompt().text(2).video(3, 8, 12).text(2),
    "image_video_image": (
        lambda: Prompt().image(6, 4).text(3).video(2, 4, 8).text(1).image(4, 4).text(2)
    ),
}


def grids(*prompts: Prompt) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The image and video grids of ``prompts``, in reading order."""
    image = [g for p in prompts for g in p.image_grids]
    video = [g for p in prompts for g in p.video_grids]
    return (torch.tensor(image) if image else None, torch.tensor(video) if video else None)


def pack(*prompts: Prompt) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed ``input_ids`` and ``cu_seqlens`` of ``prompts``."""
    ids = torch.tensor([t for p in prompts for t in p.ids])
    cu_seqlens = torch.tensor([0, *itertools.accumulate(len(p.ids) for p in prompts)])
    return ids, cu_seqlens


def _vllm_prompt_positions(prompt: Prompt) -> tuple[torch.Tensor, int]:
    return vllm.Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        prompt.ids, prompt.features, vllm.QWEN4_CONFIG
    )


def _transformers_positions(ids, image_grid, video_grid, attention_mask=None):
    # The Qwen4 processor marks image pads 1 and video pads 2 in mm_token_type_ids.
    token_types = (ids == IMG).int() + 2 * (ids == VID).int()
    return training.Qwen4MoeModel().get_rope_index(
        ids, token_types, image_grid, video_grid, attention_mask=attention_mask
    )


def _assert_positions_equal(got: torch.Tensor, want: torch.Tensor) -> None:
    assert got.dtype == want.dtype == torch.long
    assert torch.equal(got, want), f"got {got.tolist()}\nwant {want.tolist()}"


def test_hardcoded_layout():
    # Image grid (1, 4, 4) merges to 2 x 2 and video frame (1, 2, 4) to 1 x 2.
    ids = torch.tensor([TEXT, TEXT, IMG, IMG, IMG, IMG, TEXT, VID, VID, TEXT])
    positions, deltas = mrope_vision_positions(
        ids, torch.tensor([[1, 4, 4]]), torch.tensor([[1, 2, 4]])
    )
    assert positions.tolist() == [
        [0, 1, 2, 2, 2, 2, 4, 5, 5, 7],
        [0, 1, 2, 2, 3, 3, 4, 5, 5, 7],
        [0, 1, 2, 3, 2, 3, 4, 5, 6, 7],
    ]
    assert deltas.tolist() == [-2]


@pytest.mark.parametrize("name", SCENARIOS)
def test_prompt_matches_vllm_and_transformers(name):
    prompt = SCENARIOS[name]()
    ids = torch.tensor(prompt.ids)
    positions, deltas = mrope_vision_positions(ids, *grids(prompt))

    vllm_positions, vllm_delta = _vllm_prompt_positions(prompt)
    hf_positions, hf_deltas = _transformers_positions(ids[None], *grids(prompt))
    _assert_positions_equal(positions, vllm_positions)
    _assert_positions_equal(positions, hf_positions[:, 0])
    assert deltas.tolist() == [vllm_delta] == hf_deltas[:, 0].tolist()


def test_pad_runs_at_sequence_edges_match_transformers():
    # Without vision delimiters, runs open and close the sequence and a video
    # frame touches an image. vLLM needs the delimiters; transformers does not.
    ids = torch.tensor([IMG] * 4 + [TEXT] * 2 + [VID] * 6 + [TEXT] + [VID] * 6 + [IMG] * 8)
    image_grid = torch.tensor([[1, 4, 4], [1, 4, 8]])
    video_grid = torch.tensor([[2, 4, 6]])
    positions, deltas = mrope_vision_positions(ids, image_grid, video_grid)
    hf_positions, hf_deltas = _transformers_positions(ids[None], image_grid, video_grid)
    _assert_positions_equal(positions, hf_positions[:, 0])
    assert deltas.tolist() == hf_deltas[:, 0].tolist()


@pytest.mark.parametrize("name", ["image", "video", "image_video_image"])
def test_sequence_with_response_continues_vllm_decode(name):
    prompt = SCENARIOS[name]()
    n, generated = len(prompt.ids), 5
    ids = torch.tensor(prompt.ids + [TEXT] * generated)
    positions, deltas = mrope_vision_positions(ids, *grids(prompt))

    prompt_positions, delta = _vllm_prompt_positions(prompt)
    decoded = vllm.MRotaryEmbedding.get_next_input_positions(delta, n, n + generated)
    _assert_positions_equal(positions, torch.cat([prompt_positions, torch.tensor(decoded)], dim=1))
    assert deltas.tolist() == [delta]


def test_vllm_runner_batch_matches_packed_golden():
    # One request is in chunked prefill, the other decodes its third token.
    prefilling, decoding = SCENARIOS["video"](), SCENARIOS["image"]()
    chunk = torch.arange(4, 40)
    step = len(decoding.ids) + 2
    runner_positions = []
    for prompt, input_positions in ((prefilling, chunk), (decoding, torch.tensor([step]))):
        prompt_positions, delta = _vllm_prompt_positions(prompt)
        runner_positions.append(
            vllm.vllm_runner_positions(prompt_positions, delta, len(prompt.ids), input_positions)
        )

    decoding.text(3)  # the tokens generated so far
    ids, cu_seqlens = pack(prefilling, decoding)
    positions, _ = mrope_vision_positions(ids, *grids(prefilling, decoding), cu_seqlens=cu_seqlens)
    want = torch.cat([positions[:, chunk], positions[:, int(cu_seqlens[1]) + step, None]], dim=1)
    _assert_positions_equal(torch.cat(runner_positions, dim=1), want)


def _verl_sample(prompt: Prompt, response: int, left: int, right: int):
    """One sample as verl's agent loop builds it: left-padded prompt, right-padded response."""
    ids = torch.tensor([[PAD] * left + prompt.ids + [TEXT] * response + [PAD] * right])
    mask = torch.ones_like(ids)
    mask[0, :left] = 0
    mask[0, ids.shape[1] - right :] = 0
    image_grid, video_grid = grids(prompt)
    multi_modal_inputs = {
        "image_grid_thw": image_grid,
        "video_grid_thw": video_grid,
        "mm_token_type_ids": torch.zeros_like(ids),
    }
    position_ids = training.AgentLoopWorker()._compute_position_ids(ids, mask, multi_modal_inputs)
    return ids, mask, position_ids


def test_verl_sample_matches_padded_golden():
    prompt = SCENARIOS["image_video_image"]()
    ids, mask, verl_position_ids = _verl_sample(prompt, response=4, left=3, right=2)
    positions, deltas = mrope_vision_positions(ids, *grids(prompt), attention_mask=mask)

    assert verl_position_ids.shape == (1, 4, ids.shape[1])
    _assert_positions_equal(verl_position_ids[:, 1:].transpose(0, 1), positions)
    text_row = torch.ones(ids.shape[1], dtype=torch.long)
    text_row[mask[0].bool()] = torch.arange(int(mask.sum()))
    _assert_positions_equal(verl_position_ids[0, 0], text_row)
    assert deltas.tolist() == [_vllm_prompt_positions(prompt)[1]]


def test_left_padded_delta_counts_unmasked_tokens():
    # transformers decodes at attention_mask.cumsum(-1) - 1 + delta, so the
    # first generated token's index is the number of unmasked prompt tokens,
    # not the padded width.
    prompt = SCENARIOS["image_video_image"]()
    n, left = len(prompt.ids), 5
    ids = torch.tensor([[PAD] * left + prompt.ids])
    mask = torch.ones_like(ids)
    mask[0, :left] = 0
    _, deltas = mrope_vision_positions(ids, *grids(prompt), attention_mask=mask)

    _, delta = _vllm_prompt_positions(prompt)
    decoded = vllm.MRotaryEmbedding.get_next_input_positions(delta, n, n + 1)
    assert int(mask.sum()) + int(deltas[0]) == decoded[0][0]


def test_verl_packed_batch_matches_packed_golden():
    prompts = [SCENARIOS["image"](), SCENARIOS["text_only"](), SCENARIOS["video"]()]
    width = max(len(p.ids) for p in prompts) + 1
    samples = [_verl_sample(p, response=4, left=width - len(p.ids), right=1) for p in prompts]
    ids = torch.cat([s[0] for s in samples])
    mask = torch.cat([s[1] for s in samples])
    verl_packed = training.verl_pack_position_ids(torch.cat([s[2] for s in samples]), mask)
    ids_rmpad, verl_packed = training.pad_packed_inputs(ids[mask.bool()][None], verl_packed, 5)
    (cu_seqlens, _), _ = training.prepare_fa_kwargs_from_position_ids(verl_packed[0])

    # verl's static pad restarts every row at 0: one more text sequence.
    lengths = [int(m.sum()) for m in mask] + [5]
    assert cu_seqlens.tolist() == [0, *itertools.accumulate(lengths)]
    positions, _ = mrope_vision_positions(ids_rmpad[0], *grids(*prompts), cu_seqlens=cu_seqlens)
    _assert_positions_equal(verl_packed[1:, 0], positions)


def test_padded_batch_matches_packed_and_transformers():
    prompts = [SCENARIOS["two_images"](), SCENARIOS["image_video_image"]()]
    width = max(len(p.ids) for p in prompts) + 2
    ids = torch.tensor([p.ids + [PAD] * (width - len(p.ids)) for p in prompts])
    mask = (ids != PAD).long()
    image_grid, video_grid = grids(*prompts)
    positions, deltas = mrope_vision_positions(ids, image_grid, video_grid, attention_mask=mask)

    hf_positions, hf_deltas = _transformers_positions(ids, image_grid, video_grid, mask)
    packed_ids, cu_seqlens = pack(*prompts)
    packed, packed_deltas = mrope_vision_positions(
        packed_ids, image_grid, video_grid, cu_seqlens=cu_seqlens
    )
    _assert_positions_equal(positions, hf_positions)
    _assert_positions_equal(positions[:, mask.bool()], packed)
    assert deltas.tolist() == hf_deltas[:, 0].tolist() == packed_deltas.tolist()


def test_generated_pad_token_is_rejected():
    # vLLM would decode a generated <|image_pad|> as text at index + delta, while
    # transformers runs out of image grids; neither matches the other.
    prompt = SCENARIOS["image"]()
    ids = torch.tensor(prompt.ids + [TEXT, IMG, TEXT])
    image_grid, _ = grids(prompt)
    with pytest.raises(ValueError, match="more image pad runs than images"):
        mrope_vision_positions(ids, image_grid)
    with pytest.raises(StopIteration):
        _transformers_positions(ids[None], image_grid, None)


def _ids(*tokens: int) -> torch.Tensor:
    return torch.tensor(tokens)


GRID_4X4 = torch.tensor([[1, 4, 4]])
INVALID_INPUTS = {
    "short_run": (dict(input_ids=_ids(*[IMG] * 3), image_grid_thw=GRID_4X4), "does not match"),
    "long_run": (dict(input_ids=_ids(*[IMG] * 5), image_grid_thw=GRID_4X4), "does not match"),
    "merged_frames": (
        dict(input_ids=_ids(*[VID] * 8), video_grid_thw=torch.tensor([[2, 4, 4]])),
        "does not match",
    ),
    "extra_image_run": (dict(input_ids=_ids(*[IMG] * 4)), "more image pad runs than images"),
    "extra_video_run": (
        dict(input_ids=_ids(*[VID] * 4, TEXT, *[VID] * 4), video_grid_thw=GRID_4X4),
        "more video pad runs than video frames",
    ),
    "unused_image_grid": (
        dict(input_ids=_ids(TEXT), image_grid_thw=GRID_4X4),
        "image grids have no pad run",
    ),
    "unused_video_frame": (
        dict(input_ids=_ids(*[VID] * 4), video_grid_thw=torch.tensor([[2, 4, 4]])),
        "video grids have no pad run",
    ),
    # Packed: the second sequence's runs take grids after the first sequence's.
    "extra_image_run_in_second_sequence": (
        dict(
            input_ids=_ids(*[IMG] * 4, TEXT, *[IMG] * 4),
            image_grid_thw=GRID_4X4,
            cu_seqlens=_ids(0, 5, 9),
        ),
        "more image pad runs than images",
    ),
    "extra_video_run_in_second_sequence": (
        dict(
            input_ids=_ids(*[VID] * 4, TEXT, *[VID] * 4),
            video_grid_thw=GRID_4X4,
            cu_seqlens=_ids(0, 5, 9),
        ),
        "more video pad runs than video frames",
    ),
    "unused_image_grid_after_second_sequence": (
        dict(
            input_ids=_ids(*[IMG] * 4, TEXT, TEXT, TEXT, TEXT),
            image_grid_thw=torch.tensor([[1, 4, 4], [1, 4, 4]]),
            cu_seqlens=_ids(0, 5, 8),
        ),
        "image grids have no pad run",
    ),
    "image_t": (
        dict(input_ids=_ids(*[IMG] * 4), image_grid_thw=torch.tensor([[2, 4, 4]])),
        "t == 1",
    ),
    "video_t": (
        dict(input_ids=_ids(TEXT), video_grid_thw=torch.tensor([[0, 4, 4]])),
        "t >= 1",
    ),
    "odd_width": (
        dict(input_ids=_ids(*[IMG] * 4), image_grid_thw=torch.tensor([[1, 4, 5]])),
        "multiples of spatial_merge_size",
    ),
    "height_below_merge": (
        dict(input_ids=_ids(*[IMG] * 2), image_grid_thw=torch.tensor([[1, 1, 4]])),
        "multiples of spatial_merge_size",
    ),
    "empty_sequence": (
        dict(input_ids=_ids(TEXT, TEXT), cu_seqlens=_ids(0, 1, 1, 2)),
        "at least one token",
    ),
    "cu_seqlens_short_of_tokens": (
        dict(input_ids=_ids(TEXT, TEXT), cu_seqlens=_ids(0, 1)),
        "cu_seqlens must",
    ),
    # The kernel clamps these to the token range before it reads input_ids.
    "cu_seqlens_past_tokens": (
        dict(input_ids=_ids(TEXT, TEXT), cu_seqlens=_ids(0, 3)),
        "cu_seqlens must",
    ),
    "cu_seqlens_negative": (
        dict(input_ids=_ids(TEXT, TEXT), cu_seqlens=_ids(-1, 2)),
        "cu_seqlens must",
    ),
    "cu_seqlens_decreasing": (
        dict(input_ids=_ids(TEXT, TEXT), cu_seqlens=_ids(0, 2, 1, 2)),
        "at least one token",
    ),
    # Overlapping sequence ranges ([0, 4) and [2, 6), or [0, 6) and [3, 6))
    # must fail closed before positions_kernel can issue concurrent writes.
    "cu_seqlens_overlapping_ranges": (
        dict(input_ids=_ids(*([TEXT] * 6)), cu_seqlens=_ids(0, 4, 2, 6)),
        "at least one token",
    ),
    "cu_seqlens_overlapping_suffix": (
        dict(input_ids=_ids(*([TEXT] * 6)), cu_seqlens=_ids(0, 6, 3, 6)),
        "at least one token",
    ),
    "cu_seqlens_reversed": (
        dict(input_ids=_ids(TEXT, TEXT), cu_seqlens=_ids(2, 0)),
        "cu_seqlens must",
    ),
    "cu_seqlens_without_sequence": (
        dict(input_ids=_ids(TEXT), cu_seqlens=_ids(0)),
        "at least one sequence",
    ),
    "image_grid_two_columns": (
        dict(input_ids=_ids(TEXT), image_grid_thw=torch.tensor([[4, 4]])),
        r"shape \[N, 3\]",
    ),
    "video_grid_two_columns": (
        dict(input_ids=_ids(TEXT), video_grid_thw=torch.tensor([[4, 4]])),
        r"shape \[N, 3\]",
    ),
}


@pytest.mark.parametrize("name", INVALID_INPUTS)
def test_rejects_invalid_input(name):
    kwargs, match = INVALID_INPUTS[name]
    with pytest.raises(ValueError, match=match):
        mrope_vision_positions(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        (dict(input_ids=_ids(TEXT).float()), TypeError, "integer dtype"),
        (dict(input_ids=torch.tensor([[TEXT]]), cu_seqlens=_ids(0, 1)), ValueError, "packed"),
        (dict(input_ids=_ids(TEXT), attention_mask=_ids(1)), ValueError, "padded"),
        (
            dict(input_ids=torch.tensor([[TEXT]]), attention_mask=torch.tensor([[0]])),
            ValueError,
            "no unmasked tokens",
        ),
        (dict(input_ids=_ids(TEXT), image_token_id=5, video_token_id=5), ValueError, "differ"),
        (
            dict(input_ids=_ids(TEXT), image_grid_thw=torch.tensor([[1, 4, 4]]).float()),
            TypeError,
            "integer dtype",
        ),
    ],
)
def test_rejects_invalid_arguments(kwargs, error, match):
    with pytest.raises(error, match=match):
        mrope_vision_positions(**kwargs)


@pytest.mark.skipif(
    torch.cuda.is_available() and torch.version.hip is None,
    reason="the CUDA wrapper only refuses to run without NVIDIA CUDA",
)
def test_cuda_wrapper_requires_nvidia_cuda():
    with pytest.raises(RuntimeError, match="requires NVIDIA CUDA"):
        mrope_vision_positions_cuda(_ids(TEXT))
