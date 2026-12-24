# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Digests of every SDE step, which the rollout stores and the actor's replay is compared with.

For sample ``b`` and selected SDE step ``s``, ``rlk_h3_velocity_digest[b, s]`` covers the
transformer's velocity on the update mask and ``rlk_h3_mean_digest[b, s]`` the transition's
``prev_sample_mean``. Each is ``[video_0, video_1, audio_0, audio_1]``: RL-Kernel's ``exact_digest``
(two int64 checksums of the bytes) of the FP32 video and audio tensors.

The rollout pipeline opens :func:`record_sde_steps` around one trajectory; the strict transition
reports every scored step to it (:func:`observe_transition`).
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

import torch

VELOCITY_DIGEST_FIELD = "rlk_h3_velocity_digest"
MEAN_DIGEST_FIELD = "rlk_h3_mean_digest"
DIGEST_FIELDS = (VELOCITY_DIGEST_FIELD, MEAN_DIGEST_FIELD)


def h3_pair_digest(video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    """``int64 (4,)`` digest of one sample's tensors. A leading axis of size 1 does not matter."""
    from rl_engine.validation.models.h3_parallel_model import exact_digest

    words = [w for t in (video, audio) for w in exact_digest(t.detach().float().contiguous())]
    return torch.tensor(words, dtype=torch.int64)


def count_mismatches(expected: torch.Tensor, actual: torch.Tensor) -> int:
    """Number of (sample, step, modality) digests that differ between ``(..., 4)`` tensors."""
    expected, actual = expected.cpu(), actual.cpu()
    if expected.shape != actual.shape:
        raise ValueError(f"digest shapes differ: {expected.shape} vs {actual.shape}")
    return int((expected != actual).unflatten(-1, (2, 2)).any(dim=-1).sum())


class StepDigestRecorder:
    """One trajectory's scored transitions: per SDE step the video's, then the audio's."""

    def __init__(self) -> None:
        self._seen: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._rows: tuple[list[torch.Tensor], list[torch.Tensor]] = ([], [])

    def add(self, velocity: torch.Tensor, mean: torch.Tensor) -> None:
        self._seen.append((velocity, mean))
        if len(self._seen) == 2:
            for rows, video, audio in zip(self._rows, *self._seen, strict=True):
                pairs = zip(video, audio, strict=True)  # over the batch
                rows.append(torch.stack([h3_pair_digest(v, a) for v, a in pairs]))
            self._seen = []

    def fields(self) -> dict[str, torch.Tensor]:
        """``{field: (B, n_sde_steps, 4) int64}``."""
        if self._seen or not self._rows[0]:
            raise RuntimeError("the trajectory has no SDE step, or one without its audio half")
        rows = zip(DIGEST_FIELDS, self._rows, strict=True)
        return {field: torch.stack(steps, dim=1) for field, steps in rows}


_active = threading.local()


@contextmanager
def record_sde_steps() -> Iterator[StepDigestRecorder]:
    """Record the strict transitions this thread scores inside the block."""
    _active.recorder = StepDigestRecorder()
    try:
        yield _active.recorder
    finally:
        _active.recorder = None


def observe_transition(velocity: torch.Tensor, mean: torch.Tensor) -> None:
    """Called for every scored step; a no-op outside :func:`record_sde_steps`."""
    recorder = getattr(_active, "recorder", None)
    if recorder is not None:
        recorder.add(velocity, mean)
