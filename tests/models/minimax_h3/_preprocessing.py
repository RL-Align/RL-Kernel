# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared parts of the FL2VA and Ref2VA preprocessing tests: fake inputs and the common checks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rl_engine.models.minimax_h3 import packed_layout as pl
from tests.models.minimax_h3._probe import probe_json, run_probe


class FakeTokenizer:
    """One id per character, fixed ids for the vision specials; also callable like HF's."""

    SPECIAL = {
        "<|vision_start|>": 900001,
        "<|image_pad|>": 900002,
        "<|video_pad|>": 900004,
        "<|vision_end|>": 900003,
    }

    def tokenize(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def token_id(self, token: str) -> int:
        return self.SPECIAL[token]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": self.tokenize(text)}

    convert_tokens_to_ids = token_id


def random_image(width: int, height: int, seed: int):
    pil = pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(seed)
    return pil.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


def check_repeats_on_one_thread(preprocess, *args) -> None:
    first = preprocess(*args)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        second = preprocess(*args)
    finally:
        torch.set_num_threads(threads)
    assert pl.first_difference(first, second) is None
    assert first == second


def in_fresh_process(imports: str, expression: str):
    """``expression`` in a new process with another thread count and hash seed."""
    script = f"import json; {imports}; print(json.dumps({expression}))"
    return probe_json(script, OMP_NUM_THREADS="3", PYTHONHASHSEED="1")


def check_pillow_is_optional(module: str, layout: str, keyframe: str, workflow: str) -> None:
    """Pillow is not a base dependency: ``layout`` runs without it, only ``keyframe`` needs it."""
    start = (
        "import json, sys; sys.modules['PIL'] = None;"
        f"import torch; from rl_engine.models.minimax_h3 import {module};"
    )
    assert probe_json(f"{start}{layout};print(json.dumps(layout.workflow))") == workflow
    failed = run_probe(start + keyframe)
    assert failed.returncode != 0 and "PIL" in failed.stderr.splitlines()[-1]


def check_layout_and_plan(layout, theirs, plan) -> None:
    """``layout`` and its timestep plan equal the captured steps of the Diffusers pipeline."""
    for name in pl.LAYOUT_TENSORS:
        assert torch.equal(getattr(layout, name), theirs[name].cpu()), name
        assert getattr(layout, name).dtype == theirs[name].dtype, name
    assert layout.num_condition_video_rows == theirs["num_condition_video_rows"]
    assert layout.num_condition_audio_rows == theirs["num_condition_audio_rows"]
    ours = pl.row_timestep_plan(
        layout, plan["timesteps"].tolist(), plan["audio_timesteps"].tolist()
    )
    for (a, b), (c, d) in zip(ours, plan["row_timestep_plan"], strict=True):
        assert torch.equal(a, c.cpu()) and torch.equal(b, d.cpu())
