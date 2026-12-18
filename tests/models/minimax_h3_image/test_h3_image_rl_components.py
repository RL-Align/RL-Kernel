# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU checks of the matched component timing tool (RFC #738 ``image_perf_closeout``)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).parents[3] / "tools/validation/models/h3_image_rl_components.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("h3_image_rl_components", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sample_plan_gives_each_sample_its_own_seed(tool):
    prompts = [f"p{i}" for i in range(8)]
    plan = tool.sample_plan(prompts, 4, 2, 4, 512)
    assert [e["prompt"] for e in plan] == ["p4"] * 4 + ["p5"] * 4
    assert len({e["seed"] for e in plan}) == 8
    assert all(e["height"] == e["width"] == 512 for e in plan)


@pytest.mark.parametrize("sample", range(40))
def test_window_is_contiguous_inside_the_range(tool, sample):
    steps = tool.window_steps(sample, 2, 0, 5, seed=0)
    assert len(steps) == 2 and steps[1] == steps[0] + 1
    assert 0 <= steps[0] and steps[-1] <= 5


def test_window_is_seeded(tool):
    first = [tool.window_steps(s, 2, 0, 5, seed=3) for s in range(16)]
    assert first == [tool.window_steps(s, 2, 0, 5, seed=3) for s in range(16)]
    assert len({tuple(w) for w in first}) > 1  # not one window for every sample


def test_read_prompts_takes_the_user_turn(tool, tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    rows = [
        {"prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "a cat"}]},
        {"prompt": [{"role": "user", "content": "a dog"}]},
    ]
    path = tmp_path / "train.parquet"
    pd.DataFrame(rows).to_parquet(path)
    assert tool.read_prompts(path) == ["a cat", "a dog"]


def test_summarize(tool):
    assert tool.summarize([]) == {"count": 0}
    s = tool.summarize([1.0, 3.0])
    assert (s["count"], s["total"], s["mean"], s["min"], s["max"]) == (2, 4.0, 2.0, 1.0, 3.0)


def test_compare_counts_bits_not_closeness(tool):
    import torch

    a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    same = tool.compare(a.clone(), a)
    assert same["equal"] and same["differing"] == 0 and same["rel_l2"] == 0.0
    b = a.clone()
    b[1, 2] = torch.nextafter(b[1, 2], torch.tensor(1e9))
    near = tool.compare(b, a)
    assert not near["equal"] and near["differing"] == 1 and 0 < near["max_abs"] < 1e-5
    assert tool.compare(a.to(torch.bfloat16), a)["equal"] is False  # dtype counts too
    assert tool.compare(a[:2], a) == {"equal": False, "shape": [[2, 4], [3, 4]]}


def test_consistency_subcommand_parses(tool, monkeypatch):
    seen = {}
    monkeypatch.setattr(tool, "cmd_consistency", lambda args: seen.setdefault("args", args) and 0)
    tool.main(["consistency", "--root", "r", "--captures", "a,b", "--out", "o"])
    assert seen["args"].captures == "a,b" and seen["args"].lora_rank == 64


@pytest.mark.parametrize("bare", [False, True])
def test_rollout_engine_turns_off_the_text_encoders_cudnn_attention(tool, bare):
    from argparse import Namespace

    args = Namespace(root=Path("view"), tp=2, text_encoder_tp=2, bare=bare, init_timeout=60)
    kw = tool.engine_kwargs(args)
    assert kw["additional_config"] == {"min_generation_area": None, "text_encoder_cudnn_sdp": False}
    assert (kw["worker_extension_cls"] is None) == bare
    kw["additional_config"]["text_encoder_cudnn_sdp"] = True  # each engine gets its own copy
    assert tool.engine_kwargs(args)["additional_config"]["text_encoder_cudnn_sdp"] is False


def test_text_encoder_cudnn_is_read_back_from_every_rank(tool):
    off = {"text_encoder": {"cudnn_sdp": False}}
    assert tool.text_encoder_cudnn([off, off]) == [False, False]
    for ranks in (
        [off, {"text_encoder": {"cudnn_sdp": True}}],  # one rank left it on
        [off, {"text_encoder": {"cudnn_sdp": None}}],  # an engine without the knob
        [off, {}],
        [],
    ):
        with pytest.raises(RuntimeError, match="cudnn_sdp"):
            tool.text_encoder_cudnn(ranks)
