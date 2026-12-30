# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for row 17. Set DSV41_1214_META for offline release checks."""

from __future__ import annotations

import json
import os
import sys
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import pytest

from benchmarks import dsv41_1214_ablation_tokenize_prompt as cli
from rl_engine.validation.ablation import dsv41_1214_ablation_tokenize_prompt as probe


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ([], [], (None, None, None)),
        ([1, 2], [1, 2], (None, None, None)),
        ([0, 1], [1, 0], (0, 0, 1)),
        ([7, 818, 1], [7, 223, 0], (1, 818, 223)),
        ([5], [5, 0], (1, None, 0)),
        ([5, 0], [5], (1, 0, None)),
    ],
)
def test_first_difference(left, right, expected):
    assert probe.first_difference(left, right) == expected


def test_each_grounding_spelling_is_isolated_in_each_role():
    fixtures = list(probe.cases())
    assert len({case.name for case in fixtures}) == len(fixtures)
    for marker in probe.GROUNDING:
        assert any(c.role == "tool" and c.literal == marker * 2 for c in fixtures)
        for role in ("assistant", "reasoning", "arguments"):
            expected = marker * (2 if role == "arguments" else 1)
            assert any(c.role == role and c.special == expected for c in fixtures)


def test_missing_metadata(tmp_path):
    with pytest.raises(FileNotFoundError):
        probe.load_reference(tmp_path)


@pytest.fixture(scope="module")
def meta():
    path = os.environ.get("DSV41_1214_META")
    if not path:
        pytest.skip("set DSV41_1214_META for the pinned 1214 release tests")
    return Path(path)


@pytest.mark.parametrize("bad_file", probe.SHA256)
def test_stale_release_rejected_before_loading_code(tmp_path, meta, bad_file):
    for name in probe.SHA256:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == bad_file:
            path.write_text("raise AssertionError('unverified source executed')")
        else:
            path.symlink_to((meta / name).resolve())
    with pytest.raises(ValueError, match=bad_file):
        probe.load_reference(tmp_path)


def test_official_ablation_cli(meta, monkeypatch, tmp_path):
    out = tmp_path / "offline" / "report.json"
    monkeypatch.setattr(
        sys, "argv", ["row17", "--meta", str(meta), "--output", str(out), "--reference-only"]
    )
    cli.main()
    report = json.loads(out.read_text())
    assert report["rl_kernel_parity"] == "not_run"
    assert report["contract_version"] is None
    assert report["cases"] == 60
    assert report["plain_divergences"] == 29
    rows = {r["case"]: r for r in report["rows"]}
    assert rows["clean"]["context"] is None
    assert rows["clean_images"]["observed"] == "equal"
    assert rows["clean_images"]["media_order"] == ["a.png", "b.png"]
    for marker in probe.CONTROLS:
        for role, count in (("user", 1), ("tool", 2)):
            row = rows[f"{role}_{marker}"]
            assert row["marker_counts"][marker]["literal"] == count
            assert row["observed"] == "diverge"
    for name, anchor in {
        "user_literal": (28, 30, 128804),
        "two_images": (109, 818, 223),
        "second_call": (118, 818, 223),
    }.items():
        row = rows[name]
        assert (row["first_index"], row["strict_id"], row["plain_id"]) == anchor
        assert row["context"]["strict"][3] == anchor[1]
        assert row["context"]["plain"][3] == anchor[2]
    assert rows["two_images"]["media_order"] == ["a.png", "b.png"]
    assert rows["two_images"]["call_id"] == "a"
    assert rows["second_call"]["call_id"] == "b"
    assert rows["two_images"]["strict_ids"].count(129264) == 2
    assert rows["tool_literal"]["marker_counts"][probe.EOS] == {"literal": 2, "annotated": 1}
    for marker in probe.GROUNDING:
        assert marker not in rows["drop_reasoning"]["marker_counts"]
        assert rows["keep_reasoning"]["marker_counts"][marker]["annotated"] == 1
        assert rows[f"tool_{marker}"]["marker_counts"][marker] == {"literal": 2, "annotated": 0}
        for role in ("body", "reasoning", "argument"):
            r = rows[f"{role}_{marker}"]
            assert r["strict_ids"] == r["plain_ids"]
            assert r["marker_counts"][marker]["annotated"] == (2 if role == "argument" else 1)


@pytest.fixture(scope="module")
def candidate(meta):
    module = "rl_engine.models.deepseek_v41.prompt_encoding"
    if find_spec(module) is None:
        pytest.skip("row 03 (#1133) required for RL-Kernel checks")
    return import_module(module), import_module("rl_engine.integrations.dsv41.prompt_bridge")


def test_rl_kernel_requires_row_03(meta, monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(probe, "import_module", missing)
    with pytest.raises(RuntimeError, match="Row 03"):
        probe.run_ablation(meta)


def test_rl_kernel_parity(meta, candidate):
    encoding, _ = candidate
    report = probe.run_ablation(meta)
    assert report["contract_version"] == encoding.PROMPT_CONTRACT_VERSION
    assert report["rl_kernel_parity"] == "passed"
    assert report["cases"] == 60 and report["plain_divergences"] == 29


@pytest.fixture(scope="module")
def reference(meta):
    return probe.load_reference(meta)


def test_strict_rejection_and_eos(reference, candidate):
    _, tok = reference
    enc, bridge = candidate
    cases = {c.name: c for c in probe.cases()}
    prompt = enc.encode_messages(cases["two_images"].messages, drop_thinking=False)
    with pytest.raises(TypeError, match="intact prompt"):
        enc.tokenize_prompt(str(prompt), tok)
    with pytest.raises(ValueError, match="invalid special span"):
        enc.tokenize_prompt(enc._Prompt(str(prompt), prompt.special_spans[::-1]), tok)
    for count in (1, 3):
        with pytest.raises(ValueError, match="Found 2 image tokens"):
            enc.prepare_vl_prompt_tokens(prompt, count, tok)
    with pytest.raises(ValueError, match="image special token"):
        enc.encode_messages([{"role": "user", "content": enc.IMAGE_PLACEHOLDER}])

    eos = tok.backend_tokenizer.token_to_id(probe.EOS)
    for name in ("assistant", "chat_history", "two_images"):
        case = cases[name]
        opts = {"thinking_mode": case.mode, "drop_thinking": case.drop_thinking}
        ids, _ = bridge.tokenize_dsv41_messages(case.messages, tok, **opts)
        appended, _ = bridge.tokenize_dsv41_messages(case.messages, tok, append_eos=True, **opts)
        assert eos in ids
        assert appended == (ids if ids[-1] == eos else ids + [eos])
    assert enc.append_eos_token_id([10, eos, 20, eos], eos) == [10, eos]
    assert enc.append_eos_token_id([10], eos) == [10, eos]


@pytest.mark.parametrize(
    "fault", ["strict", "rollout bridge", "rollout media", "naive_token_at_diff"]
)
def test_parity_rejects_corruption_even_when_plain_diverges(
    reference, candidate, monkeypatch, fault
):
    official, tok = reference
    enc, bridge = candidate
    case = next(c for c in probe.cases() if c.name == "two_images")
    opts = {"thinking_mode": case.mode, "drop_thinking": case.drop_thinking}
    prompt, media = official.encode_messages(case.messages, return_multi_modal_data=True, **opts)
    strict = official.tokenize_prompt(prompt, tok)
    row = probe._observe(case, prompt, media, strict, tok.backend_tokenizer)
    assert row["observed"] == "diverge"
    if fault == "strict":
        monkeypatch.setattr(enc, "tokenize_prompt", lambda *_: strict[:-1])
    elif fault == "naive_token_at_diff":
        check = enc.deepseek_recipe_alignment_check(case.messages, tok, **opts)
        monkeypatch.setattr(
            enc, "deepseek_recipe_alignment_check", lambda *a, **kw: {**check, fault: None}
        )
    else:
        images = media["images"]
        bad = (strict, images[::-1]) if fault == "rollout media" else (strict[:-1], images)
        monkeypatch.setattr(bridge, "tokenize_dsv41_messages", lambda *a, **kw: bad)
    with pytest.raises(ValueError, match=fault):
        probe._check_candidate(case, opts, tok, prompt, media, row, enc, bridge)
