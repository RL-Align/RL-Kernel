# SPDX-License-Identifier: Apache-2.0
"""CPU contract checks for the checkpoint-backed Ascend driver."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.orchestrators.verl import dense_consistency as dense


def test_profile_pair():
    config = dense.paired_config()
    assert set(config["roles"]) == {"native", "rl_kernel"}
    assert config["tokens"] == 2


def test_bitwise_includes_signed_zero_and_last_token():
    rows = [{"logp": -1.0}, {"logp": -0.0}]
    result = dense.compare(rows, [-1.0, 0.0])
    assert result["valid_tokens"] == 2
    assert result["first_difference"] == 1
    assert result["bit_mismatches"] == 1
    assert result["max_abs_diff"] == 0
    assert dense.compare(rows, [-1.0, -0.0])["bit_mismatches"] == 0


@pytest.mark.parametrize("scores", [[], [1.0, 2.0], [float("nan")], [float("-inf")], [[-1.0]]])
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        dense.compare([{"logp": -1.0}], scores)


def test_digest_on_bf16():
    w = torch.zeros(4, dtype=torch.bfloat16)
    assert dense.digest(w) == dense.digest(w.clone())
    assert dense.digest(w) != dense.digest(w + 1)


class Engine:
    def __init__(self, fault):
        self.llm_engine = self
        self.fault = fault
        self.counter = 0
        self.resets = 0

    def has_unfinished_requests(self):
        return self.counter > 0 and self.fault == "busy"

    def reset_prefix_cache(self):
        self.resets += 1
        return self.fault != "cache"

    def apply_model(self, fn):
        if fn is dense.read_worker:
            if self.fault == "head":
                return [(self.phase, self.weight, 0)]
            if self.fault == "readback":
                return [(self.phase, "unexpected", self.counter)]
            return [(self.phase, self.weight, self.counter)]
        if self.fault == "empty":
            return []
        self.phase = fn.keywords["phase"]
        self.weight = self.phase
        ack = {"version": self.phase, "weight": self.weight}
        if self.phase == "v1":
            assert self.resets == 1
            if self.fault == "stale":
                ack["weight"] = "v0"
            if self.fault == "missing":
                return []
        return [ack]

    def generate(self, inputs, params, use_tqdm):
        self.counter += 1
        prefix = inputs[0]["prompt_token_ids"]
        out = SimpleNamespace(token_ids=[42], logprobs=[{42: SimpleNamespace(logprob=-0.5)}])
        return [
            SimpleNamespace(
                request_id="old" if self.fault == "reuse" else str(self.counter),
                prompt_token_ids=prefix,
                outputs=[out],
                finished=True,
            )
        ]


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "busy",
        "cache",
        "stale",
        "missing",
        "reuse",
        "unchanged",
        "actor",
        "drift",
        "head",
        "readback",
        "empty",
    ],
)
def test_version_boundaries(tmp_path, monkeypatch, fault):
    def actor(cmd, **kwargs):
        folder, phase = Path(cmd[-2]), cmd[-1]
        data = json.loads((folder / f"{phase}.json").read_text())
        assert data["rows"] == [{"prefix": [7], "target": 42}, {"prefix": [7, 42], "target": 42}]
        scores = [-0.5, -0.5]
        if phase == "v1" and fault == "drift":
            scores[-1] = -0.51
        record = {
            "phase": phase,
            "weight": "v0" if fault == "actor" else phase,
            "logprobs": scores,
            "updated_weight": "v0" if fault == "unchanged" else "v1",
        }
        (folder / f"{phase}-actor.json").write_text(json.dumps(record))

    monkeypatch.setattr(dense.subprocess, "run", actor)
    engine = Engine(fault)
    config = {"role": "rl_kernel", "prompt": [7], "tokens": 2}
    report = {"phases": {}, "passed": False}
    if fault not in (None, "drift"):
        with pytest.raises(RuntimeError):
            dense.run(engine, None, config, tmp_path, report, "python", None)
        assert not report["passed"]
        return
    dense.run(engine, None, config, tmp_path, report, "python", None)
    assert engine.counter == 4 and engine.resets == 1
    assert report["bit_mismatches"] == int(fault == "drift")
    assert report["passed"] is (fault is None)
