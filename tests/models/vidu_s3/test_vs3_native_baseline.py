# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 40 recorder helpers: latency summaries, ledger comparison, run summary (CPU only)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib

import pytest
import torch

from rl_engine.validation.models.vidu_s3_trajectory import Ledger

_PATH = (
    pathlib.Path(__file__).resolve().parents[3] / "benchmarks" / "vidu_s3" / "native_baseline.py"
)
_spec = importlib.util.spec_from_file_location("vs3_native_baseline", _PATH)
nb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nb)


def test_percentile_interpolates():
    assert nb.percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert nb.percentile([5.0], 99) == 5.0
    assert nb.percentile([1.0, 3.0], 0) == 1.0
    with pytest.raises(ValueError):
        nb.percentile([], 50)


def test_latency_summary_and_rank_max():
    steps = nb.per_chunk_max_over_ranks([[0.1, 0.2], [0.3, 0.1]])
    assert steps == [0.3, 0.2]
    s = nb.latency_summary(steps)
    assert s["count"] == 2 and s["max"] == 0.3 and s["min"] == 0.2
    assert nb.latency_summary([]) == {"count": 0}
    with pytest.raises(ValueError):
        nb.per_chunk_max_over_ranks([[0.1], [0.1, 0.2]])


def _ledger(tweak: tuple[int, str] | None = None, drop: bool = False) -> list[dict]:
    led = Ledger("x")
    for chunk in range(3):
        t = torch.full((2, 2), float(chunk), dtype=torch.bfloat16)
        if tweak == (chunk, "backbone_latent"):
            t[0, 0] += 1
        led.record(t, chunk=chunk, stream="video", name="backbone_latent")
        if not (drop and chunk == 2):
            led.record(torch.full((3,), 7.0), chunk=chunk, stream="video", name="refiner_latent")
    return led.to_json()["entries"]


def test_compare_equal_and_first_drift():
    a = _ledger()
    assert nb.compare_ledgers(a, _ledger())["bitwise_equal"] is True
    cmp = nb.compare_ledgers(a, _ledger(tweak=(1, "backbone_latent")))
    assert cmp["bitwise_equal"] is False
    assert cmp["first_drift"]["chunk"] == 1 and cmp["first_drift"]["name"] == "backbone_latent"
    assert cmp["by_name"]["backbone_latent"] == {"compared": 3, "equal": 2}
    assert cmp["by_name"]["refiner_latent"] == {"compared": 3, "equal": 3}


def test_compare_flags_missing_and_extra():
    full, short = _ledger(), _ledger(drop=True)
    assert nb.compare_ledgers(full, short)["first_drift"]["reason"] == "missing in candidate"
    extra = nb.compare_ledgers(short, full)
    assert extra["extra_in_candidate"] == 1 and extra["bitwise_equal"] is False


def test_attention_path_by_capability():
    assert nb.attention_path((9, 0)).startswith("sageattn") and "sm90" in nb.attention_path((9, 0))
    assert nb.attention_path((10, 0)).startswith("flash_attn")
    assert nb.attention_path((8, 0)) == "unsupported"


def test_summarize_run_has_no_digest_or_path(tmp_path):
    run = tmp_path / "rep0"
    (run / "private").mkdir(parents=True)
    for r in range(nb.WORLD):
        calls = [
            {"role": "backbone", "index": i, "seconds": 0.4 + 0.01 * r + 0.1 * (i == 0)}
            for i in range(5)
        ]
        calls += [{"role": "refiner", "index": i, "seconds": 0.2} for i in range(4)]
        (run / f"chunk_log-rank{r}.json").write_text(
            json.dumps(
                {
                    "rank": r,
                    "calls": calls,
                    "all_finite": True,
                    "outputs": {
                        "backbone_latent": {"dtype": "torch.bfloat16", "shape": [1, 48, 2, 8, 8]}
                    },
                    "env": {
                        "torch": "2.11.0+cu130",
                        "gpu": "X",
                        "capability": [9, 0],
                        "attention_path": nb.attention_path((9, 0)),
                    },
                }
            )
        )
    (run / "private" / "run_meta.json").write_text(
        json.dumps({"config": {"task": "avatar", "variant": "mini"}})
    )
    (run / "private" / "upstream_report.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "seconds_after_process_group_init": 12.0,
                "ranks": [
                    {
                        "stages": [
                            {
                                "name": "backbone",
                                "seconds": 3.0,
                                "peak_allocated_bytes": 1,
                                "peak_reserved_bytes": 2,
                                "extra": "dropped",
                            }
                        ],
                        "libraries": {"triton": "3.x"},
                    }
                ],
                "checkpoints": {
                    "backbone": {
                        "kind": "mini",
                        "task": "avatar",
                        "gemm_backend": "int8",
                        "quantization": "symmetric-groupwise-w8a8",
                        "source_header_sha256": "ab",
                        "tensors": 852,
                        "shards": ["a", "b"],
                        "source": "private-name.safetensors",
                    }
                },
                "media": {
                    "probe": {"streams": [{"codec_type": "video"}], "format": {"duration": "4.0"}},
                    "generated_frame_mean_abs_delta": 0.1,
                    "file_sha256": "deadbeef",
                },
            }
        )
    )
    rep = nb.summarize_run(run)
    text = json.dumps(rep)
    assert "deadbeef" not in text and "private-name" not in text and "extra" not in text
    assert rep["latency"]["backbone"]["per_call_seconds"][0] == pytest.approx(0.53)
    assert rep["latency"]["backbone"]["after_first"]["count"] == 4
    assert rep["latency"]["backbone"]["steady"]["count"] == 3
    assert rep["realtime"]["backbone_keeps_up"] is True
    assert rep["finite"] is True and rep["env"]["attention_path"].startswith("sageattn")
    assert rep["realtime"]["chunk_seconds_of_video"] == 0.5

    (run / "private" / "run_meta.json").write_text(
        json.dumps({"config": {"task": "editing", "variant": "mini"}})
    )
    edit = nb.summarize_run(run)["realtime"]
    assert edit["chunk_seconds_of_video"] == pytest.approx(1 / 6)
    assert edit["backbone_keeps_up"] is False  # 0.4 s per 1/6 s of video

    log = json.loads((run / "chunk_log-rank0.json").read_text())
    log["calls"] = [c for c in log["calls"] if c["role"] != "refiner"]
    (run / "chunk_log-rank0.json").write_text(json.dumps(log))
    with pytest.raises(ValueError, match="different number of calls"):
        nb.summarize_run(run)


def test_two_empty_ledgers_are_not_a_pass():
    cmp = nb.compare_ledgers([], [])
    assert cmp["compared"] == 0 and cmp["bitwise_equal"] is False


def _write_rep(run, rep, entries):
    private = run / f"rep{rep}" / "private"
    private.mkdir(parents=True)
    for r in range(nb.WORLD):
        (private / f"ledger-rank{r}.json").write_text(json.dumps({"entries": entries}))


def test_every_repeat_is_compared_with_the_first(tmp_path):
    good, bad = _ledger(), _ledger(tweak=(1, "backbone_latent"))
    for i, entries in enumerate((good, bad, good)):  # only the middle repeat drifts
        _write_rep(tmp_path, i, entries)
    cmp = nb.compare_repeats(tmp_path, 3)
    assert cmp["bitwise_equal"] is False
    assert cmp["equal_to_rep0"] == {"rep1": False, "rep2": True}
    assert cmp["detail_of_repeat"] == 1 and cmp["per_rank"][0]["first_drift"]["chunk"] == 1
    _write_rep(tmp_path / "ok", 0, good)
    _write_rep(tmp_path / "ok", 1, good)
    assert nb.compare_repeats(tmp_path / "ok", 2)["bitwise_equal"] is True
    with pytest.raises(ValueError):
        nb.compare_repeats(tmp_path, 1)


def test_seed_is_read_from_the_spawned_command():
    cmd = ["python", "-m", "torch.distributed.run", "--task", "avatar", "--seed", "42"]
    assert nb.spawned_seed(cmd) == 42
    assert nb.spawned_seed([*cmd[:-1], "7"]) == 7
    assert nb.spawned_seed(cmd[:-2]) is None  # unknown is recorded as unknown, not as 42


def test_flag_reads_both_spellings():
    assert nb._flag(["avatar", "--seed", "7"], "--seed", 42) == "7"
    assert nb._flag(["avatar", "--seed=7"], "--seed", 42) == "7"
    assert nb._flag(["avatar"], "--seed", 42) == 42
    assert nb._flag(["avatar", "--duration"], "--duration", None) is None


def test_recorded_cli_args_keep_flags_and_drop_paths():
    args = ["avatar", "--image", "/data/a.png", "--audio=/data/b.wav", "--duration", "4"]
    assert nb.redact_args(args) == [
        "avatar",
        "--image",
        "<path>",
        "--audio=<path>",
        "--duration",
        "4",
    ]


def test_fewer_than_one_repeat_is_refused():
    assert nb.run(argparse.Namespace(repeat=0), ["avatar"]) == 2
