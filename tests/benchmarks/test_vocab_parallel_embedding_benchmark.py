# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import sys

from benchmarks.distributed.benchmark_vocab_parallel_embedding import main


def test_cpu_report_covers_all_modes_without_duplicating_the_reference(tmp_path, monkeypatch):
    output = tmp_path / "results.json"
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--device",
            "cpu",
            "--tokens",
            "1",
            "8",
            "--vocab-size",
            "16",
            "--hidden-size",
            "4",
            "--warmup",
            "1",
            "--iterations",
            "2",
            "--modes",
            "forward",
            "backward",
            "forward_backward",
            "--output",
            str(output),
        ],
    )
    main()
    report = json.loads(output.read_text())
    assert report["tp"] == 1 and report["selected"] == "pytorch"
    assert {(r["tokens"], r["mode"]) for r in report["rows"]} == {
        (t, mode) for t in (1, 8) for mode in ("forward", "backward", "forward_backward")
    }
    for row in report["rows"]:
        assert row["parity"] == "same implementation" and row["pytorch_over_selected"] == 1
        (stats,) = row["providers"].values()
        assert len(stats["samples_ms"]) == 2 and min(stats["samples_ms"]) > 0
        assert stats["peak_extra_bytes"] is None
