# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import sys

import pytest
import torch

from benchmarks.distributed.benchmark_vocab_parallel_embedding import _sample_ids, main


@pytest.mark.parametrize("fraction", [0.0, 0.5, 0.9, 1.0])
def test_hot_id_frequency_is_reproducible_across_ranks(fraction):
    ids = _sample_ids(101, 8, torch.Generator().manual_seed(9), fraction)
    assert torch.equal(ids, _sample_ids(101, 8, torch.Generator().manual_seed(9), fraction))
    assert (ids == 0).sum().item() == int(101 * fraction)
    assert 0 <= ids.min() and ids.max() < 8


@pytest.mark.parametrize(
    ("fraction", "vocab_size", "message"),
    [
        ("-0.1", "8", "between 0 and 1"),
        ("1.1", "8", "between 0 and 1"),
        ("nan", "8", "between 0 and 1"),
        ("0.5", "1", "at least two vocabulary rows"),
    ],
)
def test_invalid_hot_id_distribution(fraction, vocab_size, message, monkeypatch, capsys):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    args = [
        "benchmark",
        "--device",
        "cpu",
        "--vocab-size",
        vocab_size,
        "--hot-id-fraction",
        fraction,
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit, match="2"):
        main()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("fraction", [None, 0.5, 1.0])
def test_cpu_report_covers_all_modes_without_duplicating_the_reference(
    tmp_path, monkeypatch, fraction
):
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
            *(["--hot-id-fraction", str(fraction)] if fraction is not None else []),
        ],
    )
    main()
    report = json.loads(output.read_text())
    assert report["tp"] == 1 and report["selected"] == "pytorch"
    assert report["hot_id_fraction"] == fraction
    assert {(r["tokens"], r["mode"]) for r in report["rows"]} == {
        (t, mode) for t in (1, 8) for mode in ("forward", "backward", "forward_backward")
    }
    for row in report["rows"]:
        if fraction is not None:
            assert row["id_zero_count"] == int(row["tokens"] * fraction)
        assert row["parity"] == "same implementation" and row["pytorch_over_selected"] == 1
        (stats,) = row["providers"].values()
        assert len(stats["samples_ms"]) == 2 and min(stats["samples_ms"]) > 0
        assert stats["peak_extra_bytes"] is None
