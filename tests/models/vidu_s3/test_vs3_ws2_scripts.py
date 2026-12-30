# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""WS2 matrix layouts and charts (RFC #1015 rows 34-36), without GPUs."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest
import torch

from rl_engine.reference.vidu_s3 import ops

_DIR = pathlib.Path(__file__).resolve().parents[3] / "benchmarks/distributed"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_group_sizes_keep_only_divisors_of_the_world():
    m = _load("vidu_s3_ws2_matrix")
    assert m.group_sizes("1,2,4,8", 8) == ([1, 2, 4, 8], [])
    assert m.group_sizes("1,2,4,8,16", 24) == ([1, 2, 4, 8], [16])
    assert m.group_sizes("1,2,4,8", 4) == ([1, 2, 4], [8])
    for world in (4, 6, 8, 16, 24):
        for size in m.group_sizes("1,2,4,8,16", world)[0]:
            for strided in (False, True):
                ranks = sorted(r for g in m.groups(world, size, strided) for r in g)
                assert ranks == list(range(world))


def test_strided_layouts_never_repeat_a_plain_group():
    m = _load("vidu_s3_ws2_matrix")
    tps = [1, 2, 4, 8]
    assert m.tp_layouts(8, 1, tps) == [(n, False) for n in tps]
    assert [n for n, strided in m.tp_layouts(8, 2, tps) if strided] == [2, 4]
    assert [n for n, strided in m.tp_layouts(16, 2, tps) if strided] == [2, 4, 8]
    for size, strided in m.tp_layouts(8, 2, tps):
        if strided:
            assert m.groups(8, size, True) != m.groups(8, size, False)


def _tp_cells() -> list[dict]:
    """The cells the TP matrix writes that the charts read, two ranks each."""
    cells = []
    for rank in (0, 1):
        for n in (1, 2, 4, 8):
            for layer in (0, 1):
                cells.append(
                    {"cell": f"block-tp{n}", "layer": layer, "ms": 9.0 / n + rank, "equal": True}
                )
            row = {"name": "a_proj", "equal": n == 1, "mismatch": n, "numel": 100}
            cells.append({"cell": f"released-row-tp{n}", "layer": 1, "rows": [row]})
            cells.append({"cell": f"strict-row-tp{n}", "layer": 1, "equal": True})
    return cells


def _run_plot(plot, tmp_path, monkeypatch, cells, *extra):
    src, out = tmp_path / "ws2.json", tmp_path / "charts"
    src.write_text(json.dumps({"cells": cells}))
    argv = ["plot", "--fwd", str(src), *(str(src) if a == "SRC" else a for a in extra)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out-dir", str(out)])
    plot.main()
    return {p.name for p in out.glob("*.png")}


def test_tp_charts_need_only_the_tp_cells(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    names = _run_plot(_load("plot_vidu_s3_ws2"), tmp_path, monkeypatch, _tp_cells())
    assert names == {"ws2_tp_accuracy.png", "ws2_tp_latency.png"}


def test_bitwise_chart_is_refused_when_any_rank_differs(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    cells = _tp_cells()
    last = [c for c in cells if c["cell"] == "block-tp4" and c["layer"] == 1][-1]
    last["equal"] = False
    with pytest.raises(ValueError, match="block-tp4"):
        _run_plot(_load("plot_vidu_s3_ws2"), tmp_path, monkeypatch, cells)


def test_strict_series_needs_an_equal_a_proj_on_every_rank(tmp_path, monkeypatch):
    """Equal block outputs do not show that the ``a_proj`` output itself is equal."""
    pytest.importorskip("matplotlib")
    plot, cells = _load("plot_vidu_s3_ws2"), _tp_cells()
    [c for c in cells if c["cell"] == "strict-row-tp4"][-1]["equal"] = False
    with pytest.raises(ValueError, match="strict-row-tp4"):
        _run_plot(plot, tmp_path, monkeypatch, cells)


def test_released_bars_are_not_clipped_or_called_bitwise(tmp_path, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    plot, shown = _load("plot_vidu_s3_ws2"), {}

    def keep(fig):
        ax = fig.axes[0]
        shown.setdefault("top", ax.get_ylim()[1])
        shown.setdefault("text", [t.get_text() for t in ax.texts])

    monkeypatch.setattr(plt, "close", keep)
    cells = _tp_cells()
    for cell in cells:
        if cell["cell"].startswith("released-row"):
            cell["rows"][0]["mismatch"] = {"2": 0, "4": 90, "8": 99}.get(cell["cell"][-1], 0)
    _run_plot(plot, tmp_path, monkeypatch, cells)
    assert shown["top"] > 99
    assert shown["text"] == ["0", "90%", "99%"] + ["0 (bitwise)"] * 3


def test_missing_cell_is_an_error_not_zero_ms(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    cells = [c for c in _tp_cells() if (c["cell"], c["layer"]) != ("block-tp2", 0)]
    with pytest.raises(KeyError):
        _run_plot(_load("plot_vidu_s3_ws2"), tmp_path, monkeypatch, cells)


def _ep_cells(skip_autograd: bool = False) -> list[dict]:
    """What the row 36 matrix adds."""
    cells = [
        {"cell": name.format(n), "layer": 1, "ms": 5.0 + rank, "equal": True}
        for rank in (0, 1)
        for n in (1, 2, 4, 8)
        for name in ("block-tp{}-ep", "moe-grad-tp{}", "moe-grad-ep{}")
    ]
    rows = [{"name": f"rel_{n}", "rel": 1e-3} for n in ("x", "fc1", "fc2", "proj", "gate")]
    auto: dict = {"cell": "strict-grad-vs-autograd", "layer": 1}
    return [*cells, auto | ({"skipped": "out of memory"} if skip_autograd else {"rows": rows})]


def test_ep_charts_and_a_skipped_autograd_cell(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    plot, tp = _load("plot_vidu_s3_ws2"), {"ws2_tp_accuracy.png", "ws2_tp_latency.png"}
    for skip in (False, True):
        root = tmp_path / str(skip)
        root.mkdir()
        cells = _tp_cells() + _ep_cells(skip)
        names = _run_plot(plot, root, monkeypatch, cells, "--grad", "SRC")
        assert names == tp | {"ws2_ep_latency.png"} | (set() if skip else {"ws2_grad_error.png"})


def test_autograd_chart_is_dropped_when_any_rank_skipped(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    done, skipped = _ep_cells()[-1], _ep_cells(True)[-1]
    for i, order in enumerate(([done, skipped], [skipped, done])):
        root = tmp_path / str(i)
        root.mkdir()
        cells = _tp_cells() + _ep_cells()[:-1] + order
        names = _run_plot(_load("plot_vidu_s3_ws2"), root, monkeypatch, cells, "--grad", "SRC")
        assert "ws2_grad_error.png" not in names and "ws2_ep_latency.png" in names


def test_ep_chart_is_refused_when_a_gradient_differs(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    cells = _tp_cells() + _ep_cells()
    next(c for c in cells if c["cell"] == "moe-grad-ep4")["equal"] = False
    with pytest.raises(ValueError, match="moe-grad-ep4"):
        _run_plot(_load("plot_vidu_s3_ws2"), tmp_path, monkeypatch, cells, "--grad", "SRC")


def test_optional_outputs_missing_on_one_side_are_mismatches():
    m = _load("vidu_s3_ws2_matrix")
    k = torch.ones(2, 4, 8)
    routing = ops.Routing(torch.ones(4, 2), torch.zeros(4, 2, dtype=torch.int64), torch.ones(4, 8))
    heads, half = slice(0, 2), lambda t: t[:2]
    assert m.kv_rows(("k", "v"), None, None, heads) == []
    assert m.routing_rows("r", None, None, half) == []
    assert all(r["equal"] for r in m.kv_rows(("k", "v"), (k[:, heads], k[:, heads]), (k, k), heads))
    local = ops.Routing(*(half(t) for t in routing[:3]))
    assert all(r["equal"] for r in m.routing_rows("r", local, routing, half))
    for rows in (
        m.kv_rows(("k", "v"), None, (k, k), heads),
        m.kv_rows(("k", "v"), (k, k), None, heads),
        m.routing_rows("r", None, routing, half),
        m.routing_rows("r", local, None, half),
    ):
        assert rows and not any(r["equal"] for r in rows)
