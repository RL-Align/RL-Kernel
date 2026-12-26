# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""A0 / C0-C2 bitwise rows and detected controls of the Kimi-K3.1 vision trace (item 58)."""

import os

for _k, _v in {"CUBLAS_WORKSPACE_CONFIG": ":16:8", "CUBLASLT_WORKSPACE_SIZE": "1"}.items():
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import torch  # noqa: E402

from rl_engine.contracts.diagnostics import k31_moonvit as axes  # noqa: E402
from rl_engine.validation.k31_vision import moonvit_trace as T  # noqa: E402

WEIGHTS_DIR = os.environ.get("K31_VISION_WEIGHTS", "/root/autodl-tmp/work/k31_vision")


def _rec(x, keep=True):
    return T.StageRecord(tuple(x.shape), "bfloat16", T.sha(x), x.clone() if keep else None)


def test_first_divergence_locates_the_element():
    a = torch.zeros(4, 6, dtype=torch.bfloat16)
    b = a.clone()
    assert T.first_divergence(_rec(a), _rec(b)) is None
    b[2, 3] = 1.0
    b[3, 0] = 2.0
    d = T.first_divergence(_rec(a), _rec(b))
    assert d["element"] == [2, 3] and d["num_differing"] == 2 and d["value_b"] == 1.0
    assert T.first_divergence(_rec(a, False), _rec(b, False))["element"].startswith("n/a")


def test_compare_records_reports_first_divergent_stage():
    a = torch.zeros(2, 2, dtype=torch.bfloat16)
    b = a.clone()
    b[0, 0] = 1
    ra = {0: {"s0": _rec(a), "s1": _rec(a)}}
    rb = {0: {"s0": _rec(a), "s1": _rec(b)}}
    out = T.compare_records(ra, rb)
    assert out["divergent_stage_images"] == 1
    assert out["per_image"][0]["first_divergent_stage"] == "s1"


def test_image_set_and_placeholder_counts_need_no_gpu():
    cases = T.build_image_set()
    names = [c.name for c in cases]
    assert len(set(names)) == len(names) >= 9
    rows = T.placeholder_check(cases)
    assert rows and all(r["match"] for r in rows)
    side = next(r for r in rows if r["image"] == "sideclamp_100x20000")
    assert side["grid_thw"] == [1, 4, 512] and side["processor_num_tokens"] == 512
    assert T.synth_image(5, 7, 3).tobytes() == T.synth_image(5, 7, 3).tobytes()


needs_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.path.isdir(WEIGHTS_DIR)),
    reason=f"needs a CUDA device and the K3.1 vision weights at {WEIGHTS_DIR}",
)


@pytest.fixture(scope="module")
def trace():
    if not (torch.cuda.is_available() and os.path.isdir(WEIGHTS_DIR)):
        pytest.skip(f"needs a CUDA device and the K3.1 vision weights at {WEIGHTS_DIR}")
    return T.run_trace(WEIGHTS_DIR, with_cublas_child=True)


@needs_gpu
def test_strict_rows_are_bitwise(trace):
    rows = {r["row"]: r for r in trace["rows"]}
    for rid in axes.BITWISE_ROWS:
        r = rows[rid]
        assert r["bitwise_identical"], (rid, r["per_image"])
        assert r["divergent_stage_images"] == 0 and r["images_divergent"] == 0


@needs_gpu
def test_negative_controls_are_detected(trace):
    rows = {r["row"]: r for r in trace["rows"]}
    for rid in axes.DETECTED_CONTROLS:
        r = rows[rid]
        assert not r["bitwise_identical"] and r["images_divergent"] > 0, rid
        first = next(v for v in r["per_image"].values() if v["divergent_stages"])
        assert first["first_divergent_stage"] == "patch_embed" or rid == "A4"
    # A1b (cuBLAS on both sides) and the cuBLAS-default child are reported, whichever way
    assert "A1b" in rows
    ctl = trace["control_a_cublas_default"]
    assert isinstance(ctl["drifts"], bool) and ctl["images"] == len(trace["images"])


@needs_gpu
def test_soft_token_counts_match_the_processor(trace):
    assert trace["placeholder_check"] and all(p["match"] for p in trace["placeholder_check"])
    by = {i["name"]: i for i in trace["images"]}
    fp = trace["fingerprints_packed_strict"]
    for name, info in by.items():
        proj = fp[name]["projector"]
        assert proj["shape"] == [info["soft_tokens"], 7168] and proj["dtype"] == "bfloat16"
        assert len(fp[name]) == 30


@needs_gpu
def test_reference_drift_is_reported_and_small(trace):
    drift = trace["reference_drift"]
    assert drift
    for name, d in drift.items():
        assert 0 <= d["final_rel_fro"] < 0.1, (name, d["final_rel_fro"])


@needs_gpu
def test_each_attention_backend_is_internally_strict_and_they_differ():
    from rl_engine.contracts.operators.k31_moonvit import StrictConfig
    from rl_engine.ops.multimodal.moonvit3d import K31MoonViTStrict
    from rl_engine.reference.multimodal.moonvit3d import MoonViTConfig, load_vision_weights

    cfg = MoonViTConfig()
    enc = K31MoonViTStrict(load_vision_weights(WEIGHTS_DIR, cfg, "cuda"), cfg, "cuda")
    cases = [
        c for c in T.build_image_set() if c.prepared.grid_thw[1] * c.prepared.grid_thw[2] < 900
    ]
    n = len(cases)
    runner = T.RowRunner(enc, cases)
    finals = {}
    for backend in ("flash", "deterministic"):
        conf = StrictConfig(attention=backend)
        packed = runner.packed(list(range(n)), conf)
        assert T.compare_records(packed, runner.alone(conf))["divergent_stage_images"] == 0
        assert (
            T.compare_records(packed, runner.packed(list(reversed(range(n))), conf))[
                "divergent_stage_images"
            ]
            == 0
        )
        for rep in range(5):  # run-to-run
            again = runner.packed(list(range(n)), conf, tag=f"rep{rep}")
            assert T.compare_records(packed, again)["divergent_stage_images"] == 0
        finals[backend] = packed
    drift = T.compare_records(finals["flash"], finals["deterministic"])
    assert drift["divergent_stage_images"] > 0  # different contracts
