# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Probe of the strict profile: which reports pass, and how another card gets its entry."""

import copy
import json
import math
import os
from functools import partial

import pytest
import torch

from rl_engine.validation.models.longcat_video_avatar import strict_probe, strict_profile
from rl_engine.validation.models.longcat_video_avatar.strict_probe import (
    check_report,
    compare_reports,
    error_over_tier,
    main,
    run_probe,
)
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    RunRecord,
    StrictProfileError,
    current_profile_id,
    load_profiles,
)

FORWARD = "flash_attn::_flash_attn_forward"
BACKWARD = "flash_attn::_flash_attn_backward"
# Output and gradients of each case, written out by hand.
PARTS = {
    "self_attention": 4,
    "audio_attention": 4,
    "text_attention": 4,
    "linear": 3,
    "linear_fp32": 3,
    "linear_bias": 4,
    "linear_bias_fp32": 4,
    "layer_norm": 2,
    "layer_norm_fp32": 2,
    "patch_embedding": 4,
}
TENSORS = [
    f"{case}.{part}"
    for case, count in PARTS.items()
    for part in ["output", "gradient0", "gradient1", "gradient2"][:count]
]


def report(run_id="a" * 32, **changes):
    """A valid report of the first registered profile."""
    profile_id, profile = next(iter(load_profiles().items()))
    routes = {route: 2 for route in profile["components"]["dit"]}
    routes |= {FORWARD: 4, f"{BACKWARD}[deterministic]": 4}
    sizes = {"peak_allocated_gib": 2.0, "peak_reserved_gib": 3.0, "total_gib": 94.0}
    fields = {
        "profile_id": profile_id,
        "component": "dit",
        "run_id": run_id,
        "identity": profile["identity"],
        "flags": {**strict_profile.STRICT_FLAGS, "autocast": "none", "torch_compile": False},
        "routes": routes,
        "dtypes": profile["components"]["dit"],
        "memory": {"rank": 0, "world_size": 1, **sizes},
    }
    record = RunRecord.seal(**{**fields, **changes}).to_dict()
    tensors = {name: {"sha256": [name, name], "error_over_tier": 0.5} for name in TENSORS}
    return {"record": record, "tensors": tensors}


def refused(text):
    return pytest.raises(StrictProfileError, match=text)


def test_two_processes_compare():
    first, second = report(), report("b" * 32)
    compare_reports(first, second)
    for name in TENSORS:
        other = copy.deepcopy(second)
        other["tensors"][name]["sha256"] = ["other", "other"]
        with refused(name):
            compare_reports(first, other)
    with refused("same run"):
        compare_reports(first, copy.deepcopy(first))


def test_reports_of_two_profiles_do_not_compare(monkeypatch, tmp_path):
    first = report()
    profile = next(iter(load_profiles().values()))
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({**load_profiles(), "other": profile}))
    monkeypatch.setattr(strict_profile, "PROFILES", path)
    with refused("profile"):
        compare_reports(first, report("b" * 32, profile_id="other"))


def test_wrong_reports_are_refused():
    good = report()
    check_report(good)
    for change, message in (
        ({"sha256": ["x", "y"]}, "does not repeat"),
        ({"sha256": ["x"]}, "does not repeat"),
        ({"sha256": []}, "does not repeat"),
        ({"error_over_tier": 1.01}, "tier"),
        ({"error_over_tier": math.nan}, "tier"),
    ):
        wrong = copy.deepcopy(good)
        wrong["tensors"]["text_attention.gradient0"].update(change)
        with refused(message):
            check_report(wrong)
    missing, extra = copy.deepcopy(good), copy.deepcopy(good)
    del missing["tensors"]["linear.output"]
    extra["tensors"]["unknown.output"] = extra["tensors"]["linear.output"]
    for wrong in (missing, extra):
        with refused("tensors"):
            check_report(wrong)

    routes, dtypes = good["record"]["routes"], good["record"]["dtypes"]
    nondeterministic = {**routes, f"{BACKWARD}[nondeterministic]": 4}
    del nondeterministic[f"{BACKWARD}[deterministic]"]
    for change, message in (
        ({"routes": nondeterministic}, "nondeterministic"),
        ({"routes": {**routes, FORWARD: 3}}, "ran 3 times"),
        ({"routes": {k: v for k, v in routes.items() if k != "aten::mm"}}, "aten::mm"),
        ({"dtypes": {**dtypes, "aten::mm": ["bfloat16"]}}, "aten::mm"),
    ):
        with refused(message):
            check_report(report(**change))


def test_error_over_tier_rejects_wrong_values():
    expected = 7 * torch.randn(64, 64, generator=torch.Generator().manual_seed(1210))
    for dtype, op_class, atol in (("bfloat16", "attention", 0.05), ("float32", "reduction", 1e-4)):
        for judgment in ("forward_accuracy", "gradient_accuracy"):
            score = partial(
                error_over_tier,
                expected=expected,
                dtype=dtype,
                op_class=op_class,
                judgment=judgment,
            )
            assert score(expected) == 0
            for wrong in (0, 0.5, 1.1, math.nan, math.inf):
                assert not score(expected * wrong) <= 1
            # Near zero only the absolute part of the tier counts, in units of the RMS.
            shifted = expected.clone().view(-1)
            shifted[expected.abs().argmin()] += 0.5 * atol * expected.square().mean().sqrt()
            assert score(shifted.view(64, 64)) == pytest.approx(0.5, rel=0.02)


@pytest.fixture
def other_card(monkeypatch, tmp_path):
    """Pretend to be on a card without an entry."""
    path = tmp_path / "profiles.json"
    path.write_text(strict_profile.PROFILES.read_text())
    monkeypatch.setattr(strict_profile, "PROFILES", path)
    identity = {**next(iter(load_profiles().values()))["identity"], "device_name": "Other GPU"}
    monkeypatch.setattr(strict_profile, "read_identity", lambda device=None: dict(identity))
    monkeypatch.setattr(strict_probe, "read_identity", strict_profile.read_identity)
    return identity


def test_proposed_entry_is_all_that_another_card_needs(other_card, capsys):
    with refused("--propose"):
        current_profile_id()
    main(["--propose", "other-v1"])
    entry = json.loads(capsys.readouterr().out)
    strict_profile.PROFILES.write_text(json.dumps({**load_profiles(), **entry}))
    assert current_profile_id() == "other-v1"
    check_report(report(profile_id="other-v1", identity=other_card))
    with refused("already"):  # one entry for each card
        main(["--propose", "other-v2"])


def test_wrong_proposals_are_refused(other_card, monkeypatch):
    with refused("already"):
        main(["--propose", next(iter(load_profiles()))])
    for change in ({"device_kind": "cpu"}, {"flash_attn_version": "none"}):
        identity = {**other_card, **change}
        monkeypatch.setattr(strict_probe, "read_identity", lambda identity=identity: identity)
        with refused("needs"):
            main(["--propose", "other-v1"])


def test_command_line_compares_files(tmp_path, capsys):
    paths = [tmp_path / name for name in ("a.json", "b.json", "c.json")]
    other = report("c" * 32)
    other["tensors"]["linear.output"]["sha256"] = ["x", "x"]
    for path, value in zip(paths, (report(), report("b" * 32), other)):
        path.write_text(json.dumps(value))
    main(["--compare", str(paths[0]), str(paths[1])])
    assert f"{len(TENSORS)} tensors" in capsys.readouterr().out
    with refused("linear.output"):
        main(["--compare", str(paths[0]), str(paths[2])])


@pytest.fixture
def card():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":  # cuBLAS has read it by now
        pytest.skip("start pytest with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    try:
        return current_profile_id()
    except StrictProfileError as error:
        pytest.skip(str(error))


def test_probe_repeats(card, tmp_path, monkeypatch):
    graded = []

    def spy(actual, expected, dtype, op_class, judgment):
        graded.append((dtype, op_class, judgment))
        return error_over_tier(actual, expected, dtype, op_class, judgment)

    monkeypatch.setattr(strict_probe, "error_over_tier", spy)
    main(["--out", str(tmp_path / "a.json")])
    assert graded == [
        (
            "float32" if "fp32" in name else "bfloat16",
            "attention" if "attention" in name else "reduction",
            "forward_accuracy" if name.endswith("output") else "gradient_accuracy",
        )
        for name in TENSORS
    ]
    first = json.loads((tmp_path / "a.json").read_text())
    assert list(first["tensors"]) == TENSORS
    for name, tensor in first["tensors"].items():
        print(name, tensor["error_over_tier"])
    compare_reports(first, run_probe())


def test_probe_refuses_a_wrong_kernel(card, monkeypatch):
    flash_attn = pytest.importorskip("flash_attn")
    original = flash_attn.flash_attn_func

    def patched(change):
        def call(*args, **kwargs):
            return change(original(*args, **kwargs))

        monkeypatch.setattr(flash_attn, "flash_attn_func", call)

    patched(lambda x: x * 1.1)
    with refused("self_attention.output"):
        run_probe()
    patched(lambda x: x * math.nan)
    with pytest.raises(ValueError, match="nonfinite values in self_attention.output"):
        run_probe()

    def nondeterministic(*args, deterministic, **kwargs):
        return original(*args, **kwargs)

    monkeypatch.setattr(flash_attn, "flash_attn_func", nondeterministic)
    with refused("nondeterministic"):  # by its route, also when the bits happen to repeat
        run_probe()
