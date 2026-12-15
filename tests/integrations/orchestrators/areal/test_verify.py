# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Coverage for judging a finished AReaL run from its readbacks.

The verdict is what turns "the run exited 0" into "every route the mode claims
actually executed", so the tests are built from readback files on disk rather
than from live integration objects.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal import verify

_TREE = {"RL_KERNEL_STRICT_CANONICAL_TP": "4"}


def _payload(
    *,
    target: str,
    modules=("attention", "ffn", "logp"),
    calls: int = 1,
    fallbacks=(),
    layout=_TREE,
):
    cases: dict[str, dict[str, object]] = {}
    for module in ("attention", "ffn", "logp"):
        selected = "R/R" if module in modules else "P/P"
        key = f"{target}_implementation"
        cases[module] = {
            "module": module,
            "case_id": selected,
            "training_implementation": "rl_kernel" if selected == "R/R" else "production",
            "rollout_implementation": "rl_kernel" if selected == "R/R" else "production",
            "purpose": "test",
            "diagnostic_axes": [],
        }
        cases[module][key] = "rl_kernel" if selected == "R/R" else "production"
    operators = {
        module: {
            "framework": "megatron" if target == "training" else "vllm",
            "target": target,
            "module": module,
            "case_id": "R/R",
            "implementation": "rl_kernel",
            "backend_id": f"rlkernel.{module}.core",
            "call_count": calls,
            "execution_mode": "eager",
            "provenance": {"runtime_platform": "cuda"},
        }
        for module in modules
    }
    return {
        "framework": "megatron" if target == "training" else "vllm",
        "target": target,
        "plan": {"schema_version": "rlkernel.debug_matrix.v1", "cases": cases},
        "canonical_layout": layout,
        "installed_hooks": {module: f"fake.{module}.forward" for module in modules},
        "fallbacks": list(fallbacks),
        "profile_calls": {},
        "operators": operators,
    }


def _write(directory: Path, name: str, payload) -> Path:
    path = directory / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _both_sides(directory: Path, **kwargs) -> None:
    _write(directory, "megatron-training-1.json", _payload(target="training", **kwargs))
    _write(directory, "vllm-rollout-1.json", _payload(target="rollout", **kwargs))


def test_a_run_with_both_sides_ready_is_ok(tmp_path: Path) -> None:
    _both_sides(tmp_path)

    verdict = verify.check_directory(tmp_path)

    assert verdict.ok
    assert len(verdict.files) == 2
    assert verdict.failures() == []


def test_a_missing_rollout_side_is_not_ok(tmp_path: Path) -> None:
    _write(tmp_path, "megatron-training-1.json", _payload(target="training"))

    verdict = verify.check_directory(tmp_path)

    assert not verdict.ok
    assert verdict.missing_targets == ("rollout",)
    assert verdict.failures() == ["no readback for target rollout"]


def test_a_route_that_never_ran_fails_the_run(tmp_path: Path) -> None:
    _both_sides(tmp_path, calls=0)

    verdict = verify.check_directory(tmp_path)

    assert not verdict.ok
    assert any("zero calls" in problem for problem in verdict.failures())


def test_a_native_run_is_refused_unless_explicitly_allowed(tmp_path: Path) -> None:
    _both_sides(tmp_path, modules=())

    refused = verify.check_directory(tmp_path)
    allowed = verify.check_directory(tmp_path, require_strict=False)

    assert not refused.ok
    assert any("selects no RL-Kernel route" in problem for problem in refused.failures())
    assert allowed.ok


def test_readbacks_for_other_targets_are_ignored(tmp_path: Path) -> None:
    _write(tmp_path, "megatron-training-1.json", _payload(target="training"))
    _write(tmp_path, "vllm-rollout-1.json", _payload(target="rollout"))
    _write(tmp_path, "ref-training-1.json", _payload(target="ref"))

    verdict = verify.check_directory(tmp_path)

    assert verdict.ok
    assert {verdict.target for verdict in verdict.files} == {"training", "rollout"}


def test_a_fallback_recorded_on_either_side_fails_the_run(tmp_path: Path) -> None:
    _both_sides(tmp_path, fallbacks=[{"module": "ffn", "reason": "unsupported"}])

    verdict = verify.check_directory(tmp_path)

    assert not verdict.ok
    assert all(any("fallbacks" in problem for problem in [f]) for f in verdict.failures())


def test_unreadable_json_is_reported_not_swallowed(tmp_path: Path) -> None:
    _both_sides(tmp_path)
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")

    verdict = verify.check_directory(tmp_path)

    assert not verdict.ok
    assert any("unreadable readback" in problem for problem in verdict.failures())


def test_a_missing_directory_fails(tmp_path: Path) -> None:
    verdict = verify.check_directory(tmp_path / "nope")

    assert not verdict.ok
    assert set(verdict.missing_targets) == {"training", "rollout"}


def test_verdict_serializes(tmp_path: Path) -> None:
    _both_sides(tmp_path)

    payload = verify.check_directory(tmp_path).to_dict()

    assert payload["schema_version"] == 1
    assert payload["ok"] is True
    assert payload["expected_targets"] == ["training", "rollout"]
    assert len(payload["files"]) == 2


def test_cli_exit_codes_and_output(tmp_path: Path, capsys) -> None:
    _both_sides(tmp_path)

    assert verify.main(["--readbacks", str(tmp_path)]) == 0
    assert "strict-ready" in capsys.readouterr().out

    _write(tmp_path, "megatron-training-2.json", _payload(target="training", calls=0))
    assert verify.main(["--readbacks", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    assert "NOT strict-ready" in output
    assert "zero calls" in output


def test_cli_json_output(tmp_path: Path, capsys) -> None:
    _both_sides(tmp_path)

    assert verify.main(["--readbacks", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True


def test_cli_accepts_a_custom_expected_target(tmp_path: Path) -> None:
    _write(tmp_path, "megatron-training-1.json", _payload(target="training"))

    assert verify.main(["--readbacks", str(tmp_path), "--expect-target", "training"]) == 0


def test_two_sides_with_different_layouts_are_refused(tmp_path: Path) -> None:
    """Every route can execute and the numbers still not be comparable."""
    _write(
        tmp_path,
        "megatron-training-1.json",
        _payload(target="training", layout={"RL_KERNEL_STRICT_CANONICAL_TP": "4"}),
    )
    _write(
        tmp_path,
        "vllm-rollout-1.json",
        _payload(target="rollout", layout={"RL_KERNEL_STRICT_CANONICAL_TP": "2"}),
    )

    verdict = verify.check_directory(tmp_path)

    assert verdict.ok is False
    assert any("different trees" in failure for failure in verdict.failures())


def test_a_side_that_recorded_no_layout_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "megatron-training-1.json", _payload(target="training", layout=None))
    _write(tmp_path, "vllm-rollout-1.json", _payload(target="rollout"))

    verdict = verify.check_directory(tmp_path)

    assert verdict.ok is False
    assert any("records no canonical layout" in failure for failure in verdict.failures())


def test_a_target_that_recorded_two_layouts_is_refused(tmp_path: Path) -> None:
    """One side is several processes; they have to agree with each other too."""
    _write(tmp_path, "megatron-training-1.json", _payload(target="training"))
    _write(tmp_path, "vllm-rollout-1.json", _payload(target="rollout"))
    _write(
        tmp_path,
        "vllm-rollout-2.json",
        _payload(target="rollout", layout={"RL_KERNEL_STRICT_CANONICAL_TP": "8"}),
    )

    verdict = verify.check_directory(tmp_path)

    assert verdict.ok is False
    assert any("more than one reduction layout" in failure for failure in verdict.failures())


def test_a_native_verdict_does_not_judge_the_layout(tmp_path: Path) -> None:
    _write(tmp_path, "megatron-training-1.json", _payload(target="training", layout=None))
    _write(tmp_path, "vllm-rollout-1.json", _payload(target="rollout", layout=None))

    assert verify.check_directory(tmp_path, require_strict=False).ok is True


def test_expected_routes_are_required_in_every_readback(tmp_path: Path) -> None:
    _both_sides(tmp_path)
    _write(tmp_path, "vllm-rollout-2.json", _payload(target="rollout", modules=("logp",)))

    assert verify.check_directory(tmp_path).ok
    verdict = verify.check_directory(tmp_path, expected_routes=iter(("attention", "ffn", "logp")))

    assert not verdict.ok
    assert verdict.failures() == [
        "vllm-rollout-2.json (rollout): plan is missing expected RL-Kernel routes: attention, ffn"
    ]


_LAYOUT = {**_TREE, "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE": "151936"}


@pytest.mark.parametrize(
    "layout",
    [
        None,
        _TREE,
        {**_LAYOUT, "RL_KERNEL_STRICT_CANONICAL_TP": "2"},
        {**_LAYOUT, "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE": "151938"},
    ],
)
def test_expected_layout_is_required_even_if_both_sides_record_the_same_value(
    tmp_path: Path, layout
) -> None:
    _both_sides(tmp_path, layout=layout)

    verdict = verify.check_directory(tmp_path, expected_layout=_LAYOUT)

    assert not verdict.ok
    assert len(verdict.failures()) == 2
    assert all(
        "canonical layout" in problem and "does not match expected" in problem
        for problem in verdict.failures()
    )


@pytest.mark.parametrize("bad", [True, False, -1, 1.1, "1", float("inf"), -float("inf"), None])
def test_invalid_call_counts_reject_persisted_readback(tmp_path: Path, bad) -> None:
    _both_sides(tmp_path)
    path = tmp_path / "megatron-training-1.json"
    payload = json.loads(path.read_text())
    payload["operators"]["attention"]["call_count"] = bad
    path.write_text(json.dumps(payload))
    verdict = verify.check_directory(tmp_path)
    assert not verdict.ok
    assert any("invalid call count" in problem for problem in verdict.failures())


def test_malformed_or_missing_target_is_unreadable(tmp_path: Path) -> None:
    _both_sides(tmp_path)
    (tmp_path / "bad.json").write_text("{}")
    verdict = verify.check_directory(tmp_path)
    assert not verdict.ok
    assert any("missing target" in problem for problem in verdict.unreadable)


@pytest.mark.parametrize("expected", [0, 1, 3])
def test_exact_worker_count_rejects_extras_and_missing_siblings(tmp_path, expected):
    _both_sides(tmp_path)
    _write(tmp_path, "rollout-2.json", _payload(target="rollout"))
    verdict = verify.check_directory(tmp_path, expected_worker_counts={"rollout": expected})
    assert not verdict.ok
    assert verdict.failures() == [f"rollout: expected {expected} worker readbacks, found 2"]
    assert verify.check_directory(tmp_path, expected_worker_counts={"training": 1, "rollout": 2}).ok


def test_strict_rejects_empty_readback_for_another_target(tmp_path):
    _both_sides(tmp_path)
    (tmp_path / "workers").mkdir()
    _write(tmp_path / "workers", "ref.json", _payload(target="ref", modules=()))
    verdict = verify.check_directory(tmp_path, expected_targets=("training",))
    assert not verdict.ok
    assert verdict.failures() == ["ref.json (ref): empty or missing operators"]


def test_cli_expected_worker_counts(tmp_path, capsys):
    _both_sides(tmp_path)
    argv = ["--readbacks", str(tmp_path), "--expected-training-workers", "1"]
    assert verify.main([*argv, "--expected-rollout-workers", "1"]) == 0
    assert verify.main([*argv, "--expected-rollout-workers", "2"]) == 1
    assert "rollout: expected 2 worker readbacks, found 1" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("bound", "executed", "expected_ok"),
    [
        ({"qkv": 2, "o_proj": 2}, {"qkv": 4, "o_proj": 4}, True),
        ({"qkv": 0, "o_proj": 2}, {"qkv": 4, "o_proj": 4}, False),
        ({"qkv": 2, "o_proj": 2}, {"qkv": 4, "o_proj": 0}, False),
    ],
)
def test_verify_enforces_rollout_strict_projection_counts(
    tmp_path: Path, bound, executed, expected_ok: bool
) -> None:
    _write(tmp_path, "megatron-training-1.json", _payload(target="training"))
    rollout = _payload(target="rollout")
    rollout["operators"]["attention"]["provenance"] = {
        "runtime_platform": "cuda",
        "execution": {
            "runtime_platform": "cuda",
            "deterministic_projection": {
                "backend_id": "rlkernel.cuda.gemm.cublaslt_nosplitk.v1",
                "bound_projections": bound,
                "executed_projections": executed,
            },
        },
    }
    _write(tmp_path, "vllm-rollout-1.json", rollout)
    verdict = verify.check_directory(tmp_path)
    assert verdict.ok is expected_ok
    if not expected_ok:
        assert any("unverified-projection" in failure for failure in verdict.failures())
