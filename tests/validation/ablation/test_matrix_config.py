# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU coverage for the L1-C matrix config loader and Qwen3-8B scaffold configs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rl_engine.validation.ablation.dumper import FixedInputSample, load_samples_jsonl
from rl_engine.validation.ablation.matrix_config import (
    MATRIX_CONFIG_SCHEMA_VERSION,
    load_ablation_matrix_config,
)
from rl_engine.validation.ablation.selection import GroupSelectionError, build_default_matrix

REPO_ROOT = Path(__file__).resolve().parents[3]
MATRIX_CONFIG_PATH = REPO_ROOT / "configs" / "ablations" / "qwen3_8b_dense_matrix.json"
SAMPLES_PATH = REPO_ROOT / "configs" / "ablations" / "qwen3_8b_samples.jsonl"


def _default_case_payloads() -> list[dict[str, Any]]:
    return [case.to_dict() for case in build_default_matrix(include_g5=False)]


def _write_payload(tmp_path: Path, payload: Any) -> Path:
    target = tmp_path / "matrix.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


def _write_raw(tmp_path: Path, text: str, name: str = "matrix.json") -> Path:
    target = tmp_path / name
    target.write_text(text, encoding="utf-8")
    return target


class TestShippedScaffold:
    def test_matrix_config_matches_default_matrix(self) -> None:
        """Drift detector: the shipped JSON must equal build_default_matrix(include_g5=False)."""

        loaded = load_ablation_matrix_config(str(MATRIX_CONFIG_PATH))
        assert loaded == build_default_matrix(include_g5=False)

    def test_matrix_config_accepts_path_object(self) -> None:
        loaded = load_ablation_matrix_config(MATRIX_CONFIG_PATH)
        assert len(loaded) == 10

    def test_matrix_config_metadata_fields(self) -> None:
        payload = json.loads(MATRIX_CONFIG_PATH.read_text(encoding="utf-8"))
        assert payload["schema_version"] == MATRIX_CONFIG_SCHEMA_VERSION
        assert payload["experiment_id"] == "qwen3-8b-dense"
        assert payload["model"] == {
            "model_id": "Qwen/Qwen3-8B",
            "checkpoint_path": "/data/share/Qwen3-8B",
        }
        assert payload["samples"] == "qwen3_8b_samples.jsonl"
        assert payload["dump_spec"] == {
            "max_seq_len": 2048,
            "score_dtype": "float32",
            "vocab_divisible_by": 128,
        }
        assert payload["parallel"] == {"tp": 1, "cp": 1}
        assert payload["include_g5"] is False
        assert "deferred" in payload["g5_note"].lower()
        assert len(payload["cases"]) == 10

    def test_samples_jsonl_parses_six_unique_text_mode_samples(self) -> None:
        samples = load_samples_jsonl(SAMPLES_PATH)
        assert len(samples) == 6
        assert all(isinstance(sample, FixedInputSample) for sample in samples)
        ids = [sample.sample_id for sample in samples]
        assert ids == [f"q3-math-{index:04d}" for index in range(1, 7)]
        assert len(set(ids)) == 6
        for sample in samples:
            assert not sample.is_token_mode
            assert sample.prompt.strip()
            assert sample.response.strip()


class TestLoaderHappyPath:
    def test_minimal_config_round_trips_cases(self, tmp_path: Path) -> None:
        target = _write_payload(
            tmp_path,
            {
                "schema_version": MATRIX_CONFIG_SCHEMA_VERSION,
                "cases": _default_case_payloads(),
            },
        )
        assert load_ablation_matrix_config(target) == build_default_matrix(include_g5=False)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(GroupSelectionError, match="unreadable"):
            load_ablation_matrix_config(tmp_path / "nope.json")


class TestLoaderNegative:
    def test_wrong_schema_version(self, tmp_path: Path) -> None:
        target = _write_payload(
            tmp_path,
            {
                "schema_version": "ablation.matrix_config.v0",
                "cases": _default_case_payloads(),
            },
        )
        with pytest.raises(GroupSelectionError, match="schema_version"):
            load_ablation_matrix_config(target)

    def test_missing_schema_version(self, tmp_path: Path) -> None:
        target = _write_payload(tmp_path, {"cases": _default_case_payloads()})
        with pytest.raises(GroupSelectionError, match="schema_version"):
            load_ablation_matrix_config(target)

    def test_empty_cases(self, tmp_path: Path) -> None:
        target = _write_payload(
            tmp_path,
            {"schema_version": MATRIX_CONFIG_SCHEMA_VERSION, "cases": []},
        )
        with pytest.raises(GroupSelectionError, match="non-empty"):
            load_ablation_matrix_config(target)

    def test_cases_not_a_list(self, tmp_path: Path) -> None:
        target = _write_payload(
            tmp_path,
            {
                "schema_version": MATRIX_CONFIG_SCHEMA_VERSION,
                "cases": {"native": {}},
            },
        )
        with pytest.raises(GroupSelectionError, match="non-empty"):
            load_ablation_matrix_config(target)

    def test_case_entry_not_an_object(self, tmp_path: Path) -> None:
        target = _write_payload(
            tmp_path,
            {
                "schema_version": MATRIX_CONFIG_SCHEMA_VERSION,
                "cases": ["native"],
            },
        )
        with pytest.raises(GroupSelectionError, match="must be a JSON object"):
            load_ablation_matrix_config(target)

    def test_duplicate_case_id(self, tmp_path: Path) -> None:
        cases = _default_case_payloads()
        cases.append(cases[0])
        target = _write_payload(
            tmp_path,
            {"schema_version": MATRIX_CONFIG_SCHEMA_VERSION, "cases": cases},
        )
        with pytest.raises(GroupSelectionError, match="duplicate case_id"):
            load_ablation_matrix_config(target)

    def test_empty_case_id(self, tmp_path: Path) -> None:
        cases = _default_case_payloads()
        cases[0]["case_id"] = ""
        target = _write_payload(
            tmp_path,
            {"schema_version": MATRIX_CONFIG_SCHEMA_VERSION, "cases": cases},
        )
        with pytest.raises(GroupSelectionError, match="case_id"):
            load_ablation_matrix_config(target)

    def test_invalid_category(self, tmp_path: Path) -> None:
        cases = _default_case_payloads()
        cases[1]["category"] = "vibes"
        target = _write_payload(
            tmp_path,
            {"schema_version": MATRIX_CONFIG_SCHEMA_VERSION, "cases": cases},
        )
        with pytest.raises(GroupSelectionError, match="category"):
            load_ablation_matrix_config(target)

    def test_g5_without_g2_is_group_selection_error(self, tmp_path: Path) -> None:
        cases = _default_case_payloads()
        cases[0]["selection"]["units"] = {
            "G1": "rl_kernel",
            "G2": "native",
            "G3": "native",
            "G4": "native",
            "G5": "rl_kernel",
        }
        target = _write_payload(
            tmp_path,
            {"schema_version": MATRIX_CONFIG_SCHEMA_VERSION, "cases": cases},
        )
        with pytest.raises(GroupSelectionError, match="G5 requires G2"):
            load_ablation_matrix_config(target)

    def test_include_g5_false_rejects_g5_enabled_case(self, tmp_path: Path) -> None:
        cases = _default_case_payloads()
        only_g2 = next(case for case in cases if case["case_id"] == "only-G2")
        only_g2["selection"]["units"]["G5"] = "rl_kernel"
        target = _write_payload(
            tmp_path,
            {
                "schema_version": MATRIX_CONFIG_SCHEMA_VERSION,
                "include_g5": False,
                "cases": cases,
            },
        )
        with pytest.raises(GroupSelectionError, match="include_g5=false.*enables G5"):
            load_ablation_matrix_config(target)

    def test_non_object_json_array(self, tmp_path: Path) -> None:
        target = _write_raw(tmp_path, "[]")
        with pytest.raises(GroupSelectionError, match="must contain an object"):
            load_ablation_matrix_config(target)

    def test_non_object_json_scalar(self, tmp_path: Path) -> None:
        target = _write_raw(tmp_path, '"just a string"')
        with pytest.raises(GroupSelectionError, match="must contain an object"):
            load_ablation_matrix_config(target)

    def test_malformed_json(self, tmp_path: Path) -> None:
        target = _write_raw(tmp_path, "{not json")
        with pytest.raises(GroupSelectionError, match="unreadable"):
            load_ablation_matrix_config(target)

    @pytest.mark.parametrize("key", ["model", "dump_spec"])
    def test_metadata_object_type(self, tmp_path: Path, key: str) -> None:
        target = _write_payload(
            tmp_path,
            {
                "schema_version": MATRIX_CONFIG_SCHEMA_VERSION,
                "cases": _default_case_payloads(),
                key: [1, 2, 3],
            },
        )
        with pytest.raises(GroupSelectionError, match=f"{key}.*must be an object"):
            load_ablation_matrix_config(target)

    def test_metadata_samples_type(self, tmp_path: Path) -> None:
        target = _write_payload(
            tmp_path,
            {
                "schema_version": MATRIX_CONFIG_SCHEMA_VERSION,
                "cases": _default_case_payloads(),
                "samples": 12,
            },
        )
        with pytest.raises(GroupSelectionError, match="'samples'"):
            load_ablation_matrix_config(target)

    def test_metadata_parallel_type(self, tmp_path: Path) -> None:
        target = _write_payload(
            tmp_path,
            {
                "schema_version": MATRIX_CONFIG_SCHEMA_VERSION,
                "cases": _default_case_payloads(),
                "parallel": "tp=1",
            },
        )
        with pytest.raises(GroupSelectionError, match="'parallel'"):
            load_ablation_matrix_config(target)

    @pytest.mark.parametrize("value", [0, -1, True, "1", 1.5])
    def test_metadata_parallel_rank_type(self, tmp_path: Path, value: Any) -> None:
        target = _write_payload(
            tmp_path,
            {
                "schema_version": MATRIX_CONFIG_SCHEMA_VERSION,
                "cases": _default_case_payloads(),
                "parallel": {"tp": value},
            },
        )
        with pytest.raises(GroupSelectionError, match="parallel.tp"):
            load_ablation_matrix_config(target)

    def test_metadata_include_g5_type(self, tmp_path: Path) -> None:
        target = _write_payload(
            tmp_path,
            {
                "schema_version": MATRIX_CONFIG_SCHEMA_VERSION,
                "cases": _default_case_payloads(),
                "include_g5": "false",
            },
        )
        with pytest.raises(GroupSelectionError, match="'include_g5'"):
            load_ablation_matrix_config(target)

    def test_metadata_description_type(self, tmp_path: Path) -> None:
        target = _write_payload(
            tmp_path,
            {
                "schema_version": MATRIX_CONFIG_SCHEMA_VERSION,
                "cases": _default_case_payloads(),
                "description": 7,
            },
        )
        with pytest.raises(GroupSelectionError, match="'description'"):
            load_ablation_matrix_config(target)
