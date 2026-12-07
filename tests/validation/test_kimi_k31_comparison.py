"""CPU tests for the comparison guard."""

import copy

import pytest

from tools.validation.kimi_k31_comparison import MODEL_REV, compare


def pair():
    native = {
        "schema": "kimi-k31.comparison-run.v1", "arm": "native", "run_id": "n",
        "state": "observed", "rlk_revision": "f" * 40,
        "match": {
            "model_revision": MODEL_REV, "miles_revision": "a" * 40,
            "megatron_revision": "b" * 40, "sglang_revision": "c" * 40,
            "image_digest": "sha256:" + "d" * 64, "dataset_sha256": "e" * 64,
            "topology": {
                "gpu": "H200", "nodes": 4, "gpus_per_node": 8,
                "actor": {"tp": 4, "pp": 4, "cp": 2, "ep": 8},
                "rollout": {"tp": 32, "ep": 32, "attention_dp": 4},
            },
            "workload": {"prompts": 32}, "sampling": {"temperature": 1},
            "precision": "W4A16", "algorithm": "score_centering", "seed": 42, "steps": 2,
        },
        "provenance": {"actual_mode": "native"},
    }
    strict = copy.deepcopy(native)
    strict.update(arm="strict", run_id="s", provenance={
        "actual_mode": "strict", "fallback_count": 0, "independent_logp": True,
        "train_backend_ids": ["train-v1"], "rollout_backend_ids": ["rollout-v1"],
    })
    return native, strict


def test_pair():
    assert compare(*pair())["conditions_match"]


@pytest.mark.parametrize("key,value", [("seed", 43), ("dataset_sha256", "f" * 64),
                                       ("steps", 3), ("sampling", {"temperature": 0.9})])
def test_mismatch(key, value):
    native, strict = pair()
    strict["match"][key] = value
    with pytest.raises(ValueError, match="Unmatched conditions"):
        compare(native, strict)


def test_fallback_and_reused_logp():
    native, strict = pair()
    strict["provenance"]["fallback_count"] = 1
    with pytest.raises(ValueError):
        compare(native, strict)
    strict["provenance"].update(fallback_count=0, independent_logp=False)
    with pytest.raises(ValueError):
        compare(native, strict)


def test_plan_is_not_evidence():
    native, strict = pair()
    strict["state"] = "planned"
    with pytest.raises(ValueError):
        compare(native, strict)
