"""CPU tests for the native recipe contract."""

from argparse import Namespace

import pytest

from tools.validation.kimi_k31_native_baseline import MODEL, MODEL_REV, build_plan


def args(**updates):
    values = dict(
        run_id="native-42", steps=2, seed=42, image_digest="sha256:" + "a" * 64,
        megatron_revision="b" * 40, sglang_revision="c" * 40,
        checkpoint="/models/Kimi-K3.1-Pro", data_dir="/data", save_dir="/out",
        miles_dir="/src/miles", megatron_dir="/src/megatron", sglang_dir="/src/sglang",
    )
    values.update(updates)
    return Namespace(**values)


def test_pinned_native_plan():
    plan = build_plan(args())
    assert plan["model"] == MODEL
    assert plan["model_revision"] == MODEL_REV
    assert plan["topology"]["nodes"] * plan["topology"]["gpus_per_node"] == 32
    assert plan["workload"]["algorithm"] == "score_centering"
    assert "--hf-checkpoint" in plan["argv"]
    assert plan["env"] == {"MILES_SCRIPT_EXTERNAL_RAY": "1"}


@pytest.mark.parametrize("updates", [
    {"steps": 1}, {"image_digest": "latest"}, {"sglang_revision": "abc"},
    {"run_id": "../escape"}, {"checkpoint": "/tmp/a;bad"}, {"seed": -1},
])
def test_invalid_plan(updates):
    with pytest.raises(ValueError):
        build_plan(args(**updates))
