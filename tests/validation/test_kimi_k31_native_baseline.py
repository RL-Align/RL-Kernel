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
    {"run_id": "../escape"}, {"run_id": "-native"}, {"checkpoint": "/tmp/a;bad"}, {"seed": -1},
])
def test_invalid_plan(updates):
    with pytest.raises(ValueError):
        build_plan(args(**updates))


def resources(count):
    return {"Alive": True, "Resources": {"GPU": count}}


@pytest.mark.parametrize("counts,total", [([1], 1), ([8] * 4, 33), ([8, 8, 8, 7], 32)])
def test_wrong_cluster_resources(counts, total):
    from tools.validation.kimi_k31_native_baseline import require_cluster_resources

    with pytest.raises(ValueError):
        require_cluster_resources([resources(count) for count in counts], {"GPU": total})


def test_expected_cluster_resources():
    from tools.validation.kimi_k31_native_baseline import require_cluster_resources

    require_cluster_resources([resources(0), *[resources(8)] * 4], {"GPU": 32})


def test_local_cuda_inventory_rejected_for_cluster_recipe():
    torch = pytest.importorskip("torch")
    if not torch.version.cuda or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        pytest.skip("requires one visible NVIDIA CUDA device")
    from tools.validation.kimi_k31_native_baseline import require_cluster_resources

    assert torch.ones(1, device="cuda").item() == 1
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    count = torch.cuda.device_count()
    with pytest.raises(ValueError, match="four live 8-GPU nodes"):
        require_cluster_resources([resources(count)], {"GPU": count})
