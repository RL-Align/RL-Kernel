"""CPU tests for the comparison guard."""

import copy

import pytest

from tools.validation.kimi_k31_comparison import MILES_REV, MODEL_REV, compare


def pair():
    native = {
        "schema": "kimi-k31.comparison-run.v1", "arm": "native", "run_id": "n",
        "state": "observed", "rlk_revision": "f" * 40,
        "match": {
            "model_revision": MODEL_REV, "miles_revision": MILES_REV,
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


@pytest.mark.parametrize("fallback_count", [False, 0.0])
def test_fallback_count_requires_integer(fallback_count):
    native, strict = pair()
    strict["provenance"]["fallback_count"] = fallback_count
    with pytest.raises(ValueError, match="Strict path"):
        compare(native, strict)


def test_plan_is_not_evidence():
    native, strict = pair()
    strict["state"] = "planned"
    with pytest.raises(ValueError):
        compare(native, strict)


def test_reject_matching_runs_on_wrong_miles_revision():
    native, strict = pair()
    native["match"]["miles_revision"] = strict["match"]["miles_revision"] = "a" * 40
    with pytest.raises(ValueError, match="Wrong Miles baseline revision"):
        compare(native, strict)


def test_observe_separate_cuda_projection_paths():
    torch = pytest.importorskip("torch")
    if not torch.version.cuda or not torch.cuda.is_available():
        pytest.skip("requires NVIDIA CUDA")
    from rl_engine.backends.shared.triton.logprob.linear_logp import triton_deterministic_linear_logp
    from rl_engine.reference.logprob.linear_logp import NativeLinearLogpOp

    generator = torch.Generator(device="cuda").manual_seed(924)
    hidden = torch.randn(7, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = torch.randn(4096, 128, device="cuda", dtype=torch.bfloat16, generator=generator) / 128**0.5
    ids = torch.arange(7, device="cuda")
    native_op = NativeLinearLogpOp()
    native = native_op(hidden, weight, ids)
    strict, _ = triton_deterministic_linear_logp(hidden, weight, ids)
    torch.cuda.synchronize()
    assert native.is_cuda and strict.is_cuda
    torch.testing.assert_close(native, strict, atol=0.025, rtol=0)
    # The CUDA observations provide backend IDs only. The synthetic manifest
    # remains a CPU schema fixture for the separate four-node experiment.
    _, strict_manifest = pair()
    strict_manifest["provenance"]["train_backend_ids"] = [triton_deterministic_linear_logp.__name__]
    strict_manifest["provenance"]["rollout_backend_ids"] = [triton_deterministic_linear_logp.__name__]
    assert compare(pair()[0], strict_manifest)["conditions_match"]
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda,
          type(native_op).__name__, triton_deterministic_linear_logp.__name__,
          "max_abs_diff", (native - strict).abs().max().item())
