"""CPU tests for the comparison guard."""

import copy

import pytest

from tools.validation.kimi_k31_comparison import MILES_REVISIONS, MODEL_REV, compare


def pair():
    native = {
        "schema": "kimi-k31.comparison-run.v1", "arm": "native", "run_id": "n",
        "state": "observed", "rlk_revision": "f" * 40,
        "match": {
            "model_revision": MODEL_REV,
            "miles_revision": "921999cc037adad1eb8f7d10216e7aa8ae52e95b",
            "megatron_revision": "b" * 40, "sglang_revision": "c" * 40,
            "image_digest": "sha256:" + "d" * 64, "dataset_sha256": "e" * 64,
            "topology": {
                "gpu": "H200", "nodes": 4, "gpus_per_node": 8,
                "gpu_actual": "B200",
                "gpu_nodes": [
                    {"node_id": f"node-{n}", "devices": [
                        {"uuid": f"GPU-{n}-{i}", "name": "NVIDIA B200"}
                        for i in range(8)
                    ]}
                    for n in range(4)
                ],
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


@pytest.mark.parametrize("field", ["match", "provenance"])
def test_missing_root_section(field):
    native, strict = pair()
    strict.pop(field)
    with pytest.raises(ValueError, match=field):
        compare(native, strict)


@pytest.mark.parametrize("field", ["rlk_revision", "miles_revision", "megatron_revision",
                                    "sglang_revision", "image_digest", "dataset_sha256"])
def test_malformed_revisions(field):
    native, strict = pair()
    if field == "rlk_revision":
        strict[field] = None
    else:
        strict["match"][field] = ["invalid"]
    with pytest.raises(ValueError):
        compare(native, strict)


@pytest.mark.parametrize("change", [
    {"gpu_actual": "H200"},
    {"gpu_nodes": []},
    {"gpu_nodes": [{"node_id": "wrong", "devices": []}]},
])
def test_actual_gpu_inventory_gate(change):
    native, strict = pair()
    strict["match"]["topology"].update(change)
    with pytest.raises(ValueError):
        compare(native, strict)


def test_detect_different_real_gpu_identity():
    native, strict = pair()
    strict["match"]["topology"]["gpu_nodes"][0]["devices"][0]["uuid"] = "GPU-0-0-new"
    with pytest.raises(ValueError, match="Unmatched conditions"):
        compare(native, strict)


def test_accept_pinned_recipe_revision():
    native, strict = pair()
    revision = "e48b55133a96758c4c3de47a21c4aa14882faa47"
    assert revision in MILES_REVISIONS
    native["match"]["miles_revision"] = strict["match"]["miles_revision"] = revision
    assert compare(native, strict)["conditions_match"]


@pytest.mark.parametrize(
    "key,value", [("nodes", 4.0), ("gpus_per_node", 8.0), ("nodes", True)]
)
def test_topology_requires_integer_counts(key, value):
    native, strict = pair()
    native["match"]["topology"][key] = value
    strict["match"]["topology"][key] = value
    with pytest.raises(ValueError, match="four eight-GPU nodes"):
        compare(native, strict)


def test_inventory_order_must_be_canonical_for_evidence_bundle():
    native, strict = pair()
    strict["match"]["topology"]["gpu_nodes"].reverse()
    strict["match"]["topology"]["gpu_nodes"][0]["devices"].reverse()
    with pytest.raises(ValueError, match="GPU inventories must be sorted"):
        compare(native, strict)
    strict["match"]["topology"]["gpu_nodes"].sort(key=lambda node: node["node_id"])
    for node in strict["match"]["topology"]["gpu_nodes"]:
        node["devices"].sort(key=lambda device: device["uuid"])
    report = compare(native, strict)
    assert report["match"] == native["match"] == strict["match"]


def test_extra_node_metadata_is_preserved_and_compared():
    native, strict = pair()
    native["match"]["topology"]["gpu_nodes"][0]["rack"] = "rack-a"
    strict["match"]["topology"]["gpu_nodes"][0]["rack"] = "rack-b"
    with pytest.raises(ValueError, match="Unmatched conditions"):
        compare(native, strict)
    strict["match"]["topology"]["gpu_nodes"][0]["rack"] = "rack-a"
    assert compare(native, strict)["conditions_match"]


@pytest.mark.parametrize("key", ["tp", "pp", "cp", "ep"])
def test_actor_layout_rejects_float_configuration(key):
    native, strict = pair()
    native["match"]["topology"]["actor"][key] = float(
        native["match"]["topology"]["actor"][key]
    )
    strict["match"]["topology"]["actor"][key] = float(
        strict["match"]["topology"]["actor"][key]
    )
    with pytest.raises(ValueError, match="Unexpected actor topology"):
        compare(native, strict)


def test_blank_run_id_rejected():
    native, strict = pair()
    strict["run_id"] = "  "
    with pytest.raises(ValueError, match="Missing run identity"):
        compare(native, strict)


def test_reject_blank_gpu_identifiers():
    native, strict = pair()
    strict["match"]["topology"]["gpu_nodes"][0]["devices"][0]["uuid"] = "  "
    with pytest.raises(ValueError, match="GPU identity"):
        compare(native, strict)


def test_observe_separate_cuda_projection_paths():
    torch = pytest.importorskip("torch")
    if not torch.version.cuda or not torch.cuda.is_available():
        pytest.skip("requires NVIDIA CUDA")
    from rl_engine.backends.shared.triton.logprob.linear_logp import (
        triton_deterministic_linear_logp,
    )
    from rl_engine.reference.logprob.linear_logp import NativeLinearLogpOp

    generator = torch.Generator(device="cuda").manual_seed(924)
    hidden = torch.randn(7, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = torch.randn(
        4096, 128, device="cuda", dtype=torch.bfloat16, generator=generator
    ) / 128**0.5
    ids = torch.arange(7, device="cuda")
    native_op = NativeLinearLogpOp()
    native = native_op(hidden.float(), weight.float(), ids)
    strict, _ = triton_deterministic_linear_logp(hidden, weight, ids)
    torch.cuda.synchronize()
    assert native.is_cuda and strict.is_cuda
    torch.testing.assert_close(native, strict, atol=0.025, rtol=0)
    # Distinct native/Triton implementations are observed here; this fixture
    # does not claim an independent real trainer-and-rollout path.
    assert type(native_op).__name__ != triton_deterministic_linear_logp.__name__
    assert native.data_ptr() != strict.data_ptr()
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda,
          type(native_op).__name__, triton_deterministic_linear_logp.__name__,
          "max_abs_diff", (native - strict).abs().max().item())
