# SPDX-License-Identifier: Apache-2.0
import copy
import json
import shutil
from pathlib import Path

import pytest

from rl_engine.models.deepseek_v41 import contract as c
from rl_engine.models.deepseek_v41.config import DeepSeekV41Config

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = FIXTURES / "config.json"


def pinned_stack():
    return {
        "versions": dict(c.STACK),
        "hip": c.HIP_VERSION,
        "rccl": list(c.RCCL_VERSION),
        "gpu_arch": "gfx942:sramecc+:xnack-",
    }


def write_profile(tmp_path, name="4+4", **override):
    profile = DeepSeekV41Config.from_json(CONFIG).reduced_profile(name)
    data = {**profile.to_dict(), "fingerprint": profile.fingerprint, **override}
    path = tmp_path / "reduced_profile.json"
    path.write_text(json.dumps(data))
    return path, profile


def write_slice(tmp_path, profile):
    root = tmp_path / "slice"
    root.mkdir()
    shutil.copy(CONFIG, root / "config.json")
    keys = {"embed.weight": "a.safetensors"}
    keys.update({f"layers.{i}.attn_norm.weight": "a.safetensors" for i in profile.layer_ids})
    keys["layers.1.engram.embed.weight"] = "b.safetensors"
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": keys}))
    for shard in ("a.safetensors", "b.safetensors"):
        (root / shard).write_bytes(b"x" * 10)
        info = {
            "bytes": 10,
            "tensor_keys": sorted(k for k, s in keys.items() if s == shard),
            "ranges": [{"chunk": [0, 10, 0], "sha256": shard}],
        }
        (root / (shard + ".complete.json")).write_text(json.dumps(info))
    manifest = {"revision": c.OFFICIAL_REVISION, "profile_fingerprint": profile.fingerprint}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_preflight_records_provenance(tmp_path):
    profile_path, profile = write_profile(tmp_path)
    root = write_slice(tmp_path, profile)
    record = c.preflight(
        config_path=CONFIG, profile_path=profile_path, checkpoint_dir=root, stack=pinned_stack()
    )
    assert record["config_sha256"] == c.RELEASE_SHA256["config.json"]
    assert record["profile"]["decoder_layer_ids"] == [20, 21, 22, 24]
    assert record["features"] == dict.fromkeys(c.FEATURES, False)
    assert record["arithmetic"]["indexer"]["hadamard"] is False
    assert set(record["fingerprints"]) == {"checkpoint", "engram"}


def test_pinned_image_passes_runtime_preflight():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs the pinned image on a GPU")
    record = c.preflight(config_path=CONFIG)
    assert record["stack"]["gpu_arch"].split(":")[0] in c.PLATFORMS


def test_fixture_is_the_pinned_inference_config():
    c.check_release_file(FIXTURES / "inference_config.json", "inference/config.json")


def test_modified_config_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(CONFIG.read_text().replace('"index_topk": 512', '"index_topk": 1024'))
    with pytest.raises(c.ContractError, match="pinned 1017"):
        c.preflight(config_path=path, stack=pinned_stack())


def test_arithmetic_contradiction_rejected():
    raw = json.loads(CONFIG.read_text())
    raw = copy.deepcopy(raw)
    raw["text_config"]["compress_rope_theta"] = 40000
    with pytest.raises(c.ContractError, match="compress_rope_theta"):
        c.check_arithmetic(DeepSeekV41Config(raw))


@pytest.mark.parametrize(
    "field,value",
    [("torch", "2.9.0+rocm7.0"), ("vllm", "0.26.0"), ("amd-aiter", None)],
)
def test_stack_mismatch_rejected(field, value):
    stack = pinned_stack()
    stack["versions"][field] = value
    with pytest.raises(c.ContractError, match=field):
        c.preflight(config_path=CONFIG, stack=stack)


def test_gpu_checks_only_when_required():
    stack = {**pinned_stack(), "gpu_arch": "gfx90a", "rccl": None}
    with pytest.raises(c.ContractError, match="RCCL"):
        c.preflight(config_path=CONFIG, stack=stack)
    stack["rccl"] = list(c.RCCL_VERSION)
    with pytest.raises(c.ContractError, match="gfx90a"):
        c.preflight(config_path=CONFIG, stack=stack)
    c.preflight(config_path=CONFIG, stack=stack, require_gpu=False)


@pytest.mark.parametrize("arch", ["gfx942:sramecc+:xnack-", "gfx950:sramecc+:xnack-"])
def test_both_platforms_pass(arch):
    c.preflight(config_path=CONFIG, stack={**pinned_stack(), "gpu_arch": arch})


@pytest.mark.parametrize("feature", c.FEATURES)
def test_unsigned_features_fail_closed(feature):
    with pytest.raises(c.ContractError, match="sign-off"):
        c.preflight(config_path=CONFIG, stack=pinned_stack(), features={feature: True})


def test_unknown_feature_rejected():
    with pytest.raises(c.ContractError, match="unknown"):
        c.check_features({"lora": False})


def test_profile_must_match_code(tmp_path):
    path, _ = write_profile(tmp_path, decoder_layer_ids=[20, 21, 22, 23])
    with pytest.raises(c.ContractError, match="differs"):
        c.preflight(config_path=CONFIG, profile_path=path, stack=pinned_stack())
    path, _ = write_profile(tmp_path, fingerprint="0" * 64)
    with pytest.raises(c.ContractError, match="fingerprint"):
        c.preflight(config_path=CONFIG, profile_path=path, stack=pinned_stack())
    path, _ = write_profile(tmp_path, revision="1" * 40)
    with pytest.raises(c.ContractError, match="revision"):
        c.preflight(config_path=CONFIG, profile_path=path, stack=pinned_stack())


def test_checkpoint_for_other_profile_rejected(tmp_path):
    path, profile = write_profile(tmp_path)
    root = write_slice(tmp_path, profile)
    other = DeepSeekV41Config.from_json(CONFIG).reduced_profile("10+10")
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["profile_fingerprint"] = other.fingerprint
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(c.ContractError, match="another reduced profile"):
        c.preflight(
            config_path=CONFIG, profile_path=path, checkpoint_dir=root, stack=pinned_stack()
        )


def test_checkpoint_without_profile_rejected(tmp_path):
    with pytest.raises(c.ContractError, match="reduced profile"):
        c.preflight(config_path=CONFIG, checkpoint_dir=tmp_path, stack=pinned_stack())


def test_engram_fingerprint_tracks_only_engram_tables(tmp_path):
    _, profile = write_profile(tmp_path)
    root = write_slice(tmp_path, profile)
    before = c.checkpoint_fingerprints(root)

    marker = root / "b.safetensors.complete.json"
    info = json.loads(marker.read_text())
    info["ranges"][0]["sha256"] = "stale-table"
    marker.write_text(json.dumps(info))
    after = c.checkpoint_fingerprints(root)
    assert after["engram"] != before["engram"] and after["checkpoint"] != before["checkpoint"]

    marker = root / "a.safetensors.complete.json"
    info = json.loads(marker.read_text())
    info["ranges"][0]["sha256"] = "new-attention"
    marker.write_text(json.dumps(info))
    assert c.checkpoint_fingerprints(root)["engram"] == after["engram"]

    (root / "a.safetensors").write_bytes(b"x" * 9)
    with pytest.raises(c.ContractError, match="size"):
        c.checkpoint_fingerprints(root)
