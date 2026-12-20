# SPDX-License-Identifier: Apache-2.0
"""Frozen M0 contract for DeepSeek-V4.1-Flash-1017 on MI300X and MI355X, checked fail-closed.

Every run, on both training and rollout, calls ``preflight`` before touching
weights. It returns the provenance record that goes into evidence and raises
``ContractError`` on any version, release, reduced-layer, checkpoint or feature
mismatch. Nothing here falls back.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
from pathlib import Path
from typing import Any

from .config import MODEL_ID, OFFICIAL_REVISION, DeepSeekV41Config

RELEASE_SHA256 = {
    "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "inference/config.json": "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
    "inference/model.py": "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
    "inference/kernel.py": "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455",
    "inference/engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
}

# Distribution versions measured inside both platform images below: one stack
# (rocm/vllm-ci stack/runtime/test-deps), with only vLLM's csrc built per arch.
STACK = {
    "torch": "2.13.0+rocm10.0.0",
    "triton": "3.8.0+git669b31ac",
    "amd-aiter": "0.1.29",
    "vllm": "0.34.0rc1.dev366+gc07d58dc8.rocm100",
}
HIP_VERSION = "7.15.26333"
RCCL_VERSION = (2, 30, 4)
# Byte identity is claimed between training and rollout on one platform, never
# across platforms; evidence from different archs is not comparable.
PLATFORMS = {
    "gfx942": {"gpu": "MI300X", "image": "rlk/vllm-rocm:c07d58dc-gfx942"},
    "gfx950": {
        "gpu": "MI355X",
        "image": "rlk/vllm-rocm:c07d58dc-gfx950",
        "image_id": "sha256:ab0d20d85bf037d0f6333d584b932591dc8868db0c300e10be6f0592b81c4ca5",
    },
}
SOURCE_SHAS = {
    "vllm": "c07d58dc82d75f7d1a947b3264b460384ec3e18d",
    # Checked once the training stack joins the image (M3/M4 sync point).
    "Megatron-LM": "97b50bdd936022ef58031c35db6d10581c181be0",
}

# Arithmetic decisions taken from the 1017 inference reference and the pinned vLLM.
ARITHMETIC = {
    "indexer": {
        "hadamard": False,
        "order": "rope_then_quant",
        "quant": "mxfp4",
        "quant_block": 32,
        "scale_fmt": "ue8m0",
        "topk": 512,
        "tie_break": "smaller_logical_id",
        # The reference sums in BF16 and pinned vLLM keeps an FP8 index cache for
        # deepseek_v41 on gfx942 and gfx950; both sides here use v41_index_mxfp4 instead.
        "logits": "fp32; exact per-32 block dots, blocks then heads added in index order",
        "weights": "fp32(weights_proj(x)) * fp32(index_head_dim**-0.5 * index_n_heads**-0.5)",
        "row": "68 bytes: 64 code bytes, low nibble first, then 4 ue8m0 bytes",
        "kernel": "rl_engine.backends.rocm.attention.v41_index_mxfp4",
    },
    "mhc": {
        "hc_mult": 4,
        "controller_rms": "fp32 over flattened hc*dim, one statistic per token",
        "controller_order": "project_then_scale",
        "controller_eps": "norm_eps",
        "sinkhorn_iters": 20,
        "sinkhorn_eps": 1e-6,
    },
    "rms_norm_eps": 1e-20,
    "rope": {"theta": 10000, "compress_theta": 160000, "yarn_factor": 16, "rope_head_dim": 64},
    "swa": {"window": 128, "cache": "fp8"},
    "weights": {"block": [32, 32], "scale_fmt": "ue8m0", "experts": "fp4"},
}

FEATURES = ("graph", "tp", "cp", "prefix_cache", "bounded_replay", "dspark", "multimodal")
# A feature joins this set only with its own byte-exact sign-off evidence.
SIGNED_FEATURES: frozenset[str] = frozenset()


class ContractError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_release_file(path: Path, name: str) -> str:
    actual = sha256_file(path)
    if actual != RELEASE_SHA256[name]:
        raise ContractError(f"{name} is not the pinned 1017 file: {actual}")
    return actual


def check_arithmetic(config: DeepSeekV41Config) -> None:
    """The released config must agree with every frozen arithmetic decision it encodes."""
    t, q = config.text, config.to_dict()["quantization_config"]
    a = ARITHMETIC
    observed = {
        "index_topk": (t["index_topk"], a["indexer"]["topk"]),
        "hc_mult": (t["hc_mult"], a["mhc"]["hc_mult"]),
        "hc_sinkhorn_iters": (t["hc_sinkhorn_iters"], a["mhc"]["sinkhorn_iters"]),
        "hc_eps": (t["hc_eps"], a["mhc"]["sinkhorn_eps"]),
        "rms_norm_eps": (t["rms_norm_eps"], a["rms_norm_eps"]),
        "rope_theta": (t["rope_theta"], a["rope"]["theta"]),
        "compress_rope_theta": (t["compress_rope_theta"], a["rope"]["compress_theta"]),
        "rope_scaling.factor": (t["rope_scaling"]["factor"], a["rope"]["yarn_factor"]),
        "qk_rope_head_dim": (t["qk_rope_head_dim"], a["rope"]["rope_head_dim"]),
        "sliding_window": (t["sliding_window"], a["swa"]["window"]),
        "weight_block_size": (q["weight_block_size"], a["weights"]["block"]),
        "scale_fmt": (q["scale_fmt"], a["weights"]["scale_fmt"]),
        "expert_dtype": (q["expert_dtype"], a["weights"]["experts"]),
    }
    for name, (actual, frozen) in observed.items():
        if actual != frozen:
            raise ContractError(f"config {name}={actual!r} contradicts the contract {frozen!r}")


def check_profile(config: DeepSeekV41Config, profile: dict[str, Any]):
    """A reduced_profile.json must be exactly what this code derives for its name."""
    if profile.get("model_id") != MODEL_ID or profile.get("revision") != OFFICIAL_REVISION:
        raise ContractError("reduced profile belongs to another model or revision")
    expected = config.reduced_profile(profile.get("name", ""))
    if {k: v for k, v in profile.items() if k != "fingerprint"} != expected.to_dict():
        raise ContractError(f"reduced profile {profile.get('name')!r} differs from the code")
    if profile.get("fingerprint") != expected.fingerprint:
        raise ContractError("reduced profile fingerprint mismatch")
    return expected


def checkpoint_fingerprints(directory: Path) -> dict[str, str]:
    """Content fingerprints of a sliced checkpoint from its recorded source-range hashes.

    ``engram`` covers only Engram tensors so a stale table is caught even when
    the rest of the slice is current.
    """
    directory = Path(directory)
    weight_map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    whole, engram = hashlib.sha256(), hashlib.sha256()
    for shard in sorted(set(weight_map.values())):
        marker = directory / (shard + ".complete.json")
        if not marker.exists():
            raise ContractError(f"{shard} has no completion record")
        info = json.loads(marker.read_text())
        if (directory / shard).stat().st_size != info["bytes"]:
            raise ContractError(f"{shard} size differs from its completion record")
        record = json.dumps(
            {"file": shard, "keys": info["tensor_keys"], "ranges": info["ranges"]},
            sort_keys=True,
        ).encode()
        whole.update(record)
        if any(".engram." in k for k in info["tensor_keys"]):
            engram.update(record)
    return {"checkpoint": whole.hexdigest(), "engram": engram.hexdigest()}


def check_checkpoint(directory: Path, config: DeepSeekV41Config, profile) -> dict[str, Any]:
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("revision") != OFFICIAL_REVISION:
        raise ContractError("checkpoint was sliced from another revision")
    if manifest.get("profile_fingerprint") != profile.fingerprint:
        raise ContractError("checkpoint was sliced for another reduced profile")
    check_release_file(directory / "config.json", "config.json")
    weight_map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    layers = {int(k.split(".")[1]) for k in weight_map if k.startswith("layers.")}
    if layers != set(profile.layer_ids):
        raise ContractError(f"checkpoint layers {sorted(layers)} != profile {profile.layer_ids}")
    return checkpoint_fingerprints(directory)


def runtime_stack() -> dict[str, Any]:
    import torch

    versions = {}
    for name in STACK:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    gpu = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    rccl = torch.cuda.nccl.version() if torch.cuda.is_available() else None
    return {
        "versions": versions,
        "hip": torch.version.hip,
        "rccl": list(rccl) if rccl else None,
        "gpu_arch": gpu,
    }


def check_stack(stack: dict[str, Any], *, require_gpu: bool) -> None:
    for name, wanted in STACK.items():
        if stack["versions"].get(name) != wanted:
            raise ContractError(f"{name} {stack['versions'].get(name)!r} != pinned {wanted!r}")
    if stack["hip"] != HIP_VERSION:
        raise ContractError(f"HIP {stack['hip']!r} != pinned {HIP_VERSION!r}")
    if require_gpu:
        if stack["rccl"] != list(RCCL_VERSION):
            raise ContractError(f"RCCL {stack['rccl']!r} != pinned {list(RCCL_VERSION)!r}")
        if (stack["gpu_arch"] or "").split(":")[0] not in PLATFORMS:
            raise ContractError(f"GPU arch {stack['gpu_arch']!r} is not one of {list(PLATFORMS)}")


def check_features(features: dict[str, bool]) -> dict[str, bool]:
    unknown = set(features) - set(FEATURES)
    if unknown:
        raise ContractError(f"unknown feature switches {sorted(unknown)}")
    enabled = {name for name, on in features.items() if on}
    unsigned = enabled - SIGNED_FEATURES
    if unsigned:
        raise ContractError(f"features without byte-exact sign-off: {sorted(unsigned)}")
    return {name: bool(features.get(name, False)) for name in FEATURES}


def preflight(
    *,
    config_path: Path,
    profile_path: Path | None = None,
    checkpoint_dir: Path | None = None,
    features: dict[str, bool] | None = None,
    require_gpu: bool = True,
    stack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config_sha = check_release_file(config_path, "config.json")
    config = DeepSeekV41Config.from_json(config_path)
    check_arithmetic(config)
    stack = runtime_stack() if stack is None else stack
    check_stack(stack, require_gpu=require_gpu)
    record: dict[str, Any] = {
        "model_id": MODEL_ID,
        "revision": OFFICIAL_REVISION,
        "config_sha256": config_sha,
        "stack": stack,
        "arithmetic": ARITHMETIC,
        "features": check_features(features or {}),
        "profile": None,
        "fingerprints": None,
    }
    if profile_path is None and checkpoint_dir is not None:
        raise ContractError("a sliced checkpoint needs its reduced profile")
    if profile_path is not None:
        profile = check_profile(config, json.loads(Path(profile_path).read_text()))
        record["profile"] = {**profile.to_dict(), "fingerprint": profile.fingerprint}
        if checkpoint_dir is not None:
            record["fingerprints"] = check_checkpoint(checkpoint_dir, config, profile)
    return record
