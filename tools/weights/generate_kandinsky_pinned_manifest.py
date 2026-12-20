#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Generate the pinned Kandinsky 6.0 Lite checkpoint manifest from Hugging Face."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "rl_engine" / "models" / "kandinsky" / "pinned_lite_5s.json"
DEFAULT_REPO_ID = "kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers"
DEFAULT_REVISION = "8ec017692475fd8e7908d8e75442bba0737649af"
DEFAULT_PROFILE = "kandinsky-6.0-lite-5s"
SCHEMA_VERSION = "kandinsky6-checkpoint-manifest-v1"

COMPONENT_METADATA: dict[str, dict[str, Any]] = {
    "pipeline": {
        "role": "pipeline",
        "kind": "diffusers.Kandinsky6TI2VAPipeline",
        "config_file": "model_index.json",
        "scaling_factor": False,
    },
    "transformer": {
        "role": "dit",
        "kind": "diffusers.Kandinsky6Transformer3DModel",
        "config_file": "transformer/config.json",
        "scaling_factor": False,
    },
    "text_encoder": {
        "role": "qwen_text_encoder",
        "kind": "transformers.Qwen2_5_VLForConditionalGeneration",
        "config_file": "text_encoder/config.json",
        "scaling_factor": False,
    },
    "tokenizer": {
        "role": "qwen_tokenizer",
        "kind": "transformers.Qwen2_5_VLProcessor",
        "config_file": "tokenizer/tokenizer_config.json",
        "scaling_factor": False,
    },
    "text_encoder_2": {
        "role": "clip_text_encoder",
        "kind": "transformers.CLIPTextModel",
        "config_file": "text_encoder_2/config.json",
        "scaling_factor": False,
    },
    "tokenizer_2": {
        "role": "clip_tokenizer",
        "kind": "transformers.CLIPTokenizer",
        "config_file": "tokenizer_2/tokenizer_config.json",
        "scaling_factor": False,
    },
    "vae": {
        "role": "video_vae",
        "kind": "diffusers.AutoencoderKLHunyuanVideo",
        "config_file": "vae/config.json",
        "scaling_factor": True,
    },
    "audio_vae": {
        "role": "audio_vae",
        "kind": "diffusers.MMAudioVAE",
        "config_file": "audio_vae/config.json",
        "scaling_factor": True,
    },
    "vocoder": {
        "role": "vocoder",
        "kind": "diffusers.MMAudioVocoder",
        "config_file": "vocoder/config.json",
        "scaling_factor": False,
    },
    "scheduler": {
        "role": "scheduler",
        "kind": "diffusers.FlowMatchEulerDiscreteScheduler",
        "config_file": "scheduler/scheduler_config.json",
        "scaling_factor": False,
    },
}

CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "pipeline": (
        "_class_name",
        "transformer",
        "vae",
        "scheduler",
        "text_encoder",
        "tokenizer",
        "text_encoder_2",
        "tokenizer_2",
        "audio_vae",
        "vocoder",
    ),
    "transformer": (
        "patch_size",
        "in_visual_dim",
        "in_audio_dim",
        "out_visual_dim",
        "out_audio_dim",
        "model_dim",
        "model_dim_a",
        "num_visual_blocks",
        "num_text_blocks",
        "audio_freqs_scaling",
        "axes_dims",
        "axes_dims_a",
        "ca_rope",
        "cross_gates",
        "fix_modulation",
        "scale_factor",
        "time_dim",
        "time_dim_a",
        "ff_dim",
        "ff_dim_a",
        "visual_cond",
        "visual_token_type_num_embeddings",
        "is_multimodal",
    ),
    "text_encoder": (
        "architectures",
        "model_type",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "max_position_embeddings",
        "vocab_size",
        "torch_dtype",
        "rope_theta",
        "rms_norm_eps",
    ),
    "tokenizer": (
        "processor_class",
        "tokenizer_class",
        "model_max_length",
        "pad_token",
        "eos_token",
        "add_prefix_space",
        "backend",
    ),
    "text_encoder_2": (
        "architectures",
        "model_type",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "max_position_embeddings",
        "vocab_size",
        "projection_dim",
        "layer_norm_eps",
        "tie_word_embeddings",
        "hidden_act",
    ),
    "tokenizer_2": (
        "tokenizer_class",
        "model_max_length",
        "pad_token",
        "eos_token",
        "bos_token",
        "do_lower_case",
    ),
    "vae": (
        "_class_name",
        "latent_channels",
        "in_channels",
        "out_channels",
        "temporal_compression_ratio",
        "spatial_compression_ratio",
        "scaling_factor",
        "block_out_channels",
        "layers_per_block",
    ),
    "audio_vae": (
        "_class_name",
        "sample_rate",
        "downsample_factor",
        "mode",
        "scaling_factor",
    ),
    "vocoder": (
        "_class_name",
        "num_mels",
        "upsample_initial_channel",
        "upsample_rates",
        "upsample_kernel_sizes",
        "resblock_kernel_sizes",
        "resblock_dilation_sizes",
    ),
    "scheduler": (
        "_class_name",
        "shift",
        "num_train_timesteps",
        "base_shift",
        "max_shift",
        "time_shift_type",
        "stochastic_sampling",
        "use_dynamic_shifting",
        "invert_sigmas",
    ),
}

VISION_CONFIG_KEYS = (
    "depth",
    "hidden_size",
    "num_heads",
    "patch_size",
    "temporal_patch_size",
    "spatial_merge_size",
    "out_hidden_size",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the pinned Kandinsky 6.0 Lite checkpoint manifest."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _fetch(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except Exception as exc:
            if attempt == 4:
                raise RuntimeError(f"failed to fetch {url}: {exc}") from exc
            time.sleep(2)
    raise AssertionError("unreachable")


def _component_for_path(path: str) -> str | None:
    if path == "model_index.json":
        return "pipeline"
    top = path.split("/", 1)[0]
    if top in COMPONENT_METADATA and top != "pipeline":
        return top
    return None


def _should_skip(path: str) -> bool:
    if path.startswith("assets/"):
        return True
    return Path(path).name in {".gitattributes", "README.md"}


def _select(config: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: config[key] for key in keys if key in config}


def _safetensors_tensors(
    url: str,
) -> dict[str, list[Any]]:
    prefix = _fetch(url, (0, 7))
    header_length = struct.unpack("<Q", prefix)[0]
    header = json.loads(_fetch(url, (8, 8 + header_length - 1)))
    header.pop("__metadata__", None)
    return {name: [entry["dtype"], list(entry["shape"])] for name, entry in sorted(header.items())}


def _build_manifest(repo_id: str, revision: str, profile: str) -> dict[str, Any]:
    tree_url = (
        f"https://huggingface.co/api/models/{repo_id}/tree/{revision}" "?recursive=true&expand=true"
    )
    tree = json.loads(_fetch(tree_url))
    entries: dict[str, dict[str, Any]] = {}
    downloaded: dict[str, bytes] = {}
    for item in tree:
        if item.get("type") != "file":
            continue
        path = item["path"]
        component = _component_for_path(path)
        if component is None or _should_skip(path):
            continue
        resolve_url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{path}"
        lfs = item.get("lfs")
        if lfs is not None:
            sha256 = str(lfs["oid"])
        else:
            data = _fetch(resolve_url)
            downloaded[path] = data
            sha256 = hashlib.sha256(data).hexdigest()
        entry: dict[str, Any] = {
            "sha256": sha256,
            "size_bytes": int(item["size"]),
        }
        if path.endswith(".safetensors"):
            if lfs is None:
                raise RuntimeError(f"expected LFS metadata for {path}")
            entry["tensors"] = _safetensors_tensors(resolve_url)
        entries[path] = entry

    components: dict[str, Any] = {}
    for name, metadata in COMPONENT_METADATA.items():
        config_file = metadata["config_file"]
        config_bytes = downloaded.get(config_file)
        if config_bytes is None:
            resolve_url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{config_file}"
            config_bytes = _fetch(resolve_url)
        config = json.loads(config_bytes.decode("utf-8"))
        config_expect = _select(config, CONFIG_KEYS[name])
        if name == "text_encoder":
            config_expect["vision_config"] = _select(config["vision_config"], VISION_CONFIG_KEYS)
        component_files = {
            path: entry
            for path, entry in sorted(entries.items())
            if _component_for_path(path) == name
        }
        component: dict[str, Any] = {
            "role": metadata["role"],
            "kind": metadata["kind"],
            "config_file": config_file,
            "config_expect": config_expect,
            "files": component_files,
        }
        if metadata["scaling_factor"]:
            component["scaling_factor"] = config["scaling_factor"]
        components[name] = component

    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile,
        "repo_id": repo_id,
        "revision": revision,
        "components": components,
    }


def _compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _format_json(value: Any, *, indent: int = 0, tensors: bool = False) -> str:
    pad = "  " * indent
    if isinstance(value, dict):
        if not value:
            return "{}"
        if tensors:
            items = [
                f'{"  " * (indent + 1)}{json.dumps(key)}: {_compact(value[key])}'
                for key in sorted(value)
            ]
            return "{\n" + ",\n".join(items) + "\n" + pad + "}"
        items = [
            f'{"  " * (indent + 1)}{json.dumps(key)}: '
            f"{_format_json(value[key], indent=indent + 1, tensors=key == 'tensors')}"
            for key in sorted(value)
        ]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, (list, tuple)):
        return _compact(value)
    return json.dumps(value)


def format_manifest(manifest: dict[str, Any]) -> str:
    """Render deterministic JSON with one tensor per line for reviewable diffs."""
    return _format_json(manifest) + "\n"


def main() -> int:
    args = parse_args()
    manifest = _build_manifest(args.repo_id, args.revision, args.profile)
    output = format_manifest(manifest)
    if len(output.encode("utf-8")) >= 500 * 1024:
        raise SystemExit("manifest formatting exceeds pre-commit 500 KB file limit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8")
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    fingerprint = hashlib.sha256(canonical).hexdigest()
    file_count = sum(len(component["files"]) for component in manifest["components"].values())
    tensor_count = sum(
        len(pinned["tensors"])
        for component in manifest["components"].values()
        for pinned in component["files"].values()
        if "tensors" in pinned
    )
    print(
        f"wrote {args.output} components={len(manifest['components'])} "
        f"files={file_count} tensors={tensor_count} fingerprint={fingerprint}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
