# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen-Image architecture fingerprint (RFC #386 ``qwenimage_arch_fingerprint``).

One machine-readable description of the model and of the arithmetic around it: the
pinned checkpoint, the tensor table, the scheduler, the CFG combine, the Flow-GRPO
transition, the dtype policy and the strict graph. ``FINGERPRINT_SHA256`` is its digest.

``pinned_checkpoint.json`` holds the Hub facts and is written by
``tools/weights/snapshot_qwenimage_checkpoint.py``. The tensor table is derived from the
config and ``graph.py`` alone, and must hash to the digest of the real headers.

The ``*_FORMULA`` constants are executable: each ``(name, expression)`` is one assignment,
evaluated in order with Python precedence. The tests run them against the public sources.

The module needs neither torch nor a GPU.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

from rl_engine.models.qwenimage.graph import (
    DIFFUSERS_REVISION,
    REPO,
    REVISION,
    GraphNode,
    build_graph,
)

SCHEMA_VERSION = "rlkernel.qwenimage.arch_fingerprint.v1"
FINGERPRINT_SHA256 = "5ab50f37efafc60694e3a12d42aa709d312295c807e3e82edec51babcd1a1533"
PINNED_CHECKPOINT_PATH = Path(__file__).with_name("pinned_checkpoint.json")

ARCHITECTURE = "QwenImageTransformer2DModel"
SCHEDULER = "FlowMatchEulerDiscreteScheduler"

# Constructor switches of the edit and layered variants. The released config predates them.
VARIANT_FLAGS = ("zero_cond_t", "use_additional_t_cond", "use_layer3d_rope")
# In the released config, but not a constructor argument: Diffusers ignores it.
_UNUSED_CONFIG = ("pooled_projection_dim",)

TIME_PROJ_CHANNELS = 256  # hard-coded in Diffusers, not in the config
MLP_RATIO = 4

_Formula = tuple[tuple[str, str], ...]

# Host table. Scalars are Python floats, arrays are FP32 from ``fp32(...)`` on, with NumPy 2
# promotion (a Python float never widens an FP32 value). Lower-case names come from the
# scheduler config; ``image_tokens`` and ``steps`` from the request.
SIGMA_FORMULA: _Formula = (
    ("slope", "(max_shift - base_shift) / (max_image_seq_len - base_image_seq_len)"),
    ("mu", "image_tokens * slope + (base_shift - slope * base_image_seq_len)"),
    ("linear", "fp32(linspace(1.0, 1 / steps, steps))"),
    ("shifted", "exp(mu) / (exp(mu) + (1 / linear - 1) ** 1.0)"),
    ("stretch", "(1 - shifted)[-1] / (1 - shift_terminal)"),
    ("sigmas", "append(1 - (1 - shifted) / stretch, 0.0)"),
)
# The model input ``timestep``. Both casts are part of the released pipeline: skipping the
# first one gives other bytes.
TIMESTEP_FORMULA: _Formula = (
    ("timestep", "bf16(sigma * num_train_timesteps)"),
    ("timestep", "timestep / num_train_timesteps"),
)
# ``norm`` is the L2 norm of one token over its channels. There is no epsilon. Only the order
# of the operations is pinned: the dtypes of the intermediate results and of ``velocity``
# belong to the row ``cfg_combine_renorm``.
CFG_FORMULA: _Formula = (
    ("comb", "neg + true_cfg_scale * (cond - neg)"),
    ("velocity", "comb * (norm(cond) / norm(comb))"),
)
# ``sigma_max`` is ``sigmas[1]``: it replaces sigma = 1, where the noise scale diverges.
# ``noise_level = 0`` gives the Euler step; such a step has no logp. The casts are explicit:
# in torch, a BF16 tensor times an FP32 scalar tensor stays BF16. The rounded ``next_sample``
# is stored and is the next ``sample``.
SDE_FORMULA: _Formula = (
    ("sample", "fp32(sample)"),
    ("velocity", "fp32(velocity)"),
    ("dt", "sigma_next - sigma"),
    ("std", "sqrt(sigma / (1 - where(sigma == 1, sigma_max, sigma))) * noise_level"),
    (
        "mean",
        "sample * (1 + std ** 2 / (2 * sigma) * dt)"
        " + velocity * (1 + std ** 2 * (1 - sigma) / (2 * sigma)) * dt",
    ),
    ("tau", "std * sqrt(-1 * dt)"),
    ("next_sample", "mean + tau * noise"),
    ("next_sample", "bf16(next_sample)"),
)
# Rollout and training both score the rounded ``next_sample``. It is a constant here: no
# gradient flows through it. The reduction order of the mean belongs to the row
# ``flow_sde_step_logp``.
LOGP_FORMULA: _Formula = (
    ("next_sample", "fp32(next_sample)"),
    (
        "density",
        "-((next_sample - mean) ** 2) / (2 * tau ** 2) - log(tau) - log(sqrt(2 * fp32(pi)))",
    ),
    ("logp", "mean_over_non_batch_dims(density)"),
)

FLOW_GRPO: Mapping[str, str] = {
    "repo": "yifan123/flow_grpo",
    "revision": "879042cf5707f8b90daa98d147d7deac2317c5da",
    "path": "flow_grpo/diffusers_patch/sd3_sde_with_logprob.py",
    "branch": "sde",
}

DTYPE_POLICY: Mapping[str, str] = {
    "parameters": "bf16",
    "model_input": "bf16",  # latents, prompt embeddings and timestep
    "model_output": "bf16",  # one CFG branch, before the combine
    "sigmas": "fp32",
    "sde_noise": "fp32",
    "sde_step": "fp32",
    "logp": "fp32",
    "latents": "bf16",  # every stored x_t, the initial one included
}


class FingerprintMismatch(ValueError):
    """The first field that differs from the fingerprint."""

    def __init__(self, field: str, actual: Any, expected: Any):
        super().__init__(
            f"Qwen-Image fingerprint mismatch at {field}: got {actual!r}, expected {expected!r}"
        )
        self.field = field


# --- Pinned facts -----------------------------------------------------------------------------


@lru_cache(maxsize=1)
def pinned_checkpoint() -> Mapping[str, Any]:
    """Hub facts of the pinned revision: files, configs and the tensor-table digest."""
    return json.loads(PINNED_CHECKPOINT_PATH.read_text())


def transformer_config() -> dict[str, Any]:
    """The released transformer config without its ``_`` keys."""
    return _public(pinned_checkpoint()["configs"]["transformer"])


def scheduler_config() -> dict[str, Any]:
    """The released scheduler config without its ``_`` keys."""
    return _public(pinned_checkpoint()["configs"]["scheduler"])


def _public(config: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if not key.startswith("_")}


# --- Tensor table -----------------------------------------------------------------------------

TensorTable = Mapping[str, tuple[str, tuple[int, ...]]]  # name -> (safetensors dtype, shape)


def expected_tensor_table(config: Mapping[str, Any]) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Tensors of the checkpoint, from the config and the parameter names in the graph."""
    head_dim = config["attention_head_dim"]
    hidden = config["num_attention_heads"] * head_dim
    text = config["joint_attention_dim"]
    patch = config["patch_size"] ** 2 * config["out_channels"]
    weights: dict[str, tuple[int, ...]] = {
        "img_in": (hidden, config["in_channels"]),
        "txt_norm": (text,),
        "txt_in": (hidden, text),
        "time_text_embed.timestep_embedder.linear_1": (hidden, TIME_PROJ_CHANNELS),
        "time_text_embed.timestep_embedder.linear_2": (hidden, hidden),
        "norm_out.linear": (2 * hidden, hidden),
        "proj_out": (patch, hidden),
    }
    projections = ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj")
    for name in (*projections, "to_out.0", "to_add_out"):
        weights[f"attn.{name}"] = (hidden, hidden)
    for name in ("norm_q", "norm_k", "norm_added_q", "norm_added_k"):
        weights[f"attn.{name}"] = (head_dim,)
    for stream in ("img", "txt"):
        weights[f"{stream}_mod.1"] = (6 * hidden, hidden)
        weights[f"{stream}_mlp.net.0.proj"] = (MLP_RATIO * hidden, hidden)
        weights[f"{stream}_mlp.net.2"] = (hidden, MLP_RATIO * hidden)

    table: dict[str, tuple[str, tuple[int, ...]]] = {}
    for node in build_graph(config["num_layers"]):
        prefix = "" if node.layer is None else f"transformer_blocks.{node.layer}."
        for name in node.parameters:
            module, kind = name[len(prefix) :].rsplit(".", 1)
            shape = weights[module]
            table[name] = ("BF16", shape if kind == "weight" else shape[:1])
    return table


def tensor_table_digest(table: TensorTable) -> str:
    """SHA-256 over the sorted ``name|dtype|shape`` lines."""
    lines = (
        f"{name}|{dtype}|{','.join(map(str, shape))}"
        for name, (dtype, shape) in sorted(table.items())
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def parameter_count(table: TensorTable) -> int:
    return sum(math.prod(shape) for _, shape in table.values())


def read_safetensors_header(path: str | Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Tensor table of one safetensors file; no tensor data is read."""
    with Path(path).open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
    header.pop("__metadata__", None)
    return {name: (item["dtype"], tuple(item["shape"])) for name, item in header.items()}


# --- Fingerprint ------------------------------------------------------------------------------


def _json_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def graph_digest(graph: Iterable[GraphNode]) -> str:
    """Digest of the nodes in order. Operator bindings are not part of it."""
    return _json_digest([asdict(node) for node in graph])


def fingerprint_digest(fingerprint: Mapping[str, Any]) -> str:
    """Digest of a fingerprint without its own ``fingerprint_sha256`` key."""
    return _json_digest({k: v for k, v in fingerprint.items() if k != "fingerprint_sha256"})


def build_fingerprint() -> dict[str, Any]:
    """Assemble the fingerprint; raise if any pinned fact was edited."""
    pinned = pinned_checkpoint()
    _check("checkpoint.repo", pinned["repo"], REPO)
    _check("checkpoint.revision", pinned["revision"], REVISION)
    config = transformer_config()
    table = expected_tensor_table(config)
    headers = {
        "digest": tensor_table_digest(table),
        "parameters": parameter_count(table),
        "tensors": len(table),
    }
    if headers != pinned["tensor_table"]:
        raise FingerprintMismatch("checkpoint.tensor_table", headers, pinned["tensor_table"])
    graph = build_graph(config["num_layers"])
    fingerprint: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": {
            "repo": pinned["repo"],
            "revision": pinned["revision"],
            "files": pinned["files"],
            "tensor_table": headers,
        },
        "sources": {"diffusers": DIFFUSERS_REVISION, "flow_grpo": dict(FLOW_GRPO)},
        "transformer": {
            "class": ARCHITECTURE,
            "config": {**config, **dict.fromkeys(VARIANT_FLAGS, False)},
        },
        "scheduler": {"class": SCHEDULER, "config": scheduler_config()},
        "formulas": {
            "sigma": SIGMA_FORMULA,
            "timestep": TIMESTEP_FORMULA,
            "cfg": CFG_FORMULA,
            "sde": SDE_FORMULA,
            "logp": LOGP_FORMULA,
        },
        "dtype_policy": dict(DTYPE_POLICY),
        "graph": {"nodes": len(graph), "digest": graph_digest(graph)},
    }
    # A JSON round trip, so that a fingerprint read from an artifact compares equal.
    fingerprint = json.loads(json.dumps(fingerprint))
    digest = fingerprint_digest(fingerprint)
    if digest != FINGERPRINT_SHA256:
        raise FingerprintMismatch("fingerprint_sha256", digest, FINGERPRINT_SHA256)
    fingerprint["fingerprint_sha256"] = digest
    return fingerprint


# --- Checks -----------------------------------------------------------------------------------


def _check(field: str, actual: Any, expected: Any) -> None:
    # The type test keeps False != 0 and 1 != 1.0.
    if type(actual) is not type(expected) or actual != expected:
        raise FingerprintMismatch(field, actual, expected)


def _check_config(
    scope: str,
    config: Mapping[str, Any],
    expected: Mapping[str, Any],
    optional: tuple[str, ...] = (),
) -> None:
    for key in (*expected, *sorted(_public(config).keys() - expected.keys())):
        if key not in config:
            if key in optional:
                continue
            raise FingerprintMismatch(f"{scope}.{key}", "<missing>", expected[key])
        value = list(config[key]) if isinstance(config[key], tuple) else config[key]
        _check(f"{scope}.{key}", value, expected.get(key, "<absent>"))


def _check_transformer_config(config: Mapping[str, Any]) -> None:
    _check("transformer.class", config.get("_class_name"), ARCHITECTURE)
    _check_config(
        "transformer.config",
        config,
        {**transformer_config(), **dict.fromkeys(VARIANT_FLAGS, False)},
        optional=(*VARIANT_FLAGS, *_UNUSED_CONFIG),
    )


def _check_tensors(actual: TensorTable) -> None:
    expected = expected_tensor_table(transformer_config())
    for name in (*expected, *sorted(actual.keys() - expected.keys())):
        if name not in actual:
            raise FingerprintMismatch(f"tensor {name}", "<missing>", expected[name])
        if name not in expected:
            raise FingerprintMismatch(f"tensor {name}", actual[name], "<absent>")
        for item, got, want in zip(("dtype", "shape"), actual[name], expected[name]):
            _check(f"tensor {name}.{item}", got, want)


def validate_diffusers_model(model: Any) -> None:
    """Check class, config and state dict of a live Diffusers transformer.

    The meta device is enough. The model must already be in BF16 and must not carry
    adapters. Weight values are not read: a fine-tuned model passes.
    """
    _check("transformer.class", type(model).__name__, ARCHITECTURE)
    _check_transformer_config(model.config)
    dtypes = {"torch.bfloat16": "BF16", "torch.float32": "F32", "torch.float16": "F16"}
    _check_tensors(
        {
            name: (dtypes.get(str(tensor.dtype), str(tensor.dtype)), tuple(tensor.shape))
            for name, tensor in model.state_dict().items()
        }
    )


def validate_scheduler_config(config: Mapping[str, Any]) -> None:
    """Check ``scheduler.config`` or a parsed ``scheduler_config.json``."""
    _check("scheduler.class", config.get("_class_name"), SCHEDULER)
    _check_config("scheduler.config", config, scheduler_config())


def validate_checkpoint_folder(directory: str | Path, *, check_files: bool = True) -> None:
    """Check a local ``transformer/`` folder: config, tensors, weight map, file hashes.

    Other releases, such as Qwen-Image-2512, share the config and the tensor table, so only
    the file hashes identify the weights. ``check_files=False`` skips the sizes and hashes;
    use it for fine-tuned weights.
    """
    directory = Path(directory)
    index = "diffusion_pytorch_model.safetensors.index.json"
    for name in ("config.json", index):
        if not (directory / name).is_file():
            raise FingerprintMismatch(f"file transformer/{name}", "<missing>", "a file")
    _check_transformer_config(json.loads((directory / "config.json").read_text()))

    table: dict[str, tuple[str, tuple[int, ...]]] = {}
    weight_map: dict[str, str] = {}
    for shard in sorted(directory.glob("*.safetensors")):
        header = read_safetensors_header(shard)
        for name in sorted(header.keys() & table.keys()):
            raise FingerprintMismatch(f"tensor {name}.file", shard.name, weight_map[name])
        table.update(header)
        weight_map.update(dict.fromkeys(header, shard.name))
    _check_tensors(table)
    declared = json.loads((directory / index).read_text())["weight_map"]
    for name in sorted(declared.keys() | weight_map.keys()):
        _check(f"weight_map.{name}", declared.get(name), weight_map.get(name))

    if check_files:
        _check_files(directory)


def _check_files(directory: Path) -> None:
    pinned = {
        path.removeprefix("transformer/"): facts
        for path, facts in pinned_checkpoint()["files"].items()
        if path.startswith("transformer/")
    }
    for path in sorted(directory.glob("*.safetensors")):
        if path.name not in pinned:
            raise FingerprintMismatch(f"file transformer/{path.name}", "present", "<absent>")
    for name, facts in pinned.items():
        path = directory / name
        size = path.stat().st_size if path.is_file() else None
        _check(f"file transformer/{name}.size", size, facts["size"])
    with ThreadPoolExecutor() as pool:
        digests = pool.map(lambda name: _file_sha256(directory / name), pinned)
        for (name, facts), digest in zip(pinned.items(), digests):
            _check(f"file transformer/{name}.sha256", digest, facts["sha256"])


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()
