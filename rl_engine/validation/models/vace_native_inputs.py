# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Recorded inputs and references of Wan VACE: file format, loader and comparisons (RFC #1353).

One case holds one fixture. ``tools/validation/models/vace_native_inputs.py`` makes it. Files::

    <case>/manifest.json                 every tensor, file and run
    <case>/trajectory.safetensors        the fields of VaceTrajectory
    <case>/adapter/adapter_model.safetensors, adapter_config.json    PEFT format
    <case>/velocity/<arm>.safetensors    velocities, and the digests of all hints
    <case>/hints/<arm>.safetensors       all hints of one step, positive branch
    <case>/blocks/<step>-inputs.safetensors, <step>-<arm>.safetensors
                                         one control block and the main block that takes its hint
    <case>/metrics.json                  the errors of every process, see ``native_limits``

:class:`CaseLayout` lists the tensors of each file. An arm is a program and a precision, with the
suffix ``_adapter`` if the fixed adapter is on. The limits come from ``diffusers_bf16`` against
``diffusers_fp32``, which has the same BF16 weight values.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from rl_engine.models.wan.bf16_digest import weights_digest
from rl_engine.models.wan.checkpoint_identity import (
    expected_transformer_schema,
    load_checkpoint_profile,
)
from rl_engine.models.wan.condition_record import VaceTrajectory, tensor_digest
from rl_engine.models.wan.fixtures import IDENTITY_GRPO, fixture_fingerprint, require_fixture

SCHEMA = "wan-vace-native-inputs.v1"
CHECKPOINTS = {name: "wan2.1-vace-1.3b" for name in ("vace-recipe", "vace-noref", "vace-long")}
BRANCHES = ("negative", "positive")
PROGRAMS = {"diffusers": "diffusers==0.43.0", "recipe": "identity-grpo", "omni": "vllm-omni"}
LIMIT_ARMS = tuple(f"diffusers_{d}{a}" for a in ("", "_adapter") for d in ("bf16", "fp32"))
REQUIRED_ARMS = (*LIMIT_ARMS, "diffusers_autocast_adapter", "recipe_adapter")
OPTIONAL_ARMS = ("diffusers_autocast", "recipe", "omni")
HINT_STEPS = {"vace-recipe": 14, "vace-noref": 0, "vace-long": 5}
BLOCK_STEPS = {"vace-recipe": (0, 5, 9, 14, 18, 23), "vace-noref": (), "vace-long": ()}
TRAJECTORY, ADAPTER = "trajectory.safetensors", "adapter/adapter_model.safetensors"
ADAPTER_CONFIG, METRICS = "adapter/adapter_config.json", "metrics.json"
ADAPTER_PREFIX = "base_model.model."
MANIFEST = "manifest.json"
_LORA_MODULES = tuple(f"attn{i}.{m}" for i in (1, 2) for m in ("to_q", "to_k", "to_v", "to_out.0"))
_ENCODING = ("run_id", "prompt_sha256", "negative_prompt_sha256", "reference_image_sha256")
_QUERY = {torch.bfloat16: "c10::BFloat16", torch.float32: "float"}
_RUN_FIELDS = {
    "run_id", "process_id", "source", "profile_id", "program", "sources", "identity", "flags",
    "weight_dtype", "weight_values", "weights_sha256", "adapter_sha256", "autocast", "kernels",
    "condition_sha256",
}  # fmt: skip


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _known(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() not in ("", "unknown", "auto", "none")


def tensor_sha256(tensor: Tensor) -> str:
    """``tensor_digest`` of the whole tensor as one sample, so dtype and shape are in it."""
    return bytes(tensor_digest(tensor.detach()[None])[0].tolist()).hex()


def condition_sha256(condition_latents: Tensor) -> str:
    """The digest of #1551 of a batch of one: BF16, one sample ``[96, F, H, W]``."""
    _require(
        condition_latents.dtype == torch.bfloat16 and len(condition_latents) == 1,
        "condition_latents must be BF16 with a batch of 1",
    )
    return tensor_sha256(condition_latents[0])


def exact_bf16(tensors: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Cast to BF16, and refuse a value that BF16 cannot hold."""
    result = {name: value.detach().bfloat16() for name, value in tensors.items()}
    for name, value in tensors.items():
        same = torch.equal(result[name].to(value.dtype), value)
        _require(same, f"{name} has values that BF16 cannot hold")
    return result


def weights_record(weights: Mapping[str, Tensor]) -> dict[str, str]:
    """The fields ``weight_dtype``, ``weight_values`` and ``weights_sha256`` of a run record.

    FP32 weights with BF16 values get the digest of the BF16 weights. Leave the adapter out, and
    use the names of the checkpoint.
    """
    dtypes = {str(value.dtype) for value in weights.values()}
    _require(len(dtypes) == 1, f"the weights have the dtypes {sorted(dtypes)}")
    exact = all(torch.equal(v.bfloat16().to(v.dtype), v) for v in weights.values())
    digest = weights_digest(exact_bf16(weights) if exact else weights)
    values = "bf16" if exact else "fp32"
    return {"weight_dtype": dtypes.pop(), "weight_values": values, "weights_sha256": digest}


def adapter_sha256(adapter: Mapping[str, Tensor] | None) -> str:
    """Digest of the LoRA factors as BF16 values, by their PEFT names; ``"none"`` without one."""
    return "none" if adapter is None else weights_digest(exact_bf16(adapter))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CaseLayout:
    """What the case of a fixture must hold. All sizes come from the fixture and the checkpoint."""

    fixture_id: str

    def __post_init__(self) -> None:
        known = self.fixture_id in CHECKPOINTS
        _require(known, f"unknown fixture {self.fixture_id!r}, expected one of {[*CHECKPOINTS]}")

    @property
    def fixture(self) -> dict[str, Any]:
        return require_fixture(self.fixture_id, CHECKPOINTS[self.fixture_id])

    @property
    def config(self) -> dict[str, Any]:
        return load_checkpoint_profile(CHECKPOINTS[self.fixture_id])["config"]

    @property
    def case_id(self) -> str:
        return f"{self.fixture_id.removeprefix('vace-')}-seed{self.fixture['seeds']['rollout']}"

    @property
    def steps(self) -> range:
        return range(self.fixture["sampler"]["run_steps"])

    @property
    def hint_step(self) -> int:
        return HINT_STEPS[self.fixture_id]

    @property
    def block_steps(self) -> tuple[int, ...]:
        return BLOCK_STEPS[self.fixture_id]

    @property
    def blocks(self) -> tuple[str, str]:
        """The middle control block, and the main block that takes its hint."""
        layers = self.config["vace_layers"]
        return f"vace_blocks.{len(layers) // 2}", f"blocks.{layers[len(layers) // 2]}"

    @property
    def token_shape(self) -> tuple[int, int, int]:
        latent, patch = self.fixture["latent"], self.config["patch_size"]
        tokens = latent["frames"] * latent["height"] * latent["width"]
        width = self.config["num_attention_heads"] * self.config["attention_head_dim"]
        return 1, tokens // (patch[0] * patch[1] * patch[2]), width

    def adapter_tensors(self) -> dict[str, tuple[int, ...]]:
        """Shapes of both factors for each attention projection of both chains."""
        rank, width = IDENTITY_GRPO["lora"]["r"], self.token_shape[2]
        chains = ("blocks", self.config["num_layers"]), ("vace_blocks", len(self.hint_names))
        return {
            f"{ADAPTER_PREFIX}{chain}.{i}.{module}.lora_{factor}.weight": shape
            for chain, count in chains
            for i in range(count)
            for module in _LORA_MODULES
            for factor, shape in (("A", (rank, width)), ("B", (width, rank)))
        }

    @property
    def hint_names(self) -> list[str]:
        return [f"hint.{i}" for i in range(len(self.config["vace_layers"]))]

    def _block_arguments(self, block: str) -> dict[str, tuple[int, ...]]:
        """The inputs that have a gradient. The others are the two rotary tables."""
        hidden = "control_hidden_states" if block.startswith("vace_") else "hidden_states"
        width = self.token_shape[2]
        text, time = (1, self.fixture["text_tokens"], width), (1, 6, width)
        return {hidden: self.token_shape, "encoder_hidden_states": text, "temb": time}

    def block_outputs(self, block: str) -> tuple[str, ...]:
        """The names of the outputs. That of the main block is taken before the hint is added."""
        control = block.startswith("vace_")
        return ("hint", "control_hidden_states") if control else ("hidden_states",)

    def _block_inputs(self, block: str) -> dict[str, Any]:
        tokens, head = self.token_shape[1], self.config["attention_head_dim"]
        shapes = {f"input.{k}": v for k, v in self._block_arguments(block).items()}
        shapes |= {f"output_grad.{name}": self.token_shape for name in self.block_outputs(block)}
        rotary = {f"input.rotary_emb.{i}": ((1, tokens, 1, head), torch.float32) for i in (0, 1)}
        return {name: (shape, torch.bfloat16) for name, shape in shapes.items()} | rotary

    def _block_results(self, block: str, arm: str) -> dict[str, Any]:
        """With the adapter only its factors have weight gradients, else all weights."""
        if arm.endswith("_adapter"):
            weights, prefix = self.adapter_tensors(), f"{ADAPTER_PREFIX}{block}."
        else:
            schema = expected_transformer_schema(self.config)
            weights, prefix = {k: tuple(v.shape) for k, v in schema.items()}, f"{block}."
        shapes = {f"output.{name}": self.token_shape for name in self.block_outputs(block)}
        shapes |= {f"input_grad.{k}": v for k, v in self._block_arguments(block).items()}
        for name, shape in weights.items():
            if name.startswith(prefix):
                shapes[f"weight_grad.{name.removeprefix(prefix)}"] = shape
        return {name: (shape, arm_dtype(arm)) for name, shape in shapes.items()}

    @cached_property
    def files(self) -> dict[str, dict[str, tuple[tuple[int, ...] | None, torch.dtype | None]]]:
        """Shape and dtype of each tensor by file, for all arms. ``None``: any."""
        latent = self.fixture["latent"]
        sample = tuple(latent[k] for k in ("channels", "frames", "height", "width"))
        files: dict[str, dict[str, Any]] = {
            TRAJECTORY: {name: (None, None) for name in _trajectory_tensors()},
            ADAPTER: {k: (shape, torch.bfloat16) for k, shape in self.adapter_tensors().items()},
        }
        for arm in (*REQUIRED_ARMS, *OPTIONAL_ARMS):
            digests = (len(self.steps), len(BRANCHES), len(self.hint_names), 32), torch.uint8
            velocity = (len(self.steps), *sample), arm_dtype(arm)
            files[f"velocity/{arm}.safetensors"] = {
                **dict.fromkeys(BRANCHES, velocity),
                "hint_digests": digests,
            }
        for arm in LIMIT_ARMS:
            hints = dict.fromkeys(self.hint_names, (self.token_shape, arm_dtype(arm)))
            files[f"hints/{arm}.safetensors"] = hints
        for step in self.block_steps:
            inputs = {f"{b}.{k}": v for b in self.blocks for k, v in self._block_inputs(b).items()}
            files[f"blocks/{step:02d}-inputs.safetensors"] = inputs
            for arm in LIMIT_ARMS:
                files[f"blocks/{step:02d}-{arm}.safetensors"] = {
                    f"{b}.{k}": v
                    for b in self.blocks
                    for k, v in self._block_results(b, arm).items()
                }
        return files

    def runs(self) -> set[str]:
        """Keys of the run records that a case needs; optional arms come on top."""
        blocks = {f"{arm}/blocks" for arm in LIMIT_ARMS} if self.block_steps else set()
        return {"record", *REQUIRED_ARMS} | blocks


def arm_dtype(arm: str) -> torch.dtype | None:
    """The dtype of the results of a limit arm; other programs may return either."""
    if arm not in LIMIT_ARMS:
        return None
    return torch.bfloat16 if "bf16" in arm else torch.float32


def _trajectory_tensors() -> list[str]:
    return [x.name for x in fields(VaceTrajectory) if "Tensor" in str(x.type)]


def write_tensors(
    case: Path, file: str, tensors: Mapping[str, Tensor], condition: str, layout: CaseLayout
) -> None:
    """Write one file of ``layout.files``, and refuse an existing or incomplete one.

    ``condition`` is ``condition_sha256`` of the trajectory. It goes into the header of the file.
    """
    _require(file in layout.files, f"unknown file {file!r}")
    _require(file != TRAJECTORY, "write_trajectory writes this file")
    tensors = {k: v.detach().cpu().contiguous().clone() for k, v in tensors.items()}
    _check_tensors(file, tensors, layout)
    _save(case / file, tensors, {"schema": SCHEMA, "condition_sha256": condition})


def write_trajectory(case: Path, trajectory: VaceTrajectory, layout: CaseLayout) -> str:
    """Write the trajectory, and return its ``condition_sha256`` for all other files."""
    check_trajectory(trajectory, layout)
    values = {x.name: getattr(trajectory, x.name) for x in fields(VaceTrajectory)}
    tensors = {k: v.cpu().contiguous().clone() for k, v in values.items() if isinstance(v, Tensor)}
    settings = {k: v for k, v in values.items() if not isinstance(v, Tensor)}
    condition = condition_sha256(trajectory.condition_latents)
    header = {"schema": SCHEMA, "condition_sha256": condition, "settings": json.dumps(settings)}
    _save(case / TRAJECTORY, tensors, header)
    return condition


def read_trajectory(case: Path, layout: CaseLayout) -> VaceTrajectory:
    """Read a trajectory with all checks of :class:`VaceTrajectory` and of the fixture.

    No manifest is needed, so this is the loader for a case that is not complete yet.
    """
    tensors, header = _read(case / TRAJECTORY)
    _check_tensors(TRAJECTORY, tensors, layout)
    settings = json.loads(header.get("settings", "{}"))
    wrong = {*tensors, *settings} ^ {x.name for x in fields(VaceTrajectory)}
    _require(not wrong, f"{TRAJECTORY}: missing or unexpected fields: {sorted(wrong)}")
    trajectory = VaceTrajectory(**tensors, **settings, take_ownership=True)
    check_trajectory(trajectory, layout)
    condition = condition_sha256(trajectory.condition_latents)
    _require(header.get("condition_sha256") == condition, f"{TRAJECTORY}: another condition")
    return trajectory


def check_trajectory(trajectory: VaceTrajectory, layout: CaseLayout) -> None:
    """Refuse the trajectory of another fixture. It cannot tell a wrong prompt or image order."""
    latent, sampler = layout.fixture["latent"], layout.fixture["sampler"]
    steps = len(layout.steps)
    shape = (1, steps + 1, *(latent[k] for k in ("channels", "frames", "height", "width")))
    table = torch.tensor(sampler["sigmas"], dtype=torch.float32)
    timesteps = torch.tensor([sampler["timesteps"][:steps]], dtype=torch.int64)
    scales = [sampler["conditioning_scale"]] * len(layout.hint_names)
    for name, same in (
        ("checkpoint_id", trajectory.checkpoint_id == layout.fixture["checkpoint_id"]),
        ("all_latents", trajectory.all_latents.shape == shape),
        ("sigma_table", torch.equal(trajectory.sigma_table.cpu(), table)),
        ("all_timesteps", torch.equal(trajectory.all_timesteps.cpu(), timesteps)),
        ("cfg_scale", trajectory.cfg_scale == sampler["cfg_scale"]),
        ("hint_scales", trajectory.hint_scales.tolist() == scales),
        (
            "reference_frames",
            trajectory.reference_frames == len(layout.fixture["reference_images"]),
        ),
    ):
        _require(same, f"{name} does not belong to {layout.fixture_id}")
    _require(trajectory.hint_digests is not None, "hint_digests are missing")
    _require(trajectory.mean_digests is not None, "mean_digests are missing")


def _check_tensors(file: str, tensors: Mapping[str, Tensor], layout: CaseLayout) -> None:
    expected = layout.files[file]
    wrong = sorted(tensors.keys() ^ expected.keys())
    _require(not wrong, f"{file}: {len(wrong)} missing or unexpected tensors, first {wrong[:1]}")
    for name, value in tensors.items():
        shape, dtype = expected[name]
        fits = shape in (None, tuple(value.shape)) and dtype in (None, value.dtype)
        found = f"{value.dtype} {list(value.shape)}"
        _require(fits, f"{file}: {name} is {found}, expected {dtype} {shape}")
        finite = not value.is_floating_point() or bool(value.isfinite().all())
        _require(finite, f"{file}: {name} must be finite")
    if file == ADAPTER:
        zero = [name for name, value in tensors.items() if not value.any()]
        _require(not zero, f"{file}: a factor is zero: {zero[:1]}")
    if file.endswith("-inputs.safetensors"):
        control, main = layout.blocks
        scale = layout.fixture["sampler"]["conditioning_scale"]
        hint = tensors[f"{control}.output_grad.hint"]
        same = torch.equal(hint, tensors[f"{main}.output_grad.hidden_states"] * scale)
        _require(same, f"{file}: {main} does not take the hint of {control}")


def _save(path: Path, tensors: dict[str, Tensor], header: dict[str, str]) -> None:
    _require(not path.exists(), f"{path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path, metadata=header)


def _read(path: Path) -> tuple[dict[str, Tensor], dict[str, str]]:
    with safe_open(path, framework="pt", device="cpu") as file:
        return {name: file.get_tensor(name) for name in file.keys()}, file.metadata() or {}


def _json(value: Any) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()


def check_runs(runs: Mapping[str, Mapping[str, Any]], layout: CaseLayout, condition: str) -> None:
    """Refuse run records that cannot belong to the arms of one case.

    Each record needs the fields of ``_RUN_FIELDS``. ``sources`` is what ``check_source`` returned
    and ``identity`` what ``environment`` returned. ``kernels`` holds ``forward`` and ``backward``
    with backend, query dtype and number of calls; ``backward`` is ``None`` in a run without one.
    """
    allowed = layout.runs() | set(OPTIONAL_ARMS)
    wrong = sorted((layout.runs() - runs.keys()) | (runs.keys() - allowed))
    _require(not wrong, f"missing or unexpected runs: {wrong}")
    for key, run in runs.items():
        check_run(key, run, condition)
    ids = [run["run_id"] for run in runs.values()]
    _require(len(set(ids)) == len(ids), "two runs have the same run_id")
    limits = [run for key, run in runs.items() if key.removesuffix("/blocks") in LIMIT_ARMS]
    for name in ("weights_sha256", "identity"):
        same = all(run[name] == limits[0][name] for run in limits)
        _require(same, f"{name} differs between the arms for the limits")


def check_run(key: str, run: Mapping[str, Any], condition: str) -> None:
    """Refuse one run record that does not fit the arm ``key`` (:func:`check_runs`)."""
    missing = sorted(_RUN_FIELDS - run.keys())
    _require(not missing, f"{key}: missing fields: {missing}")
    arm, program = key.removesuffix("/blocks"), key.split("_")[0].split("/")[0]
    adapter = arm == "record" or arm.endswith("_adapter")
    weights = torch.bfloat16 if arm.startswith(("diffusers_bf16", "omni")) else torch.float32
    exact = weights == torch.bfloat16 or arm in LIMIT_ARMS
    query = _QUERY[torch.float32 if arm.startswith("diffusers_fp32") else torch.bfloat16]
    for name, expected in (
        ("condition_sha256", condition),
        ("program", PROGRAMS["recipe" if arm == "record" else program]),
        ("source", "pipeline" if arm == "record" else "direct"),
        ("weight_dtype", str(weights)),
        ("weight_values", "bf16" if exact else "fp32"),
        ("autocast", "none" if exact else "bfloat16"),
    ):
        found = run[name]
        _require(found == expected, f"{key}: {name} is {found!r}, expected {expected!r}")
    for name in ("run_id", "process_id", "profile_id", "weights_sha256"):
        _require(_known(run[name]), f"{key}: {name} is unknown")
    _require(_known(run["adapter_sha256"]) == adapter, f"{key}: wrong adapter_sha256")
    for name in ("sources", "identity", "flags"):
        _require(bool(run[name]), f"{key}: {name} is empty")
    kernels = run["kernels"]
    _require(kernels.keys() == {"forward", "backward"}, f"{key}: kernels need both directions")
    backward = kernels["backward"] is not None
    _require(backward == key.endswith("/blocks"), f"{key}: wrong backward kernel")
    for name, kernel in kernels.items():
        if kernel is None and name == "backward":
            continue
        _require(_known(kernel["backend"]) and kernel["calls"] > 0, f"{key}: unknown {name} kernel")
        found = kernel["query_dtype"]
        _require(found == query, f"{key}: the {name} query is {found}, expected {query}")


def write_manifest(
    case: Path,
    layout: CaseLayout,
    *,
    runs: Mapping[str, Mapping[str, Any]],
    encoding: Mapping[str, Any],
) -> str:
    """Check a finished case, write its ``manifest.json``, and return the SHA-256 of that file.

    Refused: a missing or unexpected file, tensor or run, a file of another condition, and an
    existing manifest. ``encoding`` holds the ``run_id`` of the one encoding, the SHA-256 of both
    prompts (UTF-8) and of each reference image file, in the order of the fixture.
    """
    _require(not (case / MANIFEST).exists(), f"{case / MANIFEST} exists")
    trajectory = read_trajectory(case, layout)
    condition = condition_sha256(trajectory.condition_latents)
    check_runs(runs, layout, condition)
    _require(runs["record"]["run_id"] == trajectory.run_id, "record: another run_id")
    check_encoding(encoding, layout)
    absent = {f"velocity/{arm}.safetensors" for arm in OPTIONAL_ARMS if arm not in runs}
    expected = layout.files.keys() - absent
    found = {x.relative_to(case).as_posix() for x in case.rglob("*") if x.is_file()}
    wrong = sorted(found ^ (expected | {ADAPTER_CONFIG, METRICS}))
    _require(not wrong, f"missing or unexpected files: {wrong}")
    tensors = {}
    for file in sorted(expected):
        values, header = _read(case / file)
        _check_tensors(file, values, layout)
        _require(header.get("condition_sha256") == condition, f"{file}: another condition")
        tensors[file] = {k: _describe(v) for k, v in sorted(values.items())}
        if file == ADAPTER:
            digest = adapter_sha256(values)
            wrong = [k for k, v in runs.items() if v["adapter_sha256"] not in ("none", digest)]
            _require(not wrong, f"another adapter in {wrong}")
    files = {
        name: {"bytes": (case / name).stat().st_size, "sha256": file_sha256(case / name)}
        for name in sorted(found)
    }
    manifest = {
        "schema": SCHEMA,
        "fixture_id": layout.fixture_id,
        "fixture_sha256": fixture_fingerprint(layout.fixture),
        "checkpoint_id": CHECKPOINTS[layout.fixture_id],
        "condition_sha256": condition,
        "adapter_sha256": digest,
        "encoding": dict(encoding),
        "files": files,
        "tensors": tensors,
        "runs": {key: dict(run) for key, run in runs.items()},
    }
    (case / MANIFEST).write_bytes(_json(manifest))
    return file_sha256(case / MANIFEST)


def check_encoding(encoding: Mapping[str, Any], layout: CaseLayout) -> None:
    """The roles of the prompts and the order of the images, which the trajectory cannot show."""
    fixture = layout.fixture
    expected = {
        "prompt_sha256": hashlib.sha256(fixture["prompt"].encode()).hexdigest(),
        "negative_prompt_sha256": hashlib.sha256(fixture["negative_prompt"].encode()).hexdigest(),
        "reference_image_sha256": list(fixture["reference_images"]),
    }
    _require(encoding.keys() == set(_ENCODING), f"encoding needs {_ENCODING}")
    _require(_known(encoding["run_id"]), "encoding: run_id is unknown")
    for name, value in expected.items():
        _require(encoding[name] == value, f"encoding: {name} is not that of {layout.fixture_id}")


def _describe(tensor: Tensor) -> dict[str, Any]:
    dtype = str(tensor.dtype).removeprefix("torch.")
    return {"dtype": dtype, "shape": list(tensor.shape), "sha256": tensor_sha256(tensor)}
