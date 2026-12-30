# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Recorded inputs and references of Wan VACE: file format, loader and comparisons (RFC #1353).

One case holds one fixture. ``tools/validation/models/vace_native_inputs.py`` makes it. Files::

    <case>/manifest.json                 every tensor, file and run, see :func:`write_manifest`
    <case>/trajectory.safetensors        the fields of VaceTrajectory
    <case>/adapter/adapter_model.safetensors, adapter_config.json    PEFT format
    <case>/velocity/<arm>.safetensors    velocities, and the digests of all hints
    <case>/hints/<arm>.safetensors       all hints of one step, positive branch
    <case>/blocks/<step>-inputs.safetensors, <step>-<arm>.safetensors
                                         one control block and the main block that takes its hint
    <case>/metrics.json                  the errors of every process, see :func:`check_metrics`

:class:`CaseLayout` lists the tensors of each file. The branches of ``hint_digests`` in
``velocity/<arm>.safetensors`` are in the order of ``BRANCHES``, negative then positive; those of
``hint_digests`` in the trajectory are in the order of its ``cfg_branches``, which is positive then
negative in the recorded cases.

An arm is a program and a precision, with the suffix ``_adapter`` if the fixed adapter is on. The
limits come from ``diffusers_bf16`` against ``diffusers_fp32``, which has the same BF16 weight
values. The other arms, such as ``omni``, are stored to compare with. They set no limit and are no
reference.

A later row opens a case with :func:`load_native_inputs`, computes a :class:`NativeResult` from its
tensors, and compares it with :func:`compare_velocity`, :func:`compare_hints` or
:func:`compare_gradients` and the limits of :func:`load_limits`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, fields
from functools import cached_property
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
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
from rl_engine.validation.common.native_limits import (
    Errors,
    Grade,
    grade,
    limits_from_errors,
    measure_errors,
    pair_errors,
)
from rl_engine.validation.models.vace_native_kernels import NATIVE_KERNELS, join_limits

SCHEMA = "wan-vace-native-inputs.v1"
METRICS_SCHEMA, LIMITS_SCHEMA = "wan-vace-native-metrics.v1", "wan-vace-native-limits.v1"
PINS = Path(__file__).with_suffix(".json")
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
_NOTES = ".cache/huggingface/download"
_QUERY = {torch.bfloat16: "c10::BFloat16", torch.float32: "float"}
_TF32 = ("matmul_allow_tf32", "cudnn_allow_tf32")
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


def replay_digests(tensors: Mapping[str, Tensor]) -> dict[str, str]:
    """The digests of the inputs of a block replay at one step, for ``block_inputs`` of its run.

    ``tensors`` are those that the blocks got, by the names of ``blocks/<step>-inputs``. All but
    the rotary tables are digested as BF16 values, so that inputs widened to FP32 give the digests
    of the file. A value that BF16 cannot hold is refused.
    """
    half = exact_bf16({k: v for k, v in tensors.items() if ".rotary_emb." not in k})
    return {name: tensor_sha256(value) for name, value in {**tensors, **half}.items()}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CaseLayout:
    """What the case of a fixture must hold. All sizes come from the fixture and the checkpoint.

    A new fixture, also of another checkpoint, needs an entry in ``CHECKPOINTS``, ``HINT_STEPS``
    and ``BLOCK_STEPS``. Each checkpoint has its own limits (:func:`build_limits`).
    """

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

    @cached_property
    def errors(self) -> dict[str, dict[str, set[str]]]:
        """The names of the errors that each process measures, by adapter and position.

        Velocity and hints at every step and branch, each block replay twice. The files hold only
        the hints of ``hint_step``, positive branch, so only those hint errors can be recomputed.
        """
        result = {}
        for kind, arm in (("base", LIMIT_ARMS[0]), ("adapter", LIMIT_ARMS[2])):
            call = {"velocity", *self.hint_names}
            names = {f"step-{i:02d}/{b}": set(call) for i in self.steps for b in BRANCHES}
            for i in self.block_steps:
                block = self.files[f"blocks/{i:02d}-{arm}.safetensors"].keys()
                names |= {f"step-{i:02d}/pass-{n}": set(block) for n in (1, 2)}
            result[kind] = names
        return result

    def runs(self) -> set[str]:
        """Keys of the run records that a case needs; optional arms come on top."""
        blocks = {"capture", *(f"{x}/blocks" for x in LIMIT_ARMS)} if self.block_steps else set()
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


def _read(
    path: Path, names: Collection[str] | None = None
) -> tuple[dict[str, Tensor], dict[str, str]]:
    with safe_open(path, framework="pt", device="cpu") as file:
        keys = file.keys() if names is None else sorted(names)
        return {name: file.get_tensor(name) for name in keys}, file.metadata() or {}


def _json(value: Any) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()


def check_runs(runs: Mapping[str, Mapping[str, Any]], layout: CaseLayout, condition: str) -> None:
    """Refuse run records that cannot belong to the arms of one case.

    Each record needs the fields of ``_RUN_FIELDS``. ``sources`` is what ``check_source`` returned
    by program and ``identity`` what ``environment`` returned. ``flags`` are read from torch while
    the arm runs. ``kernels`` holds ``forward`` and ``backward`` with backend, query dtype and
    number of calls; ``backward`` is ``None`` in a run without one.

    ``capture`` is the process that recorded the block inputs. Its ``kernels`` are ``{"step-05":
    {"forward": {branch: kernel}, "backward": kernel}, ...}``, and the backward is that of the
    positive branch. It and the ``/blocks`` runs also have ``block_inputs``, the result of
    :func:`replay_digests` by step. :func:`_check_alike` compares the runs with each other.
    """
    allowed = layout.runs() | set(OPTIONAL_ARMS)
    wrong = sorted((layout.runs() - runs.keys()) | (runs.keys() - allowed))
    _require(not wrong, f"missing or unexpected runs: {wrong}")
    steps = {f"step-{step:02d}" for step in layout.block_steps}
    for key, run in runs.items():
        check_run(key, run, condition)
        for name in ("block_inputs", *(["kernels"] if key == "capture" else [])):
            same = run.get(name, {}).keys() == (steps if _has_blocks(key) else set())
            _require(same, f"{key}: {name} needs {sorted(steps)}")
    ids = [run["run_id"] for run in runs.values()]
    _require(len(set(ids)) == len(ids), "two runs have the same run_id")
    order = sorted(runs, key=lambda key: key.removesuffix("/blocks") not in LIMIT_ARMS)
    _check_alike([(key, runs[key]) for key in order])


def _has_blocks(key: str) -> bool:
    return key == "capture" or key.endswith("/blocks")


def check_run(key: str, run: Mapping[str, Any], condition: str) -> None:
    """Refuse one run record that does not fit the arm ``key`` (:func:`check_runs`)."""
    _check_record(key, run)
    arm, program = key.removesuffix("/blocks"), key.split("_")[0].split("/")[0]
    program = {"record": "recipe", "capture": "diffusers"}.get(program, program)
    adapter = arm == "record" or arm.endswith("_adapter")
    half = arm.startswith(("diffusers_bf16", "omni", "capture"))
    exact = half or arm in LIMIT_ARMS
    for name, expected in (
        ("condition_sha256", condition),
        ("program", PROGRAMS[program]),
        ("source", "pipeline" if arm == "record" else "direct"),
        ("weight_dtype", str(torch.bfloat16 if half else torch.float32)),
        ("weight_values", "bf16" if exact else "fp32"),
        ("autocast", "none" if exact else "bfloat16"),
    ):
        found = run[name]
        _require(found == expected, f"{key}: {name} is {found!r}, expected {expected!r}")
    _require(_known(run["adapter_sha256"]) == adapter, f"{key}: wrong adapter_sha256")
    if arm in LIMIT_ARMS or key == "capture":
        _check_tf32(key, run)
    if _has_blocks(key):
        _require(bool(run.get("block_inputs")), f"{key}: block_inputs is missing")
    query = _QUERY[torch.float32 if arm.startswith("diffusers_fp32") else torch.bfloat16]
    for place, kernels, backward in _kernels_by_call(key, run):
        _check_kernels(place, kernels, backward=backward)
        for name, kernel in kernels.items():
            found = kernel["query_dtype"] if kernel else query
            _require(found == query, f"{place}: the {name} query is {found}, expected {query}")


def _kernels_by_call(
    key: str, run: Mapping[str, Any]
) -> list[tuple[str, Mapping[str, Mapping[str, Any] | None], bool]]:
    """Name, kernels by direction, and whether a backward ran, for each call of a run."""
    kernels = run["kernels"]
    if key != "capture":
        return [(key, kernels, key.endswith("/blocks"))]
    result = []
    for step, calls in kernels.items():
        same = calls.keys() == {"forward", "backward"} and calls["forward"].keys() == set(BRANCHES)
        _require(same, f"{key}: kernels of {step} need both directions and both forward branches")
        for branch in BRANCHES:
            back = branch == "positive"
            call = {
                "forward": calls["forward"][branch],
                "backward": calls["backward"] if back else None,
            }
            result.append((f"{key} {step}/{branch}", call, back))
    return result


def _check_record(key: str, run: Mapping[str, Any]) -> None:
    missing = sorted(_RUN_FIELDS - run.keys())
    _require(not missing, f"{key}: missing fields: {missing}")
    for name in ("run_id", "process_id", "profile_id", "weights_sha256", "condition_sha256"):
        _require(_known(run[name]), f"{key}: {name} is unknown")
    for name in ("sources", "identity", "flags"):
        _require(bool(run[name]), f"{key}: {name} is empty")
    _require(_known(run["identity"].get("gpu")), f"{key}: the card is unknown")


def _check_kernels(key: str, kernels: Mapping[str, Any], *, backward: bool) -> None:
    _require(kernels.keys() == {"forward", "backward"}, f"{key}: kernels need both directions")
    _require((kernels["backward"] is not None) == backward, f"{key}: wrong backward kernel")
    for name, kernel in kernels.items():
        if name == "forward" or backward:
            known = bool(kernel) and _known(kernel["backend"]) and kernel["calls"] > 0
            _require(known, f"{key}: unknown {name} kernel")


def _check_tf32(key: str, run: Mapping[str, Any]) -> None:
    for name in _TF32:
        _require(run["flags"].get(name) is False, f"{key}: {name} is not off")


def _facts(key: str, run: Mapping[str, Any]) -> list[tuple[str, str, Any]]:
    """What a run shares with others: a name, the group of runs that share it, and the value."""
    identity = run["identity"]
    result = [("identity", run["program"], identity)]
    result += [(name, "all", identity.get(name)) for name in ("gpu", "sm", "driver")]
    if run["program"] != PROGRAMS["recipe"]:  # the recipe has an environment of its own
        result.append(("cuda", "all", identity.get("cuda")))
        result += [(f"{k} version", "all", v) for k, v in identity.get("versions", {}).items()]
    result += [("source", name, entry) for name, entry in run["sources"].items()]
    result.append(("weights_sha256", run["weight_values"], run["weights_sha256"]))
    if _known(run["adapter_sha256"]):
        result.append(("adapter_sha256", "all", run["adapter_sha256"]))
    if _has_blocks(key):
        result.append(("block_inputs", "all", run["block_inputs"]))
    for _, kernels, _ in _kernels_by_call(key, run):
        for direction, kernel in kernels.items():
            if kernel is not None:
                group = f"{direction} {kernel['query_dtype']}"
                result.append((f"{direction} backend", group, kernel["backend"]))
    return result


def _check_alike(runs: Sequence[tuple[str, Mapping[str, Any]]], prefix: str = "") -> None:
    """Refuse runs that differ from the runs before them, so give the limit arms first.

    All runs share card and driver, and those of one program the whole ``identity``. The engine
    has the CUDA and package versions of Diffusers, and may have more packages. A source is clean
    and the same in all runs that name it. All runs have one adapter and one set of block inputs,
    one weights digest for each ``weight_values``, and one attention backend for each query dtype
    and direction. FP32 weights with the digest of the BF16 weights are refused.
    """
    seen: dict[tuple[str, str], tuple[str, Any]] = {}
    for key, run in runs:
        for name, source in run["sources"].items():
            clean = isinstance(source, Mapping) and source.get("clean") is True
            _require(clean, f"{prefix}{key}: the source of {name} is not clean")
        for name, group, value in _facts(key, run):
            other, expected = seen.setdefault((name, group), (key, value))
            _require(value == expected, f"{prefix}{name} differs between {other} and {key}")
    bf16, fp32 = (seen.get(("weights_sha256", values)) for values in ("bf16", "fp32"))
    same = bool(bf16 and fp32) and bf16[1] == fp32[1]
    _require(not same, f"{prefix}the FP32 weights have the digest of the BF16 weights")


def check_metrics(metrics: Mapping[str, Any], layout: CaseLayout, condition: str) -> None:
    """Refuse ``metrics.json`` if it cannot give limits.

    Format: ``{"schema", "condition_sha256", "processes", "report"}``. Each process has ``runs``,
    the records of the limit arms, and ``errors``, as ``{"base" | "adapter": {position: {name:
    [relative L2, largest / RMS]}}}`` of BF16 against FP32 (:meth:`CaseLayout.errors`). At least
    two processes, no run twice, and :func:`_check_alike` for all runs. ``report`` is free.
    """
    _require(metrics.get("schema") == METRICS_SCHEMA, "metrics: another schema")
    _require(metrics.get("condition_sha256") == condition, "metrics: another condition")
    processes = metrics["processes"]
    _require(len(processes) >= 2, "metrics: a repeat needs two processes")
    expected = {key for key in layout.runs() if key.removesuffix("/blocks") in LIMIT_ARMS}
    seen: list[tuple[str, Mapping[str, Any]]] = []
    for process, result in processes.items():
        _require(result["runs"].keys() == expected, f"metrics: {process} needs {sorted(expected)}")
        for key, run in result["runs"].items():
            check_run(key, run, condition)
            _require(run["process_id"] == process, f"metrics: {key} is not of process {process}")
            seen.append((f"{process} {key}", run))
        for kind, positions in layout.errors.items():
            found = result["errors"].get(kind, {})
            wrong = sorted(found.keys() ^ positions.keys())
            _require(not wrong, f"metrics: missing or unexpected positions in {kind}: {wrong}")
            for position, names in positions.items():
                errors = found[position]
                same = errors.keys() == names
                _require(same, f"metrics: missing or unexpected tensors in {kind} {position}")
                for name, pair in errors.items():
                    valid = len(pair) == 2 and all(isfinite(x) and x >= 0 for x in pair)
                    _require(valid, f"metrics: {kind} {position} {name} is not a valid error")
    ids = [run["run_id"] for _, run in seen]
    _require(len(set(ids)) == len(ids), "metrics: the same run is not a repeat")
    _check_alike(seen, "metrics: ")


def _stored_errors(case: Path, layout: CaseLayout) -> dict[str, dict[str, Errors]]:
    """The errors of the stored tensors. They hold the first of the two gradient passes."""
    result: dict[str, dict[str, Errors]] = {}
    for kind, suffix in (("base", ""), ("adapter", "_adapter")):

        def read(folder: str, suffix: str = suffix) -> list[dict[str, Tensor]]:
            names = (f"{folder}diffusers_{x}{suffix}.safetensors" for x in ("bf16", "fp32"))
            return [_read(case / name)[0] for name in names]

        errors: dict[str, Errors] = {}
        native, fp32 = read("velocity/")
        for step in layout.steps:
            for branch in BRANCHES:
                pair = measure_errors(native[branch][step], fp32[branch][step])
                errors[f"step-{step:02d}/{branch}"] = {"velocity": pair}
        errors[f"step-{layout.hint_step:02d}/positive"] |= pair_errors(*read("hints/"))
        for step in layout.block_steps:
            errors[f"step-{step:02d}/pass-1"] = pair_errors(*read(f"blocks/{step:02d}-"))
        result[kind] = errors
    return result


def _check_stored(case: Path, layout: CaseLayout, manifest: Mapping[str, Any]) -> None:
    """The stored limit arms must be those of one process of ``metrics.json``.

    That process must have the errors that the stored tensors give, and the replays must have
    taken the stored block inputs.
    """
    for step in layout.block_steps:
        stored = manifest["tensors"][f"blocks/{step:02d}-inputs.safetensors"]
        taken = manifest["runs"]["capture"]["block_inputs"][f"step-{step:02d}"]
        same = taken == {name: entry["sha256"] for name, entry in stored.items()}
        _require(same, f"step {step:02d} has other inputs than the replays")
    metrics = json.loads((case / METRICS).read_bytes())
    check_metrics(metrics, layout, manifest["condition_sha256"])
    process = manifest["runs"][LIMIT_ARMS[0]]["process_id"]
    _require(process in metrics["processes"], "the stored tensors are of no process in the metrics")
    recorded = metrics["processes"][process]
    for key, run in recorded["runs"].items():
        _require(run == manifest["runs"][key], f"{key}: the metrics have another run record")
    for kind, positions in _stored_errors(case, layout).items():
        for position, errors in positions.items():
            for name, pair in errors.items():
                found = recorded["errors"][kind][position][name]
                same = all(isclose(a, b, rel_tol=1e-9) for a, b in zip(found, pair, strict=True))
                _require(same, f"{kind} {position} {name}: the metrics do not fit the tensors")


def write_manifest(
    case: Path,
    layout: CaseLayout,
    *,
    runs: Mapping[str, Mapping[str, Any]],
    encoding: Mapping[str, Any],
) -> str:
    """Check a finished case, write its ``manifest.json``, and return the SHA-256 of that file.

    Refused: a missing or unexpected file, tensor or run, a file of another condition, and an
    existing manifest; runs that do not fit each other (:func:`check_runs`); block inputs that are
    not those of the replays; metrics that :func:`check_metrics` refuses or that the tensors do
    not give. The tensors can confirm the hint errors only at ``hint_step``, positive branch.

    ``encoding`` holds the ``run_id`` of the process that read the images and the prompts, the
    SHA-256 of both prompts (UTF-8), and the SHA-256 of the decoded pixels of each reference image,
    in the order of the fixture. ``record`` encodes the same inputs again and makes the stored
    condition; the tool requires equal bits in both.
    """
    _require(not (case / MANIFEST).exists(), f"{case / MANIFEST} exists")
    manifest = _make_manifest(case, layout, runs, encoding)
    _check_stored(case, layout, manifest)
    (case / MANIFEST).write_bytes(_json(manifest))
    return file_sha256(case / MANIFEST)


def _case_identity(layout: CaseLayout) -> dict[str, str]:
    return {
        "fixture_id": layout.fixture_id,
        "fixture_sha256": fixture_fingerprint(layout.fixture),
        "checkpoint_id": CHECKPOINTS[layout.fixture_id],
    }


def _make_manifest(
    case: Path,
    layout: CaseLayout,
    runs: Mapping[str, Mapping[str, Any]],
    encoding: Mapping[str, Any],
) -> dict[str, Any]:
    """The manifest of the files in ``case``, with all checks but :func:`_check_stored`."""
    trajectory = read_trajectory(case, layout)
    condition = condition_sha256(trajectory.condition_latents)
    check_runs(runs, layout, condition)
    _require(runs["record"]["run_id"] == trajectory.run_id, "record: another run_id")
    check_encoding(encoding, layout)
    absent = {f"velocity/{arm}.safetensors" for arm in OPTIONAL_ARMS if arm not in runs}
    expected = layout.files.keys() - absent
    found = {x.relative_to(case).as_posix() for x in case.rglob("*") if x.is_file()} - {MANIFEST}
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
    return {
        "schema": SCHEMA,
        **_case_identity(layout),
        "condition_sha256": condition,
        "adapter_sha256": digest,
        "encoding": dict(encoding),
        "files": files,
        "tensors": tensors,
        "runs": json.loads(_json(runs)),
    }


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


@dataclass(frozen=True)
class NativeResult:
    """Tensors with a digest of all inputs that gave them, and the record of the run.

    Later rows build ``inputs`` from the tensors that they passed to the model, with
    :func:`velocity_inputs` or :func:`block_inputs`, and never copy it from a reference.
    """

    kind: str  # "velocity", "hints" or "gradients"
    tensors: Mapping[str, Tensor]
    inputs: Mapping[str, Any]
    run: Mapping[str, Any]


_CALL_INPUTS = frozenset(
    ("latents", "timestep", "prompt_embeds", "condition_latents", "hint_scales", "adapter")
)


def velocity_inputs(
    *,
    latents: Tensor,
    timestep: Tensor | float,
    prompt_embeds: Tensor,
    condition_latents: Tensor,
    hint_scales: Tensor | Sequence[float],
    adapter: Mapping[str, Tensor] | None,
) -> dict[str, Any]:
    """Digest the inputs of one transformer call, with a batch of 1.

    Pass the tensors in the recorded dtype, before the model casts them. ``prompt_embeds`` tells
    the CFG branch, ``latents`` and ``timestep`` the step.

    The digest is that of the recorded FP32 latents, but both limit arms got them rounded to BF16
    (``latents.bfloat16()``, in the FP32 arm widened again). A result to compare must be computed
    from the same rounded values, and this digest does not show whether it was.
    """
    _require(latents.dtype == torch.float32 and len(latents) == 1, "latents must be FP32, batch 1")
    exact = not isinstance(timestep, Tensor) or timestep.dtype in (
        torch.int64,
        torch.float32,
        torch.float64,
    )
    _require(exact, "the timestep must be exact, so no BF16 or FP16")
    scales = hint_scales.tolist() if isinstance(hint_scales, Tensor) else hint_scales
    return {
        "latents": tensor_sha256(latents),
        "timestep": float(timestep),
        "prompt_embeds": tensor_sha256(prompt_embeds),
        "condition_latents": condition_sha256(condition_latents),
        "hint_scales": [float(scale) for scale in scales],
        "adapter": adapter_sha256(adapter),
    }


def block_inputs(
    block: str, tensors: Mapping[str, Tensor], adapter: Mapping[str, Tensor] | None
) -> dict[str, Any]:
    """Digest the inputs and output gradients of one block, by the names of the input file."""
    digests = {name: tensor_sha256(value) for name, value in tensors.items()}
    wrong = [name for name in digests if not name.startswith(f"{block}.")]
    _require(bool(digests) and not wrong, f"{wrong} are not inputs of {block}")
    return {"block": block, **digests, "adapter": adapter_sha256(adapter)}


@dataclass(frozen=True)
class NativeInputs:
    """One recorded case. Every tensor is compared with the manifest when it is read."""

    case: Path
    layout: CaseLayout
    manifest: Mapping[str, Any]
    trajectory: VaceTrajectory

    def tensors(self, file: str, prefix: str = "") -> dict[str, Tensor]:
        """The tensors of one file whose names start with ``prefix``."""
        entries = self.manifest["tensors"].get(file)
        _require(entries is not None, f"{self.layout.case_id} has no file {file!r}")
        names = {name for name in entries if name.startswith(prefix)}
        _require(bool(names), f"{file} has no tensor {prefix!r}")
        tensors, _ = _read(self.case / file, names)
        for name in sorted(names):
            _require(_describe(tensors[name]) == entries[name], f"{file}: {name} was changed")
        return tensors

    @cached_property
    def adapter(self) -> dict[str, Tensor]:
        """The LoRA factors by PEFT name. The folder ``adapter`` of the case has the PEFT format."""
        return self.tensors(ADAPTER)

    def _adapter(self, arm: str) -> dict[str, Tensor] | None:
        return self.adapter if arm.endswith("_adapter") else None

    def step(self, step: int, branch: str) -> dict[str, Any]:
        """The arguments of :func:`velocity_inputs` at one step, without the adapter."""
        _require(branch in BRANCHES, f"unknown branch {branch!r}")
        _require(step in self.layout.steps, f"{self.layout.fixture_id} has no step {step}")
        record = self.trajectory
        text = record.prompt_embeds if branch == "positive" else record.negative_prompt_embeds
        return {
            "latents": record.all_latents[:, step],
            "timestep": record.all_timesteps[0, step].item(),
            "prompt_embeds": text,
            "condition_latents": record.condition_latents,
            "hint_scales": record.hint_scales,
        }

    def velocity(self, arm: str, step: int, branch: str) -> NativeResult:
        """The velocity of one arm, step and branch, before CFG."""
        inputs = velocity_inputs(**self.step(step, branch), adapter=self._adapter(arm))
        stored = self.tensors(f"velocity/{arm}.safetensors", branch)[branch]
        run = self.manifest["runs"][arm]
        return NativeResult("velocity", {"velocity": stored[step : step + 1]}, inputs, run)

    def hints(self, arm: str) -> NativeResult:
        """All hints at ``layout.hint_step``, positive branch, before the hint scale."""
        step = self.step(self.layout.hint_step, "positive")
        inputs = velocity_inputs(**step, adapter=self._adapter(arm))
        stored = self.tensors(f"hints/{arm}.safetensors")
        return NativeResult("hints", stored, inputs, self.manifest["runs"][arm])

    def block(self, step: int, block: str) -> dict[str, Tensor]:
        """The inputs of one block and the gradient that reaches each output."""
        return self.tensors(f"blocks/{step:02d}-inputs.safetensors", f"{block}.")

    def gradients(self, arm: str, step: int, block: str) -> NativeResult:
        """Outputs, input gradients and weight gradients of one block."""
        inputs = block_inputs(block, self.block(step, block), self._adapter(arm))
        stored = self.tensors(f"blocks/{step:02d}-{arm}.safetensors", f"{block}.")
        return NativeResult("gradients", stored, inputs, self.manifest["runs"][f"{arm}/blocks"])

    def metrics(self) -> dict[str, Any]:
        """The checked content of ``metrics.json``."""
        raw = (self.case / METRICS).read_bytes()
        same = hashlib.sha256(raw).hexdigest() == self.manifest["files"][METRICS]["sha256"]
        _require(same, f"{METRICS} was changed")
        metrics = json.loads(raw)
        check_metrics(metrics, self.layout, self.manifest["condition_sha256"])
        return metrics

    def verify(self) -> None:
        """Read the whole case, with every check of :func:`write_manifest`.

        The files must give this manifest again. A program that edits files, runs and metrics
        together can still pass; only the pins refuse that.
        """
        found = {x.relative_to(self.case).as_posix() for x in self.case.rglob("*") if x.is_file()}
        wrong = sorted(found ^ (self.manifest["files"].keys() | {MANIFEST}))
        _require(not wrong, f"missing or unexpected files: {wrong}")
        for name, entry in self.manifest["files"].items():
            same = file_sha256(self.case / name) == entry["sha256"]
            _require(same, f"{name} was changed")
        expected = _make_manifest(
            self.case, self.layout, self.manifest["runs"], self.manifest["encoding"]
        )
        names = expected.keys() | self.manifest.keys()
        wrong = sorted(k for k in names if expected.get(k) != self.manifest.get(k))
        _require(not wrong, f"the files give another {wrong}")
        _check_stored(self.case, self.layout, self.manifest)


def load_native_inputs(
    root: str | Path, fixture_id: str, *, pins: str | Path = PINS, unpublished: bool = False
) -> NativeInputs:
    """Open the case of ``fixture_id`` in the folder ``root`` of the set.

    The manifest must have the pinned SHA-256. A revision that the notes of ``hf download
    --local-dir`` or the snapshot folder of the cache name must be the pinned one.
    ``unpublished=True`` opens a new local set without pins, and refuses a downloaded one.
    Tensors are checked when they are read; :meth:`NativeInputs.verify` reads everything.
    """
    layout = CaseLayout(fixture_id)
    case = Path(root) / layout.case_id
    raw = (case / MANIFEST).read_bytes()
    revisions = _revisions(case)
    if unpublished:
        _require(not revisions, f"{case} was downloaded, so it needs the pins")
    else:
        pinned = json.loads(Path(pins).read_bytes())
        dataset, entry = pinned["dataset"], pinned["cases"].get(layout.case_id)
        _require(entry is not None, f"{layout.case_id} is not published")
        _require(hashlib.sha256(raw).hexdigest() == entry["manifest_sha256"], "another manifest")
        wrong = sorted(revisions - {dataset["revision"]})
        _require(not wrong, f"revision {wrong}, pinned {dataset['revision']}")
    manifest = json.loads(raw)
    _require(manifest.get("schema") == SCHEMA, "another manifest schema")
    for name, value in _case_identity(layout).items():
        _require(manifest.get(name) == value, f"not a case of {fixture_id}: another {name}")
    trajectory = read_trajectory(case, layout)
    result = NativeInputs(case, layout, manifest, trajectory)
    result.tensors(TRAJECTORY)
    condition = condition_sha256(trajectory.condition_latents)
    _require(manifest["condition_sha256"] == condition, "the manifest has another condition")
    check_runs(manifest["runs"], layout, condition)
    check_encoding(manifest["encoding"], layout)
    return result


def _revisions(case: Path) -> set[str]:
    """The dataset revisions of a download: from the hub notes, or from the cache snapshot."""
    case = case.absolute()
    for parent in case.parents:
        if parent.parent.name == "snapshots" and (parent.parent.parent / "blobs").is_dir():
            return {parent.name}
        notes = parent / _NOTES / case.relative_to(parent)
        if notes.is_dir():
            files = [x.relative_to(case) for x in case.rglob("*") if x.is_file()]
            found = [notes / f"{file.as_posix()}.metadata" for file in files]
            return {x.read_text().split()[0] for x in found if x.exists()}
    return set()


def make_pins(root: str | Path, *, repo_id: str, revision: str, path: str) -> bytes:
    """The content of the pins file for all cases in ``root``, once they are published."""
    _require(len(revision) == 40, "the revision must be a full commit")
    _require(not PurePosixPath(path).is_absolute(), "the path must be relative to the dataset")
    cases = [CaseLayout(fixture_id).case_id for fixture_id in CHECKPOINTS]
    digests = {x: {"manifest_sha256": file_sha256(Path(root) / x / MANIFEST)} for x in cases}
    dataset = {"repo_id": repo_id, "revision": revision, "path": path}
    return _json({"schema": SCHEMA, "dataset": dataset, "cases": digests})


def build_limits(cases: Sequence[NativeInputs]) -> dict[str, Any]:
    """The limits of #1352 section 3 from the metrics of all fixtures of one checkpoint.

    One limit for each tensor name, over all steps, branches, passes, processes and fixtures:
    twice the largest error of ``diffusers_bf16`` against ``diffusers_fp32``. ``None`` if twice the
    relative L2 error is 1 or more. ``spread`` is the largest change of an error between processes
    or passes on one input. For the published cases :func:`join_limits` adds the other kernels and
    cards to the largest error over RMS.
    """
    ids = sorted(case.layout.fixture_id for case in cases)
    checkpoint_id = CHECKPOINTS[ids[0]] if ids else None
    same = bool(ids) and ids == sorted(k for k, v in CHECKPOINTS.items() if v == checkpoint_id)
    _require(same, f"the limits need one case of each fixture of one checkpoint, got {ids}")
    metrics = {case.layout.case_id: case.metrics() for case in cases}
    runs = [
        (key, run)
        for value in metrics.values()
        for process in value["processes"].values()
        for key, run in process["runs"].items()
    ]
    ids = [run["run_id"] for _, run in runs]
    _require(len(set(ids)) == len(ids), "the same run is in two cases")
    first = runs[0][1]
    for name in ("identity", "weights_sha256"):
        same = all(run[name] == first[name] for _, run in runs)
        _require(same, f"{name} differs between the cases")
    adapters = {case.manifest["adapter_sha256"] for case in cases}
    _require(len(adapters) == 1, "the cases have different adapters")
    result: dict[str, Any] = {
        "schema": LIMITS_SCHEMA,
        "checkpoint_id": checkpoint_id,
        "identity": first["identity"],
        "weights_sha256": first["weights_sha256"],
        "adapter_sha256": adapters.pop(),
        "kernels": _kernels(runs),
        "cases": {
            case.layout.case_id: {
                "condition_sha256": case.manifest["condition_sha256"],
                "metrics_sha256": case.manifest["files"][METRICS]["sha256"],
                "processes": len(metrics[case.layout.case_id]["processes"]),
            }
            for case in cases
        },
    }
    for kind in ("base", "adapter"):
        # Values of one input, over the processes and passes, by tensor name and input.
        errors: dict[str, dict[str, list[Sequence[float]]]] = {}
        for case_id, value in metrics.items():
            for process in value["processes"].values():
                for position, names in process["errors"][kind].items():
                    place = f"{case_id}/{position.split('/pass-')[0]}"
                    for name, pair in names.items():
                        errors.setdefault(name, {}).setdefault(place, []).append(pair)
        result[kind] = {name: _limit(name, places) for name, places in sorted(errors.items())}
    return join_limits(result)


def _limit(name: str, places: Mapping[str, list[Sequence[float]]]) -> dict[str, Any]:
    pairs = [pair for values in places.values() for pair in values]
    limits, _ = limits_from_errors({name: pair} for pair in pairs)
    columns = [{k: [pair[i] for pair in v] for k, v in places.items()} for i in (0, 1)]
    return {
        "largest": [max(max(v) for v in column.values()) for column in columns],
        "at": [max(column, key=lambda k: max(column[k])) for column in columns],
        "spread": [max(max(v) - min(v) for v in column.values()) for column in columns],
        "inputs": len(places),
        "limit": list(limits[name]) if limits else None,
    }


def _kernels(runs: Sequence[tuple[str, Mapping[str, Any]]]) -> dict[str, str]:
    """One attention backend for each precision and direction."""
    result: dict[str, str] = {}
    for key, run in runs:
        for name, kernel in run["kernels"].items():
            if kernel is not None:
                place = f"{key.split('_')[1].split('/')[0]}/{name}"
                same = result.setdefault(place, kernel["backend"]) == kernel["backend"]
                _require(same, f"the {place} kernel differs between the runs")
    return result


def load_limits(path: str | Path) -> dict[str, Any]:
    """Read a limits file, and refuse a limit that is not twice its largest error.

    The limits of the published cases must also have the largest errors over RMS of
    ``vace_native_kernels.json``. A relative L2 that is edited together with its limit is accepted.
    The full check is :func:`check_limits`, which needs the recorded cases.
    """
    limits = json.loads(Path(path).read_bytes())
    _require(limits.get("schema") == LIMITS_SCHEMA, "another limits schema")
    for kind in ("base", "adapter"):
        for name, entry in limits[kind].items():
            expected, _ = limits_from_errors([{name: entry["largest"]}])
            limit = entry["limit"]
            same = (limit is None) == (not expected) and (
                limit is None or tuple(limit) == expected[name]
            )
            _require(same, f"{kind} {name}: {limit} is not twice the largest error")
    joined = join_limits(limits)
    wrong = sorted(k for k in joined.keys() | limits.keys() if joined.get(k) != limits.get(k))
    for kind in ("base", "adapter"):
        wrong += [f"{kind} {k}" for k, v in joined[kind].items() if v != limits[kind][k]]
    _require(not wrong, f"the kernel errors give other limits: {wrong}")
    return limits


def check_limits(limits: Mapping[str, Any], cases: Sequence[NativeInputs]) -> None:
    """Refuse limits that the metrics of the recorded cases do not give."""
    expected = json.loads(_json(build_limits(cases)))
    wrong = sorted(k for k in expected.keys() | limits.keys() if expected.get(k) != limits.get(k))
    _require(not wrong, f"the recorded metrics give other limits: {wrong}")


@dataclass(frozen=True)
class Comparison:
    """``fail`` if one tensor fails, else ``no limit`` if one has none, else ``pass``."""

    grades: Mapping[str, Grade]

    @property
    def verdict(self) -> str:
        found = {grade.verdict for grade in self.grades.values()}
        return next(x for x in ("fail", "no limit", "pass") if x in found)


def compare_velocity(
    actual: NativeResult, native: NativeResult, fp32: NativeResult, limits: Mapping[str, Any]
) -> Comparison:
    """Compare the velocity of one step and one CFG branch with Diffusers.

    ``native`` and ``fp32`` are the results of ``diffusers_bf16`` and ``diffusers_fp32``. The rule
    is that of :func:`rl_engine.validation.common.native_limits.grade`. A ``ValueError`` means that
    the results may not be compared: other inputs or weights, a missing digest, inputs that a
    pipeline made, a run that is used twice, an unknown kernel, a reference of another program or
    with TF32, or limits of another card. The result must come from BF16 weights and BF16
    attention, because the limits belong to BF16.

    Limits with ``cards`` accept each of these cards and each of ``NATIVE_KERNELS`` for ``native``.
    All three results must come from the same card, and a tensor without data of that card is
    refused. Of the references, only what ``cards`` states of a card is checked.

    Not checked for ``actual``: driver, CUDA and package versions, ``flags`` such as TF32, which
    attention backend it used, and whether it ran in the process of a reference. Its ``run`` is
    what the caller declares. Read these fields before a difference is blamed on the code.

    On ``vace-noref`` the two halves of the condition content, to keep and to change, are
    equal, so a pass there does not show that they are in the right order.
    """
    return _compare("velocity", actual, native, fp32, limits)


def compare_hints(
    actual: NativeResult, native: NativeResult, fp32: NativeResult, limits: Mapping[str, Any]
) -> Comparison:
    """Compare all hints of one step by :func:`compare_velocity`'s rules."""
    return _compare("hints", actual, native, fp32, limits)


def compare_gradients(
    actual: NativeResult, native: NativeResult, fp32: NativeResult, limits: Mapping[str, Any]
) -> Comparison:
    """Compare outputs and gradients of one block by :func:`compare_velocity`'s rules.

    The kernel of the backward must be known too.
    """
    return _compare("gradients", actual, native, fp32, limits)


def _compare(
    kind: str,
    actual: NativeResult,
    native: NativeResult,
    fp32: NativeResult,
    limits: Mapping[str, Any],
) -> Comparison:
    results = {"actual": actual, "native": native, "fp32": fp32}
    for name, result in results.items():
        _check_record(name, result.run)
    names = {"block", "adapter"} if kind == "gradients" else _CALL_INPUTS
    missing = sorted(names - native.inputs.keys())
    _require(not missing, f"native has no digest of {missing}")
    adapter = native.inputs.get("adapter", "none")
    base = "none" if adapter == "none" else limits["adapter_sha256"]
    conditions = {case["condition_sha256"] for case in limits["cases"].values()}
    cards, gpu = limits.get("cards", {}), native.run["identity"].get("gpu")
    identity = cards.get(gpu, limits["identity"])
    for name, result in results.items():
        _require(result.kind == kind, f"{name} has {result.kind}, not {kind}")
        other = sorted(
            key
            for key in result.inputs.keys() | native.inputs.keys()
            if result.inputs.get(key) != native.inputs.get(key)
        )
        _require(not other, f"{name} has other inputs: {other}")
        run = result.run
        _check_kernels(name, run["kernels"], backward=kind == "gradients")
        if name != "actual":
            _check_tf32(name, run)
        weights = torch.float32 if name == "fp32" else torch.bfloat16
        for key, expected in (
            ("program", run["program"] if name == "actual" else PROGRAMS["diffusers"]),
            ("source", "direct"),
            ("condition_sha256", native.run["condition_sha256"]),
            ("weights_sha256", limits["weights_sha256"]),
            ("adapter_sha256", adapter),
            ("weight_dtype", str(weights)),
            ("weight_values", "bf16"),
            ("autocast", "none"),
        ):
            found = run[key]
            _require(found == expected, f"{name}: {key} is {found!r}, expected {expected!r}")
        for direction, kernel in run["kernels"].items():
            if kernel is not None:
                same = kernel["query_dtype"] == _QUERY[weights]
                _require(same, f"{name}: the {direction} query is {kernel['query_dtype']}")
                if name != "actual":
                    place = f"{'fp32' if name == 'fp32' else 'bf16'}/{direction}"
                    joined = cards and name == "native"
                    same = kernel["backend"] in (
                        NATIVE_KERNELS if joined else (limits["kernels"][place],)
                    )
                    _require(same, f"{name}: the limits belong to another {direction} kernel")
        for key in ("gpu", "sm") if name == "actual" else identity:
            found, expected = run["identity"].get(key), identity[key]
            if key == "versions" and gpu != limits["identity"]["gpu"]:
                # A wheel can name its CUDA build, as in 2.14.0+cu130; ``cuda`` is compared alone.
                found = {k: str((found or {}).get(k)).split("+")[0] for k in expected}
            _require(found == expected, f"{name}: the limits belong to another {key}")
        for key, value in result.tensors.items():
            allowed = (torch.bfloat16, torch.float32) if name == "actual" else (weights,)
            _require(value.dtype in allowed, f"{name}: {key} is {value.dtype}")
        same = result.tensors.keys() == native.tensors.keys()
        _require(same and bool(result.tensors), f"{name} has other tensors")
    backends = {kernel["backend"] for kernel in native.run["kernels"].values() if kernel}
    _require(len(backends) == 1, "native: forward and backward have different kernels")
    _require(adapter == base, "the limits belong to another adapter")
    condition = native.run["condition_sha256"]
    _require(condition in conditions, "the limits do not cover this condition")
    if kind != "gradients":
        same = native.inputs.get("condition_latents") == condition
        _require(same, "the run records name another condition than the inputs")
    ids = {result.run["run_id"] for result in results.values()}
    _require(len(ids) == 3, "the same run is used twice")
    entries = limits["base" if adapter == "none" else "adapter"]
    missing = sorted(native.tensors.keys() - entries.keys())
    _require(not missing, f"the limits do not have {missing}")
    if cards:
        missing = sorted(k for k in native.tensors if gpu in entries[k]["maximum"]["no_data"])
        _require(not missing, f"the limits have no data of {gpu} for {missing}")
    return Comparison(
        {
            name: grade(actual.tensors[name], value, fp32.tensors[name], entries[name]["limit"])
            for name, value in native.tensors.items()
        }
    )
