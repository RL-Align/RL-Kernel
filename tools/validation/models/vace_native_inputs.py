# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Record the inputs and references of Wan VACE from unmodified programs (RFC #1353, row 03(b)).

Each command is one process. With the recipe's packages: ``encode``, ``record``, ``recipe``. With
those of the engine: ``capture``, ``diffusers`` and ``omni``. Order: ``encode``, ``record``,
``capture``, then ``diffusers`` and ``recipe`` as often as needed; only one run of each has
``--store``. ``omni`` needs the stored results of ``diffusers``. ``finish`` needs no GPU.
``rl_engine/validation/models/vace_native_inputs.py`` defines the files.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import math
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime, timezone
from itertools import pairwise, permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.models.wan.checkpoint_identity import verify_snapshot
from rl_engine.models.wan.condition_record import VaceTrajectory, sample_digest, tensor_digest
from rl_engine.models.wan.fixtures import IDENTITY_GRPO, reference_images, require_fixture
from rl_engine.validation.common.native_limits import measure_errors, pair_errors
from rl_engine.validation.models import vace_native_inputs as contract
from rl_engine.validation.models.native_reference import environment
from tools.validation.models import vace_native_common as common

CHECKPOINT = "wan2.1-vace-1.3b"
FIXTURES = ("vace-recipe", "vace-noref", "vace-long")
VAE_WEIGHTS = "vae/diffusion_pytorch_model.safetensors"
PACKAGES = ("torch", "diffusers", "transformers", "accelerate", "peft")
# Self and cross attention of 30 main and 15 control blocks.
CALLS = 2 * (30 + 15)
SAMPLER = "flow_grpo/diffusers_patch/wan_vace_pipeline_with_logprob.py"
TRAINER = "train_wan2_1_vace.py"
ADAPTER_SEED, ADAPTER_B_STD = 1353, 0.01
PROCESS_ID, STARTED_AT = uuid4().hex, datetime.now(timezone.utc).isoformat()


def check_start(out: Path) -> None:
    """Refuse an existing output, and variables that change a kernel, a precision or the timing."""
    common.check_environment()
    if "CUDA_LAUNCH_BLOCKING" in os.environ:
        raise ValueError("unset CUDA_LAUNCH_BLOCKING first")
    if out.exists():
        raise ValueError(f"{out} exists")


def check_condition_content(condition: Tensor, images: Sequence[Tensor]) -> None:
    """Refuse reference images in another order, and a source video.

    ``images`` are the latents ``[1, 16, 1, H, W]`` of the images in the order of the fixture, each
    encoded alone. The pipeline puts each before the ones already there. Without a source video the
    kept and the changed content are both the encoding of zeros.
    """
    kept, changed = condition[:, :16], condition[:, 16:32]
    frames = int((~condition[0, 32:].flatten(2).any(-1).any(0)).sum())
    if frames != len(images):
        raise ValueError(f"{len(images)} reference images, but {frames} latent frames without mask")
    for i, image in enumerate(reversed(images)):
        if not torch.equal(kept[:, :, i : i + 1], image.to(kept)):
            raise ValueError(f"latent frame {i} is not reference image {len(images) - 1 - i}")
    if not torch.equal(kept[:, :, frames:], changed[:, :, frames:]):
        raise ValueError("the condition holds a source video")


def check_table(scheduler: Any, fixture: Mapping[str, Any]) -> None:
    """Refuse a scheduler whose whole table is not that of the fixture, bit for bit."""
    sampler = fixture["sampler"]
    for name, dtype in (("sigmas", torch.float32), ("timesteps", torch.int64)):
        value, expected = getattr(scheduler, name).cpu(), torch.tensor(sampler[name], dtype=dtype)
        if value.dtype != dtype or not torch.equal(value, expected):
            raise ValueError(f"the table of {name} is not that of {fixture['fixture_id']}")


def check_repeat(earlier: Mapping[str, Any], later: Mapping[str, Any], fixture_id: str) -> None:
    """Refuse encoded inputs that another process did not repeat bit for bit."""
    if earlier["run_id"] == later["run_id"]:
        raise ValueError("the earlier digests come from the same process")
    changed = {k for k, v in later[fixture_id].items() if earlier[fixture_id].get(k) != v}
    if changed:
        raise ValueError(f"{fixture_id}: another process gave other bits: {sorted(changed)}")


def replay_steps(
    sde_step: Callable, scheduler: Any, rollout: Any, cfg_scale: float
) -> tuple[list[Tensor], list[Tensor]]:
    """Return the velocity after CFG and the mean of each step, computed again from the record.

    Refused: a step whose latent or log-probability does not follow bit for bit from the recorded
    velocities of both branches, noise and latents.
    """
    velocities, means = [], []
    for i in range(len(rollout.log_probs)):
        negative, positive = (rollout.velocity[k][i] for k in ("negative", "positive"))
        velocity = negative + cfg_scale * (positive - negative)
        _, log_prob, mean, std = sde_step(
            scheduler,
            velocity,
            scheduler.timesteps[i : i + 1],
            rollout.latents[i],
            prev_sample=rollout.latents[i + 1],
        )
        if not torch.equal(mean + std * rollout.noise[i], rollout.latents[i + 1]):
            raise RuntimeError(f"step {i}: the next latent does not follow from the record")
        if not torch.equal(log_prob, rollout.log_probs[i]):
            raise RuntimeError(f"step {i}: the log-probability does not follow from the record")
        velocities.append(velocity)
        means.append(mean)
    return velocities, means


class Observer:
    """Read the CFG pairs of a sampler from hooks: branch, timestep, velocity and hints.

    The branch of a call is the prompt that it received. The hints are those of the output
    projection, before the scale; the tensors of one step are kept for the positive branch.
    """

    def __init__(
        self,
        transformer: torch.nn.Module,
        text: Mapping[str, Tensor],
        *,
        hint_step: int,
        steps: int | None = None,
    ):
        self.text, self.hint_step, self.steps = text, hint_step, steps
        self.calls: list[tuple[str, int]] = []
        self.velocity: dict[str, list[Tensor]] = {name: [] for name in text}
        self.digests: dict[str, list[list[Tensor]]] = {name: [] for name in text}
        self.hints: list[Tensor] = []
        self.hooks = [
            transformer.register_forward_pre_hook(self._before, with_kwargs=True),
            transformer.register_forward_hook(self._after),
            *(block.register_forward_hook(self._hint) for block in transformer.vace_blocks),
        ]

    def __enter__(self) -> Observer:
        return self

    def __exit__(self, *_: object) -> None:
        for hook in self.hooks:
            hook.remove()

    @property
    def timesteps(self) -> list[int]:
        return [timestep for _, timestep in self.calls[::2]]

    @property
    def branches(self) -> tuple[str, ...]:
        return tuple(branch for branch, _ in self.calls[:2])

    @property
    def step(self) -> int:
        return (len(self.calls) - 1) // 2

    def hint_digests(self, order: Sequence[str]) -> Tensor:
        """UINT8 ``[steps, branches, hints, 32]`` with the branches in the given order."""
        return torch.stack(
            [torch.stack([torch.cat(step) for step in self.digests[name]]) for name in order], dim=1
        )

    def _before(self, _: Any, args: tuple, kwargs: dict[str, Any]) -> None:
        received = kwargs["encoder_hidden_states"]
        names = [name for name, text in self.text.items() if torch.equal(received, text)]
        if len(names) != 1:
            raise RuntimeError("the text of a call is neither prompt, or both are equal")
        call = names[0], int(kwargs["timestep"].item())
        if len(self.calls) % 2:
            branch, timestep = self.calls[-1]
            if branch == call[0] or timestep != call[1]:
                raise RuntimeError("two calls in a row are not one CFG pair")
        elif self.calls and (call[0] != self.calls[0][0] or call[1] >= self.calls[-1][1]):
            raise RuntimeError("the timesteps do not decrease, or the CFG pair changed its order")
        self.calls.append(call)
        if self._recorded:
            self.digests[call[0]].append([])

    @property
    def _recorded(self) -> bool:
        return self.steps is None or self.step < self.steps

    def _hint(self, _: Any, args: tuple, output: tuple[Tensor, Tensor]) -> None:
        if not self._recorded:
            return
        branch, hint = self.calls[-1][0], output[0].cpu()
        self.digests[branch][-1].append(tensor_digest(hint))
        if self.step == self.hint_step and branch == "positive":
            self.hints.append(hint)

    def _after(self, _: Any, args: tuple, output: tuple[Tensor, ...]) -> None:
        if self._recorded:
            self.velocity[self.calls[-1][0]].append(output[0])


def encode_images(pipeline: Any, images: Sequence[np.ndarray]) -> list[Tensor]:
    """Encode each image alone with the VAE of the pipeline, without the pipeline's own code."""
    vae, latents = pipeline.vae, []
    mean, std = (
        torch.tensor(values, device=vae.device).view(1, -1, 1, 1, 1)
        for values in (vae.config.latents_mean, vae.config.latents_std)
    )
    for image in images:
        pixels = torch.from_numpy(image.astype(np.float32) / 255).permute(2, 0, 1)
        pixels = (2 * pixels - 1)[None, :, None].to(vae.device)
        latents.append((vae.encode(pixels).latent_dist.mode() - mean) * (1.0 / std))
    return latents


def sample_recipe(recipe: Any, fixture: Mapping[str, Any], text: Mapping[str, Tensor], steps: int):
    """Run the recipe's sampler. The noise comes from the global generator of the card."""
    from PIL import Image

    pixels, sampler = fixture["pixels"], fixture["sampler"]
    images = [Image.fromarray(image) for image in reference_images(fixture)]
    torch.manual_seed(fixture["seeds"]["rollout"])
    _, latents, log_probs, _, condition = recipe.sample(
        recipe.pipeline,
        prompt_embeds=text["positive"],
        negative_prompt_embeds=text["negative"],
        reference_images=[images] if images else None,
        num_inference_steps=steps,
        guidance_scale=sampler["cfg_scale"],
        conditioning_scale=sampler["conditioning_scale"],
        output_type="latent",
        return_dict=False,
        num_frames=pixels["frames"],
        height=pixels["height"],
        width=pixels["width"],
        latents=initial_latents(fixture).cuda(),
    )
    return latents, log_probs, condition


def initial_latents(fixture: Mapping[str, Any]) -> Tensor:
    shape = [fixture["latent"][k] for k in ("channels", "frames", "height", "width")]
    return torch.randn(
        (1, *shape), generator=torch.Generator().manual_seed(fixture["seeds"]["data"])
    )


def encode_text(recipe: Any, fixture: Mapping[str, Any]) -> dict[str, Tensor]:
    names = {"positive": "prompt", "negative": "negative_prompt"}
    return {branch: recipe.encode_prompt(fixture[name]).float() for branch, name in names.items()}


def input_digests(condition: Tensor, text: Mapping[str, Tensor]) -> dict[str, str]:
    """Digests of what the encoders return, in their own precision."""
    values = {"condition": condition, **text}
    return {name: contract.tensor_sha256(value) for name, value in values.items()}


def set_tf32(allowed: bool) -> None:
    """TF32 for matmul and for cuDNN; torch has one switch for each."""
    torch.backends.cuda.matmul.allow_tf32 = allowed
    torch.backends.cudnn.allow_tf32 = allowed


def read_flags() -> dict[str, Any]:
    """The settings that can change bits, as torch reports them now."""
    return {
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cuda_launch_blocking": os.environ.get("CUDA_LAUNCH_BLOCKING"),
    }


def run_record(arm: str, condition: str, **fields: Any) -> dict[str, Any]:
    """The record of one run as ``check_run`` wants it, with what only the caller knows.

    ``autocast`` must be what ``checked_autocast`` read.
    """
    found, kernels = fields["identity"], fields["kernels"]
    # ``capture`` has kernels by step, all with the same backend.
    kernel = next(iter(kernels.values()))["backward"] if arm == "capture" else kernels["forward"]
    versions = "-".join(f"{name}{found['versions'][name]}" for name in ("torch", "diffusers"))
    card = found["gpu"].lower().replace(" ", "-")
    direct = arm.startswith("diffusers") or arm == "capture"
    program = arm if arm == "omni" else "diffusers" if direct else "recipe"
    return {
        "run_id": uuid4().hex,
        "process_id": PROCESS_ID,
        "started_at": STARTED_AT,
        "source": "pipeline" if arm == "record" else "direct",
        "profile_id": f"cuda-sm{'%d%d' % tuple(found['sm'])}-{card}-{versions}-{kernel['backend']}",
        "program": contract.PROGRAMS[program],
        "autocast": fields["autocast"],
        "condition_sha256": condition,
        "flags": read_flags(),
        "memory": {"peak_reserved_bytes": torch.cuda.max_memory_reserved()},
        **fields,
    }


@contextmanager
def profiled_call(module: torch.nn.Module) -> Iterator[list[Any]]:
    """Profile the first call of ``module``, and append the events of that call to the list."""
    events: list[Any] = []
    profiler = torch.profiler.profile(record_shapes=True)

    def before(*_: Any) -> None:
        if profiler.profiler is None:
            profiler.start()

    def after(*_: Any) -> None:
        if not events:
            profiler.stop()
            events.extend(profiler.events())

    hooks = module.register_forward_pre_hook(before), module.register_forward_hook(after)
    try:
        yield events
    finally:
        for hook in hooks:
            hook.remove()


def check_backward(events: Iterable[Any], calls: int, backend: str, dtype: str) -> dict[str, Any]:
    """Return the kernel and the query dtype of the attention calls in the trace of a backward.

    Refused: another number of calls, or one call with another backend or query dtype.
    """
    used: dict[tuple[str, str], int] = {}
    for event in events:
        if event.name.startswith("aten::_scaled_dot_product_") and event.name.endswith("_backward"):
            key = event.name, event.input_dtypes[1]
            used[key] = used.get(key, 0) + 1
    if used != {(f"aten::_scaled_dot_product_{backend}_attention_backward", dtype): calls}:
        raise RuntimeError(f"expected {calls} {backend} backward calls in {dtype}, got {used}")
    return {"backend": backend, "query_dtype": dtype, "calls": calls}


def check_fp32_attention(device: str = "cuda", tokens: int = 1536) -> float:
    """Largest relative L2 error of FP32 attention and its gradients against FP64; at most 1e-5.

    Turns TF32 off, as in the limit arms.
    """
    set_tf32(False)
    generator = torch.Generator().manual_seed(0)
    *inputs, gradient = torch.randn(4, 1, 12, tokens, 128, generator=generator)

    def exact(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        return (query @ key.mT / math.sqrt(query.shape[-1])).softmax(-1) @ value

    def run(attention: Callable, dtype: torch.dtype) -> tuple[Tensor, ...]:
        values = [x.to(device, dtype).requires_grad_() for x in inputs]
        with torch.enable_grad():
            output = attention(*values)
            return output, *torch.autograd.grad(output, values, gradient.to(device, dtype))

    found = run(torch.nn.functional.scaled_dot_product_attention, torch.float32)
    pairs = zip(found, run(exact, torch.float64), strict=True)
    error = max(measure_errors(*pair)[0] for pair in pairs)
    if not error <= 1e-5:
        raise RuntimeError(f"FP32 attention differs from FP64 by {error:.2e}")
    return error


def take_function(path: Path, name: str, names: Mapping[str, Any]) -> Callable:
    """Compile one function of a checked file without running its imports."""
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(nodes) != 1:
        raise ValueError(f"{path} has {len(nodes)} functions {name}")
    # The annotations need the imports, so they stay text.
    flags = annotations.compiler_flag
    namespace = dict(names)
    exec(compile(ast.Module(nodes, []), str(path), "exec", flags), namespace)
    return namespace[name]


def make_adapter(layout: contract.CaseLayout) -> dict[str, Tensor]:
    """The fixed adapter: BF16 values, both factors nonzero in all modules of both chains."""
    generator = torch.Generator().manual_seed(ADAPTER_SEED)
    std = {"A": 1 / IDENTITY_GRPO["lora"]["r"], "B": ADAPTER_B_STD}
    return {
        name: (torch.randn(shape, generator=generator) * std[name.split(".")[-2][-1]]).bfloat16()
        for name, shape in layout.adapter_tensors().items()
    }


def write_adapter_config(folder: Path) -> None:
    from peft import LoraConfig

    rank, modules = IDENTITY_GRPO["lora"]["r"], ["to_q", "to_k", "to_v", "to_out.0"]
    LoraConfig(r=rank, lora_alpha=rank, target_modules=modules).save_pretrained(str(folder))
    path = folder / "adapter_config.json"
    config = json.loads(path.read_text())
    path.write_text(json.dumps(config | {"target_modules": modules}, indent=2) + "\n")


def attach_adapter(transformer: torch.nn.Module, folder: Path) -> Any:
    """Add the adapter in the dtype of the weights, and refuse factors that are not its values."""
    from peft import PeftModel

    dtype = next(transformer.parameters()).dtype
    model = PeftModel.from_pretrained(transformer, str(folder), autocast_adapter_dtype=False)
    stored = load_file(folder / "adapter_model.safetensors")
    found = {
        name.replace(".default.", "."): value
        for name, value in model.named_parameters()
        if ".lora_" in name
    }
    if found.keys() != stored.keys():
        raise ValueError(f"the adapter differs in {len(found.keys() ^ stored.keys())} factors")
    for name, value in found.items():
        if value.dtype != dtype or not torch.equal(value.cpu(), stored[name].to(dtype)):
            raise ValueError(f"the adapter was not loaded exactly: {name}")
    return model


def cast_parameters(model: torch.nn.Module, dtype: torch.dtype) -> torch.nn.Module:
    """Cast all parameters. The buffers, which are the rotary tables, keep their precision."""
    for value in model.parameters():
        value.data = value.data.to(dtype)
    return model


def arm_inputs(
    trajectory: Any, arm: str, step: int, branch: str, device: str = "cuda"
) -> dict[str, Any]:
    """The arguments of one transformer call with the recorded tensors.

    The two arms for the limits get the same values: the latents are rounded to BF16 for both.
    """
    limits = arm in contract.LIMIT_ARMS
    dtype = contract.arm_dtype(arm) or torch.float32
    latents = trajectory.all_latents[:, step]
    text = {"positive": "prompt_embeds", "negative": "negative_prompt_embeds"}[branch]
    return {
        "hidden_states": (latents.bfloat16() if limits else latents).to(device, dtype),
        "timestep": trajectory.all_timesteps[:, step].to(device),
        "encoder_hidden_states": getattr(trajectory, text).to(device, dtype),
        "control_hidden_states": trajectory.condition_latents.to(device, dtype),
        "control_hidden_states_scale": trajectory.hint_scales.to(device, dtype),
        "return_dict": False,
    }


@contextmanager
def observed_hints(
    transformer: Any, replacements: Mapping[int, Tensor] | None = None
) -> Iterator[list[Tensor]]:
    """Collect the hints of one call before the scale, and give the main chain others if asked."""
    hints: list[Tensor] = []

    def hook(_: Any, args: tuple, output: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        hints.append(output[0])
        return (replacements or {}).get(len(hints) - 1, output[0]), output[1]

    hooks = [block.register_forward_hook(hook) for block in transformer.vace_blocks]
    try:
        yield hints
    finally:
        for handle in hooks:
            handle.remove()


@contextmanager
def checked_adapter(model: torch.nn.Module, on: bool) -> Iterator[None]:
    """Refuse calls of ``model`` in which an adapter layer did not use its factors, or did if off.

    Counts the calls that arrive at the factors. A block without any call of a layer is refused.
    """
    from peft.tuners.lora import LoraLayer

    calls: Counter = Counter()

    def count(key: Any) -> Callable:
        return lambda *_: calls.update([key])

    layers = {name: x for name, x in model.named_modules() if isinstance(x, LoraLayer)}
    hooks = [x.register_forward_hook(count(name)) for name, x in layers.items()]
    for name, layer in layers.items():
        hooks += [x.register_forward_hook(count((name, "B"))) for x in layer.lora_B.values()]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
    wrong = [name for name in layers if calls[name, "B"] != (calls[name] if on else 0)]
    if wrong or not any(calls[name] for name in layers):
        state = "on" if on else "off"
        raise RuntimeError(f"the adapter was not {state} in {len(wrong)} of {len(layers)} layers")


@contextmanager
def checked_autocast(model: torch.nn.Module, expected: str) -> Iterator[list[str]]:
    """Refuse calls of ``model`` with a layer under another autocast state than ``expected``.

    A state is ``none`` or the dtype. The list gets each state once. The layers read it, because a
    model can enter autocast in its own forward.
    """
    device = next((x.device.type for x in model.parameters()), "cuda")
    found: list[str] = []

    def read(*_: Any) -> None:
        dtype = str(torch.get_autocast_dtype(device)).removeprefix("torch.")
        state = dtype if torch.is_autocast_enabled(device) else "none"
        if state not in found:
            found.append(state)

    layers = [x for x in model.modules() if not any(x.children())]
    hooks = [x.register_forward_pre_hook(read) for x in layers]
    try:
        yield found
    finally:
        for hook in hooks:
            hook.remove()
    if set(found) - {expected}:
        raise RuntimeError(f"autocast was {found} in the layers, expected {expected}")


KERNELS = {torch.bfloat16: ("flash", "c10::BFloat16"), torch.float32: ("efficient", "float")}
BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
}


class Arm:
    """One program and precision, called directly with the recorded tensors.

    ``kernel`` makes torch use one attention kernel, only for ``diffusers_bf16``. Otherwise torch
    chooses, and it must choose that of ``KERNELS``.
    """

    def __init__(
        self,
        name: str,
        transformer: Any,
        adapter: Any,
        device: str = "cuda",
        *,
        kernel: str | None = None,
    ):
        native = name.removesuffix("_adapter") == "diffusers_bf16"
        if kernel and not (native and kernel in BACKENDS):
            raise ValueError(f"{name} cannot run with the kernel {kernel}")
        self.kernel = kernel
        self.name, self.transformer, self.adapter = name, transformer, adapter
        self.device, self.adapted = device, name.endswith("_adapter")
        self.flags: dict[str, Any] = {}
        self.autocast: list[str] = []

    def check_adapter(self) -> Any:
        return checked_adapter(self.transformer, self.adapted)

    @contextmanager
    def settings(self) -> Iterator[None]:
        """Adapter on or off. TF32 and autocast as in the recipe, but not in the limit arms.

        ``flags`` keeps what torch reported at the end, ``autocast`` what the layers read.
        """
        limits = self.name in contract.LIMIT_ARMS
        set_tf32(not limits)
        autocast = self.name.startswith("diffusers_autocast")  # The recipe's model has its own.
        with (
            nullcontext() if self.adapted else self.adapter.disable_adapter(),
            torch.autocast(self.device, torch.bfloat16) if autocast else nullcontext(),
            sdpa_kernel(BACKENDS[self.kernel]) if self.kernel else nullcontext(),
            self.check_adapter(),
            checked_autocast(self.transformer, "none" if limits else "bfloat16") as self.autocast,
        ):
            yield
            self.flags = read_flags()

    def __call__(
        self,
        trajectory: Any,
        step: int,
        branch: str,
        replacements: Mapping[int, Tensor] | None = None,
        **changes: Any,
    ) -> tuple[Tensor, list[Tensor]]:
        """Velocity, and hints before the scale."""
        inputs = arm_inputs(trajectory, self.name, step, branch, self.device) | changes
        with self.settings(), observed_hints(self.transformer, replacements) as hints:
            velocity = self.transformer(**inputs)[0]
        return velocity if self.name in contract.LIMIT_ARMS else velocity.float(), hints

    def forward_kernel(self, trajectory: Any) -> dict[str, Any]:
        with profiled_call(self.transformer) as events:
            self(trajectory, 0, "positive")
        backend, dtype = KERNELS[contract.arm_dtype(self.name) or torch.bfloat16]
        return common.check_attention(events, CALLS, backend=self.kernel or backend, dtype=dtype)


def _outputs(block: str, output: Any) -> dict[str, Tensor]:
    """The outputs of a block by name; those of a main block have no hint yet."""
    control = block.startswith("vace_")
    names = ("hint", "control_hidden_states") if control else ("hidden_states",)
    values = output if control else (output,)
    return {f"{block}.output.{k}": v for k, v in zip(names, values, strict=True)}


def capture_blocks(
    transformer: Any, blocks: Sequence[str], loss: Callable[[], Tensor]
) -> tuple[dict[str, Tensor], dict[str, Tensor], list[Any]]:
    """Inputs of the blocks and the gradient that reaches each output, from one backward.

    ``loss`` calls the model once with gradients. Returns these, the outputs, and the profiler
    events of the backward. The gradient of an
    output is the part from outside the block: a control block computes its hint from its other
    output, and that path belongs to the block. A control block after the first does not use the
    hidden states of the main chain, so they are left out.
    """
    captured: dict[str, Tensor] = {}
    outputs: dict[str, Tensor] = {}

    def keep(name: str) -> Callable:
        def hook(module: Any, args: tuple, kwargs: dict[str, Any], output: Any) -> Any:
            # An alias has only the gradient from outside.
            pair = isinstance(output, tuple)
            output = tuple(x.view_as(x) for x in output) if pair else output.view_as(output)
            # A call without gradients does not count, and checkpointing runs a block again.
            if not torch.is_grad_enabled() or f"{name}.input.temb" in captured:
                return output
            arguments = inspect.signature(module.forward).bind(*args, **kwargs).arguments
            if name.startswith("vace_"):
                if module.proj_in is not None:
                    raise ValueError(f"{name} uses the hidden states of the main chain")
                del arguments["hidden_states"]
            for i, table in enumerate(arguments.pop("rotary_emb")):
                captured[f"{name}.input.rotary_emb.{i}"] = table.detach()
            captured.update({f"{name}.input.{k}": v.detach() for k, v in arguments.items()})
            outputs.update(_outputs(name, output))
            return output

        return hook

    modules = [transformer.get_submodule(name) for name in blocks]
    weights = [value for module in modules for value in module.parameters()]
    hooks = [
        module.register_forward_hook(keep(name), with_kwargs=True)
        for name, module in zip(blocks, modules, strict=True)
    ]
    try:
        for value in weights:
            value.requires_grad_(True)
        with torch.enable_grad():
            value = loss()
            with torch.profiler.profile(record_shapes=True) as profiler:
                gradients = torch.autograd.grad(value, list(outputs.values()))
    finally:
        for value in weights:
            value.requires_grad_(False)
        for handle in hooks:
            handle.remove()
    for name, value in zip(outputs, gradients, strict=True):
        captured[name.replace(".output.", ".output_grad.")] = value
    detached = {name: value.detach() for name, value in outputs.items()}
    return captured, detached, list(profiler.events())


def captured_loss(
    transformer: Any, trajectory: Any, step: int, sde_step: Callable
) -> tuple[Tensor, dict[str, Any]]:
    """The recipe's loss on the BF16 model, with gradients through the positive branch only.

    Returns also the attention kernel of each branch.
    """
    velocity, kernels = {}, {}
    device = str(next(transformer.parameters()).device)
    for branch in contract.BRANCHES:
        inputs = arm_inputs(trajectory, "diffusers_bf16", step, branch, device)
        with torch.set_grad_enabled(branch == "positive"), profiled_call(transformer) as events:
            velocity[branch] = transformer(**inputs)[0]
        kernels[branch] = common.check_attention(events, CALLS)
    return -recipe_log_prob(sde_step, trajectory, step, velocity).mean(), kernels


def replay_blocks(
    transformer: Any,
    blocks: Sequence[str],
    captured: Mapping[str, Tensor],
    dtype: torch.dtype,
    *,
    adapter: bool,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Run each block alone on captured inputs: outputs, and gradients of inputs and weights.

    With the adapter only its factors count as weights. The rotary tables keep their precision.
    Returns also the tensors that the blocks got, by their captured names.
    """
    result: dict[str, Tensor] = {}
    used: dict[str, Tensor] = {}
    for block in blocks:
        module, prefix = transformer.get_submodule(block), f"{block}.input."
        inputs = {k.removeprefix(prefix): v for k, v in captured.items() if k.startswith(prefix)}
        rotary = tuple(inputs.pop(f"rotary_emb.{i}") for i in (0, 1))
        inputs = {k: v.to(dtype).detach().requires_grad_() for k, v in inputs.items()}
        weights = {
            name.replace(".base_layer.", ".").replace(".default.", "."): value
            for name, value in module.named_parameters()
            if (".lora_" in name) == adapter
        }
        unused = {"hidden_states": None} if block.startswith("vace_") else {}
        try:
            for value in weights.values():
                value.requires_grad_(True)
            with torch.enable_grad():
                outputs = _outputs(block, module(**inputs, **unused, rotary_emb=rotary))
                names = {k: k.replace(".output.", ".output_grad.") for k in outputs}
                reaching = {name: captured[name].to(outputs[k].dtype) for k, name in names.items()}
                gradients = torch.autograd.grad(
                    list(outputs.values()),
                    [*inputs.values(), *weights.values()],
                    list(reaching.values()),
                )
        finally:
            for value in weights.values():
                value.requires_grad_(False)
        gradient_names = [f"{block}.input_grad.{name}" for name in inputs]
        gradient_names += [f"{block}.weight_grad.{name}" for name in weights]
        result |= {name: value.detach() for name, value in outputs.items()}
        result |= dict(zip(gradient_names, gradients, strict=True))
        used |= {f"{prefix}{name}": value.detach() for name, value in inputs.items()} | reaching
        used |= {f"{prefix}rotary_emb.{i}": table for i, table in enumerate(rotary)}
    return result, used


def check_digests(expected: Mapping[str, str], result: Mapping[str, Tensor]) -> None:
    """Refuse a block alone that does not give the captured outputs bit for bit."""
    other = [k for k, v in expected.items() if contract.tensor_sha256(result[k].cpu()) != v]
    if other or not expected:
        raise RuntimeError(f"the block alone does not give the captured outputs: {other}")


def recorded_table(trajectory: Any) -> SimpleNamespace:
    """The part of a scheduler that the recipe's SDE step reads, with the recorded table."""
    timesteps = trajectory.all_timesteps[0].tolist()
    return SimpleNamespace(
        sigmas=trajectory.sigma_table.clone(),
        index_for_timestep=lambda timestep: timesteps.index(int(timestep)),
    )


def recipe_log_prob(
    sde_step: Callable, trajectory: Any, step: int, velocity: Mapping[str, Tensor]
) -> Tensor:
    """The recipe's log-probability of the recorded next latent for the velocities of a CFG pair."""
    negative, positive = (velocity[name].float() for name in contract.BRANCHES)
    return sde_step(
        recorded_table(trajectory),
        negative + trajectory.cfg_scale * (positive - negative),
        trajectory.all_timesteps[:, step],
        trajectory.all_latents[:, step].to(positive.device),
        prev_sample=trajectory.all_latents[:, step + 1].to(positive.device),
    )[1]


def encode(args: argparse.Namespace) -> None:
    """Digests of condition and text features, for the ``record`` of another process."""
    recipe = common.load_recipe(args.recipe, args.model)
    result: dict[str, Any] = {"run_id": PROCESS_ID}
    for name in FIXTURES:
        fixture = require_fixture(name, CHECKPOINT)
        text = encode_text(recipe, fixture)
        condition = sample_recipe(recipe, fixture, text, 2)[2]
        result[name] = input_digests(condition, text)
        print(name, result[name], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


def record(args: argparse.Namespace) -> None:
    """Write the trajectory and the adapter of each fixture, made by the recipe with the adapter."""
    checkpoint = verify_snapshot(args.model, CHECKPOINT)
    earlier = json.loads(args.encoded.read_text())
    recipe = common.load_recipe(args.recipe, args.model)
    pipeline = recipe.pipeline
    shared = {
        "sources": recipe.sources,
        "identity": environment(packages=PACKAGES, sources=()),
        **contract.weights_record(_cpu(pipeline.transformer.named_parameters())),
    }
    adapter = make_adapter(contract.CaseLayout(args.fixtures[0]))
    with TemporaryDirectory() as folder:
        save_file(adapter, Path(folder) / "adapter_model.safetensors")
        write_adapter_config(Path(folder))
        attach_adapter(pipeline.transformer, Path(folder))
    for name in args.fixtures:
        started, layout = perf_counter(), contract.CaseLayout(name)
        fixture = layout.fixture
        torch.cuda.reset_peak_memory_stats()
        text = encode_text(recipe, fixture)
        steps, number = len(layout.steps), fixture["sampler"]["num_inference_steps"]
        with (
            profiled_call(pipeline.transformer) as events,
            Observer(pipeline.transformer, text, hint_step=-1, steps=steps) as seen,
            checked_adapter(pipeline.transformer, True),
            checked_autocast(pipeline.transformer, "bfloat16") as autocast,
        ):
            latents, log_probs, condition = sample_recipe(recipe, fixture, text, number)
        rollout = SimpleNamespace(
            latents=latents[: steps + 1], log_probs=log_probs[:steps], velocity=seen.velocity
        )
        # Nothing else draws from this generator; ``replay_steps`` proves it.
        torch.manual_seed(fixture["seeds"]["rollout"])
        rollout.noise = [torch.randn_like(latents[0]) for _ in range(steps)]

        check_table(pipeline.scheduler, fixture)
        if seen.timesteps != fixture["sampler"]["timesteps"]:
            raise RuntimeError("the transformer received other timesteps")
        images = reference_images(fixture)
        check_condition_content(condition, encode_images(pipeline, images))
        encoded = {"run_id": PROCESS_ID, name: input_digests(condition, text)}
        check_repeat(earlier, encoded, name)
        cfg_scale = fixture["sampler"]["cfg_scale"]
        velocities, means = replay_steps(recipe.sde_step, pipeline.scheduler, rollout, cfg_scale)

        condition = condition.bfloat16().cpu()
        run = run_record(
            "record",
            contract.condition_sha256(condition),
            kernels={"forward": common.check_attention(events, CALLS), "backward": None},
            adapter_sha256=contract.adapter_sha256(adapter),
            autocast=autocast[0],
            **shared,
        )
        prompts = {k: v.cpu() for k, v in text.items()}
        timesteps = pipeline.scheduler.timesteps[None, :steps].cpu()
        sigmas = pipeline.scheduler.sigmas.cpu()
        digests, count = tensor_digest(condition), len(layout.hint_names)
        trajectory = VaceTrajectory(
            run_id=run["run_id"],
            profile_id=run["profile_id"],
            adapter_version=f"lora-{run['adapter_sha256']}",
            checkpoint_id=CHECKPOINT,
            cfg_branches=seen.branches,
            cfg_scale=cfg_scale,
            prompt_embeds=prompts["positive"],
            negative_prompt_embeds=prompts["negative"],
            all_latents=torch.stack(rollout.latents, dim=1).cpu(),
            all_timesteps=timesteps,
            model_timesteps=timesteps.float(),
            sigma=sigmas[None, :steps].clone(),
            sigma_next=sigmas[None, 1 : steps + 1].clone(),
            velocity=torch.stack(velocities, dim=1).cpu(),
            noise=torch.stack(rollout.noise, dim=1).cpu(),
            all_log_probs=torch.stack(rollout.log_probs, dim=1).cpu(),
            sde_start=0,
            control_blocks=tuple(layout.config["vace_layers"]),
            hint_scales=torch.full((count,), fixture["sampler"]["conditioning_scale"]),
            condition_kind="reference_images" if images else "default",
            reference_frames=len(images),
            condition_latents=condition,
            condition_digests=digests,
            sample_digests=sample_digest(
                digests, prompts["positive"], prompts["negative"], rollout.latents[0].cpu()
            ),
            encoder="AutoencoderKLWan",
            encoder_version=f"diffusers {shared['identity']['versions']['diffusers']}",
            encoder_sha256=checkpoint["files"][VAE_WEIGHTS]["sha256"],
            encoder_dtype=str(pipeline.vae.dtype).removeprefix("torch."),
            encoding_batch_size=1,
            noise_formula="identity_grpo",
            sigma_table=sigmas,
            log_prob_frames=tuple(range(fixture["latent"]["frames"])),
            hint_digests=seen.hint_digests(seen.branches)[None],
            mean_digests=torch.stack([tensor_digest(mean) for mean in means], dim=1),
        )
        case = args.out / layout.case_id
        digest = contract.write_trajectory(case, trajectory, layout)
        contract.write_tensors(case, contract.ADAPTER, adapter, digest, layout)
        write_adapter_config(case / "adapter")
        encoding = {
            "run_id": earlier["run_id"],
            **{f"{k}_sha256": _sha256(fixture[k].encode()) for k in ("prompt", "negative_prompt")},
            "reference_image_sha256": [_sha256(image.tobytes()) for image in images],
        }
        contract.check_encoding(encoding, layout)
        write_result(args.out, layout, "record", started, runs={"record": run}, encoding=encoding)


def _cpu(tensors: Iterable[tuple[str, Tensor]]) -> dict[str, Tensor]:
    return {name: value.detach().cpu() for name, value in tensors}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_result(
    folder: Path,
    layout: contract.CaseLayout,
    command: str,
    started: float,
    *,
    stored: bool = True,
    **fields: Any,
) -> None:
    """Write what a command measured on one case, next to the case and not in it."""
    result = {
        "process_id": PROCESS_ID,
        "stored": stored,
        "minutes": round((perf_counter() - started) / 60, 2),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "load_average": os.getloadavg()[0],
        **fields,
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{layout.case_id}.{command}.json"
    with path.open("x") as file:
        file.write(json.dumps(result, indent=1) + "\n")
    print(path.name, result["minutes"], "min", result["peak_reserved_bytes"], "bytes", flush=True)


def load_diffusers(model: Path, dtypes: Sequence[torch.dtype | None]) -> tuple[list[Any], dict]:
    """The transformer with the released values in FP32 (``None``), or rounded to BF16 values.

    Rounded values are held in the given dtype.
    """
    from diffusers import WanVACETransformer3DModel

    source = {"diffusers==0.43.0": common.check_source("diffusers==0.43.0")}
    released = WanVACETransformer3DModel.from_pretrained(
        str(model), subfolder="transformer", torch_dtype=torch.float32
    )
    released.eval().requires_grad_(False)
    rounded = cast_parameters(deepcopy(released), torch.bfloat16)
    models = [
        released if dtype is None else cast_parameters(deepcopy(rounded), dtype) for dtype in dtypes
    ]
    return models, source


def capture(args: argparse.Namespace) -> None:
    """Add the inputs of the replayed blocks and the gradients that reach their outputs."""
    layout = contract.CaseLayout("vace-recipe")
    case, started = args.set / layout.case_id, perf_counter()
    trajectory = contract.read_trajectory(case, layout)
    condition = contract.condition_sha256(trajectory.condition_latents)
    check_fp32_attention()
    recipe = common.check_source("identity-grpo", args.recipe)
    sde_step = take_function(
        args.recipe / SAMPLER, "sde_step_with_logprob", {"torch": torch, "math": math}
    )
    (transformer,), sources = load_diffusers(args.model, [torch.bfloat16])
    weights = contract.weights_record(dict(transformer.named_parameters()))
    transformer.cuda().enable_gradient_checkpointing()
    set_tf32(False)
    digests, kernels, block_inputs = {}, {}, {}
    # The backward runs the main blocks after the replayed one, and the control blocks after it.
    control, main = (int(name.split(".")[1]) for name in layout.blocks)
    calls = 2 * (len(transformer.blocks) - main - 1 + len(transformer.vace_blocks) - control - 1)
    for step in layout.block_steps:
        forward: dict[str, Any] = {}

        def loss(step: int = step, forward: dict[str, Any] = forward) -> Tensor:
            value, found = captured_loss(transformer, trajectory, step, sde_step)
            forward.update(found)
            return value

        with checked_autocast(transformer, "none") as autocast:
            captured, outputs, events = capture_blocks(transformer, layout.blocks, loss)
        kernels[f"step-{step:02d}"] = {
            "forward": forward,
            "backward": check_backward(events, calls, *KERNELS[torch.bfloat16]),
        }
        block_inputs[f"step-{step:02d}"] = contract.replay_digests(captured)
        contract.write_tensors(
            case, f"blocks/{step:02d}-inputs.safetensors", captured, condition, layout
        )
        digests[step] = {
            name: contract.tensor_sha256(value.cpu()) for name, value in outputs.items()
        }
    run = run_record(
        "capture",
        condition,
        kernels=kernels,
        block_inputs=block_inputs,
        autocast=autocast[0],
        adapter_sha256="none",
        identity=environment(packages=PACKAGES, sources=()),
        sources={"identity-grpo": recipe, **sources},
        **weights,
    )
    write_result(args.set, layout, "capture", started, runs={"capture": run}, outputs=digests)


class Collector:
    """Velocities and hint digests of one arm over all steps, as the format wants them."""

    def __init__(self) -> None:
        self.velocity: dict[str, list[Tensor]] = {name: [] for name in contract.BRANCHES}
        self.digests: dict[str, list[Tensor]] = {name: [] for name in contract.BRANCHES}

    def add(self, branch: str, velocity: Tensor, hints: Sequence[Tensor]) -> None:
        self.velocity[branch].append(velocity.cpu())
        self.digests[branch].append(torch.cat([tensor_digest(hint.cpu()) for hint in hints]))

    def tensors(self) -> dict[str, Tensor]:
        digests = [torch.stack(self.digests[name]) for name in contract.BRANCHES]
        velocity = {name: torch.cat(values) for name, values in self.velocity.items()}
        return {**velocity, "hint_digests": torch.stack(digests, dim=1)}


def diffusers(args: argparse.Namespace) -> None:
    """Call Diffusers 0.43.0 in BF16, FP32 and autocast on the recorded inputs, and measure."""
    attention = check_fp32_attention()
    identity = environment(packages=PACKAGES, sources=())
    precisions = {"bf16": torch.bfloat16, "fp32": torch.float32, "autocast": None}
    models, sources = load_diffusers(args.model, list(precisions.values()))
    folder = args.set / contract.CaseLayout(args.fixtures[0]).case_id / "adapter"
    adapter = contract.adapter_sha256(load_file(folder / "adapter_model.safetensors"))
    arms, weights = {}, {}
    for precision, model in zip(precisions, models, strict=True):
        name = f"diffusers_{precision}"
        weights[name] = contract.weights_record(dict(model.named_parameters()))
        peft = attach_adapter(model, folder).cuda()
        for suffix in ("", "_adapter"):
            arms[name + suffix] = Arm(name + suffix, model, peft)

    for fixture in args.fixtures:
        started, layout = perf_counter(), contract.CaseLayout(fixture)
        torch.cuda.reset_peak_memory_stats()
        case = args.set / layout.case_id
        if contract.adapter_sha256(load_file(case / contract.ADAPTER)) != adapter:
            raise ValueError(f"{case} has another adapter")
        trajectory = contract.read_trajectory(case, layout)
        condition = contract.condition_sha256(trajectory.condition_latents)
        runs: dict[str, Any] = {}
        errors: dict[str, Any] = {"base": {}, "adapter": {}}
        report: dict[str, Any] = {"fp32_attention_error": attention}
        for kind, suffix in (("base", ""), ("adapter", "_adapter")):
            native, fp32, autocast = (arms[f"diffusers_{p}{suffix}"] for p in precisions)
            digest = adapter if suffix else "none"

            def add_run(
                arm: Arm, kernels: Any, key: str, digest: str = digest, **fields: Any
            ) -> None:
                runs[key] = run_record(
                    key,
                    condition,
                    kernels=kernels,
                    flags=arm.flags,
                    autocast=arm.autocast[0],
                    adapter_sha256=digest,
                    identity=identity,
                    sources=sources,
                    **weights[arm.name.removesuffix("_adapter")],
                    **fields,
                )

            for arm in (native, fp32, autocast):
                kernels = {"forward": arm.forward_kernel(trajectory), "backward": None}
                add_run(arm, kernels, arm.name)
            measured = measure_steps(
                layout, trajectory, (native, fp32, autocast), case if args.store else None
            )
            errors[kind] |= measured.pop("errors")
            report[kind] = measured
            if layout.block_steps:
                measured = measure_blocks(args.set, layout, condition, (native, fp32), args.store)
                errors[kind] |= measured.pop("errors")
                kernels, block_inputs = measured.pop("kernels"), measured.pop("block_inputs")
                for arm in (native, fp32):
                    add_run(
                        arm,
                        kernels[arm.name],
                        f"{arm.name}/blocks",
                        block_inputs=block_inputs[arm.name],
                    )
                report[kind] |= measured
        for key, run in runs.items():
            contract.check_run(key, run, condition)
        write_result(
            args.out,
            layout,
            "diffusers",
            started,
            stored=args.store,
            runs=runs,
            errors=errors,
            report=report,
        )


def measure_steps(
    layout: contract.CaseLayout, trajectory: Any, arms: Sequence[Arm], case: Path | None
) -> dict[str, Any]:
    """Velocity and hints of BF16 against FP32 (``errors``) and autocast, at every position.

    The controls are wrong results for the limits: a hint scale of 0.9, two hints exchanged, the
    other CFG branch, and each hint tensor in the place of the one before it.
    ``case`` stores the tensors.
    """
    native, fp32, autocast = arms
    condition = contract.condition_sha256(trajectory.condition_latents)
    collected = {arm.name: Collector() for arm in arms}
    errors: dict[str, Any] = {}
    others: dict[str, Any] = {}
    controls: dict[str, Any] = {}
    for step in layout.steps:
        natives: dict[str, dict[str, Tensor]] = {}
        for branch in contract.BRANCHES:
            position = f"step-{step:02d}/{branch}"
            named = {}
            for arm in arms:
                velocity, hints = arm(trajectory, step, branch)
                collected[arm.name].add(branch, velocity, hints)
                named[arm.name] = {
                    "velocity": velocity,
                    **dict(zip(layout.hint_names, hints, strict=True)),
                }
            errors[position] = pair_errors(named[native.name], named[fp32.name])
            others[position] = pair_errors(named[native.name], named[autocast.name])
            if case and (step, branch) == (layout.hint_step, "positive"):
                for arm in (native, fp32):
                    values = {name: named[arm.name][name] for name in layout.hint_names}
                    file = f"hints/{arm.name}.safetensors"
                    contract.write_tensors(case, file, values, condition, layout)
            natives[branch] = ours = named[native.name]
            velocity = ours["velocity"]
            hints = [ours[name] for name in layout.hint_names]
            middle = len(hints) // 2
            swapped = {middle: hints[middle + 1], middle + 1: hints[middle]}
            scale = 0.9 * trajectory.hint_scales.to(velocity.device, torch.bfloat16)
            changed = {
                "swapped_hints": native(trajectory, step, branch, swapped)[0],
                "hint_scale_0.9": native(
                    trajectory, step, branch, control_hidden_states_scale=scale
                )[0],
            }
            controls[position] = {k: measure_errors(v, velocity) for k, v in changed.items()}
            controls[position]["swapped_hint_tensors"] = {
                f"{name}/{after}": measure_errors(ours[after], ours[name])
                for name, after in pairwise(layout.hint_names)
            }
        for branch, other in zip(contract.BRANCHES, reversed(contract.BRANCHES), strict=True):
            controls[f"step-{step:02d}/{branch}"]["other_branch"] = pair_errors(
                natives[other], natives[branch]
            )
    for arm in arms if case else ():
        file = f"velocity/{arm.name}.safetensors"
        contract.write_tensors(case, file, collected[arm.name].tensors(), condition, layout)
    return {"errors": errors, "autocast": others, "controls": controls}


def measure_blocks(
    root: Path,
    layout: contract.CaseLayout,
    condition: str,
    arms: Sequence[Arm],
    store: bool,
    *,
    kernel: str | None = None,
) -> dict[str, Any]:
    """Outputs and gradients of the captured blocks in both arms, each pass twice.

    ``kernel`` is that of the first arm. Only flash must repeat the captured outputs.
    The control ``other_step`` is the result of each other step in the place of the right one.
    """
    case, recorded = root / layout.case_id, json.loads(_capture_file(root, layout).read_text())
    adapter = arms[0].name.endswith("_adapter")
    kernels: dict[str, Any] = {}
    errors, repeats, natives = {}, {}, {}
    block_inputs: dict[str, dict[str, Any]] = {arm.name: {} for arm in arms}
    for step in layout.block_steps:
        captured = load_file(case / f"blocks/{step:02d}-inputs.safetensors", device="cuda")
        passes: list[dict[str, dict[str, Tensor]]] = []
        for number in (1, 2):
            results = {}
            for arm in arms:
                dtype = contract.arm_dtype(arm.name)
                with arm.settings(), torch.profiler.profile(record_shapes=True) as profiler:
                    results[arm.name], used = replay_blocks(
                        arm.transformer, layout.blocks, captured, dtype, adapter=adapter
                    )
                digests = contract.replay_digests(used)
                if block_inputs[arm.name].setdefault(f"step-{step:02d}", digests) != digests:
                    raise RuntimeError(f"{arm.name} got other inputs in pass {number}")
                # Refuses every other kernel, so all replays of an arm have this one.
                own = (kernel,) if kernel and arm is arms[0] else ()
                kernels[arm.name] = replay_kernels(profiler.events(), dtype, *own)
            native, fp32 = (results[arm.name] for arm in arms)
            errors[f"step-{step:02d}/pass-{number}"] = pair_errors(native, fp32)
            passes.append(results)
        first, second = passes
        native = first[arms[0].name]
        if not adapter and kernel in (None, "flash"):
            check_digests(recorded["outputs"][str(step)], native)
        repeats[f"step-{step:02d}"] = {
            name: pair_errors(second[name], first[name]) for name in first
        }
        natives[f"step-{step:02d}"] = native
        for name, values in first.items() if store else ():
            contract.write_tensors(
                case, f"blocks/{step:02d}-{name}.safetensors", values, condition, layout
            )
    others = {f"{a}/{b}": pair_errors(natives[b], natives[a]) for a, b in permutations(natives, 2)}
    return {
        "errors": errors,
        "kernels": kernels,
        "block_inputs": block_inputs,
        "repeats": repeats,
        "other_step": others,
    }


def _capture_file(root: Path, layout: contract.CaseLayout) -> Path:
    return root / f"{layout.case_id}.capture.json"


def replay_kernels(
    events: Iterable[Any], dtype: torch.dtype, kernel: str | None = None
) -> dict[str, Any]:
    """Kernels of one replay of two blocks, with self and cross attention in each."""
    events, (backend, query) = list(events), KERNELS[dtype]
    backend = kernel or backend
    forward = [event for event in events if not event.name.endswith("_backward")]
    return {
        "forward": common.check_attention(forward, 4, backend=backend, dtype=query),
        "backward": check_backward(events, 4, backend, query),
    }


def recipe(args: argparse.Namespace) -> None:
    """Call the recipe's transformer on the recorded inputs, as its sampler and as its trainer."""
    loaded = common.load_recipe(args.recipe, args.model)
    transformer = loaded.pipeline.transformer
    shared = {
        "sources": loaded.sources,
        "identity": environment(packages=PACKAGES, sources=()),
        **contract.weights_record(_cpu(transformer.named_parameters())),
    }
    log_prob = take_function(
        args.recipe / TRAINER,
        "compute_log_prob",
        {"torch": torch, "sde_step_with_logprob": loaded.sde_step},
    )
    folder = args.set / contract.CaseLayout(args.fixtures[0]).case_id / "adapter"
    peft = attach_adapter(transformer, folder)
    for fixture in args.fixtures:
        started, layout = perf_counter(), contract.CaseLayout(fixture)
        torch.cuda.reset_peak_memory_stats()
        case = args.set / layout.case_id
        trajectory = contract.read_trajectory(case, layout)
        condition = contract.condition_sha256(trajectory.condition_latents)
        runs, report = {}, {}
        for name in ("recipe", "recipe_adapter"):
            arm, collected = Arm(name, transformer, peft), Collector()
            kernels = {"forward": arm.forward_kernel(trajectory), "backward": None}
            runs[name] = run_record(
                name,
                condition,
                kernels=kernels,
                flags=arm.flags,
                autocast=arm.autocast[0],
                adapter_sha256=(
                    contract.adapter_sha256(load_file(case / contract.ADAPTER))
                    if arm.name.endswith("_adapter")
                    else "none"
                ),
                **shared,
            )
            for step in layout.steps:
                for branch in contract.BRANCHES:
                    collected.add(branch, *arm(trajectory, step, branch))
            tensors = collected.tensors()
            if args.store:
                file = f"velocity/{name}.safetensors"
                contract.write_tensors(case, file, tensors, condition, layout)
            report[name] = {
                "sampler_log_prob": [
                    recipe_log_prob(
                        loaded.sde_step,
                        trajectory,
                        step,
                        {k: tensors[k][step : step + 1].cuda() for k in contract.BRANCHES},
                    ).item()
                    for step in layout.steps
                ]
            }
        report["recipe_adapter"] |= {
            "recorded_log_prob": trajectory.all_log_probs[0].tolist(),
            "same_hints_as_the_sampler": _same_hints(trajectory, tensors["hint_digests"]),
            "trainer_log_prob": trainer_log_probs(log_prob, peft, trajectory, layout.steps),
        }
        for key, run in runs.items():
            contract.check_run(key, run, condition)
        write_result(
            args.out, layout, "recipe", started, stored=args.store, runs=runs, report=report
        )


def omni_weights(transformer: Any, model: Path) -> dict[str, str]:
    """The record of the engine's weights. Refused: other weights than the checkpoint in BF16."""
    weights = {}
    for name, value in transformer.named_parameters():
        name = name.replace("output_scale_shift_prepare.", "").replace(".ffn.net_", ".ffn.net.")
        name = name.replace(".to_out.", ".to_out.0.")
        fused = ".attn1.to_qkv." in name  # Three weights of the checkpoint in one.
        parts = (
            zip(("to_q", "to_k", "to_v"), value.chunk(3), strict=True) if fused else [("", value)]
        )
        weights |= {name.replace("to_qkv", role): part.detach().cpu() for role, part in parts}
    released: dict[str, Tensor] = {}
    for path in (model / "transformer").glob("*.safetensors"):
        released |= load_file(path)
    expected = contract.weights_record({k: v.bfloat16() for k, v in released.items()})
    found = contract.weights_record(weights)
    if found != expected:
        raise ValueError(f"the engine has other weights: {found}, expected {expected}")
    return found


def omni_inputs(trajectory: Any, step: int, branch: str, device: str = "cuda") -> dict[str, Any]:
    """The tensors of the BF16 arm of Diffusers by the engine's names, and scales as numbers."""
    inputs = arm_inputs(trajectory, "diffusers_bf16", step, branch, device)
    del inputs["control_hidden_states_scale"]
    inputs["vace_context"] = inputs.pop("control_hidden_states")
    return inputs | {"vace_context_scale": trajectory.hint_scales.tolist()}


def load_omni(model: Path) -> tuple[Any, Callable, dict[str, Any]]:
    """The transformer in the engine's own eager worker, the context of its calls, the sources."""
    from vllm_omni.diffusion.data import OmniDiffusionConfig, parse_attention_config
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    sources = {name: common.check_source(name) for name in ("vllm_omni", "diffusers==0.43.0")}
    config = OmniDiffusionConfig(
        model=str(model),
        model_class_name="WanVACEPipeline",
        # The engine's own default on this card is a cuDNN backend.
        diffusion_attention_config=parse_attention_config(attention_backend="TORCH_SDPA"),
        enforce_eager=True,
    )
    config.enrich_config()
    worker = DiffusionWorker(local_rank=0, rank=0, od_config=config, set_proc_title=False)

    def context() -> Any:  # As the worker enters it for a request.
        return set_forward_context(vllm_config=worker.vllm_config, omni_diffusion_config=config)

    return worker.model_runner.pipeline.transformer, context, sources


def omni(args: argparse.Namespace) -> None:
    """Call the transformer of vLLM-Omni in BF16 on the recorded inputs, against Diffusers."""
    transformer, context, sources = load_omni(args.model)
    shared = {
        "sources": sources,
        "identity": environment(packages=(*PACKAGES, "vllm", "vllm-omni"), sources=()),
        "adapter_sha256": "none",
        **omni_weights(transformer, args.model),
    }
    for fixture in args.fixtures:
        started, layout = perf_counter(), contract.CaseLayout(fixture)
        torch.cuda.reset_peak_memory_stats()
        case = args.set / layout.case_id
        trajectory = contract.read_trajectory(case, layout)
        condition = contract.condition_sha256(trajectory.condition_latents)

        def call(
            trajectory: Any, step: int, branch: str, timestep: int | None = None
        ) -> tuple[Tensor, list[Tensor]]:
            inputs = omni_inputs(trajectory, step, branch)
            if timestep is not None:
                inputs["timestep"] = torch.full_like(inputs["timestep"], timestep)
            with context(), observed_hints(transformer) as hints:
                return transformer(**inputs)[0], hints

        with checked_autocast(transformer, "none") as autocast:
            with profiled_call(transformer) as events:
                call(trajectory, 0, "positive")
            tensors, report = measure_omni(layout, trajectory, call, case)
        kernels = {"forward": common.check_attention(events, CALLS), "backward": None}
        fields = {"kernels": kernels, "autocast": autocast[0], **shared}
        runs = {"omni": run_record("omni", condition, **fields)}
        contract.check_run("omni", runs["omni"], condition)
        if args.store:
            contract.write_tensors(case, "velocity/omni.safetensors", tensors, condition, layout)
        write_result(args.out, layout, "omni", started, stored=args.store, runs=runs, report=report)


def measure_omni(
    layout: contract.CaseLayout, trajectory: Any, call: Callable, case: Path
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """The engine's velocities and hints, and their differences to the stored ones of Diffusers.

    The control is a wrong result for each position: the velocity for the timestep of another step.
    """
    names = "diffusers_bf16", "diffusers_fp32"
    velocity, hints = (
        {name: load_file(case / folder / f"{name}.safetensors") for name in names}
        for folder in ("velocity", "hints")
    )
    collected, timesteps = Collector(), layout.fixture["sampler"]["timesteps"]
    differences, controls, hint_differences = {}, {}, {}
    for step in layout.steps:
        # The fixture has the timesteps of the whole table, also if only one step is recorded.
        other = timesteps[step + 1 if step + 1 < len(timesteps) else step - 1]
        for index, branch in enumerate(contract.BRANCHES):
            position = f"step-{step:02d}/{branch}"
            ours, own_hints = call(trajectory, step, branch)
            collected.add(branch, ours, own_hints)
            stored = {
                name: velocity[name][branch][step : step + 1].to(ours.device) for name in names
            }
            differences[position] = {k: measure_errors(ours, v) for k, v in stored.items()}
            digests = velocity[names[0]]["hint_digests"][step, index]
            differences[position]["same_hints"] = torch.equal(
                collected.digests[branch][-1], digests
            )
            wrong = call(trajectory, step, branch, timestep=other)[0]
            controls[position] = {"other_timestep": measure_errors(wrong, stored[names[0]])}
            if (step, branch) == (layout.hint_step, "positive"):
                named = dict(zip(layout.hint_names, own_hints, strict=True))
                hint_differences = {
                    name: pair_errors(named, {k: v.to(ours.device) for k, v in hints[name].items()})
                    for name in names
                }
    return collected.tensors(), {
        "differences": differences,
        "hint_differences": hint_differences,
        "controls": controls,
    }


def _same_hints(trajectory: Any, digests: Tensor) -> bool:
    order = [trajectory.cfg_branches.index(name) for name in contract.BRANCHES]
    return torch.equal(trajectory.hint_digests[0][:, order], digests)


def trainer_log_probs(
    compute: Callable, transformer: Any, trajectory: Any, steps: Iterable[int]
) -> list[float]:
    """Log-probabilities from the trainer's function: train mode, gradient checkpointing."""
    transformer.set_adapter("default")
    transformer.train()
    transformer.enable_gradient_checkpointing()
    pipeline = SimpleNamespace(
        transformer=transformer, scheduler=recorded_table(trajectory), _execution_device="cuda"
    )
    config = SimpleNamespace(
        train=SimpleNamespace(cfg=True), sample=SimpleNamespace(guidance_scale=trajectory.cfg_scale)
    )
    sample = {
        "latents": trajectory.all_latents[:, :-1].cuda(),
        "next_latents": trajectory.all_latents[:, 1:].cuda(),
        "timesteps": trajectory.all_timesteps.cuda(),
    }
    positive, negative, condition = (
        x.cuda().float()
        for x in (
            trajectory.prompt_embeds,
            trajectory.negative_prompt_embeds,
            trajectory.condition_latents,
        )
    )
    scale = trajectory.hint_scales[0].item()
    result = []
    try:
        for step in steps:
            with (
                torch.enable_grad(),
                checked_adapter(transformer, True),
                checked_autocast(transformer, "bfloat16"),
            ):
                values = compute(
                    transformer,
                    pipeline,
                    sample,
                    step,
                    positive,
                    negative,
                    config,
                    condition,
                    conditioning_scale=scale,
                )
            if not values[1].requires_grad:
                raise RuntimeError("the trainer's log-probability has no gradient")
            result.append(values[1].item())
    finally:
        transformer.disable_gradient_checkpointing()
        transformer.eval()
        transformer.requires_grad_(False)
    return result


def finish(args: argparse.Namespace) -> None:
    """Write the metrics of all processes and the manifest of each case."""
    for fixture in args.fixtures:
        layout = contract.CaseLayout(fixture)
        case = args.set / layout.case_id
        results = [
            (command, json.loads(path.read_text()))
            for command in ("diffusers", "recipe", "omni")
            for path in sorted(args.runs.glob(f"*/{layout.case_id}.{command}.json"))
        ]
        recorded = json.loads((args.set / f"{layout.case_id}.record.json").read_text())
        check_stored_hints(case, layout)
        differences = program_differences(case, layout)
        log_probs = contract.read_trajectory(case, layout).all_log_probs[0].tolist()
        try:
            check_reports(results, differences)
            for command, result in results:
                if command == "recipe":
                    check_log_probs(log_probs, result["report"])
        except KeyError as error:
            message = f"a result has no {error}, so it is from another version of the recorder"
            raise ValueError(message) from error
        report = {"program_differences": differences}
        condition = recorded["runs"]["record"]["condition_sha256"]
        metrics, runs = merge_results(results, report, condition)
        with (case / contract.METRICS).open("x") as file:
            file.write(json.dumps(metrics, indent=1, sort_keys=True) + "\n")
        runs |= recorded["runs"]
        if layout.block_steps:
            runs |= json.loads(_capture_file(args.set, layout).read_text())["runs"]
        try:
            digest = contract.write_manifest(case, layout, runs=runs, encoding=recorded["encoding"])
        except BaseException:
            (case / contract.METRICS).unlink()  # Else the next try stops at this file.
            raise
        print(layout.case_id, digest, flush=True)


def merge_results(
    results: Iterable[tuple[str, Mapping[str, Any]]], report: Mapping[str, Any], condition: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The metrics of all processes, and the run records of those that stored their tensors."""
    processes, reports, runs, stored = {}, {}, {}, []
    for command, result in results:
        process = result["process_id"]
        if process in reports:
            raise ValueError(f"process {process} is there twice")
        reports[process] = {
            "command": command,
            **{k: result[k] for k in ("minutes", "peak_reserved_bytes", "load_average")},
            **result["report"],
        }
        if command == "diffusers":
            limits = {
                key: run
                for key, run in result["runs"].items()
                if key.removesuffix("/blocks") in contract.LIMIT_ARMS
            }
            processes[process] = {"runs": limits, "errors": result["errors"]}
        if result["stored"]:
            stored.append(command)
            runs |= result["runs"]
    if sorted(stored) not in (["diffusers", "recipe"], ["diffusers", "omni", "recipe"]):
        raise ValueError(f"one process of each command must have stored its tensors, not {stored}")
    metrics = {
        "schema": contract.METRICS_SCHEMA,
        "condition_sha256": condition,
        "processes": processes,
        "report": {**report, "processes": reports},
    }
    return metrics, runs


def check_stored_hints(case: Path, layout: contract.CaseLayout) -> None:
    """Refuse stored hints whose digests are not those next to the velocity of the same arm."""
    for path in sorted((case / "hints").glob("*.safetensors")):
        hints, velocity = load_file(path), load_file(case / "velocity" / path.name)
        found = torch.cat([tensor_digest(hints[name]) for name in layout.hint_names])
        index = layout.steps.index(layout.hint_step), contract.BRANCHES.index("positive")
        if not torch.equal(velocity["hint_digests"][index], found):
            raise ValueError(f"the hints of {path.stem} do not have the stored digests")


def program_differences(case: Path, layout: contract.CaseLayout) -> dict[str, Any]:
    """Differences between stored velocities that no limit uses, as ``<result>/<reference>``."""
    result: dict[str, Any] = {}
    for kind, suffix in (("base", ""), ("adapter", "_adapter")):
        pairs = [("recipe", "diffusers_autocast"), ("diffusers_bf16", "diffusers_autocast")]
        if not suffix and (case / "velocity/omni.safetensors").exists():
            pairs += [("omni", "diffusers_bf16"), ("omni", "diffusers_fp32")]
        stored = {
            name: load_file(case / f"velocity/{name}{suffix}.safetensors")
            for name in {name for pair in pairs for name in pair}
        }
        result[kind] = {}
        for pair in pairs:
            ours, other = (stored[name] for name in pair)
            same = (ours["hint_digests"] == other["hint_digests"]).flatten(2).all(-1)
            result[kind]["/".join(pair)] = {
                f"step-{step:02d}/{branch}": {
                    "velocity": measure_errors(
                        ours[branch][step : step + 1], other[branch][step : step + 1]
                    ),
                    "same_hints": bool(same[step, index]),
                }
                for step in layout.steps
                for index, branch in enumerate(contract.BRANCHES)
            }
    return result


def check_reports(
    results: Iterable[tuple[str, Mapping[str, Any]]], differences: Mapping[str, Any]
) -> None:
    """Refuse velocity numbers of a storing process that its stored tensors do not give.

    ``differences`` comes from ``program_differences``. Relative tolerance 1e-9.
    """
    for command, result in results:
        report, reported = result["report"], {}
        if not result["stored"] or command == "recipe":
            continue
        if command == "diffusers":
            for kind in ("base", "adapter"):
                reported[kind, "diffusers_bf16/diffusers_autocast"] = {
                    k: v["velocity"] for k, v in report[kind]["autocast"].items()
                }
        else:
            for name in ("diffusers_bf16", "diffusers_fp32"):
                values = {k: v[name] for k, v in report["differences"].items()}
                reported["base", f"omni/{name}"] = values
        for (kind, pair), values in reported.items():
            exact = {k: v["velocity"] for k, v in differences[kind][pair].items()}
            if values.keys() != exact.keys() or not all(
                math.isclose(x, y, rel_tol=1e-9)
                for k in exact
                for x, y in zip(values[k], exact[k], strict=True)
            ):
                raise ValueError(f"the stored tensors do not give the reported {kind} {pair}")


def check_log_probs(recorded: Sequence[float], report: Mapping[str, Any]) -> None:
    """The recipe's sampler and trainer must repeat the recorded log-probabilities exactly."""
    for name in ("sampler_log_prob", "trainer_log_prob"):
        if report["recipe_adapter"][name] != list(recorded):
            raise ValueError(f"{name} is not the recorded log-probability")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for function in (encode, record, capture, diffusers, recipe, omni, finish):
        name = function.__name__
        command = commands.add_parser(name, help=(function.__doc__ or "").splitlines()[0])
        command.set_defaults(function=function)
        if name != "finish":
            command.add_argument("--model", type=Path, required=True)
        if name not in ("diffusers", "omni", "finish"):
            command.add_argument("--recipe", type=Path, required=True)
        if name in ("capture", "diffusers", "recipe", "omni", "finish"):
            command.add_argument("--set", type=Path, required=True, help="the output of record")
        if name == "finish":
            command.add_argument("--runs", type=Path, required=True, help="the parent of all --out")
        elif name != "capture":
            command.add_argument("--out", type=Path, required=True)
        if name == "record":
            command.add_argument("--encoded", type=Path, required=True)
        if name in ("record", "diffusers", "recipe", "omni", "finish"):
            command.add_argument("--fixtures", nargs="+", choices=FIXTURES, default=FIXTURES)
        if name in ("diffusers", "recipe", "omni"):
            command.add_argument("--store", action="store_true", help="add the tensors to the set")
    args = parser.parse_args()
    if args.command == "capture":
        args.out = _capture_file(args.set, contract.CaseLayout("vace-recipe"))
    if args.command != "finish":
        check_start(args.out)
    with torch.no_grad():
        args.function(args)


if __name__ == "__main__":
    main()
