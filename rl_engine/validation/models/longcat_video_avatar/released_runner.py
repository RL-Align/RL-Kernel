# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Make the released fixtures with the pinned LongCat-Video checkout on ``PYTHONPATH``.

Each stage is one process, writes its files and skips what is complete::

    M="-m rl_engine.validation.models.longcat_video_avatar.released_runner"
    M="$M --weights <folder> --case <case.json> --output <folder>"
    python $M --stage official --seed 17 --run a     # as released, twice: --run b
    python $M --stage fp32 --seed 17                 # needs run a
    python $M --stage gradients --seed 17            # needs run a
    python $M --stage propose --seed 17              # CPU. A held-out seed is only measured
    python $M --stage seal --seed 17                 # CPU. Hard links into <output>/dataset
    python $M --stage verify                         # CPU. All three seeds
    python $M --stage verify --dataset <folder>      # no --output: against the repository

``<folder>`` is the pinned folder inside a download of the dataset, not the download itself.

``--weights`` holds ``LongCat-Video-Avatar-1.6`` and ``LongCat-Video``. ``case.json`` has the fields
of ``FixtureCase`` without the seed, and its sources are relative to its folder. ``propose`` writes
``<output>/thresholds.json``, and ``seal`` writes ``<output>/released_fixtures.json``. The GPU
stages need ``CUBLAS_WORKSPACE_CONFIG=:4096:8``. A case that differs in more than the seed needs
another ``--output``, also after a stop at a wrong image.

Only ``seal`` pins files, and it needs the work files. So put ``README.md``, ``LICENSE`` and
``NOTICE`` into the dataset folder first, then seal the last seed, then delete the work files. A
stage that is repeated needs ``propose`` and ``seal`` again.

It runs only the distilled AI2V path, because ``capture_reference`` accepts no other. A row with
another path uses ``input_sha256``, the manifest and the two gradient functions.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import inspect
import itertools
import json
import os
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from rl_engine.models.longcat_video_avatar.audio_window_indices import audio_window_indices
from rl_engine.models.longcat_video_avatar.checkpoint_identity import (
    ADAPTER_PATHS,
    CHECKPOINT,
    COMPONENTS,
    verify_component,
)
from rl_engine.validation.cross_config._execution import canonical_fingerprint
from rl_engine.validation.cross_config._json import strict_json_loads

from . import released_fixtures as fixtures
from .evidence_schema import INPUTS, PHASES, AvatarTrace, CaptureProfile, TensorRecord
from .fixture_comparators import FixtureMetrics, measure_fixture
from .reference_capture import REFERENCE_REVISION, capture_reference
from .reference_runs import fp32_attention, fp32_attention_varlen
from .released_fixtures import (
    BLOCK_LAYOUTS,
    DIT_LAYOUTS,
    OUTPUT_LAYOUTS,
    STEPS,
    CaseManifest,
    FixtureCase,
    FixtureRun,
    ReleasedCase,
    StoredTensor,
    input_sha256,
)
from .strict_profile import (
    STRICT_FLAGS,
    RunRecord,
    check_vendor_attention,
    current_profile_id,
    load_profiles,
    read_identity,
    record_run,
    strict_environment,
)
from .threshold_registry import (
    LIMIT_FACTOR,
    THRESHOLDS_PATH,
    ThresholdEntry,
    _require,
    load_registry,
    propose,
    save,
)

# SHA-256 of the output of ``sha256sum`` for all .py files of longcat_video, sorted by path.
CODE_SHA256 = "cf8fdc829c9621ecb398d96c97c529579cab053ea15472895c6a9411d9403fe9"
SNAPSHOTS = {"avatar": "LongCat-Video-Avatar-1.6", "video": "LongCat-Video"}
SAMPLE_RATE, FPS = 16000, 25
# Names of the pinned forward functions for each input of the digest.
DIT_ARGUMENTS = {role: role for role in DIT_LAYOUTS}
BLOCK_ARGUMENTS = {
    "x": "x",
    "text": "y",
    "timestep": "t",
    "audio": "audio_hidden_states",
    "num_cond_latents": "num_cond_latents",
    "latent_shape": "latent_shape",
    "y_seqlen": "y_seqlen",
}
LEAVES = ("x", "text", "timestep", "audio")


def _cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("cpu", copy=True)


def _move(inputs: Mapping[str, Any], *to: Any) -> dict[str, Any]:
    """Move the tensors. A dtype changes only the floating-point ones."""
    return {
        role: (
            value.to(*(x for x in to if value.is_floating_point() or type(x) is not torch.dtype))
            if isinstance(value, torch.Tensor)
            else value
        )
        for role, value in inputs.items()
    }


# --- Loading -------------------------------------------------------------------------------------


def _code_root() -> Path:
    spec = importlib.util.find_spec("longcat_video")
    places = list(spec.submodule_search_locations or ()) if spec else []
    _require(len(places) == 1, f"expected one longcat_video on PYTHONPATH, got {places}")
    return Path(places[0])


def check_release(weights: Path, components: Iterable[str]) -> None:
    """Refuse other code than the pinned revision, or other weight files, before anything loads."""
    root, digest = _code_root(), hashlib.sha256()
    names = sorted(path.relative_to(root).as_posix() for path in root.rglob("*.py"))
    for name in names:
        digest.update(f"{fixtures._file_sha256(root / name)}  {name}\n".encode())
    same = digest.hexdigest() == CODE_SHA256
    _require(same, f"{root} is not LongCat-Video {REFERENCE_REVISION}")
    for component in components:
        verify_component(weights / SNAPSHOTS[COMPONENTS[component][0]], component)


def load_dit(
    weights: Path, device: str, components: Iterable[str] = ("dit", "dmd", "opsd")
) -> torch.nn.Module:
    """Load the DiT and both adapters like the demo. ``enable_lora_mix`` rounds them to BF16."""
    check_release(weights, components)
    from longcat_video.modules.avatar.longcat_video_dit_avatar import (
        LongCatVideoAvatarTransformer3DModel,
    )

    root = str(weights / SNAPSHOTS["avatar"])
    dit = LongCatVideoAvatarTransformer3DModel.from_pretrained(
        root, subfolder="base_model", cp_split_hw=(1, 1), torch_dtype=torch.bfloat16
    ).to(device)
    for name, path in ADAPTER_PATHS.items():
        dit.load_lora(f"{root}/{path}", name, 1.0, lora_network_dim=128, lora_network_alpha=64)
    dit.enable_lora_mix("dmd", "opsd", mix_alpha=1.0, mix_steps=len(PHASES) // 2)
    return dit


def load_pipeline(weights: Path) -> tuple[Any, CaptureProfile]:
    """Load the pipeline of ``run_demo_avatar_single_audio_to_video.py`` on the current card."""
    dit = load_dit(weights, "cuda", COMPONENTS)
    from longcat_video.audio_process import get_audio_encoder, get_audio_feature_extractor
    from longcat_video.pipeline_longcat_video_avatar import (
        AutoencoderKLWan,
        FlowMatchEulerDiscreteScheduler,
        LongCatVideoAvatarPipeline,
    )
    from transformers import AutoTokenizer, UMT5EncoderModel

    avatar, video = (str(weights / name) for name in SNAPSHOTS.values())
    bf16 = {"torch_dtype": torch.bfloat16}
    whisper, kind = f"{avatar}/whisper-large-v3", "avatar-v1.5"  # the demo's name for 1.6
    pipe = LongCatVideoAvatarPipeline(
        tokenizer=AutoTokenizer.from_pretrained(video, subfolder="tokenizer"),
        text_encoder=UMT5EncoderModel.from_pretrained(video, subfolder="text_encoder", **bf16),
        vae=AutoencoderKLWan.from_pretrained(video, subfolder="vae", **bf16),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(avatar, subfolder="scheduler"),
        dit=dit,
        audio_encoder=get_audio_encoder(whisper, kind).to("cuda"),
        audio_feature_extractor=get_audio_feature_extractor(whisper, kind),
        model_type=kind,
    ).to("cuda")
    return pipe, capture_profile(pipe, canonical_fingerprint(CHECKPOINT))


def capture_profile(pipe: Any, checkpoint_sha256: str) -> CaptureProfile:
    check_vendor_attention(pipe.dit)
    identity = read_identity()
    config = {k: v for k, v in pipe.scheduler.config.items() if not k.startswith("_")}
    return CaptureProfile(
        checkpoint_sha256=checkpoint_sha256,
        code_revision=REFERENCE_REVISION,
        device=identity["device_name"],
        driver=identity["driver"],
        torch_version=identity["torch_version"],
        dtype="bfloat16",
        attention_route="flash_attn",
        deterministic=torch.are_deterministic_algorithms_enabled(),
        tf32=torch.backends.cuda.matmul.allow_tf32,
        scheduler_sha256=canonical_fingerprint(config),
    )


# --- One recorded call ---------------------------------------------------------------------------


def read_call(
    forward: Callable, args: tuple, kwargs: Mapping[str, Any], arguments: Mapping[str, str]
) -> dict[str, Any]:
    """Name the inputs of a call. Refuse any other argument that has not its default."""
    signature = inspect.signature(forward)
    call = signature.bind(*args, **kwargs)
    call.apply_defaults()
    inputs = {role: call.arguments.pop(name) for role, name in arguments.items()}
    for name, value in call.arguments.items():
        default = signature.parameters[name].default
        same = value is default or (not isinstance(value, torch.Tensor) and value == default)
        _require(same, f"argument {name} is {value!r}, but the digest assumes {default!r}")
    return inputs


def active_adapter(dit: torch.nn.Module) -> str:
    """Read the phase from every layer of both released adapters. Exactly one must be on."""
    mix = dit.lora_mix_config or {}
    named = [mix.get("dmd_key"), mix.get("opsd_key")] == sorted(dit.active_loras) == ["dmd", "opsd"]
    _require(named, f"the enabled adapters are {dit.active_loras}, mixed as {mix}")
    on = []
    for phase in ("dmd", "opsd"):
        states = {(lora.use_lora, float(lora.multiplier)) for lora in dit.lora_dict[phase].loras}
        _require(len(states) == 1, f"the layers of {phase} differ: {sorted(states)}")
        used, multiplier = states.pop()
        _require(multiplier == float(used), f"{phase} has the multiplier {multiplier}")
        on += [phase] if used else []
    _require(len(on) == 1, f"expected one active adapter, got {on}")
    return on[0]


def weights_of(dit: torch.nn.Module) -> dict[str, torch.Tensor]:
    """All parameters and buffers of the DiT and of both adapters, which are no submodules."""
    modules = {"dit": dit, **dit.lora_dict}
    return {
        f"{name}.{key}": value
        for name, module in modules.items()
        for key, value in itertools.chain(module.named_parameters(), module.named_buffers())
    }


def require_rounded(tensors: Mapping[str, Any]) -> None:
    """Every value of an FP32 run starts as a BF16 value, like in the released run."""
    for name, value in tensors.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            same = torch.equal(value, value.to(torch.bfloat16).to(value.dtype))
            _require(same, f"{name} was not rounded to BF16 before it was widened")


@contextlib.contextmanager
def capture_blocks(dit: torch.nn.Module, blocks: Iterable[int]) -> Iterator[tuple[dict, dict]]:
    """Yield CPU copies of ``{(stream, block): output}`` and ``{block: inputs}`` of a DiT call."""
    outputs: dict[tuple[str, str], torch.Tensor] = {}
    inputs: dict[str, dict[str, Any]] = {}

    def output(stream: str, block: str, part: int | None = None) -> Callable:
        def hook(module: Any, args: Any, result: Any) -> None:
            outputs[stream, block] = _cpu(result if part is None else result[part])

        return hook

    def call(name: str) -> Callable:
        def hook(module: Any, args: Any, kwargs: Any) -> None:
            found = read_call(module.forward, args, kwargs, BLOCK_ARGUMENTS)
            inputs[name] = {k: _cpu(v) if k in LEAVES else v for k, v in found.items()}

        return hook

    with contextlib.ExitStack() as stack:
        for name in ("x_embedder", "t_embedder"):
            hook = output(f"{name}.output", name)
            stack.callback(getattr(dit, name).register_forward_hook(hook).remove)
        for i in blocks:
            name, block = f"blocks.{i}", dit.blocks[i]
            stack.callback(block.register_forward_pre_hook(call(name), with_kwargs=True).remove)
            for stream, module, part in (
                ("self_attn", block.attn, 0),  # with the attention map of the reference
                ("text_attn", block.cross_attn, None),
                ("audio_attn", block.audio_cross_attn, 1),  # (first frame, other frames)
                ("ffn", block.ffn, None),
                ("block", block, None),
            ):
                hook = output(f"{stream}.output", name, part)
                stack.callback(module.register_forward_hook(hook).remove)
        yield outputs, inputs


def record_dit(
    dit: torch.nn.Module, blocks: Iterable[int], profile_id: str, call: Callable[[], torch.Tensor]
) -> tuple[torch.Tensor, dict, dict, RunRecord]:
    """Run one DiT call. Return its result, both dictionaries of ``capture_blocks``, the record."""
    with capture_blocks(dit, blocks) as (outputs, inputs), record_run(profile_id, "dit") as run:
        result = call()
    outputs["prediction", "model"] = _cpu(result)
    return result, outputs, inputs, run.record


@contextlib.contextmanager
def fp32_environment(profile_id: str) -> Iterator[None]:
    names = {"flash_attn_func": fp32_attention, "flash_attn_varlen_func": fp32_attention_varlen}
    with strict_environment(profile_id), patch.multiple("flash_attn", **names):
        yield


def official_gradients(
    block: torch.nn.Module,
    inputs: Mapping[str, Any],
    output_gradient: torch.Tensor,
    profile_id: str,
    parameters: Mapping[str, torch.nn.Parameter] | None = None,
) -> tuple[dict[str, torch.Tensor], RunRecord]:
    """Run one block with its backward on recorded inputs, all on the device of the block.

    The result has ``local.block.output``, ``grad.<input>``, and ``grad.<name>`` for each of the
    ``parameters``. No other weight gets a gradient. ``enable_lora_mix`` restores the ``forward`` of
    each layer that has a released adapter, so attach a trainable adapter after it.
    """
    leaves = {role: inputs[role].detach().clone().requires_grad_() for role in LEAVES}
    wanted = {f"grad.{name}": x for name, x in {**(parameters or {}), **leaves}.items()}
    _require(len(wanted) == len(leaves) + len(parameters or ()), "a parameter is named as an input")
    arguments = {BLOCK_ARGUMENTS[role]: x for role, x in {**inputs, **leaves}.items()}
    with record_run(profile_id, "dit") as run, torch.enable_grad():
        output = block(**arguments)
        gradients = torch.autograd.grad(output, list(wanted.values()), output_gradient)
    result = {name: _cpu(x) for name, x in zip(wanted, gradients)}
    return {"local.block.output": _cpu(output), **result}, run.record


def fp32_gradients(
    block: torch.nn.Module,
    inputs: Mapping[str, Any],
    output_gradient: torch.Tensor,
    profile_id: str,
    parameters: Mapping[str, torch.nn.Parameter] | None = None,
) -> tuple[dict[str, torch.Tensor], RunRecord]:
    """The same in FP32. The caller has widened the block and its adapters; this widens inputs."""
    wide = _move(inputs, torch.float32)
    with fp32_environment(profile_id):
        return official_gradients(block, wide, output_gradient.float(), profile_id, parameters)


# --- Work folder ---------------------------------------------------------------------------------


class WorkCase(ReleasedCase):
    """The runs and tensors that are complete so far. Each call has a JSON file, written last."""

    def __init__(self, root: Path, case: FixtureCase) -> None:
        super().__init__(root, case, {}, None, {}, {})
        self.folder = root / case.case_id
        self._files: dict[str, str] = {}  # equal tensors are written once
        if not (self.folder / "case.json").exists():
            self.write("case.json", case.to_dict())
        same = self._read("case.json") == case.to_dict()
        _require(same, f"{self.folder} belongs to another case")
        for path in sorted(self.folder.glob("calls/*.json")):
            content = self._read(f"calls/{path.name}")
            self.runs[path.stem.replace("-", "/")] = FixtureRun.from_dict(content["run"])
            self._add(content["tensors"])
        if (self.folder / "trace.json").exists():
            content = self._read("trace.json")
            self.trace = AvatarTrace.from_json(json.dumps(content["trace"]))
            self.settings = content["settings"]
            self._add(content["tensors"])

    def _read(self, name: str) -> Any:
        return strict_json_loads((self.folder / name).read_text(encoding="utf-8"))

    def write(self, name: str, content: Any) -> None:
        self._replace(name, lambda path: path.write_text(json.dumps(content, indent=1)))

    def _replace(self, name: str, write: Callable[[Path], Any]) -> None:
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path.with_suffix(".tmp"))  # a stopped stage leaves no half of a file
        path.with_suffix(".tmp").replace(path)

    def _add(self, tensors: Mapping[str, dict]) -> None:
        for name, item in tensors.items():
            self.tensors[name] = stored = StoredTensor.from_dict(item)
            self._files[stored.record.sha256] = stored.file

    def _store(self, tensors: Mapping[str, tuple[torch.Tensor, str]]) -> dict[str, dict]:
        stored = {}
        for name, (tensor, layout) in tensors.items():
            role = name.split("/")[1] if "/" in name else name.split(".")[0]
            record = TensorRecord.capture(tensor, layout, role=role)
            if record.sha256 not in self._files:
                file = f"{self.case_id}/{name}.safetensors"
                shared = file in self._files.values()
                _require(not shared, f"another run uses {file}: delete the calls of both runs")
                content = {"tensor": _cpu(tensor).contiguous()}
                self._replace(f"{name}.safetensors", lambda path: save_file(content, path))
                self._files[record.sha256] = file
            stored[name] = StoredTensor(record, self._files[record.sha256]).to_dict()
        return stored

    def add_call(
        self,
        key: str,
        run: FixtureRun,
        outputs: Mapping[tuple[str, str], torch.Tensor],
        inputs: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """Check a call against all others, then store it.

        ``inputs`` has the new inputs of the ``model`` and of blocks. A held-out case keeps only
        the tensors that are published.
        """
        fixtures.check_runs({**self.runs, key: run}, self.case.depth)
        name, _, step = key.split("/")
        tensors = {
            f"{name}/{stream}/{block}/{step}": (value, OUTPUT_LAYOUTS[stream])
            for (stream, block), value in outputs.items()
        }
        for part, call in inputs.items():
            layouts = DIT_LAYOUTS if part == "model" else BLOCK_LAYOUTS
            settings = {k: v for k, v in call.items() if layouts[k] is None}
            if settings:
                kind = "model" if part == "model" else "block"
                settings = json.loads(json.dumps(settings))
                same = self.settings.setdefault(kind, settings) == settings
                _require(same, f"{key}: {settings} differs from {self.settings[kind]}")
            for role in call.keys() - settings.keys():
                tensors[f"inputs/{role}/{part}/{step}"] = call[role], layouts[role]
        if not self.case.calibration:
            kept = fixtures.expected_tensors(self.case)
            tensors = {name: item for name, item in tensors.items() if name in kept}
        stored = self._store(tensors)
        content = {"run": run.to_dict(), "tensors": stored}
        self.write(f"calls/{key.replace('/', '-')}.json", content)
        self.runs[key] = run
        self._add(stored)

    def add_trace(self, trace: AvatarTrace, tensors: Mapping[str, torch.Tensor]) -> None:
        layouts = {name: getattr(trace, name).layout for name in INPUTS} | {"token_ids": "BS"}
        stored = self._store({k: (x, layouts.get(k, "BCTHW")) for k, x in tensors.items()})
        content = {"trace": json.loads(trace.to_json()), "settings": self.settings}
        self.write("trace.json", {**content, "tensors": stored})
        self.trace = trace
        self._add(stored)

    def require_official(self) -> None:
        _require(self.trace is not None, f"run --stage official --run a for {self.case_id} first")


# --- Stages --------------------------------------------------------------------------------------


def _read_waveform(path: Path, case: FixtureCase) -> Any:
    """Isolated speech, one second longer than the video, as the demo cuts it."""
    import soundfile

    wave, rate = soundfile.read(path, dtype="float32")
    samples = round((case.num_frames / FPS + 1) * SAMPLE_RATE)
    fits = rate == SAMPLE_RATE and wave.shape == (samples,)
    _require(fits, f"{path}: expected {samples} mono samples at 16 kHz, got {wave.shape} at {rate}")
    return wave


def generate(pipe: Any, profile: CaptureProfile, work: WorkCase) -> tuple[AvatarTrace, dict]:
    """Run the released pipeline once. Return its trace and the tensors around the DiT."""
    from diffusers.utils import load_image

    case, tokens = work.case, []
    tokenizer = pipe.tokenizer

    def tokenize(*args: Any, **kwargs: Any) -> Any:
        result = tokenizer(*args, **kwargs)
        tokens.append(result.input_ids)
        return result

    def loudness(*args: Any, **kwargs: Any) -> None:
        raise ValueError("Avatar 1.6 runs without loudness normalization")

    pipe._prompt_cache_key = None  # a cached prompt would skip the tokenizer
    generator = torch.Generator(device="cuda").manual_seed(case.seed)
    with (
        patch.object(pipe, "tokenizer", tokenize),
        patch.object(pipe, "_loudness_norm", loudness),
        capture_reference(pipe, profile) as capture,
    ):
        wave = _read_waveform(work.source("waveform"), case)
        features = pipe.get_audio_embedding_whisper(
            wave, fps=FPS, device="cuda", sample_rate=SAMPLE_RATE, use_loudness_norm=False
        )
        windows = audio_window_indices(len(features), case.num_frames)
        pipe.generate_ai2v(
            image=load_image(str(work.source("image"))),
            prompt=case.prompt,
            audio_emb=features[windows][None],
            generator=generator,
            num_frames=case.num_frames,
            num_inference_steps=len(PHASES),
            use_distill=True,
            text_guidance_scale=1.0,
            audio_guidance_scale=1.0,
            output_type="latent",
            max_sequence_length=case.max_sequence_length,
        )
    tensors = {name: capture.tensors[name] for name in INPUTS}
    tensors |= {f"next_latents.{i}": capture.tensors[f"{i}.next_latents"] for i in STEPS}
    noise = tensors["initial_latents"][:, :, 1:]
    return capture.trace, {**tensors, "noise": noise, "token_ids": tokens[0]}


def run_official(load: Callable[[], tuple[Any, CaptureProfile]], work: WorkCase, run: str) -> None:
    """Run the pipeline as released, with one record per DiT call.

    ``repeat`` keeps a call if its inputs have the bits of ``official``. The others are repeated
    from the recorded inputs, because the limits compare runs on the same inputs.
    """
    first = run == "official"
    if first:
        _require(work.trace is None, f"{work.case_id} has its official run")
        _require(not work.runs, f"{work.folder} holds an unfinished official run: delete it")
    else:
        _require(work.case.calibration, f"{work.case_id} is held out and needs no second run")
        work.require_official()
    pipe, profile = load()
    dit, forward, profile_id = pipe.dit, pipe.dit.forward, current_profile_id()
    steps, other = itertools.count(), []

    def call(step: int, args: tuple, kwargs: Mapping[str, Any]) -> torch.Tensor:
        inputs, key = read_call(forward, args, kwargs, DIT_ARGUMENTS), f"{run}/model/{step}"
        latents, mask = inputs["hidden_states"], inputs["encoder_attention_mask"]
        work.case.check_shapes(tuple(latents.shape), tuple(mask.shape))
        adapter = active_adapter(dit)
        digest = input_sha256(inputs, DIT_LAYOUTS, adapter)
        result, outputs, new, record = record_dit(
            dit, work.case.blocks, profile_id, lambda: forward(*args, **kwargs)
        )
        if first:
            new["model"] = inputs
        elif digest != work.runs[f"official/model/{step}"].input_sha256:
            other.append(step)
            return result
        if key not in work.runs:
            found = FixtureRun(adapter, digest, record)
            work.add_call(key, found, outputs, new if first else {})
        return result

    with patch.object(dit, "forward", lambda *args, **kwargs: call(next(steps), args, kwargs)):
        trace, tensors = generate(pipe, profile, work)
    if first:
        work.add_trace(trace, tensors)
        return
    before, after = work.trace.to_dict(), trace.to_dict()
    names = [name for name in before if before[name] != after[name]]
    print(f"run b differs from run a in {names or 'nothing'}, DiT inputs at steps {other}")
    for step in tuple(other):
        dit.set_lora_mix_step(step)
        with torch.no_grad():
            call(step, (), _move(work.dit_inputs(step), "cuda"))
    _require(len(other) == len(set(other)), "the recorded inputs do not give their digest")


@torch.no_grad()
def run_fp32(load: Callable[[], torch.nn.Module], work: WorkCase) -> None:
    """Run the official code in FP32 on the recorded inputs of the official run."""
    work.require_official()
    dit, profile_id = load(), current_profile_id()
    dit.float()  # the adapters are no submodules and stay in BF16
    mix = dit.lora_mix_config
    dit.enable_lora_mix(mix["dmd_key"], mix["opsd_key"], mix["mix_alpha"], mix["mix_steps"])
    require_rounded(weights_of(dit))
    torch.cuda.empty_cache()  # the BF16 weights would count as reserved
    for step in STEPS:
        if f"fp32/model/{step}" in work.runs:
            continue
        inputs = work.dit_inputs(step)
        dit.set_lora_mix_step(step)  # enable_lora_mix went back to step 0
        adapter = active_adapter(dit)
        digest = input_sha256(inputs, DIT_LAYOUTS, adapter)
        same = digest == work.runs[f"official/model/{step}"].input_sha256
        _require(same, f"step {step} with {adapter}: not the call of the official run")
        wide = _move(inputs, "cuda", torch.float32)
        require_rounded({k: v for k, v in wide.items() if k != "audio_embs"})  # recorded in FP32
        with fp32_environment(profile_id):
            _, outputs, _, record = record_dit(
                dit, work.case.blocks, profile_id, lambda: dit(**wide)
            )
        work.add_call(f"fp32/model/{step}", FixtureRun(adapter, digest, record), outputs, {})


def make_output_gradient(block: int, shape: tuple[int, ...]) -> torch.Tensor:
    """The fixed output gradient of one block: normal with RMS 1, in BF16."""
    generator = torch.Generator().manual_seed(1210 + block)
    return torch.randn(shape, generator=generator).to(torch.bfloat16)


def run_gradients(load: Callable[[], torch.nn.Module], work: WorkCase) -> None:
    """Run each selected block alone on its recorded inputs, with only that block on the card.

    In BF16 its output must be the ``block.output`` of the DiT call. An FP32 block gets rounded
    inputs, so nothing recorded is equal to its output.
    """
    work.require_official()
    dit, profile_id = load(), current_profile_id()
    dit.requires_grad_(False)
    for index in work.case.blocks:
        name, block = f"blocks.{index}", dit.blocks[index]
        prefix = f"lora___lorahyphen___blocks___lorahyphen___{index}___"
        loras = [x for network in dit.lora_dict.values() for x in network.loras]
        modules = [block, *(x for x in loras if x.lora_name.startswith(prefix))]
        for run in work.case.runs:  # fp32 comes last, so BF16 values are widened
            for module in modules:
                dtype = torch.float32 if run == "fp32" else torch.bfloat16
                module.requires_grad_(False).to("cuda", dtype)
            torch.cuda.empty_cache()
            function = fp32_gradients if run == "fp32" else official_gradients
            for step in work.case.block_steps:
                key = f"{run}/{name}/{step}"
                if key in work.runs:
                    continue
                dit.set_lora_mix_step(step)
                adapter, inputs = active_adapter(dit), work.block_inputs(name, step)
                gradient = make_output_gradient(index, inputs["x"].shape)
                new = {"output_gradient": gradient}
                digest = input_sha256({**inputs, **new}, BLOCK_LAYOUTS, adapter)
                recorded = work.tensor(f"official/block.output/{name}/{step}")

                def compare(module: Any, args: Any, result: torch.Tensor) -> None:
                    same = torch.equal(_cpu(result), recorded)
                    _require(same, f"{key}: the block alone does not give the recorded output")

                official = run != "fp32"
                with block.register_forward_hook(compare) if official else contextlib.nullcontext():
                    outputs, record = function(
                        block, _move(inputs, "cuda"), gradient.cuda(), profile_id
                    )
                named = {(stream, name): x for stream, x in outputs.items()}
                found = FixtureRun(adapter, digest, record)
                work.add_call(key, found, named, {name: new} if run == "official" else {})
        for module in modules:
            module.to("cpu", torch.bfloat16)


def _measured_steps(case: FixtureCase, stream: str) -> list[int]:
    return [x for x in STEPS if case.calibration or fixtures._published(case, "fp32", stream, x)]


def _measurement(work: ReleasedCase, stream: str, block: str, step: int) -> dict[str, Any]:
    """What a measurement compares: the input and the record of each run."""
    runs = {run: work.runs[fixtures.run_key(run, stream, block, step)] for run in work.case.runs}
    return dict(
        stream=stream,
        block=block,
        step=step,
        input_sha256=runs["official"].input_sha256,
        records={run: found.record.digest for run, found in runs.items()},
    )


def measure_case(
    work: ReleasedCase, streams: Iterable[tuple[str, str]] | None = None
) -> tuple[dict[str, Any], list[ThresholdEntry]]:
    """Measure the official run against FP32 and the second run, and propose limits for seed 17.

    A stream whose limit would be invalid goes to ``reported_only``. For a held-out seed only the
    published pairs are measured. The public files of seed 17 have all steps of ``block.output``,
    ``prediction`` and ``t_embedder.output`` only, so there name these ``streams``.
    """
    case, streams = work.case, list(work.case.streams if streams is None else streams)

    def one(item: tuple[str, str]) -> tuple[list[dict[str, Any]], ThresholdEntry | None]:
        stream, block = item
        samples = {
            step: [work.run_tensor(run, stream, block, step) for run in case.runs]
            for step in _measured_steps(case, stream)
        }
        rows = []
        for step, (official, *repeat, fp32) in samples.items():
            row = _measurement(work, stream, block, step)
            pairs = [("measured", official, fp32), *(("repeat", x, official) for x in repeat)]
            for kind, ours, theirs in pairs:
                where = dict(stream=stream, boundary=f"{block}/step{step}")
                row[kind] = vars(measure_fixture(ours.tensor, theirs.tensor, **where))
            rows.append(row)
        if not case.calibration or _limit_problem(rows):
            return rows, None
        entry = propose(
            map(tuple, samples.values()),
            profile_id=work.runs["official/model/0"].record.profile_id,
            fixture_version=case.fixture_version,
            stream=stream,
            block=block,
            tier="fp32_reduction" if stream == "t_embedder.output" else "measured",
        )
        return rows, entry

    with ThreadPoolExecutor(4) as pool:
        results = dict(zip(map("/".join, streams), pool.map(one, streams)))
    problems = {name: _limit_problem(rows) for name, (rows, _) in results.items()}
    metrics = {
        "case_id": case.case_id,
        "fixture_version": case.fixture_version,
        "measurements": [row for rows, _ in results.values() for row in rows],
        "reported_only": {name: text for name, text in problems.items() if text},
    }
    return metrics, [entry for _, entry in results.values() if entry is not None]


def _largest(rows: Iterable[Mapping[str, Any]], kind: str, metric: str) -> float:
    return max((row[kind][metric] or 0.0 for row in rows if kind in row), default=0.0)


def _limit_problem(rows: list[dict[str, Any]]) -> str | None:
    """Why the registry would refuse the limit of a stream."""
    for metric in ("relative_l2", "max_abs_over_rms"):
        limit = LIMIT_FACTOR * _largest(rows, "measured", metric)
        repeat = _largest(rows, "repeat", metric)
        if limit < repeat:
            return f"the limit {limit} of {metric} is below the repeat variance {repeat}"
        if metric == "relative_l2" and limit >= 1:
            return f"the limit {limit} of {metric} is not below 1"
    return None


def check_metrics(work: ReleasedCase, entries: Iterable[ThresholdEntry]) -> None:
    """Check ``metrics.json`` of a case, and for seed 17 the entries, against the runs of the case.

    Every stream, block, step and comparison is there once and finite, with the records of the
    runs. The largest values of seed 17 are those of the entries, which name the same records. It
    measures nothing again, so another number that is too small is not seen.
    """
    case, path = work.case, work.root / work.case_id / "metrics.json"
    metrics = strict_json_loads(path.read_text(encoding="utf-8"))
    names = {"case_id", "fixture_version", "measurements", "reported_only"}
    fits = isinstance(metrics, dict) and metrics.keys() == names
    _require(fits, f"{path}: unsupported structure")
    same = (metrics["case_id"], metrics["fixture_version"]) == (case.case_id, case.fixture_version)
    _require(same, f"{path} is of another case")
    kinds = ("measured", "repeat") if case.calibration else ("measured",)
    expected = [
        _measurement(work, stream, block, step)
        for stream, block in case.streams
        for step in _measured_steps(case, stream)
    ]
    found = [{k: v for k, v in row.items() if k not in kinds} for row in metrics["measurements"]]
    _require(found == expected, f"{path}: not one measurement for each run, repeat propose")
    rows: dict[str, list[dict[str, Any]]] = {}
    for row in metrics["measurements"]:
        name = f"{row['stream']}/{row['block']}"
        rows.setdefault(name, []).append(row)
        for kind in kinds:
            try:
                value = FixtureMetrics(**row[kind])
            except (KeyError, TypeError) as error:
                raise ValueError(f"{path}: {name} has no valid {kind}: {error}") from error
            same = (value.stream, value.boundary) == (
                row["stream"],
                f"{row['block']}/step{row['step']}",
            )
            _require(same, f"{path}: {name} holds a comparison of {value.stream} {value.boundary}")
    listed = {name: _limit_problem(x) for name, x in rows.items() if _limit_problem(x)}
    _require(listed == metrics["reported_only"], "reported_only differs from the measurements")
    if not case.calibration:
        return
    key = work.runs["official/model/0"].record.profile_id, case.fixture_version
    proposed = {
        f"{e.stream}/{e.block}": e for e in entries if (e.profile_id, e.fixture_version) == key
    }
    _require(proposed.keys() == rows.keys() - listed.keys(), "entries and measurements differ")
    for name, entry in proposed.items():
        inputs = [row["input_sha256"] for row in rows[name]]
        _require(inputs == list(entry.inputs), f"{name}: other inputs than the entry")
        for kind, runs in (("official", ("official", "repeat")), ("fp32", ("fp32",))):
            digests = {row["records"][run] for row in rows[name] for run in runs}
            same = digests == set(getattr(entry, f"{kind}_records").values())
            _require(same, f"{name}: the entry names other {kind} runs, repeat propose")
        for kind in ("measured", "repeat"):
            for metric in ("relative_l2", "max_abs_over_rms"):
                value = _largest(rows[name], kind, metric)
                same = value == getattr(entry, f"{kind}_{metric}")
                _require(same, f"{name}: {kind}_{metric} is not the largest measurement")


def seal(
    work: ReleasedCase, dataset: Path, pins: Path, entries: Iterable[ThresholdEntry]
) -> CaseManifest:
    """Link the published files of a complete case into ``dataset`` and pin the whole folder.

    Both are on one file system. A file in ``dataset`` that no case lists is refused.
    """
    names = fixtures.expected_tensors(work.case)
    tensors = {name: x for name, x in work.tensors.items() if name in names}
    manifest = CaseManifest(work.case, work.settings, work.trace, work.runs, tensors)
    check_metrics(work, entries)
    files = {stored.file for stored in tensors.values()} | {f"{work.case_id}/metrics.json"}
    files |= {work.case.image["path"], work.case.waveform["path"]}
    for name in ("image", "waveform"):
        work.source(name)
    for name in sorted(files):
        path = dataset / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        os.link(work.root / name, path)
    text = manifest.to_json(indent=1)
    (dataset / work.case_id / "manifest.json").write_text(text, encoding="utf-8")
    before = fixtures.load_pins(pins if pins.exists() else fixtures.PINS)
    content = fixtures.build_pins(dataset, before["dataset"])
    pins.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _open_work(case_path: Path, seed: int, output: Path, dataset: Path) -> WorkCase:
    fields = strict_json_loads(case_path.read_text(encoding="utf-8"))
    case = FixtureCase(**{**fields, "seed": seed})
    for path in (*output.glob("work/*/case.json"), *dataset.glob("*/manifest.json")):
        content = strict_json_loads(path.read_text(encoding="utf-8"))
        case.check_version(FixtureCase(**content.get("case", content)))
    work = WorkCase(output / "work", case)
    for name, source in (("image", case.image), ("waveform", case.waveform)):
        path = work.root / source["path"]
        if not path.exists():  # it may be a link into the dataset by now
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(case_path.parent / source["path"], path)
        work.source(name)
    return work


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = ("official", "fp32", "gradients", "propose", "seal", "verify")
    parser.add_argument("--stage", required=True, choices=stages)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--case", type=Path)
    parser.add_argument("--seed", type=int, choices=fixtures.ROLES)
    parser.add_argument("--run", choices=("a", "b"), default="a")
    parser.add_argument("--dataset", type=Path, help="default: <output>/dataset")
    parser.add_argument("--min-free-gib", type=float, default=450, help="for run a of seed 17")
    args = parser.parse_args(argv)
    _require(bool(args.output or args.dataset), "expected --output")
    dataset = args.dataset or args.output / "dataset"
    pins, thresholds = fixtures.PINS, THRESHOLDS_PATH
    if args.output:
        pins, thresholds = args.output / pins.name, args.output / thresholds.name
    entries = load_registry(load_profiles(), thresholds) if thresholds.exists() else ()
    if args.stage == "verify":
        for case in fixtures.verify_dataset(dataset, pins=pins):
            check_metrics(case, entries)
        print(f"{dataset}: verified against {pins}")
        return
    _require(None not in (args.output, args.case, args.seed), "expected --output, --case, --seed")
    if args.stage in ("official", "fp32", "gradients"):
        _require(args.weights is not None, "expected --weights")
        name, value = "CUBLAS_WORKSPACE_CONFIG", STRICT_FLAGS["cublas_workspace_config"]
        _require(os.environ.get(name) == value, f"start Python with {name}={value}")
    work = _open_work(args.case, args.seed, args.output, dataset)
    before = set(work.runs)
    if args.stage == "fp32":
        run_fp32(lambda: load_dit(args.weights, "cuda"), work)
    elif args.stage == "gradients":
        run_gradients(lambda: load_dit(args.weights, "cpu"), work)
    elif args.stage == "official":
        free = shutil.disk_usage(args.output).free / 2**30
        enough = free >= args.min_free_gib or args.run == "b" or not work.case.calibration
        _require(enough, f"{free:.0f} GiB free, expected {args.min_free_gib}")
        run = {"a": "official", "b": "repeat"}[args.run]
        run_official(lambda: load_pipeline(args.weights), work, run)
    elif args.stage == "propose":
        metrics, new = measure_case(work)
        work.write("metrics.json", metrics)
        if new:
            save(new, thresholds)
        print(f"{work.case_id}: {len(new)} entries, reported only: {metrics['reported_only']}")
    else:
        manifest = seal(work, dataset, pins, entries)
        print(f"{work.case_id}: identity {manifest.identity_sha256}, manifest {manifest.sha256}")
    peaks = [work.runs[k].record.memory["peak_reserved_gib"] for k in work.runs.keys() - before]
    if peaks:
        print(f"{len(peaks)} new runs, {max(peaks):.2f} GiB reserved at most")


if __name__ == "__main__":
    main()
