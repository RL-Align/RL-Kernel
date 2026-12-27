# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Official runs of LongCat-Video-Avatar 1.6 with the released weights (RFC #1210 row 41).

``released_fixtures.json`` pins one folder of a public dataset, and ``released_runner`` makes it.
A row uses it so, with ``root = download / "<path in the pins>"``::

    case = load_case(root, "ai2v-seed42")           # refuses another prompt, seed or component
    inputs = case.dit_inputs(3)                     # CPU tensors and settings, as the DiT got them
    native = my_dit(**inputs)
    digest = input_sha256(inputs, DIT_LAYOUTS, "dmd")
    official = case.run_tensor("official", "prediction", "model", 3)
    grade(entries, RunTensor(native, run_id, case.case_id, digest), official, ...)

Blocks are named ``blocks.N``. ``official`` and ``repeat`` are two runs as released, and ``fp32`` is
the official code with widened weights on the inputs of ``official``. Seed 17 sets the limits. Seeds
42 and 1337 are held out and have no ``repeat``. ``expected_tensors`` lists what a case holds.

- ``audio_attn.output`` lacks the first latent frame: the pinned block discards that part.
- ``local.block.output`` and ``grad.*`` come from one block alone, on its recorded input. All other
  streams come from a whole DiT call.
- ``noise`` is ``initial_latents`` without its first latent frame, which is the image.
- An FP32 block gets the FP32 timestep embedding and an FP32 DiT the FP32 speech as recorded.

The loader checks the manifest against its pin, and each tensor when it is read. It does not see
whether a caller used the tensors, or an argument of the DiT or block that is not in the digest:
those keep the defaults of the pinned code.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path, PurePosixPath
from typing import Any

import torch
from safetensors.torch import load_file

from rl_engine.validation.cross_config._execution import canonical_fingerprint
from rl_engine.validation.cross_config._json import strict_json_loads
from rl_engine.validation.cross_config.schema import SerializableModel

from .evidence_schema import INPUTS, PHASES, AvatarTrace, TensorRecord, _check_digest
from .reference_runs import check_fp32_run, check_reference_run, check_trace
from .strict_profile import RunRecord, _require_equal, check_memory
from .threshold_registry import RunCheck, RunTensor, _require

SCHEMA = "longcat-video-avatar-1.6.released-fixtures.v1"
PINS = Path(__file__).with_name("released_fixtures.json")
# Another prompt, image, waveform, geometry or list of blocks needs another version.
FIXTURE_VERSION = "longcat-video-avatar-1.6.ai2v-480p.v1"
DOCUMENTS = ("README.md", "LICENSE", "NOTICE")  # the only files that no manifest lists
ROLES = {17: "calibration", 42: "held_out", 1337: "held_out"}
KINDS = {"official": "official", "repeat": "official", "fp32": "fp32"}
STEPS = range(len(PHASES))
SWITCH = (3, 4)  # the last step with DMD and the first one with OPSD

# Layouts of the inputs that input_sha256 covers. None marks a setting that is no tensor.
DIT_LAYOUTS = {
    "hidden_states": "BCTHW",
    "timestep": "BT",
    "encoder_hidden_states": "BNSD",
    "encoder_attention_mask": "BS",
    "audio_embs": "BTWGD",
    "num_cond_latents": None,
}
BLOCK_LAYOUTS = {
    "x": "BSD",
    "text": "BSD",
    "timestep": "BTD",
    "audio": "TSD",
    "output_gradient": "BSD",
    "num_cond_latents": None,
    "latent_shape": None,
    "y_seqlen": None,
}
GRADIENTS = ("grad.x", "grad.text", "grad.timestep", "grad.audio")
OUTPUT_LAYOUTS = {
    "prediction": "BCTHW",
    "x_embedder.output": "BSD",
    "t_embedder.output": "TD",
    "self_attn.output": "BSD",
    "text_attn.output": "BSD",
    "audio_attn.output": "BSD",
    "ffn.output": "BSD",
    "block.output": "BSD",
    "local.block.output": "BSD",
    **{name: BLOCK_LAYOUTS[name.removeprefix("grad.")] for name in GRADIENTS},
}
MODEL_STREAMS = {
    "prediction": "model",
    "x_embedder.output": "x_embedder",
    "t_embedder.output": "t_embedder",
}
BLOCK_STREAMS = tuple(name for name in OUTPUT_LAYOUTS if name not in MODEL_STREAMS)
LOCAL = ("local.block.output", *GRADIENTS)
_SEALED = ("token_ids", "noise", "audio_windows", "sigmas", "initial_rng_state")


def input_sha256(inputs: Mapping[str, Any], layouts: Mapping[str, str | None], adapter: str) -> str:
    """Digest of one DiT or block call: every tensor as passed, the settings and the adapter phase.

    Take it before an FP32 run widens the tensors, and pass the phase that is really on: ``dmd``,
    ``opsd``, ``none``, or ``mix:<weight of DMD>`` such as ``mix:0.5``. The memory layout of a
    tensor does not count, but its dtype and the sign of a zero do. A block call always includes
    the output gradient, also if only ``local.block.output`` is compared.
    """
    known = inputs.keys() == layouts.keys()
    _require(known, f"expected the inputs {sorted(layouts)}, got {sorted(inputs)}")
    records, settings = {}, {}
    for role, layout in layouts.items():
        value = inputs[role]
        if layout is None:
            settings[role] = _setting(role, value)
        else:
            _require(isinstance(value, torch.Tensor), f"{role}: expected a tensor, got {value!r}")
            records[role] = TensorRecord.capture(value, layout, role=role)
    return _input_digest(records, settings, adapter)


def _setting(name: str, value: Any) -> int | list[int]:
    values = list(value) if isinstance(value, (list, tuple)) else [value]
    _require(bool(values) and all(type(x) is int for x in values), f"{name}: got {value!r}")
    return values if isinstance(value, (list, tuple)) else value


def _input_digest(records: Mapping[str, TensorRecord], settings: Any, adapter: str) -> str:
    mix = re.fullmatch(r"mix:(0\.[0-9]+)", str(adapter))
    known = adapter in ("dmd", "opsd", "none") or (mix and repr(float(mix[1])) == mix[1] != "0.0")
    _require(bool(known), f"unknown adapter phase {adapter!r}")
    tensors = {role: record.to_dict() for role, record in records.items()}
    return canonical_fingerprint({"adapter": adapter, "settings": settings, "tensors": tensors})


def _check_path(path: Any) -> None:
    parts = PurePosixPath(path).parts if isinstance(path, str) else ()
    inside = bool(parts) and parts[0] != "/" and ".." not in parts
    _require(inside, f"expected a path inside the dataset, got {path!r}")


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class FixtureCase(SerializableModel):
    """The inputs of one official run. ``image`` and ``waveform`` are ``{"path", "sha256"}``.

    Paths are relative to the dataset. The waveform is isolated speech, mono at 16 kHz.
    """

    seed: int
    prompt: str
    image: Mapping[str, str]
    waveform: Mapping[str, str]
    fixture_version: str = FIXTURE_VERSION
    depth: int = 48
    blocks: Sequence[int] = (0, 12, 24, 36, 47)
    height: int = 480
    width: int = 832
    num_frames: int = 93
    max_sequence_length: int = 512

    def __post_init__(self) -> None:
        _require(type(self.seed) is int and self.seed in ROLES, f"unknown seed {self.seed!r}")
        for text in (self.prompt, self.fixture_version):
            _require(isinstance(text, str) and bool(text.strip()), "expected a prompt and version")
        for source in (self.image, self.waveform):
            _require(set(source) == {"path", "sha256"}, "expected path and sha256 of a source")
            _check_path(source["path"])
            _check_digest(source["sha256"])
        object.__setattr__(self, "blocks", tuple(self.blocks))
        sizes = self.depth, self.height, self.width, self.num_frames, self.max_sequence_length
        whole = all(type(n) is int and n > 0 for n in sizes)
        _require(whole, f"expected positive sizes, got {sizes}")
        fits = self.height % 16 == self.width % 16 == 0 and self.num_frames % 4 == 1
        _require(fits, "height and width are multiples of 16, num_frames is 4n + 1")
        ordered = list(self.blocks) == [i for i in range(self.depth) if i in self.blocks]
        _require(ordered and bool(self.blocks), f"expected ordered blocks below {self.depth}")
        released = (*sizes, self.blocks) == (48, 480, 832, 93, 512, (0, 12, 24, 36, 47))
        same = released or self.fixture_version != FIXTURE_VERSION
        _require(same, f"another geometry or list of blocks is not {FIXTURE_VERSION}")

    @property
    def case_id(self) -> str:
        return f"ai2v-seed{self.seed}"

    @property
    def calibration(self) -> bool:
        return ROLES[self.seed] == "calibration"

    @property
    def latent_shape(self) -> tuple[int, ...]:
        return 1, 16, (self.num_frames - 1) // 4 + 1, self.height // 8, self.width // 8

    def check_shapes(self, latents: Sequence[int], tokens: Sequence[int]) -> None:
        """The pipeline takes the size from the image, so another image can change it."""
        _require(latents == self.latent_shape, f"latents {latents}, not {self.latent_shape}")
        _require(tokens == (1, self.max_sequence_length), f"prompt of {tokens} tokens")

    def check_version(self, other: FixtureCase) -> None:
        """Only the seed may differ between the cases of a dataset."""
        names = [x.name for x in fields(self) if getattr(self, x.name) != getattr(other, x.name)]
        same = names in ([], ["seed"])
        _require(same, f"{self.case_id} differs in {names} from {other.case_id} in this dataset")

    @property
    def block_names(self) -> tuple[str, ...]:
        return tuple(f"blocks.{i}" for i in self.blocks)

    @property
    def runs(self) -> tuple[str, ...]:
        return tuple(run for run in KINDS if self.calibration or run != "repeat")

    @property
    def block_steps(self) -> Sequence[int]:
        """Steps whose block inputs are published and replayed."""
        return STEPS if self.calibration else SWITCH

    @property
    def streams(self) -> list[tuple[str, str]]:
        """Every stream and block that gets a limit."""
        blocks = [(stream, block) for block in self.block_names for stream in BLOCK_STREAMS]
        return [*MODEL_STREAMS.items(), *blocks]


def expected_runs(case: FixtureCase) -> set[str]:
    """One run for each DiT call, and one for each block with its backward."""
    calls = [("model", step) for step in STEPS]
    calls += [(block, step) for block in case.block_names for step in case.block_steps]
    return {f"{run}/{part}/{step}" for run in case.runs for part, step in calls}


def run_key(run: str, stream: str, block: str, step: int) -> str:
    return f"{run}/{block if stream in LOCAL else 'model'}/{step}"


def _published(case: FixtureCase, run: str, stream: str, step: int) -> bool:
    if stream in ("prediction", "t_embedder.output"):
        return True
    if stream == "block.output":
        return step in case.block_steps
    if run == "repeat" or step not in SWITCH:
        return False
    return case.calibration or run == "official" or stream in LOCAL


def expected_tensors(case: FixtureCase) -> set[str]:
    """The names of all published tensors of a case."""
    names = {*INPUTS, "token_ids", "noise", *(f"next_latents.{i}" for i in STEPS)}
    calls = [("model", DIT_LAYOUTS, STEPS)]
    calls += [(block, BLOCK_LAYOUTS, case.block_steps) for block in case.block_names]
    for part, layouts, steps in calls:
        roles = [role for role, layout in layouts.items() if layout is not None]
        names |= {f"inputs/{role}/{part}/{step}" for role in roles for step in steps}
    for stream, block in case.streams:
        for run in case.runs:
            steps = [step for step in STEPS if _published(case, run, stream, step)]
            names |= {f"{run}/{stream}/{block}/{step}" for step in steps}
    return names


@dataclass(frozen=True)
class FixtureRun(SerializableModel):
    """One recorded call. Its key is ``<run>/<model or block>/<step>``."""

    adapter: str
    input_sha256: str
    record: RunRecord

    @classmethod
    def from_dict(cls, item: Mapping[str, Any]) -> FixtureRun:
        return cls(**{**item, "record": RunRecord(**item["record"])})


@dataclass(frozen=True)
class StoredTensor(SerializableModel):
    """Tensors with equal content share one file."""

    record: TensorRecord
    file: str

    def __post_init__(self) -> None:
        _check_path(self.file)

    @classmethod
    def from_dict(cls, item: Mapping[str, Any]) -> StoredTensor:
        record = {**item["record"], "shape": tuple(item["record"]["shape"])}
        return cls(**{**item, "record": TensorRecord(**record)})


def check_run(key: str, run: FixtureRun, depth: int) -> RunCheck:
    """Check the record of one run, and its adapter phase against its step."""
    kind, part, step = key.split("/")
    phase = PHASES[int(step)]
    _require(run.adapter == phase, f"{key}: adapter {run.adapter!r}, but step {step} has {phase}")
    check_memory(run.record.memory)
    if KINDS[kind] == "fp32":
        return check_fp32_run(run.record)
    # Self-attention of the first frame and of the others, speech attention, and packed text.
    calls = {"_flash_attn": 3, "_flash_attn_varlen": 1}
    required = {f"flash_attn::{name}_forward": n for name, n in calls.items()}
    if part == "model":
        required = {route: depth * n for route, n in required.items()}
    else:
        required |= {f"flash_attn::{k}_backward[nondeterministic]": n for k, n in calls.items()}
    return check_reference_run(run.record, run.record.profile_id, required=required)


def check_runs(runs: Mapping[str, FixtureRun], depth: int) -> None:
    """Require separate runs on one card, with the same inputs per call and flags per kind."""
    first: dict[tuple[str, ...], Any] = {}
    seen: dict[str, str] = {}
    for key, run in runs.items():
        check_run(key, run, depth)
        kind, call = key.split("/", 1)
        for value in (run.record.run_id, run.record.digest):
            _require(value not in seen, f"{key} and {seen.get(value)} have the same record")
            seen[value] = key
        digest = first.setdefault(("inputs", call), run.input_sha256)
        _require(digest == run.input_sha256, f"{key}: other inputs than another run of this call")
        same = {"profile_id": run.record.profile_id, **run.record.identity}
        _require_equal(key, same, first.setdefault(("card",), same))
        _require_equal(
            f"{key}: flags",
            run.record.flags,
            first.setdefault(("flags", KINDS[kind]), run.record.flags),
        )


@dataclass(frozen=True)
class CaseManifest(SerializableModel):
    """The complete list of runs and tensors of one case. An incomplete one cannot be built."""

    case: FixtureCase
    settings: Mapping[str, Mapping[str, Any]]  # of the DiT calls and of the block calls
    trace: AvatarTrace
    runs: Mapping[str, FixtureRun]
    tensors: Mapping[str, StoredTensor]

    def __post_init__(self) -> None:
        for what, found, expected in (
            ("runs", self.runs.keys(), expected_runs(self.case)),
            ("tensors", self.tensors.keys(), expected_tensors(self.case)),
        ):
            missing, other = sorted(expected - found), sorted(found - expected)
            _require(not missing, f"{what}: {len(missing)} missing, first {missing[:1]}")
            _require(not other, f"{what}: {len(other)} unexpected, first {other[:1]}")
        check_runs(self.runs, self.case.depth)
        self._check_inputs()
        self._check_trace()
        files: dict[str, str] = {}
        for name, stored in self.tensors.items():
            digest = files.setdefault(stored.file, stored.record.sha256)
            _require(digest == stored.record.sha256, f"{name}: {stored.file} is listed twice")
            wide = not name.startswith("fp32/") or stored.record.dtype == "torch.float32"
            _require(wide, f"{name} is {stored.record.dtype}")

    def _check_inputs(self) -> None:
        for key, run in self.runs.items():
            _, part, step = key.split("/")
            layouts = DIT_LAYOUTS if part == "model" else BLOCK_LAYOUTS
            records = {
                role: self.tensors[f"inputs/{role}/{part}/{step}"].record
                for role, layout in layouts.items()
                if layout is not None
            }
            settings = self.settings["model" if part == "model" else "block"]
            digest = _input_digest(records, dict(settings), run.adapter)
            _require(digest == run.input_sha256, f"{key}: the stored inputs are of another call")
        for block in self.case.block_names:
            names = [f"inputs/output_gradient/{block}/{i}" for i in self.case.block_steps]
            one = len({self.tensors[name].record.sha256 for name in names}) == 1
            _require(one, f"{block}: more than one output gradient")

    def _check_trace(self) -> None:
        records = {name: getattr(self.trace, name) for name in INPUTS}
        for step in self.trace.steps:
            records[f"next_latents.{step.index}"] = step.next_latents
            records[f"official/prediction/model/{step.index}"] = step.prediction
            run = self.runs[f"official/model/{step.index}"]
            check_trace(run.record, self.trace.profile)
        for name, record in records.items():
            _require(self.tensors[name].record == record, f"{name} differs from the trace")
        latents, mask = self.trace.initial_latents, self.trace.prompt_attention_mask
        self.case.check_shapes(latents.shape, mask.shape)

    @property
    def identity_sha256(self) -> str:
        """Digest of what goes into a run. Two runs of one case have the same.

        Prompt embeddings, speech features and the image latent are results, so they are left out.
        """
        profile = self.trace.profile
        return canonical_fingerprint(
            {
                "case": self.case.to_dict(),
                "checkpoint": profile.checkpoint_sha256,
                "code": profile.code_revision,
                "scheduler": profile.scheduler_sha256,
                "tensors": {name: self.tensors[name].record.sha256 for name in _SEALED},
            }
        )

    @property
    def sha256(self) -> str:
        return canonical_fingerprint(self._payload())

    def _payload(self) -> dict[str, Any]:
        return {"schema": SCHEMA, **self.to_dict(), "trace": json.loads(self.trace.to_json())}

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self._payload(), sort_keys=True, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> CaseManifest:
        payload = strict_json_loads(text)
        try:
            _require(payload.pop("schema") == SCHEMA, "unsupported manifest schema")
            return cls(
                case=FixtureCase(**payload.pop("case")),
                trace=AvatarTrace.from_json(json.dumps(payload.pop("trace"))),
                runs={k: FixtureRun.from_dict(v) for k, v in payload.pop("runs").items()},
                tensors={k: StoredTensor.from_dict(v) for k, v in payload.pop("tensors").items()},
                **payload,
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"invalid manifest structure: {exc!r}") from exc


@dataclass
class ReleasedCase:
    """Reads the tensors of one case. Each file is checked against its record when it is read."""

    root: Path
    case: FixtureCase
    settings: Mapping[str, Mapping[str, Any]]
    trace: AvatarTrace | None
    runs: dict[str, FixtureRun]
    tensors: dict[str, StoredTensor]

    @property
    def case_id(self) -> str:
        return self.case.case_id

    def tensor(self, name: str) -> torch.Tensor:
        """Read one tensor, for example ``prompt_embeds``, ``next_latents.3`` or ``token_ids``."""
        _require(name in self.tensors, f"{self.case_id} has no tensor {name!r}")
        stored = self.tensors[name]
        content = load_file(self.root / stored.file)
        _require(set(content) == {"tensor"}, f"{stored.file}: expected one tensor")
        value, record = content["tensor"], stored.record
        fits = len(record.shape) == value.ndim
        found = TensorRecord.capture(value, record.layout, role=record.role) if fits else None
        _require(found == record, f"{name}: {stored.file} differs from the manifest")
        return value

    def source(self, name: str) -> str | Path:
        """Return the prompt, or the path of the ``image`` or ``waveform`` file."""
        if name == "prompt":
            return self.case.prompt
        source = {"image": self.case.image, "waveform": self.case.waveform}[name]
        path = self.root / source["path"]
        _require(_file_sha256(path) == source["sha256"], f"{path}: SHA-256 mismatch")
        return path

    def _inputs(self, layouts: Mapping[str, str | None], part: str, step: int) -> dict[str, Any]:
        settings = self.settings["model" if part == "model" else "block"]
        return {
            role: settings[role] if layout is None else self.tensor(f"inputs/{role}/{part}/{step}")
            for role, layout in layouts.items()
        }

    def dit_inputs(self, step: int) -> dict[str, Any]:
        """The arguments of one DiT call, by the names of the pinned code."""
        return self._inputs(DIT_LAYOUTS, "model", step)

    def block_inputs(self, block: str, step: int) -> dict[str, Any]:
        """The inputs of one block. Add ``output_gradient`` before ``input_sha256``."""
        layouts = {k: v for k, v in BLOCK_LAYOUTS.items() if k != "output_gradient"}
        return self._inputs(layouts, block, step)

    def output_gradient(self, block: str) -> torch.Tensor:
        return self.tensor(f"inputs/output_gradient/{block}/{SWITCH[0]}")

    def run_tensor(self, run: str, stream: str, block: str, step: int) -> RunTensor:
        """One tensor of a run whose record passes the check of row 08."""
        name, key = f"{run}/{stream}/{block}/{step}", run_key(run, stream, block, step)
        _require(name in self.tensors and key in self.runs, f"{self.case_id} has no {name!r}")
        found = self.runs[key]
        check = check_run(key, found, self.case.depth)
        return RunTensor(
            self.tensor(name), found.record.run_id, self.case_id, found.input_sha256, check
        )

    def verify(self) -> None:
        """Read every tensor and source."""
        for name in self.tensors:
            self.tensor(name)
        for name in ("image", "waveform"):
            self.source(name)
        same = torch.equal(self.tensor("initial_latents")[:, :, 1:], self.tensor("noise"))
        _require(same, "the noise is not the one of the initial latents")


def load_pins(path: Path = PINS) -> dict[str, Any]:
    """Read the pins. The cases may still be incomplete: ``verify_dataset`` asks for all three."""
    pins = strict_json_loads(path.read_text(encoding="utf-8"))
    names = {"schema", "dataset", "cases", "files"}
    fits = isinstance(pins, dict) and pins.keys() == names and pins["schema"] == SCHEMA
    _require(fits, f"{path.name}: unsupported structure")
    where = pins["dataset"]
    fits = isinstance(where, dict) and where.keys() == {"repo_id", "revision", "path"}
    _require(fits, f"{path.name}: unsupported structure of the dataset")
    _check_path(where["path"])
    known = [f"ai2v-seed{seed}" for seed in ROLES]
    for case_id, pin in pins["cases"].items():
        _require(case_id in known, f"unexpected case {case_id!r}, expected one of {known}")
        fits = pin.keys() == {"identity_sha256", "manifest_sha256"}
        _require(fits, f"{case_id}: unsupported structure")
        for digest in pin.values():
            _check_digest(digest)
    return pins


def load_case(root: Path, case_id: str, *, pins: Path = PINS) -> ReleasedCase:
    """Load one case from a copy of the pinned folder, and refuse one that differs from its pin.

    No tensor is read here, so files that were not downloaded are found only when they are used.
    """
    cases = load_pins(pins)["cases"]
    known = f"pinned: {sorted(cases)}" if cases else "no case is pinned yet"
    _require(case_id in cases, f"unknown case {case_id!r}, {known}")
    text = (Path(root) / case_id / "manifest.json").read_text(encoding="utf-8")
    manifest, pin = CaseManifest.from_json(text), cases[case_id]
    _require(manifest.case.case_id == case_id, f"{case_id} holds {manifest.case.case_id}")
    same = manifest.identity_sha256 == pin["identity_sha256"]
    _require(same, f"{case_id}: another prompt, source, seed, component or code than pinned")
    _require(manifest.sha256 == pin["manifest_sha256"], f"{case_id}: the manifest was changed")
    return ReleasedCase(
        Path(root),
        manifest.case,
        manifest.settings,
        manifest.trace,
        dict(manifest.runs),
        dict(manifest.tensors),
    )


def _dataset_files(root: Path) -> Iterator[str]:
    """All files but the hidden ones, which Hugging Face adds."""
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root)
        if path.is_file() and not any(part.startswith(".") for part in name.parts):
            yield name.as_posix()


def build_pins(root: Path, dataset: Mapping[str, Any]) -> dict[str, Any]:
    """Pin all cases and files of a folder. Refuse a file that is neither of a case nor known."""
    cases, listed = {}, set(DOCUMENTS)
    for path in sorted(root.glob("*/manifest.json")):
        manifest = CaseManifest.from_json(path.read_text(encoding="utf-8"))
        case = manifest.case
        listed |= {f"{case.case_id}/{name}.json" for name in ("manifest", "metrics")}
        listed |= {case.image["path"], case.waveform["path"]}
        listed |= {stored.file for stored in manifest.tensors.values()}
        cases[case.case_id] = {
            "identity_sha256": manifest.identity_sha256,
            "manifest_sha256": manifest.sha256,
        }
    names = list(_dataset_files(root))
    other = [name for name in names if name not in listed]
    _require(not other, f"{root}: no manifest lists {other[:3]}, remove them")
    files = {name: _file_sha256(root / name) for name in names}
    return {"schema": SCHEMA, "dataset": dict(dataset), "cases": cases, "files": files}


def verify_dataset(root: Path, *, pins: Path = PINS) -> list[ReleasedCase]:
    """Check a complete copy: the three cases, the list of files, every file and every tensor.

    The cases differ only in the seed, and come from one checkpoint, code and scheduler.
    ``root`` is the pinned folder. In a download by ``hf download --local-dir`` the revision of each
    file is checked too. For a copy at another path only the content is checked.
    """
    pinned = load_pins(pins)
    revision, folder = pinned["dataset"]["revision"], PurePosixPath(pinned["dataset"]["path"])
    full, depth = Path(root).resolve(), len(folder.parts)
    downloaded = full.parts[-depth:] == folder.parts
    ids = {f"ai2v-seed{seed}" for seed in ROLES}
    _require(pinned["cases"].keys() == ids, f"expected the cases {sorted(ids)}")
    found, listed = set(_dataset_files(root)), pinned["files"].keys()
    _require(found == listed, f"missing or not in the list: {sorted(found ^ listed)[:3]}")
    for name, digest in pinned["files"].items():
        _require(_file_sha256(root / name) == digest, f"{name}: SHA-256 mismatch")
        if downloaded:  # the notes of the hub are at the root of the download
            notes = full.parents[depth - 1] / ".cache/huggingface/download"
            note = notes / folder / f"{name}.metadata"
            other = note.read_text().split()[0] if note.exists() else revision
            _require(other == revision, f"{name} is of revision {other}")
    cases = [load_case(root, f"ai2v-seed{seed}", pins=pins) for seed in ROLES]
    for case in cases:
        case.case.check_version(cases[0].case)
        for name in ("checkpoint_sha256", "code_revision", "scheduler_sha256"):
            same = getattr(case.trace.profile, name) == getattr(cases[0].trace.profile, name)
            _require(same, f"{case.case_id} has another {name} than {cases[0].case_id}")
    for case in cases:
        case.verify()
    return cases
