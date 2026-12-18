# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Launch AReaL with RL-Kernel routes, without modifying AReaL.

AReaL reads its configuration from one YAML file, and its local scheduler starts
training workers from ``SchedulingSpec.cmd`` while SPMD launchers forward
``SchedulingSpec.env_vars`` and native builds expose ``numerics_backend`` hooks.
This wrapper therefore copies the user's configuration, delegates attachment to
the selected :class:`~rl_engine.integrations.orchestrators.areal.injection.InjectionStrategy`
strategy, and records the integration settings in a JSON file next to it.  The
original file is never modified, and unrelated keys -- schedules,
hyperparameters, dataset paths -- are preserved.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence
from uuid import uuid4

import yaml
from omegaconf import OmegaConf

from rl_engine.integrations.orchestrators.areal import topology
from rl_engine.integrations.orchestrators.areal.bootstrap import CONFIG_ENV
from rl_engine.integrations.orchestrators.areal.config import (
    CANONICAL_TP_FIELD,
    CANONICAL_VOCAB_FIELD,
    MODE_FIELD,
    MODES,
    PADDED_VOCAB_ENV,
    READBACK_ENV,
    READBACK_FIELD,
    REAL_VOCAB_ENV,
    REAL_VOCAB_FIELD,
    ArealConfig,
    _resolve_readback_dir,
    check_vocab_layout,
)
from rl_engine.integrations.orchestrators.areal.injection import (
    DEFAULT_LAUNCHER_MODULE,
    SINGLE_CONTROLLER_SCHEDULER,
)
from rl_engine.integrations.orchestrators.areal.injection import (  # noqa: F401
    SITECUSTOMIZE_NAME as SITECUSTOMIZE_NAME,
)
from rl_engine.integrations.orchestrators.areal.injection import (  # noqa: F401
    SITECUSTOMIZE_SOURCE as SITECUSTOMIZE_SOURCE,
)
from rl_engine.integrations.orchestrators.areal.injection import (
    STRATEGIES,
    TRAINING_ROLES,
    clean_off_env_vars,
    select_injection,
)
from rl_engine.integrations.orchestrators.areal.install import (
    EXPORTED_ENVIRON,
    export_rollout_environment,
)
from rl_engine.integrations.orchestrators.areal.preflight import validate_output_paths
from rl_engine.integrations.orchestrators.areal.verify import check_directory
from rl_engine.runtime.plan import Implementation

logger = logging.getLogger(__name__)

#: Written into the worker's JSON so a run records the mechanism that produced it.
INJECTION_FIELD = "rl_kernel_areal_injection"

#: Config file the workers read; placed beside the generated YAML.
CONFIG_FILE_NAME = "rlk-areal-config.json"
CONFIG_YAML_NAME = "areal-rlk.yaml"
_PROVENANCE_FIELD = "rl_kernel_areal_provenance"
_PROVENANCE_BY_OUTPUT = "provenance_by_output"


@dataclass(frozen=True)
class LaunchPlan:
    """Everything the wrapper decided, so the caller can print or run it."""

    config_path: Path
    yaml_path: Path
    command: list[str]
    rewritten_roles: tuple[str, ...]
    environment: Mapping[str, str]
    mode: str
    injection: str
    canonical_tp: int | None = None
    canonical_vocab_size: int | None = None
    real_vocab_size: int | None = None
    expected_routes: tuple[str, ...] = ()

    def describe(self) -> str:
        lines = [
            f"mode:    {self.mode}",
            f"inject:  {self.injection}",
            f"config:  {self.config_path}",
            f"yaml:    {self.yaml_path}",
            f"roles:   {', '.join(self.rewritten_roles) or '(none)'}",
            "command: " + " ".join(self.command),
            "env:     "
            + " ".join(f"{key}={value}" for key, value in sorted(self.environment.items())),
        ]
        if self.canonical_tp is not None:
            lines.append(f"tree:    canonical TP={self.canonical_tp}")
        if self.canonical_vocab_size is not None:
            lines.append(f"vocab:   canonical padded vocab={self.canonical_vocab_size}")
        if self.real_vocab_size is not None:
            lines.append(f"real:    real vocab={self.real_vocab_size}")
        return "\n".join(lines)


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m rl_engine.integrations.orchestrators.areal.launch",
        description="Launch an AReaL run with RL-Kernel routes installed in its workers.",
    )
    parser.add_argument("--areal-config", required=True, help="AReaL YAML configuration to copy")
    parser.add_argument(
        "--script",
        default=None,
        help="Optional AReaL training script argument (e.g. examples/math/gsm8k_rl.py)",
    )
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument(
        "--readback-dir",
        default=None,
        help="Fresh absolute directory for execution records (required by observe)",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Where the generated YAML and config JSON go (default: a new temporary directory)",
    )
    parser.add_argument("--output", type=Path, help="Path for the generated AReaL YAML")
    parser.add_argument(
        "--launcher",
        default=DEFAULT_LAUNCHER_MODULE,
        help=(
            "Advanced: SPMD launcher module used by env/native strategies "
            f"(default: {DEFAULT_LAUNCHER_MODULE}). Ignored when scheduler.type=local."
        ),
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Interpreter for the worker command (default: this interpreter)",
    )
    parser.add_argument(
        "--injection",
        default="auto",
        choices=STRATEGIES,
        help=(
            "How to attach RL-Kernel to AReaL (default: auto; resolves to cmd for "
            "scheduler.type=local and env for SPMD launchers)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the files and print the plan without starting AReaL",
    )
    parser.add_argument(
        "--canonical-tp",
        type=int,
        default=None,
        help=(
            "Advanced: fix one canonical reduction tree for a run whose training and "
            "rollout TP differ (a common multiple of both, with power-of-two chunks). "
            "Without it, strict refuses that layout until issue #872 task 23 qualifies it"
        ),
    )
    parser.add_argument(
        "--canonical-vocab-size",
        type=int,
        default=None,
        help=(
            "Canonical padded vocabulary, required in strict mode unless supplied by "
            f"{topology.CANONICAL_VOCAB_ENV}"
        ),
    )
    parser.add_argument(
        "--real-vocab-size",
        type=int,
        default=None,
        help=(
            "Real (unpadded) vocabulary size, required in strict mode unless supplied by "
            f"{REAL_VOCAB_ENV} or local actor.path/config.json"
        ),
    )
    return parser.parse_args(list(argv))


def _work_directory(work_dir: Path | None, readback_dir: str | None) -> tuple[Path, bool]:
    """Where the generated YAML and config JSON live.

    Keeping them beside the readbacks means a finished run still carries the exact
    configuration it was launched with -- the run manifest of issue #872 task 9
    needs that, and a temporary directory loses it.
    """
    if work_dir is not None:
        return Path(work_dir), False
    if readback_dir:
        readback = Path(readback_dir)
        return readback.parent / f"{readback.name}-generated", False
    logger.warning(
        "no --work-dir and no --readback-dir: generated files land in a temporary "
        "directory and will not be kept with the run"
    )
    return Path(tempfile.gettempdir()).resolve() / f"rlk-areal-{uuid4().hex}", True


def prepare(
    *,
    areal_config: Path,
    mode: str,
    readback_dir: str | None = None,
    work_dir: Path | None = None,
    output: Path | None = None,
    python: str = sys.executable,
    script: str | None = None,
    launcher: str = DEFAULT_LAUNCHER_MODULE,
    injection: str = "auto",
    canonical_tp: int | None = None,
    canonical_vocab_size: int | None = None,
    real_vocab_size: int | None = None,
) -> LaunchPlan:
    """Write the generated configuration and return the command to run it."""
    explicit_directories = []
    if work_dir is not None:
        explicit_directories.append(("--work-dir", Path(work_dir)))
    if readback_dir and readback_dir.strip():
        explicit_directories.append(("--readback-dir", Path(readback_dir.strip())))
    validate_output_paths(
        inputs=(areal_config,),
        outputs=[("--output", output)] if output is not None else [],
        directories=explicit_directories,
    )
    source = areal_config.read_bytes()
    original = yaml.safe_load(source)
    if not isinstance(original, dict):
        raise SystemExit(f"{areal_config} must contain a YAML mapping")
    provenance, sidecars = _load_provenance(areal_config, source, original)
    provenance = provenance or {}
    protected_inputs = (areal_config, *sorted(sidecars))
    if sidecars and output is not None:
        validate_output_paths(inputs=protected_inputs, outputs=[("--output", output)])

    _, ref = topology.resolve_reference_chain(original, original.get("ref"), allow_unresolved=True)
    _, actor = topology.resolve_reference_chain(
        original, original.get("actor"), allow_unresolved=True
    )
    if (
        isinstance(ref, Mapping)
        and ref.get("megatron") == "${actor.megatron}"
        and isinstance(actor, Mapping)
        and "megatron" not in actor
    ):
        original["actor"] = {**actor, "megatron": {}}
    resolved = OmegaConf.create(original)
    effective_readback = None
    if mode != "off":
        effective_readback = _resolve_readback_dir(
            readback_dir if readback_dir is not None else os.getenv(READBACK_ENV)
        )
        if effective_readback and not readback_dir:
            explicit_directories.append(("--readback-dir", Path(effective_readback)))
    try:
        scheduler_type = topology.resolve_scheduler_type(resolved)
    except topology.ParallelismError as error:
        raise SystemExit(f"{areal_config}: {error}") from error

    strategy = select_injection(injection, scheduler_type=scheduler_type)
    strategy.validate_scheduler(areal_config, scheduler_type)
    additional = strategy.prepare_artifacts()
    temporary_directory = False
    if output is None:
        work_path, temporary_directory = _work_directory(work_dir, effective_readback)
        output_path = work_path / CONFIG_YAML_NAME
    else:
        output_path = output
    artifacts = generated_paths(output_path, default_output=output is None, additional=additional)
    validate_output_paths(
        inputs=protected_inputs, outputs=list(artifacts.items()), directories=explicit_directories
    )
    yaml_path = artifacts["--output"]
    config_path = artifacts["runtime JSON"]
    lock_path = artifacts["runtime lock"]
    directory = yaml_path.parent
    if effective_readback:
        _check_readback_directory(Path(effective_readback))

    if mode == "strict":
        try:
            actor_backend = topology.select_leaf(resolved, "actor.backend")
        except topology.ParallelismError as error:
            raise SystemExit(f"{areal_config}: {error}") from error
        if (
            not isinstance(actor_backend, str)
            or actor_backend.partition(":")[0].partition("[")[0] != "megatron"
        ):
            raise SystemExit(f"{areal_config}: strict injection requires a Megatron actor backend")

    canonical_tp, canonical_vocab_size, resolved_real_vocab = _canonical_layout(
        areal_config,
        resolved,
        mode=mode,
        canonical_tp=canonical_tp,
        canonical_vocab_size=canonical_vocab_size,
        real_vocab_size=real_vocab_size,
    )

    settings: dict[str, Any] = {MODE_FIELD: mode}
    if readback_dir is not None:
        settings[READBACK_FIELD] = readback_dir
    if canonical_tp is not None:
        settings[CANONICAL_TP_FIELD] = canonical_tp
    if canonical_vocab_size is not None:
        settings[CANONICAL_VOCAB_FIELD] = canonical_vocab_size
    if resolved_real_vocab is not None:
        settings[REAL_VOCAB_FIELD] = resolved_real_vocab
    config = ArealConfig.from_mapping(settings)
    rewritten, roles = strategy.rewrite(
        original, config=config, python=python, config_path=config_path, provenance=provenance
    )
    strategy.validate_rewrite(areal_config, config, roles)

    launch_kwargs: dict[str, Any] = {
        "python": python,
        "script": script,
        "yaml_path": yaml_path,
        "scheduler_type": scheduler_type,
    }
    if launcher != DEFAULT_LAUNCHER_MODULE:
        launch_kwargs["launcher"] = launcher
    command = strategy.launch_command(**launch_kwargs)
    rendered = yaml.safe_dump(rewritten, sort_keys=False, width=1_000_000).encode("utf-8")
    payload = {
        **config.to_numerics_options(),
        INJECTION_FIELD: strategy.name,
        _PROVENANCE_FIELD: {
            **_yaml_identity(yaml_path, rendered),
            **provenance,
        },
    }
    if temporary_directory:
        directory.mkdir(mode=0o700)
    else:
        directory.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX)
            except BlockingIOError:
                # Some shared filesystems report contention even for a blocking flock.
                time.sleep(0.02)
            else:
                break
        for label, (_, content) in additional.items():
            _write_artifact(artifacts[label], content)
        _write_artifact(config_path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
        _write_artifact(yaml_path, rendered)

    # The rollout side is configured through the launcher's own environment:
    # AReaL starts vLLM servers with ``os.environ.copy()`` of this process, while
    # training workers read the JSON above. Only variables a consumer reads belong
    # here: the mode rides on the plan, not on RL_KERNEL_AREAL_MODE.
    environment: dict[str, str] = {}
    if config.enabled and config.readback_dir:
        environment["RL_KERNEL_READBACK_DIR"] = config.readback_dir
    environment.update(export_rollout_environment(config))

    return LaunchPlan(
        config_path=config_path,
        yaml_path=yaml_path,
        command=command,
        rewritten_roles=roles,
        environment=environment,
        mode=config.mode,
        injection=strategy.name,
        canonical_tp=config.canonical_tp,
        canonical_vocab_size=config.canonical_vocab_size,
        real_vocab_size=config.real_vocab_size,
        expected_routes=tuple(
            module
            for module, case in config.plan.cases.items()
            if Implementation.RL_KERNEL in (case.training, case.rollout)
        ),
    )


def strategy_artifacts(areal_config: Path, injection: str) -> dict[str, tuple[str, bytes]]:
    """Describe additional files for acceptance preflight."""
    scheduler_type: str | None = SINGLE_CONTROLLER_SCHEDULER
    try:
        document = yaml.safe_load(areal_config.read_bytes())
        if isinstance(document, dict):
            resolved = OmegaConf.create(document)
            scheduler_type = topology.resolve_scheduler_type(resolved)
    except (OSError, ValueError, SystemExit, yaml.YAMLError):
        pass
    return select_injection(injection, scheduler_type=scheduler_type).prepare_artifacts()


def generated_paths(
    output: Path, *, default_output: bool, additional: Mapping[str, tuple[str, bytes]]
) -> dict[str, Path]:
    """Name the launch artifacts, retaining the shared sidecar for its original YAML."""
    yaml_path = output.resolve()
    config_path = _output_sidecar(yaml_path)
    if default_output and not config_path.exists():
        shared = yaml_path.parent / CONFIG_FILE_NAME
        if not shared.exists() or (
            shared.is_file() and set(_read_sidecar_outputs(shared)) == {yaml_path.name}
        ):
            config_path = shared
    paths = {
        "--output": yaml_path,
        "runtime JSON": config_path,
        "runtime lock": config_path.with_suffix(".lock"),
    }
    paths.update({label: yaml_path.parent / name for label, (name, _) in additional.items()})
    return paths


def _output_sidecar(path: Path) -> Path:
    return path.with_name(f"{path.name}.{CONFIG_FILE_NAME}")


def _yaml_identity(path: Path, source: bytes) -> dict[str, str]:
    return {"yaml_path": str(path.resolve()), "sha256": hashlib.sha256(source).hexdigest()}


def _output_provenance(provenance: dict[str, Any]) -> dict[str, Any]:
    return {
        "yaml_path": provenance["yaml_path"],
        "yaml_sha256": provenance["sha256"],
        "restoration": {
            key: value for key, value in provenance.items() if key not in ("yaml_path", "sha256")
        },
    }


def _read_sidecar_outputs(sidecar: Path) -> dict[str, Any]:
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    provenance = payload.get(_PROVENANCE_FIELD)
    if not isinstance(provenance, dict):
        return {}
    by_output = provenance.get(_PROVENANCE_BY_OUTPUT)
    if isinstance(by_output, dict):
        return by_output
    if isinstance(provenance.get("yaml_path"), str) and isinstance(provenance.get("sha256"), str):
        return {Path(provenance["yaml_path"]).name: _output_provenance(provenance)}
    return {}


def _write_artifact(path: Path, content: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    stream = temporary.open("xb")
    try:
        with stream:
            stream.write(content)
        if path.exists():
            shutil.copymode(path, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_provenance(
    path: Path, source: bytes, document: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, set[Path]]:
    """Resolve restoration data and collect all sidecars that belong to the input."""
    digest = hashlib.sha256(source).hexdigest()
    resolved = path.resolve()
    path = path.parent.resolve() / path.name
    yaml_paths = tuple(dict.fromkeys((path, resolved)))
    parents = tuple(dict.fromkeys(candidate.parent for candidate in yaml_paths))
    shared = tuple(parent / CONFIG_FILE_NAME for parent in parents)
    protected = {sidecar for sidecar in shared if sidecar.exists() or sidecar.is_symlink()}

    def read(
        sidecars: Iterable[Path],
    ) -> Iterator[tuple[Path, str, object, dict[str, Any]]]:
        for sidecar in sidecars:
            try:
                if not sidecar.is_file():
                    continue
                outputs = _read_sidecar_outputs(sidecar)
            except OSError:
                continue
            for name, entry in outputs.items():
                if not isinstance(entry, dict) or entry.get("yaml_sha256") != digest:
                    continue
                restoration = entry.get("restoration")
                if isinstance(restoration, dict):
                    yield sidecar, name, entry.get("yaml_path"), restoration

    def matches_file(recorded: object) -> bool:
        if not isinstance(recorded, str) or not recorded:
            return False
        candidate = Path(recorded)
        try:
            return candidate.resolve() == resolved or candidate.samefile(resolved)
        except (OSError, RuntimeError, ValueError):
            return False

    def file_bound(
        sidecars: Iterable[Path], *, protect_digest_match: bool = False
    ) -> dict[str, Any] | None:
        provenance = None
        for sidecar, _, recorded, restoration in read(sidecars):
            exact = matches_file(recorded)
            if exact or protect_digest_match:
                protected.add(sidecar)
            if exact and provenance is None:
                provenance = restoration
        return provenance

    embedded_paths: dict[Path, None] = {}
    for role in (*TRAINING_ROLES, "rollout"):
        _, section = topology.resolve_reference_chain(
            document, document.get(role), allow_unresolved=True
        )
        specs = section.get("scheduling_spec") if isinstance(section, Mapping) else None
        _, specs = topology.resolve_reference_chain(document, specs, allow_unresolved=True)
        if not isinstance(specs, list):
            continue
        for spec in specs:
            _, spec = topology.resolve_reference_chain(document, spec, allow_unresolved=True)
            env = spec.get("env_vars") if isinstance(spec, Mapping) else None
            _, env = topology.resolve_reference_chain(document, env, allow_unresolved=True)
            embedded = env.get(CONFIG_ENV) if isinstance(env, Mapping) else None
            _, embedded = topology.resolve_reference_chain(
                document, embedded, allow_unresolved=True
            )
            if isinstance(embedded, str) and embedded and "${" not in embedded:
                for parent in reversed(parents):
                    embedded_paths[parent / embedded] = None
    embedded_provenance = file_bound(embedded_paths, protect_digest_match=True)

    siblings = dict.fromkeys(
        chain(
            (_output_sidecar(candidate) for candidate in yaml_paths),
            shared,
            *(parent.glob(f"*.{CONFIG_FILE_NAME}") for parent in parents),
        )
    )
    by_name: dict[str, dict[str, Any]] = {}
    by_digest: dict[str, dict[str, Any]] = {}
    for sidecar, name, _, restoration in read(siblings):
        protected.add(sidecar)
        by_name.setdefault(name, restoration)
        by_digest[json.dumps(restoration, sort_keys=True)] = restoration

    configured = os.getenv(CONFIG_ENV)
    fallback = file_bound([Path(configured)]) if configured else None
    named = next(
        (by_name[candidate.name] for candidate in yaml_paths if candidate.name in by_name), None
    )
    if named is None and len(by_digest) > 1:
        return None, protected

    for provenance in (embedded_provenance, named, next(iter(by_digest.values()), None), fallback):
        if provenance is not None:
            return provenance, protected
    return None, protected


def _check_readback_directory(directory: Path) -> None:
    try:
        has_json = any(path.name.endswith(".json") for path in directory.iterdir())
    except FileNotFoundError:
        return
    except OSError as error:
        raise SystemExit(f"{directory}: cannot inspect --readback-dir: {error}") from error
    if has_json:
        raise SystemExit(
            f"{directory}: contains existing JSON readbacks; use a fresh or empty --readback-dir"
        )


def _detect_local_vocab_size(path: Path, document: Mapping[str, Any]) -> int | None:
    """Read ``vocab_size`` from ``actor.path/config.json`` when ``actor.path`` is a local dir."""
    try:
        resolved = topology.select_leaf(document, "actor.path")
    except topology.ParallelismError as error:
        raise SystemExit(
            f"{path}: local vocabulary inspection requires actor.path: {error}"
        ) from error
    if not isinstance(resolved, (str, os.PathLike)):
        return None
    text = os.fspath(resolved).strip()
    if not text:
        return None
    model_dir = Path(text)
    if not model_dir.is_dir():
        return None
    config_file = model_dir / "config.json"
    if not config_file.is_file():
        return None
    try:
        payload = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, Mapping):
        return None
    vocab_size = payload.get("vocab_size")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 1:
        return None
    return vocab_size


def _canonical_layout(
    path: Path,
    document: Mapping[str, Any],
    *,
    mode: str,
    canonical_tp: int | None,
    canonical_vocab_size: int | None,
    real_vocab_size: int | None = None,
) -> tuple[int | None, int | None, int | None]:
    """One reduction tree for both sides of a strict run, or a refusal.

    Only strict installs kernels that reduce, so only strict has a tree to agree
    on.  The tree is derived from the two topologies the AReaL configuration
    already declares -- ``actor``/``ref`` for training, ``rollout`` for the vLLM
    servers -- and published on both channels, which is what stops each side from
    defaulting the shared variable to its own TP.
    """
    if mode != "strict":
        if (
            canonical_tp is not None
            or canonical_vocab_size is not None
            or real_vocab_size is not None
        ):
            raise SystemExit(
                f"{path}: --canonical-tp/--canonical-vocab-size/--real-vocab-size describe the "
                f"reduction tree of a strict run; mode={mode} installs no strict kernel"
            )
        return None, None, None

    explicit_tp = _one_source(
        path,
        "--canonical-tp",
        canonical_tp,
        topology.CANONICAL_TP_ENV,
        os.getenv(topology.CANONICAL_TP_ENV, "").strip(),
    )
    explicit_vocab = _one_source(
        path,
        "--canonical-vocab-size",
        canonical_vocab_size,
        topology.CANONICAL_VOCAB_ENV,
        os.getenv(topology.CANONICAL_VOCAB_ENV, "").strip(),
    )
    resolved_real_vocab = _one_source(
        path,
        "--real-vocab-size",
        real_vocab_size,
        REAL_VOCAB_ENV,
        os.getenv(REAL_VOCAB_ENV, "").strip(),
    )
    if resolved_real_vocab is not None and resolved_real_vocab < 1:
        raise SystemExit(
            f"{path}: --real-vocab-size must be a positive integer, got {resolved_real_vocab}"
        )
    if resolved_real_vocab is None:
        resolved_real_vocab = _detect_local_vocab_size(path, document)

    try:
        rollout_backend = topology.select_leaf(document, "rollout.backend")
        if rollout_backend is None:
            raise topology.ParallelismError(
                "rollout.backend is missing, so the rollout TP cannot be read and a "
                "strict run cannot be shown to reduce like its training side"
            )
        training = topology.training_topologies(document, TRAINING_ROLES)
        rollout = topology.parse_backend(rollout_backend, role="rollout")
        resolved = topology.canonical_tp(training, rollout, explicit=explicit_tp)
    except topology.ParallelismError as error:
        raise SystemExit(f"{path}: {error}") from error

    if resolved_real_vocab is None or explicit_vocab is None:
        raise SystemExit(
            f"{path}: strict mode requires both --real-vocab-size and --canonical-vocab-size; "
            f"use {REAL_VOCAB_ENV} or local actor.path/config.json for the real size, "
            f"and {topology.CANONICAL_VOCAB_ENV} for the canonical size"
        )
    _one_source(
        path,
        "--canonical-vocab-size",
        explicit_vocab,
        PADDED_VOCAB_ENV,
        os.getenv(PADDED_VOCAB_ENV, "").strip(),
    )
    if explicit_vocab % resolved:
        raise SystemExit(
            f"{path}: --canonical-vocab-size={explicit_vocab} does not divide across the "
            f"canonical TP={resolved}; the strict log-probability layout needs whole shards"
        )
    try:
        check_vocab_layout(resolved_real_vocab, explicit_vocab)
    except ValueError as error:
        raise SystemExit(f"{path}: {error}") from error
    return resolved, explicit_vocab, resolved_real_vocab


def _one_source(
    path: Path,
    flag: str,
    flag_value: int | None,
    variable: str,
    environment_value: str,
) -> int | None:
    """The two ways an operator states a canonical value must agree.

    A value in the shell is the documented opt-in for a hand-started worker, so it
    counts as explicit here; it is republished to both channels below, which is
    what makes "only one side set it" impossible for a wrapped run.
    """
    if not environment_value:
        return flag_value
    try:
        from_environment = int(environment_value)
    except ValueError as error:
        raise SystemExit(f"{path}: {variable}={environment_value!r} is not an integer") from error
    if flag_value is not None and flag_value != from_environment:
        raise SystemExit(
            f"{path}: {flag}={flag_value} and {variable}={from_environment} disagree; a run "
            "has one canonical value"
        )
    return from_environment


def main(
    argv: Sequence[str] | None = None,
    *,
    run: Callable[[Sequence[str], Mapping[str, str]], int] | None = None,
) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    plan = prepare(
        areal_config=Path(args.areal_config),
        mode=args.mode,
        readback_dir=args.readback_dir,
        work_dir=Path(args.work_dir) if args.work_dir else None,
        output=args.output,
        python=args.python,
        script=args.script,
        launcher=args.launcher,
        injection=args.injection,
        canonical_tp=args.canonical_tp,
        canonical_vocab_size=args.canonical_vocab_size,
        real_vocab_size=args.real_vocab_size,
    )
    print(plan.describe())
    if args.dry_run:
        return 0
    env = {key: value for key, value in os.environ.items() if key not in EXPORTED_ENVIRON}
    env.update(plan.environment)
    if plan.mode == "off":
        env = clean_off_env_vars(env)
    if run is None:
        exit_code = subprocess.call(plan.command, env=env)
    else:
        exit_code = run(plan.command, env)
    return _combine_with_verdict(exit_code, plan)


def _combine_with_verdict(exit_code: int, plan: LaunchPlan) -> int:
    """A clean exit is not enough for a strict run: the evidence has to agree.

    A worker can exit 0 after routing nothing, and the training loop cannot tell
    the difference -- so the readbacks are judged here, where the run ends.
    """
    if exit_code != 0:
        return exit_code
    readback = plan.environment.get("RL_KERNEL_READBACK_DIR")
    if plan.mode != "strict":
        return exit_code
    if not readback:
        print(
            "warning: strict run without --readback-dir; strict readiness is unverified",
            file=sys.stderr,
        )
        return exit_code
    verdict = check_directory(
        readback,
        expected_routes=plan.expected_routes,
        expected_layout={
            topology.CANONICAL_TP_ENV: str(plan.canonical_tp),
            topology.CANONICAL_VOCAB_ENV: str(plan.canonical_vocab_size),
        },
    )
    if verdict.ok:
        print(f"strict-ready: {len(verdict.files)} readback(s) in {readback}")
        return 0
    print(f"NOT strict-ready: {readback}", file=sys.stderr)
    for problem in verdict.failures():
        print(f"  - {problem}", file=sys.stderr)
    return 1


__all__ = [
    "CONFIG_FILE_NAME",
    "CONFIG_YAML_NAME",
    "DEFAULT_LAUNCHER_MODULE",
    "INJECTION_FIELD",
    "LaunchPlan",
    "main",
    "prepare",
]


if __name__ == "__main__":
    raise SystemExit(main())
