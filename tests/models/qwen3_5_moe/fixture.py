# SPDX-License-Identifier: Apache-2.0
"""Build and verify a Qwen3.6 hybrid checkpoint for forward diagnostics.

Checkpoint topology and tensor-inventory verification live in
``rl_engine.validation.fixtures.qwen3_6_checkpoint``; this module keeps only the
fixture slicing, the fixture record, and the forward-diagnostic CLI around it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any

from rl_engine.validation.fixtures.qwen3_6_checkpoint import (
    DEFAULT_MANIFEST_PATH,
    DIAGNOSTIC_LAYER_TYPES,
    RECORD,
    WEIGHTS_FILE,
    DiagnosticTopologySpec,
    FixtureError,
    check_bool,
    check_dtype,
    check_fields,
    check_shape,
    check_shard_digest,
    expected_safetensors_dtype,
    expected_shapes,
    has_record,
    nonempty_text,
    pinned_shards,
    positive_int,
    read_json,
    require_digest,
    require_file_name,
    require_object,
    sha256_file,
    verify_header,
)
from rl_engine.validation.fixtures.qwen3_6_layout import Shape

SOURCE = "qwen3_6-diagnostic-fixture"
EXTRA_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)
_FORWARD_MODULE = "tests.models.qwen3_5_moe._forward"
_FORWARD_TIMEOUT_ENV = "RLK_QWEN3_6_FIXTURE_FORWARD_TIMEOUT"


def check_destination(out: Path) -> None:
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise FixtureError(f"{out}: checkpoint destination must be absent or empty")


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _tensor_names_sha256(names: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def _select_shards(
    root: Path,
    snapshot: Mapping[str, Any],
    expected: Mapping[str, Shape],
    verify_source_sha256: bool,
) -> tuple[dict[str, list[str]], dict[str, str | None]]:
    index = root / require_file_name(snapshot.get("index_file"))
    expected_index = require_digest(snapshot.get("index_sha256"), "index_sha256")
    if verify_source_sha256 and sha256_file(index) != expected_index:
        raise FixtureError(f"{index}: index sha256 differs from the manifest")
    weight_map = require_object(read_json(index).get("weight_map"), "index weight_map")
    by_shard = defaultdict(list)
    missing = sorted(expected.keys() - weight_map.keys())
    if missing:
        raise FixtureError(f"{index}: missing slice tensors: {missing[:5]}")
    for name in sorted(expected):
        by_shard[require_file_name(weight_map[name])].append(name)

    pinned = pinned_shards(snapshot)
    source: dict[str, str | None] = {}
    for filename in sorted(by_shard):
        if filename not in pinned:
            raise FixtureError(f"{filename}: missing from the manifest")
        source[filename] = (
            check_shard_digest(root / filename, pinned[filename]) if verify_source_sha256 else None
        )
    return by_shard, source


def _copy_extras(
    root: Path, stage: Path, pins: Mapping[str, Any], *, strict_tokenizer: bool
) -> tuple[dict[str, str], dict[str, dict[str, str | None]]]:
    pinned = {require_file_name(name): require_digest(value, name) for name, value in pins.items()}
    copied_files = {}
    mismatches: dict[str, dict[str, str | None]] = {}
    for name in sorted(set(EXTRA_FILES) | pinned.keys()):
        source = root / name
        if not source.is_file():
            if name in pinned:
                if strict_tokenizer:
                    raise FixtureError(f"{source}: missing pinned tokenizer file")
                mismatches[name] = {"expected": pinned[name], "actual": None, "status": "missing"}
            continue
        target = stage / name
        shutil.copyfile(source, target)
        actual = sha256_file(target)
        copied_files[name] = actual
        if name in pinned and actual != pinned[name]:
            mismatches[name] = {"expected": pinned[name], "actual": actual, "status": "mismatch"}
    if strict_tokenizer and mismatches:
        raise FixtureError(f"Tokenizer sha256 differs from the manifest: {mismatches}")
    return copied_files, mismatches


@dataclass(frozen=True)
class FixtureRecord:
    fixture: str
    source: str
    model_id: str
    revision: str
    manifest_id: str
    layers: int
    layer_types: tuple[str, ...]
    include_visual: bool
    diagnostic_only: bool
    full_model_acceptance_eligible: bool
    source_shards: dict[str, str | None]
    tensors: int
    tensor_names_sha256: str
    model_safetensors_sha256: str
    config_sha256: str
    config_changes: dict[str, Any]
    dropped: str
    copied_files: dict[str, str]
    tokenizer_mismatches: dict[str, dict[str, str | None]]
    config_fingerprint: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "layer_types": list(self.layer_types)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FixtureRecord:
        layers = positive_int(data.get("layers"), "layers")
        kinds = data.get("layer_types")
        if (
            not isinstance(kinds, list)
            or len(kinds) != layers
            or any(
                kind != DIAGNOSTIC_LAYER_TYPES[i % len(DIAGNOSTIC_LAYER_TYPES)]
                for i, kind in enumerate(kinds)
            )
        ):
            raise FixtureError("Invalid layer_types in fixture record")
        include_visual = data.get("include_visual")
        if type(include_visual) is not bool:
            raise FixtureError("include_visual must be a boolean")
        check_fields(
            data,
            {"source": SOURCE, "diagnostic_only": True, "full_model_acceptance_eligible": False},
            "fixture record",
        )
        changes = require_object(data.get("config_changes"), "config_changes")
        check_fields(changes, _config_changes(layers), "fixture config_changes")
        source_shards = require_object(data.get("source_shards"), "source_shards")
        if not source_shards:
            raise FixtureError("Empty source_shards in fixture record")
        for name, digest in source_shards.items():
            require_file_name(name)
            if digest is not None:
                require_digest(digest, name)
        copied_files = require_object(data.get("copied_files"), "copied_files")
        for name, digest in copied_files.items():
            require_digest(digest, require_file_name(name))
        mismatches = require_object(data.get("tokenizer_mismatches"), "tokenizer_mismatches")
        for name, mismatch in mismatches.items():
            entry = require_object(mismatch, require_file_name(name))
            expected = require_digest(entry.get("expected"), name)
            status = entry.get("status", "mismatch")
            if status == "missing" and "actual" in entry and entry["actual"] is None:
                if name not in copied_files:
                    continue
            elif status == "mismatch":
                actual = require_digest(entry.get("actual"), name)
                if actual != expected and actual == copied_files.get(name):
                    continue
            raise FixtureError(f"Inconsistent tokenizer mismatch for {name}")
        return cls(
            fixture=nonempty_text(data.get("fixture"), "fixture"),
            source=SOURCE,
            model_id=nonempty_text(data.get("model_id"), "model_id"),
            revision=nonempty_text(data.get("revision"), "revision"),
            manifest_id=nonempty_text(data.get("manifest_id"), "manifest_id"),
            layers=layers,
            layer_types=tuple(kinds),
            include_visual=include_visual,
            diagnostic_only=True,
            full_model_acceptance_eligible=False,
            source_shards=source_shards,
            tensors=positive_int(data.get("tensors"), "tensors"),
            tensor_names_sha256=require_digest(
                data.get("tensor_names_sha256"), "tensor_names_sha256"
            ),
            model_safetensors_sha256=require_digest(
                data.get("model_safetensors_sha256"), "model_safetensors_sha256"
            ),
            config_sha256=require_digest(data.get("config_sha256"), "config_sha256"),
            config_changes=changes,
            dropped=nonempty_text(data.get("dropped"), "dropped"),
            copied_files=copied_files,
            tokenizer_mismatches=mismatches,
            config_fingerprint=require_object(data.get("config_fingerprint"), "config_fingerprint"),
        )

    def topology(self) -> DiagnosticTopologySpec:
        official = DiagnosticTopologySpec.from_manifest()
        if self.manifest_id == official.manifest_id or self.model_id == official.model_id:
            check_fields(
                self.to_dict(),
                {
                    "model_id": official.model_id,
                    "manifest_id": official.manifest_id,
                    "revision": official.revision,
                },
                "official fixture identity",
            )
            check_fields(
                self.config_fingerprint, official.config_fingerprint, "fixture fingerprint"
            )
            return replace(official, config_fingerprint=self.config_fingerprint)
        if self.include_visual and not self.config_fingerprint.get("vision_config"):
            raise FixtureError("Visual fixture requires a vision_config fingerprint")
        return DiagnosticTopologySpec(
            manifest_id=self.manifest_id,
            model_id=self.model_id,
            revision=self.revision,
            config_fingerprint=self.config_fingerprint,
            weight_snapshot={},
            tokenizer_snapshot={},
            synthetic_scaled=True,
        )


def build(
    shards: Path | str,
    out: Path | str,
    manifest: Path | str = DEFAULT_MANIFEST_PATH,
    layers: int = 4,
    *,
    include_visual: bool = False,
    verify_source_sha256: bool = True,
    strict_tokenizer: bool = False,
) -> dict[str, Any]:
    """Copy the selected tensors unchanged and publish a complete fixture directory."""
    from safetensors import SafetensorError, safe_open
    from safetensors.torch import save_file

    check_bool(include_visual, "include_visual")
    check_bool(strict_tokenizer, "strict_tokenizer")
    check_bool(verify_source_sha256, "verify_source_sha256")
    root, out = Path(shards), Path(out)
    check_destination(out)
    spec = DiagnosticTopologySpec.from_manifest(manifest)
    config = spec.slice_config(read_json(root / "config.json"), layers=layers)
    layer_types = spec.layer_types[:layers]
    expected = expected_shapes(config, layer_types, include_visual=include_visual)
    expected_dtype = expected_safetensors_dtype(config)
    config_fingerprint = dict(spec.config_fingerprint)
    if include_visual:
        config_fingerprint["vision_config"] = config["vision_config"]
    by_shard, source = _select_shards(root, spec.weight_snapshot, expected, verify_source_sha256)
    tokenizer_pins = require_object(
        spec.tokenizer_snapshot.get("files", {}), "tokenizer_snapshot.files"
    )
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".qwen-fixture-", dir=out.parent) as temp:
            stage = Path(temp)
            copied, mismatches = _copy_extras(
                root, stage, tokenizer_pins, strict_tokenizer=strict_tokenizer
            )
            tensors = {}
            for filename, names in by_shard.items():
                path = root / filename
                with safe_open(path, framework="pt", device="cpu") as handle:
                    available = set(handle.keys())
                    for name in names:
                        if name not in available:
                            raise FixtureError(
                                f"{filename}: index references missing tensor {name}"
                            )
                        tensor_slice = handle.get_slice(name)
                        check_shape(name, tuple(tensor_slice.get_shape()), expected[name], path)
                        check_dtype(name, tensor_slice.get_dtype(), expected_dtype, path)
                        tensors[name] = handle.get_tensor(name)
            save_file(tensors, stage / WEIGHTS_FILE, metadata={"format": "pt"})
            write_json(stage / "config.json", config)
            record = FixtureRecord(
                fixture=f"qwen3_6_35b_a3b_first{layers}_layers",
                source=SOURCE,
                model_id=spec.model_id,
                revision=spec.revision,
                manifest_id=spec.manifest_id,
                layers=layers,
                layer_types=layer_types,
                include_visual=include_visual,
                diagnostic_only=True,
                full_model_acceptance_eligible=False,
                source_shards=source,
                tensors=len(tensors),
                tensor_names_sha256=_tensor_names_sha256(list(tensors)),
                model_safetensors_sha256=sha256_file(stage / WEIGHTS_FILE),
                config_sha256=sha256_file(stage / "config.json"),
                config_changes=_config_changes(layers),
                dropped=(
                    "MTP tensors (vision tower kept, unused by text requests)"
                    if include_visual
                    else "MTP and vision tensors"
                ),
                copied_files=copied,
                tokenizer_mismatches=mismatches,
                config_fingerprint=config_fingerprint,
            ).to_dict()
            write_json(stage / RECORD, record)
            stage.rename(out)
    except (OSError, SafetensorError) as error:
        raise FixtureError(f"Cannot build fixture at {out}: {error}") from error
    return record


def _config_changes(layers: int) -> dict[str, Any]:
    return {
        "text_config.num_hidden_layers": layers,
        "text_config.layer_types": f"first {layers}",
        "text_config.mtp_num_hidden_layers": 0,
    }


def load(model_dir: Path | str, *, verify_weights: bool = False) -> dict[str, Any]:
    """Validate a recorded slice and return its diagnostic status."""
    check_bool(verify_weights, "verify_weights")
    model_dir = Path(model_dir)
    if not has_record(model_dir):
        raise FixtureError(f"{model_dir}: no {RECORD}; not a recorded fixture")
    record = FixtureRecord.from_dict(read_json(model_dir / RECORD))
    config_path = model_dir / "config.json"
    if sha256_file(config_path) != record.config_sha256:
        raise FixtureError(f"{config_path}: config.json sha256 differs from {RECORD}")
    config = read_json(config_path)
    record.topology().verify_sliced_config(config, record.layers)

    weights = model_dir / WEIGHTS_FILE
    expected = expected_shapes(config, record.layer_types, include_visual=record.include_visual)
    verify_header(weights, expected, expected_dtype=expected_safetensors_dtype(config))
    if len(expected) != record.tensors:
        raise FixtureError(f"{weights}: tensor count differs from {RECORD}")
    if _tensor_names_sha256(list(expected)) != record.tensor_names_sha256:
        raise FixtureError(f"{weights}: tensor_names_sha256 differs from {RECORD}")
    if verify_weights and sha256_file(weights) != record.model_safetensors_sha256:
        raise FixtureError(f"{weights}: model.safetensors sha256 differs from {RECORD}")
    return {
        **record.to_dict(),
        "diagnostic_topology": record.layer_types == DIAGNOSTIC_LAYER_TYPES,
        "weights_verified": verify_weights,
    }


def describe(model_dir: Path | str, *, verify_weights: bool = False) -> dict[str, Any] | None:
    """Return the description of a recorded fixture, or None for an unrecorded directory."""
    return load(model_dir, verify_weights=verify_weights) if has_record(Path(model_dir)) else None


def _run_isolated(
    model_dir: Path, backend: str, device: str, include_visual: bool
) -> dict[str, Any]:
    try:
        timeout = int(os.environ.get(_FORWARD_TIMEOUT_ENV, "900"))
    except ValueError as error:
        raise FixtureError(f"{_FORWARD_TIMEOUT_ENV} must be a positive integer") from error
    if timeout <= 0:
        raise FixtureError(f"{_FORWARD_TIMEOUT_ENV} must be a positive integer")

    command = [
        sys.executable,
        "-m",
        _FORWARD_MODULE,
        str(model_dir),
        backend,
        device,
        str(int(include_visual)),
    ]
    env = os.environ.copy()
    if device == "cpu":
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    with TemporaryFile() as output, TemporaryFile() as logs:
        with subprocess.Popen(
            command,
            cwd=DEFAULT_MANIFEST_PATH.parents[2],
            env=env,
            stdout=output,
            stderr=logs,
            start_new_session=True,
        ) as child:
            try:
                status = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired as error:
                raise FixtureError(f"{backend} diagnostic timed out after {timeout}s") from error
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
        if status:
            logs.seek(max(0, logs.tell() - 12000))
            stderr = logs.read(12000).decode(errors="replace")
            raise FixtureError(f"{backend} diagnostic exited with status {status}\n{stderr}")
        output.seek(0)
        try:
            return require_object(json.load(output), f"{backend} diagnostic result")
        except ValueError as error:
            raise FixtureError(f"{backend} diagnostic did not return JSON") from error


def run_forward_diagnostic(
    model_dir: Path | str,
    *,
    backend: str = "transformers",
    device: str = "cuda",
    verify_weights: bool = True,
) -> dict[str, Any]:
    """Run a short token-only forward through a recorded four-layer checkpoint."""
    model_dir = Path(model_dir).resolve()
    record = load(model_dir, verify_weights=verify_weights)
    if not record["diagnostic_topology"]:
        raise FixtureError("Forward diagnostic requires the four-layer hybrid topology")
    if backend not in {"transformers", "sglang"}:
        raise FixtureError(f"Unknown diagnostic backend: {backend}")
    return {
        "fixture": record,
        **_run_isolated(model_dir, backend, device, record["include_visual"]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    slice_cmd = commands.add_parser("slice", help="Build a fixture from pinned source shards")
    slice_cmd.add_argument("--shards", type=Path, required=True)
    slice_cmd.add_argument("--out", type=Path, required=True)
    slice_cmd.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    slice_cmd.add_argument("--layers", type=int, default=4)
    slice_cmd.add_argument("--include-visual", action=argparse.BooleanOptionalAction, default=False)
    slice_cmd.add_argument("--skip-source-sha256", action="store_true")
    slice_cmd.add_argument("--strict-tokenizer", action="store_true")
    verify_cmd = commands.add_parser("verify", help="Validate a fixture and print its record")
    verify_cmd.add_argument("model_dir", type=Path)
    verify_cmd.add_argument("--verify-weights", action="store_true")
    smoke_cmd = commands.add_parser("smoke", help="Run the hybrid forward diagnostic")
    smoke_cmd.add_argument("model_dir", type=Path)
    smoke_cmd.add_argument("--backend", choices=("transformers", "sglang"), default="transformers")
    smoke_cmd.add_argument("--device", default="cuda")
    smoke_cmd.add_argument("--skip-weight-verification", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "slice":
            result = build(
                args.shards,
                args.out,
                args.manifest,
                args.layers,
                include_visual=args.include_visual,
                verify_source_sha256=not args.skip_source_sha256,
                strict_tokenizer=args.strict_tokenizer,
            )
        elif args.command == "verify":
            result = load(args.model_dir, verify_weights=args.verify_weights)
        else:
            result = run_forward_diagnostic(
                args.model_dir,
                backend=args.backend,
                device=args.device,
                verify_weights=not args.skip_weight_verification,
            )
    except FixtureError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
