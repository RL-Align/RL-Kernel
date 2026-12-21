# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Opt-in reference capture harness for an external SandAI MAGI-2 Preview checkout.

Implements RFC #1114 row 02 (``reference_capture_harness``):
- Hooks and raw artifact output only (no evidence-schema or native model imports).
- Imports cleanly without SandAI installed.
- Completely opt-in: disabled configs attach zero hooks and add zero runtime overhead.
- Preserves original return values (exact object identity and values) for both
  PyTorch ``nn.Module`` forward hooks and method-level taps.
- Detaches and copies captured tensors to CPU immediately so autograd graphs and
  device memory are never retained, and subsequent in-place runtime mutations cannot
  corrupt earlier captures.
- Explicitly reports any requested-but-missing tap (either target resolution failed
  or an attached tap was never triggered during execution).
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn

TAP_TEXT_POSITIVE = "text_conditioning.positive"
TAP_TEXT_NEGATIVE = "text_conditioning.negative"
TAP_INITIAL_NOISE = "initial_noise"
TAP_VIDEO_SCHEDULER_STEP = "scheduler.video.step"
TAP_AUDIO_SCHEDULER_STEP = "scheduler.audio.step"


def block_boundary_tap_name(layer_idx: int) -> str:
    """Canonical tap name for a DiT block boundary at ``layer_idx``."""
    return f"block.layers.{layer_idx}"


class MissingTapError(RuntimeError):
    """Raised in strict capture mode when one or more requested taps did not fire."""

    def __init__(self, missing_taps: Mapping[str, str]) -> None:
        self.missing_taps = dict(missing_taps)
        details = ", ".join(
            f"{name} ({reason})" for name, reason in sorted(self.missing_taps.items())
        )
        super().__init__(f"requested capture tap(s) missing: {details}")


@dataclass(frozen=True)
class CaptureConfig:
    """Configuration for opt-in raw artifact capture."""

    output_dir: Path | None = None
    enabled: bool = True
    strict: bool = False
    save_artifacts: bool = True
    retain_in_memory: bool | None = None
    max_calls_per_tap: int | None = None

    def __post_init__(self) -> None:
        if self.output_dir is not None and not isinstance(self.output_dir, Path):
            object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.max_calls_per_tap is not None and self.max_calls_per_tap < 1:
            raise ValueError(f"max_calls_per_tap must be >= 1, got {self.max_calls_per_tap}")
        if self.enabled and self.save_artifacts and self.output_dir is None:
            raise ValueError("output_dir is required when enabled=True and save_artifacts=True")
        if self.retain_in_memory is None:
            object.__setattr__(self, "retain_in_memory", not self.save_artifacts)


@dataclass(frozen=True)
class CapturedCall:
    """Metadata for a single captured tap invocation."""

    tap_name: str
    call_index: int
    artifact_path: str | None
    tensors: dict[str, dict[str, Any]]
    scalars: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tap_name": self.tap_name,
            "call_index": self.call_index,
            "artifact_path": self.artifact_path,
            "tensors": self.tensors,
            "scalars": self.scalars,
        }


@dataclass(frozen=True)
class CaptureReport:
    """Summary of requested, captured, and missing taps written to ``capture_index.json``."""

    enabled: bool
    status: str  # "disabled" | "complete" | "incomplete_missing_taps"
    output_dir: str | None
    requested_taps: tuple[str, ...]
    captured_taps: dict[str, list[CapturedCall]]
    missing_taps: dict[str, str]

    @property
    def has_missing_taps(self) -> bool:
        return bool(self.missing_taps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "status": self.status,
            "output_dir": self.output_dir,
            "requested_taps": list(self.requested_taps),
            "captured_taps": {
                name: [call.to_dict() for call in calls]
                for name, calls in self.captured_taps.items()
            },
            "missing_taps": dict(self.missing_taps),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)


def _snapshot_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Detach and copy a tensor to contiguous CPU memory without mutating the source."""
    return tensor.detach().to(device="cpu", copy=True).contiguous()


def _extract_tensors_and_scalars(
    value: Any,
    *,
    prefix: str,
    tensors_out: dict[str, torch.Tensor],
    scalars_out: dict[str, Any],
    field_whitelist: Sequence[str] | None = None,
    _depth: int = 0,
) -> None:
    """Recursively collect detached CPU tensor copies and lightweight scalar metadata."""
    if _depth > 6 or value is None:
        return
    if isinstance(value, torch.Tensor):
        tensors_out[prefix] = _snapshot_tensor(value)
        return
    if isinstance(value, (bool, int, float, str)):
        scalars_out[prefix] = value
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            key = str(k)
            if field_whitelist is not None and _depth == 0 and key not in field_whitelist:
                continue
            _extract_tensors_and_scalars(
                v,
                prefix=f"{prefix}.{key}",
                tensors_out=tensors_out,
                scalars_out=scalars_out,
                _depth=_depth + 1,
            )
        return
    if isinstance(value, (tuple, list)):
        for idx, item in enumerate(value):
            _extract_tensors_and_scalars(
                item,
                prefix=f"{prefix}.{idx}",
                tensors_out=tensors_out,
                scalars_out=scalars_out,
                _depth=_depth + 1,
            )
        return
    if is_dataclass(value) and not isinstance(value, type):
        names = (
            field_whitelist
            if (field_whitelist is not None and _depth == 0)
            else value.__dataclass_fields__.keys()
        )
        for name in names:
            if hasattr(value, name):
                _extract_tensors_and_scalars(
                    getattr(value, name),
                    prefix=f"{prefix}.{name}",
                    tensors_out=tensors_out,
                    scalars_out=scalars_out,
                    _depth=_depth + 1,
                )
        return
    if field_whitelist is not None and _depth == 0:
        for name in field_whitelist:
            if hasattr(value, name):
                _extract_tensors_and_scalars(
                    getattr(value, name),
                    prefix=f"{prefix}.{name}",
                    tensors_out=tensors_out,
                    scalars_out=scalars_out,
                    _depth=_depth + 1,
                )
        return
    # Handle diffusers-style SchedulerOutput (object exposing `.prev_sample`).
    if hasattr(value, "prev_sample") and isinstance(value.prev_sample, torch.Tensor):
        tensors_out[f"{prefix}.prev_sample"] = _snapshot_tensor(value.prev_sample)


def _tensor_meta(tensor: torch.Tensor, *, source_device: str | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "shape": list(tensor.shape),
        "numel": int(tensor.numel()),
    }
    if source_device is not None:
        meta["source_device"] = source_device
    return meta


def _safe_tap_dirname(tap_name: str) -> str:
    return tap_name.replace("/", "_").replace("\\", "_").replace("..", "_")


class ReferenceCaptureHarness:
    """Opt-in hook and raw-artifact capture harness for external SandAI MAGI-2 runtimes.

    Usage::

        cfg = CaptureConfig(output_dir=out_dir, enabled=True)
        with ReferenceCaptureHarness(cfg) as harness:
            harness.attach_sandai_runtime(engine, block_indices=(0, 2))
            output = engine.evaluate(...)
        report = harness.report
    """

    def __init__(self, config: CaptureConfig) -> None:
        self.config = config
        self._requested_taps: list[str] = []
        self._tap_dirnames: dict[str, str] = {}
        self._unresolved_taps: dict[str, str] = {}
        self._captured_calls: dict[str, list[CapturedCall]] = {}
        self._in_memory_payloads: dict[str, list[dict[str, Any]]] = {}
        self._detach_callbacks: list[Callable[[], None]] = []
        self._finalized = False
        self._report: CaptureReport | None = None

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def report(self) -> CaptureReport | None:
        return self._report

    def get_captured_payloads(self, tap_name: str) -> list[dict[str, Any]]:
        """Return in-memory detached CPU payloads recorded for ``tap_name``."""
        return list(self._in_memory_payloads.get(tap_name, ()))

    def __enter__(self) -> "ReferenceCaptureHarness":
        if (
            self.config.enabled
            and self.config.save_artifacts
            and self.config.output_dir is not None
        ):
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()
        if exc_type is None:
            self.finalize()
        else:
            # Persist partial capture_index.json without masking the original exception.
            try:
                self.finalize(raise_on_missing=False)
            except Exception:
                pass

    @staticmethod
    def _validate_max_calls(max_calls: int | None) -> None:
        if max_calls is not None and (
            not isinstance(max_calls, int) or isinstance(max_calls, bool) or max_calls < 1
        ):
            raise ValueError(f"max_calls must be an integer >= 1, got {max_calls!r}")

    def _register_request(self, tap_name: str) -> None:
        if not tap_name or not isinstance(tap_name, str):
            raise ValueError(f"tap_name must be a non-empty string, got {tap_name!r}")
        if tap_name in self._requested_taps:
            raise ValueError(f"duplicate capture tap registration: {tap_name!r}")
        dirname = _safe_tap_dirname(tap_name)
        if dirname in self._tap_dirnames:
            raise ValueError(
                f"capture tap {tap_name!r} collides on disk with {self._tap_dirnames[dirname]!r}"
            )
        self._tap_dirnames[dirname] = tap_name
        self._requested_taps.append(tap_name)

    def _tap_cap_reached(self, tap_name: str, max_calls: int | None) -> bool:
        self._validate_max_calls(max_calls)
        limit = max_calls if max_calls is not None else self.config.max_calls_per_tap
        if limit is None:
            return False
        return len(self._captured_calls.get(tap_name, ())) >= limit

    def record_missing_tap(self, tap_name: str, reason: str) -> None:
        """Register a requested tap whose target could not be resolved on the runtime."""
        if not self.config.enabled:
            return
        self._register_request(tap_name)
        self._unresolved_taps[tap_name] = reason

    def _record_event(
        self,
        *,
        tap_name: str,
        tensors: dict[str, torch.Tensor],
        scalars: dict[str, Any],
        source_devices: Mapping[str, str],
        max_calls: int | None,
    ) -> None:
        calls = self._captured_calls.setdefault(tap_name, [])
        limit = max_calls if max_calls is not None else self.config.max_calls_per_tap
        if limit is not None and len(calls) >= limit:
            return
        call_index = len(calls)
        artifact_rel: str | None = None
        payload = {
            "tap_name": tap_name,
            "call_index": call_index,
            "tensors": tensors,
            "scalars": scalars,
        }
        if self.config.save_artifacts and self.config.output_dir is not None:
            tap_dir = self.config.output_dir / "taps" / _safe_tap_dirname(tap_name)
            tap_dir.mkdir(parents=True, exist_ok=True)
            artifact_file = tap_dir / f"call_{call_index:04d}.pt"
            torch.save(payload, artifact_file)
            artifact_rel = str(artifact_file.relative_to(self.config.output_dir))

        tensor_meta = {
            k: _tensor_meta(t, source_device=source_devices.get(k)) for k, t in tensors.items()
        }
        calls.append(
            CapturedCall(
                tap_name=tap_name,
                call_index=call_index,
                artifact_path=artifact_rel,
                tensors=tensor_meta,
                scalars=dict(scalars),
            )
        )
        if self.config.retain_in_memory:
            self._in_memory_payloads.setdefault(tap_name, []).append(payload)

    def register_module_tap(
        self,
        tap_name: str,
        module: nn.Module,
        *,
        capture_inputs: bool = True,
        capture_output: bool = True,
        max_calls: int | None = None,
    ) -> None:
        """Attach non-mutating PyTorch forward pre/post hooks to an ``nn.Module``."""
        self._validate_max_calls(max_calls)
        if not self.config.enabled:
            return
        if not isinstance(module, nn.Module):
            raise TypeError(f"register_module_tap expects nn.Module, got {type(module).__name__}")
        self._register_request(tap_name)

        pending_inputs: list[tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, str]]] = []

        def _pre_hook(_mod: nn.Module, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if not capture_inputs or self._tap_cap_reached(tap_name, max_calls):
                return None
            in_tensors: dict[str, torch.Tensor] = {}
            in_scalars: dict[str, Any] = {}
            in_devices: dict[str, str] = {}
            _collect_devices(inputs, "input", in_devices)
            _extract_tensors_and_scalars(
                inputs, prefix="input", tensors_out=in_tensors, scalars_out=in_scalars
            )
            if kwargs:
                _collect_devices(kwargs, "kwargs", in_devices)
                _extract_tensors_and_scalars(
                    kwargs, prefix="kwargs", tensors_out=in_tensors, scalars_out=in_scalars
                )
            pending_inputs.append((in_tensors, in_scalars, in_devices))
            return None

        def _post_hook(
            _mod: nn.Module, _inputs: tuple[Any, ...], _kwargs: dict[str, Any], output: Any
        ) -> None:
            if self._tap_cap_reached(tap_name, max_calls):
                if pending_inputs:
                    pending_inputs.pop()
                return None
            if capture_inputs and pending_inputs:
                tensors, scalars, devices = pending_inputs.pop()
            else:
                tensors, scalars, devices = {}, {}, {}
            if capture_output:
                _collect_devices(output, "output", devices)
                _extract_tensors_and_scalars(
                    output, prefix="output", tensors_out=tensors, scalars_out=scalars
                )
            self._record_event(
                tap_name=tap_name,
                tensors=tensors,
                scalars=scalars,
                source_devices=devices,
                max_calls=max_calls,
            )
            # Explicitly return None so PyTorch preserves the exact original output object.
            return None

        pre_handle = module.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        post_handle = module.register_forward_hook(_post_hook, with_kwargs=True)

        def _cleanup() -> None:
            pre_handle.remove()
            post_handle.remove()
            pending_inputs.clear()

        self._detach_callbacks.append(_cleanup)

    def register_method_tap(
        self,
        tap_name: str,
        target_obj: Any,
        attr_name: str,
        *,
        capture_args: bool = True,
        capture_kwargs: bool = True,
        capture_return: bool = True,
        arg_field_whitelist: Sequence[str] | None = None,
        max_calls: int | None = None,
    ) -> None:
        """Wrap an attribute callable on ``target_obj`` while preserving its exact return value."""
        self._validate_max_calls(max_calls)
        if not self.config.enabled:
            return
        if not hasattr(target_obj, attr_name):
            self.record_missing_tap(
                tap_name,
                f"attribute {attr_name!r} not found on {type(target_obj).__name__}",
            )
            return
        orig_callable = getattr(target_obj, attr_name)
        if not callable(orig_callable):
            self.record_missing_tap(
                tap_name,
                f"attribute {attr_name!r} on {type(target_obj).__name__} is not callable",
            )
            return
        self._register_request(tap_name)

        had_instance_attr = attr_name in getattr(target_obj, "__dict__", {})
        saved_instance_val = target_obj.__dict__.get(attr_name) if had_instance_attr else None

        @functools.wraps(orig_callable)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            # Fast-path bypass once max_calls is reached (zero tensor copies / D2H overhead).
            if self._tap_cap_reached(tap_name, max_calls):
                return orig_callable(*args, **kwargs)
            tensors: dict[str, torch.Tensor] = {}
            scalars: dict[str, Any] = {}
            devices: dict[str, str] = {}
            # Snapshot inputs BEFORE calling orig_callable so in-place mutations cannot alter them.
            if capture_args:
                if arg_field_whitelist is not None and len(args) == 1:
                    _collect_devices(args[0], "arg0", devices, field_whitelist=arg_field_whitelist)
                    _extract_tensors_and_scalars(
                        args[0],
                        prefix="arg0",
                        tensors_out=tensors,
                        scalars_out=scalars,
                        field_whitelist=arg_field_whitelist,
                    )
                else:
                    _collect_devices(args, "args", devices)
                    _extract_tensors_and_scalars(
                        args, prefix="args", tensors_out=tensors, scalars_out=scalars
                    )
            if capture_kwargs and kwargs:
                _collect_devices(kwargs, "kwargs", devices)
                _extract_tensors_and_scalars(
                    kwargs, prefix="kwargs", tensors_out=tensors, scalars_out=scalars
                )

            result = orig_callable(*args, **kwargs)

            if capture_return:
                _collect_devices(result, "return", devices)
                _extract_tensors_and_scalars(
                    result, prefix="return", tensors_out=tensors, scalars_out=scalars
                )
            self._record_event(
                tap_name=tap_name,
                tensors=tensors,
                scalars=scalars,
                source_devices=devices,
                max_calls=max_calls,
            )
            return result

        setattr(target_obj, attr_name, _wrapped)

        def _restore() -> None:
            if had_instance_attr:
                setattr(target_obj, attr_name, saved_instance_val)
            elif attr_name in getattr(target_obj, "__dict__", {}):
                delattr(target_obj, attr_name)

        self._detach_callbacks.append(_restore)

    def attach_sandai_runtime(
        self,
        engine: Any,
        *,
        block_indices: Sequence[int] = (0,),
        capture_text: bool = True,
        capture_initial_noise: bool = True,
        capture_video_scheduler: bool = True,
        capture_audio_scheduler: bool = True,
        max_scheduler_steps: int | None = None,
    ) -> None:
        """Attach taps to the canonical SandAI ``Magi2InferenceEngine`` layout (rev ``073c84f``).

        Missing target attributes or out-of-range block indices are recorded as
        requested-but-missing taps rather than silently ignored.
        """
        if not self.config.enabled:
            return

        if capture_text:
            self.register_method_tap(
                TAP_TEXT_POSITIVE,
                engine,
                "get_text_embedding",
                capture_args=True,
                capture_kwargs=False,
                capture_return=True,
            )
            self.register_method_tap(
                TAP_TEXT_NEGATIVE,
                engine,
                "get_null_feature",
                capture_args=False,
                capture_kwargs=False,
                capture_return=True,
            )

        if capture_initial_noise:
            sampler = getattr(engine, "sampler", None)
            if sampler is None:
                self.record_missing_tap(TAP_INITIAL_NOISE, "engine.sampler not found")
            else:
                self.register_method_tap(
                    TAP_INITIAL_NOISE,
                    sampler,
                    "sample",
                    capture_args=True,
                    capture_kwargs=False,
                    capture_return=False,
                    arg_field_whitelist=(
                        "latent",
                        "audio_latent",
                        "video_t_list",
                        "audio_t_list",
                    ),
                    max_calls=1,
                )

        model = getattr(engine, "model", None)
        block = getattr(model, "block", None) if model is not None else None
        layers = getattr(block, "layers", None) if block is not None else None
        for idx in block_indices:
            tap_name = block_boundary_tap_name(idx)
            if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
                self.record_missing_tap(tap_name, f"invalid negative or non-int block index {idx}")
                continue
            if layers is None:
                self.record_missing_tap(tap_name, "engine.model.block.layers not found")
                continue
            try:
                layer_mod = layers[idx]
            except (IndexError, KeyError, TypeError):
                self.record_missing_tap(tap_name, f"block layer index {idx} not found")
                continue
            if isinstance(layer_mod, nn.Module):
                self.register_module_tap(tap_name, layer_mod)
            else:
                self.record_missing_tap(
                    tap_name,
                    f"block layer {idx} is {type(layer_mod).__name__}, expected nn.Module",
                )

        if capture_video_scheduler:
            vid_sched = getattr(engine, "video_scheduler", None)
            if vid_sched is None:
                self.record_missing_tap(
                    TAP_VIDEO_SCHEDULER_STEP, "engine.video_scheduler not found"
                )
            else:
                self.register_method_tap(
                    TAP_VIDEO_SCHEDULER_STEP,
                    vid_sched,
                    "step",
                    max_calls=max_scheduler_steps,
                )

        if capture_audio_scheduler:
            aud_sched = getattr(engine, "audio_scheduler", None)
            if aud_sched is None:
                self.record_missing_tap(
                    TAP_AUDIO_SCHEDULER_STEP, "engine.audio_scheduler not found"
                )
            else:
                self.register_method_tap(
                    TAP_AUDIO_SCHEDULER_STEP,
                    aud_sched,
                    "step",
                    max_calls=max_scheduler_steps,
                )

    def detach(self) -> None:
        """Remove all installed hooks and method wrappers."""
        while self._detach_callbacks:
            cb = self._detach_callbacks.pop()
            cb()

    def finalize(self, *, raise_on_missing: bool | None = None) -> CaptureReport:
        """Build ``CaptureReport``, persist ``capture_index.json``, and enforce ``strict``."""
        if self._finalized and self._report is not None:
            return self._report
        self.detach()

        if not self.config.enabled:
            report = CaptureReport(
                enabled=False,
                status="disabled",
                output_dir=str(self.config.output_dir) if self.config.output_dir else None,
                requested_taps=(),
                captured_taps={},
                missing_taps={},
            )
            self._report = report
            self._finalized = True
            return report

        missing: dict[str, str] = {}
        for tap_name in self._requested_taps:
            if tap_name in self._unresolved_taps:
                missing[tap_name] = self._unresolved_taps[tap_name]
            elif not self._captured_calls.get(tap_name):
                missing[tap_name] = "hook attached but never triggered during run"

        status = "incomplete_missing_taps" if missing else "complete"
        report = CaptureReport(
            enabled=True,
            status=status,
            output_dir=str(self.config.output_dir) if self.config.output_dir else None,
            requested_taps=tuple(self._requested_taps),
            captured_taps={k: list(v) for k, v in self._captured_calls.items()},
            missing_taps=missing,
        )

        if self.config.save_artifacts and self.config.output_dir is not None:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            index_path = self.config.output_dir / "capture_index.json"
            index_path.write_text(report.to_json() + "\n", encoding="utf-8")

        self._report = report
        self._finalized = True

        enforce_strict = self.config.strict if raise_on_missing is None else raise_on_missing
        if enforce_strict and missing:
            raise MissingTapError(missing)
        return report


def _collect_devices(
    value: Any,
    prefix: str,
    devices_out: dict[str, str],
    *,
    field_whitelist: Sequence[str] | None = None,
    _depth: int = 0,
) -> None:
    if _depth > 6 or value is None:
        return
    if isinstance(value, torch.Tensor):
        devices_out[prefix] = str(value.device)
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            key = str(k)
            if field_whitelist is not None and _depth == 0 and key not in field_whitelist:
                continue
            _collect_devices(v, f"{prefix}.{key}", devices_out, _depth=_depth + 1)
        return
    if isinstance(value, (tuple, list)):
        for idx, item in enumerate(value):
            _collect_devices(item, f"{prefix}.{idx}", devices_out, _depth=_depth + 1)
        return
    if is_dataclass(value) and not isinstance(value, type):
        names = (
            field_whitelist
            if (field_whitelist is not None and _depth == 0)
            else value.__dataclass_fields__.keys()
        )
        for name in names:
            if hasattr(value, name):
                _collect_devices(
                    getattr(value, name), f"{prefix}.{name}", devices_out, _depth=_depth + 1
                )
        return
    if field_whitelist is not None and _depth == 0:
        for name in field_whitelist:
            if hasattr(value, name):
                _collect_devices(
                    getattr(value, name), f"{prefix}.{name}", devices_out, _depth=_depth + 1
                )
        return
    if hasattr(value, "prev_sample") and isinstance(value.prev_sample, torch.Tensor):
        devices_out[f"{prefix}.prev_sample"] = str(value.prev_sample.device)


__all__ = [
    "CaptureConfig",
    "CaptureReport",
    "CapturedCall",
    "MissingTapError",
    "ReferenceCaptureHarness",
    "TAP_AUDIO_SCHEDULER_STEP",
    "TAP_INITIAL_NOISE",
    "TAP_TEXT_NEGATIVE",
    "TAP_TEXT_POSITIVE",
    "TAP_VIDEO_SCHEDULER_STEP",
    "block_boundary_tap_name",
]
