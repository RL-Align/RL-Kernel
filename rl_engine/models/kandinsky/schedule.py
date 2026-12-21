# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Static-shift flow-matching Euler schedule with independent AV stream counters."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from rl_engine.models.kandinsky.profiles import SCHEDULER_NUM_TRAIN_TIMESTEPS, SCHEDULER_SHIFT

STREAM_NAMES = ("video", "audio")


class ScheduleError(ValueError):
    """Raised when an Euler schedule or stream counter is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ScheduleError(message)


def _validate_positive_int(value: Any, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value > 0,
        f"{name} must be a positive integer, got {value!r}",
    )
    return value


def _validate_finite_number(value: Any, name: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{name} must be a finite number, got {value!r}",
    )
    try:
        normalized = float(value)
    except (OverflowError, ValueError) as exc:
        raise ScheduleError(f"{name} must be a finite number, got {value!r}") from exc
    _require(
        math.isfinite(normalized) and normalized > 0.0,
        f"{name} must be a finite positive number, got {value!r}",
    )
    return normalized


def _validate_stream(stream: Any) -> str:
    _require(
        isinstance(stream, str) and stream in STREAM_NAMES,
        f"stream must be one of {STREAM_NAMES}, got {stream!r}",
    )
    return stream


@dataclass(frozen=True)
class StaticShiftEulerConfig:
    """Configuration for a non-stochastic static-shift Euler schedule."""

    num_train_timesteps: int
    shift: float
    use_dynamic_shifting: bool = False
    invert_sigmas: bool = False
    stochastic_sampling: bool = False

    def __post_init__(self) -> None:
        _validate_positive_int(self.num_train_timesteps, "num_train_timesteps")
        object.__setattr__(self, "shift", _validate_finite_number(self.shift, "shift"))
        for flag in ("use_dynamic_shifting", "invert_sigmas", "stochastic_sampling"):
            value = getattr(self, flag)
            _require(isinstance(value, bool), f"{flag} must be a boolean")
            _require(not value, f"{flag}=True is not supported by the static-shift Euler schedule")


KANDINSKY_LITE_EULER_CONFIG = StaticShiftEulerConfig(
    num_train_timesteps=SCHEDULER_NUM_TRAIN_TIMESTEPS,
    shift=SCHEDULER_SHIFT,
)


def _compute_static_shift_grid(
    config: StaticShiftEulerConfig,
    num_inference_steps: int,
    *,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    train = config.num_train_timesteps
    shift = config.shift
    base_timesteps = torch.from_numpy(
        np.linspace(1, train, train, dtype=np.float32)[::-1].copy()
    ).to(dtype=torch.float32)
    base_sigmas = base_timesteps / train
    base_sigmas = shift * base_sigmas / (1 + (shift - 1) * base_sigmas)
    sigma_min = base_sigmas[-1].item()
    sigma_max = base_sigmas[0].item()
    sigmas_np = np.linspace(
        sigma_max * train,
        sigma_min * train,
        num_inference_steps,
    )
    sigmas_np = sigmas_np / train
    sigmas_np = shift * sigmas_np / (1 + (shift - 1) * sigmas_np)
    sigmas = torch.from_numpy(sigmas_np).to(dtype=torch.float32, device=device)
    timesteps = sigmas * train
    sigmas = torch.cat([sigmas, torch.zeros(1, dtype=torch.float32, device=sigmas.device)])
    return timesteps, sigmas


@dataclass(frozen=True)
class StaticShiftEulerSchedule:
    """Pinned flow-matching timesteps and sigmas, including the terminal zero sigma."""

    config: StaticShiftEulerConfig
    num_inference_steps: int
    _timesteps: torch.Tensor = field(repr=False)
    _sigmas: torch.Tensor = field(repr=False)

    def __post_init__(self) -> None:
        _require(
            isinstance(self.config, StaticShiftEulerConfig),
            "schedule config must be a StaticShiftEulerConfig",
        )
        _validate_positive_int(self.num_inference_steps, "num_inference_steps")
        _require(
            isinstance(self._timesteps, torch.Tensor) and isinstance(self._sigmas, torch.Tensor),
            "schedule timesteps and sigmas must be torch.Tensor instances",
        )
        _require(
            self._timesteps.dtype == torch.float32 and self._sigmas.dtype == torch.float32,
            "schedule timesteps and sigmas must have dtype float32",
        )
        _require(
            self._timesteps.shape == (self.num_inference_steps,),
            f"timesteps must have shape ({self.num_inference_steps},), "
            f"got {tuple(self._timesteps.shape)}",
        )
        _require(
            self._sigmas.shape == (self.num_inference_steps + 1,),
            f"sigmas must have shape ({self.num_inference_steps + 1},), "
            f"got {tuple(self._sigmas.shape)}",
        )
        _require(
            self._timesteps.device == self._sigmas.device,
            "schedule timesteps and sigmas must be on the same device",
        )
        _require(
            bool(torch.isfinite(self._timesteps).all().item())
            and bool(torch.isfinite(self._sigmas).all().item()),
            "schedule timesteps and sigmas must be finite",
        )
        object.__setattr__(self, "_timesteps", self._timesteps.detach().clone())
        object.__setattr__(self, "_sigmas", self._sigmas.detach().clone())
        _require(
            self._sigmas[-1].item() == 0.0,
            "schedule sigmas must end with a zero terminal sigma",
        )
        _require(
            bool((self._sigmas[:-1] > 0.0).all().item())
            and bool((self._timesteps > 0.0).all().item()),
            "schedule timesteps and non-terminal sigmas must be positive",
        )
        _require(
            bool((self._sigmas[:-1] >= self._sigmas[1:]).all().item()),
            "schedule sigmas must be non-increasing",
        )
        _require(
            torch.equal(
                self._timesteps,
                self._sigmas[:-1] * self.config.num_train_timesteps,
            ),
            "schedule timesteps must equal non-terminal sigmas times num_train_timesteps",
        )
        expected_timesteps, expected_sigmas = _compute_static_shift_grid(
            self.config,
            self.num_inference_steps,
            device=self._timesteps.device,
        )
        _require(
            torch.equal(self._timesteps, expected_timesteps)
            and torch.equal(self._sigmas, expected_sigmas),
            "schedule timesteps and sigmas do not match the configured static-shift grid",
        )

    @classmethod
    def build(
        cls,
        config: StaticShiftEulerConfig,
        num_inference_steps: int,
        *,
        device: str | torch.device = "cpu",
    ) -> "StaticShiftEulerSchedule":
        _require(
            isinstance(config, StaticShiftEulerConfig),
            "schedule config must be a StaticShiftEulerConfig",
        )
        _validate_positive_int(num_inference_steps, "num_inference_steps")
        timesteps, sigmas = _compute_static_shift_grid(
            config,
            num_inference_steps,
            device=device,
        )
        return cls(
            config=config,
            num_inference_steps=num_inference_steps,
            _timesteps=timesteps,
            _sigmas=sigmas,
        )

    @property
    def timesteps(self) -> torch.Tensor:
        return self._timesteps.clone()

    @property
    def sigmas(self) -> torch.Tensor:
        return self._sigmas.clone()


class StreamStepCounter:
    """Cursor owned by exactly one video or audio stream."""

    __slots__ = ("_stream", "_cursor", "_claimed")

    def __init__(self, stream: str) -> None:
        self._stream = _validate_stream(stream)
        self._cursor = 0
        self._claimed = False

    @property
    def stream(self) -> str:
        return self._stream

    @property
    def cursor(self) -> int:
        return self._cursor

    def _claim(self, stream: str) -> None:
        _require(
            self._stream == stream,
            f"cannot reuse the {self._stream!r} step counter for the {stream!r} stream",
        )
        _require(
            not self._claimed,
            "cannot reuse a step counter that is already owned by another scheduler",
        )
        self._claimed = True

    def _advance(self) -> int:
        cursor = self._cursor
        self._cursor += 1
        return cursor

    def reset(self) -> None:
        self._cursor = 0


def _validate_step_timestep(
    timestep: float | torch.Tensor,
    expected: torch.Tensor,
    *,
    stream: str,
    cursor: int,
) -> None:
    _require(
        not isinstance(timestep, bool) and not isinstance(timestep, int),
        "integer timesteps are not supported; pass a schedule timestep",
    )
    if isinstance(timestep, torch.Tensor):
        _require(
            timestep.is_floating_point() and timestep.numel() == 1,
            "timestep tensor must be a scalar floating-point tensor",
        )
        actual = timestep.detach().to(device=expected.device, dtype=expected.dtype).reshape(())
    elif isinstance(timestep, (float, np.floating)):
        actual = torch.as_tensor(float(timestep), dtype=expected.dtype, device=expected.device)
    else:
        raise ScheduleError(f"timestep must be a float or scalar tensor, got {type(timestep)!r}")
    _require(
        torch.equal(actual, expected),
        f"{stream} timestep mismatch at cursor {cursor}: "
        f"expected {expected.item()}, got {actual.item()}",
    )


class StaticShiftEulerScheduler:
    """One stream's static-shift Euler updates over a shared schedule."""

    def __init__(
        self,
        schedule: StaticShiftEulerSchedule,
        *,
        stream: str,
        counter: StreamStepCounter | None = None,
    ) -> None:
        _require(
            isinstance(schedule, StaticShiftEulerSchedule),
            "scheduler expects a StaticShiftEulerSchedule",
        )
        validated_stream = _validate_stream(stream)
        if counter is None:
            counter = StreamStepCounter(validated_stream)
        else:
            _require(
                isinstance(counter, StreamStepCounter),
                "counter must be a StreamStepCounter",
            )
        counter._claim(validated_stream)
        self._schedule = schedule
        self._stream = validated_stream
        self._counter = counter

    @property
    def schedule(self) -> StaticShiftEulerSchedule:
        return self._schedule

    @property
    def stream(self) -> str:
        return self._stream

    @property
    def cursor(self) -> int:
        return self._counter.cursor

    def step(
        self,
        model_output: torch.Tensor,
        timestep: float | torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        _require(
            isinstance(model_output, torch.Tensor) and isinstance(sample, torch.Tensor),
            "step expects model_output and sample torch.Tensor instances",
        )
        _require(
            model_output.is_floating_point() and sample.is_floating_point(),
            "step expects floating-point model_output and sample tensors",
        )
        _require(
            model_output.shape == sample.shape,
            f"model_output shape {tuple(model_output.shape)} must match "
            f"sample shape {tuple(sample.shape)}",
        )
        _require(
            model_output.device == sample.device,
            "model_output and sample must be on the same device",
        )
        timesteps = self._schedule.timesteps
        sigmas = self._schedule.sigmas
        cursor = self._counter.cursor
        _require(
            cursor < timesteps.numel(),
            f"{self._stream} scheduler exhausted after {timesteps.numel()} steps",
        )
        _validate_step_timestep(
            timestep,
            timesteps[cursor],
            stream=self._stream,
            cursor=cursor,
        )
        sigma = sigmas[cursor]
        sigma_next = sigmas[cursor + 1]
        if sigma.device != sample.device:
            sigma = sigma.to(sample.device)
            sigma_next = sigma_next.to(sample.device)
        dt = sigma_next - sigma
        sample_fp32 = sample.to(torch.float32)
        prev_sample = (sample_fp32 + dt * model_output).to(model_output.dtype)
        self._counter._advance()
        return prev_sample

    def reset(self) -> None:
        self._counter.reset()


class DualStreamEulerScheduler:
    """Video and audio schedulers sharing one grid with independent counters."""

    def __init__(self, schedule: StaticShiftEulerSchedule) -> None:
        _require(
            isinstance(schedule, StaticShiftEulerSchedule),
            "dual scheduler expects a StaticShiftEulerSchedule",
        )
        self._schedule = schedule
        self._schedulers = {
            stream: StaticShiftEulerScheduler(schedule, stream=stream) for stream in STREAM_NAMES
        }

    @property
    def schedule(self) -> StaticShiftEulerSchedule:
        return self._schedule

    @property
    def cursors(self) -> dict[str, int]:
        return {stream: scheduler.cursor for stream, scheduler in self._schedulers.items()}

    def scheduler(self, stream: str) -> StaticShiftEulerScheduler:
        validated_stream = _validate_stream(stream)
        return self._schedulers[validated_stream]

    def step(
        self,
        stream: str,
        model_output: torch.Tensor,
        timestep: float | torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        return self.scheduler(stream).step(model_output, timestep, sample)

    def reset(self, stream: str | None = None) -> None:
        if stream is None:
            for scheduler in self._schedulers.values():
                scheduler.reset()
            return
        self.scheduler(stream).reset()
