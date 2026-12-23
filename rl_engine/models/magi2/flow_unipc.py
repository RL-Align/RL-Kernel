# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Standalone deterministic Flow UniPC state machine for one MAGI-2 Preview modality.

Implements RFC #1114 row 08 (``flow_unipc_state``): a self-contained single-modality
Flow UniPC scheduler (default ``order=2``, ``solver_type="bh2"``, ``shift=7.0``,
``num_inference_steps=100``, ``num_train_timesteps=1000``, ``predict_x0=True``,
``lower_order_final=True``) that is **algorithmically equivalent** to SandAI's pinned
MAGI-2 Preview ``FlowUniPCMultistepScheduler``
(revision ``073c84f2102ec3c9287623113a103c14402770ad``) without importing DiT, CFG,
``diffusers``, or trace schema code.

Key determinism & precision notes:
- Schedule generation uses the exact pinned FP64 linspace + shift formula and casts
  sigmas to FP32 and timesteps to INT64.
- Small linear solves for UniC/UniP coefficients (``order <= 2``) are evaluated in
  closed-form FP32 scalars on CPU (and ``_lambda_f32`` computes ``math.log`` in FP64
  before casting to FP32), eliminating backend-specific LAPACK/cuSOLVER drift; this is
  algorithmically equivalent to SandAI's ``torch.log`` / ``torch.linalg.solve`` path
  and may differ by ~1 ULP, not bit-exact.
- Model-output conversion computes ``sigma * model_output`` in FP32, rounds the
  product to ``model_output.dtype``, then subtracts it from the sample (matching
  SandAI's CUDA scalar promotion); predictor and corrector arithmetic upcast to FP32
  internally and cast back to ``sample.dtype`` (matches SandAI on CUDA for FP32
  latents with FP32 or BF16 model outputs; higher internal precision than
  latent-dtype arithmetic if BF16 latents are passed).
- Only the released MAGI-2 configuration (``predict_x0=True``) is supported;
  ``predict_x0=False`` fails closed at config construction.
- Explicit :class:`FlowUniPCState` snapshots allow byte-exact save, restore, and
  reset across rollout and training replay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

DEFAULT_NUM_TRAIN_TIMESTEPS = 1000
DEFAULT_NUM_INFERENCE_STEPS = 100
DEFAULT_SOLVER_ORDER = 2
DEFAULT_SOLVER_TYPE = "bh2"
DEFAULT_SHIFT = 7.0
_SUPPORTED_SOLVER_TYPES = frozenset({"bh1", "bh2"})
_SUPPORTED_FINAL_SIGMAS_TYPES = frozenset({"zero"})
_SUPPORTED_PREDICTION_TYPES = frozenset({"flow_prediction"})


@dataclass(frozen=True)
class FlowUniPCConfig:
    """Configuration for a single-modality MAGI-2 Preview Flow UniPC state machine."""

    num_train_timesteps: int = DEFAULT_NUM_TRAIN_TIMESTEPS
    num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS
    solver_order: int = DEFAULT_SOLVER_ORDER
    solver_type: str = DEFAULT_SOLVER_TYPE
    shift: float = DEFAULT_SHIFT
    prediction_type: str = "flow_prediction"
    predict_x0: bool = True
    lower_order_final: bool = True
    final_sigmas_type: str = "zero"
    disable_corrector: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.num_train_timesteps, bool)
            or not isinstance(self.num_train_timesteps, int)
            or self.num_train_timesteps < 2
        ):
            raise ValueError("num_train_timesteps must be an integer >= 2")
        if (
            isinstance(self.num_inference_steps, bool)
            or not isinstance(self.num_inference_steps, int)
            or self.num_inference_steps < 1
        ):
            raise ValueError("num_inference_steps must be an integer >= 1")
        if (
            isinstance(self.solver_order, bool)
            or not isinstance(self.solver_order, int)
            or self.solver_order not in (1, 2)
        ):
            raise ValueError("solver_order must be 1 or 2")
        if self.solver_type not in _SUPPORTED_SOLVER_TYPES:
            raise ValueError(
                f"solver_type must be one of {sorted(_SUPPORTED_SOLVER_TYPES)}, "
                f"got {self.solver_type!r}"
            )
        if (
            isinstance(self.shift, bool)
            or not isinstance(self.shift, (int, float))
            or not math.isfinite(float(self.shift))
            or float(self.shift) <= 0.0
        ):
            raise ValueError("shift must be a finite positive number")
        if self.prediction_type not in _SUPPORTED_PREDICTION_TYPES:
            raise ValueError(
                f"prediction_type must be one of {sorted(_SUPPORTED_PREDICTION_TYPES)}, "
                f"got {self.prediction_type!r}"
            )
        if not isinstance(self.predict_x0, bool):
            raise ValueError("predict_x0 must be a bool")
        if not self.predict_x0:
            raise ValueError(
                "predict_x0=False is unsupported; MAGI-2 Preview FlowUniPC requires predict_x0=True"
            )
        if not isinstance(self.lower_order_final, bool):
            raise ValueError("lower_order_final must be a bool")
        if self.final_sigmas_type not in _SUPPORTED_FINAL_SIGMAS_TYPES:
            raise ValueError(
                f"final_sigmas_type must be one of {sorted(_SUPPORTED_FINAL_SIGMAS_TYPES)}, "
                f"got {self.final_sigmas_type!r}"
            )
        if not isinstance(self.disable_corrector, tuple) or any(
            isinstance(idx, bool) or not isinstance(idx, int) or idx < 0
            for idx in self.disable_corrector
        ):
            raise ValueError("disable_corrector must be a tuple of non-negative integers")
        object.__setattr__(self, "shift", float(self.shift))


@dataclass(frozen=True)
class FlowUniPCSchedule:
    """Immutable sigma and discrete timestep schedule for Flow UniPC."""

    sigmas: Tensor  # CPU float32, shape [num_inference_steps + 1], terminal entry == 0.0
    timesteps: Tensor  # CPU int64, shape [num_inference_steps]
    sigma_min: float
    sigma_max: float
    shift: float
    num_train_timesteps: int

    @property
    def num_inference_steps(self) -> int:
        return int(self.timesteps.shape[0])


def build_flow_unipc_schedule(
    *,
    num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
    num_train_timesteps: int = DEFAULT_NUM_TRAIN_TIMESTEPS,
    shift: float = DEFAULT_SHIFT,
) -> FlowUniPCSchedule:
    """Build the shifted Flow UniPC sigma and timestep schedule.

    Matches SandAI's ``FlowUniPCMultistepScheduler.__init__(shift=1.0)`` followed by
    ``set_timesteps(num_inference_steps, shift=shift)``.
    """
    cfg = FlowUniPCConfig(
        num_train_timesteps=num_train_timesteps,
        num_inference_steps=num_inference_steps,
        shift=shift,
    )
    # Base training schedule (unshifted) determines sigma_max and sigma_min.
    alphas = np.linspace(1.0, 1.0 / cfg.num_train_timesteps, cfg.num_train_timesteps)[::-1].copy()
    base_sigmas = torch.from_numpy(1.0 - alphas).to(dtype=torch.float32)
    sigma_min = float(base_sigmas[-1].item())
    sigma_max = float(base_sigmas[0].item())

    # Inference schedule: linspace in FP64, shift, append terminal 0.0, cast to FP32/INT64.
    raw = np.linspace(sigma_max, sigma_min, cfg.num_inference_steps + 1)[:-1].copy()
    shifted = cfg.shift * raw / (1.0 + (cfg.shift - 1.0) * raw)
    timesteps_np = shifted * cfg.num_train_timesteps
    sigmas_np = np.concatenate([shifted, np.array([0.0], dtype=np.float64)]).astype(np.float32)

    sigmas = torch.from_numpy(sigmas_np)
    timesteps = torch.from_numpy(timesteps_np).to(dtype=torch.int64)
    return FlowUniPCSchedule(
        sigmas=sigmas,
        timesteps=timesteps,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        shift=cfg.shift,
        num_train_timesteps=cfg.num_train_timesteps,
    )


@dataclass(frozen=True)
class FlowUniPCState:
    """Immutable snapshot of a single-modality Flow UniPC state machine."""

    step_index: int
    lower_order_nums: int
    this_order: int | None
    last_sample: Tensor | None
    model_outputs: tuple[Tensor | None, ...]
    timestep_list: tuple[int | None, ...]

    def clone(self) -> "FlowUniPCState":
        """Return a deep copy detached from any external tensor mutations."""
        return FlowUniPCState(
            step_index=self.step_index,
            lower_order_nums=self.lower_order_nums,
            this_order=self.this_order,
            last_sample=self.last_sample.detach().clone() if self.last_sample is not None else None,
            model_outputs=tuple(
                m.detach().clone() if m is not None else None for m in self.model_outputs
            ),
            timestep_list=tuple(self.timestep_list),
        )


@dataclass(frozen=True)
class FlowUniPCStepResult:
    """Structured output of one Flow UniPC state-machine transition."""

    prev_sample: Tensor
    corrected_sample: Tensor
    converted_model_output: Tensor
    step_index: int
    timestep: int
    sigma_current: float
    sigma_next: float
    used_corrector: bool
    predictor_order: int
    is_terminal: bool


def _sigma_to_alpha_sigma_f32(sigma: float) -> tuple[float, float]:
    s = float(np.float32(sigma))
    a = float(np.float32(1.0) - np.float32(s))
    return a, s


def _lambda_f32(sigma: float) -> float:
    """Compute ``log(1 - sigma) - log(sigma)`` in FP32 matching PyTorch scalar ops."""
    alpha_t, sigma_t = _sigma_to_alpha_sigma_f32(sigma)
    return float(np.float32(math.log(alpha_t)) - np.float32(math.log(sigma_t)))


def _solve_2x2_f32(r1: float, b0: float, b1: float) -> tuple[float, float]:
    """Solve ``[[1, 1], [r1, 1]] @ [rho0, rho1] = [b0, b1]`` in FP32."""
    denom = float(np.float32(1.0) - np.float32(r1))
    if denom == 0.0 or not math.isfinite(denom):
        raise ValueError(f"degenerate UniC 2x2 system for rk={r1!r}")
    rho0 = float(np.float32(np.float32(b0) - np.float32(b1)) / np.float32(denom))
    rho1 = float(
        np.float32(np.float32(b1) - np.float32(np.float32(r1) * np.float32(b0))) / np.float32(denom)
    )
    return rho0, rho1


def _compute_bh_coeffs(
    h: float,
    *,
    solver_type: str,
    order: int,
) -> tuple[float, float, list[float]]:
    """Return ``(h_phi_1, B_h, b[0:order])`` in FP32 for ``predict_x0=True``."""
    hh = float(np.float32(-h))
    h_phi_1 = float(np.float32(math.expm1(hh)))
    h_phi_k = float(np.float32(np.float32(h_phi_1) / np.float32(hh)) - np.float32(1.0))

    if solver_type == "bh1":
        b_h = hh
    elif solver_type == "bh2":
        b_h = h_phi_1
    else:
        raise ValueError(f"unsupported solver_type {solver_type!r}")

    b_vals: list[float] = []
    factorial_i = 1
    for i in range(1, order + 1):
        num = np.float32(h_phi_k) * np.float32(factorial_i)
        b_vals.append(float(np.float32(num) / np.float32(b_h)))
        factorial_i *= i + 1
        h_phi_k = float(
            np.float32(np.float32(h_phi_k) / np.float32(hh))
            - np.float32(np.float32(1.0) / np.float32(factorial_i))
        )
    return h_phi_1, b_h, b_vals


def _validate_tensor(tensor: Tensor, name: str) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor, got dtype={tensor.dtype}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains non-finite values")


class FlowUniPCStateMachine:
    """Deterministic single-modality Flow UniPC state machine (default order=2, bh2, shift=7)."""

    def __init__(self, config: FlowUniPCConfig | None = None) -> None:
        self.config = config if config is not None else FlowUniPCConfig()
        self.schedule = build_flow_unipc_schedule(
            num_inference_steps=self.config.num_inference_steps,
            num_train_timesteps=self.config.num_train_timesteps,
            shift=self.config.shift,
        )
        self._step_index: int = 0
        self._lower_order_nums: int = 0
        self._this_order: int | None = None
        self._last_sample: Tensor | None = None
        self._model_outputs: list[Tensor | None] = [None] * self.config.solver_order
        self._timestep_list: list[int | None] = [None] * self.config.solver_order
        self._expected_shape: tuple[int, ...] | None = None
        self._expected_dtype: torch.dtype | None = None
        self._expected_device: torch.device | None = None

    @property
    def sigmas(self) -> Tensor:
        return self.schedule.sigmas

    @property
    def timesteps(self) -> Tensor:
        return self.schedule.timesteps

    @property
    def num_inference_steps(self) -> int:
        return self.schedule.num_inference_steps

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def lower_order_nums(self) -> int:
        return self._lower_order_nums

    @property
    def this_order(self) -> int | None:
        return self._this_order

    @property
    def is_finished(self) -> bool:
        return self._step_index >= self.num_inference_steps

    def reset(self) -> None:
        """Reset all mutable history and cursor fields to the initial pre-step state."""
        self._step_index = 0
        self._lower_order_nums = 0
        self._this_order = None
        self._last_sample = None
        self._model_outputs = [None] * self.config.solver_order
        self._timestep_list = [None] * self.config.solver_order
        self._expected_shape = None
        self._expected_dtype = None
        self._expected_device = None

    def snapshot(self) -> FlowUniPCState:
        """Return an immutable deep copy of the current scheduler state."""
        return FlowUniPCState(
            step_index=self._step_index,
            lower_order_nums=self._lower_order_nums,
            this_order=self._this_order,
            last_sample=(
                self._last_sample.detach().clone() if self._last_sample is not None else None
            ),
            model_outputs=tuple(
                m.detach().clone() if m is not None else None for m in self._model_outputs
            ),
            timestep_list=tuple(self._timestep_list),
        )

    def load_state(self, state: FlowUniPCState) -> None:
        """Restore the scheduler from a validated :class:`FlowUniPCState` snapshot."""
        if not isinstance(state, FlowUniPCState):
            raise TypeError(f"expected FlowUniPCState, got {type(state).__name__}")
        if (
            isinstance(state.step_index, bool)
            or not isinstance(state.step_index, int)
            or state.step_index < 0
            or state.step_index > self.num_inference_steps
        ):
            raise ValueError(
                f"state.step_index={state.step_index} out of range [0, {self.num_inference_steps}]"
            )
        expected_lower_order_nums = min(state.step_index, self.config.solver_order)
        if (
            isinstance(state.lower_order_nums, bool)
            or not isinstance(state.lower_order_nums, int)
            or state.lower_order_nums != expected_lower_order_nums
        ):
            raise ValueError(
                f"state.lower_order_nums={state.lower_order_nums} inconsistent with "
                f"step_index={state.step_index} (expected {expected_lower_order_nums})"
            )
        if len(state.model_outputs) != self.config.solver_order:
            raise ValueError(
                f"expected {self.config.solver_order} model_outputs slots, "
                f"got {len(state.model_outputs)}"
            )
        if len(state.timestep_list) != self.config.solver_order:
            raise ValueError(
                f"expected {self.config.solver_order} timestep_list slots, "
                f"got {len(state.timestep_list)}"
            )
        if state.step_index == 0:
            if (
                state.this_order is not None
                or state.last_sample is not None
                or any(m is not None for m in state.model_outputs)
                or any(t is not None for t in state.timestep_list)
            ):
                raise ValueError("step_index=0 state must have empty history and this_order=None")
        else:
            max_valid_order = min(self.config.solver_order, state.step_index)
            if (
                isinstance(state.this_order, bool)
                or not isinstance(state.this_order, int)
                or state.this_order < 1
                or state.this_order > max_valid_order
            ):
                raise ValueError(
                    f"state.this_order={state.this_order} out of range [1, {max_valid_order}] "
                    f"for step_index={state.step_index}"
                )
            if state.last_sample is None:
                raise ValueError("non-zero step_index state must include last_sample")
            _validate_tensor(state.last_sample, "state.last_sample")
            ref_shape = tuple(state.last_sample.shape)
            ref_dtype = state.last_sample.dtype
            ref_device = state.last_sample.device

            required_history = min(state.step_index, self.config.solver_order)
            for k in range(1, self.config.solver_order + 1):
                slot_val = state.model_outputs[-k]
                if k <= required_history:
                    if slot_val is None:
                        raise ValueError(
                            f"state.model_outputs[{-k}] must be populated for "
                            f"step_index={state.step_index}"
                        )
                    _validate_tensor(slot_val, f"state.model_outputs[{-k}]")
                    if (
                        tuple(slot_val.shape) != ref_shape
                        or slot_val.dtype != ref_dtype
                        or slot_val.device != ref_device
                    ):
                        raise ValueError(
                            f"state.model_outputs[{-k}] metadata does not match state.last_sample"
                        )
                elif slot_val is not None:
                    raise ValueError(
                        f"state.model_outputs[{-k}] must be None for step_index={state.step_index}"
                    )

        cloned = state.clone()
        self._step_index = cloned.step_index
        self._lower_order_nums = cloned.lower_order_nums
        self._this_order = cloned.this_order
        self._last_sample = cloned.last_sample
        self._model_outputs = list(cloned.model_outputs)
        self._timestep_list = list(cloned.timestep_list)
        if self._last_sample is not None:
            self._expected_shape = tuple(self._last_sample.shape)
            self._expected_dtype = self._last_sample.dtype
            self._expected_device = self._last_sample.device
        else:
            self._expected_shape = None
            self._expected_dtype = None
            self._expected_device = None

    def _convert_model_output(
        self, model_output: Tensor, sample: Tensor, step_index: int
    ) -> Tensor:
        """Convert velocity prediction to ``x0`` with SandAI's scalar promotion order."""
        sigma_t = float(self.sigmas[step_index].item())
        # SandAI's 0-dim float32 sigma times a BF16 CUDA model output rounds the
        # FP32 product to BF16 before subtracting from the sample.
        product = (sigma_t * model_output.float()).to(model_output.dtype)
        converted = sample - product
        return converted.to(sample.dtype)

    def _uni_c_bh_update(
        self,
        *,
        this_model_output: Tensor,
        last_sample: Tensor,
        this_sample: Tensor,
        order: int,
        step_index: int,
    ) -> Tensor:
        m0 = self._model_outputs[-1]
        assert m0 is not None
        sigma_t_val = float(self.sigmas[step_index].item())
        sigma_s0_val = float(self.sigmas[step_index - 1].item())
        alpha_t, sigma_t = _sigma_to_alpha_sigma_f32(sigma_t_val)
        _, sigma_s0 = _sigma_to_alpha_sigma_f32(sigma_s0_val)

        lambda_t = _lambda_f32(sigma_t_val)
        lambda_s0 = _lambda_f32(sigma_s0_val)
        h = float(np.float32(lambda_t) - np.float32(lambda_s0))

        h_phi_1, b_h, b_vals = _compute_bh_coeffs(
            h,
            solver_type=self.config.solver_type,
            order=order,
        )

        x_f32 = last_sample.float()
        m0_f32 = m0.float()
        model_t_f32 = this_model_output.float()
        d1_t = model_t_f32 - m0_f32

        if order == 1:
            rho_last = 0.5
            corr_res: Tensor | float = 0.0
        else:
            si = step_index - 2
            mi = self._model_outputs[-2]
            assert mi is not None
            lambda_si = _lambda_f32(float(self.sigmas[si].item()))
            rk = float(np.float32(np.float32(lambda_si) - np.float32(lambda_s0)) / np.float32(h))
            d1_prev = (mi.float() - m0_f32) / rk
            rho0, rho_last = _solve_2x2_f32(rk, b_vals[0], b_vals[1])
            corr_res = rho0 * d1_prev

        x_t_ = (sigma_t / sigma_s0) * x_f32 - (alpha_t * h_phi_1) * m0_f32
        x_t = x_t_ - (alpha_t * b_h) * (corr_res + rho_last * d1_t)
        return x_t.to(this_sample.dtype)

    def _uni_p_bh_update(
        self,
        *,
        sample: Tensor,
        order: int,
        step_index: int,
    ) -> Tensor:
        m0 = self._model_outputs[-1]
        assert m0 is not None
        sigma_t_val = float(self.sigmas[step_index + 1].item())
        sigma_s0_val = float(self.sigmas[step_index].item())
        alpha_t, sigma_t = _sigma_to_alpha_sigma_f32(sigma_t_val)
        _, sigma_s0 = _sigma_to_alpha_sigma_f32(sigma_s0_val)

        # Exact terminal boundary (sigma_next == 0.0): lambda_t -> +inf, h -> +inf,
        # expm1(-h) -> -1.0, so x_t -> m0.
        if sigma_t == 0.0:
            return m0.to(sample.dtype).clone()

        lambda_t = _lambda_f32(sigma_t_val)
        lambda_s0 = _lambda_f32(sigma_s0_val)
        h = float(np.float32(lambda_t) - np.float32(lambda_s0))
        h_phi_1, b_h, _ = _compute_bh_coeffs(
            h,
            solver_type=self.config.solver_type,
            order=order,
        )

        x_f32 = sample.float()
        m0_f32 = m0.float()

        if order == 1:
            pred_res: Tensor | float = 0.0
        else:
            si = step_index - 1
            mi = self._model_outputs[-2]
            assert mi is not None
            lambda_si = _lambda_f32(float(self.sigmas[si].item()))
            rk = float(np.float32(np.float32(lambda_si) - np.float32(lambda_s0)) / np.float32(h))
            d1_prev = (mi.float() - m0_f32) / rk
            # Pinned to SandAI 073c84f inference/pipeline/sampler.py (L886-L887) and
            # diffusers UniPCMultistepScheduler: order=2 UniP uses fixed rhos_p = [0.5].
            pred_res = 0.5 * d1_prev

        x_t_ = (sigma_t / sigma_s0) * x_f32 - (alpha_t * h_phi_1) * m0_f32
        x_t = x_t_ - (alpha_t * b_h) * pred_res
        return x_t.to(sample.dtype)

    def step(
        self,
        model_output: Tensor,
        sample: Tensor,
        *,
        timestep: int | Tensor | None = None,
    ) -> FlowUniPCStepResult:
        """Advance the state machine by one denoising step."""
        if self.is_finished:
            raise RuntimeError(
                f"FlowUniPCStateMachine already completed all {self.num_inference_steps} steps; "
                "call reset() before starting a new trajectory"
            )
        _validate_tensor(model_output, "model_output")
        _validate_tensor(sample, "sample")
        if model_output.shape != sample.shape:
            raise ValueError(
                f"model_output shape {tuple(model_output.shape)} does not match "
                f"sample shape {tuple(sample.shape)}"
            )
        if model_output.device != sample.device:
            raise ValueError(
                f"model_output device {model_output.device} does not match "
                f"sample device {sample.device}"
            )
        if self._expected_shape is None:
            self._expected_shape = tuple(sample.shape)
            self._expected_dtype = sample.dtype
            self._expected_device = sample.device
        else:
            if tuple(sample.shape) != self._expected_shape:
                raise ValueError(
                    f"sample shape {tuple(sample.shape)} changed from {self._expected_shape}"
                )
            if sample.dtype != self._expected_dtype:
                raise ValueError(f"sample dtype {sample.dtype} changed from {self._expected_dtype}")
            if sample.device != self._expected_device:
                raise ValueError(
                    f"sample device {sample.device} changed from {self._expected_device}"
                )

        step_idx = self._step_index
        expected_t = int(self.timesteps[step_idx].item())
        if timestep is not None:
            actual_t = int(timestep.item()) if isinstance(timestep, Tensor) else int(timestep)
            if actual_t != expected_t:
                raise ValueError(
                    f"timestep mismatch at step_index={step_idx}: "
                    f"expected {expected_t}, got {actual_t}"
                )

        use_corrector = (
            step_idx > 0
            and (step_idx - 1) not in self.config.disable_corrector
            and self._last_sample is not None
        )

        # Convert model output against the un-corrected sample (exact SandAI order).
        model_output_convert = self._convert_model_output(model_output, sample, step_idx)

        corrected_sample = sample
        if use_corrector:
            assert self._last_sample is not None
            assert self._this_order is not None
            corrected_sample = self._uni_c_bh_update(
                this_model_output=model_output_convert,
                last_sample=self._last_sample,
                this_sample=sample,
                order=self._this_order,
                step_index=step_idx,
            )

        # Shift history buffer left and push current converted output + timestep.
        for i in range(self.config.solver_order - 1):
            self._model_outputs[i] = self._model_outputs[i + 1]
            self._timestep_list[i] = self._timestep_list[i + 1]
        self._model_outputs[-1] = model_output_convert
        self._timestep_list[-1] = expected_t

        if self.config.lower_order_final:
            order_cap = min(self.config.solver_order, self.num_inference_steps - step_idx)
        else:
            order_cap = self.config.solver_order
        this_order = min(order_cap, self._lower_order_nums + 1)
        self._this_order = this_order
        self._last_sample = corrected_sample

        prev_sample = self._uni_p_bh_update(
            sample=corrected_sample,
            order=this_order,
            step_index=step_idx,
        )

        if self._lower_order_nums < self.config.solver_order:
            self._lower_order_nums += 1
        self._step_index = step_idx + 1

        return FlowUniPCStepResult(
            prev_sample=prev_sample,
            corrected_sample=corrected_sample,
            converted_model_output=model_output_convert,
            step_index=step_idx,
            timestep=expected_t,
            sigma_current=float(self.sigmas[step_idx].item()),
            sigma_next=float(self.sigmas[step_idx + 1].item()),
            used_corrector=use_corrector,
            predictor_order=this_order,
            is_terminal=(step_idx == self.num_inference_steps - 1),
        )


__all__ = [
    "DEFAULT_NUM_INFERENCE_STEPS",
    "DEFAULT_NUM_TRAIN_TIMESTEPS",
    "DEFAULT_SHIFT",
    "DEFAULT_SOLVER_ORDER",
    "DEFAULT_SOLVER_TYPE",
    "FlowUniPCConfig",
    "FlowUniPCSchedule",
    "FlowUniPCState",
    "FlowUniPCStateMachine",
    "FlowUniPCStepResult",
    "build_flow_unipc_schedule",
]
