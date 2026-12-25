# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Supplied sigma and noise for the pinned LTX-2 trainer (RFC #1208 row 44). Reference-only code.

The hooks run the unmodified ``FlexibleStrategy`` and ``LtxvTrainer`` of ``ltx-trainer`` from
Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642. They use private names of that
commit, and the caller must check the commit. Each hook replaces one method of one instance and
restores it when its block ends. ``inject_draws`` also swaps the strategy's timestep sampler while
the inputs of a step are built.

A run that passes does not show that

- the sigma and the noise belong to the sample, or that the noise is Gaussian. Two streams of equal
  length whose noise the caller swapped are accepted. The caller compares the returned records with
  the sealed ones.
- the clean latents are the sealed ones. A source that changes the batch in place changes the loss
  but not the records.
- the DiT gets the recorded bits. Under FSDP with BF16 mixed precision it gets one BF16 cast of
  every FP32 input: sigma, timesteps, noised latents, positions and keyframes mask.
- nothing else is random. The RNG check covers the building of the inputs, and only the global
  PyTorch generators. It does not cover the forward (LoRA dropout), Python ``random`` or NumPy.
- the ranks hold equal connector weights. The release broadcasts them from rank 0; a withheld
  connector keeps what its rank loaded.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch.overrides import TorchFunctionMode

from rl_engine.models.ltx.evidence import TensorRecord


class TrainerHookError(RuntimeError):
    """Raised when a hook cannot be installed, or when a run does not use it as intended."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TrainerHookError(message)


@dataclass(frozen=True)
class TrainerDraws:
    """The random inputs of one training step.

    ``sigma`` is FP32 ``[B]`` in [0, 1], and both streams share it. ``noise`` holds one packed
    ``[B, T, 128]`` tensor for each generated stream, ``"video"`` or ``"audio"``, with the dtype
    and device of the stored clean latent.
    """

    sigma: torch.Tensor
    noise: Mapping[str, torch.Tensor]


class _SuppliedDraws(TorchFunctionMode):
    """Stands in for the timestep sampler, and for ``torch.randn_like`` while it is entered."""

    # A function mode belongs to one thread. A patched ``torch.randn_like`` would also hand the
    # noise to other threads. A process that is forked while the mode is entered inherits it; the
    # pinned data loader does not fork then.

    def __init__(self, sigma: torch.Tensor, noise: Sequence[tuple[Any, torch.Tensor]]) -> None:
        super().__init__()
        self.sigma = [sigma]
        self.noise = list(noise)
        self.records: list[TensorRecord] = []

    def sample_for(self, clean: torch.Tensor) -> torch.Tensor:
        _require(
            bool(self.sigma), "the trainer draws a second sigma, but the streams must share one"
        )
        sigma = self.sigma.pop()
        _check_tensor("sigma", sigma, clean.shape[:1], torch.float32, clean.device)
        _require(bool(((sigma >= 0) & (sigma <= 1)).all()), f"sigma is outside [0, 1]: {sigma}")
        self.records.append(TensorRecord.capture(sigma, name="sigma", layout="B"))
        return sigma

    def __torch_function__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None
    ) -> Any:
        if func is not torch.randn_like:
            return func(*args, **(kwargs or {}))
        _require(len(args) == 1 and not kwargs, "the trainer calls randn_like with other arguments")
        _require(bool(self.noise), "the trainer draws more noise than one tensor per stream")
        stream, noise = self.noise.pop(0)
        clean = args[0]
        _check_tensor(f"{stream} noise", noise, clean.shape, clean.dtype, clean.device)
        self.records.append(TensorRecord.capture(noise, name="noise", layout="BTC", stream=stream))
        return noise


def _check_tensor(
    name: str, tensor: torch.Tensor, shape: Sequence[int], dtype: torch.dtype, device: torch.device
) -> None:
    actual = (tuple(tensor.shape), tensor.dtype, tensor.device)
    expected = (tuple(shape), dtype, device)
    _require(actual == expected, f"{name} is {actual}, but the trainer needs {expected}")
    _require(bool(torch.isfinite(tensor).all()), f"{name} has nonfinite values")


def _checked_draws(draws: Any, streams: Sequence[str]) -> _SuppliedDraws:
    _require(isinstance(draws, TrainerDraws), f"the source returned {type(draws).__name__}")
    noise = draws.noise if isinstance(draws.noise, Mapping) else {}
    kinds = {name: type(tensor).__name__ for name, tensor in noise.items()}
    # With a part missing, the trainer would draw the rest from another point of its RNG stream.
    _require(
        isinstance(draws.sigma, torch.Tensor)
        and set(noise) == set(streams)
        and all(isinstance(tensor, torch.Tensor) for tensor in noise.values()),
        f"supply sigma and the noise of exactly the generated streams {list(streams)}, "
        f"got sigma {type(draws.sigma).__name__}, noise {kinds}",
    )
    return _SuppliedDraws(draws.sigma, [(name, noise[name]) for name in streams])


def _rng_state() -> list[torch.Tensor]:
    # Latents on a CUDA device mean that CUDA is initialized. Asking would initialize it.
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    return [torch.get_rng_state(), *cuda]


@contextlib.contextmanager
def _replaced(owner: Any, name: str, replacement: Callable[..., Any]) -> Iterator[None]:
    _require(hasattr(owner, name), f"{type(owner).__name__} has no {name}: not the pinned trainer")
    _require(name not in vars(owner), f"{name} is already replaced on this object")
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        delattr(owner, name)


@contextlib.contextmanager
def inject_draws(
    strategy: Any, source: Callable[[Mapping[str, Any]], TrainerDraws]
) -> Iterator[list[tuple[TensorRecord, ...]]]:
    """Run the steps of this block on the sigma and noise that ``source(batch)`` returns.

    Yields a list that gets one tuple of records per step, or per micro-step with gradient
    accumulation: the sigma, then the noise of each generated stream, as supplied. It grows when the
    inputs are built, so a step whose forward fails is in it, and a step that was rejected is not.
    The block must inject at least one step; a caller that catches errors must compare the number of
    records with its steps.

    ``source`` must leave the global RNG as it was, and must look the draws up by ``batch["idx"]``
    instead of counting calls: building the inputs does not advance the global RNG here, so the
    sample order can leave the release's. Conditions that draw, such as ``first_frame``, are
    rejected.

    A replay needs a new batch with its own ``conditions`` dict, because the trainer overwrites the
    entries of ``batch["conditions"]``. A shallow copy gives another loss without an error. A
    rejected call needs a new batch too, because the connectors run before the inputs are built.
    """
    release: Any = getattr(strategy, "_prepare_training_inputs", None)
    _require(hasattr(strategy, "_timestep_sampler"), "the strategy has no _timestep_sampler")
    used: list[tuple[TensorRecord, ...]] = []

    def prepare(batch: Mapping[str, Any]) -> Any:
        # The trainer builds video before audio.
        configs = {name: getattr(strategy.config, name) for name in ("video", "audio")}
        streams = [
            name for name, config in configs.items() if config is not None and config.is_generated
        ]
        before = _rng_state()
        supplied = _checked_draws(source(batch), streams)
        sampler = strategy._timestep_sampler
        strategy._timestep_sampler = supplied
        try:
            with supplied:
                inputs = release(batch)
        finally:
            strategy._timestep_sampler = sampler
        _require(
            not supplied.sigma and not supplied.noise, "the trainer left a supplied tensor unused"
        )
        after = _rng_state()
        _require(
            len(before) == len(after), "the source initialized CUDA, so its RNG cannot be compared"
        )
        _require(
            all(torch.equal(old, new) for old, new in zip(before, after)),
            "the global RNG moved: the source or a condition of the trainer drew from it",
        )
        used.append(tuple(supplied.records))
        return inputs

    with _replaced(strategy, "_prepare_training_inputs", prepare):
        yield used
        _require(bool(used), "no step used the supplied draws")


@contextlib.contextmanager
def keep_connectors_unprepared(trainer: Any) -> Iterator[None]:
    """Keep the frozen text connectors out of ``accelerator.prepare`` under FSDP.

    The release shards them, but calls ``create_embeddings`` and not ``forward``, so FSDP never
    gathers the shards. With more than one rank the step then fails. Without FSDP nothing changes.
    The block must contain the preparation of the models, which ``trainer.train()`` does.
    """
    release: Any = getattr(trainer, "_prepare_tuple", None)
    reached = False

    def prepare(modules: Sequence[Any]) -> tuple[Any, ...]:
        nonlocal reached
        connectors = trainer._models.models["embeddings_processor"]
        # The trainer prepares its optimizers with the same method.
        if not any(module is connectors for module in modules):
            return release(modules)
        reached = True
        accelerator = trainer._accelerator
        if accelerator.distributed_type != "FSDP":
            return release(modules)
        _require(
            not any(parameter.requires_grad for parameter in connectors.parameters()),
            "the connectors have trainable parameters, which would not be synchronized",
        )
        prepared = iter(release([module for module in modules if module is not connectors]))
        # They stay in the bundle: without them, clipping would use FSDP's global norm, and the
        # release clips each rank by its own.
        return tuple(
            connectors.to(accelerator.device) if module is connectors else next(prepared)
            for module in modules
        )

    with _replaced(trainer, "_prepare_tuple", prepare):
        yield
        _require(reached, "the trainer did not prepare its models in this block")
