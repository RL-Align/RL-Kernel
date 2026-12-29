# SPDX-License-Identifier: Apache-2.0
"""Triton launch adapter with isolated validation buffers and pinned autograd policy."""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
import platform
import statistics
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from pathlib import Path
from typing import Any

import torch

from rl_engine.platforms.autotuner import (
    PersistentAutotuner,
    TuneConfig,
    autotune_enabled,
    cache_key,
)


class _ProfilingSkipped(Exception):
    """Raised inside selection when this call cannot be tuned: launch it fixed, cache nothing."""


@dataclass
class TuneState:
    """Per-call tuning policy, plus the launch records collected for provenance."""

    enabled: bool
    core: bool = False
    records: list[dict] = field(default_factory=list)
    phase: str = "forward"


# Shared by every call made with tuning off, so the default path allocates no state.
_OFF = TuneState(False)
_OFF_BACKWARD = TuneState(False, phase="backward")
_STATE: ContextVar[TuneState | None] = ContextVar("rl_kernel_autotune", default=None)
_TUNER = PersistentAutotuner()
_DEVICES: dict[tuple[int, int], dict] = {}
_LOG = logging.getLogger(__name__)
# Kernels whose profiling already ran out of memory once; the warning is not repeated.
_PROFILING_OOM_WARNED: set[str] = set()
# Exact argument shapes each kernel keeps a ready launch for. Past it the table starts over: the
# selections live in the tuner, so a dropped entry costs one lookup and is not profiled again.
_MAX_LAUNCHES = 256
# Not a seed that callers are likely to use: with theirs, the random input could equal the live one.
_QUALIFICATION_SEED = 0x524C4B544E


@contextmanager
def tuning_scope(state: TuneState):
    """Apply ``state`` to the Triton launches made inside this context."""
    token = _STATE.set(state)
    try:
        yield state
    finally:
        _STATE.reset(token)


def _call_under(state: TuneState, function, *args, **kwargs):
    """Call ``function`` under ``state``; cheaper per launch than entering ``tuning_scope``."""
    token = _STATE.set(state)
    try:
        return function(*args, **kwargs)
    finally:
        _STATE.reset(token)


def pin_autotune(function_class):
    """Pin the forward policy on the autograd context, including core opt-in."""
    forward = function_class.forward
    backward = function_class.backward

    @wraps(forward)
    def pinned_forward(ctx, *args, **kwargs):
        """Run forward under the current policy and keep it for backward."""
        ctx.autotune_state = state = _STATE.get()
        if state is not None:
            return forward(ctx, *args, **kwargs)
        ctx.autotune_state = state = TuneState(True) if autotune_enabled() else _OFF
        return _call_under(state, forward, ctx, *args, **kwargs)

    @wraps(backward)
    def pinned_backward(ctx, *args, **kwargs):
        """Run backward under the policy captured in forward, or the environment's if none."""
        state = getattr(ctx, "autotune_state", None) or TuneState(autotune_enabled())
        state = replace(state, phase="backward") if state.enabled else _OFF_BACKWARD
        return _call_under(state, backward, ctx, *args, **kwargs)

    function_class.forward = staticmethod(pinned_forward)
    function_class.backward = staticmethod(pinned_backward)
    return function_class


def _device_identity(device: torch.device, capture: bool) -> dict | None:
    """Return cached device, driver and toolkit identity; None if uncached during capture."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (os.getpid(), index)
    if key in _DEVICES:
        return _DEVICES[key]
    if capture:
        return None
    import triton

    props = torch.cuda.get_device_properties(index)
    driver_path = Path(
        "/sys/module/amdgpu/version" if torch.version.hip else "/proc/driver/nvidia/version"
    )
    try:
        driver = driver_path.read_text().strip()
    except OSError:
        driver = None
        if torch.version.hip:
            try:
                driver = (
                    platform.release()
                    + ":"
                    + Path("/sys/module/amdgpu/srcversion").read_text().strip()
                )
            except OSError:
                driver = None  # Without driver metadata, use only process-local selections.
    identity = {
        "index": index,
        "host": platform.node(),
        "name": props.name,
        "architecture": str(getattr(props, "gcnArchName", (props.major, props.minor))),
        "uuid": str(getattr(props, "uuid", "")),
        "pci_bus_id": str(getattr(props, "pci_bus_id", "")),
        "pci_domain_id": str(getattr(props, "pci_domain_id", "")),
        "pci_device_id": str(getattr(props, "pci_device_id", "")),
        "driver": driver,
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "runtime": torch.version.hip or torch.version.cuda,
    }
    _DEVICES[key] = identity
    return identity


def _size_class(size: int) -> int | list:
    """Bucket a size by power of two, and by whether it is a multiple of 16.

    Sizes in one class compile to the same kernel: Triton specializes an integer argument on
    ``== 1``, on divisibility by 16 and on its 32- or 64-bit type. Negative values are flags
    (``ignore_index``), not sizes, and stay exact.
    """
    return [size.bit_length(), size % 16 == 0] if size >= 0 else size


def _argument_class(value, bucket: bool):
    """Describe one launch argument for the cache key; sizes are bucketed if ``bucket``.

    The strides of a contiguous tensor follow from its shape and are not listed: as products of
    sizes they would cross a bucket boundary where no size does.
    """
    if isinstance(value, torch.Tensor):
        strides = None if value.is_contiguous() else value.stride()
        return {
            "shape": [_size_class(n) if bucket else n for n in value.shape],
            "stride": strides and [_size_class(n) if bucket else n for n in strides],
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    return _size_class(value) if bucket and type(value) is int else value


def _bitwise_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Return whether two tensors have identical bytes."""
    return torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


def _extent(tensor: torch.Tensor) -> int:
    """Return how many elements of storage a tensor spans, gaps between its rows included."""
    if tensor.numel() == 0:
        return 0
    return 1 + sum((n - 1) * step for n, step in zip(tensor.shape, tensor.stride(), strict=True))


def _reads_floats(index: int, value, outputs, inout) -> bool:
    """Return whether argument ``index`` is a floating-point tensor that the kernel reads."""
    return (
        isinstance(value, torch.Tensor)
        and value.is_floating_point()
        and (index not in outputs or index in inout)
    )


def _seeded_inputs(args, outputs, inout) -> list:
    """Replace every floating-point tensor the kernel reads with seeded normal values.

    Shape, strides and dtype are kept. Integer tensors (token ids, masks, tree nodes) keep the
    caller's values, because random ones could index out of bounds. The private generator leaves
    the caller's random state alone.
    """
    generator = torch.Generator(args[outputs[0]].device).manual_seed(_QUALIFICATION_SEED)
    values = list(args)
    for index, value in enumerate(args):
        if _reads_floats(index, value, outputs, inout):
            values[index] = torch.randn(
                _extent(value), generator=generator, dtype=value.dtype, device=value.device
            ).as_strided(value.shape, value.stride())
    return values


def _qualify(candidates, args, outputs, scratch, run):
    """Return the candidates that match the fixed launch bytewise on ``args``, and its outputs."""
    from triton.runtime.errors import OutOfResources

    reference = list(args)
    for index in outputs:
        reference[index] = args[index].clone()
    run(TuneConfig(), reference)
    valid = []
    trial = [scratch[index] if index in outputs else value for index, value in enumerate(args)]
    for config in candidates:
        for index in outputs:
            trial[index].copy_(args[index])
        try:
            run(config, trial)
        except OutOfResources:
            if config == TuneConfig():
                raise
            continue
        if all(_bitwise_equal(reference[index], trial[index]) for index in outputs):
            valid.append(config)
    return valid, [reference[index] for index in outputs]


def _profile_candidates(candidates, args, outputs, inout, run):
    """Compare validated kernels using interleaved graph replays on the caller's stream.

    A candidate must match the fixed launch on the caller's input and on a seeded random one, so
    a zero or dummy first input cannot qualify it alone. If the random values do not change the
    fixed output at all (every row masked, for example), the comparison proves nothing and the
    call is not tuned.

    Multiple captured launches remove Python dispatch gaps from GPU timing.
    Read/write buffers are reset inside the graph; their identical reset cost
    is included for every candidate. Pure outputs need no reset between launches.
    """
    scratch = list(args)
    for index in outputs:
        scratch[index] = args[index].clone()
    timings = dict.fromkeys(candidates)
    # Qualification also finishes all JIT compilation before timing any candidate.
    valid, live = _qualify(candidates, args, outputs, scratch, run)
    seeded_args = _seeded_inputs(args, outputs, inout)
    valid, seeded = _qualify(valid, seeded_args, outputs, scratch, run)
    if all(_bitwise_equal(*pair) for pair in zip(live, seeded, strict=True)):
        raise _ProfilingSkipped
    del live, seeded, seeded_args

    repeats = 32
    graphs = {}
    caller_stream = torch.cuda.current_stream()
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(caller_stream)
    for config in valid:
        graph = torch.cuda.CUDAGraph()
        # Only this thread is restricted while the graph is captured. In the default "global"
        # mode, a CUDA allocation in a data loader or watchdog thread would fail.
        with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
            for _ in range(repeats):
                for index in inout:
                    scratch[index].copy_(args[index])
                run(config, scratch)
        graphs[config] = graph
    caller_stream.wait_stream(capture_stream)
    # Replays (including timing events) run on the caller's current stream.
    for graph in graphs.values():
        for _ in range(3):
            graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = {config: [] for config in valid}
    for iteration in range(9):
        order = valid if iteration % 2 == 0 else reversed(valid)
        for config in order:
            start.record()
            graphs[config].replay()
            end.record()
            end.synchronize()
            samples[config].append(start.elapsed_time(end) / repeats)
    for config in valid:
        timings[config] = statistics.median(samples[config])
    return timings


def launch_candidates(kernel) -> tuple[TuneConfig, ...]:
    """Single source of launch candidates for selection and numerical qualification."""
    candidates = [TuneConfig()]
    # Changing reduction warp layouts can reorder arithmetic on later inputs.
    if kernel.tune_warps:
        candidates.extend(
            TuneConfig((("num_warps", warps), ("num_stages", stages)))
            for warps in (4, 8)
            for stages in (1, 2)
        )
    else:
        candidates.extend(TuneConfig((("num_stages", stages),)) for stages in (1, 2))
    if kernel.flat_block is not None:
        candidates.extend(
            TuneConfig((("BLOCK", block), ("num_warps", 4))) for block in (256, 512, 2048)
        )
    return tuple(candidates)


class TunableKernel:
    """Wrap a JIT launch; outputs lists every mutated positional tensor.

    ``flat_block`` permits changing BLOCK and recomputes the one-dimensional
    grid from the specified positional element count. Reduction layouts stay fixed.
    ``inout`` marks outputs whose original contents must be restored before each
    benchmark iteration. Core kernels require an explicit performance-backend scope.
    """

    def __init__(
        self,
        kernel,
        *,
        outputs: tuple[int, ...],
        core: bool = False,
        flat_block: int | None = None,
        tune_warps: bool = False,
        inout: tuple[int, ...] = (),
    ):
        """Record the launch contract and hash kernel and tuner sources as the revision."""
        self._launches: dict[tuple, tuple[TuneConfig, Any, dict[str, Any]]] = {}
        self.kernel = kernel
        if not outputs or any(not isinstance(i, int) or i < 0 for i in outputs):
            raise ValueError(f"outputs must name at least one positional index, got {outputs!r}")
        self.outputs = outputs
        if not set(inout).issubset(outputs):
            raise ValueError("Read/write buffers must also be declared as outputs")
        self.inout = inout
        self.core = core
        self.flat_block = flat_block
        self.tune_warps = tune_warps or flat_block is not None
        self.name = f"{kernel.fn.__module__}.{kernel.fn.__name__}"
        # Positions and names of the runtime arguments. Compile-time constants and launch
        # options are never bucketed in the cache key.
        self._runtime_args = {
            key
            for param in getattr(kernel, "params", ())
            if not param.is_constexpr
            for key in (param.num, param.name)
        }
        # Include helpers and host launch constants, not just the JIT body.
        kernel_module = inspect.getmodule(kernel.fn)
        tuner_module = inspect.getmodule(TuneState)
        if kernel_module is None or tuner_module is None:
            raise RuntimeError(f"Cannot resolve the source module of {self.name}")
        source = inspect.getsource(kernel_module) + inspect.getsource(tuner_module)
        self.revision = hashlib.sha256(source.encode()).hexdigest()

    def _profiling_fits(self, args) -> bool:
        """Return whether the private copies that profiling makes fit in half the free memory.

        Profiling holds up to three copies of each output (scratch, and the fixed result for each
        of the two inputs) and one seeded copy of each floating-point input. The other half is
        headroom for compilation, so a call that fits untuned is not turned into an
        out-of-memory error.
        """
        needed = 3 * sum(args[i].numel() * args[i].element_size() for i in self.outputs)
        needed += sum(
            _extent(a) * a.element_size()
            for i, a in enumerate(args)
            if _reads_floats(i, a, self.outputs, self.inout)
        )
        device = args[self.outputs[0]].device
        free = torch.cuda.mem_get_info(device)[0]
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return needed <= free // 2

    def __getitem__(self, grid):
        """Return a launcher for ``grid``: the kernel's own one unless tuning applies."""
        state = _STATE.get()
        enabled = state.enabled if state is not None else autotune_enabled()
        if not enabled or (self.core and (state is None or not state.core)):
            return self.kernel[grid]

        def launch(*args, **kwargs):
            """Launch with the cached or newly selected configuration."""
            if (
                # An output passed by keyword cannot be cloned for benchmarking: launch it fixed.
                len(args) <= max(self.outputs)
                or args[self.outputs[0]].device.type != "cuda"
            ):
                return self.kernel[grid](*args, **kwargs)
            device = args[self.outputs[0]].device
            device_scope = (
                nullcontext()
                if device.index == torch.cuda.current_device()
                else torch.cuda.device(device)
            )
            with device_scope:
                capture = torch.cuda.is_current_stream_capturing()
                phase = state.phase if state is not None else "forward"
                local_key = (
                    _TUNER,
                    os.getpid(),
                    phase,
                    grid,
                    tuple(
                        (
                            (a.shape, a.stride(), a.dtype, a.device)
                            if isinstance(a, torch.Tensor)
                            else a
                        )
                        for a in args
                    ),
                    tuple(sorted(kwargs.items())),
                )
                try:
                    cached = self._launches.get(local_key)
                except TypeError:
                    # An unhashable argument (a list, a dict) has no process-local entry either:
                    # launch the fixed kernel instead of failing the call.
                    return self.kernel[grid](*args, **kwargs)
                if cached is not None:
                    config, runner, options = cached
                    if state is not None and not capture:
                        state.records.append(
                            {
                                "kernel": self.name,
                                "phase": phase,
                                "config": config.to_dict(),
                                "source": "memory",
                            }
                        )
                    return runner(*args, **options)
                identity = _device_identity(device, capture)
                if identity is None:
                    return self.kernel[grid](*args, **kwargs)
                candidates = launch_candidates(self)
                signature = {
                    "kernel": self.name,
                    "phase": state.phase if state is not None else "forward",
                    "revision": self.revision,
                    "device": identity,
                    "args": [
                        _argument_class(a, i in self._runtime_args) for i, a in enumerate(args)
                    ],
                    "kwargs": {
                        k: _argument_class(a, k in self._runtime_args) for k, a in kwargs.items()
                    },
                    # The grid itself follows from the sizes above.
                    "grid": len(grid) if not callable(grid) else "config_grid",
                }

                try:
                    cache_key(signature, candidates)
                except (TypeError, ValueError):
                    # An argument that cannot be hashed (a non-finite float, an arbitrary object)
                    # has no cache entry: launch the fixed kernel instead of failing the call.
                    return self.kernel[grid](*args, **kwargs)

                def run(config, buffers):
                    """Launch ``config`` on private output buffers."""
                    options = {**kwargs, **config.to_dict()}
                    selected_grid = grid
                    if self.flat_block is not None and "BLOCK" in config.to_dict():
                        count = args[self.flat_block]
                        selected_grid = ((count + options["BLOCK"] - 1) // options["BLOCK"],)
                    return self.kernel[selected_grid](*buffers, **options)

                timings = None

                def evaluate(config):
                    """Time ``config``, or return None if its output bytes differ."""
                    nonlocal timings
                    if timings is None:
                        if not self._profiling_fits(args):
                            raise _ProfilingSkipped
                        timings = _profile_candidates(
                            candidates, args, self.outputs, self.inout, run
                        )
                    return timings[config]

                profiling_oom = False
                try:
                    selected = _TUNER.select(
                        signature,
                        candidates,
                        evaluate,
                        persistent=bool(
                            identity["driver"] and (identity["uuid"] or identity["pci_bus_id"])
                        ),
                        capture=capture,
                    )
                except _ProfilingSkipped:
                    # Nothing was cached or persisted, so a later call can still tune.
                    return self.kernel[grid](*args, **kwargs)
                except torch.cuda.OutOfMemoryError:
                    # The estimate passed, but an allocation for the private copies or the timing
                    # graphs failed. Profiling never writes the caller's buffers, and select()
                    # caches and persists nothing when evaluate raises.
                    profiling_oom = True
                if profiling_oom:
                    # Launch after the except block, so the traceback no longer holds the copies.
                    if self.name not in _PROFILING_OOM_WARNED:
                        _PROFILING_OOM_WARNED.add(self.name)
                        _LOG.warning(
                            "Autotune profiling of %s ran out of memory; launching the fixed "
                            "configuration untuned (a later call may tune again)",
                            self.name,
                        )
                    return self.kernel[grid](*args, **kwargs)
                if not capture:
                    options = {**kwargs, **selected.config.to_dict()}
                    selected_grid = grid
                    if self.flat_block is not None and "BLOCK" in selected.config.to_dict():
                        count = args[self.flat_block]
                        selected_grid = ((count + options["BLOCK"] - 1) // options["BLOCK"],)
                    if len(self._launches) >= _MAX_LAUNCHES:
                        self._launches.clear()
                    self._launches[local_key] = (
                        selected.config,
                        self.kernel[selected_grid],
                        options,
                    )
                if state is not None and not capture:
                    state.records.append(
                        {
                            "kernel": self.name,
                            "phase": phase,
                            "config": selected.config.to_dict(),
                            "source": selected.source,
                        }
                    )
                return run(selected.config, args)

        return launch
