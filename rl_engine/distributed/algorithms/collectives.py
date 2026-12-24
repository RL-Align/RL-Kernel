# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import os
import socket
import sys
import threading
from collections.abc import Iterable
from contextlib import nullcontext
from types import ModuleType, TracebackType
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

_SUPPORTED_WORLD_SIZES = (1, 2, 4, 8)
_TORCH_DEVICE_TYPE = torch.device
_DEFAULT_MAX_SIZE_BYTES = 64 * 1024 * 1024
_COLLECTIVE_STAGING_FRAMES = 3
_COLLECTIVE_FRAME_METADATA_BYTES = 4 * 8
_DIRECT_STAGING_MAX_BYTES = 256 * 1024
_REDUCTION_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_REDUCTION_DTYPE_BYTES = {torch.float32: 4, torch.float16: 2, torch.bfloat16: 2}
_COLLECTIVES: dict[tuple[int, int, int, str, int | None, int | None], Any] = {}
DETERMINISTIC_ALL_REDUCE_OP = "rl_kernel::deterministic_all_reduce_"
DETERMINISTIC_STAGING_RESERVE_OP = "rl_kernel::deterministic_staging_reserve_"
DETERMINISTIC_STAGED_ALL_REDUCE_OP = "rl_kernel::deterministic_staged_all_reduce"


def _ipc_allocation_context():
    """IPC handles require resident cudaMalloc storage, not offloadable VMM."""
    module = sys.modules.get("torch_memory_saver")
    saver = getattr(module, "torch_memory_saver", None)
    impl = getattr(saver, "_impl", None)
    binary = getattr(impl, "_binary_wrapper", None)
    active = getattr(getattr(binary, "cdll", None), "tms_get_interesting_region", None)
    if callable(active):
        if active():
            return saver.disable()
        # Turning off the hook does not evict VMM allocations already cached
        # in PyTorch's default pool. A fresh pool must own IPC storage even
        # when allocation hooks are currently disabled (e.g. another Ray call).
        return torch.cuda.use_mem_pool(torch.cuda.MemPool())
    return nullcontext()


@torch.library.custom_op(DETERMINISTIC_ALL_REDUCE_OP, mutates_args={"input"})
def _deterministic_all_reduce_(input: torch.Tensor, collective_handle: int) -> None:
    """Expose the stateful IPC reduction as an explicit graph mutation."""

    from rl_engine import _C

    if torch.version.hip is not None:
        _C.deterministic_collective_rocm_ipc_all_reduce_input(collective_handle, input, input)
    else:
        _C.deterministic_collective_all_reduce_fused(collective_handle, input, input)


@_deterministic_all_reduce_.register_fake
def _deterministic_all_reduce_fake(
    input: torch.Tensor,
    collective_handle: int,
) -> None:
    del input, collective_handle


def deterministic_all_reduce_inplace(
    input: torch.Tensor,
    *,
    collective_handle: int,
) -> torch.Tensor:
    """Run the graph-visible deterministic all-reduce in place."""

    _deterministic_all_reduce_(input, collective_handle)
    return input


@torch.library.custom_op(DETERMINISTIC_STAGING_RESERVE_OP, mutates_args={"staging"})
def _deterministic_staging_reserve_(staging: torch.Tensor, collective_handle: int) -> None:
    """Wait until every peer has finished reading the shared direct-output slot."""

    from rl_engine import _C

    if torch.version.hip is not None:
        _C.deterministic_collective_rocm_ipc_prepare_staged(collective_handle, staging)
    else:
        _C.deterministic_collective_prepare_staged(collective_handle, staging)


@_deterministic_staging_reserve_.register_fake
def _deterministic_staging_reserve_fake(
    staging: torch.Tensor,
    collective_handle: int,
) -> None:
    del staging, collective_handle


@torch.library.custom_op(DETERMINISTIC_STAGED_ALL_REDUCE_OP, mutates_args=())
def _deterministic_staged_all_reduce(
    staging: torch.Tensor,
    collective_handle: int,
) -> torch.Tensor:
    """Reduce a GEMM result already resident in the local CUDA IPC payload."""

    from rl_engine import _C

    output = torch.empty_like(staging)
    if torch.version.hip is not None:
        _C.deterministic_collective_rocm_ipc_all_reduce_staged(collective_handle, staging, output)
    else:
        _C.deterministic_collective_all_reduce_staged(collective_handle, staging, output)
    return output


@_deterministic_staged_all_reduce.register_fake
def _deterministic_staged_all_reduce_fake(
    staging: torch.Tensor,
    collective_handle: int,
) -> torch.Tensor:
    del collective_handle
    return torch.empty_like(staging)


def deterministic_staging_reserve(
    staging: torch.Tensor,
    *,
    collective_handle: int,
) -> torch.Tensor:
    _deterministic_staging_reserve_(staging, collective_handle)
    return staging


def deterministic_all_reduce_staged(
    staging: torch.Tensor,
    *,
    collective_handle: int,
) -> torch.Tensor:
    return _deterministic_staged_all_reduce(staging, collective_handle)


def _npu_available() -> bool:
    """torch.npu only exists after torch_npu is imported; probe defensively."""
    try:
        import torch_npu  # noqa: F401

        return hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        return False


class DeterministicCollective:
    """Correctness-first TP-invariant collectives for one eight-device node.

    TP sizes 1, 2, 4, and 8 use nested prefixes of the same balanced tree.
    A reduction is cross-TP bitwise invariant when every rank input is the
    corresponding contiguous subtree root of one canonical finest-grained
    reduction, as produced by a TBIK-compatible row-parallel kernel. Every
    node evaluates the lower logical subtree before the higher one.

    CUDA: one instance owns a symmetric CUDA IPC staging buffer; the reduction
    kernel reads every peer's staged data directly. Ascend NPU: no device IPC
    exists, so each reduction first gathers every rank's staged input with an
    HCCL all_gather (bitwise-exact data movement) and then applies the same
    fixed-tree kernel locally -- the reduction order never depends on the HCCL
    algorithm. All ranks must call the methods in the same order with matching
    shapes and dtypes. CUDA data operations are enqueued on the caller's
    current stream; calls sharing an instance must be stream ordered, with
    explicit dependencies if the caller switches streams. Device sequence
    handshakes protect staging reuse. First-use signature checks and the
    Ascend path may synchronize the host.
    """

    backend_id = "cuda_ipc_fixed_tree"

    def __init__(
        self,
        group: dist.ProcessGroup | None = None,
        device: torch.device | str | int | None = None,
        *,
        max_size_bytes: int = _DEFAULT_MAX_SIZE_BYTES,
        max_workspace_bytes: int | None = None,
    ) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before collectives")
        if max_size_bytes <= 0:
            raise ValueError("max_size_bytes must be positive")
        if max_workspace_bytes is not None and max_workspace_bytes <= 0:
            raise ValueError("max_workspace_bytes must be positive")

        self.group = group if group is not None else dist.group.WORLD
        self.rank = dist.get_rank(group=self.group)
        self.world_size = dist.get_world_size(group=self.group)
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            raise ValueError(
                "deterministic collectives require world_size in "
                f"{_SUPPORTED_WORLD_SIZES}, got {self.world_size}"
            )
        self.max_size_bytes = int(max_size_bytes)
        self.max_workspace_bytes = (
            int(max_workspace_bytes)
            if max_workspace_bytes is not None
            else min(self.max_size_bytes * self.world_size, _DEFAULT_MAX_SIZE_BYTES)
        )

        is_npu = _npu_available()
        is_cuda = torch.cuda.is_available()
        prefer_cuda = _explicit_device_type(device) == "cuda" and is_cuda
        if is_npu and not prefer_cuda:
            self._backend = "npu"
            normalized_device = torch.device("npu", torch.npu.current_device())
            if device is not None:
                normalized_device = (
                    torch.device("npu", device) if isinstance(device, int) else torch.device(device)
                )
                if normalized_device.type != "npu":
                    raise ValueError(
                        f"deterministic collectives require an NPU device, got {device!r}"
                    )
                if normalized_device.index is None:
                    normalized_device = torch.device("npu", torch.npu.current_device())
                if normalized_device.index != torch.npu.current_device():
                    raise ValueError(
                        "the collective device must be the current NPU device; call "
                        f"torch.npu.set_device({normalized_device.index}) first"
                    )
            self._load_npu_extension()
            self.device = normalized_device
            self._create_npu_state()
        elif is_cuda:
            self._backend = "cuda"
            normalized_device = torch.device("cuda", torch.cuda.current_device())
            if device is not None:
                normalized_device = (
                    torch.device("cuda", device)
                    if isinstance(device, int)
                    else torch.device(device)
                )
                if normalized_device.type != "cuda":
                    raise ValueError(
                        f"deterministic collectives require a CUDA device, got {device!r}"
                    )
                if normalized_device.index is None:
                    normalized_device = torch.device("cuda", torch.cuda.current_device())
                if normalized_device.index != torch.cuda.current_device():
                    raise ValueError(
                        "the collective device must be the current CUDA device; call "
                        f"torch.cuda.set_device({normalized_device.index}) first"
                    )
            self._load_cuda_extension()
            self.device = normalized_device
            self._create_cuda_state()
        else:
            raise RuntimeError("deterministic collectives require CUDA or Ascend NPU devices")

        self._synchronize_ranks()

    # ------------------------------------------------------------------ #
    # Backend setup
    # ------------------------------------------------------------------ #

    def _load_cuda_extension(self) -> None:
        try:
            from rl_engine import _C
        except ImportError as exc:
            raise RuntimeError(
                "the RL-Kernel CUDA extension is required; rebuild with "
                "`pip install --no-build-isolation -e .`"
            ) from exc
        required_symbols = (
            "deterministic_collective_ipc_meta",
            "deterministic_collective_create",
            "deterministic_collective_destroy",
            "deterministic_collective_stage",
            "deterministic_collective_all_reduce",
            "deterministic_collective_prepare_staged",
            "deterministic_collective_all_reduce_staged",
            "deterministic_collective_reduce_scatter",
            "deterministic_collective_all_gather",
            "deterministic_collective_all_gather_many",
        )
        missing = [name for name in required_symbols if not hasattr(_C, name)]
        if missing:
            raise RuntimeError(
                "the RL-Kernel CUDA extension lacks deterministic collectives: "
                + ", ".join(missing)
            )
        self._extension: ModuleType = _C

    def _load_npu_extension(self) -> None:
        try:
            from rl_engine import _C_npu
        except ImportError as exc:
            raise RuntimeError(
                "the RL-Kernel Ascend extension is required; rebuild with "
                "KERNEL_ALIGN_FORCE_ASCEND=1 and `pip install --no-build-isolation -e .`"
            ) from exc
        required_symbols = (
            "deterministic_collective_create",
            "deterministic_collective_destroy",
            "deterministic_collective_stage",
            "deterministic_collective_reduce",
        )
        missing = [name for name in required_symbols if not hasattr(_C_npu, name)]
        if missing:
            raise RuntimeError(
                "the RL-Kernel Ascend extension lacks deterministic collectives: "
                + ", ".join(missing)
            )
        self._extension = _C_npu

    def _create_cuda_state(self) -> None:
        with _ipc_allocation_context():
            self._create_cuda_ipc_state()

    def _create_cuda_ipc_state(self) -> None:
        self._lock = threading.Lock()
        self._handle = 0
        self._validated_signatures: set[tuple[Any, ...]] = set()
        self._direct_staging_views: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}
        self._staging = torch.zeros(
            _COLLECTIVE_STAGING_FRAMES * (self.max_size_bytes + _COLLECTIVE_FRAME_METADATA_BYTES),
            dtype=torch.uint8,
            device=self.device,
        )

        try:
            handle, offset = self._extension.deterministic_collective_ipc_meta(self._staging)
        except RuntimeError as exc:
            module = sys.modules.get("torch_memory_saver")
            saver = getattr(module, "torch_memory_saver", None)
            impl = getattr(saver, "_impl", None)
            binary = getattr(impl, "_binary_wrapper", None)
            active = getattr(getattr(binary, "cdll", None), "tms_get_interesting_region", None)
            add_note = getattr(exc, "add_note", None)
            if callable(add_note):
                add_note(
                    f"IPC allocation: rank={self.rank}, capacity={self.max_size_bytes}, "
                    f"saver={getattr(module, '__file__', None)}, "
                    f"active={active() if callable(active) else None}, "
                    f"LD_PRELOAD={os.environ.get('LD_PRELOAD', '')}"
                )
            raise
        local_meta = {
            "handle": handle,
            "offset": int(offset),
            "capacity": self.max_size_bytes,
            "hostname": socket.gethostname(),
        }
        gathered_meta = self._exchange_meta(local_meta)
        self._validate_meta(gathered_meta)

        handles = [meta["handle"] for meta in gathered_meta]
        offsets = [meta["offset"] for meta in gathered_meta]
        self._handle = self._extension.deterministic_collective_create(
            self._staging,
            handles,
            offsets,
            self.rank,
        )

    def _create_npu_state(self) -> None:
        self.backend_id = "ascend_hccl_gather_fixed_tree"
        self._lock = threading.Lock()
        self._handle = 0
        self._validated_signatures: set[tuple[Any, ...]] = set()
        self._direct_staging_views: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}
        self._npu_workspace: torch.Tensor | None = None
        self._staging = torch.empty(
            self.max_size_bytes,
            dtype=torch.uint8,
            device=self.device,
        )

        # No device IPC on Ascend: exchange capacity, workspace cap, and hostname
        # invariants so all ranks agree on chunking before any HCCL gather.
        local_meta = {
            "capacity": self.max_size_bytes,
            "max_workspace_bytes": self.max_workspace_bytes,
            "hostname": socket.gethostname(),
        }
        gathered_meta = self._exchange_meta(local_meta)
        self._validate_meta(gathered_meta)

        self._handle = self._extension.deterministic_collective_create(
            self._staging,
            self.world_size,
            self.rank,
        )

    def _exchange_meta(self, local_meta: dict[str, Any]) -> list[dict[str, Any]]:
        gathered_meta: list[dict[str, Any] | None] = [None] * self.world_size
        dist.all_gather_object(gathered_meta, local_meta, group=self.group)
        if any(meta is None for meta in gathered_meta):
            raise RuntimeError("failed to exchange collective metadata")
        return [meta for meta in gathered_meta if meta is not None]

    def _validate_meta(self, complete_meta: list[dict[str, Any]]) -> None:
        hostnames = {meta["hostname"] for meta in complete_meta}
        if len(hostnames) != 1:
            raise ValueError("deterministic collectives require all ranks on one host")
        capacities = {meta["capacity"] for meta in complete_meta}
        if capacities != {self.max_size_bytes}:
            raise ValueError("all ranks must use the same max_size_bytes")
        if any("max_workspace_bytes" in meta for meta in complete_meta):
            ws_caps = {meta.get("max_workspace_bytes") for meta in complete_meta}
            if ws_caps != {self.max_workspace_bytes}:
                raise ValueError("all ranks must use the same max_workspace_bytes")

    # ------------------------------------------------------------------ #
    # Public collectives
    # ------------------------------------------------------------------ #

    def prepare_direct_staging_views(
        self,
        shapes: Iterable[tuple[int, ...]],
        *,
        dtype: torch.dtype,
    ) -> None:
        """Materialize stable, graph-capturable views of the local IPC payload."""

        if dtype not in _REDUCTION_DTYPE_BYTES:
            raise TypeError(f"unsupported direct-staging dtype {dtype}")
        element_size = _REDUCTION_DTYPE_BYTES[dtype]
        for raw_shape in shapes:
            shape = tuple(int(dim) for dim in raw_shape)
            numel = 1
            for dim in shape:
                if dim < 0:
                    raise ValueError(f"direct-staging dimensions must be non-negative, got {shape}")
                numel *= dim
            size_bytes = numel * element_size
            if size_bytes > min(self.max_size_bytes, _DIRECT_STAGING_MAX_BYTES):
                continue
            byte_view = self._staging.narrow(
                0,
                _COLLECTIVE_FRAME_METADATA_BYTES,
                size_bytes,
            )
            self._direct_staging_views[(shape, dtype)] = byte_view.view(dtype).view(shape)

    def direct_staging_view(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Return a pre-bound direct-output view, or ``None`` for an uncaptured shape."""

        return self._direct_staging_views.get((tuple(int(dim) for dim in shape), dtype))

    def all_reduce(
        self,
        input: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        validate_signature: bool = True,
    ) -> torch.Tensor:
        """Return the TBIK-compatible fixed-tree sum on every rank.

        Supported dtypes are float32, float16, and bfloat16. ``out`` may alias
        ``input``; the input is staged before the reduction kernel starts.
        Cross-TP invariance requires inputs to follow the class-level subtree
        contract.
        """

        self._check_open()
        if self._backend == "cuda":
            self._validate_reduction_input(input)
            if out is None:
                out = torch.empty_like(input)
            self._validate_output(out, input)
            with self._lock:
                if validate_signature:
                    self._validate_matching_signature("all_reduce", input)
                self._extension.deterministic_collective_all_reduce_fused(self._handle, input, out)
            return out

        local_exc: BaseException | None = None
        try:
            self._validate_reduction_input(input)
            if out is None:
                out = torch.empty_like(input)
            self._validate_output(out, input)
        except Exception as exc:
            local_exc = exc

        with self._lock:
            if validate_signature:
                self._validate_matching_signature("all_reduce", input, local_exc=local_exc)
            elif local_exc is not None:
                raise local_exc
            assert out is not None
            self._extension.deterministic_collective_stage(self._handle, input)
            self._synchronize_ranks()
            self._run_reduction(input, out, slice_offset=0)
            self._synchronize_ranks()
        return out

    def all_gather(
        self,
        input: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        validate_signature: bool = True,
    ) -> torch.Tensor:
        """Gather rank-ordered input bit patterns along dimension 0.

        The result is cross-TP invariant when every TP configuration partitions
        the same global dimension 0 into equal contiguous rank-ordered shards.
        Disabling ``validate_signature=False`` requires caller-guaranteed
        cross-rank shape/emptiness consistency; the default strict path always
        validates across ranks before skipping 0-numel transport.
        """

        self._check_open()
        if self._backend == "cuda":
            self._validate_gather_input(input)
            output_shape = (input.size(0) * self.world_size, *input.shape[1:])
            if out is None:
                out = torch.empty(output_shape, dtype=input.dtype, device=input.device)
            self._validate_sharded_output(out, input, output_shape)
            with self._lock:
                if validate_signature:
                    self._validate_matching_signature("all_gather", input)
                self._extension.deterministic_collective_all_gather_fused(self._handle, input, out)
            return out

        local_exc: BaseException | None = None
        try:
            self._validate_gather_input(input)
            output_shape = (input.size(0) * self.world_size, *input.shape[1:])
            if out is None:
                out = torch.empty(output_shape, dtype=input.dtype, device=input.device)
            self._validate_sharded_output(out, input, output_shape)
        except Exception as exc:
            local_exc = exc

        with self._lock:
            if validate_signature:
                self._validate_matching_signature("all_gather", input, local_exc=local_exc)
            elif local_exc is not None:
                raise local_exc
            assert out is not None
            if input.numel() > 0:
                self._extension.deterministic_collective_stage(self._handle, input)
                self._synchronize_ranks()
                staged = self._staged_view(input).view(input.shape)
                shard = input.size(0)
                slices = [out[index : index + shard] for index in range(0, out.size(0), shard)]
                dist.all_gather(slices, staged, group=self.group)
                self._synchronize_ranks()
        return out

    def all_gather_many(
        self,
        inputs: tuple[torch.Tensor, ...],
        *,
        validate_signature: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        """Gather several tensors with one staging handshake and no packing."""

        if self._backend == "cuda":
            inputs_seq = tuple(inputs)
            if not inputs_seq:
                raise ValueError("all_gather_many requires at least one input")
            outputs = []
            for input in inputs_seq:
                self._validate_gather_input(input)
                output_shape = (input.size(0) * self.world_size, *input.shape[1:])
                output = torch.empty(output_shape, dtype=input.dtype, device=input.device)
                self._validate_sharded_output(output, input, output_shape)
                outputs.append(output)
            with self._lock:
                if validate_signature:
                    self._validate_matching_many_signature("all_gather_many", inputs_seq)
                self._validate_many_capacity(inputs_seq)
                self._extension.deterministic_collective_all_gather_many(
                    self._handle,
                    list(inputs_seq),
                    outputs,
                )
            return tuple(outputs)

        local_exc: BaseException | None = None
        inputs_seq = ()
        outputs = []
        try:
            inputs_seq = tuple(inputs)
            if not inputs_seq:
                raise ValueError("all_gather_many requires at least one input")
            for input in inputs_seq:
                self._validate_gather_input(input)
                output_shape = (input.size(0) * self.world_size, *input.shape[1:])
                output = torch.empty(output_shape, dtype=input.dtype, device=input.device)
                self._validate_sharded_output(output, input, output_shape)
                outputs.append(output)
        except Exception as exc:
            local_exc = exc

        with self._lock:
            if validate_signature:
                self._validate_matching_many_signature(
                    "all_gather_many", inputs_seq, local_exc=local_exc
                )
            elif local_exc is not None:
                raise local_exc
            for inp, out in zip(inputs_seq, outputs, strict=True):
                if inp.numel() == 0:
                    continue
                self._extension.deterministic_collective_stage(self._handle, inp)
                self._synchronize_ranks()
                staged = self._staged_view(inp).view(inp.shape)
                shard = inp.size(0)
                slices = [out[index : index + shard] for index in range(0, out.size(0), shard)]
                dist.all_gather(slices, staged, group=self.group)
                self._synchronize_ranks()
        return tuple(outputs)

    def reduce_scatter(
        self,
        input: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        validate_signature: bool = True,
    ) -> torch.Tensor:
        """TBIK-compatible fixed-tree sum, then a rank-ordered dimension-0 scatter.

        Concatenating all rank outputs is cross-TP invariant when inputs follow
        the class-level subtree contract and the global dimension-0 size is fixed.
        """

        self._check_open()
        if self._backend == "cuda":
            self._validate_reduction_input(input)
            if input.dim() == 0:
                raise ValueError("reduce_scatter input must have at least one dimension")
            if input.size(0) % self.world_size != 0:
                raise ValueError(
                    "reduce_scatter input.size(0) must be divisible by "
                    f"world_size={self.world_size}; got {input.size(0)}"
                )
            output_shape = (input.size(0) // self.world_size, *input.shape[1:])
            if out is None:
                out = torch.empty(output_shape, dtype=input.dtype, device=input.device)
            self._validate_sharded_output(out, input, output_shape)
            with self._lock:
                if validate_signature:
                    self._validate_matching_signature("reduce_scatter", input)
                self._extension.deterministic_collective_stage(self._handle, input)
                self._extension.deterministic_collective_reduce_scatter(self._handle, out)
            return out

        local_exc: BaseException | None = None
        try:
            self._validate_reduction_input(input)
            if input.dim() == 0:
                raise ValueError("reduce_scatter input must have at least one dimension")
            if input.size(0) % self.world_size != 0:
                raise ValueError(
                    "reduce_scatter input.size(0) must be divisible by "
                    f"world_size={self.world_size}; got {input.size(0)}"
                )
            output_shape = (input.size(0) // self.world_size, *input.shape[1:])
            if out is None:
                out = torch.empty(output_shape, dtype=input.dtype, device=input.device)
            self._validate_sharded_output(out, input, output_shape)
        except Exception as exc:
            local_exc = exc

        with self._lock:
            if validate_signature:
                self._validate_matching_signature("reduce_scatter", input, local_exc=local_exc)
            elif local_exc is not None:
                raise local_exc
            assert out is not None
            self._extension.deterministic_collective_stage(self._handle, input)
            self._synchronize_ranks()
            self._run_reduction(input, out, slice_offset=self.rank * out.numel())
            self._synchronize_ranks()
        return out

    def reduce_scatter_many(
        self,
        inputs: tuple[torch.Tensor, ...],
        *,
        validate_signature: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        """Reduce-scatter several tensors through the single-tensor ABI."""

        if self._backend == "cuda":
            inputs_seq = tuple(inputs)
            if not inputs_seq:
                raise ValueError("reduce_scatter_many requires at least one input")
            return tuple(
                self.reduce_scatter(input, validate_signature=validate_signature)
                for input in inputs_seq
            )

        local_exc: BaseException | None = None
        inputs_seq = ()
        try:
            inputs_seq = tuple(inputs)
            if not inputs_seq:
                raise ValueError("reduce_scatter_many requires at least one input")
            for inp in inputs_seq:
                self._validate_reduction_input(inp)
                if inp.dim() == 0:
                    raise ValueError("reduce_scatter input must have at least one dimension")
                if inp.size(0) % self.world_size != 0:
                    raise ValueError(
                        "reduce_scatter input.size(0) must be divisible by "
                        f"world_size={self.world_size}; got {inp.size(0)}"
                    )
        except Exception as exc:
            local_exc = exc
        with self._lock:
            if validate_signature:
                self._validate_matching_many_signature(
                    "reduce_scatter_many", inputs_seq, local_exc=local_exc
                )
            elif local_exc is not None:
                raise local_exc
        return tuple(
            self.reduce_scatter(input, validate_signature=False) for input in inputs_seq
        )

    # ------------------------------------------------------------------ #
    # Backend helpers
    # ------------------------------------------------------------------ #

    def _staged_view(self, input: torch.Tensor) -> torch.Tensor:
        """The staged input as a typed view of the staging buffer."""
        return self._staging.narrow(0, 0, input.numel() * input.element_size()).view(input.dtype)

    def _npu_workspace_for(self, dtype: torch.dtype, required_elements: int) -> torch.Tensor:
        element_size = torch.empty((), dtype=dtype).element_size()
        required_bytes = required_elements * element_size
        ws = self._npu_workspace
        if ws is None or ws.numel() < required_bytes:
            ws = torch.empty(required_bytes, dtype=torch.uint8, device=self.device)
            self._npu_workspace = ws
        return ws[:required_bytes].view(dtype)

    def _run_reduction(
        self,
        input: torch.Tensor,
        out: torch.Tensor,
        *,
        slice_offset: int,
    ) -> None:
        """NPU reduction: bounded-workspace chunked HCCL gather + fixed-tree kernel."""
        total_elements = input.numel()
        if total_elements == 0 or out.numel() == 0:
            return
        element_size = input.element_size()
        chunk_elements = self.max_workspace_bytes // (self.world_size * element_size)
        if chunk_elements <= 0:
            raise ValueError(
                f"max_workspace_bytes={self.max_workspace_bytes} is too small for "
                f"world_size={self.world_size} and element_size={element_size}"
            )
        staged_flat = self._staged_view(input)
        out_flat = out.view(-1)
        out_start = slice_offset
        out_end = slice_offset + out_flat.numel()

        if total_elements <= chunk_elements:
            gathered_flat = self._npu_workspace_for(input.dtype, self.world_size * total_elements)
            gathered = gathered_flat.reshape(self.world_size, total_elements)
            dist.all_gather(list(gathered.unbind(0)), staged_flat, group=self.group)
            self._extension.deterministic_collective_reduce(
                self._handle,
                gathered,
                out,
                slice_offset,
            )
            return

        for chunk_idx, start in enumerate(range(0, total_elements, chunk_elements)):
            if chunk_idx > 0 and self.device.type == "npu":
                # Ensure previous chunk's reduction kernel finished reading _npu_workspace.
                torch.npu.current_stream(self.device).synchronize()
            end = min(start + chunk_elements, total_elements)
            chunk_len = end - start
            chunk_staged = staged_flat[start:end].contiguous()
            gathered_flat = self._npu_workspace_for(input.dtype, self.world_size * chunk_len)
            gathered = gathered_flat.reshape(self.world_size, chunk_len)
            dist.all_gather(list(gathered.unbind(0)), chunk_staged, group=self.group)
            ov_start = max(start, out_start)
            ov_end = min(end, out_end)
            if ov_start < ov_end:
                local_sub = gathered[:, ov_start - start : ov_end - start].contiguous()
                # Fixed-tree reduction is element-wise across ranks, so chunked
                # fixed_tree_reduce is bitwise identical to the unchunked contract.
                fixed_tree_reduce = _resolve_hccl_attr("fixed_tree_reduce")
                out_flat[ov_start - out_start : ov_end - out_start].copy_(
                    fixed_tree_reduce(local_sub)
                )

    def close(self) -> None:
        """Release the collective state (and CUDA IPC mappings) after the last call."""

        handle = getattr(self, "_handle", 0)
        if not handle:
            return
        if self._backend == "cuda":
            torch.cuda.synchronize(self.device)
        else:
            torch.npu.synchronize(self.device)
        self._handle = 0
        self._npu_workspace = None
        self._extension.deterministic_collective_destroy(handle)

    def __enter__(self) -> DeterministicCollective:
        self._check_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _check_open(self) -> None:
        if not getattr(self, "_handle", 0):
            raise RuntimeError("deterministic collective is closed")

    def _validate_reduction_input(self, input: torch.Tensor) -> None:
        if not isinstance(input, torch.Tensor):
            raise TypeError(f"input must be a torch.Tensor, got {type(input)!r}")
        if input.device != self.device:
            raise ValueError(f"input must be on {self.device}, got {input.device}")
        if not input.is_contiguous():
            raise ValueError("input must be contiguous")
        if input.dtype not in _REDUCTION_DTYPES:
            raise TypeError(
                "deterministic reductions support float32, float16, and bfloat16; "
                f"got {input.dtype}"
            )
        input_bytes = input.numel() * input.element_size()
        if input_bytes > self.max_size_bytes:
            raise ValueError(
                f"input requires {input_bytes} bytes but max_size_bytes={self.max_size_bytes}"
            )

    def _validate_gather_input(self, input: torch.Tensor) -> None:
        if not isinstance(input, torch.Tensor):
            raise TypeError(f"input must be a torch.Tensor, got {type(input)!r}")
        if input.device != self.device:
            raise ValueError(f"input must be on {self.device}, got {input.device}")
        if not input.is_contiguous():
            raise ValueError("input must be contiguous")
        if input.dim() == 0:
            raise ValueError("all_gather input must have at least one dimension")
        input_bytes = input.numel() * input.element_size()
        if input_bytes > self.max_size_bytes:
            raise ValueError(
                f"input requires {input_bytes} bytes but max_size_bytes={self.max_size_bytes}"
            )

    def _validate_output(self, output: torch.Tensor, input: torch.Tensor) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"out must be a torch.Tensor, got {type(output)!r}")
        if output.device != input.device:
            raise ValueError("out must be on the same device as input")
        if output.dtype != input.dtype:
            raise TypeError("out must have the same dtype as input")
        if output.shape != input.shape:
            raise ValueError("out must have the same shape as input")
        if not output.is_contiguous():
            raise ValueError("out must be contiguous")
        if self._backend == "npu":
            _resolve_hccl_attr("_validate_writable_out_tensor")(output, "out")

    def _validate_sharded_output(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        output_shape: tuple[int, ...],
    ) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"out must be a torch.Tensor, got {type(output)!r}")
        if output.device != input.device:
            raise ValueError("out must be on the same device as input")
        if output.dtype != input.dtype:
            raise TypeError("out must have the same dtype as input")
        if output.shape != output_shape:
            raise ValueError(f"out must have shape {output_shape}, got {tuple(output.shape)}")
        if not output.is_contiguous():
            raise ValueError("out must be contiguous")
        if self._backend == "npu":
            _resolve_hccl_attr("_validate_writable_out_tensor")(output, "out")

    def _validate_matching_signature(
        self,
        op_name: str,
        input: torch.Tensor,
        *,
        local_exc: BaseException | None = None,
    ) -> None:
        if self._backend == "cuda":
            if local_exc is not None:
                raise local_exc
            signature = (op_name, tuple(input.shape), str(input.dtype), input.numel())
            if signature in self._validated_signatures:
                return
            signatures: list[tuple[Any, ...] | None] = [None] * self.world_size
            dist.all_gather_object(signatures, signature, group=self.group)
            if any(peer_signature != signature for peer_signature in signatures):
                raise ValueError(
                    f"all ranks must call {op_name} with matching shapes and dtypes; "
                    f"got {signatures}"
                )
            self._validated_signatures.add(signature)
            return

        # On Ascend NPU, carry local validation status in the handshake so a
        # unilateral local error never leaves peers blocked or desynchronized.
        payload = (
            None
            if local_exc is not None
            else (op_name, tuple(input.shape), str(input.dtype), input.numel())
        )
        local_error = None if local_exc is None else f"{type(local_exc).__name__}: {local_exc}"
        gathered: list[Any] = [None] * self.world_size
        dist.all_gather_object(gathered, (payload, local_error), group=self.group)
        if local_exc is not None:
            raise local_exc
        peer_errors = [
            (r, item[1]) for r, item in enumerate(gathered) if isinstance(item, tuple) and item[1]
        ]
        if peer_errors:
            detail = "; ".join(f"rank {r}: {err}" for r, err in peer_errors)
            raise ValueError(f"collective {op_name} aborted due to peer validation error: {detail}")
        peer_payloads = [item[0] if isinstance(item, tuple) else item for item in gathered]
        if any(peer_sig != payload for peer_sig in peer_payloads):
            raise ValueError(
                f"all ranks must call {op_name} with matching shapes and dtypes; "
                f"got {peer_payloads}"
            )

    def _validate_matching_many_signature(
        self,
        op_name: str,
        inputs: tuple[torch.Tensor, ...],
        *,
        local_exc: BaseException | None = None,
    ) -> None:
        if self._backend == "cuda":
            if local_exc is not None:
                raise local_exc
            signature = (
                op_name,
                tuple((tuple(input.shape), str(input.dtype), input.numel()) for input in inputs),
            )
            if signature in self._validated_signatures:
                return
            signatures: list[tuple[Any, ...] | None] = [None] * self.world_size
            dist.all_gather_object(signatures, signature, group=self.group)
            if any(peer_signature != signature for peer_signature in signatures):
                raise ValueError(
                    f"all ranks must call {op_name} with matching tensors; got {signatures}"
                )
            self._validated_signatures.add(signature)
            return

        payload = (
            None
            if local_exc is not None
            else (
                op_name,
                len(inputs),
                tuple((tuple(t.shape), str(t.dtype), t.numel()) for t in inputs),
            )
        )
        local_error = None if local_exc is None else f"{type(local_exc).__name__}: {local_exc}"
        gathered: list[Any] = [None] * self.world_size
        dist.all_gather_object(gathered, (payload, local_error), group=self.group)
        if local_exc is not None:
            raise local_exc
        peer_errors = [
            (r, item[1]) for r, item in enumerate(gathered) if isinstance(item, tuple) and item[1]
        ]
        if peer_errors:
            detail = "; ".join(f"rank {r}: {err}" for r, err in peer_errors)
            raise ValueError(f"collective {op_name} aborted due to peer validation error: {detail}")
        peer_payloads = [item[0] if isinstance(item, tuple) else item for item in gathered]
        if any(peer_sig != payload for peer_sig in peer_payloads):
            raise ValueError(
                f"all ranks must call {op_name} with matching tensors; got {peer_payloads}"
            )

    def _validate_many_capacity(self, inputs: tuple[torch.Tensor, ...]) -> None:
        total_bytes = 0
        for input in inputs:
            total_bytes = (total_bytes + 15) & ~15
            total_bytes += input.numel() * input.element_size()
        if total_bytes > self.max_size_bytes:
            raise ValueError(
                f"inputs require {total_bytes} bytes but max_size_bytes={self.max_size_bytes}"
            )

    def _synchronize_ranks(self) -> None:
        if self._backend == "cuda":
            torch.cuda.synchronize(self.device)
            backend = dist.get_backend(self.group)
            if backend == dist.Backend.NCCL or str(backend).lower() == "nccl":
                dist.barrier(group=self.group, device_ids=[self.device.index])
            else:
                dist.barrier(group=self.group)
        else:
            torch.npu.synchronize(self.device)
            dist.barrier(group=self.group)


def _explicit_device_type(device: torch.device | str | int | None) -> str | None:
    """Return explicit device type when specified, or None for None/int."""
    if isinstance(device, _TORCH_DEVICE_TYPE):
        return device.type
    if isinstance(device, str):
        prefix = device.strip().split(":", 1)[0].lower()
        return prefix or None
    dev_type = getattr(device, "type", None)
    if isinstance(dev_type, str):
        return dev_type.lower() or None
    return None


def _validate_max_workspace_bytes(max_workspace_bytes: int | None) -> int | None:
    if max_workspace_bytes is None:
        return None
    if isinstance(max_workspace_bytes, bool) or not isinstance(max_workspace_bytes, int):
        raise ValueError("max_workspace_bytes must be a positive integer when provided")
    if max_workspace_bytes <= 0:
        raise ValueError("max_workspace_bytes must be positive")
    return max_workspace_bytes


def create_deterministic_collective(
    group: dist.ProcessGroup | None = None,
    device: torch.device | str | int | None = None,
    *,
    max_size_bytes: int = _DEFAULT_MAX_SIZE_BYTES,
    max_workspace_bytes: int | None = None,
) -> Any:
    """Create the deterministic collective for the active accelerator."""

    max_workspace_bytes = _validate_max_workspace_bytes(max_workspace_bytes)
    dev_type = _explicit_device_type(device)
    if (dev_type == "cuda" or not _npu_available()) and getattr(
        torch.version, "hip", None
    ) is not None:
        return RCCLDeterministicCollective(
            group=group,
            device=device,
            max_size_bytes=max_size_bytes,
            max_workspace_bytes=max_workspace_bytes,
        )

    if dev_type == "npu" or (dev_type is None and _npu_available()):
        ascend_cls = _resolve_hccl_attr("AscendDeterministicCollective")
        return ascend_cls(
            group=group,
            device=device,
            max_size_bytes=max_size_bytes,
            max_workspace_bytes=max_workspace_bytes,
        )

    return DeterministicCollective(
        group=group,
        device=device,
        max_size_bytes=max_size_bytes,
        max_workspace_bytes=max_workspace_bytes,
    )


def _normalize_group_device(
    device: torch.device | str | int | None,
    *,
    default_type: str,
) -> tuple[str, int | None, torch.device | str]:
    """Normalize a group device into (device_type, device_index, resolved_device)."""
    if device is None:
        device_type = default_type
        device_index: int | None = (
            torch.npu.current_device()
            if device_type == "npu"
            else torch.cuda.current_device()
        )
    elif isinstance(device, int) and not isinstance(device, bool):
        device_type = default_type
        device_index = device
    elif isinstance(device, _TORCH_DEVICE_TYPE):
        device_type = device.type
        device_index = device.index
    elif isinstance(device, str):
        raw = device.strip()
        if ":" in raw:
            dev_type_raw, idx_raw = raw.split(":", 1)
            device_type = dev_type_raw.lower()
            device_index = int(idx_raw)
        else:
            device_type = raw.lower()
            device_index = None
    elif isinstance(getattr(device, "type", None), str):
        device_type = device.type.lower()
        device_index = getattr(device, "index", None)
    else:
        normalized = torch.device(device)
        device_type = normalized.type
        device_index = normalized.index

    if device_index is None:
        if device_type == "npu":
            device_index = torch.npu.current_device()
        elif device_type == "cuda":
            device_index = torch.cuda.current_device()

    resolved_device: torch.device | str
    if device_index is None:
        try:
            resolved_device = torch.device(device_type)
        except RuntimeError:
            resolved_device = device_type
    else:
        try:
            resolved_device = torch.device(device_type, device_index)
        except RuntimeError:
            resolved_device = f"{device_type}:{device_index}"
    return device_type, device_index, resolved_device


def _cached_workspace_budget_matches(cached: Any, max_workspace_bytes: int | None) -> bool:
    """Reject cache reuse when the cached workspace cap differs from the request."""
    if max_workspace_bytes is None:
        return True
    cached_budget = getattr(cached, "max_workspace_bytes", None)
    return (
        not isinstance(cached_budget, bool)
        and isinstance(cached_budget, int)
        and cached_budget == max_workspace_bytes
    )


def collective_for_group(
    group: dist.ProcessGroup | None,
    *,
    min_size_bytes: int = 0,
    minimum_capacity_bytes: int = _DEFAULT_MAX_SIZE_BYTES,
    device: torch.device | str | int | None = None,
    max_workspace_bytes: int | None = None,
) -> Any | None:
    """Return the process-local platform collective shared by hot-path ops."""

    if group is None:
        return None
    if min_size_bytes < 0:
        raise ValueError("min_size_bytes must be non-negative")
    if minimum_capacity_bytes <= 0:
        raise ValueError("minimum_capacity_bytes must be positive")
    max_workspace_bytes = _validate_max_workspace_bytes(max_workspace_bytes)

    rank = dist.get_rank(group=group)
    world_size = dist.get_world_size(group=group)
    use_npu = _npu_available()
    default_type = "npu" if use_npu else "cuda"
    device_type, device_index, resolved_device = _normalize_group_device(
        device, default_type=default_type
    )
    key = (id(group), rank, world_size, device_type, device_index, max_workspace_bytes)
    cached = _COLLECTIVES.get(key)
    if (
        cached is not None
        and cached.max_size_bytes >= min_size_bytes
        and _cached_workspace_budget_matches(cached, max_workspace_bytes)
    ):
        return cached
    # Borrowers such as Attention autograd contexts can outlive this cache
    # entry. Replacing an undersized entry must not invalidate those live
    # references; normal Python ownership closes it after the last borrower.

    collective = create_deterministic_collective(
        group=group,
        device=resolved_device,
        max_size_bytes=max(minimum_capacity_bytes, min_size_bytes),
        max_workspace_bytes=max_workspace_bytes,
    )
    _COLLECTIVES[key] = collective
    return collective


# Keep the public API provided by the ROCm test branch while leaving the CUDA
# implementation above identical to PR377. The ROCm classes own no device
# resources until constructed, so importing their definitions has no hot-path
# or accelerator side effect. Ascend/HCCL symbols are resolved lazily to avoid
# circular imports between transports and algorithms.collectives.
from rl_engine.distributed.transports.rccl import (  # noqa: E402
    RCCLDeterministicCollective,
    TorchDistributedDeterministicCollective,
)

_HCCL_EXPORTS = frozenset(
    {
        "AscendDeterministicCollective",
        "CollectiveAccounting",
        "CollectiveCallRecord",
        "fixed_tree_reduce",
    }
)


def _resolve_hccl_attr(name: str) -> Any:
    if name in globals():
        return globals()[name]
    from rl_engine.distributed.transports import hccl as _hccl

    return getattr(_hccl, name)


def __getattr__(name: str) -> Any:
    if name in _HCCL_EXPORTS:
        return _resolve_hccl_attr(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

if TYPE_CHECKING:
    from rl_engine.distributed.transports.hccl import (
        AscendDeterministicCollective,
        CollectiveAccounting,
        CollectiveCallRecord,
        fixed_tree_reduce,
    )


__all__ = [
    "AscendDeterministicCollective",
    "CollectiveAccounting",
    "CollectiveCallRecord",
    "DETERMINISTIC_ALL_REDUCE_OP",
    "DeterministicCollective",
    "RCCLDeterministicCollective",
    "TorchDistributedDeterministicCollective",
    "collective_for_group",
    "create_deterministic_collective",
    "deterministic_all_reduce_inplace",
    "fixed_tree_reduce",
]
