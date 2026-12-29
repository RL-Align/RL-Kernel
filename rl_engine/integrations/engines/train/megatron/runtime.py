# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Megatron runtime hooks installed without editing Megatron source files."""

from __future__ import annotations

import importlib
import io
import logging
import os
import pathlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from types import MethodType
from typing import Any

import torch

from rl_engine.distributed.algorithms import canonical_cp
from rl_engine.integrations.common.linear_logp import LinearLogpWrapper
from rl_engine.integrations.common.operators import (
    _is_npu_tensor,
    _npu_available,
    _strict_attention_projection_op,
)
from rl_engine.integrations.common.rope import require_sm90_rope, sm90_rope_operator
from rl_engine.integrations.common.runtime import UnsupportedGroupPath, resolve_group_preflight
from rl_engine.integrations.common.state import get_active_integration, set_active_integration
from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
from rl_engine.integrations.engines.train.megatron.operators import (
    _MEGATRON_TP_OUTPUT_PROJECTION_COLLECTIVE_ATTR,
    _MEGATRON_TP_QKV_DGRAD_COLLECTIVE_ATTR,
    MegatronAttentionOperator,
    MegatronFFNOperator,
    MegatronLogpOperator,
    _fused_rms_norm_input,
    _fused_rms_norm_rejection,
    _route_fused_rms_norm,
)
from rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider import _provider_impl
from rl_engine.runtime.groups import OperatorGroup
from rl_engine.runtime.plan import IntegrationPlan

G1, G2, G3, G4, G5, _, _ = OperatorGroup

logger = logging.getLogger(__name__)
_PATCH_MARKER = "__rl_kernel_original_forward__"
_STRICT_ATTENTION_PATCH_MARKER = "__rl_kernel_original_strict_attention_init__"
_STRICT_ATTENTION_PROJECTION_MARKER = "__rl_kernel_strict_attention_projection__"
_STRICT_ATTENTION_CORE_MARKER = "__rl_kernel_strict_attention_core__"
_STRICT_TE_RMS_NORM_PATCH_MARKER = "__rl_kernel_original_strict_rms_norm_forward__"
_STRICT_LOGP_OUTPUT_PATCH_MARKER = "__rl_kernel_original_strict_logp_output_forward__"
_STRICT_LOGP_REUSABLE_MARKER = "__rl_kernel_reusable_local_logits__"
_NPU_OUTPUT_LAYER_MARKER = "_rlk_npu_output_layer"
_NPU_LOGP_PATCH_MARKER = "_rlk_npu_logp_patched"
_STRICT_ROCM_ROPE_PATCH_MARKER = "__rl_kernel_original_rocm_rope_apply__"
_STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER = "__rl_kernel_original_layer_diagnostic_forward__"
_LOGP_PROVIDER_HOOK = (
    "rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider.provider"
)
_FUSED_LOGP_HOOK = "megatron.core.transformer.linear_cross_entropy.LinearCrossEntropyModule.forward"


class _MegatronInstall:
    def __init__(self) -> None:
        self.integration: MegatronIntegration | None = None
        self._finalize: list[Callable[[], None]] = []
        self._rollback: list[Callable[[], None]] = []
        self._rollback_failed = False

    def on_commit(self, finish: Callable[[], None]) -> None:
        self._finalize.append(finish)

    def on_rollback(self, undo: Callable[[], None]) -> None:
        self._rollback.append(undo)

    def patch_attribute(self, target: Any, name: str, value: Any) -> None:
        own_attributes = vars(target)
        if name in own_attributes:
            previous = own_attributes[name]
            self.on_rollback(lambda: setattr(target, name, previous))
        else:

            def remove_attribute() -> None:
                if name in vars(target):
                    delattr(target, name)

            self.on_rollback(remove_attribute)
        setattr(target, name, value)

    @contextmanager
    def savepoint(self) -> Iterator[_MegatronInstall]:
        watermark = len(self._rollback)
        pending = len(self._finalize)
        integration = self.integration
        try:
            yield self
        except BaseException:
            del self._finalize[pending:]
            self.integration = integration
            self.rollback(watermark)
            raise

    def commit(self) -> None:
        if self._rollback_failed:
            raise RuntimeError("Megatron installation could not restore a nested change")
        for finish in self._finalize:
            finish()
        if self.integration is not None:
            set_active_integration(
                "megatron",
                self.integration,
                before_publish=self.integration.activate_persistence,
            )

    def rollback(self, watermark: int = 0) -> None:
        while len(self._rollback) > watermark:
            undo = self._rollback.pop()
            try:
                undo()
            except BaseException:
                self._rollback_failed = True
                logger.exception("Failed to restore a Megatron installation change")


_INSTALL_LOCK = RLock()
_INSTALL_TRANSACTION: ContextVar[_MegatronInstall | None] = ContextVar(
    "megatron_install_transaction", default=None
)

_PREPARED_INSTALL: _PreparedMegatronInstall | None = None


class _PreparedMegatronInstall:
    def __init__(self) -> None:
        self._transaction = _MegatronInstall()
        self._finished = False

    @contextmanager
    def phase(self) -> Iterator[_MegatronInstall]:
        global _PREPARED_INSTALL
        with _INSTALL_LOCK:
            if self._finished or _PREPARED_INSTALL is not self:
                raise RuntimeError("prepared Megatron installation is no longer active")
            if _INSTALL_TRANSACTION.get() is not None:
                raise RuntimeError(
                    "cannot enter a prepared installation inside another transaction"
                )
            token = _INSTALL_TRANSACTION.set(self._transaction)
            try:
                yield self._transaction
            except BaseException:
                self._transaction.rollback()
                self._finished = True
                _PREPARED_INSTALL = None
                raise
            finally:
                _INSTALL_TRANSACTION.reset(token)

    def commit(self) -> None:
        global _PREPARED_INSTALL
        with _INSTALL_LOCK:
            if self._finished or _PREPARED_INSTALL is not self:
                raise RuntimeError("prepared Megatron installation is no longer active")
            try:
                self._transaction.commit()
            except BaseException:
                self._transaction.rollback()
                raise
            finally:
                self._finished = True
                _PREPARED_INSTALL = None

    def abort(self) -> None:
        global _PREPARED_INSTALL
        with _INSTALL_LOCK:
            if not self._finished:
                if _PREPARED_INSTALL is not self:
                    raise RuntimeError("prepared Megatron installation is no longer active")
                try:
                    self._transaction.rollback()
                finally:
                    self._finished = True
                    _PREPARED_INSTALL = None


def prepare_megatron_install() -> _PreparedMegatronInstall:
    global _PREPARED_INSTALL
    with _INSTALL_LOCK:
        if _INSTALL_TRANSACTION.get() is not None or _PREPARED_INSTALL is not None:
            raise RuntimeError("a Megatron installation is already in progress")
        prepared = _PreparedMegatronInstall()
        _PREPARED_INSTALL = prepared
        return prepared


@contextmanager
def megatron_install_transaction() -> Iterator[_MegatronInstall]:
    """Commit once, after the outermost caller has completed its startup checks."""
    transaction = _INSTALL_TRANSACTION.get()
    if transaction is not None:
        with transaction.savepoint():
            yield transaction
        return

    with _INSTALL_LOCK:
        if _PREPARED_INSTALL is not None:
            raise RuntimeError("a prepared Megatron installation is already in progress")
        transaction = _MegatronInstall()
        token = _INSTALL_TRANSACTION.set(transaction)
        try:
            yield transaction
            transaction.commit()
        except BaseException:
            transaction.rollback()
            raise
        finally:
            _INSTALL_TRANSACTION.reset(token)


def staged_megatron_install() -> MegatronIntegration | None:
    """The integration staged on the current transaction, if one is in flight."""
    transaction = _INSTALL_TRANSACTION.get()
    if transaction is None:
        return None
    return transaction.integration


def discard_staged_megatron_install() -> None:
    """Undo every staged change of the current transaction and drop its integration.

    For a caller that staged an install it must no longer commit: the undo runs
    immediately, so even an enclosing transaction that exits without error
    publishes nothing.
    """
    transaction = _INSTALL_TRANSACTION.get()
    if transaction is not None:
        transaction.integration = None
        transaction._finalize.clear()
        transaction.rollback(0)


def _patch_attribute(target: Any, name: str, value: Any) -> None:
    transaction = _INSTALL_TRANSACTION.get()
    if transaction is None:
        setattr(target, name, value)
    else:
        transaction.patch_attribute(target, name, value)


def _normalize_optional_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
    return None if isinstance(bias, torch.Tensor) and bias.numel() == 0 else bias


def _module_skips_bias_add(module: Any) -> bool:
    return any(
        bool(getattr(module, name, False))
        for name in ("skip_bias_add", "te_return_bias", "return_bias")
    )


def _add_optional_bias(output: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return output if bias is None else (output + bias).to(output.dtype)


def _returned_projection_bias(
    output: torch.Tensor, bias: torch.Tensor | None, skip_bias_add: bool
) -> torch.Tensor | None:
    if not skip_bias_add or bias is None:
        return None
    return bias if bias.dtype == output.dtype else bias.to(dtype=output.dtype)


def _alignment_diagnostics_enabled() -> bool:
    value = os.getenv(
        "RL_KERNEL_LAYER_ALIGNMENT_DIAGNOSTICS",
        os.getenv("RL_KERNEL_ALIGNMENT_DIAGNOSTICS", ""),
    )
    return value.strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _diagnostic_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return int(os.getenv("RANK", "0"))


def _diagnostic_rows(row_count: int) -> torch.Tensor:
    requested = os.getenv("RL_KERNEL_ALIGNMENT_ROWS", "").strip()
    rows: list[int] = []
    for part in requested.split(",") if requested else ():
        start_text, separator, end_text = part.strip().partition("-")
        try:
            start = int(start_text)
            end = int(end_text) if separator else start
        except ValueError:
            continue
        rows.extend(range(max(start, 0), min(end + 1, row_count)))
    if not rows:
        rows = list(range(max(0, row_count - min(row_count, 64)), row_count))
    return torch.tensor(sorted(set(rows)), dtype=torch.long)


def _save_megatron_layer_diagnostic(
    instance: Any,
    input_value: torch.Tensor,
    output_value: torch.Tensor,
    intermediates: dict[str, torch.Tensor] | None = None,
) -> None:
    if not _alignment_diagnostics_enabled():
        return
    root = os.getenv("RL_KERNEL_ALIGNMENT_DIAGNOSTICS_DIR", "").strip()
    if not root:
        return
    layer = int(getattr(instance, "layer_number", 0)) - 1
    requested_layers = os.getenv("RL_KERNEL_ALIGNMENT_LAYERS", "").strip()
    if requested_layers:
        try:
            enabled_layers = {int(value.strip()) for value in requested_layers.split(",")}
        except ValueError as exc:
            raise RuntimeError(
                "RL_KERNEL_ALIGNMENT_LAYERS must be comma-separated integers"
            ) from exc
        if layer not in enabled_layers:
            return
    if input_value.ndim == 3:
        if input_value.size(1) != 1 or output_value.size(1) != 1:
            raise RuntimeError("Megatron alignment diagnostics require batch size one")
        input_rows = input_value[:, 0]
        output_rows = output_value[:, 0]
    elif input_value.ndim == 2:
        input_rows = input_value
        output_rows = output_value
    else:
        raise RuntimeError("Megatron layer diagnostics require [S,B,H] or [T,H]")
    call_index = int(getattr(instance, "__rl_kernel_layer_diagnostic_call__", 0))
    instance.__rl_kernel_layer_diagnostic_call__ = call_index + 1
    indices_cpu = _diagnostic_rows(int(input_rows.size(0)))
    indices = indices_cpu.to(device=input_rows.device)
    rank = _diagnostic_rank()
    payload = {
        "schema_version": "rlkernel.layer_alignment_diagnostic.v1",
        "framework": "megatron",
        "rank": rank,
        "layer": layer,
        "call_index": call_index,
        "row_indices": indices_cpu,
        "input": input_rows.detach().index_select(0, indices).cpu(),
        "output": output_rows.detach().index_select(0, indices).cpu(),
    }
    for name, value in (intermediates or {}).items():
        rows = value.detach()
        if rows.ndim >= 3 and rows.size(1) == 1:
            rows = rows[:, 0]
        if rows.ndim < 2 or rows.size(0) != input_rows.size(0):
            raise RuntimeError(
                f"Megatron layer diagnostic {name} does not expose the token axis first"
            )
        payload[name] = rows.index_select(0, indices).cpu()
    output_dir = pathlib.Path(root) / "layers"
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        payload,
        output_dir
        / (f"megatron-pid{os.getpid()}-rank{rank:05d}-layer{layer:02d}-call{call_index:08d}.pt"),
    )


def _patch_layer_alignment_diagnostics() -> None:
    if not _alignment_diagnostics_enabled():
        return
    from megatron.core.transformer.transformer_layer import TransformerLayer

    if hasattr(TransformerLayer, _STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER):
        return
    original = TransformerLayer.forward

    def wrapped(instance: Any, *args: Any, **kwargs: Any) -> Any:
        input_value = args[0] if args else kwargs.get("hidden_states")
        intermediates: dict[str, torch.Tensor] = {}
        handles: list[Any] = []

        def tensor_result(value: Any) -> torch.Tensor | None:
            candidate = value[0] if isinstance(value, tuple) else value
            return candidate if isinstance(candidate, torch.Tensor) else None

        if int(getattr(instance, "layer_number", 0)) == 1:
            attention = instance.self_attention
            qkv_projection = attention.linear_qkv
            core_attention = attention.core_attention
            mlp = instance.mlp

            def qkv_hook(_module: Any, hook_args: tuple[Any, ...], hook_result: Any) -> None:
                qkv = tensor_result(hook_result)
                if qkv is not None and hook_args and isinstance(hook_args[0], torch.Tensor):
                    intermediates["attention_norm"] = _fused_rms_norm_input(
                        qkv_projection, hook_args[0], "linear_qkv"
                    )
                    intermediates["qkv"] = qkv

            def core_hook(
                _module: Any,
                hook_args: tuple[Any, ...],
                hook_kwargs: dict[str, Any],
                hook_result: Any,
            ) -> None:
                names = ("query", "key", "value")
                for index, name in enumerate(names):
                    value = hook_args[index] if len(hook_args) > index else hook_kwargs.get(name)
                    if isinstance(value, torch.Tensor):
                        intermediates[name] = value
                output = tensor_result(hook_result)
                if output is not None:
                    intermediates["attention_core"] = output

            def attention_hook(_module: Any, _args: tuple[Any, ...], hook_result: Any) -> None:
                output = tensor_result(hook_result)
                if output is not None:
                    intermediates["attention_output"] = output

            def mlp_hook(_module: Any, hook_args: tuple[Any, ...], hook_result: Any) -> None:
                output = tensor_result(hook_result)
                if output is not None and hook_args and isinstance(hook_args[0], torch.Tensor):
                    intermediates["mlp_norm"] = _fused_rms_norm_input(
                        mlp.linear_fc1, hook_args[0], "linear_fc1"
                    )
                    intermediates["mlp_output"] = output

            handles.extend(
                (
                    qkv_projection.register_forward_hook(qkv_hook),
                    core_attention.register_forward_hook(core_hook, with_kwargs=True),
                    attention.register_forward_hook(attention_hook),
                    mlp.register_forward_hook(mlp_hook),
                )
            )
        try:
            result = original(instance, *args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        output_value = result[0] if isinstance(result, tuple) else result
        if isinstance(input_value, torch.Tensor) and isinstance(output_value, torch.Tensor):
            attention_output = intermediates.get("attention_output")
            if attention_output is not None:
                intermediates["attention_residual"] = input_value + attention_output
            _save_megatron_layer_diagnostic(
                instance,
                input_value,
                output_value,
                intermediates,
            )
        return result

    _patch_attribute(TransformerLayer, _STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER, original)
    _patch_attribute(TransformerLayer, "forward", wrapped)


def _strict_rocm_rope_positions(
    tensor: torch.Tensor,
    freqs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cp_group: Any,
) -> torch.Tensor:
    """Recover Megatron's logical RoPE positions without a per-head loop.

    Megatron's packed THD input is stored as two CP-owned sequence chunks.  The
    deterministic ROCm kernel indexes a head-major view with ``row % S``;
    returning one position per token lets every head share one table and one
    launch while preserving the framework's zigzag ownership.
    """

    cp_size = 1 if cp_group is None else int(cp_group.size())
    cp_rank = 0 if cp_group is None else int(cp_group.rank())
    if tensor.ndim == 3:
        if cu_seqlens is None:
            raise RuntimeError("strict ROCm THD RoPE requires cu_seqlens")
        values = tuple(
            int(value) for value in cu_seqlens.detach().to(device="cpu", dtype=torch.int64).tolist()
        )
        if len(values) < 2 or values[0] != 0:
            raise RuntimeError("strict ROCm THD RoPE received invalid cu_seqlens")
        exact_global_freqs = int(freqs.size(0)) == values[-1]
        positions: list[int] = []
        for start, end in zip(values[:-1], values[1:], strict=True):
            length = end - start
            if length <= 0 or length % cp_size:
                raise RuntimeError("strict ROCm THD RoPE sequence length is not CP divisible")
            base = start if exact_global_freqs else 0
            if cp_size == 1:
                positions.extend(range(base, base + length))
                continue
            local = length // cp_size
            if local % 2:
                raise RuntimeError("strict ROCm THD RoPE local length must be even")
            half = local // 2
            positions.extend(range(base + cp_rank * half, base + (cp_rank + 1) * half))
            second = 2 * cp_size - cp_rank - 1
            positions.extend(range(base + second * half, base + (second + 1) * half))
        if len(positions) != tensor.size(0):
            raise RuntimeError(
                "strict ROCm THD RoPE position count does not match local token rows: "
                f"{len(positions)} != {tensor.size(0)}"
            )
        return torch.tensor(positions, dtype=torch.int64, device=tensor.device)

    if tensor.ndim != 4:
        raise RuntimeError(f"strict ROCm RoPE expects SBHD or THD tensors, got {tensor.shape}")
    sequence = int(tensor.size(0))
    if sequence <= 0 or (cp_size > 1 and sequence % 2):
        raise RuntimeError("strict ROCm SBHD RoPE received an invalid sequence length")
    if cp_size == 1:
        local_positions = list(range(sequence))
    else:
        half = sequence // 2
        second = 2 * cp_size - cp_rank - 1
        local_positions = list(range(cp_rank * half, (cp_rank + 1) * half))
        local_positions.extend(range(second * half, (second + 1) * half))
    position_tensor = torch.tensor(local_positions, dtype=torch.int64, device=tensor.device)
    return position_tensor.unsqueeze(0).expand(tensor.size(1), -1).contiguous()


def _apply_strict_rocm_rope(
    tensor: torch.Tensor,
    positions: torch.Tensor,
    operator: Any,
) -> torch.Tensor:
    """Apply the shared ROCm RoPE kernel in its head-major indexing layout."""

    if tensor.size(-1) % 2 or tensor.size(-1) <= 0:
        raise RuntimeError("strict ROCm RoPE requires an even head dimension")
    if tensor.ndim == 3:
        # Megatron THD is token-major; the kernel's table index is shared by
        # all heads, so transpose once and launch the operator over [H,T,D].
        head_major = tensor.transpose(0, 1).contiguous()
        return operator(head_major, positions).transpose(0, 1).contiguous()
    if tensor.ndim == 4:
        # SelfAttention uses [S,B,H,D].  The operator accepts [B,H,S,D] with
        # one position table per batch row.
        batch_head_major = tensor.permute(1, 2, 0, 3).contiguous()
        return operator(batch_head_major, positions).permute(2, 0, 1, 3).contiguous()
    raise RuntimeError(f"strict ROCm RoPE expects 3-D or 4-D tensors, got {tensor.shape}")


def _sm90_rope_table(
    freqs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    tokens: int,
    max_len: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the table row of every token and the FP32 cos/sin table."""

    # NeoX duplicates the angles across both halves. The SM90 kernel reads one.
    angles = freqs[:, 0, 0, : freqs.size(-1) // 2].contiguous()
    rows = torch.arange(tokens, device=freqs.device)
    if cu_seqlens is None:
        return rows, angles.cos(), angles.sin()
    # Packed input can carry a table for the entire pack or one shared
    # table that starts over at each sequence boundary.
    offsets = cu_seqlens.to(device=freqs.device, dtype=torch.int64).contiguous()
    lengths = offsets[1:] - offsets[:-1]
    # Megatron 0.20 can pad THD beyond the final cumulative length.
    # Match its clamped tail lookup. Downstream masks discard those rows.
    seq = torch.searchsorted(offsets[1:], rows, right=True).clamp_max(lengths.numel() - 1)
    local_rows = rows - offsets[seq]
    if max_len is None:
        exact = offsets[-1] == angles.size(0)
        positions = torch.where(exact, rows, local_rows)
        table_valid = exact | (lengths <= angles.size(0)).all()
    elif angles.size(0) > max_len:
        positions = rows
        table_valid = offsets[-1] <= angles.size(0)
    else:
        positions = local_rows
        table_valid = (lengths <= angles.size(0)).all()
    torch._assert_async(
        (offsets[0] == 0) & (offsets[-1] <= tokens) & (lengths > 0).all() & table_valid,
        "invalid CUDA RoPE packed lengths",
    )
    return positions.clamp(0, angles.size(0) - 1), angles.cos(), angles.sin()


def _same_values(left: torch.Tensor | None, right: torch.Tensor | None) -> bool:
    """Whether two live tensors view the same unmodified memory.

    Activation checkpointing hands every layer its own detached view of the
    frequencies. A detached view shares the version counter of its base.
    """
    if left is None or right is None:
        return left is right
    return left is right or (
        left.data_ptr() == right.data_ptr()
        and left.device == right.device
        and left.dtype == right.dtype
        and left.shape == right.shape
        and left.stride() == right.stride()
    )


class _Sm90RopeTables:
    """Keep the table of the last layout: Q and K of every layer ask for the same one.

    The entry holds its input tensors, so their memory cannot be reused for
    other values, and in-place writes change their version.
    """

    def __init__(self) -> None:
        self._inputs: tuple[torch.Tensor, torch.Tensor | None] | None = None
        self._key: tuple[Any, ...] | None = None
        self._table: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def __call__(
        self,
        freqs: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        tokens: int,
        max_len: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inputs = (freqs, cu_seqlens)
        # Inference tensors have no version, and tables built in inference
        # mode cannot be saved for a later backward.
        if torch.is_inference_mode_enabled() or any(
            value is not None and value.is_inference() for value in inputs
        ):
            return _sm90_rope_table(freqs, cu_seqlens, tokens, max_len)
        versions = tuple(None if value is None else value._version for value in inputs)
        key = (tokens, max_len, versions)
        if (
            self._table is None
            or self._inputs is None
            or self._key != key
            or not all(_same_values(a, b) for a, b in zip(self._inputs, inputs, strict=True))
        ):
            self._table = _sm90_rope_table(freqs, cu_seqlens, tokens, max_len)
            self._inputs, self._key = inputs, key
        return self._table


def _sm90_megatron_rope(
    operator: Any,
    tensor: torch.Tensor,
    freqs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cp_group: Any,
    *,
    tables: _Sm90RopeTables | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Use Megatron's FP32 angles, including offsets and the model's rotary base."""
    op = require_sm90_rope(operator, tensor)
    if (
        any(
            name != "max_seqlen"
            and (
                name not in ("inverse", "mla_rotary_interleaved", "mla_output_remove_interleaving")
                or value is not False
            )
            for name, value in kwargs.items()
        )
        or tensor.ndim not in (3, 4)
        or tensor.size(-1) % 2
        or freqs.ndim != 4
        or not freqs.size(0)
        or freqs.shape[1:] != (1, 1, tensor.size(-1))
        or freqs.device != tensor.device
        or freqs.dtype != torch.float32
        or freqs.requires_grad
    ):
        raise UnsupportedGroupPath("CUDA RoPE requires full-width FP32 NeoX frequencies")
    if tensor.ndim == 4:
        if cu_seqlens is not None or freqs.size(0) != tensor.size(0):
            raise UnsupportedGroupPath("CUDA RoPE expects one frequency row per SBHD step")
    elif (
        cu_seqlens is None
        or cu_seqlens.ndim != 1
        or cu_seqlens.numel() < 2
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
        or (cp_group is not None and cp_group.size() != 1)
    ):
        raise UnsupportedGroupPath("CUDA RoPE requires CP=1 and cumulative THD lengths")
    layout = (freqs, cu_seqlens, tensor.size(0), kwargs.get("max_seqlen"))
    table = _sm90_rope_table(*layout) if tables is None else tables(*layout)
    rows = tensor.reshape(tensor.size(0), -1)
    return op.rotate(rows, *table, head_dim=tensor.size(-1)).view_as(tensor)


def _patch_strict_rocm_rope(integration: MegatronIntegration | None = None) -> None:
    """Install shared ROCm RoPE or the grouped CUDA SM90 route."""

    if torch.version.hip is None and integration is None:
        return
    attention_module = importlib.import_module("megatron.core.transformer.attention")
    if hasattr(attention_module, _STRICT_ROCM_ROPE_PATCH_MARKER):
        return
    cuda_rope = sm90_rope_operator()
    cuda_tables = _Sm90RopeTables()
    operator = None
    if torch.version.hip is not None:
        from rl_engine.backends.rocm.rope.rope import RocmDeterministicRoPEOp

        operator = RocmDeterministicRoPEOp()
    original = attention_module.apply_rotary_pos_emb

    def strict_apply_rotary_pos_emb(
        tensor: torch.Tensor,
        freqs: torch.Tensor,
        config: Any,
        cu_seqlens: torch.Tensor | None = None,
        mscale: float = 1.0,
        cp_group: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        def native():
            return original(tensor, freqs, config, cu_seqlens, mscale, cp_group, **kwargs)

        def aligned():
            if bool(getattr(config, "rotary_interleaved", False)):
                raise UnsupportedGroupPath("aligned RoPE requires non-interleaved Qwen3 layout")
            if bool(getattr(config, "multi_latent_attention", False)) or float(mscale) != 1.0:
                raise UnsupportedGroupPath("aligned RoPE does not support MLA or mscale != 1")
            if operator is None:
                if getattr(config, "apply_rope_fusion", False):
                    raise UnsupportedGroupPath("aligned CUDA RoPE requires apply_rope_fusion=False")
                return _sm90_megatron_rope(
                    cuda_rope, tensor, freqs, cu_seqlens, cp_group, tables=cuda_tables, **kwargs
                )
            if freqs.ndim < 1 or int(freqs.shape[-1]) != int(tensor.shape[-1]):
                raise UnsupportedGroupPath("strict ROCm RoPE requires full-dimension frequencies")
            positions = _strict_rocm_rope_positions(tensor, freqs, cu_seqlens, cp_group)
            return _apply_strict_rocm_rope(tensor, positions, operator)

        if integration is not None:
            return integration.execute_group(
                G1, "rope", aligned, native, backend="rlkernel.rope.aligned.v1"
            )
        return aligned() if operator is not None else native()

    strict_apply_rotary_pos_emb.__name__ = getattr(original, "__name__", "apply_rotary_pos_emb")
    _patch_attribute(attention_module, _STRICT_ROCM_ROPE_PATCH_MARKER, original)
    _patch_attribute(attention_module, "apply_rotary_pos_emb", strict_apply_rotary_pos_emb)
    if integration is not None:
        integration.record_group_hook(
            G1, "rope", f"{attention_module.__name__}.apply_rotary_pos_emb"
        )


def _install_torch_dist_object_compatibility() -> None:
    """Normalize the PyTorch DCP object shape expected by this Megatron revision."""

    strategy = importlib.import_module("megatron.core.dist_checkpointing.strategies.torch")
    original = strategy._replace_sharded_keys_with_state_dict_keys
    if getattr(original, "__rl_kernel_dcp_object_compatibility__", False):
        return

    def wrapped(state_dict: dict[str, Any], flat_mapping: Any, rename_mapping: Any):
        normalized = {}
        for key, value in state_dict.items():
            if isinstance(value, io.BytesIO):
                value.seek(0)
                value = torch.load(value, weights_only=False)
            normalized[key] = value
        return original(normalized, flat_mapping, rename_mapping)

    setattr(wrapped, "__rl_kernel_dcp_object_compatibility__", True)  # noqa: B010
    _patch_attribute(strategy, "_replace_sharded_keys_with_state_dict_keys", wrapped)


class _DeterministicTensorParallelReduce(torch.autograd.Function):
    """Megatron reduce-from-TP semantics backed by the shared fixed tree."""

    @staticmethod
    def forward(ctx: Any, input_value: torch.Tensor, collective: Any | None) -> torch.Tensor:
        del ctx
        if collective is None:
            return input_value
        return collective.all_reduce(input_value.contiguous())

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        del ctx
        # ``reduce_from_tensor_model_parallel_region`` is an all-reduce in the
        # forward pass and identity in the backward pass.
        return grad_output, None


class _DeterministicCopyToTensorParallelRegion(torch.autograd.Function):
    """Megatron copy-to-TP semantics with a fixed-tree dgrad reduction."""

    @staticmethod
    def forward(ctx: Any, input_value: torch.Tensor, collective: Any | None) -> torch.Tensor:
        ctx.collective = collective
        return input_value

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        collective = ctx.collective
        if collective is None:
            return grad_output, None
        return collective.all_reduce(grad_output.contiguous()), None


def _deterministic_reduce_from_tensor_model_parallel_region(
    input_value: torch.Tensor,
    collective: Any | None,
) -> torch.Tensor:
    resolved = collective
    if resolved is not None and not callable(getattr(resolved, "all_reduce", None)):
        from rl_engine.distributed.algorithms.collectives import collective_for_group

        resolved = collective_for_group(
            resolved,
            min_size_bytes=input_value.numel() * input_value.element_size(),
        )
    return _DeterministicTensorParallelReduce.apply(input_value, resolved)


def _deterministic_copy_to_tensor_model_parallel_region(
    input_value: torch.Tensor,
    collective: Any | None,
) -> torch.Tensor:
    return _DeterministicCopyToTensorParallelRegion.apply(input_value, collective)


def _module_tp_group(module: Any) -> Any | None:
    for name in ("tp_group", "_tp_group"):
        group = getattr(module, name, None)
        if group is not None:
            return group
    try:
        from megatron.core import parallel_state

        return parallel_state.get_tensor_model_parallel_group()
    except (ImportError, AssertionError, RuntimeError):
        return None


def _tensor_on_npu(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "npu"


def _tp_world_size(group: Any | None) -> int:
    if (
        group is None
        or not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
    ):
        return 1
    return int(torch.distributed.get_world_size(group=group))


def _cp_world_size() -> int:
    from megatron.core import parallel_state

    return int(parallel_state.get_context_parallel_world_size())


def _native_tp_mapping(name: str, value: torch.Tensor, group: Any | None) -> torch.Tensor:
    if _tp_world_size(group) <= 1:
        return value
    from megatron.core.tensor_parallel import mappings

    return getattr(mappings, name)(value, group=group)


def _fixed_tree_collective(
    module: Any,
    input_value: torch.Tensor | None = None,
) -> Any | None:
    group = _module_tp_group(module)
    if _tp_world_size(group) == 1:
        return None
    from rl_engine.distributed.algorithms.collectives import collective_for_group

    min_size_bytes = 0 if input_value is None else input_value.numel() * input_value.element_size()
    collective = collective_for_group(group, min_size_bytes=min_size_bytes)
    if collective is None:
        raise RuntimeError("strict Attention TP collective is not initialized")
    backend_id = getattr(collective, "backend_id", None)
    if not isinstance(backend_id, str) or not backend_id.strip():
        raise RuntimeError("strict Attention TP collective has no backend identity")
    return collective


def _collective_backend_id(collective: Any | None) -> str:
    if collective is None:
        return "none"
    backend_id = getattr(collective, "backend_id", None)
    if not isinstance(backend_id, str) or not backend_id.strip():
        raise RuntimeError("strict Attention TP collective has no backend identity")
    return backend_id.strip()


def _canonical_column_input_gradient(
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    tp_world: int,
) -> torch.Tensor:
    """Produce a canonical TP subtree before the physical BF16 reduction.

    A GEMM over an entire physical shard rounds once, whereas the same
    shard split across two ranks rounds each leaf before summing. Preserve
    the latter schedule at every physical TP size, including padded rows.
    """
    from rl_engine.ops.gemm.det_gemm import det_gemm_linear_input_gradient

    canonical = int(os.getenv("RL_KERNEL_STRICT_CANONICAL_TP", str(tp_world)))
    if tp_world < 1 or canonical < tp_world or canonical % tp_world:
        raise ValueError("canonical TP must be a positive multiple of physical TP")
    chunks = canonical // tp_world
    if chunks & (chunks - 1):
        raise ValueError("canonical TP chunks must form a balanced binary tree")
    if weight.size(0) != grad_output.size(-1) or weight.size(0) % chunks:
        raise ValueError("column gradient shard does not divide canonical TP")
    if chunks == 1:
        return det_gemm_linear_input_gradient(grad_output, weight)
    width = weight.size(0) // chunks
    partials = [
        det_gemm_linear_input_gradient(
            grad_output.narrow(-1, i * width, width).contiguous(),
            weight.narrow(0, i * width, width).contiguous(),
        )
        for i in range(chunks)
    ]
    while len(partials) > 1:
        partials = [partials[i] + partials[i + 1] for i in range(0, len(partials), 2)]
    return partials[0]


class _CanonicalColumnProjection(torch.autograd.Function):
    """Keep column dgrad leaves fixed for both TE and ordinary QKV modules."""

    @staticmethod
    def forward(ctx, input_2d, weight, linear, tp_world):
        ctx.save_for_backward(input_2d, weight)
        ctx.tp_world = tp_world
        ctx.cp_layout = canonical_cp.current_layout()
        return linear(input_2d, weight)

    @staticmethod
    def backward(ctx, grad_output):
        input_2d, weight = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_input = (
            _canonical_column_input_gradient(grad_output, weight, ctx.tp_world)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_weight = (
            canonical_cp.weight_gradient(
                input_2d,
                grad_output,
                ctx.cp_layout,
                chunks=int(os.getenv("RL_KERNEL_STRICT_CANONICAL_TP", str(ctx.tp_world)))
                // ctx.tp_world,
            )
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_input, grad_weight, None, None


class _DeterministicTPOutputProjection(torch.autograd.Function):
    """Materialize the strict TP LM head once and preserve its dgrad contract."""

    @staticmethod
    def forward(
        ctx: Any,
        input_value: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        tp_group: Any,
        deterministic_collectives: bool = True,
    ) -> torch.Tensor:
        from rl_engine.ops.gemm.det_gemm import det_gemm_linear

        if input_value.ndim == 3:
            input_2d = input_value.transpose(0, 1).contiguous().reshape(-1, input_value.shape[-1])
            ctx.batch_major = True
        else:
            input_2d = input_value.reshape(-1, input_value.shape[-1]).contiguous()
            ctx.batch_major = False
        weight_2d = weight.contiguous()
        output_2d = det_gemm_linear(input_2d, weight_2d)
        output_2d = _add_optional_bias(output_2d, bias)
        ctx.save_for_backward(input_2d, weight_2d)
        ctx.input_shape = input_value.shape
        ctx.input_dtype = input_value.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.has_bias = bias is not None
        ctx.tp_group = tp_group
        ctx.deterministic_collectives = deterministic_collectives
        ctx.cp_layout = canonical_cp.current_layout() if deterministic_collectives else None
        if ctx.batch_major:
            return (
                output_2d.reshape(input_value.shape[1], input_value.shape[0], weight.size(0))
                .transpose(0, 1)
                .contiguous()
            )
        return output_2d.reshape(*input_value.shape[:-1], weight.size(0))

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        from rl_engine.backends.cuda.logprob.linear_logp import _deterministic_tp_all_reduce_
        from rl_engine.ops.gemm.det_gemm import (
            det_gemm_linear_input_gradient,
            det_gemm_linear_weight_gradient,
        )

        input_2d, weight = ctx.saved_tensors
        if ctx.batch_major:
            dlogits = grad_output.transpose(0, 1).contiguous().reshape(-1, grad_output.shape[-1])
        else:
            dlogits = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        if dlogits.dtype != torch.bfloat16:
            raise TypeError("strict TP LM-head backward requires BF16 dlogits")
        grad_input = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            if ctx.deterministic_collectives:
                grad_input = _canonical_column_input_gradient(
                    dlogits, weight, _tp_world_size(ctx.tp_group)
                )
                _deterministic_tp_all_reduce_(grad_input, ctx.tp_group)
            else:
                grad_input = det_gemm_linear_input_gradient(dlogits, weight)
                if _tp_world_size(ctx.tp_group) > 1:
                    torch.distributed.all_reduce(grad_input, group=ctx.tp_group)
            if ctx.batch_major:
                grad_input = (
                    grad_input.reshape(ctx.input_shape[1], ctx.input_shape[0], ctx.input_shape[2])
                    .transpose(0, 1)
                    .contiguous()
                )
            else:
                grad_input = grad_input.reshape(ctx.input_shape)
            grad_input = grad_input.to(ctx.input_dtype)
        if ctx.needs_input_grad[1]:
            tp_world = _tp_world_size(ctx.tp_group)
            if ctx.deterministic_collectives:
                grad_weight = canonical_cp.weight_gradient(
                    input_2d,
                    dlogits,
                    ctx.cp_layout,
                    chunks=int(os.getenv("RL_KERNEL_STRICT_CANONICAL_TP", str(tp_world)))
                    // tp_world,
                )
            else:
                grad_weight = det_gemm_linear_weight_gradient(input_2d, dlogits)
            grad_weight = grad_weight.to(ctx.weight_dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = dlogits.float().sum(dim=0).to(ctx.bias_dtype)
        return (grad_input, grad_weight, grad_bias) + (None,) * (len(ctx.needs_input_grad) - 3)


def strict_tp_lm_head_logits(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    tp_group: Any,
    *,
    deterministic_collectives: bool = True,
) -> torch.Tensor:
    """Project [T,H] or batch-major [B,S,H] hidden states through the strict TP LM head."""
    if not isinstance(hidden, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("strict TP LM head requires tensor hidden and weight")
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError("strict TP LM head bias must be a tensor or None")
    if hidden.ndim not in (2, 3):
        raise ValueError("strict TP LM head hidden must be [T, H] or [B, S, H]")
    if weight.ndim != 2:
        raise ValueError("strict TP LM head weight must be [V, H]")
    if hidden.shape[-1] != weight.shape[-1]:
        raise ValueError(
            f"strict TP LM head hidden width {hidden.shape[-1]} does not match weight "
            f"width {weight.shape[-1]}"
        )
    bias = _normalize_optional_bias(bias)
    if bias is not None and bias.numel() != weight.shape[0]:
        raise ValueError(
            f"strict TP LM head bias has {bias.numel()} entries, expected {weight.shape[0]}"
        )
    if deterministic_collectives:
        return _DeterministicTPOutputProjection.apply(hidden, weight, bias, tp_group)
    return _DeterministicTPOutputProjection.apply(hidden, weight, bias, tp_group, False)


def _optional_class(path: str) -> type[Any] | None:
    module_name, _, class_name = path.rpartition(".")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        return None
    value = getattr(module, class_name, None)
    return value if isinstance(value, type) else None


def _discover_attention_classes() -> tuple[type[Any], ...]:
    paths = (
        "megatron.core.transformer.dot_product_attention.DotProductAttention",
        "megatron.core.extensions.transformer_engine.TEDotProductAttention",
        "megatron.core.extensions.transformer_engine.TEDotProductAttentionWithCP",
    )
    return tuple(value for path in paths if (value := _optional_class(path)) is not None)


def _discover_ffn_classes() -> tuple[type[Any], ...]:
    paths = ("megatron.core.transformer.mlp.MLP",)
    return tuple(value for path in paths if (value := _optional_class(path)) is not None)


def _unique_classes(values: Iterable[type[Any]]) -> tuple[type[Any], ...]:
    return tuple(dict.fromkeys(values))


def _patch_forward(
    cls: type[Any],
    *,
    integration: MegatronIntegration,
    module: str,
) -> None:
    if hasattr(cls, _PATCH_MARKER):
        raise RuntimeError(f"{cls.__module__}.{cls.__name__} is already RL-Kernel patched")
    original = cls.forward

    def wrapped(instance: Any, *args: Any, **kwargs: Any) -> Any:
        def native(_module: Any, *call_args: Any, **call_kwargs: Any) -> Any:
            return original(instance, *call_args, **call_kwargs)

        return integration.execute(module, native, instance, *args, **kwargs)

    wrapped.__name__ = getattr(original, "__name__", "forward")
    wrapped.__doc__ = getattr(original, "__doc__", None)
    _patch_attribute(cls, _PATCH_MARKER, original)
    _patch_attribute(cls, "forward", wrapped)


def _patch_strict_attention_projections(
    *,
    self_attention_cls: type[Any] | None = None,
    column_linear_cls: type[Any] | None = None,
    row_linear_cls: type[Any] | None = None,
    det_gemm: Any | None = None,
    copy_to_tp: Callable[[torch.Tensor], torch.Tensor] | None = None,
    reduce_from_tp: Callable[[torch.Tensor], torch.Tensor] | None = None,
    integration: MegatronIntegration | None = None,
    use_strict_norm: bool = True,
    deterministic_collectives: bool = True,
) -> None:
    """Use the shared deterministic GEMM for Megatron Attention projections."""

    if self_attention_cls is None or column_linear_cls is None or row_linear_cls is None:
        from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
        from megatron.core.transformer.attention import SelfAttention

        self_attention_cls = SelfAttention
        column_linear_cls = ColumnParallelLinear
        row_linear_cls = RowParallelLinear
    if hasattr(self_attention_cls, _STRICT_ATTENTION_PATCH_MARKER):
        return
    if det_gemm is None:
        det_gemm = _strict_attention_projection_op()

    attention_init = self_attention_cls.__init__
    ascend_qk = _npu_available()
    column_forward_impl = column_linear_cls._forward_impl
    row_forward_impl = row_linear_cls._forward_impl

    def deterministic_projection(
        input_value: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        column_tp_world: int | None = None,
    ) -> torch.Tensor:
        input_2d = input_value.reshape(-1, input_value.shape[-1]).contiguous()
        linear = getattr(det_gemm, "linear", None)
        if linear is None:

            def linear(x, w):
                return det_gemm(x, w.t().contiguous())

        if _tensor_on_npu(input_2d):
            if column_tp_world not in (None, 1):
                raise RuntimeError(
                    "strict Ascend Attention projection requires TP=1, " f"got TP={column_tp_world}"
                )
            if canonical_cp.current_layout() is not None:
                raise RuntimeError("strict Ascend Attention projection requires CP=1")
            output_2d = linear(input_2d, weight)
        else:
            cp_layout = canonical_cp.current_layout() if deterministic_collectives else None
            output_2d = (
                _CanonicalColumnProjection.apply(input_2d, weight, linear, column_tp_world)
                if deterministic_collectives and column_tp_world is not None
                else (
                    canonical_cp.CPRowLinear.apply(input_2d, weight, linear, cp_layout)
                    if cp_layout is not None
                    else linear(input_2d, weight)
                )
            )
        output = output_2d.reshape(*input_value.shape[:-1], weight.shape[0])
        return _add_optional_bias(output, bias)

    def deterministic_output_projection(
        module: Any,
        input_value: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        """Use the configured canonical TP tree for row-parallel projection."""

        if not deterministic_collectives:
            return deterministic_projection(input_value, weight, None)
        tp_world = _tp_world_size(_module_tp_group(module))
        if _tensor_on_npu(input_value) and tp_world != 1:
            raise RuntimeError(
                f"strict Ascend Attention projection requires TP=1, got TP={tp_world}"
            )
        canonical_tp = int(os.getenv("RL_KERNEL_STRICT_CANONICAL_TP", str(tp_world)))
        if canonical_tp < tp_world or canonical_tp % tp_world:
            raise RuntimeError(
                "RL_KERNEL_STRICT_CANONICAL_TP must be a positive multiple of "
                f"Attention TP={tp_world}, got {canonical_tp}"
            )
        chunks = canonical_tp // tp_world
        if chunks == 1:
            return deterministic_projection(input_value, weight, None)
        if input_value.size(-1) % chunks or weight.size(1) != input_value.size(-1):
            raise RuntimeError("strict Attention output projection cannot form canonical TP chunks")
        chunk_width = input_value.size(-1) // chunks
        partials = [
            deterministic_projection(
                input_value.narrow(-1, chunk * chunk_width, chunk_width).contiguous(),
                weight.narrow(1, chunk * chunk_width, chunk_width).contiguous(),
                None,
            )
            for chunk in range(chunks)
        ]
        while len(partials) > 1:
            partials = [
                partials[index] + partials[index + 1] for index in range(0, len(partials), 2)
            ]
        return partials[0]

    def record_collective_backend(core_attention: Any, attribute: str, backend: str) -> None:
        if core_attention is not None:
            setattr(core_attention, attribute, backend)

    def callback_backend(callback: Callable[[torch.Tensor], torch.Tensor]) -> str:
        backend_id = getattr(callback, "backend_id", None)
        return (
            backend_id.strip()
            if isinstance(backend_id, str) and backend_id.strip()
            else "test_override"
        )

    def strict_tp_copy(
        module: Any,
        core_attention: Any,
        input_value: torch.Tensor,
    ) -> torch.Tensor:
        if _tensor_on_npu(input_value) and _tp_world_size(_module_tp_group(module)) != 1:
            raise RuntimeError("strict Ascend Attention projection requires TP=1")
        if copy_to_tp is not None:
            record_collective_backend(
                core_attention,
                _MEGATRON_TP_QKV_DGRAD_COLLECTIVE_ATTR,
                callback_backend(copy_to_tp),
            )
            return copy_to_tp(input_value)
        if not deterministic_collectives:
            return _native_tp_mapping(
                "copy_to_tensor_model_parallel_region", input_value, _module_tp_group(module)
            )
        collective = _fixed_tree_collective(module, input_value)
        record_collective_backend(
            core_attention,
            _MEGATRON_TP_QKV_DGRAD_COLLECTIVE_ATTR,
            _collective_backend_id(collective),
        )
        return _deterministic_copy_to_tensor_model_parallel_region(input_value, collective)

    def strict_tp_reduce(
        module: Any,
        core_attention: Any,
        input_value: torch.Tensor,
    ) -> torch.Tensor:
        if _tensor_on_npu(input_value) and _tp_world_size(_module_tp_group(module)) != 1:
            raise RuntimeError("strict Ascend Attention projection requires TP=1")
        if reduce_from_tp is not None:
            record_collective_backend(
                core_attention,
                _MEGATRON_TP_OUTPUT_PROJECTION_COLLECTIVE_ATTR,
                callback_backend(reduce_from_tp),
            )
            return reduce_from_tp(input_value)
        if not deterministic_collectives:
            return _native_tp_mapping(
                "reduce_from_tensor_model_parallel_region", input_value, _module_tp_group(module)
            )
        collective = _fixed_tree_collective(module, input_value)
        record_collective_backend(
            core_attention,
            _MEGATRON_TP_OUTPUT_PROJECTION_COLLECTIVE_ATTR,
            _collective_backend_id(collective),
        )
        output = _deterministic_reduce_from_tensor_model_parallel_region(input_value, collective)
        if integration is not None:
            integration.record_collective_execution(
                "o_proj_collective",
                tp_world=_tp_world_size(_module_tp_group(module)),
                cp_world=_cp_world_size(),
                backend=f"rlkernel.{_collective_backend_id(collective)}" if collective else "none",
                dependency=output,
            )
        return output

    def bind_collective_identity(module: Any, core_attention: Any, attribute: str) -> None:
        collective = _fixed_tree_collective(module)
        record_collective_backend(
            core_attention,
            attribute,
            _collective_backend_id(collective),
        )

    def sequence_parallel_enabled(module: Any) -> bool:
        config = getattr(module, "config", None)
        return bool(getattr(module, "sequence_parallel", False)) or bool(
            getattr(config, "sequence_parallel", False)
        )

    def qkv_rejection(
        module: Any,
        input_value: torch.Tensor,
        weight: torch.Tensor | None = None,
        runtime_gather_output: bool | None = None,
    ) -> str | None:
        gather_output = bool(getattr(module, "gather_output", False))
        if runtime_gather_output is not None:
            gather_output = bool(runtime_gather_output)
        if gather_output:
            return "strict Attention QKV does not support gathered column output"
        selected_weight = getattr(module, "weight", None) if weight is None else weight
        if not isinstance(selected_weight, torch.Tensor):
            return "strict Attention QKV requires an allocated weight"
        if integration is None:
            return None
        return projection_shape_rejection(input_value, selected_weight)

    def projection_shape_rejection(input_value: torch.Tensor, weight: torch.Tensor) -> str | None:
        if (
            input_value.ndim == 0
            or weight.ndim != 2
            or input_value.size(-1) != weight.size(-1)
            or input_value.dtype != weight.dtype
        ):
            return "strict Attention projection requires matching hidden and weight dimensions"
        return None

    def local_qkv_forward(
        module: Any,
        input_value: torch.Tensor,
        weight: torch.Tensor | None = None,
        runtime_gather_output: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if integration is None:
            reason = qkv_rejection(module, input_value, weight, runtime_gather_output)
            if reason is not None:
                raise UnsupportedGroupPath(reason)
        selected_weight = module.weight if weight is None else weight
        core_attention = getattr(module, _STRICT_ATTENTION_CORE_MARKER, None)
        copied = strict_tp_copy(module, core_attention, input_value)
        skip_bias_add = _module_skips_bias_add(module)
        bias = _normalize_optional_bias(getattr(module, "bias", None))
        output = deterministic_projection(
            copied,
            selected_weight,
            None if skip_bias_add else bias,
            column_tp_world=_tp_world_size(_module_tp_group(module)),
        )
        return output, _returned_projection_bias(output, bias, skip_bias_add)

    def row_rejection(module: Any, input_value: torch.Tensor, *, fused: bool = False) -> str | None:
        if not fused and not bool(getattr(module, "input_is_parallel", False)):
            return "strict Attention output projection requires TP-sharded input"
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor):
            return "strict Attention output projection requires an allocated weight"
        if integration is None:
            return None
        reason = projection_shape_rejection(input_value, weight)
        if reason is not None or not deterministic_collectives:
            return reason
        world = _tp_world_size(_module_tp_group(module))
        canonical_tp = int(os.getenv("RL_KERNEL_STRICT_CANONICAL_TP", str(world)))
        if canonical_tp < world or canonical_tp % world:
            return "strict Attention output projection requires canonical TP divisible by TP size"
        if input_value.size(-1) % (canonical_tp // world):
            return "strict Attention output projection cannot form canonical TP chunks"
        return None

    def projection_forward(
        module: Any,
        input_value: torch.Tensor,
        *,
        fused: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if integration is None:
            reason = row_rejection(module, input_value, fused=fused)
            if reason is not None:
                raise UnsupportedGroupPath(reason)
        core_attention = getattr(module, _STRICT_ATTENTION_CORE_MARKER, None)
        output = deterministic_output_projection(module, input_value, module.weight)
        output = strict_tp_reduce(module, core_attention, output)
        skip_bias_add = _module_skips_bias_add(module)
        bias = _normalize_optional_bias(getattr(module, "bias", None))
        if not skip_bias_add:
            output = _add_optional_bias(output, bias)
        return output, _returned_projection_bias(output, bias, skip_bias_add)

    def attention_init_wrapped(instance: Any, *args: Any, **kwargs: Any) -> None:
        attention_init(instance, *args, **kwargs)
        if ascend_qk and getattr(getattr(instance, "config", None), "qk_layernorm", False):
            from rl_engine.integrations.common.ascend_qk import bind_training_qk

            attention_module = importlib.import_module("megatron.core.transformer.attention")
            bind_training_qk(instance, attention_module)
        if use_strict_norm:
            _mark_attention_norms(instance)
        qkv = instance.linear_qkv
        projection = instance.linear_proj
        core_attention = getattr(instance, "core_attention", None)
        sequence_parallel = sequence_parallel_enabled(qkv) or sequence_parallel_enabled(projection)
        if sequence_parallel and integration is None:
            raise RuntimeError(
                "strict Attention projection collectives do not support sequence parallelism"
            )
        if integration is None:
            setattr(qkv, _STRICT_ATTENTION_PROJECTION_MARKER, "qkv")
            setattr(projection, _STRICT_ATTENTION_PROJECTION_MARKER, "o_proj")
        object.__setattr__(qkv, _STRICT_ATTENTION_CORE_MARKER, core_attention)
        object.__setattr__(projection, _STRICT_ATTENTION_CORE_MARKER, core_attention)
        if copy_to_tp is None and deterministic_collectives and integration is None:
            bind_collective_identity(
                qkv,
                core_attention,
                _MEGATRON_TP_QKV_DGRAD_COLLECTIVE_ATTR,
            )
        elif copy_to_tp is not None:
            record_collective_backend(
                core_attention,
                _MEGATRON_TP_QKV_DGRAD_COLLECTIVE_ATTR,
                callback_backend(copy_to_tp),
            )
        if reduce_from_tp is None and deterministic_collectives and integration is None:
            bind_collective_identity(
                projection,
                core_attention,
                _MEGATRON_TP_OUTPUT_PROJECTION_COLLECTIVE_ATTR,
            )
        elif reduce_from_tp is not None:
            record_collective_backend(
                core_attention,
                _MEGATRON_TP_OUTPUT_PROJECTION_COLLECTIVE_ATTR,
                callback_backend(reduce_from_tp),
            )
        fused_qkv = hasattr(qkv, "layer_norm_weight")
        if fused_qkv:

            def te_qkv_rejection(module: Any, input_value: torch.Tensor) -> str | None:
                assert integration is not None
                reason = qkv_rejection(module, input_value)
                if reason is not None:
                    return reason
                return _fused_rms_norm_rejection(
                    module,
                    "linear_qkv",
                    use_strict_norm=use_strict_norm and integration.fail_on_fallback,
                )

            def te_qkv_forward(module: Any, input_value: torch.Tensor) -> Any:
                if integration is None:
                    normalized = _fused_rms_norm_input(module, input_value, "linear_qkv")
                else:
                    normalized = _route_fused_rms_norm(
                        module,
                        input_value,
                        "linear_qkv",
                        use_strict_norm=use_strict_norm,
                        deterministic_collectives=deterministic_collectives,
                        integration=integration,
                    )
                return local_qkv_forward(module, normalized)

        elif integration is None and isinstance(qkv, column_linear_cls):
            qkv.allreduce_dgrad = False

        te_projection = hasattr(projection, "te_return_bias") or any(
            cls.__module__.split(".")[0] == "transformer_engine" for cls in type(projection).__mro__
        )

        def validate_row(module: Any, input_value: torch.Tensor) -> str | None:
            return row_rejection(module, input_value, fused=fused_qkv or te_projection)

        qkv_forward = te_qkv_forward if fused_qkv else local_qkv_forward
        validate_qkv = te_qkv_rejection if fused_qkv else qkv_rejection

        def bind(module, subpath, forward, validate):
            native = getattr(module, "forward", None)
            if integration is None:
                if callable(native) or hasattr(qkv, "layer_norm_weight"):
                    module.forward = MethodType(forward, module)
                return
            if not callable(native):
                return

            def selected(*forward_args, **forward_kwargs):
                reason = (
                    "projection does not support sequence parallelism"
                    if sequence_parallel
                    else validate(module, *forward_args, **forward_kwargs)
                )
                tp_group = _module_tp_group(module)
                tp_world = _tp_world_size(tp_group)
                if tp_world > 1 and torch.distributed.is_initialized():
                    reason = resolve_group_preflight(reason, tp_group, tp_world)

                def run():
                    if reason is not None:
                        raise UnsupportedGroupPath(reason)
                    return forward(module, *forward_args, **forward_kwargs)

                def fallback():
                    return native(*forward_args, **forward_kwargs)

                return integration.execute_group(
                    G2,
                    subpath,
                    run,
                    fallback if reason is not None else None,
                    backend="rlkernel.det_gemm.projection.v1",
                    coupled_collective="o_proj_collective" if subpath == "o_proj" else None,
                )

            module.forward = selected

        def o_proj_forward(module: Any, input_value: torch.Tensor):
            return projection_forward(module, input_value, fused=fused_qkv or te_projection)

        bind(qkv, "qkv_proj", qkv_forward, validate_qkv)
        bind(projection, "o_proj", o_proj_forward, validate_row)

    def column_forward_impl_wrapped(
        instance: Any,
        input: torch.Tensor,
        weight: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        if getattr(instance, _STRICT_ATTENTION_PROJECTION_MARKER, None) == "qkv":
            core_attention = getattr(instance, _STRICT_ATTENTION_CORE_MARKER, None)
            input = strict_tp_copy(instance, core_attention, input)
            return deterministic_projection(
                input,
                weight,
                _normalize_optional_bias(kwargs.get("bias")),
                column_tp_world=_tp_world_size(_module_tp_group(instance)),
            )
        return column_forward_impl(instance, input, weight, *args, **kwargs)

    def row_forward_impl_wrapped(
        instance: Any,
        input: torch.Tensor,
        weight: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        if hasattr(instance, _STRICT_ATTENTION_PROJECTION_MARKER):
            output = deterministic_output_projection(instance, input, weight)
            return _add_optional_bias(output, _normalize_optional_bias(kwargs.get("bias")))
        return row_forward_impl(instance, input, weight, *args, **kwargs)

    _patch_attribute(self_attention_cls, _STRICT_ATTENTION_PATCH_MARKER, attention_init)
    _patch_attribute(self_attention_cls, "__init__", attention_init_wrapped)
    if integration is None:
        _patch_attribute(column_linear_cls, "_forward_impl", column_forward_impl_wrapped)
        _patch_attribute(row_linear_cls, "_forward_impl", row_forward_impl_wrapped)
    else:
        integration.record_group_hook(G2, "qkv_proj", "megatron.SelfAttention.linear_qkv.forward")
        integration.record_group_hook(G2, "o_proj", "megatron.SelfAttention.linear_proj.forward")
        if use_strict_norm:
            integration.record_group_hook(G1, "rmsnorm", "megatron.SelfAttention.fused_qkv_rmsnorm")
        if deterministic_collectives:
            integration.record_group_hook(
                G5, "o_proj_collective", "megatron.SelfAttention.tp_reduce"
            )


def _mark_attention_norms(instance: Any) -> None:
    for name in ("q_layernorm", "k_layernorm"):
        norm = getattr(instance, name, None)
        if norm is not None:
            norm._rlk_sharded_heads = True


def _patch_fused_norm_with_native_linear(
    integration: MegatronIntegration, owner: type[Any], projection_name: str
) -> None:
    """Split the fused TE boundary when the native column GEMM owns the route."""
    original_init = owner.__init__

    def init(instance: Any, *args: Any, **kwargs: Any) -> None:
        original_init(instance, *args, **kwargs)
        if projection_name == "linear_qkv":
            _mark_attention_norms(instance)
        projection = getattr(instance, projection_name, None)
        if projection is None or getattr(projection, "layer_norm_weight", None) is None:
            return
        native = projection.forward

        def forward(hidden: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            def aligned():
                if args or kwargs or getattr(projection, "sequence_parallel", False):
                    raise UnsupportedGroupPath("fused RMSNorm requires a local column linear")
                if getattr(projection, "return_layernorm_output", False):
                    raise UnsupportedGroupPath(
                        "fused RMSNorm does not return intermediate activations"
                    )
                normalized = _fused_rms_norm_input(
                    projection, hidden, projection_name, deterministic_collectives=False
                )
                copy = _native_tp_mapping(
                    "copy_to_tensor_model_parallel_region", normalized, _module_tp_group(projection)
                )
                bias = _normalize_optional_bias(getattr(projection, "bias", None))
                return_bias = _module_skips_bias_add(projection)
                if bias is not None and not return_bias and bias.dtype != copy.dtype:
                    output = _add_optional_bias(
                        torch.nn.functional.linear(copy, projection.weight), bias
                    )
                else:
                    output = torch.nn.functional.linear(
                        copy, projection.weight, None if return_bias else bias
                    )
                return output, _returned_projection_bias(output, bias, return_bias)

            return integration.execute_group(
                G1,
                "rmsnorm",
                aligned,
                lambda: native(hidden, *args, **kwargs),
                backend="rlkernel.rms_norm.strict.v1",
            )

        projection.forward = forward

    _patch_attribute(owner, "__init__", init)
    integration.record_group_hook(G1, "rmsnorm", f"{owner.__name__}.{projection_name}.forward")


def _patch_strict_te_rms_norm(
    rms_norm_cls: type[Any] | None = None, *, integration: MegatronIntegration | None = None
) -> None:
    """Match standalone TE RMSNorm modules to the strict rollout arithmetic."""

    if rms_norm_cls is None:
        try:
            from transformer_engine.pytorch import RMSNorm
        except ModuleNotFoundError as error:
            if error.name not in {"transformer_engine", "transformer_engine.pytorch"}:
                raise
            if integration is not None:
                _patch_strict_te_rms_norm(torch.nn.RMSNorm, integration=integration)
            return

        rms_norm_cls = RMSNorm
    if hasattr(rms_norm_cls, _STRICT_TE_RMS_NORM_PATCH_MARKER):
        return
    original = rms_norm_cls.forward

    def wrapped(instance: Any, input_value: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        def aligned():
            if args or kwargs:
                raise UnsupportedGroupPath("strict TE RMSNorm does not accept extra arguments")
            if bool(getattr(instance, "zero_centered_gamma", False)):
                raise UnsupportedGroupPath("strict TE RMSNorm does not support zero-centered gamma")
            if integration is not None and not integration.plan.group_enabled(G5):
                if isinstance(instance, torch.nn.RMSNorm):
                    return original(instance, input_value)
                return torch.nn.functional.rms_norm(
                    input_value, (input_value.size(-1),), instance.weight, float(instance.eps)
                )
            eps = instance.eps
            return canonical_cp.rms_norm(
                input_value,
                instance.weight,
                torch.finfo(input_value.dtype).eps if eps is None else float(eps),
                sharded_heads=bool(getattr(instance, "_rlk_sharded_heads", False)),
            )

        if integration is None:
            return aligned()
        return integration.execute_group(
            G1,
            "rmsnorm",
            aligned,
            lambda: original(instance, input_value, *args, **kwargs),
            backend="rlkernel.rms_norm.strict.v1",
        )

    _patch_attribute(rms_norm_cls, _STRICT_TE_RMS_NORM_PATCH_MARKER, original)
    _patch_attribute(rms_norm_cls, "forward", wrapped)
    if integration is not None:
        integration.record_group_hook(G1, "rmsnorm", f"{rms_norm_cls.__name__}.forward")


def _patch_strict_logp_output_layer(
    linear_cross_entropy_cls: type[Any] | None = None,
    *,
    integration: MegatronIntegration | None = None,
    deterministic_collectives: bool = True,
) -> bool:
    """Replace Megatron's duplicate LM-head path with one reusable strict result.

    Returns whether the patch was applied.  megatron-core before 0.20 has no
    ``linear_cross_entropy`` module -- and no fused duplicate LM-head path that
    would need unifying -- so a missing module means there is nothing to patch.
    The legacy logp route still runs through ``MegatronLogpOperator``.
    An explicit G4 selection requires evidence for the LM-head subpath.
    """

    if linear_cross_entropy_cls is None:
        try:
            from megatron.core.transformer.linear_cross_entropy import LinearCrossEntropyModule
        except ModuleNotFoundError as error:
            if (
                integration is not None
                or error.name != "megatron.core.transformer.linear_cross_entropy"
            ):
                raise
            return False
        linear_cross_entropy_cls = LinearCrossEntropyModule
    if hasattr(linear_cross_entropy_cls, _STRICT_LOGP_OUTPUT_PATCH_MARKER):
        return False
    original = linear_cross_entropy_cls.forward

    def selected(
        instance: Any,
        input_: torch.Tensor,
        weight: torch.Tensor | None = None,
        runtime_gather_output: bool | None = None,
        output_cross_entropy_loss: bool = False,
        labels: torch.Tensor | None = None,
        reduction: str = "none",
        ignore_index: int = -100,
    ) -> Any:
        if output_cross_entropy_loss:
            raise UnsupportedGroupPath("reusable LM head does not compute cross entropy")
        output_weight = instance.weight if weight is None else weight
        if output_weight is None:
            raise UnsupportedGroupPath("strict TP LM head requires an explicit weight")
        gather_output = (
            instance.gather_output if runtime_gather_output is None else bool(runtime_gather_output)
        )
        if gather_output:
            raise UnsupportedGroupPath(
                "strict reusable TP LM head does not support gathered logits"
            )
        if bool(getattr(instance, "sequence_parallel", False)):
            raise UnsupportedGroupPath(
                "strict reusable TP LM head does not support sequence parallelism"
            )
        if bool(getattr(instance, "explicit_expert_comm", False)) or bool(
            getattr(instance, "disable_grad_reduce", False)
        ):
            raise UnsupportedGroupPath(
                "strict reusable TP LM head requires ordinary TP dgrad reduction"
            )
        bias = _normalize_optional_bias(getattr(instance, "bias", None))
        skip_bias_add = _module_skips_bias_add(instance)
        output = strict_tp_lm_head_logits(
            input_,
            output_weight,
            None if skip_bias_add else bias,
            instance.tp_group,
            deterministic_collectives=deterministic_collectives,
        )
        instance._rl_kernel_local_logits = output
        output_bias = bias if skip_bias_add else None
        return output, output_bias

    def wrapped(instance: Any, *args: Any, **kwargs: Any) -> Any:
        def native():
            return original(instance, *args, **kwargs)

        if integration is None:
            if kwargs.get("output_cross_entropy_loss", False) or (len(args) > 3 and args[3]):
                return native()
            return selected(instance, *args, **kwargs)
        instance._rl_kernel_local_logits = None
        return integration.execute_group(
            G4,
            "lm_head",
            lambda: selected(instance, *args, **kwargs),
            native,
            backend="rlkernel.det_gemm.lm_head.v1",
        )

    wrapped.__name__ = getattr(original, "__name__", "forward")
    wrapped.__doc__ = getattr(original, "__doc__", None)
    _patch_attribute(linear_cross_entropy_cls, _STRICT_LOGP_OUTPUT_PATCH_MARKER, original)
    _patch_attribute(linear_cross_entropy_cls, _STRICT_LOGP_REUSABLE_MARKER, True)
    _patch_attribute(linear_cross_entropy_cls, "forward", wrapped)
    if integration is not None:
        integration.record_group_hook(G4, "lm_head", "megatron.LinearCrossEntropyModule.forward")
    return True


def _patch_npu_logp() -> None:
    """Send verl's existing LM head and vocab cross entropy through Ascend ops."""

    import megatron.core.tensor_parallel as tensor_parallel
    import megatron.core.tensor_parallel.cross_entropy as cross_entropy
    from megatron.core import parallel_state
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp
    from rl_engine.backends.ascend.logprob.logp import FusedLogpAscendOp

    if getattr(GPTModel, _NPU_LOGP_PATCH_MARKER, False):
        return
    if (
        parallel_state.model_parallel_is_initialized()
        and parallel_state.get_tensor_model_parallel_world_size() != 1
    ):
        raise RuntimeError("strict Ascend logprob requires TP=1")

    gemm = DetGemmAscendOp()
    logp = FusedLogpAscendOp()
    original_init = GPTModel.__init__

    def init_wrapped(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Non-final pipeline stages set post_process False and have no LM head.
        if not getattr(self, "post_process", True):
            return
        layer = getattr(self, "output_layer", None)
        if not isinstance(layer, ColumnParallelLinear):
            raise RuntimeError("strict Ascend logprob requires ColumnParallelLinear output_layer")
        if (
            parallel_state.model_parallel_is_initialized()
            and parallel_state.get_tensor_model_parallel_world_size() != 1
        ):
            raise RuntimeError("strict Ascend logprob requires TP=1")
        if bool(getattr(layer, "sequence_parallel", False)):
            raise RuntimeError("strict Ascend logprob requires sequence_parallel=False")
        if getattr(layer, "bias", None) is not None:
            raise RuntimeError("strict Ascend logprob does not support output bias")
        setattr(layer, _NPU_OUTPUT_LAYER_MARKER, True)

    _patch_attribute(GPTModel, "__init__", init_wrapped)
    original_forward = ColumnParallelLinear.forward

    def forward_wrapped(self, input_, weight=None, runtime_gather_output=None):
        if getattr(self, _NPU_OUTPUT_LAYER_MARKER, False) and _is_npu_tensor(input_):
            if parallel_state.get_tensor_model_parallel_world_size() != 1:
                raise RuntimeError("strict Ascend logprob requires TP=1")
            if weight is None:
                weight = self.weight
            if weight is None:
                raise RuntimeError("strict Ascend logprob requires an output weight")
            if input_.ndim != 3:
                raise RuntimeError(
                    "strict Ascend logprob expects [S,B,H] hidden states, "
                    f"got {tuple(input_.shape)}"
                )
            sequence, batch, _hidden = input_.shape
            logits = gemm.linear(input_.reshape(sequence * batch, _hidden), weight)
            return logits.reshape(sequence, batch, -1), None
        return original_forward(
            self,
            input_,
            weight=weight,
            runtime_gather_output=runtime_gather_output,
        )

    _patch_attribute(ColumnParallelLinear, "forward", forward_wrapped)
    original_cross_entropy = tensor_parallel.vocab_parallel_cross_entropy

    def cross_entropy_wrapped(vocab_parallel_logits, target, label_smoothing=0.0):
        if _is_npu_tensor(vocab_parallel_logits):
            if label_smoothing != 0.0:
                raise RuntimeError("strict Ascend logprob does not support label smoothing")
            if parallel_state.get_tensor_model_parallel_world_size() != 1:
                raise RuntimeError("strict Ascend logprob requires TP=1")
            # FusedLogpAscendOp returns log p. Megatron's cross entropy returns -log p,
            # and verl negates that result again in vocab_parallel_log_probs_from_logits.
            return -logp(vocab_parallel_logits, target)
        return original_cross_entropy(
            vocab_parallel_logits,
            target,
            label_smoothing=label_smoothing,
        )

    _patch_attribute(tensor_parallel, "vocab_parallel_cross_entropy", cross_entropy_wrapped)
    _patch_attribute(cross_entropy, "vocab_parallel_cross_entropy", cross_entropy_wrapped)
    _patch_attribute(GPTModel, _NPU_LOGP_PATCH_MARKER, True)


@megatron_install_transaction()
def install_megatron_integration(
    plan: IntegrationPlan,
    *,
    attention_classes: Iterable[type[Any]] | None = None,
    ffn_classes: Iterable[type[Any]] | None = None,
    patch_logp_output_layer: bool = True,
    hook_logp_id: str | None = None,
) -> MegatronIntegration:
    """Install Attention, dense FFN and structural Logp routes in one actor.

    ``patch_logp_output_layer=False`` leaves Megatron's fused LM head untouched
    for callers that compute logits through :func:`strict_tp_lm_head_logits`.
    """

    transaction = _INSTALL_TRANSACTION.get()
    assert transaction is not None
    existing = transaction.integration or get_active_integration("megatron")
    if existing is not None:
        if not isinstance(existing, MegatronIntegration):
            raise RuntimeError("active Megatron integration has an unexpected type")
        if existing.plan != plan:
            raise RuntimeError("Megatron integration is already installed with another plan")
        if hook_logp_id is not None and plan.uses_rl_kernel(G4, module="logp", target="training"):

            def record_hook() -> None:
                existing.record_installed_hook(
                    "logp", hook_logp_id, on_rollback=transaction.on_rollback
                )

            if existing is transaction.integration:
                record_hook()
            else:
                transaction.on_commit(record_hook)
        return existing

    grouped = plan.uses_group_routing
    npu = _npu_available()
    if npu and grouped:
        raise RuntimeError("per-group RL-Kernel routing is not supported on Ascend")
    g3 = plan.uses_rl_kernel(G3, module="attention", target="training")
    ffn = plan.uses_rl_kernel(G2, module="ffn", target="training")
    logp = plan.uses_rl_kernel(G4, module="logp", target="training")
    norm = plan.group_enabled(G1) if grouped else g3 and ffn
    collectives = plan.group_enabled(G5) if grouped else True
    integration = MegatronIntegration(plan, rl_kernel_operators={}, defer_persist=True)
    transaction.on_rollback(integration.disarm)
    evidence = integration if grouped else None
    if g3:
        integration.install_operator(
            "attention",
            MegatronAttentionOperator(
                deterministic_collectives=collectives,
                integration=evidence,
            ),
        )
    if ffn:
        integration.install_operator(
            "ffn",
            MegatronFFNOperator(
                use_strict_norm=norm if grouped else True,
                deterministic_collectives=collectives,
                integration=evidence,
            ),
        )
    if logp:
        integration.install_operator(
            "logp",
            MegatronLogpOperator(
                _provider_impl,
                linear_logp=LinearLogpWrapper(deterministic_collectives=collectives),
                integration=evidence,
                group_routing=grouped,
            ),
        )
    resolved_attention = _unique_classes(
        _discover_attention_classes() if attention_classes is None else attention_classes
    )
    resolved_ffn = _unique_classes(_discover_ffn_classes() if ffn_classes is None else ffn_classes)
    if g3 and not resolved_attention:
        raise RuntimeError("R/R Megatron Attention selected but no supported class was found")
    if ffn and not resolved_ffn:
        raise RuntimeError("R/R Megatron FFN selected but no supported class was found")

    _patch_layer_alignment_diagnostics()
    fused_logp_installed = False
    npu_logp_patched = False
    if logp and patch_logp_output_layer:
        # NPU uses the Ascend LM-head / fused-logp path (MindSpeed core r0.18
        # has no LinearCrossEntropyModule). Non-NPU must install the strict
        # LinearCrossEntropyModule patch for real; do not swallow ImportError
        # and then claim the hook is installed.
        if npu:
            _patch_npu_logp()
            npu_logp_patched = True
        elif grouped:
            fused_logp_installed = _patch_strict_logp_output_layer(
                integration=evidence, deterministic_collectives=collectives
            )
        else:
            fused_logp_installed = _patch_strict_logp_output_layer()
    if grouped and logp and collectives:
        integration.record_group_hook(
            G5, "logp_collective", "megatron.linear_logp.vocab_collective"
        )
    if grouped:
        if norm:
            _patch_strict_rocm_rope(integration)
            _patch_strict_te_rms_norm(integration=integration)
            from megatron.core.transformer.attention import SelfAttention

            _patch_fused_norm_with_native_linear(integration, SelfAttention, "linear_qkv")
            for cls in resolved_ffn:
                _patch_fused_norm_with_native_linear(integration, cls, "linear_fc1")
        if ffn:
            _patch_strict_attention_projections(
                integration=integration,
                use_strict_norm=norm,
                deterministic_collectives=collectives,
            )
            if norm:
                integration.record_group_hook(G1, "rmsnorm", "megatron.MLP.fused_fc1_rmsnorm")
            if collectives:
                integration.record_group_hook(G5, "ffn_collective", "megatron.MLP.tp_cp_collective")
    elif g3:
        _patch_strict_rocm_rope()
        _patch_strict_attention_projections()
        if norm:
            if npu:
                from megatron.core.transformer.transformer_block import TransformerBlock

                from rl_engine.integrations.common.ascend_block_norm import bind_training, install

                transaction.on_rollback(install(TransformerBlock, bind_training))
                integration.record_installed_hook("attention", "TransformerBlock.ascend_block_norm")
            else:
                _patch_strict_te_rms_norm()
    if resolved_attention and (g3 or not grouped):
        for cls in resolved_attention:
            _patch_forward(cls, integration=integration, module="attention")
        integration.record_installed_hook(
            "attention",
            ",".join(f"{cls.__module__}.{cls.__name__}.forward" for cls in resolved_attention),
        )
    if resolved_ffn and (ffn or not grouped):
        for cls in resolved_ffn:
            _patch_forward(cls, integration=integration, module="ffn")
        integration.record_installed_hook(
            "ffn",
            ",".join(f"{cls.__module__}.{cls.__name__}.forward" for cls in resolved_ffn),
        )
    if logp:
        if hook_logp_id is not None:
            integration.record_installed_hook("logp", hook_logp_id)
        elif npu_logp_patched:
            integration.record_installed_hook(
                "logp",
                "megatron.core.models.gpt.gpt_model.GPTModel.output_layer,"
                "megatron.core.tensor_parallel.vocab_parallel_cross_entropy",
            )
        elif patch_logp_output_layer:
            hooks = [_LOGP_PROVIDER_HOOK]
            if fused_logp_installed:
                hooks.append(_FUSED_LOGP_HOOK)
            integration.record_installed_hook("logp", ",".join(hooks))
    transaction.integration = integration
    return integration


@megatron_install_transaction()
def initialize_from_environment(
    _args: Any = None,
    *,
    patch_logp_output_layer: bool = True,
    hook_logp_id: str | None = None,
) -> MegatronIntegration:
    """Vime-compatible custom-init entry point backed by the shared plan env.

    ``RL_KERNEL_MEGATRON_STRICT_MOE=1`` also installs the strict MoE layer (``moe.py``); it
    is not part of the attention/FFN/logp integration plan yet.
    """

    from rl_engine.runtime.plan import integration_plan_from_environment

    if os.getenv("RL_KERNEL_MEGATRON_STRICT_MOE", "").strip() in {"1", "true", "True"}:
        from rl_engine.integrations.engines.train.megatron.moe import patch_megatron_moe_strict

        patch_megatron_moe_strict(patch_attribute=_patch_attribute)

    _install_torch_dist_object_compatibility()
    plan = integration_plan_from_environment()
    integration = install_megatron_integration(
        plan,
        patch_logp_output_layer=patch_logp_output_layer,
        hook_logp_id=hook_logp_id,
    )
    if plan.uses_rl_kernel(G3, module="attention", target="training"):
        _precompile_strict_attention_training(_args)
    if os.getenv("RL_KERNEL_CANONICAL_CP_GRAD", "0") == "1" and (
        not plan.uses_group_routing or plan.group_enabled(G5)
    ):
        canonical_cp.install(patch_attribute=_patch_attribute)
    return integration


def _precompile_strict_attention_training(args: Any) -> None:
    """Warm FA4 CuTe fwd/bwd JIT outside Vime's actor_train timer."""

    # transfer_to_npu makes torch.cuda.is_available() true on Ascend.
    if (
        _npu_available()
        or args is None
        or torch.version.hip is not None
        or not torch.cuda.is_available()
    ):
        return
    if os.getenv("RL_KERNEL_PRECOMPILE_FA4", "1") == "0":
        return

    from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core

    attention_heads = int(getattr(args, "num_attention_heads", 0) or 0)
    query_groups = int(getattr(args, "num_query_groups", 0) or attention_heads)
    tp_size = int(getattr(args, "tensor_model_parallel_size", 1) or 1)
    head_dim = int(
        getattr(args, "kv_channels", 0)
        or (int(getattr(args, "hidden_size", 0) or 0) // attention_heads)
    )
    if (
        attention_heads <= 0
        or query_groups <= 0
        or tp_size <= 0
        or attention_heads % tp_size
        or query_groups % tp_size
        or head_dim <= 0
    ):
        return

    params_dtype = getattr(args, "params_dtype", None)
    dtype = params_dtype if params_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    StrictFlashAttention4Core.precompile_training(
        q_heads=attention_heads // tp_size,
        kv_heads=query_groups // tp_size,
        head_dim=head_dim,
        dtype=dtype,
    )


__all__ = [
    "initialize_from_environment",
    "install_megatron_integration",
    "megatron_install_transaction",
    "strict_tp_lm_head_logits",
]
