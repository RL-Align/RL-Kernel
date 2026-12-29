# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ascend Qwen3 FFN assembled from deterministic GEMM + split SwiGLU.

Rollout (TP=1 / CP=1) projects the packed gate/up weight in one GEMM,
then applies ``SwiGLUAscendOp`` and the down projection. Separate weights
remain supported. The packed inference entry is a registered custom op so
vLLM's Dynamo capture can hold it as a single node.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

BACKEND_ID = "rlkernel.ascend.ffn.qwen3.deterministic.v1"

_PACKED_INFERENCE_OBSERVERS: list[Callable[[], None]] = []


def register_packed_inference_observer(callback: Callable[[], None]) -> None:
    """Arm one execution callback for the graph-captured rollout custom op."""

    if not callable(callback):
        raise TypeError("packed inference observer must be callable")
    _PACKED_INFERENCE_OBSERVERS.append(callback)


def _notify_packed_inference_observers() -> None:
    callbacks = tuple(_PACKED_INFERENCE_OBSERVERS)
    _PACKED_INFERENCE_OBSERVERS.clear()
    for callback in callbacks:
        callback()


def _split_gate_up(weight: Tensor, name: str) -> tuple[Tensor, Tensor]:
    if weight.ndim != 2 or weight.size(0) % 2:
        raise ValueError(f"{name} first dimension must contain equal gate/up shards")
    if weight.size(0) == 0:
        raise ValueError(f"{name} must contain non-empty gate/up shards")
    # Validation only needs views. Materialize the packed weight once at GEMM.
    return weight.chunk(2, dim=0)


def _validate_npu_tensor(tensor: Tensor, name: str) -> None:
    if tensor.device.type != "npu":
        raise RuntimeError(f"strict Ascend FFN requires NPU {name}, got {tensor.device}")
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"strict Ascend FFN requires bf16 {name}, got {tensor.dtype}")


def _validate_ffn_inputs(
    rmsnorm_output: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
) -> None:
    for name, value in (
        ("rmsnorm_output", rmsnorm_output),
        ("gate_weight", gate_weight),
        ("up_weight", up_weight),
        ("down_weight", down_weight),
    ):
        _validate_npu_tensor(value, name)
        if value.device != rmsnorm_output.device:
            raise ValueError("Ascend FFN inputs must be on the same NPU")
    if rmsnorm_output.ndim < 2 or any(w.ndim != 2 for w in (gate_weight, up_weight, down_weight)):
        raise ValueError("expected hidden states [..., H] and 2-D FFN weights")
    if gate_weight.size(0) == 0:
        raise ValueError("Ascend FFN intermediate size must be positive")
    if gate_weight.shape != up_weight.shape:
        raise ValueError("gate_weight and up_weight must share shape")
    if gate_weight.shape[1] != rmsnorm_output.shape[-1]:
        raise ValueError("gate/up in-features must match rmsnorm_output hidden size")
    if down_weight.shape[1] != gate_weight.shape[0]:
        raise ValueError("down_weight in-features must match gate/up out-features")
    if down_weight.shape[0] != rmsnorm_output.shape[-1]:
        raise ValueError("down_weight out-features must match rmsnorm_output hidden size")


def _tp_world_size(tp_group: Any) -> int:
    if tp_group is None:
        return 1
    import torch.distributed as dist

    return int(dist.get_world_size(group=tp_group))


_GEMM: Any | None = None
_SWIGLU: Any | None = None


def _gemm() -> Any:
    global _GEMM
    if _GEMM is None:
        from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp

        _GEMM = DetGemmAscendOp()
    return _GEMM


def _swiglu() -> Any:
    global _SWIGLU
    if _SWIGLU is None:
        from rl_engine.backends.ascend.activation.swiglu import SwiGLUAscendOp

        _SWIGLU = SwiGLUAscendOp()
    return _SWIGLU


def qwen3_ffn(
    rmsnorm_output: Tensor,
    gate_weight: Tensor | None,
    up_weight: Tensor | None,
    down_weight: Tensor,
    *,
    fused_gate_up_weight: Tensor | None = None,
    tp_group: Any = None,
    cp_group: Any = None,
    sequence_parallel: bool = False,
    deterministic: bool | None = None,
    disable_split_k: bool | None = None,
) -> Tensor:
    """Bias-free SiLU-gated FFN on Ascend (TP=1 / CP=1 transitional path)."""

    del disable_split_k
    if not isinstance(sequence_parallel, bool):
        raise TypeError("sequence_parallel must be a bool.")
    if sequence_parallel:
        raise RuntimeError("strict Ascend FFN does not support sequence parallelism")
    if cp_group is not None:
        raise RuntimeError("strict Ascend FFN requires CP=1")
    if deterministic is not None and not isinstance(deterministic, bool):
        raise TypeError("deterministic must be a bool or None")
    if deterministic is False:
        raise RuntimeError("strict Ascend FFN only supports deterministic=True")
    tp_world = _tp_world_size(tp_group)
    if tp_world != 1:
        raise RuntimeError(f"strict Ascend FFN requires TP=1, got TP={tp_world}")
    if fused_gate_up_weight is not None:
        gate_weight, up_weight = _split_gate_up(fused_gate_up_weight, "fused_gate_up_weight")
    elif gate_weight is None or up_weight is None:
        raise ValueError("gate_weight and up_weight are required without fused_gate_up_weight")
    _validate_ffn_inputs(
        rmsnorm_output,
        gate_weight,
        up_weight,
        down_weight,
    )
    input_shape = rmsnorm_output.shape
    hidden_2d = rmsnorm_output.reshape(-1, input_shape[-1]).contiguous()
    gemm = _gemm()
    if fused_gate_up_weight is None:
        activated = _swiglu()(
            gemm.linear(hidden_2d, gate_weight),
            gemm.linear(hidden_2d, up_weight),
        )
    else:
        gate_up = gemm.linear(hidden_2d, fused_gate_up_weight.contiguous())
        gate, up = gate_up.chunk(2, dim=-1)
        activated = _swiglu()(gate, up)
    output = gemm.linear(activated, down_weight)
    return output.reshape(*input_shape[:-1], down_weight.shape[0])


@torch.library.custom_op("rl_kernel::qwen3_ffn_packed_inference_ascend", mutates_args=())
def _qwen3_ffn_packed_inference_ascend(
    rmsnorm_output: Tensor,
    fused_gate_up_weight: Tensor,
    down_weight: Tensor,
    compiled: bool,
) -> Tensor:
    """Run the strict rollout FFN as one node vLLM's compiled graph can hold.

    The packed gate/up GEMM, SwiGLU and down GEMM all bottom out in ``_C_npu``
    pybind entry points, which Dynamo refuses to trace. vLLM compiles the Qwen3
    decoder layer without allowing graph breaks, so the whole FFN enters the
    graph through this registered op. Arithmetic is unchanged.
    """

    result = qwen3_ffn(
        rmsnorm_output,
        None,
        None,
        down_weight,
        fused_gate_up_weight=fused_gate_up_weight,
        tp_group=None,
        cp_group=None,
        sequence_parallel=False,
        deterministic=True,
    )
    # The framework already records eager calls. Only a successful compiled
    # invocation needs a separate notification outside Dynamo tracing.
    if compiled:
        _notify_packed_inference_observers()
    return result


@_qwen3_ffn_packed_inference_ascend.register_fake
def _qwen3_ffn_packed_inference_ascend_fake(
    rmsnorm_output: Tensor,
    fused_gate_up_weight: Tensor,
    down_weight: Tensor,
    compiled: bool,
) -> Tensor:
    del fused_gate_up_weight, compiled
    return rmsnorm_output.new_empty((*rmsnorm_output.shape[:-1], down_weight.shape[0]))


def qwen3_ffn_packed_inference(
    rmsnorm_output: Tensor,
    fused_gate_up_weight: Tensor,
    down_weight: Tensor,
    *,
    collective_handle: int = 0,
    tp_world_size: int = 1,
    collective: Any | None = None,
) -> Tensor:
    """Inference entry matching the CUDA/ROCm packed API for TP=1 only."""

    del collective_handle, collective
    if isinstance(tp_world_size, bool) or not isinstance(tp_world_size, int):
        raise TypeError("tp_world_size must be an integer")
    if tp_world_size != 1:
        raise RuntimeError(f"strict Ascend packed FFN requires TP=1, got TP={tp_world_size}")
    return torch.ops.rl_kernel.qwen3_ffn_packed_inference_ascend(
        rmsnorm_output,
        fused_gate_up_weight,
        down_weight,
        torch._dynamo.is_compiling(),
    )


class Qwen3FFNOp:
    """Instantiable Ascend Qwen3 FFN for semantic operator dispatch."""

    op_class = "ffn"
    is_batch_invariant = True
    backend_id = BACKEND_ID

    def prepare_packed_inference(
        self,
        fused_gate_up_weight: Tensor,
        down_weight: Tensor,
        *,
        tp_group: Any,
    ) -> tuple[int, int]:
        """Bind rollout TP resources. Ascend transitional path only allows TP=1."""

        tp_world_size = _tp_world_size(tp_group)
        if tp_world_size != 1:
            raise RuntimeError(f"strict Ascend packed FFN requires TP=1, got TP={tp_world_size}")
        _validate_npu_tensor(fused_gate_up_weight, "fused_gate_up_weight")
        _validate_npu_tensor(down_weight, "down_weight")
        if fused_gate_up_weight.device != down_weight.device:
            raise ValueError("FFN weights must be on the same NPU")
        # Resolve the native extensions before the first graph capture.
        _gemm()
        _swiglu()
        return 0, tp_world_size

    def packed_inference_backend_id(self, collective_handle: int) -> str:
        del collective_handle
        return "none"

    def packed_inference(
        self,
        rmsnorm_output: Tensor,
        fused_gate_up_weight: Tensor,
        down_weight: Tensor,
        *,
        collective_handle: int,
        tp_world_size: int,
    ) -> Tensor:
        return qwen3_ffn_packed_inference(
            rmsnorm_output,
            fused_gate_up_weight,
            down_weight,
            collective_handle=collective_handle,
            tp_world_size=tp_world_size,
        )

    def apply(
        self,
        rmsnorm_output: Tensor,
        gate_weight: Tensor | None,
        up_weight: Tensor | None,
        down_weight: Tensor,
        *,
        fused_gate_up_weight: Tensor | None = None,
        tp_group: Any = None,
        cp_group: Any = None,
        sequence_parallel: bool = False,
        deterministic: bool | None = None,
        disable_split_k: bool | None = None,
    ) -> Tensor:
        return qwen3_ffn(
            rmsnorm_output,
            gate_weight,
            up_weight,
            down_weight,
            fused_gate_up_weight=fused_gate_up_weight,
            tp_group=tp_group,
            cp_group=cp_group,
            sequence_parallel=sequence_parallel,
            deterministic=deterministic,
            disable_split_k=disable_split_k,
        )

    __call__ = apply


__all__ = [
    "BACKEND_ID",
    "Qwen3FFNOp",
    "qwen3_ffn",
    "qwen3_ffn_packed_inference",
    "register_packed_inference_observer",
]
