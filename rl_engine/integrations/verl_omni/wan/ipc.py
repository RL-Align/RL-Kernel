# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Receive a complete snapshot before delegating the atomic write to the Wan worker."""


from typing import Any, Protocol

import torch


class _Worker(Protocol):
    device: torch.device
    model_runner: Any

    def _get_zmq_handle(self) -> str: ...

    def rlk_wan_load(self, *, version, base, lora, scales) -> None: ...


def receive_snapshot(receiver, load, *, version, scales):
    base: dict[str, torch.Tensor] = {}
    lora: dict[str, torch.Tensor] = {}
    finished = False
    failure: Exception | None = None

    def collect(weights, is_last):
        nonlocal finished, failure
        if failure is not None:
            return
        try:
            if finished:
                raise ValueError("bucket after end of snapshot")
            for name, tensor in weights:
                group = lora if ".lora_" in name else base
                if name in group:
                    raise ValueError(f"duplicate parameter: {name}")
                # The next bucket may overwrite this IPC buffer immediately.
                group[name] = tensor.detach().clone()
            finished = is_last
        except Exception as error:
            # verl acknowledges the bucket only after this callback returns.
            # Drop staged copies and traceback references to the IPC views.
            base.clear()
            lora.clear()
            error.__context__ = None
            error.__cause__ = None
            failure = error.with_traceback(None)

    receiver.receive_weights(on_bucket_received=collect)
    if failure is not None:
        raise failure
    if not finished or not (base or lora) or bool(lora) != bool(scales):
        raise ValueError("incomplete IPC snapshot")
    load(version=version, base=base or None, lora=lora or None, scales=scales)


def apply_snapshot(pipeline, receiver, load, *, version, scales):
    # Drain a pending send even on a poisoned worker. The sender waits for
    # bucket acknowledgements before it can read the failure from the RPC.
    if getattr(pipeline, "_wan_failed", True):
        receiver.receive_weights(on_bucket_received=lambda weights, is_last: None)
        raise RuntimeError("no verified Wan binding")
    pipeline._wan_failed = True
    receive_snapshot(receiver, load, version=version, scales=scales)
    pipeline._wan_verify()
    pipeline._wan_failed = False


class WanIPCMixin:
    """Combine with the row 18 worker and VeRL-Omni colocated extension."""

    def update_weights_from_ipc(
        self: _Worker, *, rlk_version, rlk_scales=None, use_shm=False, zmq_update_id=None
    ):
        from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import (
            BucketedWeightReceiver,
        )
        from verl_omni.workers.rollout.vllm_rollout.zmq_utils import make_update_zmq_handle

        handle = self._get_zmq_handle()
        if zmq_update_id is not None:
            handle = make_update_zmq_handle(handle, zmq_update_id)
        receiver = BucketedWeightReceiver(zmq_handle=handle, device=self.device, use_shm=use_shm)
        apply_snapshot(
            self.model_runner.pipeline,
            receiver,
            self.rlk_wan_load,
            version=rlk_version,
            scales=rlk_scales,
        )
