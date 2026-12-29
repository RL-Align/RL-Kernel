# SPDX-License-Identifier: Apache-2.0
"""Opt-in initial-load observation points for verl 73b8661. No runtime patches."""

from __future__ import annotations

from rl_engine.models.qwen4 import checkpoint as ck


def register_veomni_actor(config):
    """Call with VeOmniEngineConfig before building the HF config and model."""
    required = {
        "mixed_precision": False,  # Otherwise verl loads FP32 master parameters.
        "enable_fsdp_offload": False,
        "ep_sharded_stream_load": True,
        "broadcast_model_weights_from_rank0": False,
        "freeze_ple_embeddings": True,
        "frozen_ple_dtype": "bfloat16",
    }
    for key, value in required.items():
        if getattr(config, key, None) != value:
            raise ValueError(f"checkpoint audit requires {key}={value!r}")
    # QW4-07 is optional. The offline checker has no verl or VeOmni dependency.
    from rl_engine.integrations.qwen4.verl_veomni.registration import (
        VeOmniBringupConfig,
        register_qwen4_verl_veomni,
    )

    return register_qwen4_verl_veomni(
        VeOmniBringupConfig(
            ep_size=config.expert_parallel_size,
            ple_parallel_size=config.ple_parallel_size,
            sp_size=config.ulysses_parallel_size,
        )
    )


def observe_veomni_export(engine, capture: ck.WeightCapture, **kwargs):
    """Use in place of the initial get_per_tensor_param call, never a second export."""
    if capture.role != "sync" or capture.tensors:
        raise ValueError("expected an unused sync capture")
    weights, peft = engine.get_per_tensor_param(**kwargs)
    if peft is not None:
        raise ValueError("expected full BF16 sync without PEFT")
    return capture.observe(weights), peft


class CheckpointReloadMixin:
    """Place before QW4-54's Qwen4WorkerExtension in an audit-only subclass.

    The two streams share _update_weights. Label them at the loader boundary,
    before verl splits buffers and renames parameters. A failed update, an
    absent reload or another update before readback invalidates the observation.
    """

    _audit = None
    _audit_ready = False
    _reading_ple = False

    def start_checkpoint_audit(self, revision: str):
        if self._audit is not None or not self._is_engram_model or self._engram_weights_loaded:
            raise ValueError("start once on a recognized, dummy-initialized PLE model")
        config = self.model_runner.vllm_config
        if config.engram_config and config.engram_config.disk_offload:
            raise ValueError("disk-backed PLE cannot exercise the separate verl reload")
        self._audit = {
            role: ck.WeightCapture(role, revision=revision) for role in ("sync", "ple_stream")
        }
        self._audit_ready = False

    def _clear_checkpoint_audit(self):
        self._audit_ready = False
        self._audit = None

    def update_weights_from_ipc(self, *args, **kwargs):
        if self._audit is None:
            return super().update_weights_from_ipc(*args, **kwargs)
        if self._audit_ready:
            self._clear_checkpoint_audit()
            raise RuntimeError("second IPC before checkpoint readback")
        try:
            result = super().update_weights_from_ipc(*args, **kwargs)
            if not self._engram_weights_loaded or not all(c.tensors for c in self._audit.values()):
                raise RuntimeError("missing IPC weights or separate PLE reload")
            self._audit_ready = True
            return result
        except Exception:
            self._clear_checkpoint_audit()
            raise

    def _load_engram_weights_from_safetensors(self, *args, **kwargs):
        self._reading_ple = True
        try:
            return super()._load_engram_weights_from_safetensors(*args, **kwargs)
        finally:
            self._reading_ple = False

    def _update_weights(self, weights, peft_config, base_sync_done):
        if self._audit is None:
            return super()._update_weights(
                weights, peft_config=peft_config, base_sync_done=base_sync_done
            )
        try:
            if self._audit_ready:
                raise RuntimeError("unexpected weight update before checkpoint readback")
            # Observing an iterator would exhaust it before the receiver runs.
            if not isinstance(weights, (list, tuple)):
                raise TypeError("checkpoint audit requires a list or tuple of weights")
            if peft_config is not None:
                raise ValueError("PEFT updates are unsupported")
            role = "ple_stream" if self._reading_ple else "sync"
            # The pinned receiver passes a list. Preserve its object and lifetime.
            for name, tensor in weights:
                self._audit[role].record(name, tensor)
            return super()._update_weights(
                weights, peft_config=peft_config, base_sync_done=base_sync_done
            )
        except Exception:
            self._clear_checkpoint_audit()
            raise

    def finish_checkpoint_audit(self, *, fp32_a_log: bool = False):
        """Call on both paused TP workers with the same post-load A_log profile."""
        if not self._audit_ready:
            raise RuntimeError("no completed checkpoint audit")
        from vllm.distributed import get_tp_group

        from rl_engine.models.qwen4.tp_readback import capture_rollout_tp2

        audit = self._audit
        self._clear_checkpoint_audit()
        rollout = capture_rollout_tp2(
            self.model_runner.get_model(),
            revision=audit["sync"].revision,
            moe_backend="flashinfer_cutlass",
            cpu_group=get_tp_group().cpu_group,
            fp32_a_log=fp32_a_log,
        )
        return {**{role: capture.to_dict() for role, capture in audit.items()}, "rollout": rollout}


def merge_rollout_workers(reports, *, sync: dict) -> dict:
    """Check both IPC receivers against the independent actor export."""
    first, second = reports
    for rank, report in enumerate((first, second)):
        if report["sync"] != sync:
            raise ValueError(f"TP rank {rank}: IPC differs from actor export")
    if first["ple_stream"] != second["ple_stream"]:
        raise ValueError("PLE reload differs between TP workers")
    if first["rollout"] is None or second["rollout"] is not None:
        raise ValueError("expected the merged rollout only on TP rank 0")
    return {"ple_stream": first["ple_stream"], "rollout": first["rollout"]}
