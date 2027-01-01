# SPDX-License-Identifier: Apache-2.0
# isort: skip_file
# Copyright 2026 Individual Contributor
"""Import through model.external_lib to register the native DSV4 ROCm backend."""

import hashlib
import json
import os
import time
from pathlib import Path
from dataclasses import dataclass

import torch

from .m2f1 import reconcile_visible_devices
from .native_engine import RLKNativeMcoreEngineConfig, RLKNativeMegatronEngine
from .schedule_hook import one_microbatch_in_flight

# native_engine installs the pinned process-local import adapters first.
from verl.workers.engine.base import EngineRegistry  # noqa: E402


def logical_cases(input_ids):
    """Unpadded token rows define identities; token zero remains a valid BOS."""
    cases = {}
    for row in input_ids.unbind():
        tokens = row.detach().cpu().tolist()
        if not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("nonempty unpadded integer token rows required")
        identity = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
        cases[identity] = dict(id=identity, prompt_token_ids=tokens, response_token_ids=[])
    if not cases:
        raise ValueError("empty microbatch")
    return list(cases.values())


# The Plugin is imported through model.external_lib in every verl process; in a vLLM server it runs after  # noqa: E501
# verl set CUDA_VISIBLE_DEVICES and before the model registry inspection starts a subprocess.
reconcile_visible_devices()


@dataclass
class DSV4ROCmEngineConfig(RLKNativeMcoreEngineConfig):
    strategy: str = "rlk_dsv4_rocm"
    rlk_mhc_backend: str = "rocm_triton"
    rlk_allow_right_padding: bool = True
    rlk_sparse_workspace_bytes: int = 1 << 30
    rlk_one_microbatch_in_flight: bool | None = None

    def __post_init__(self):
        if self.strategy != "rlk_dsv4_rocm":
            raise ValueError("expected rlk_dsv4_rocm backend")
        object.__setattr__(self, "strategy", "rlk_megatron")
        try:
            super().__post_init__()
        finally:
            object.__setattr__(self, "strategy", "rlk_dsv4_rocm")
        if self.rlk_weight_version != 0:
            raise ValueError("plugin starts from the original checkpoint at version zero")
        if self.use_remove_padding or self.use_fused_kernels:
            raise ValueError("native original checkpoint requires ordinary BSHD execution")


def validate_trainable_export(model):
    """Every trainable Parameter must be represented by the original-name export."""
    names = [name for name, _ in model._rlk_checkpoint_export]
    if len(names) != len(set(names)):
        raise RuntimeError("duplicate original checkpoint export name")
    mapped = {
        id(p)
        for name, params in model._rlk_checkpoint_export_parameters.items()
        if name in names
        for p in params
    }
    missing = [
        name for name, p in model.named_parameters() if p.requires_grad and id(p) not in mapped
    ]
    if missing:
        raise RuntimeError(f"trainable parameters absent from weight export: {missing}")


def validate_optimizer_coverage(models, optimizer):
    """Include MCore's original low-precision groups alongside FP32 master groups."""
    registered = set()

    def visit(current):
        for group in current.param_groups:
            registered.update(id(p) for p in group["params"])
        for attr in ("float16_groups", "fp32_from_fp32_groups"):
            for group in getattr(current, attr, ()):
                registered.update(id(p) for p in group)
        for child in getattr(current, "chained_optimizers", ()):
            visit(child)

    visit(optimizer)
    missing = [
        name
        for model in models
        for name, p in model.named_parameters()
        if p.requires_grad and id(p) not in registered
    ]
    if missing:
        raise RuntimeError(f"trainable parameters absent from optimizer: {missing}")


@EngineRegistry.register("language_model", "rlk_dsv4_rocm", vendor="amd")
class DSV4ROCmEngine(RLKNativeMegatronEngine):
    """Native verl schedule and loss, with RLK operator and weight boundaries."""

    def _build_megatron_module(self):
        from .m2f1 import attest_actor, enabled, recording

        if enabled():
            self._rlk_placement = attest_actor()
        if recording():
            from .hbm import start_sampler

            self._rlk_timers = []
            self._rlk_loss_calls = []
            self._rlk_micro = 0
            # One HBM sampler per node, on the rank that owns physical GPU 0 of that node.
            if self._rlk_placement["physical_gpu"] == 0:
                self._rlk_hbm_stop = start_sampler(self._rlk_placement["node_ip"])
        return super()._build_megatron_module()

    def _rlk_phase(self, name):
        from .m2f1 import recording

        if recording():
            from .hbm import mark_phase

            mark_phase(
                self._rlk_placement["node_ip"], f"actor-rank{self._rlk_placement['rank']}", name
            )

    def _rlk_timed(self, name, call, **fields):
        """Run ``call`` and keep its host wall seconds and its device time between two GPU events."""  # noqa: E501
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        began = time.perf_counter()
        start.record()
        try:
            return call()
        finally:
            end.record()
            self._rlk_timers.append(
                dict(
                    name=name,
                    wall_seconds=time.perf_counter() - began,
                    events=(start, end),
                    **fields,
                )
            )

    def initialize(self):
        from .actor_bindings import bind_actor_operators
        from .weight_protocol import checkpoint_identity

        from .schedule_hook import install_one_microbatch_in_flight

        self._rlk_one_microbatch = install_one_microbatch_in_flight(self.engine_config)
        super().initialize()
        self._rlk_checkpoint_identity = checkpoint_identity(self.model_config.local_path)
        for model in self._rlk_models:
            bind_actor_operators(
                model, sparse_workspace_bytes=self.engine_config.rlk_sparse_workspace_bytes
            )
            validate_trainable_export(model)

    def _build_optimizer(self):
        optimizer = super()._build_optimizer()
        validate_optimizer_coverage(self._rlk_models, optimizer)
        return optimizer

    def to(self, device, model=True, optimizer=True, grad=True):
        from .residency import clear_qnorm_activations, move_model_buffers

        models = getattr(self, "_rlk_models", ())
        from .m2f1 import recording as recording_on

        recording = recording_on()
        if recording:
            self._rlk_phase(f"actor_to_{device}")
            torch.cuda.synchronize()
            began = time.perf_counter()
        if model and device == "cpu" and models:
            from rl_engine.backends.rocm.gemm.det_gemm import release_cached_weight_transposes

            torch.cuda.synchronize()
            clear_qnorm_activations(models)
            release_cached_weight_transposes(p for m in models for p in m.parameters())
            self._rlk_residency = move_model_buffers(models, "cpu")
        result = super().to(
            device, model=model and self.is_param_offload_enabled, optimizer=optimizer, grad=grad
        )
        if model and device != "cpu" and models:
            self._rlk_residency = move_model_buffers(models, torch.device(device))
        if recording:
            torch.cuda.synchronize()
            self._rlk_timers.append(
                dict(
                    name=f"to_{device}",
                    wall_seconds=time.perf_counter() - began,
                    model=bool(model),
                    optimizer=bool(optimizer),
                    grad=bool(grad),
                )
            )
            self._rlk_phase("actor_idle")
        return result

    def forward_step(self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func):
        from verl.utils import tensordict_utils as tu

        batch = next(batch_iter)
        self.rlk_logical_cases = logical_cases(batch["input_ids"])
        forced = tu.get_non_tensor_data(batch, key="forced_max_seqlen", default=0) or 0
        actual = max(len(row) for row in batch["input_ids"].unbind())
        tu.assign_non_tensor(
            batch,
            forced_max_seqlen=max(
                int(forced), actual, int(getattr(self.tf_config, "csa_window_size", 1))
            ),
        )
        return super().forward_step(
            iter((batch,)), model, logits_processor_func, postprocess_micro_batch_func
        )

    def forward_backward_batch(self, data, loss_function=None, forward_only=False):
        with one_microbatch_in_flight(getattr(self, "_rlk_one_microbatch", False)):
            return self._rlk_forward_backward_batch(data, loss_function, forward_only)

    def _rlk_forward_backward_batch(self, data, loss_function=None, forward_only=False):
        from .m2f1 import deterministic_order, enabled, recording, strict_response_parity

        if not enabled() or (forward_only and not recording()):
            return super().forward_backward_batch(data, loss_function, forward_only)
        if forward_only:
            self._rlk_phase("actor_old_log_prob")
            try:
                return self._rlk_timed(
                    "forward_only",
                    lambda: super(DSV4ROCmEngine, self).forward_backward_batch(
                        data, loss_function, True
                    ),
                    forward_only=True,
                )
            finally:
                self._rlk_phase("actor_idle")
        if deterministic_order():
            data = self._rlk_ordered(data)
        if recording():
            self._rlk_record_micro_batch_order(data)
        from verl.workers.utils.losses import ppo_loss
        from verl.workers.utils.padding import no_padding_2_padding

        if getattr(loss_function, "func", None) is not ppo_loss:
            raise ValueError("M2F-1 requires the native verl PPO/GRPO loss")
        self._rlk_parity = []
        if recording():
            self._rlk_loss_name = loss_function.func.__module__ + "." + loss_function.func.__name__

        def checked_loss(model_output, data, **kwargs):
            raw = no_padding_2_padding(model_output["log_probs"], data)
            fields = data.select(
                "old_log_probs", "rollout_log_probs", "response_mask"
            ).to_padded_tensor()
            record = strict_response_parity(
                raw, fields["rollout_log_probs"], fields["response_mask"]
            )
            strict_response_parity(raw, fields["old_log_probs"], fields["response_mask"])
            advantages = data.select("advantages").to_padded_tensor()["advantages"]
            if not torch.isfinite(advantages).all():
                raise RuntimeError("nonfinite GRPO advantages")
            record["nonzero_advantages"] = int(torch.count_nonzero(advantages))
            self._rlk_parity.append(record)
            result = loss_function(model_output=model_output, data=data, **kwargs)
            if not torch.isfinite(result[0]).all():
                raise RuntimeError("nonfinite native GRPO loss")
            if recording():
                self._rlk_record_micro_batch(raw, fields, advantages, data, result[0], record)
            return result

        if not recording():
            return super().forward_backward_batch(data, checked_loss, False)
        self._rlk_phase("actor_update_forward_backward")
        try:
            return self._rlk_timed(
                "forward_backward",
                lambda: super(DSV4ROCmEngine, self).forward_backward_batch(
                    data, checked_loss, False
                ),
                forward_only=False,
            )
        finally:
            self._rlk_phase("actor_idle")

    @staticmethod
    def _rlk_ordered(data):
        """Rows in token order, so the micro-batch order does not depend on how the driver ordered the batch."""  # noqa: E501
        from .batch_order import canonical_batch

        return canonical_batch(data)

    def _rlk_record_micro_batch_order(self, data):
        """Raw sample keys of every row this rank processes, in the order of its micro-batches."""
        import torch.distributed as dist

        from .generated_batches import sample_key

        from .batch_order import sample_identities

        present = sorted(str(name) for name in data.keys())
        identities = sample_identities(data)
        keys = None if identities is None else [sample_key(i, s) for i, s in identities]
        self._rlk_order_calls = getattr(self, "_rlk_order_calls", [])
        self._rlk_order_calls.append(
            dict(sample_keys=keys, fields_present=present, rows=int(data["input_ids"].size(0)))
        )
        root = Path(os.environ["RLK_PLUGIN_OUTPUT"])
        version = self.rlk_weight_version + 1
        (root / f"micro-batch-order-rank{dist.get_rank()}-v{version}.json").write_text(
            json.dumps(self._rlk_order_calls, indent=2)
        )

    def _rlk_record_micro_batch(self, raw, fields, advantages, data, loss, parity):
        """Keep the raw tensors of every micro-batch."""
        import torch.distributed as dist
        from megatron.core import parallel_state as mpu

        root = Path(os.environ["RLK_PLUGIN_OUTPUT"])
        rank, version = dist.get_rank(), self.rlk_weight_version + 1
        torch.save(
            dict(
                current=raw.detach().cpu(),
                old=fields["old_log_probs"].detach().cpu(),
                rollout_log_probs=fields["rollout_log_probs"].detach().cpu(),
                advantages=advantages.detach().cpu(),
                response_mask=fields["response_mask"].detach().cpu(),
                weight_version=self.rlk_weight_version,
                input_token_rows=[
                    row.detach().cpu().tolist() for row in data["input_ids"].unbind()
                ],
                rank=rank,
                dp_rank=mpu.get_data_parallel_rank(),
            ),
            root / f"update-forward-rank{rank}-v{version}-micro{self._rlk_micro}.pt",
        )
        self._rlk_micro += 1
        self._rlk_loss_calls.append(
            dict(
                callable=self._rlk_loss_name,
                value=float(loss.detach()),
                finite=bool(torch.isfinite(loss)),
                requires_grad=loss.requires_grad,
                update_forward_parity=parity,
            )
        )
        (root / f"native-loss-rank{rank}-v{version}.json").write_text(
            json.dumps(self._rlk_loss_calls, indent=2)
        )

    def optimizer_step(self):
        from .m2f1 import enabled, recording, write_receipt

        if not enabled():
            return super().optimizer_step()
        import time
        import torch.distributed as dist
        from .weight_protocol import digest

        parameters = {
            n: p for m in self._rlk_models for n, p in m.named_parameters() if p.requires_grad
        }
        gradients = [
            getattr(p, "main_grad", None) if getattr(p, "main_grad", None) is not None else p.grad
            for p in parameters.values()
        ]
        gradients = [g for g in gradients if g is not None]
        valid = bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients)
        valid = valid and any(bool(torch.count_nonzero(g)) for g in gradients)
        flag = torch.tensor(int(valid), device="cuda", dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if not flag.item():
            raise RuntimeError("M2F-1 requires nonzero finite gradients on every Actor stage")
        before = {name: digest(p) for name, p in parameters.items()}
        if recording():
            self._rlk_record_gradients(parameters)
        self._rlk_phase("actor_optimizer_step")
        started = time.perf_counter()
        if recording():
            result = self._rlk_timed("optimizer_step", super().optimizer_step)
        else:
            result = super().optimizer_step()
        self._rlk_phase("actor_idle")
        changed = [name for name, p in parameters.items() if digest(p) != before[name]]
        flag.fill_(int(bool(changed)))
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if not flag.item():
            for model in self._rlk_models:
                model._rlk_p1.invalidate()
            raise RuntimeError("M2F-1 optimizer did not change trainable state on every stage")
        extra = (
            dict(grad_norm_before_clipping=float(result), timers=self._rlk_take_timers())
            if recording()
            else {}
        )
        write_receipt(
            f"actor-rank{dist.get_rank()}-v{self.rlk_weight_version}.json",
            dict(
                weight_version=self.rlk_weight_version,
                rank=dist.get_rank(),
                gradients_finite=True,
                gradients_nonzero=True,
                changed_parameters=changed,
                parity=self._rlk_parity,
                optimizer_seconds=time.perf_counter() - started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                placement=self._rlk_placement,
                **extra,
            ),
        )
        return result

    def _rlk_record_gradients(self, parameters):
        """sha256 and L2 norm of the accumulated, not yet clipped gradient of every trainable parameter."""  # noqa: E501
        import torch.distributed as dist

        from .weight_protocol import digest

        record = {}
        for name, parameter in parameters.items():
            grad = getattr(parameter, "main_grad", None)
            grad = parameter.grad if grad is None else grad
            record[name] = (
                None
                if grad is None
                else dict(
                    sha256=digest(grad),
                    l2_norm=float(torch.linalg.vector_norm(grad.detach().float())),
                    dtype=str(grad.dtype),
                    shape=list(grad.shape),
                )
            )
        version = self.rlk_weight_version + 1
        write_path = (
            Path(os.environ["RLK_PLUGIN_OUTPUT"])
            / f"actor-gradients-rank{dist.get_rank()}-v{version}.json"
        )
        write_path.write_text(json.dumps(record))
        self._rlk_order_calls = []

    def _rlk_take_timers(self):
        """Timers since the previous update receipt, in seconds (device time from GPU events)."""
        torch.cuda.synchronize()
        taken = []
        for timer in self._rlk_timers:
            events = timer.pop("events", None)
            if events is not None:
                timer["device_seconds"] = events[0].elapsed_time(events[1]) / 1000.0
            taken.append(timer)
        self._rlk_timers = []
        self._rlk_loss_calls = []
        self._rlk_micro = 0
        return taken

    def _lm_head_logits_processor(self, logits, label, temperature, **kwargs):
        if not torch.all((temperature == 1) | (temperature == 0)):
            raise ValueError("raw policy logprobs require temperature=1 (zero only for padding)")
        if any(
            kwargs.get(key, False)
            for key in (
                "distillation_use_topk",
                "distillation_only",
                "score_centering",
                "calculate_sum_pi_squared",
            )
        ):
            raise ValueError("transformed policy scores are unsupported")
        result = super()._lm_head_logits_processor(logits, label, temperature, **kwargs)
        result["log_probs"] = result["raw_log_probs"]
        return result

    def get_per_tensor_param(self, base_sync_done=False, **kwargs):
        from megatron.core import parallel_state as mpu
        from rl_engine.integrations.engines.train.megatron.checkpoint import (
            export_native_checkpoint_parameters,
        )

        from .ownership import distributed_export
        from .weight_protocol import weight_stream

        # The official naive sync path calls export after automatic CPU offload.
        # Match its native exporter: NCCL broadcasts and HIP IPC need GPU storage.
        # Sync needs exported state, not the frozen packed bases. Rollout weights
        # have already resumed; restoring all Actor buffers here defeats phase reuse.
        self._rlk_phase("actor_weight_export")
        super().to("cuda", model=self.is_param_offload_enabled, optimizer=False, grad=False)
        model = self._rlk_models[0]
        validate_trainable_export(model)
        state = {}
        for name, value in export_native_checkpoint_parameters(model):
            if name in state:
                raise ValueError(f"duplicate original export name: {name}")
            state[name] = value.to("cuda")
        tensors, manifest = distributed_export(
            state,
            pp=mpu.get_pipeline_model_parallel_rank(),
            dp=mpu.get_data_parallel_rank(),
            ep=mpu.get_expert_model_parallel_rank(),
            expert_dp=mpu.get_expert_data_parallel_rank(),
            pp_size=mpu.get_pipeline_model_parallel_world_size(),
            dense_dp=mpu.get_data_parallel_world_size(),
            ep_size=mpu.get_expert_model_parallel_world_size(),
            version=self.rlk_weight_version,
        )
        from .m2f1 import enabled, recording, write_receipt

        if enabled() and torch.distributed.get_rank() == 0:
            write_receipt(
                f"policy-v{self.rlk_weight_version}.json",
                dict(
                    weight_version=self.rlk_weight_version,
                    manifest=manifest,
                    checkpoint=self._rlk_checkpoint_identity,
                ),
            )
        stream = weight_stream(
            tensors,
            manifest=manifest,
            version=self.rlk_weight_version,
            checkpoint=self._rlk_checkpoint_identity,
            device=next(iter(state.values())).device,
        )
        if not recording():
            return stream, None

        def phase_until_exhausted():
            # The export is a lazy stream: the phase ends when the consumer has read all of it.
            try:
                yield from stream
            finally:
                self._rlk_phase("actor_idle")

        return phase_until_exhausted(), None
