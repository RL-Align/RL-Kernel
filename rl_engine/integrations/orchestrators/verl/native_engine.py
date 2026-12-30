# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402 -- install the explicit import ABI adapters before upstream imports.
# flake8: noqa: E402
"""Opt-in real verl TrainingWorker engine with pristine upstream dependencies.

Register backend ``rlk_megatron`` before constructing TrainingWorker. Native
MCore constructs and schedules the model; RLK owns packed loading/operator
bindings, the raw-score boundary and versioned export/update only.
"""

from contextlib import ExitStack
from dataclasses import dataclass

import torch

from .native_imports import install_native_import_adapters

install_native_import_adapters()

from megatron.core.distributed import DistributedDataParallelConfig, finalize_model_grads
from megatron.core.utils import get_model_config
from verl.workers.config import McoreEngineConfig
from verl.workers.engine.base import EngineRegistry
from verl.workers.engine.megatron.transformer_impl import MegatronEngineWithLMHead

from rl_engine.integrations.engines.train.megatron.native_mhc import (
    normalize_native_causal_mask,
    selected_raw_logprobs,
)
from rl_engine.integrations.orchestrators.verl.mhc import bind_mhc_worker


@dataclass
class RLKNativeMcoreEngineConfig(McoreEngineConfig):
    strategy: str = "rlk_megatron"
    rlk_weight_version: int = 0
    rlk_mhc_backend: str = "rocm"
    rlk_allow_right_padding: bool = False
    # "batch": one canonical parameter-gradient reduction over every microbatch of the step
    # (microbatch-partition invariant; keeps all saved rows of the step on the device).
    # "microbatch": a canonical reduction per microbatch, accumulated by native DDP in the
    # fixed microbatch order (deterministic; bounded memory for long-context batches).
    rlk_canonical_scope: str = "batch"

    def __post_init__(self):
        if self.rlk_canonical_scope not in ("batch", "microbatch"):
            raise ValueError("rlk_canonical_scope must be 'batch' or 'microbatch'")
        if self.strategy != "rlk_megatron":
            raise ValueError("use the explicit rlk_megatron engine registration")
        object.__setattr__(self, "strategy", "megatron")
        try:
            super().__post_init__()
        finally:
            object.__setattr__(self, "strategy", "rlk_megatron")


@EngineRegistry.register("language_model", "rlk_megatron")
class RLKNativeMegatronEngine(MegatronEngineWithLMHead):
    def _build_megatron_module(self):
        from rl_engine.integrations.engines.train.megatron.checkpoint import load_native_checkpoint

        cfg = self.engine_config
        import os

        from rl_engine.integrations.engines.train.megatron.native_pipeline import (
            validate_native_parallel_layout,
        )

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
        else:
            world_size = int(os.environ.get("WORLD_SIZE", 0)) or None
        if getattr(cfg, "expert_model_parallel_size", 1) != 1 and world_size is None:
            raise ValueError(
                "native packed DSV4 EP>1 needs a known world size to check that DP is a multiple of EP"
            )
        validate_native_parallel_layout(cfg, world_size)
        if cfg.pipeline_model_parallel_size < 1:
            raise ValueError("native packed DSV4 engine requires PP >= 1")
        from rl_engine.integrations.engines.train.megatron.native_pipeline import (
            configure_native_pipeline,
        )

        configure_native_pipeline(self.provider)
        if self.peft_cls is not None or cfg.use_megatron_fsdp or self.is_value_model:
            raise ValueError("native packed DSV4 engine supports the ordinary actor/DDP path")
        self._rlk_models = []
        self.rlk_weight_version = cfg.rlk_weight_version

        def load_and_bind(models):
            for model in models:
                model._rlk_fused_qnorm = True
                model._rlk_original_qkv_codec = True
                load_native_checkpoint(model, self.model_config.local_path)
                if cfg.rlk_mhc_backend == "rocm_triton":
                    from rl_engine.integrations.engines.train.megatron.native_mhc import (
                        original_mhc_parameters,
                    )

                    self._rlk_mhc_parameters = original_mhc_parameters(model)
                worker = bind_mhc_worker(
                    model,
                    "training",
                    backend=cfg.rlk_mhc_backend,
                    mode="split",
                    version=self.rlk_weight_version,
                    observer=lambda *r: print(
                        "RLK_ACTOR_EXECUTION", r[:-1], tuple(r[-1].shape), flush=True
                    ),
                )
                original = model.forward

                def forward(*args, _forward=original, _worker=worker, **kwargs):
                    valid_lengths = None
                    if cfg.rlk_allow_right_padding:
                        from rl_engine.integrations.engines.train.megatron.logical_keys import (
                            right_padded_lengths,
                        )

                        valid_lengths = right_padded_lengths(
                            kwargs["input_ids"], self.rlk_logical_cases
                        )
                        if kwargs.get("attention_mask") is None:
                            raise ValueError(
                                "declared right padding requires the original BSHD mask"
                            )
                    if "attention_mask" in kwargs:
                        kwargs["attention_mask"] = normalize_native_causal_mask(
                            kwargs["attention_mask"],
                            kwargs["input_ids"].shape,
                            valid_lengths=valid_lengths,
                        )
                    with ExitStack() as scopes:
                        if _worker.backend == "rocm_triton":
                            from rl_engine.integrations.engines.train.megatron.logical_keys import (
                                logical_keys_for_input,
                            )

                            keys = logical_keys_for_input(
                                kwargs["input_ids"],
                                self.rlk_logical_cases,
                                valid_lengths=valid_lengths,
                            )
                            scopes.enter_context(_worker.logical_rows(keys))
                        scopes.enter_context(_worker.request(self.rlk_weight_version))
                        return _forward(*args, **kwargs)

                model.forward = forward
                self._rlk_models.append(model)
            return models

        self.provider.register_pre_wrap_hook(load_and_bind)
        # Use the native config ABI directly: Bridge 0.7's derived finalize calls
        # an upstream __post_init__ that was removed in this pinned native MCore.
        ddp = None
        if not cfg.forward_only:
            opts = dict(self._resolve_override_ddp_config())
            opts.setdefault("use_distributed_optimizer", cfg.use_distributed_optimizer)
            opts.setdefault("grad_reduce_in_fp32", True)
            if opts.get("overlap_grad_reduce") or opts.get("overlap_param_gather"):
                raise ValueError("initial DSV4 engine does not support overlapped DDP")
            ddp = DistributedDataParallelConfig(**opts)
            ddp.finalize()
        models = self.provider.provide_distributed_model(
            wrap_with_ddp=not cfg.forward_only,
            ddp_config=ddp,
            fp16=self.provider.fp16,
            bf16=self.provider.bf16,
            use_megatron_fsdp=False,
        )
        if len(models) != 1 or len(self._rlk_models) != 1:
            raise ValueError("initial native DSV4 engine requires one local model")
        self.tf_config = get_model_config(models[0])
        if cfg.rlk_mhc_backend == "rocm_triton":
            from rl_engine.integrations.engines.train.megatron.native_mhc import (
                original_mhc_parameters,
            )

            current = original_mhc_parameters(self._rlk_models[0])
            if set(current) != set(self._rlk_mhc_parameters) or any(
                current[name] is not self._rlk_mhc_parameters[name] for name in current
            ):
                raise RuntimeError("native Float16/DDP wrapping replaced an mHC Parameter")
            print("RLK_AMD662_FP32_PARAMETER_IDENTITY", sorted(current), flush=True)
        return models

    def _build_optimizer(self):
        from verl.utils.megatron.optimizer import get_megatron_optimizer, init_megatron_optim_config

        conf = init_megatron_optim_config(
            self.optimizer_config,
            use_distributed_optimizer=self.engine_config.use_distributed_optimizer,
            fp16=self.param_dtype == torch.float16,
            bf16=self.param_dtype == torch.bfloat16,
        )
        optimizer = get_megatron_optimizer(model=self.module, config=conf)
        if self.engine_config.rlk_mhc_backend == "rocm_triton":
            registered = {id(p) for group in optimizer.param_groups for p in group["params"]}
            missing = [
                name for name, p in self._rlk_mhc_parameters.items() if id(p) not in registered
            ]
            if missing:
                raise RuntimeError(f"original mHC Parameters absent from optimizer: {missing}")
            print(
                "RLK_AMD662_OPTIMIZER_PARAMETER_IDENTITY", len(self._rlk_mhc_parameters), flush=True
            )
        for chunk in self.module:
            config = get_model_config(chunk)
            config.grad_scale_func = optimizer.scale_loss
            config.finalize_model_grads_func = finalize_model_grads
        return optimizer

    def forward_backward_batch(self, data, loss_function=None, forward_only=False):
        if self.engine_config.rlk_mhc_backend != "rocm_triton" or forward_only:
            return super().forward_backward_batch(data, loss_function, forward_only=forward_only)
        from rl_engine.ops.autograd.canonical_backward import canonical_backward_session

        if self.engine_config.rlk_canonical_scope == "microbatch":
            # forward_step opens one session per microbatch; each autograd node keeps the
            # session it registered with, so 1F1B interleaving needs no shared state.
            self._rlk_microbatch_sessions = []
            try:
                result = super().forward_backward_batch(data, loss_function, forward_only=False)
                sessions = self._rlk_microbatch_sessions
            finally:
                self._rlk_microbatch_sessions = None
            if not sessions:
                raise RuntimeError("microbatch canonical scope saw no microbatch")
            uses, received = {}, {}
            for session in sessions:
                session.validate_complete()
                for name, entries in session.uses.items():
                    uses[name] = uses.get(name, 0) + len(entries)
                    received[name] = received.get(name, 0) + session.received.get(name, 0)
            print(
                "RLK_AMD662_CANONICAL_BACKWARD_COMPLETED",
                dict(scope="microbatch", microbatches=len(sessions)),
                uses,
                received,
                flush=True,
            )
            return result
        with canonical_backward_session() as session:
            result = super().forward_backward_batch(data, loss_function, forward_only=False)
            session.validate_complete()
            print(
                "RLK_AMD662_CANONICAL_BACKWARD_COMPLETED",
                {name: len(entries) for name, entries in session.uses.items()},
                session.received,
                flush=True,
            )
        return result

    def forward_step(self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func):
        from verl.utils import tensordict_utils as tu

        from rl_engine.ops.autograd.canonical_backward import (
            active_session,
            canonical_backward_session,
        )

        batch = next(batch_iter)
        sessions = getattr(self, "_rlk_microbatch_sessions", None)
        if sessions is not None:
            with canonical_backward_session() as session:
                sessions.append(session)
                return super().forward_step(
                    iter((batch,)), model, logits_processor_func, postprocess_micro_batch_func
                )
        session = active_session()
        if session is not None:
            count = tu.get_non_tensor_data(batch, key="num_micro_batch", default=None)
            if type(count) is not int:
                raise RuntimeError("native schedule must declare the actual microbatch count")
            session.expect_uses(count)
        return super().forward_step(
            iter((batch,)), model, logits_processor_func, postprocess_micro_batch_func
        )

    def _lm_head_logits_processor(self, logits, label, temperature, **kwargs):
        model = self._rlk_models[0]
        with model._rlk_p1.request(self.rlk_weight_version):
            raw = selected_raw_logprobs(
                model, logits, label, weight_version=self.rlk_weight_version
            )
        # Parent owns its transformed log_probs/entropy API. Keep the original
        # custom-autograd logits untouched and expose full-distribution raw scores.
        result = super()._lm_head_logits_processor(logits.clone(), label, temperature, **kwargs)
        result["raw_log_probs"] = raw
        return result

    def optimizer_step(self):
        version = self.rlk_weight_version + 1
        with ExitStack() as stack:
            for model in self._rlk_models:
                stack.enter_context(model._rlk_p1.updating(version, torch.cuda.synchronize))
            norm = super().optimizer_step()
        self.rlk_weight_version = version
        return norm

    def get_per_tensor_param(self, base_sync_done=False, **kwargs):
        from rl_engine.integrations.engines.train.megatron.checkpoint import (
            export_native_checkpoint_parameters,
        )

        model = self._rlk_models[0]
        if self.engine_config.pipeline_model_parallel_size == 1:
            return export_native_checkpoint_parameters(model), None
        from megatron.core import parallel_state

        from rl_engine.integrations.engines.train.megatron.pipeline_export import (
            export_pipeline_state,
        )

        return (
            export_pipeline_state(
                dict(export_native_checkpoint_parameters(model)),
                pp_group=parallel_state.get_pipeline_model_parallel_group(),
                dp_group=parallel_state.get_data_parallel_group(),
                weight_version=self.rlk_weight_version,
            ),
            None,
        )
