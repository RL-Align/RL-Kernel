# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""DSV4 ROCm worker and the pinned official verl colocated IPC extension.

Operator bindings follow RL-Align/verl PRs #1/#3/#4/#5; orchestration stays
with official verl and vLLM. The file-based diagnostic worker is independent.
"""

import os

import torch
from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver
from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension
from vllm.v1.worker.gpu_worker import Worker


class DSV4ROCmWorker(Worker):
    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        # vLLM profiles dummy inputs before the trainer can send version zero.
        self._rlk_admission_started = True
        return result

    def execute_model(self, scheduler_output):
        # Not in the bound ``model.forward``: a replayed decode graph does not call it.
        if getattr(self, "_rlk_admission_started", False) and not self._rlk_verified:
            raise RuntimeError("rollout requires verified initial Actor/checkpoint synchronization")
        with self._rlk_worker.request(self._rlk_worker.version):
            return super().execute_model(scheduler_output)

    def sleep(self, level=1):
        # Frozen packed bases are loaded once, never present in the update stream.
        return super().sleep(level=1)

    def load_model(self, **kwargs):
        from vllm.v1.attention.backends.mla.indexer import dsa_indexer_uses_fp4

        from .hash_table import original_hash_table_loading
        from .mi35x_moe import native_w4a16_loading

        if dsa_indexer_uses_fp4(self.vllm_config):
            raise ValueError("DSV4 Plugin needs indexer_kv_dtype=fp8: the Actor scores FP8 keys")
        os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"
        with native_w4a16_loading(), original_hash_table_loading():
            super().load_model(**kwargs)
        # Persistent communication arenas must not enter the sleepable pool.
        from .tp_exact import prepare_tp_collective

        prepare_tp_collective(self.vllm_config)
        if not self.vllm_config.model_config.enable_cumem_allocator:
            raise ValueError("DSV4 Plugin hybrid rollout requires the native sleep allocator")
        # The native loader already owns its weight-pool scope. Cover only RLK
        # allocations made after it returns, including original projection copies.
        allocated = torch.cuda.memory_allocated()
        with self._maybe_get_memory_pool_context(tag="weights"):
            self._rlk_bind_model()
        torch.cuda.synchronize()
        self.model_runner.model_memory_usage += torch.cuda.memory_allocated() - allocated

    def _rlk_bind_model(self):
        from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size

        from rl_engine.backends.rocm.attention.compressor_schedule import (
            pin_c128_compressor_schedule,
        )
        from rl_engine.integrations.orchestrators.verl.m2f1 import enabled, rollout_identity
        from rl_engine.integrations.orchestrators.verl.mhc import bind_mhc_worker
        from rl_engine.integrations.orchestrators.verl.weight_protocol import checkpoint_identity

        from .compressor_projection import bind_rollout_compressor_projection
        from .group_projection import bind_original_group_projection
        from .indexer_paged_logits import (
            bind_rollout_paged_indexer_logits,
            bind_rollout_weights_proj,
        )
        from .indexer_topk_det import bind_rollout_deterministic_indexer_topk
        from .native_decode import bind_rollout_decode
        from .native_sparse import bind_rollout_sparse
        from .outputs import bind_output_head, selected_raw_logprobs
        from .q_up_projection import bind_q_up_projection
        from .routed_combine import bind_rollout_fixed_routed_combine
        from .router_projection import bind_rollout_router_projection
        from .shared_down import bind_shared_down
        from .tp_exact import assert_eager

        if enabled():
            self._rlk_placement = rollout_identity(self)
        wrapper = self.model_runner.get_model()
        model = wrapper.model
        self._rlk_checkpoint_identity = checkpoint_identity(self.model_config.model)
        self._rlk_verified = False
        self._rlk_worker = bind_mhc_worker(
            model,
            "rollout",
            backend=os.environ.get("RLK_VERL_MHC_BACKEND", "rocm_triton"),
            mode="split",
            version=0,
        )
        bind_shared_down(model, self._rlk_worker)
        bind_rollout_fixed_routed_combine()
        bind_rollout_deterministic_indexer_topk()
        bind_rollout_paged_indexer_logits()
        pin_c128_compressor_schedule()
        tp_exact = get_tensor_model_parallel_world_size() > 1
        arch = torch.cuda.get_device_properties(self.device).gcnArchName.split(":")[0]
        # TP1 reads its expert mask on the host, which a graph cannot do.
        assert_eager(self.vllm_config, decode_graphs=tp_exact and arch == "gfx950")
        if tp_exact:
            from .routed_experts_tp import bind_tp_exact_routed_experts
            from .shared_expert_tp import bind_tp_exact_shared_expert
            from .tp_exact import bind_exact_embedding, bind_exact_moe_runner

            if get_pp_group().is_first_rank:
                bind_exact_embedding(model.embed_tokens)
        for index in range(model.start_layer, model.end_layer):
            layer = model.layers[index]
            bind_q_up_projection(layer.attn)
            bind_rollout_compressor_projection(layer.attn)
            bind_rollout_weights_proj(layer.attn)
            bind_rollout_router_projection(layer.ffn.gate)
            bind_rollout_sparse(
                layer.attn,
                max_workspace_bytes=int(os.environ.get("RLK_VERL_SPARSE_WORKSPACE_BYTES", 1 << 30)),
            )
            bind_original_group_projection(layer.attn, self.model_config.model, index)
            if tp_exact:
                bind_tp_exact_shared_expert(layer.ffn, self.model_config.model, index)
                bind_tp_exact_routed_experts(layer.ffn, self.model_config.model, index)
                bind_exact_moe_runner(layer.ffn.experts)
            bind_rollout_decode(layer.attn)

        original = model.forward

        def forward(*args, **kwargs):
            with self._rlk_worker.request(self._rlk_worker.version):
                return original(*args, **kwargs)

        model.forward = forward
        if get_pp_group().is_last_rank:
            bind_output_head(wrapper, self._rlk_worker)
            if self.model_runner.sampler.logprobs_mode != "raw_logprobs":
                raise ValueError("DSV4 ROCm requires raw_logprobs")
            from vllm.v1.worker.gpu.sample import logprob

            def raw(logits, token_ids):
                return selected_raw_logprobs(
                    wrapper, logits, token_ids, weight_version=self._rlk_worker.version
                )

            logprob.compute_token_logprobs = raw


class DSV4ROCmWorkerExtension(vLLMColocateWorkerExtension):
    def update_weights_from_ipc(self, peft_config=None, base_sync_done=False, use_shm=False):
        import time

        from rl_engine.integrations.orchestrators.verl.weight_protocol import WeightTransaction

        started = time.perf_counter()
        from rl_engine.integrations.orchestrators.verl.m2f1 import recording

        if recording() and self._rlk_placement["tp_rank"] == 0:
            from rl_engine.integrations.orchestrators.verl.hbm import mark_phase

            mark_phase(
                self._rlk_placement["node_ip"],
                f"rollout-engine{self._rlk_placement['engine']}",
                "rollout_weight_sync",
            )
        if peft_config:
            raise ValueError("native packed DSV4 does not use LoRA synchronization")
        worker = self._rlk_worker
        initial = not self._rlk_verified
        version = 0 if initial else worker.version + 1
        transaction = WeightTransaction(
            self.model_runner.get_model(),
            checkpoint=self._rlk_checkpoint_identity,
            version=version,
            initial=initial,
            expected_names=getattr(self, "_rlk_manifest_names", None),
        )
        receiver = BucketedWeightReceiver(
            zmq_handle=self._get_zmq_handle(), device=self.device, use_shm=use_shm
        )
        self._rlk_verified = False
        scope = worker.request(0) if initial else worker.updating(version, torch.cuda.synchronize)
        with scope:
            receiver.receive_weights(on_bucket_received=transaction.consume)
            if not transaction.ended:
                raise RuntimeError("weight stream did not complete")
        self._rlk_verified = True
        self._rlk_manifest_names = set(transaction.header["manifest"])
        self._rlk_manifest = transaction.header["manifest"]
        self._rlk_last_readback = dict(
            weight_version=version,
            checkpoint=self._rlk_checkpoint_identity,
            parameter_load_completed=True,
            weight_changed=any(item["changed"] for item in transaction.checked.values()),
            verified_original_tensors=transaction.checked,
        )
        from rl_engine.integrations.orchestrators.verl.m2f1 import enabled, recording, write_receipt

        if enabled():
            self._rlk_last_readback.update(self._rlk_placement)
            if recording():
                self._rlk_last_readback.update(
                    gpu_memory_utilization=self.vllm_config.cache_config.gpu_memory_utilization
                )
            self._rlk_last_readback.update(
                sync_seconds=time.perf_counter() - started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
            # Persist only descriptors. CPU snapshots/IPC views are never retained.
            identity = self._rlk_placement
            write_receipt(
                f"rollout-engine{identity['engine']}-tp{identity['tp_rank']}-v{version}.json",
                self._rlk_last_readback,
            )
            if recording() and identity["tp_rank"] == 0:
                from rl_engine.integrations.orchestrators.verl.hbm import mark_phase

                mark_phase(
                    identity["node_ip"], f"rollout-engine{identity['engine']}", "rollout_idle"
                )
        return self._rlk_last_readback

    def rlk_weight_readback(self):
        """Re-read live parameters and compare with the last completed IPC receipt."""
        if not self._rlk_verified:
            raise RuntimeError("rollout weights are unverified")
        from vllm.distributed import get_pp_group, get_tensor_model_parallel_rank

        from rl_engine.integrations.orchestrators.verl.weight_protocol import descriptor

        from .checkpoint_sync import readback_original_tensor

        with self._rlk_worker.request(self._rlk_worker.version):
            for name, receipt in self._rlk_last_readback["verified_original_tensors"].items():
                spec = self._rlk_manifest[name]
                shape_only = torch.empty(
                    spec["shape"],
                    dtype=getattr(torch, spec["dtype"].removeprefix("torch.")),
                    device="meta",
                )
                actual = readback_original_tensor(self.model_runner.get_model(), name, shape_only)[
                    2
                ]
                current = descriptor(actual)
                if any(current[key] != receipt[key] for key in ("shape", "dtype", "sha256")):
                    raise RuntimeError(f"live rollout parameter changed after IPC: {name}")
        return dict(
            self._rlk_last_readback,
            pipeline_stage=get_pp_group().rank_in_group,
            tensor_parallel_rank=get_tensor_model_parallel_rank(),
            pid=os.getpid(),
        )
