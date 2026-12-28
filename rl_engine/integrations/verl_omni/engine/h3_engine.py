# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""``rl_kernel_h3``: the MiniMax-H3 FlowGRPO + LoRA actor on RL-Kernel's TP x CP x DP grid.

The engine puts RL-Kernel's ``H3GridActor`` behind verl's ``BaseEngine``. The grid runs the
transformer and its backward; inputs, SDE transition, log-prob and loss are verl-omni's own code,
run on the grid's velocity.

* **Topology.** Global rank ``dp_rank * tp * cp + cp_rank * tp + tp_rank``. verl sees DP = 1: every
  rank gets the whole batch, and rank 0 reports the outputs. With ``dp > 1`` replica ``r`` runs
  passes ``r, r + dp, ...`` and ``H3GridActor.exchange`` adds the gradients in pass order, so they
  are the bytes of one replica running every pass.
* **Gradient scale.** Each of the ``N * S`` passes (samples x SDE steps) has its loss divided by
  ``N * S``, and the grid's LoRA gradients are exact shards of that loss's gradient: the mean over
  the mini-batch, which is what FSDP2 gets by averaging its ranks. So ``sp_size`` is 1 and nothing
  else is reduced or rescaled.
* **Digests.** Every replay is compared with the rollout's digests (``digests``). verl-omni keeps no
  engine metric of the old-log-prob pass, so its counts (``actor/rlk_*``, the bitwise gate) are
  logged with the next training pass, whose own counts are ``actor/rlk_train_*``.
* **LoRA.** ``B = 0`` and ``A ~ N(0, 1) / r``, peft's ``gaussian`` init on RL-Kernel's own random
  stream. verl-omni's colocated sync pairs each actor rank with the rollout worker on its GPU, and
  the engine sends that worker its shard (:meth:`RLKernelH3Engine.get_per_tensor_param`).

Importing this module (``actor_rollout_ref.model.external_lib``) registers the engine. The grid is
imported in :meth:`RLKernelH3Engine.initialize`, so the import needs no GPU.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
from types import SimpleNamespace
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.distributed as dist
from diffusers import MiniMaxH3Transformer3DModel
from tensordict import TensorDict
from torch.utils._pytree import tree_map_only

try:  # verl since eb5e6920
    from verl.utils.distributed.device import get_device_id, get_device_name
    from verl.utils.tensor import tensordict_utils as tu
except ImportError:
    from verl.utils import tensordict_utils as tu
    from verl.utils.device import get_device_id, get_device_name
from verl.workers.engine.base import BaseEngine, BaseEngineCtx, EngineRegistry
from verl.workers.engine.utils import prepare_micro_batches
from verl_omni.pipelines.minimax_h3_flow_grpo.common import split_joint_latents
from verl_omni.pipelines.minimax_h3_flow_grpo.diffusers_training_adapter import MiniMaxH3FlowGRPO
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.workers.engine.fsdp.diffusers_impl import PPODiffusersFSDPEngine

from ..digests import DIGEST_FIELDS, count_mismatches, h3_pair_digest
from .config import RL_KERNEL_H3_STRATEGY, RLKernelH3EngineConfig

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# The recipe's LoRA targets (run_minimax_h3_t2va_lora_v1.sh); RL-Kernel attaches exactly these.
H3_RECIPE_LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2")
METRIC_PREFIX = "rlk_"


def _check_configs(cfg, optim) -> None:
    """Refuse every model and optimizer setting the RL-Kernel grid does not implement."""
    targets = cfg.target_modules or ()
    needs = {
        "MiniMax-H3 FlowGRPO": DiffusionModelBase.get_class(cfg) is MiniMaxH3FlowGRPO,
        "lora_rank > 0": cfg.lora_rank > 0,
        f"target_modules={list(H3_RECIPE_LORA_TARGETS)}": not isinstance(targets, str)
        and set(targets) == set(H3_RECIPE_LORA_TARGETS),
        "lora_init_weights gaussian or true": str(cfg.lora_init_weights).lower()
        in ("gaussian", "true"),
        "lora_dtype null or bfloat16": cfg.lora_dtype in (None, "bfloat16", "bf16"),
        "lora_adapter_path null": cfg.lora_adapter_path is None,
        "target_parameters null": not cfg.target_parameters,
        "exclude_modules null": not cfg.exclude_modules,
        "policy_state_adapters=[default]": tuple(cfg.policy_state_adapters) == ("default",),
        "lora.merge=false": not (cfg.lora or {}).get("merge", False),
        "optim AdamW with its defaults": optim.optimizer == "AdamW"
        and not optim.override_optimizer_config,
        "optim.clip_grad > 0": optim.clip_grad > 0,
        "a constant learning rate": optim.lr_scheduler_type == "constant"
        and (optim.lr_warmup_steps or 0) <= 0
        and optim.lr_warmup_steps_ratio == 0,
    }
    unmet = [need for need, met in needs.items() if not met]
    if unmet:
        raise ValueError(f"rl_kernel_h3 engine needs {unmet}")


class _GridVelocity(MiniMaxH3Transformer3DModel):
    """Stands in for the transformer in verl-omni's replay, which picks the forward by class."""

    def __init__(self, video: torch.Tensor, audio: torch.Tensor):
        torch.nn.Module.__init__(self)
        self.velocity = (video, audio)

    def forward(self, **inputs: Any):
        return self.velocity


@EngineRegistry.register(
    model_type="diffusion_model", backend=[RL_KERNEL_H3_STRATEGY], device=["cuda"]
)
class RLKernelH3Engine(BaseEngine):
    """verl engine over RL-Kernel's ``H3GridActor`` (see the module doc)."""

    # verl-omni's own batch handling; it reads the names below from this engine.
    prepare_model_inputs = PPODiffusersFSDPEngine.prepare_model_inputs
    prepare_model_outputs = PPODiffusersFSDPEngine.prepare_model_outputs
    _unpad_condition_rows = PPODiffusersFSDPEngine._unpad_condition_rows
    _unpad_nested_embeds = staticmethod(PPODiffusersFSDPEngine._unpad_nested_embeds)
    use_ulysses_sp = False

    is_param_offload_enabled = False
    is_optimizer_offload_enabled = False

    def __init__(
        self,
        model_config,
        engine_config: RLKernelH3EngineConfig,
        optimizer_config,
        checkpoint_config,
    ):
        super().__init__()
        if not isinstance(engine_config, RLKernelH3EngineConfig):
            raise TypeError(
                "select the rl_kernel_h3 engine with diffusion/model_engine=rl_kernel_h3, not only "
                "actor.strategy"
            )
        if engine_config.forward_only:
            raise NotImplementedError("rl_kernel_h3 engine has no reference policy")
        _check_configs(model_config, optimizer_config)
        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.mode = None
        self.tp, self.cp, self.dp = engine_config.tp, engine_config.cp, engine_config.dp
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        if self.world_size != self.tp * self.cp * self.dp:
            raise ValueError(
                f"the grid tp={self.tp} x cp={self.cp} x dp={self.dp} does not fill the default "
                f"process group of {self.world_size} actor ranks"
            )
        self.dp_rank = self.rank // (self.tp * self.cp)
        self.transformer_dir = str(
            model_config.config_path
            or os.path.join(model_config.local_path, model_config.transformer_subfolder)
        )
        # Built by initialize().
        self.module: Any = None
        self.scheduler: Any = None
        self.actor: Any = None
        self.optimizer: Any = None
        self.lr_scheduler: Any = None
        self._device: Any = None
        self._saved: list[str] = []
        # The LoRA version: optimizer steps taken. The rollout holds the last one it was sent.
        self._lora_version = 0
        self._sent_version: Optional[int] = None
        self._replay_counts: dict[str, int] = {}  # since the last training pass

    def initialize(self):
        """Grid, weight-sharded frozen base, LoRA, ``H3GridActor``, AdamW and the transition."""
        try:
            from verl.utils.tensor.torch_functional import get_constant_schedule_with_warmup
        except ImportError:
            from verl.utils.torch_functional import get_constant_schedule_with_warmup

        from rl_engine.integrations.engines.train import h3_grid_actor as ga
        from rl_engine.validation.models import h3_lora, h3_sharded_load, h3_tp

        from ..rollout.transition import install_strict_transition

        install_strict_transition()
        cfg, opt = self.engine_config, self.optimizer_config
        # The single-GPU reference runs without TF32; pin it for the whole actor process.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self._device = torch.device(get_device_name(), get_device_id())
        grid = h3_tp.make_grid(
            self.tp,
            self.cp,
            dp=self.dp,
            attention=cfg.attention,
            cp_mode=cfg.cp_mode,
            lora_gemm=cfg.lora_gemm,
        )
        model = h3_sharded_load.load_sharded_model(
            self.transformer_dir, self.tp, grid.tp_rank, self._device
        )
        model.eval()  # as in the rollout; no H3 module depends on the mode
        if self.model_config.enable_gradient_checkpointing:
            model.enable_gradient_checkpointing()
        for p in model.parameters():
            p.requires_grad_(False)
        h3_lora.attach_lora(
            model,
            self.tp,
            grid.tp_rank,
            rank=int(self.model_config.lora_rank),
            alpha=float(self.model_config.lora_alpha),
            seed=cfg.lora_seed,
            b_zero=True,
            device=self._device,
            refiner=cfg.refiner_lora,
        )
        self.actor = ga.H3GridActor(
            model, grid, sp=cfg.sequence_parallel, strict_boundaries=cfg.strict_boundaries
        )
        self.optimizer = ga.make_optimizer(
            self.actor.parameters(),
            lr=opt.lr,
            weight_decay=opt.weight_decay,
            betas=tuple(opt.betas),
        )
        self.lr_scheduler = get_constant_schedule_with_warmup(self.optimizer, num_warmup_steps=0)
        self.module = model
        self.scheduler = MiniMaxH3FlowGRPO.build_scheduler(self.model_config)

    def train_mode(self, **kwargs):
        return RLKernelH3ModeCtx(self, mode="train", **kwargs)

    def eval_mode(self, **kwargs):
        return RLKernelH3ModeCtx(self, mode="eval", **kwargs)

    def get_data_parallel_rank(self):
        return 0

    def get_data_parallel_size(self):
        return 1

    def get_data_parallel_group(self):
        return None

    def is_mp_src_rank_with_outputs(self):
        return self.rank == 0

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """The grid stays on its GPU: a move to the CPU is refused, any other is a no-op."""
        if device == "cpu" and (model or optimizer or grad):
            raise NotImplementedError("rl_kernel_h3 engine does not support offload")

    def disable_adapter(self):
        raise NotImplementedError("rl_kernel_h3 engine has no reference policy")

    # --- forward / backward -------------------------------------------------------------------

    def forward_step(
        self,
        micro_batch: TensorDict,
        loss_function: Optional[Callable],
        forward_only: bool,
        step: int,
        digests: bool = True,
        pass_index: Optional[int] = None,
    ) -> tuple[dict[str, Any], Optional[tuple[torch.Tensor, torch.Tensor]]]:
        """One (sample, SDE step) pass: ``(output, (velocity, mean) digests)``.

        verl-omni's ``forward_step`` runs on a stand-in engine whose module returns the velocity the
        grid just computed. In training the grid then runs the backward and adds the gradients.
        ``pass_index`` (``dp > 1``) is the pass's place in the accumulation: its gradients wait for
        ``H3GridActor.exchange``.
        """
        model_inputs, negative = self.prepare_model_inputs(micro_batch=micro_batch, step=step)
        if negative is not None:
            raise NotImplementedError("rl_kernel_h3 engine does not run classifier-free guidance")
        grid_inputs = {k: v for k, v in model_inputs.items() if not k.startswith("_h3_")}
        held: dict[str, Any] = {}

        def prepare_model_outputs(**kwargs):
            # verl-omni versions differ in what a training step returns, so keep the mean from here.
            outputs = self.prepare_model_outputs(**kwargs)
            held["mean"] = outputs["prev_sample_mean"]
            return outputs

        def replay(video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
            upstream: Any = SimpleNamespace(
                module=_GridVelocity(video, audio),
                scheduler=self.scheduler,
                model_config=self.model_config,
                prepare_model_inputs=lambda **_: (model_inputs, None),
                prepare_model_outputs=prepare_model_outputs,
                get_data_parallel_group=self.get_data_parallel_group,
            )
            loss, held["output"] = PPODiffusersFSDPEngine.forward_step(
                upstream, micro_batch, loss_function, forward_only, step
            )
            if digests:
                held["digests"] = self._step_digests(video, audio, held["mean"], model_inputs)
            return loss

        if forward_only:
            with torch.no_grad():
                replay(*self.actor.forward(grid_inputs))
        else:
            deferred = {} if pass_index is None else {"defer": pass_index}
            self.actor.forward_backward(grid_inputs, replay, **deferred)
        return held["output"], held.get("digests")

    @staticmethod
    def _step_digests(video, audio, prev_sample_mean, model_inputs):
        masks = model_inputs["_h3_video_update_mask"], model_inputs["_h3_audio_update_mask"]
        mean = split_joint_latents(prev_sample_mean, *(int(mask.sum()) for mask in masks))
        return h3_pair_digest(video[:, masks[0]], audio[:, masks[1]]), h3_pair_digest(*mean)

    def forward_backward_batch(
        self, data: TensorDict, loss_function: Optional[Callable], forward_only: bool = False
    ):
        """Samples x SDE steps in upstream's order, one packed sequence per grid call."""
        micro_batch_size = tu.get_non_tensor_data(data, "micro_batch_size_per_gpu", default=None)
        if micro_batch_size != 1:
            raise ValueError(
                "actor.ppo_micro_batch_size_per_gpu and rollout.log_prob_micro_batch_size_per_gpu "
                f"must be 1, got {micro_batch_size}"
            )
        if not set(DIGEST_FIELDS) <= set(data.keys()):
            raise KeyError(f"the batch lacks the rollout's {DIGEST_FIELDS}")
        return_model_output = tu.get_non_tensor_data(data, "return_model_output", default=False)
        # As upstream, diffusion runs fixed micro-batches whatever the worker injected.
        tu.assign_non_tensor(data, sp_size=1, use_dynamic_bsz=False)
        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=None, same_micro_num_in_dp=True
        )
        steps = int(data["all_timesteps"].shape[1])
        total = len(micro_batches) * steps
        # A training pass replays the rollout's policy until the first optimizer step changes the
        # LoRA; the old-log-prob pass always does.
        compare = forward_only or self._lora_version == self._sent_version

        results: dict[int, tuple[dict, list[int]]] = {}
        micro_batch: Any = None
        held = -1
        for first in range(0, total, self.dp):
            n = first + self.dp_rank
            if n < total:
                i, step = divmod(n, steps)
                if i != held:
                    micro_batch, held = micro_batches[i].to(self._device), i
                    tu.assign_non_tensor(micro_batch, gradient_accumulation_steps=total)
                output, digests = self.forward_step(
                    micro_batch,
                    loss_function,
                    forward_only,
                    step,
                    digests=compare,
                    pass_index=n if self.dp > 1 else None,
                )
                differ = [
                    count_mismatches(micro_batch[field][0, step], digest)
                    for field, digest in zip(DIGEST_FIELDS, digests or (), strict=compare)
                ]
                if not (forward_only or return_model_output):
                    del output["model_output"]
                results[n] = (output, differ)
            if self.dp > 1 and not forward_only:
                self.actor.exchange()
        if self.dp > 1:
            results = self._gather_passes(results, total)

        output_lst = []
        for i in range(len(micro_batches)):
            passes = [results[i * steps + step][0] for step in range(steps)]
            output_lst.append({key: [out[key] for out in passes] for key in passes[0]})
        # It reads only static helpers from the engine, which differ between verl-omni versions.
        upstream: Any = PPODiffusersFSDPEngine
        out = upstream.postprocess_batch_func(
            upstream, output_lst=output_lst, indices=indices, data=data
        )

        tag = METRIC_PREFIX if forward_only else METRIC_PREFIX + "train_"
        counts = {tag + "digests_skipped": 4 * total}  # two fields x two modalities per pass
        if compare:
            velocity, mean = (sum(differ[k] for _, differ in results.values()) for k in (0, 1))
            counts = {
                tag + "velocity_mismatch": velocity,
                tag + "mean_mismatch": mean,
                tag + "digests_compared": 4 * total,
            }
            if velocity or mean:
                logger.warning("rl_kernel_h3 replay differs from the rollout: %s", counts)
        out["metrics"].update(counts)
        if forward_only:
            for name, count in counts.items():
                self._replay_counts[name] = self._replay_counts.get(name, 0) + count
        else:
            out["metrics"].update(self._replay_counts)
            self._replay_counts = {}
        return out

    def _gather_passes(self, results: dict, total: int) -> dict:
        """Every pass's result, from the DP replica that ran it, on every rank."""

        def move(obj, device):
            return tree_map_only(torch.Tensor, lambda t: t.detach().to(device), obj)

        everyone: list[Any] = [None] * self.dp
        dist.all_gather_object(everyone, move(results, "cpu"), group=self.actor.grid.dp_group)
        merged = {n: result for replica in everyone for n, result in replica.items()}
        if sorted(merged) != list(range(total)):
            raise RuntimeError(f"the DP replicas ran passes {sorted(merged)} of {total}")
        return move(merged, self._device)

    # --- optimizer ----------------------------------------------------------------------------

    def optimizer_zero_grad(self):
        self.actor.zero_grad()

    def optimizer_step(self) -> float:
        """Exact clip to ``clip_grad``, then AdamW unless the norm is not finite."""
        self.actor.finish_grads()
        grad_norm = float(self.actor.clip_grad_norm_(self.optimizer_config.clip_grad))
        if math.isfinite(grad_norm):
            self.optimizer.step()
            self._lora_version += 1
        else:
            logger.warning("grad_norm is not finite: %s; skipping this optimizer step.", grad_norm)
            self.actor.zero_grad()
        return grad_norm

    def lr_scheduler_step(self):
        self.lr_scheduler.step()
        return self.lr_scheduler.get_last_lr()[0]

    # --- weight sync --------------------------------------------------------------------------

    def get_lora_peft_config(self, adapter_name: str = "default") -> dict[str, Any]:
        """Goes to the rollout worker with the weights: how to bind RL-Kernel's DiT."""
        cfg = self.engine_config
        return {
            "transformer_dir": self.transformer_dir,
            "strict_boundaries": cfg.strict_boundaries,
            "attention": cfg.attention,
            "lora_gemm": cfg.lora_gemm,
            "scale": self.actor.scale,
        }

    def get_per_tensor_param(self, base_sync_done: bool = False, **kwargs):
        """The LoRA shard of the rollout worker on this GPU, as pieces of ``H3GridActor``'s file.

        Collective: the export checks that the replicas hold the same LoRA. Before the first LoRA
        verl-omni asks for the base weights, which the worker reads from the checkpoint itself.
        """
        shard = np.empty(0, np.uint8)
        if base_sync_done:
            with tempfile.TemporaryDirectory() as folder:
                rollout_tp = self.engine_config.rollout_tp or None
                shard = np.fromfile(
                    self.actor.export(folder, rollout_tp=rollout_tp)["path"], np.uint8
                )
            self._sent_version = self._lora_version
        pieces = torch.from_numpy(shard).split(64 << 20)
        return ((str(i), p) for i, p in enumerate(pieces) if p.numel()), self.get_lora_peft_config()

    # --- checkpoint ---------------------------------------------------------------------------

    def _checkpoint_file(self, folder: str, hdfs_path: Optional[str]) -> str:
        if hdfs_path is not None:
            raise NotImplementedError("rl_kernel_h3 engine uses local checkpoints only")
        return os.path.join(folder, f"rl_kernel_h3_world_{self.world_size}_rank_{self.rank}.pt")

    def save_checkpoint(
        self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None, **kwargs
    ) -> None:
        """One file per rank: its LoRA shard, AdamW, RNG and LR scheduler."""
        path = self._checkpoint_file(local_path, hdfs_path)
        os.makedirs(local_path, exist_ok=True)
        actor = self.actor.checkpoint_state(self.optimizer)
        torch.save({"actor": actor, "lr_scheduler": self.lr_scheduler.state_dict()}, path + ".tmp")
        os.replace(path + ".tmp", path)
        dist.barrier()
        self._saved.append(local_path)
        while max_ckpt_to_keep and len(self._saved) > max_ckpt_to_keep:
            old = self._saved.pop(0)
            if self.rank == 0:
                shutil.rmtree(old, ignore_errors=True)

    def load_checkpoint(self, local_path, hdfs_path=None, *args, **kwargs) -> None:
        """Restore this rank's file; the grid actor refuses one of another layout."""
        path = self._checkpoint_file(local_path, hdfs_path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.actor.load_checkpoint_state(state["actor"], self.optimizer)
        self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        self._sent_version = None


class RLKernelH3ModeCtx(BaseEngineCtx):
    """Train / eval context; leaving train mode drops the gradients, as upstream."""

    def __exit__(self, exc_type, exc_value, traceback):
        if self.mode == "train":
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)
