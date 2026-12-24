# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MiniMax H3 plug-in for verl-omni: one RL-Kernel DiT on both sides of a FlowGRPO LoRA run.

verl-omni's source is unchanged. Config selects everything (``scripts/h3_verl_omni/run.sh`` has the
overrides):

* ``engine.h3_engine`` registers the ``rl_kernel_h3`` actor engine;
* ``rollout.pipeline`` registers the rollout pipeline that also returns the per-step ``digests``;
* ``rollout.worker_extension`` binds RL-Kernel's H3 DiT inside vLLM-Omni's diffusion workers and
  takes the actor's LoRA shards from verl-omni's colocated weight sync;
* ``hydra_config`` holds the config groups; ``+rl_kernel=h3_t2va_lora`` selects all of the above.
"""
