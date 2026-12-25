# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash rollout in vLLM with unmerged LoRA (RFC #1408 row 25, native part).

vLLM's own kernels run the model; this package adds the opt-in subclasses, the adapter
checks and the rollout log-prob records. ``lora_targets``, ``rollout_logprobs`` and
``prefix_cache`` import without vLLM.
"""
