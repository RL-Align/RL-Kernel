# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 Miles Megatron trainer adapter (RFC #924 item 39).

* :mod:`.bootstrap` -- ``sitecustomize`` put on ``PYTHONPATH``; installs import hooks only
  when ``RL_KERNEL_KIMI_K31_*`` asks for them;
* :mod:`.binding` -- the hooks: which Miles function each operator group replaces;
* :mod:`.strict_ops` -- RL-Kernel strict operators behind Miles' signatures;
* :mod:`.readback` -- per-process provenance (visits, requested vs actual, fallback_free).

The environment contract lives in :mod:`rl_engine.integrations.common.kimi_k31_strict_env`
(shared with the item-40 SGLang rollout binding). Importing this package imports nothing
heavy; the submodules import torch.
"""
