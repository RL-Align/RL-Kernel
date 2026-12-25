# SPDX-License-Identifier: Apache-2.0
"""Miles orchestrator integration (Muse-Glimmer strict LoRA GRPO, plan W8/W9).

``env`` (environment contract), ``pins`` (hooked Miles files), ``bootstrap/sitecustomize.py``
(PYTHONPATH entry that applies ``hooks`` H1-H6 when ``RL_KERNEL_MUSE_STRICT=1``), ``gate``
(in-loop exact logprob gate, a Miles custom-TIS function) and ``muse_glimmer.{recipe,launch}``.
Importing this package patches nothing.
"""
