# SPDX-License-Identifier: Apache-2.0
"""INK-56: TorchTitan model packages that Miles loads by ``--titan-model-name``.

Miles resolves ``--titan-model-name <name>`` against
``_MODEL_PACKAGE_ROOTS``; ``titan_bootstrap/sitecustomize.py`` prepends this
package to that tuple when ``RL_KERNEL_INKLING2_STRICT=1`` (see
``rl_engine.integrations.common.inkling2_strict_env``).
"""
