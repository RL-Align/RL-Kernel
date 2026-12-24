# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""SGLang external model package for strict Muse Glimmer (plan 6.2, W4).

``SGLANG_EXTERNAL_MODEL_PACKAGE=rl_engine.integrations.engines.rollout.sglang.models`` plus
``RL_KERNEL_MUSE_SGLANG_MODE=strict|passthrough``. Ported from [I] ae646522b
``inkling2_strict/__init__.py``, with the plan's fail-closed fix: SGLang only logs import
errors of the package's submodules ([SM] ``models/registry.py:125-131``) but imports the
package itself outside its ``try`` (:118), so everything that can fail runs HERE, eagerly:
the environment check, the SGLang pin check and the import of ``.muse_glimmer``.
"""

from rl_engine.integrations.engines.rollout.sglang import api_check as _api_check
from rl_engine.integrations.engines.rollout.sglang import env as _env

_env.check_env()
_env.selected_mode()
_api_check.verify()

from . import muse_glimmer  # noqa: E402,F401  (eager: an error here kills startup)
