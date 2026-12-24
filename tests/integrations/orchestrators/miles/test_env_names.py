# SPDX-License-Identifier: Apache-2.0
"""Every RL_KERNEL_MUSE_* name the integration reads is one the Miles launcher knows (``env.KNOWN``):
the per-process ``check_known`` would otherwise refuse a real switch, or a typo'd one would be ignored
(review lens drift 2: RL_KERNEL_MUSE_BACKEND / SGLANG_VERIFY_WEIGHTS / SGLANG_LORA were missing)."""

import importlib
import re
from pathlib import Path

from rl_engine.integrations.orchestrators.miles import env as menv

ROOT = Path(__file__).resolve().parents[4]
MODULES = (
    "rl_engine.integrations.engines.rollout.sglang.env",
    "rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.model",
    "rl_engine.integrations.common.muse_strict",
    "rl_engine.models.muse_glimmer.lora",
    "rl_engine.integrations.orchestrators.miles.env",
)
LITERAL = re.compile(r"[\"'](RL_KERNEL_MUSE_[A-Z0-9_]*[A-Z0-9])[\"']")


def _names_read() -> set[str]:
    names = set()
    for mod in MODULES:
        m = importlib.import_module(mod)
        names |= {v for k, v in vars(m).items()
                  if isinstance(v, str) and v.startswith("RL_KERNEL_MUSE_") and not v.endswith("_") and k.isupper()}
    for sub in ("rl_engine/integrations", "rl_engine/models/muse_glimmer"):
        for path in (ROOT / sub).rglob("*.py"):
            names |= set(LITERAL.findall(path.read_text()))
    return names


def test_every_name_read_is_known():
    missing = sorted(_names_read() - set(menv.KNOWN))
    assert not missing, f"names read but not in orchestrators/miles/env.KNOWN: {missing}"


def test_known_has_no_dead_names():
    dead = sorted(set(menv.KNOWN) - _names_read())
    assert not dead, f"env.KNOWN names nothing reads: {dead}"
