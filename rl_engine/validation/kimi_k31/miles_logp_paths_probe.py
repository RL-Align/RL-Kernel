# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 39: probe the Miles trainer logprob and KDA paths against the pinned source.

Run with the item-39 bootstrap on ``PYTHONPATH`` and ``RL_KERNEL_KIMI_K31_STRICT=1``. For each
module and function of ``binding.LOGP_PATHS`` it checks that:

* the function exists at the pinned Miles revision (a renamed seam would otherwise be missed);
* the import hook replaced it (bound paths: the strict wrapper; rejected paths: the
  fail-closed stand-in);
* every rejected path raises ``StrictBindingError`` once a Kimi-K3.1 model module is loaded
  (the negative control: nothing computes a trainer logprob outside the strict operator).

For each function of ``binding.KDA_PATHS`` (KDA recurrence, short conv, gated output norm) it
checks that the function exists and that the import hook replaced it.

Prints one JSON report and exits non-zero when a check fails.
"""

from __future__ import annotations

import importlib
import json
import sys
from typing import Any


def main() -> int:
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import binding, strict_ops

    importlib.import_module(binding.MILES_K31_MODEL)  # marks the process as a K3.1 trainer
    report: dict[str, dict[str, dict[str, object]]] = {}
    ok = binding.k31_active()
    for module_name, paths in binding.LOGP_PATHS.items():
        module = importlib.import_module(module_name)
        for attr, role in paths.items():
            entry: dict[str, object] = {"role": role}
            target: Any = getattr(module, attr, None)
            entry["exists"] = target is not None
            entry["hooked"] = target is not None and hasattr(target, binding._PATCHED)
            if role.startswith("rejected") and target is not None:
                call: Any = getattr(target, "apply") if isinstance(target, type) else target
                try:
                    call(None, None)
                except strict_ops.StrictBindingError:
                    entry["raises"] = True
                except Exception as exc:  # noqa: BLE001 - reported, then fails the probe
                    entry["raises"] = f"wrong exception: {type(exc).__name__}: {exc}"
                else:
                    entry["raises"] = False
                ok = ok and entry["raises"] is True
            ok = ok and bool(entry["exists"]) and bool(entry["hooked"])
            report.setdefault(module_name, {})[attr] = entry
    kda: dict[str, dict[str, dict[str, object]]] = {}
    for module_name, paths in binding.KDA_PATHS.items():
        module = importlib.import_module(module_name)
        for attr, role in paths.items():
            target = getattr(module, attr, None)
            hooked = target is not None and hasattr(target, binding._PATCHED)
            kda.setdefault(module_name, {})[attr] = {
                "role": role,
                "exists": target is not None,
                "hooked": hooked,
            }
            ok = ok and hooked
    out = {
        "kda_paths": kda,
        "k31_active": binding.k31_active(),
        "mode": binding.state().mode,
        "logp_backend": binding.state().backend("logp"),
        "paths": report,
        "ok": ok,
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
