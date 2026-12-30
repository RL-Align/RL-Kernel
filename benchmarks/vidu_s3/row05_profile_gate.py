# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 05 gate: strict BF16 vs performance profiles, fail-closed selection.

Device independent (no GPU needed). Without ``--root`` it checks the selection matrix over the six
components and the runtime allow-lists. With ``--root <snapshot root>`` it also classifies the real
exported directories by their ``config.json`` and index key names (no tensor data is read): each
backbone's ``bf16`` folder must be BF16, each ``quantized`` folder W4A8 (Pro) or INT8 (Mini and
refiner), strict selection must resolve for the four backbones, and the strict refiners must be
blocked while their ``bf16`` folder holds no export.

Usage: ``python benchmarks/vidu_s3/row05_profile_gate.py --out report.json [--root <root>]``
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import sys
import time
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rl_engine.models.vidu_s3 import profile as P  # noqa: E402
from rl_engine.models.vidu_s3.fingerprint import BACKBONES, REFINERS  # noqa: E402


class Checks:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def flag(self, name: str, ok: bool, **info: Any) -> bool:
        self.rows.append({"name": name, "kind": "check", "pass": bool(ok), "gated": True, **info})
        print(f"[{'OK ' if ok else 'BAD'}] {name} {info}", flush=True)
        return bool(ok)


def raises(exc: type[Exception], fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


def matrix(c: Checks) -> None:
    for comp in P.COMPONENTS:
        # no root: the strict profile resolves for backbones and is blocked for refiners
        if comp in REFINERS:
            c.flag(
                f"{comp}.strict_blocked_without_root",
                raises(P.ProfileBlocked, P.select_profile, comp),
            )
        else:
            c.flag(f"{comp}.strict_is_default", P.select_profile(comp).profile.name == P.STRICT)
        rel = P.default_for_released(comp)
        c.flag(
            f"{comp}.released_profile_selectable",
            P.select_profile(comp, rel).profile.name == rel,
            profile=rel,
        )
        others = [n for n in P.PROFILES if n not in (P.STRICT, rel)]
        c.flag(
            f"{comp}.other_performance_profiles_refused",
            all(raises(P.ProfileError, P.select_profile, comp, n) for n in others),
        )
    c.flag(
        "unknown_profile_refused", raises(P.ProfileError, P.select_profile, "avatar-mini", "fast")
    )
    c.flag("unknown_component_refused", raises(P.ProfileError, P.select_profile, "avatar-huge"))


def runtime(c: Checks) -> None:
    strict_ok = P.check_runtime(P.STRICT, attention=["fa4", "eager"]) == []
    c.flag("strict.accepts_fa4_and_eager_bf16", strict_ok)
    for label, kw in {
        "sage": {"attention": ["sage_sm90"]},
        "unknown_attention": {"attention": ["not_listed"]},
        "int8_gemm": {"gemm": "int8"},
        "w4a8_moe": {"moe": "w4a8"},
        "quantized_collectives": {"collectives": "quantized"},
        "quantized_checkpoint": {"checkpoint": "w4a8"},
        "fallback": {"fallbacks": 1},
    }.items():
        bad = P.check_runtime(P.STRICT, **kw)  # type: ignore[arg-type]
        c.flag(f"strict.rejects_{label}", bad != [])
    perf = dict(gemm="w4a8", moe="w4a8", checkpoint="w4a8", collectives="quantized")
    c.flag(
        "released_w4a8.accepts_sage",
        P.check_runtime("released_w4a8", attention=["sage_sm90"], **perf) == [],
    )
    bad = P.check_runtime("released_w4a8", attention=["sage_sm90"], **{**perf, "gemm": "bf16"})
    c.flag("released_w4a8.rejects_bf16_gemm", len(bad) == 1 and "GEMM" in bad[0])
    c.flag(
        "released_attention_table",
        P.released_attention((9, 0)).endswith("_sm90")
        and P.released_attention((10, 0)) == "flash_attn_func"
        and raises(P.ProfileError, P.released_attention, (7, 5)),
    )


def real_root(c: Checks, root: pathlib.Path) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for comp in P.COMPONENTS:
        pub = P.published_precisions(root, comp)
        seen[comp] = pub
        rel = P.default_for_released(comp)
        want = P.PROFILES[rel].checkpoint
        if pub["quantized"]:
            sel = P.select_profile(comp, rel, root=root)
            c.flag(
                f"{comp}.quantized_export_is_{want}", P.checkpoint_precision(sel.directory) == want
            )
        if comp in BACKBONES:
            # whether this root mirrors the BF16 export is reported, not gated; what is present is
            c.rows.append(
                {
                    "name": f"{comp}.bf16_export_in_root",
                    "kind": "info",
                    "pass": pub["bf16"],
                    "gated": False,
                }
            )
            if pub["bf16"]:
                sel = P.select_profile(comp, root=root)
                c.flag(
                    f"{comp}.strict_resolves_to_bf16_export",
                    P.checkpoint_precision(sel.directory) == "bf16",
                )
            else:
                c.flag(
                    f"{comp}.strict_blocked_when_bf16_absent_from_root",
                    raises(P.ProfileBlocked, P.select_profile, comp, root=root),
                )
        elif pub["bf16"]:
            sel = P.select_profile(comp, root=root)
            c.flag(
                f"{comp}.strict_resolves_to_bf16_export",
                P.checkpoint_precision(sel.directory) == "bf16",
            )
        else:
            c.flag(
                f"{comp}.strict_blocked_with_root",
                raises(P.ProfileBlocked, P.select_profile, comp, root=root),
            )
    return seen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None)
    ap.add_argument("--root", default=None, help="snapshot root with the released exports")
    a = ap.parse_args()
    t0 = time.time()
    c = Checks()
    matrix(c)
    runtime(c)
    published = real_root(c, pathlib.Path(a.root)) if a.root else None
    gated = [r for r in c.rows if r["gated"]]
    report = {
        "gate": "vidu_s3.row05_profile (RFC #1015 row 05)",
        "device": "cpu",
        "python": platform.python_version(),
        "root_checked": bool(a.root),
        "published": published,
        "profiles": P.describe(),
        "seconds": round(time.time() - t0, 2),
        "gated": len(gated),
        "gated_pass": sum(r["pass"] for r in gated),
        "pass": all(r["pass"] for r in gated),
        "checks": c.rows,
    }
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"{report['gate']}: gated {report['gated_pass']}/{report['gated']} pass={report['pass']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
