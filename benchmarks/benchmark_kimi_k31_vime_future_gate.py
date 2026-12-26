# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 Vime future gate: evidence verification and CUDA provider-kernel evidence (item 45).

This item adds no CUDA kernel.  It does two things:

1. ``--verify-evidence SNAPSHOT_ROOT`` re-checks every evidence entry of the gate
   (``rl_engine/validation/k31_vime_future_gate.py``) against read-only snapshots of the audited
   repositories.  Nothing in a snapshot is imported or executed; files are read as text.  The
   snapshot layout is ``SNAPSHOT_ROOT/<owner>__<repo>/<sha>/<path>`` plus an optional
   ``.tree.txt`` path listing for repositories only audited by tree listing.
2. The default run measures the RL-Kernel CUDA kernels that Vime's existing providers bind to, at
   Kimi-K3.1 shapes (hidden 7168, vocab 163840): run-to-run bitwise, batch invariance, time vs
   the torch reference, and the H20 roofline.  Ops with no Vime provider are marked MISSING.

Run on the H20 from the repo root::

    CUDA_HOME=/usr/local/cuda-12.8 PYTHONPATH=. python \
        benchmarks/benchmark_kimi_k31_vime_future_gate.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import re
import socket
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from rl_engine.validation.k31_vime_future_gate import (
    EVIDENCE_ABSENT,
    EVIDENCE_PRESENT,
    GATE_BLOCKED,
    K31_VIME_PROVIDER_MATRIX,
    K31_VIME_REQUIREMENTS,
    PROVIDER_MISSING,
    PROVIDER_PRESENT,
    SEARCH_PATHS,
    VIME_COMPANION_BASE_SHA,
    VIME_COMPANION_TESTED_SHA,
    VIME_MAIN_SHA,
    VIME_MAIN_TREE_SHA,
    EvidenceRef,
    evaluate_vime_gate,
)

OUT_DIR = Path("docs/assets/validation/kimi-k31-vime-future-gate")
EVIDENCE_JSON = "evidence_verification.json"
HIDDEN = 7168
VOCAB = 163840
TOKENS_FULL = (1, 64, 1024, 4096)
TOKENS_QUICK = (1, 64, 512)
_BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".ico", ".so", ".bin", ".pt"}


# ----------------------------------------------------------------------------------------------
# Part 1: machine verification of the gate's evidence against read-only snapshots.
# ----------------------------------------------------------------------------------------------
def _snapshot_dir(root: Path, ev: EvidenceRef) -> Path:
    return root / ev.repo.replace("/", "__") / ev.sha


def _iter_text_files(base: Path, scope: str):
    targets = [base] if scope in ("", ".") else [base / part for part in scope.split()]
    for target in targets:
        files = [target] if target.is_file() else sorted(target.rglob("*"))
        for path in files:
            if path.is_file() and path.suffix.lower() not in _BINARY_SUFFIXES:
                yield path


def verify_evidence_entry(root: Path, ev: EvidenceRef) -> dict[str, Any]:
    """Return ``{"ok": bool, "detail": str}`` for one evidence entry."""
    base = _snapshot_dir(root, ev)
    if not base.is_dir():
        return {"ok": False, "detail": f"snapshot missing: {base}"}
    if ev.kind == EVIDENCE_PRESENT:
        path = base / ev.path
        if not path.is_file():
            return {"ok": False, "detail": f"file not in snapshot: {ev.path}"}
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ev.line < 1:
            return {"ok": False, "detail": "line must be positive"}
        if ev.line > len(lines):
            return {"ok": False, "detail": f"line {ev.line} beyond EOF ({len(lines)} lines)"}
        text = lines[ev.line - 1]
        if ev.excerpt not in text:
            return {"ok": False, "detail": f"line {ev.line} is {text.strip()!r}"}
        return {"ok": True, "detail": text.strip()}
    assert ev.kind == EVIDENCE_ABSENT
    compiled = [re.compile(p, re.IGNORECASE) for p in ev.patterns]
    hits: list[str] = []
    scanned = 0
    if ev.search == SEARCH_PATHS:
        listing = base / ".tree.txt"
        if not listing.is_file():
            return {"ok": False, "detail": "tree listing missing in snapshot"}
        for path_line in listing.read_text(encoding="utf-8").splitlines():
            scanned += 1
            hits += [f"{path_line} ~ {c.pattern}" for c in compiled if c.search(path_line)]
    else:
        for part in ev.scope.split():
            if not (base / part).exists():
                return {"ok": False, "detail": f"missing search scope: {part}"}
        for path in _iter_text_files(base, ev.scope):
            scanned += 1
            for number, text in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
            ):
                for pattern in compiled:
                    if pattern.search(text):
                        hits.append(
                            f"{path.relative_to(base).as_posix()}:{number} ~ {pattern.pattern}"
                        )
    if scanned == 0:
        return {"ok": False, "detail": "nothing scanned (empty scope)"}
    if hits:
        return {"ok": False, "detail": f"{len(hits)} hit(s): {hits[:3]}"}
    return {
        "ok": True,
        "detail": f"0 hits in {scanned} {'paths' if ev.search == SEARCH_PATHS else 'files'}",
    }


def verify_all_evidence(root: Path) -> dict[str, Any]:
    results = []
    for requirement in K31_VIME_REQUIREMENTS:
        for index, ev in enumerate(requirement.evidence):
            outcome = verify_evidence_entry(root, ev)
            results.append(
                {
                    "requirement": requirement.id,
                    "index": index,
                    "citation": ev.citation(),
                    **outcome,
                }
            )
    return {
        "snapshot_root_layout": "<owner>__<repo>/<sha>/<path>",
        "vime_main_sha": VIME_MAIN_SHA,
        "vime_main_tree_sha": VIME_MAIN_TREE_SHA,
        "vime_companion_base_sha": VIME_COMPANION_BASE_SHA,
        "vime_companion_tested_sha": VIME_COMPANION_TESTED_SHA,
        "total": len(results),
        "passed": sum(r["ok"] for r in results),
        "entries": results,
    }


# ----------------------------------------------------------------------------------------------
# Part 2: CUDA provider-kernel evidence at K3.1 shapes.
# ----------------------------------------------------------------------------------------------
def bench_ms(fn: Callable[[], Any], warmup: int = 3, rep: int = 10) -> float:
    import triton.testing

    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep, return_mode="median"))


def _bits_equal(a, b) -> bool:
    import torch

    return bool(torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)))


def single_rank_group():
    """World-size-1 NCCL group so the TP entry points run in one process (TP=1)."""
    import torch.distributed as dist

    if not dist.is_initialized():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    return dist.group.WORLD


def torch_logp_reference(logits, targets):
    """Torch reference: fp32 log_softmax over the full row, then gather."""
    import torch

    return torch.log_softmax(logits.float(), dim=-1).gather(1, targets[:, None])[:, 0]


def make_logp_request(logits, targets) -> SimpleNamespace:
    """Structural request for ``vime.providers.logp.provider`` (TP=1, CP=1, no top-p replay)."""
    vocab = int(logits.shape[1])
    return SimpleNamespace(
        logits=logits,
        target_ids=targets,
        tensor_parallel_group=None,
        context_parallel=SimpleNamespace(world_size=1, rank=0, layout="single"),
        with_entropy=False,
        with_entropy_grad=False,
        log_prob_keep_mask=None,
        metadata={
            "real_vocab_size": vocab,
            "padded_vocab_size": vocab,
            "tp_rank": 0,
            "tp_world_size": 1,
        },
    )


@dataclass
class ProviderPath:
    """One RL-Kernel CUDA path that a Vime provider binds to."""

    key: str
    label: str
    vime_entry: str
    kernel: str
    compute_roof: str
    inputs: str  # "logits" or "hidden"


PROVIDER_PATHS = (
    ProviderPath(
        "logp_provider",
        "Vime logp provider (WS2 tile reference, torch ops on GPU)",
        "providers/logp.py:provider",
        "pytorch-vocab-parallel-logp-ws2",
        "FP32 (CUDA cores)",
        "logits",
    ),
    ProviderPath(
        "local_logits_sm90",
        "strict local-logits logp (SM90 CUDA kernel, TP=1)",
        "providers/linear_logp_provider.py (reuse_local_logits route)",
        "sm90_deterministic_logp_from_local_logits_tp",
        "FP32 (CUDA cores)",
        "logits",
    ),
    ProviderPath(
        "fused_linear_logp_sm90",
        "strict fused linear_logp (SM90 CUDA kernel, hidden 7168)",
        "providers/linear_logp_provider.py (strict hidden route)",
        "sm90_deterministic_linear_logp",
        "BF16 tensor",
        "hidden",
    ),
)


def _provider_callables(path: ProviderPath, group, weight=None):
    """Return ``fn(x, targets) -> logp[T]`` where ``x`` is logits or hidden."""
    import torch

    if path.key == "logp_provider":
        from rl_engine.integrations.orchestrators.vime.providers.logp import provider

        def run(x, targets):
            return provider(make_logp_request(x, targets)).selected_logprobs[:, 0]

    elif path.key == "local_logits_sm90":
        from rl_engine.backends.cuda.logprob.linear_logp import (
            sm90_deterministic_logp_from_local_logits_tp,
        )

        def run(x, targets):
            vocab = int(x.shape[1])
            return sm90_deterministic_logp_from_local_logits_tp(
                x,
                targets,
                vocab_start_index=0,
                global_vocab_size=vocab,
                real_vocab_size=vocab,
                tp_group=group,
            )[0]

    else:
        from rl_engine.backends.cuda.logprob.linear_logp import sm90_deterministic_linear_logp

        def run(x, targets):
            return sm90_deterministic_linear_logp(x, weight, targets)[0]

    def guarded(x, targets):
        with torch.no_grad():
            return run(x, targets)

    return guarded


def measure_provider_path(
    path: ProviderPath, tokens: int, *, group, weight, seed: int = 0
) -> dict[str, Any]:
    """Measure one provider path at one token count; never raises (errors are recorded)."""
    import torch

    record: dict[str, Any] = {
        "path": path.key,
        "tokens": tokens,
        "hidden": HIDDEN,
        "vocab": VOCAB,
        "kernel": path.kernel,
    }
    try:
        gen = torch.Generator(device="cuda").manual_seed(seed + tokens)
        targets = torch.randint(0, VOCAB, (tokens,), device="cuda", generator=gen)
        fn = _provider_callables(path, group, weight)
        hidden_input = path.inputs == "hidden"
        if hidden_input:
            x = (torch.randn(tokens, HIDDEN, device="cuda", generator=gen) * 0.5).bfloat16()
        else:
            x = (torch.randn(tokens, VOCAB, device="cuda", generator=gen) * 3.0).bfloat16()

        def torch_ref():
            logits = x @ weight.t() if hidden_input else x
            return torch_logp_reference(logits, targets)

        out = fn(x, targets)
        torch.cuda.synchronize()
        ref = torch_ref()
        again = fn(x, targets)
        record["run_to_run_bitwise"] = _bits_equal(out, again)
        record["max_abs_vs_torch"] = float((out.float() - ref.float()).abs().max())

        rows = sorted({0, tokens // 2, tokens - 1})
        alone_diffs = [
            float((fn(x[r : r + 1], targets[r : r + 1]) - out[r : r + 1]).abs().max()) for r in rows
        ]
        alone_ok = all(
            _bits_equal(fn(x[r : r + 1], targets[r : r + 1]), out[r : r + 1]) for r in rows
        )
        record["row_alone_max_abs"] = max(alone_diffs)
        perm = torch.arange(tokens - 1, -1, -1, device="cuda")
        perm_out = fn(x[perm], targets[perm])
        record["row_alone_bitwise"] = bool(alone_ok)
        record["reversed_batch_bitwise"] = _bits_equal(perm_out[perm.argsort()], out)
        record["rows_checked_alone"] = rows

        record["ms_provider"] = bench_ms(lambda: fn(x, targets))
        record["ms_torch"] = bench_ms(torch_ref)
        record["speedup_vs_torch"] = record["ms_torch"] / record["ms_provider"]
        flops, nbytes = _roofline_work(path, tokens)
        record["flops"], record["bytes"] = flops, nbytes
        record["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - record, do not hide, any failure
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"[:400]
    torch.cuda.empty_cache()
    return record


def _roofline_work(path: ProviderPath, tokens: int) -> tuple[float, float]:
    """Useful FLOPs and compulsory HBM bytes of one provider call."""
    out_bytes = tokens * 4 * 2  # logp + lse, fp32
    if path.inputs == "hidden":
        flops = 2.0 * tokens * HIDDEN * VOCAB + 4.0 * tokens * VOCAB
        nbytes = 2.0 * VOCAB * HIDDEN + 2.0 * tokens * HIDDEN + out_bytes
    else:
        flops = 4.0 * tokens * VOCAB  # sub-max, exp, accumulate, select (per logit)
        nbytes = 2.0 * tokens * VOCAB + out_bytes
    return flops, float(nbytes)


def probe_attention_provider() -> dict[str, Any]:
    """Call the Vime attention provider on this CUDA device and record what happens."""
    import torch

    record: dict[str, Any] = {
        "path": "attention_provider",
        "kernel": "ROCm AITER strict runtime",
        "hip": torch.version.hip is not None,
    }
    try:
        from rl_engine.integrations.orchestrators.vime.providers.attention import attention_provider
        from tests.integrations.orchestrators.vime.test_vime_attention_provider import _request

        attention_provider(_request())
        record["status"] = "ran"
    except Exception as exc:  # noqa: BLE001
        record["status"] = "not_runnable_on_cuda"
        record["error"] = f"{type(exc).__name__}: {exc}"[:400]
    return record


def run_cuda_evidence(quick: bool) -> dict[str, Any]:
    import torch

    from benchmarks.common.roofline import device_roofs, measured_copy_bandwidth

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the provider-kernel evidence")
    group = single_rank_group()
    weight = (torch.randn(VOCAB, HIDDEN, device="cuda") * 0.02).bfloat16()
    rows = []
    for path in PROVIDER_PATHS:
        for tokens in TOKENS_QUICK if quick else TOKENS_FULL:
            rec = measure_provider_path(path, tokens, group=group, weight=weight)
            rows.append(rec)
            print(path.key, tokens, rec.get("status"), rec.get("error", ""), flush=True)
    roofs = device_roofs()
    return {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "roofs": {
            "name": roofs.name,
            "hbm_bytes_per_s": roofs.hbm_bytes_per_s,
            "compute_flops_per_s": roofs.compute_flops_per_s,
        },
        "measured_copy_bytes_per_s": measured_copy_bandwidth(),
        "rows": rows,
        "attention_provider": probe_attention_provider(),
    }


# ----------------------------------------------------------------------------------------------
# Part 3: charts, summary and results.json.
# ----------------------------------------------------------------------------------------------
_RED, _AMBER, _GREEN, _GREY = "#c0392b", "#e0a030", "#2e8b57", "#9aa0a6"


def _rlk_counts(requirement) -> tuple[int, int]:
    review = sum(
        p.side == "rl_kernel" and p.state in ("in_review", "in_progress", "draft")
        for p in requirement.required_prs
    )
    opened = sum(
        p.side == "rl_kernel" and p.state in ("open", "not_started")
        for p in requirement.required_prs
    )
    return review, opened


def plot_matrix(path: Path, evidence: dict | None, cuda: dict | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    verified: dict[str, tuple[int, int]] = {}
    if evidence:
        for entry in evidence["entries"]:
            ok, total = verified.get(entry["requirement"], (0, 0))
            verified[entry["requirement"]] = (ok + int(entry["ok"]), total + 1)

    cols = ["Vime support", "Vime-side PR", "RL-K items\nin review", "RL-K items\nopen",
            "evidence\nverified", "smoke gate"]  # fmt: skip
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(19, 8.2), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    n = len(K31_VIME_REQUIREMENTS)
    for r, req in enumerate(K31_VIME_REQUIREMENTS):
        review, opened = _rlk_counts(req)
        vime_prs = [p for p in req.required_prs if p.side == "vime"]
        ok, total = verified.get(req.id, (0, 0))
        cells = [
            (req.status.upper(), _RED if req.status == "missing" else _AMBER),
            ("none open" if vime_prs else "-", _RED if vime_prs else _GREY),
            (str(review), _GREEN if review else _GREY),
            (str(opened), _AMBER if opened else _GREY),
            (f"{ok}/{total}" if total else "n/a", _GREEN if total and ok == total else _GREY),
            (GATE_BLOCKED, _RED),
        ]
        for c, (text, color) in enumerate(cells):
            ax1.add_patch(Rectangle((c, n - r - 1), 0.96, 0.92, color=color, alpha=0.85))
            ax1.text(c + 0.48, n - r - 0.55, text, ha="center", va="center", fontsize=8,
                     color="white", weight="bold")  # fmt: skip
    ax1.set_xlim(0, len(cols))
    ax1.set_ylim(0, n)
    ax1.set_xticks([c + 0.48 for c in range(len(cols))])
    ax1.set_xticklabels(cols, fontsize=8)
    ax1.xaxis.tick_top()
    ax1.set_yticks([n - r - 0.55 for r in range(n)])
    ax1.set_yticklabels([f"{q.id} {q.area[:60]}" for q in K31_VIME_REQUIREMENTS], fontsize=8)
    ax1.tick_params(length=0)
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.set_title("Vime K3.1 requirements x status (gate: no baseline claim)", fontsize=10, pad=34)

    # Right panel: provider coverage + CUDA run result.
    by_path: dict[str, list[dict]] = {}
    for rec in (cuda or {}).get("rows", []):
        by_path.setdefault(rec["path"], []).append(rec)
    ops = K31_VIME_PROVIDER_MATRIX
    rcols = ["Vime provider", "CUDA run (H20)"]
    for r, row in enumerate(ops):
        present = row.vime_provider == PROVIDER_PRESENT
        if "selected logprob" in row.op:
            recs = [x for k in ("logp_provider", "local_logits_sm90", "fused_linear_logp_sm90")
                    for x in by_path.get(k, [])]  # fmt: skip
            good = [x for x in recs if x.get("status") == "ok"]
            bitwise = [x for x in good if x["run_to_run_bitwise"] and x["row_alone_bitwise"]]
            run_text = f"{len(bitwise)}/{len(recs)} bitwise" if recs else "not run"
            run_color = _GREEN if recs and len(bitwise) == len(recs) else _AMBER
        elif present:
            run_text, run_color = "ROCm only\nno CUDA path", _AMBER
        else:
            run_text, run_color = "-", _GREY
        for c, (text, color) in enumerate(
            [
                ("present" if present else PROVIDER_MISSING, _GREEN if present else _RED),
                (run_text, run_color),
            ]  # fmt: skip
        ):
            ax2.add_patch(Rectangle((c, len(ops) - r - 1), 0.96, 0.92, color=color, alpha=0.85))
            ax2.text(c + 0.48, len(ops) - r - 0.55, text, ha="center", va="center", fontsize=8,
                     color="white", weight="bold")  # fmt: skip
    ax2.set_xlim(0, len(rcols))
    ax2.set_ylim(0, len(ops))
    ax2.set_xticks([c + 0.48 for c in range(len(rcols))])
    ax2.set_xticklabels(rcols, fontsize=8)
    ax2.xaxis.tick_top()
    ax2.set_yticks([len(ops) - r - 0.55 for r in range(len(ops))])
    ax2.set_yticklabels([o.op[:70] for o in ops], fontsize=8)
    ax2.tick_params(length=0)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.set_title("K3.1 op -> Vime provider coverage", fontsize=10, pad=34)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_perf(path: Path, cuda: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    paths = [p for p in PROVIDER_PATHS if any(r["path"] == p.key for r in cuda["rows"])]
    fig, axes = plt.subplots(1, len(paths), figsize=(6.2 * len(paths), 5.2), squeeze=False)
    for ax, prov in zip(axes[0], paths, strict=True):
        rows = [r for r in cuda["rows"] if r["path"] == prov.key and r.get("status") == "ok"]
        xs = np.arange(len(rows))
        ax.bar(xs - 0.2, [r["ms_torch"] for r in rows], 0.4, label="torch reference", color=_GREY)
        ax.bar(xs + 0.2, [r["ms_provider"] for r in rows], 0.4, label=prov.kernel, color="#2f6db5")
        for x, r in zip(xs, rows, strict=True):
            ax.text(x + 0.2, r["ms_provider"], f"{r['speedup_vs_torch']:.2f}x", ha="center",
                    va="bottom", fontsize=8)  # fmt: skip
        ax.set_xticks(xs)
        ax.set_xticklabels([f"T={r['tokens']}" for r in rows])
        ax.set_yscale("log")
        ax.set_ylabel("median latency (ms)")
        ax.set_title(prov.label, fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(f"Vime-bound CUDA kernels at K3.1 shapes (vocab {VOCAB}) on {cuda['device']}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_and_rows_roofline(path: Path, cuda: dict) -> list[dict]:
    from benchmarks.common.roofline import DeviceRoofs, RooflinePoint, plot_roofline, roofline_rows

    roofs = DeviceRoofs(
        cuda["roofs"]["name"],
        cuda["roofs"]["hbm_bytes_per_s"],
        cuda["roofs"]["compute_flops_per_s"],
    )
    by_key = {p.key: p for p in PROVIDER_PATHS}
    points = []
    for rec in cuda["rows"]:
        if rec.get("status") != "ok" or rec["tokens"] < 64:
            continue
        points.append(
            RooflinePoint(
                f"{rec['path']} T={rec['tokens']}",
                rec["flops"],
                rec["bytes"],
                rec["ms_provider"] / 1e3,
                by_key[rec["path"]].compute_roof,
            )
        )
    if not points:
        return []
    bw = cuda["measured_copy_bytes_per_s"]
    plot_roofline(points, path, roofs=roofs, measured_bw=bw,
                  title="Vime-bound K3.1 provider kernels on the H20 roofline")  # fmt: skip
    return roofline_rows(points, roofs, bw)


def write_summary(path: Path, gate: dict, evidence: dict | None, cuda: dict | None,
                  roof_rows: list[dict]) -> None:  # fmt: skip
    from benchmarks.common.roofline import roofline_markdown

    lines = [
        "# Kimi-K3.1 Vime future gate (RFC #924 item 45)",
        "",
        "No new CUDA kernel is added by this item: it is a documentation and gate task.",
        "",
        f"- Gate status: **{gate['status']}**, baseline claim allowed: "
        f"**{gate['baseline_claim_allowed']}**",
        f"- Vime main HEAD `{VIME_MAIN_SHA}` (tree `{VIME_MAIN_TREE_SHA}`); companion base "
        f"`{VIME_COMPANION_BASE_SHA}`; companion tested commit `{VIME_COMPANION_TESTED_SHA}` "
        "(not fetchable from GitHub)",
        f"- Unmet requirements: {', '.join(gate['unmet_requirement_ids'])}",
        f"- Framework gate (item 02) consistent: {gate['framework_gate_consistent']}",
    ]
    if evidence:
        lines.append(f"- Evidence entries verified against snapshots: "
                     f"{evidence['passed']}/{evidence['total']}")  # fmt: skip
    lines += ["", "## Requirements", "", "| id | area | status | Vime-side PR | RL-Kernel items |",
              "|---|---|---|---|---|"]  # fmt: skip
    for req in K31_VIME_REQUIREMENTS:
        items = ", ".join(
            f"{p.rfc_item:02d}" + (f" (#{p.pr_number})" if p.pr_number else " (open)")
            for p in req.required_prs
            if p.side == "rl_kernel" and p.rfc_item
        )
        vime_pr = "none open" if any(p.side == "vime" for p in req.required_prs) else "-"
        lines.append(f"| {req.id} | {req.area} | {req.status} | {vime_pr} | {items} |")
    if cuda:
        title = f"## CUDA provider-kernel evidence ({cuda['device']}, torch {cuda['torch']})"
        lines += [
            "",
            title,
            "",
            "| path | T | ms provider | ms torch | speedup | run-to-run | row alone | "
            "reversed batch | row-alone max abs | max abs vs torch |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in cuda["rows"]:
            if r.get("status") != "ok":
                lines.append(f"| {r['path']} | {r['tokens']} | ERROR: {r.get('error', '')} |||||||")
                continue
            lines.append(
                f"| {r['path']} | {r['tokens']} | {r['ms_provider']:.3f} | {r['ms_torch']:.3f} "
                f"| {r['speedup_vs_torch']:.2f}x | {r['run_to_run_bitwise']} "
                f"| {r['row_alone_bitwise']} | {r['reversed_batch_bitwise']} "
                f"| {r['row_alone_max_abs']:.3g} "
                f"| {r['max_abs_vs_torch']:.3g} |"
            )
        att = cuda["attention_provider"]
        lines += ["", f"Attention provider on CUDA: **{att['status']}** ({att.get('error', '')})"]
        if roof_rows:
            lines += ["", "## H20 roofline", ""] + roofline_markdown(roof_rows)
    lines += [
        "",
        "## Provider coverage",
        "",
        "| K3.1 op | RFC items | Vime provider |",
        "|---|---|---|",
    ]
    for row in K31_VIME_PROVIDER_MATRIX:
        lines.append(f"| {row.op} | {'; '.join(row.rlk_prs())} | {row.vime_provider} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify-evidence", metavar="SNAPSHOT_ROOT", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.verify_evidence is not None:
        report = verify_all_evidence(args.verify_evidence)
        (args.out / EVIDENCE_JSON).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        failed = [e for e in report["entries"] if not e["ok"]]
        print(f"evidence verified {report['passed']}/{report['total']}")
        for entry in failed:
            print("FAILED", entry["requirement"], entry["citation"], entry["detail"])
        raise SystemExit(1 if failed else 0)

    evidence_path = args.out / EVIDENCE_JSON
    evidence = json.loads(evidence_path.read_text("utf-8")) if evidence_path.is_file() else None
    cuda = run_cuda_evidence(args.quick)
    gate = evaluate_vime_gate()
    assert gate["status"] == GATE_BLOCKED and not gate["baseline_claim_allowed"]
    plot_matrix(args.out / "vime-gate-matrix.png", evidence, cuda)
    plot_perf(args.out / "vime-gate-perf.png", cuda)
    roof_rows = plot_and_rows_roofline(args.out / "vime-gate-roofline.png", cuda)
    (args.out / "results.json").write_text(
        json.dumps(
            {
                "gate": gate,
                "requirements": [r.to_dict() for r in K31_VIME_REQUIREMENTS],
                "provider_matrix": [r.to_dict() for r in K31_VIME_PROVIDER_MATRIX],
                "evidence_verification": evidence,
                "cuda": cuda,
                "roofline": roof_rows,
                "scope": "single H20; no multi-GPU/NCCL (TP=1 world-size-1 group); ROCm not run",
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    write_summary(args.out / "summary.md", gate, evidence, cuda, roof_rows)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
