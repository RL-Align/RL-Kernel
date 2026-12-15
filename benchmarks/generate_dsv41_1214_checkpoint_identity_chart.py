# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Generate multi-revision checkpoint identity & provenance chart for #1125 Task 01.

Writes ``docs/assets/validation/dsv41-1214-checkpoint-identity/``:
``checkpoint-identity-matrix.png``, ``results.json``, and ``summary.md``.

    PYTHONPATH=. python benchmarks/generate_dsv41_1214_checkpoint_identity_chart.py \
        --meta-dir /path/to/1214_meta
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rl_engine.models.deepseek_v41.config import RELEASE_CONFIG  # noqa: E402
from rl_engine.models.deepseek_v41.revisions import (  # noqa: E402
    REVISIONS,
    check_config_bytes,
    revision_provenance_table,
    verify_checkpoint_identity,
)

STATUS_COLORS = {
    "IDENTICAL": "#059669",
    "UPDATED": "#2563EB",
    "RELOCATED": "#D97706",
    "NEW_CONTRACT": "#7C3AED",
}


def run_fail_closed_probes(meta_dir: str | None) -> list[dict]:
    """Run real fail-closed verification probes and return structured pass/reject records."""
    probes: list[dict] = []
    raw_cfg = RELEASE_CONFIG.read_bytes()

    # 1. Bundled release_config.json verified across all 3 revisions
    for tag in ("0909", "1017", "1214"):
        check_config_bytes(raw_cfg, revision=tag)
        probes.append({"probe": f"release_config_sha256_{tag}", "expect": "pass", "ok": True})

    # 2. Tampered config rejection
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "config.json").write_bytes(raw_cfg.replace(b"5120", b"5121"))
        rejected = False
        try:
            verify_checkpoint_identity(p, "1214", require_tokenizer=False, require_index=False)
        except ValueError:
            rejected = True
        probes.append({"probe": "tampered_config_rejected", "expect": "reject", "ok": rejected})

        # 3. Missing tokenizer rejection
        (p / "config.json").write_bytes(raw_cfg)
        rejected = False
        try:
            verify_checkpoint_identity(p, "1214", require_tokenizer=True, require_index=False)
        except ValueError:
            rejected = True
        probes.append({"probe": "missing_tokenizer_rejected", "expect": "reject", "ok": rejected})

    # 4. Real 1214 metadata directory verification (if provided)
    real_meta_report = None
    if meta_dir and Path(meta_dir).is_dir():
        real_meta_report = verify_checkpoint_identity(
            meta_dir,
            "1214",
            require_tokenizer=True,
            require_index=True,
            verify_shards=False,
            verify_extra_files=True,
        )
        probes.append({"probe": "real_1214_metadata_verified", "expect": "pass", "ok": True})
        rejected = False
        try:
            verify_checkpoint_identity(meta_dir, "1017", require_tokenizer=True, require_index=True)
        except ValueError:
            rejected = True
        probes.append(
            {"probe": "cross_revision_1214_as_1017_rejected", "expect": "reject", "ok": rejected}
        )

    return probes, real_meta_report


def render_chart(rows: list[dict], out_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 5.2), dpi=160, gridspec_kw={"width_ratios": [1.85, 1.0]}
    )

    axes = [
        ("config.json\n(3,311 B)", "config"),
        ("tokenizer.json\n(6.37 MB)", "tokenizer"),
        ("Tensor Keys\n(96,085)", "tensors"),
        ("index.json\n(7.47 MB)", "index"),
        ("ViT Blocks\n(256 tensors)", "vision"),
        ("Engram Shards\n(47 & 48)", "engram"),
        ("Prompt\nContract", "prompt"),
    ]
    rev_labels = [f"{r['tag']}\n({r['hf_revision'][:8]})\n{r['release_date']}" for r in rows]

    cell_map = {
        "0909": [
            ("IDENTICAL", "8be45ce0"),
            ("IDENTICAL", "c90dfa01"),
            ("IDENTICAL", "96,085"),
            ("IDENTICAL", "74b0686a"),
            ("IDENTICAL", "shard 00001"),
            ("UPDATED", "824d / 9763"),
            ("IDENTICAL", "encode()"),
        ],
        "1017": [
            ("IDENTICAL", "8be45ce0"),
            ("IDENTICAL", "c90dfa01"),
            ("IDENTICAL", "96,085"),
            ("IDENTICAL", "74b0686a"),
            ("IDENTICAL", "shard 00001"),
            ("UPDATED", "76a0 / 9dc5"),
            ("IDENTICAL", "encode()"),
        ],
        "1214": [
            ("IDENTICAL", "8be45ce0"),
            ("IDENTICAL", "c90dfa01"),
            ("IDENTICAL", "96,085"),
            ("RELOCATED", "defec104"),
            ("RELOCATED", "00003..34"),
            ("UPDATED", "d2f2 / 56f2"),
            ("NEW_CONTRACT", "_Prompt"),
        ],
    }

    ax1.set_xlim(-0.5, len(axes) - 0.5)
    ax1.set_ylim(-0.5, len(rows) - 0.5)
    ax1.invert_yaxis()

    for r_idx, r in enumerate(rows):
        cells = cell_map[r["tag"]]
        for c_idx, (tier, label) in enumerate(cells):
            rect = plt.Rectangle(
                (c_idx - 0.45, r_idx - 0.36),
                0.90,
                0.72,
                facecolor=STATUS_COLORS[tier],
                edgecolor="#111827",
                linewidth=0.9,
            )
            ax1.add_patch(rect)
            ax1.text(
                c_idx,
                r_idx,
                f"{tier.replace('_', ' ')}\n{label}",
                ha="center",
                va="center",
                color="white",
                fontsize=7.6,
                fontweight="bold",
            )

    ax1.set_xticks(np.arange(len(axes)))
    ax1.set_xticklabels([a[0] for a in axes], fontsize=8.5, fontweight="bold")
    ax1.set_yticks(np.arange(len(rows)))
    ax1.set_yticklabels(rev_labels, fontsize=8.8, fontweight="bold")
    ax1.set_title("DeepSeek-V4.1-Flash Multi-Revision Provenance Matrix (0909 / 1017 / 1214)")
    for sp in ("top", "right", "bottom", "left"):
        ax1.spines[sp].set_visible(False)

    # Right panel: model-00001 shard size drop showing 822 MB ViT relocation out of shard 1
    shard1_mb = [r["model_00001_bytes"] / 1e6 for r in rows]
    bar_colors = ["#64748B", "#64748B", "#D97706"]
    y = np.arange(len(rows))
    ax2.barh(y, shard1_mb, height=0.48, color=bar_colors, edgecolor="#111827", linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"rev {r['tag']}" for r in rows], fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1520)
    ax2.set_xlabel("model-00001-of-00048.safetensors size (MB)")
    ax2.set_title("Shard-1 Footprint (ViT Relocation Delta)")
    for idx, (r, mb) in enumerate(zip(rows, shard1_mb, strict=True)):
        note = "256 ViT in shard 1" if r["tag"] != "1214" else "-822.5 MB -> 00003..34"
        ax2.text(
            mb + 18,
            idx,
            f"{mb:.1f} MB\n({note})",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#111827",
        )
    ax2.grid(axis="x", alpha=0.3)

    spec1214 = REVISIONS["1214"]
    fig.suptitle(
        f"DSv4.1-Flash-1214 Checkpoint Identity Gate (#1125 Task 01) — "
        f"HF {spec1214.hf_revision[:10]} / ModelScope {spec1214.modelscope_revision}",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meta-dir", default=os.environ.get("DSV41_1214_META"))
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "docs/assets/validation/dsv41-1214-checkpoint-identity"
        ),
    )
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = revision_provenance_table()
    probes, real_meta = run_fail_closed_probes(args.meta_dir)
    assert all(p["ok"] for p in probes), f"probe failed: {probes}"

    render_chart(rows, out_dir / "checkpoint-identity-matrix.png")

    results = {
        "task": "01_checkpoint_identity_1214",
        "revisions": rows,
        "probes": probes,
        "real_1214_metadata_verified": real_meta is not None,
        "real_1214_verified_files": (
            real_meta["verified_files"] if real_meta is not None else None
        ),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# DeepSeek-V4.1-Flash-1214 Checkpoint Identity Gate (#1125 Task 01)",
        "",
        "## Multi-Revision Provenance Registry (`0909` / `1017` / `1214`)",
        "",
        "| rev | release | HF SHA | `config.json` SHA-256 | `index.json` SHA-256 "
        "| `model-00001` | Engram L1 / L14 SHA-256 | vision blocks | prompt |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['tag']}` | {r['release_date']} | `{r['hf_revision'][:12]}` "
            f"| `{r['config_sha256'][:12]}` | `{r['index_sha256'][:12]}` "
            f"| {r['model_00001_bytes'] / 1e6:.1f} MB "
            f"| `{r['engram_l1_sha256'][:10]}` / `{r['engram_l14_sha256'][:10]}` "
            f"| `{r['vision_blocks_layout']}` | `{r['prompt_contract']}` |"
        )
    lines += [
        "",
        "## Fail-Closed Verification Probes",
        "",
        "| probe | expected | result |",
        "|---|---|---|",
    ]
    for p in probes:
        lines.append(f"| `{p['probe']}` | {p['expect']} | {'PASS' if p['ok'] else 'FAIL'} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved Task 01 assets under {os.fspath(out_dir)}")


if __name__ == "__main__":
    main()
