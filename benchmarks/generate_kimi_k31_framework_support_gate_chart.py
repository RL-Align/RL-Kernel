# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Generate visual support matrix & readiness chart for RFC #924 item 02."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rl_engine.validation.k31_framework_support_gate import (  # noqa: E402
    CAPABILITY_AXES,
    K31_FRAMEWORK_RECORDS,
    validate_framework_support_gate,
)

TIER_COLORS = {
    "main": "#059669",
    "pr": "#2563EB",
    "custom_image": "#7C3AED",
    "draft_pr": "#D97706",
    "unsupported": "#DC2626",
}


def main() -> None:
    report = validate_framework_support_gate()
    out_dir = Path(__file__).resolve().parents[1] / (
        "docs/assets/validation/kimi-k31-framework-support-gate"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 4.8), dpi=160, gridspec_kw={"width_ratios": [1.85, 1.0]}
    )

    frameworks = [f"{r.framework}\n({r.role})" for r in K31_FRAMEWORK_RECORDS]
    axes_labels = [a.replace("_", "\n") for a in CAPABILITY_AXES]

    # Left: Color-coded capability tier matrix
    ax1.set_xlim(-0.5, len(CAPABILITY_AXES) - 0.5)
    ax1.set_ylim(-0.5, len(K31_FRAMEWORK_RECORDS) - 0.5)
    ax1.invert_yaxis()

    for r_idx, rec in enumerate(K31_FRAMEWORK_RECORDS):
        for c_idx, axis in enumerate(CAPABILITY_AXES):
            tier = rec.capabilities[axis]
            rect = plt.Rectangle(
                (c_idx - 0.45, r_idx - 0.38),
                0.90,
                0.76,
                facecolor=TIER_COLORS[tier],
                edgecolor="#111827",
                linewidth=0.9,
            )
            ax1.add_patch(rect)
            ax1.text(
                c_idx,
                r_idx,
                tier.upper().replace("_", "\n"),
                ha="center",
                va="center",
                color="white",
                fontsize=8.3,
                fontweight="bold",
            )

    ax1.set_xticks(np.arange(len(CAPABILITY_AXES)))
    ax1.set_xticklabels(axes_labels, fontsize=9.2, fontweight="bold")
    ax1.set_yticks(np.arange(len(K31_FRAMEWORK_RECORDS)))
    ax1.set_yticklabels(frameworks, fontsize=9.0, fontweight="bold")
    ax1.set_title("Kimi-K3.1 Capability Matrix by Source Tier (main vs PR vs draft vs image)")
    for sp in ("top", "right", "bottom", "left"):
        ax1.spines[sp].set_visible(False)

    # Right: Composite readiness score & pinned selection
    scores = [r.readiness_score * 100.0 for r in K31_FRAMEWORK_RECORDS]
    role_colors = {
        "primary_cuda": "#2563EB",
        "secondary_rocm_comparator": "#D97706",
        "future_gate": "#94A3B8",
    }
    bar_cols = [role_colors[r.role] for r in K31_FRAMEWORK_RECORDS]
    y = np.arange(len(K31_FRAMEWORK_RECORDS))
    ax2.barh(y, scores, height=0.52, color=bar_cols, edgecolor="#111827", linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels(
        [r.framework.upper() for r in K31_FRAMEWORK_RECORDS], fontsize=9.5, fontweight="bold"
    )
    ax2.invert_yaxis()
    ax2.set_xlim(0, 142)
    ax2.set_xlabel("Weighted capability readiness (%)")
    ax2.set_title("Primary Revision Selection")
    for idx, (rec, sc) in enumerate(zip(K31_FRAMEWORK_RECORDS, scores, strict=True)):
        sha_tag = rec.pinned_head_sha[:10] if rec.pinned_head_sha else "N/A"
        ax2.text(
            sc + 2.0,
            idx,
            f"{sc:.1f}% ({sha_tag})",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
        )
    ax2.grid(axis="x", alpha=0.3)

    prs = ", ".join(f"#{number}" for number in report["primary_cuda_prs"])
    fig.suptitle(
        f"Kimi-K3.1 ({report['snapshot_date']}) Primary CUDA: {report['primary_cuda_framework']} "
        f"PRs {prs}, SHA {report['primary_cuda_sha'][:10]}",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fwgate-matrix.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart under {os.fspath(out_dir)}")


if __name__ == "__main__":
    main()
