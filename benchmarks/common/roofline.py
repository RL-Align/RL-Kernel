# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Roofline helpers for kernel benchmarks.

A kernel measurement is a :class:`RooflinePoint`:
- ``flops``: useful arithmetic work;
- ``bytes``: minimum compulsory HBM traffic, i.e. every input read once and every output
  written once;
- ``seconds``: measured latency.

:func:`plot_roofline` draws these points under:
- the device's memory roof;
- an optional *measured* copy-bandwidth roof;
- the compute roofs that apply.

:func:`roofline_rows` returns the same data as table rows for ``summary.md``.

Peak numbers are dense datasheet values. The measured copy roof (:func:`measured_copy_bandwidth`)
is what a plain device-to-device copy reaches on the machine at hand. It is the practical
ceiling for a memory-bound kernel.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class DeviceRoofs:
    name: str
    hbm_bytes_per_s: float
    compute_flops_per_s: dict[str, float] = field(default_factory=dict)


# NVIDIA H100 SXM5 80GB (HBM3) dense datasheet peaks.
H100_SXM = DeviceRoofs(
    name="H100 SXM 80GB HBM3",
    hbm_bytes_per_s=3.35e12,
    compute_flops_per_s={
        "FP32 (CUDA cores)": 66.9e12,
        "TF32 tensor": 494.7e12,
        "BF16 tensor": 989.4e12,
    },
)


# NVIDIA H20 96GB (HBM3) dense datasheet peaks.
H20 = DeviceRoofs(
    name="H20 96GB HBM3",
    hbm_bytes_per_s=4.0e12,
    compute_flops_per_s={
        "FP32 (CUDA cores)": 44e12,
        "TF32 tensor": 74e12,
        "BF16 tensor": 148e12,
    },
)


def device_roofs() -> DeviceRoofs:
    """Roofs of the current device (H100 SXM 80GB HBM3 or H20), else an error."""
    name = torch.cuda.get_device_name()
    if "H100" in name and "HBM3" in name:
        return H100_SXM
    if "H20" in name.replace("-", " ").split():
        return H20
    raise RuntimeError(f"no roofline table for {name!r}; add one to benchmarks/common/roofline.py")


def measured_copy_bandwidth(nbytes: int = 1 << 30, reps: int = 20) -> float:
    """Achieved HBM bandwidth (bytes/s, read + write) of a large device-to-device copy."""
    src = torch.empty(nbytes // 4, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(reps):
        dst.copy_(src)
    end.record()
    torch.cuda.synchronize()
    seconds = start.elapsed_time(end) / 1e3 / reps
    return 2 * src.numel() * 4 / seconds


@dataclass(frozen=True)
class RooflinePoint:
    label: str
    flops: float
    bytes: float
    seconds: float
    compute_roof: str = "FP32 (CUDA cores)"  # which compute roof bounds this kernel

    @property
    def intensity(self) -> float:
        return self.flops / self.bytes

    @property
    def flops_per_s(self) -> float:
        return self.flops / self.seconds

    @property
    def bytes_per_s(self) -> float:
        return self.bytes / self.seconds


def attainable(point: RooflinePoint, roofs: DeviceRoofs, bandwidth: float | None = None) -> float:
    """Attainable FLOP/s at the point's intensity: ``min(compute roof, intensity * bandwidth)``."""
    bw = roofs.hbm_bytes_per_s if bandwidth is None else bandwidth
    return min(roofs.compute_flops_per_s[point.compute_roof], point.intensity * bw)


def roofline_rows(
    points: list[RooflinePoint], roofs: DeviceRoofs, measured_bw: float | None = None
) -> list[dict]:
    """One dict per point.

    The fields are: intensity, achieved GFLOP/s and GB/s, the bound (memory/compute) at the
    datasheet roofs, and the fraction of the attainable roof. When ``measured_bw`` is given,
    each row also carries the fraction of the measured copy roof.
    """
    rows = []
    for p in points:
        peak = roofs.compute_flops_per_s[p.compute_roof]
        ridge = peak / roofs.hbm_bytes_per_s
        row = {
            "label": p.label,
            "flop_per_byte": p.intensity,
            "gflop_per_s": p.flops_per_s / 1e9,
            "gb_per_s": p.bytes_per_s / 1e9,
            "bound": "memory" if p.intensity < ridge else "compute",
            "pct_of_roof": 100.0 * p.flops_per_s / attainable(p, roofs),
        }
        if measured_bw is not None:
            row["pct_of_measured_roof"] = 100.0 * p.flops_per_s / attainable(p, roofs, measured_bw)
        rows.append(row)
    return rows


def roofline_markdown(rows: list[dict]) -> list[str]:
    """``summary.md`` table lines for :func:`roofline_rows` output."""
    measured = all("pct_of_measured_roof" in r for r in rows)
    head = "| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof |"
    sep = "|---|---|---|---|---|---|"
    if measured:
        head += " % of measured copy roof |"
        sep += "---|"
    lines = [head, sep]
    for r in rows:
        line = (
            f"| {r['label']} | {r['flop_per_byte']:.3g} | {r['gflop_per_s']:.1f} "
            f"| {r['gb_per_s']:.1f} | {r['bound']} | {r['pct_of_roof']:.1f}% |"
        )
        if measured:
            line += f" {r['pct_of_measured_roof']:.1f}% |"
        lines.append(line)
    return lines


def plot_roofline(
    points: list[RooflinePoint],
    path,
    *,
    roofs: DeviceRoofs,
    measured_bw: float | None = None,
    title: str = "",
    compute_roofs: tuple[str, ...] | None = None,
) -> None:
    """Log-log roofline.

    Each point is annotated with its percentage of the attainable roof. Every compute roof the
    points use is drawn; pass ``compute_roofs`` to choose them explicitly.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = compute_roofs or tuple(dict.fromkeys(p.compute_roof for p in points))
    lo = min(min(p.intensity for p in points) / 4, 1e-2)
    hi = max(max(p.intensity for p in points) * 4, 1e3)
    x = np.logspace(np.log10(lo), np.log10(hi), 256)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    styles = ["-", "--", ":", "-."]
    for i, name in enumerate(names):
        peak = roofs.compute_flops_per_s[name]
        ax.plot(
            x,
            np.minimum(peak, x * roofs.hbm_bytes_per_s),
            color="black",
            linestyle=styles[i % len(styles)],
            linewidth=1.2,
            label=f"roof: {name} {peak / 1e12:.0f} TFLOP/s, "
            f"HBM {roofs.hbm_bytes_per_s / 1e12:.2f} TB/s",
        )
    if measured_bw is not None:
        ax.plot(
            x,
            x * measured_bw,
            color="gray",
            linestyle="--",
            linewidth=1.0,
            label=f"roof: measured copy bandwidth {measured_bw / 1e12:.2f} TB/s",
        )
    # Points carry a number on the plot; the legend maps numbers to labels and % of roof.
    cmap = plt.get_cmap("tab10")
    markers = "osD^vP*Xh<>"
    for i, p in enumerate(points):
        pct = 100.0 * p.flops_per_s / attainable(p, roofs)
        ax.scatter(
            p.intensity,
            p.flops_per_s,
            color=cmap(i % 10),
            marker=markers[i % len(markers)],
            s=44,
            zorder=3,
            label=f"[{i + 1}] {p.label}: {pct:.1f}% of roof",
        )
        ax.annotate(
            str(i + 1),
            (p.intensity, p.flops_per_s),
            textcoords="offset points",
            xytext=(4, 3),
            fontsize=7,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte of compulsory HBM traffic)")
    ax.set_ylabel("achieved FLOP/s")
    ax.set_title(title or f"Roofline on {roofs.name}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


__all__ = [
    "H20",
    "H100_SXM",
    "DeviceRoofs",
    "RooflinePoint",
    "attainable",
    "device_roofs",
    "measured_copy_bandwidth",
    "plot_roofline",
    "roofline_markdown",
    "roofline_rows",
]
