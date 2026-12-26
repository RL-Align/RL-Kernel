# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 55: per-node HBM and host-memory sampler for a Miles Kimi-K3.1 run.

Run one per node next to the job (``srun --ntasks-per-node=1 ... &``) with the same arguments in
both arms. Every ``--interval`` seconds it appends one JSON line to
``<out>/mem-<host>.jsonl``::

    {"schema": "kimi-k31.mem-sample.v1", "host": ..., "t": <time.time()>,
     "gpu_used_bytes": [per visible GPU, NVML order], "host_used_bytes": ...,
     "cgroup_bytes": ... | null}

* GPU: ``nvmlDeviceGetMemoryInfo(handle).used`` (device-wide, every process on the GPU:
  trainer and colocated SGLang engines alike). With pynvml missing it falls back to
  ``nvidia-smi --query-gpu=memory.used`` (MiB resolution).
* ``--per-process`` adds ``"gpu_processes"``: per GPU a list of ``[pid, used bytes]`` from
  ``nvmlDeviceGetComputeRunningProcesses`` (NVML only), and one ``kind: "process"`` line with the
  process title when it is first seen or changes. ``perf_steps`` splits the HBM peak by role with
  it. NVML counts memory per process without the driver's own reservation, so the sum is below
  ``gpu_used_bytes``.
* Host: ``MemTotal - MemAvailable`` from ``/proc/meminfo`` (node-wide; the number the report
  uses) and, when present, the ``memory.current`` (cgroup v2) / ``memory.usage_in_bytes`` (v1) of
  the cgroup ``/proc/self/cgroup`` names, as a raw diagnostic only: inside the Pyxis container that
  is the node's root memory cgroup, and its v1 usage is mostly page cache.

The sampler records the method it used in the first line (``kind: "header"``).
:mod:`tools.validation.kimi_k31_perf_steps` takes the per-step maximum of these samples.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

SCHEMA = "kimi-k31.mem-sample.v1"


def host_used_bytes(meminfo: str = "/proc/meminfo") -> int:
    values: dict[str, int] = {}
    with open(meminfo) as stream:
        for line in stream:
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts:
                values[key] = int(parts[0]) * 1024
    return values["MemTotal"] - values["MemAvailable"]


def cgroup_path() -> Path | None:
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        _, controllers, rel = line.split(":", 2)
        if controllers == "":  # cgroup v2
            candidate = Path("/sys/fs/cgroup") / rel.lstrip("/") / "memory.current"
            if candidate.is_file():
                return candidate
        elif "memory" in controllers.split(","):
            candidate = Path("/sys/fs/cgroup/memory") / rel.lstrip("/") / "memory.usage_in_bytes"
            if candidate.is_file():
                return candidate
    return None


class GpuReader:
    def __init__(self) -> None:
        self.method = "nvml"
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handles = [
                pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())
            ]
        except Exception:
            self.method = "nvidia-smi"
            self._nvml = None
            self._handles = []

    def used(self) -> list[int]:
        if self._nvml is not None:
            return [int(self._nvml.nvmlDeviceGetMemoryInfo(h).used) for h in self._handles]
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return [int(float(x)) * 2**20 for x in out.split()]

    def processes(self) -> list[list[list[int]]]:
        """Per GPU ``[[pid, used bytes], ...]`` of its compute processes."""
        if self._nvml is None:
            raise RuntimeError("per-process GPU memory needs pynvml")
        out = []
        for handle in self._handles:
            rows = []
            for proc in self._nvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if proc.usedGpuMemory is None:
                    raise RuntimeError("NVML does not report memory per process here")
                rows.append([int(proc.pid), int(proc.usedGpuMemory)])
            out.append(rows)
        return out


def process_title(pid: int, proc: str = "/proc") -> str | None:
    """First word of the process title without its directory (``sglang::scheduler_TP0`` ...)."""
    try:
        raw = (Path(proc) / str(pid) / "cmdline").read_bytes()
    except OSError:
        return None
    words = raw.replace(b"\0", b" ").decode(errors="replace").split()
    return words[0].rsplit("/", 1)[-1][:64] if words else None


def sample_once(gpu: GpuReader, cgroup: Path | None) -> dict[str, Any]:
    cg = None
    if cgroup is not None:
        try:
            cg = int(cgroup.read_text().strip())
        except (OSError, ValueError):
            cg = None
    return {
        "t": time.time(),
        "gpu_used_bytes": gpu.used(),
        "host_used_bytes": host_used_bytes(),
        "cgroup_bytes": cg,
    }


def run(out_dir: Path, interval: float, duration: float | None, per_process: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    path = out_dir / f"mem-{host}.jsonl"
    gpu = GpuReader()
    cgroup = cgroup_path()
    stop = {"flag": False}

    def _stop(*_: Any) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    end = None if duration is None else time.time() + duration
    with path.open("a") as stream:
        header = {
            "schema": SCHEMA,
            "kind": "header",
            "host": host,
            "gpu_method": gpu.method,
            "host_method": "/proc/meminfo MemTotal-MemAvailable",
            "cgroup_file": None if cgroup is None else cgroup.name,
            "interval_s": interval,
            "per_process": per_process,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        stream.write(json.dumps(header, sort_keys=True) + "\n")
        titles: dict[int, str | None] = {}
        while not stop["flag"] and (end is None or time.time() < end):
            record = {"schema": SCHEMA, "kind": "sample", "host": host, **sample_once(gpu, cgroup)}
            if per_process:
                try:
                    record["gpu_processes"] = gpu.processes()
                except Exception as error:  # keep the per-GPU samples of a long run
                    per_process = False
                    line = {"schema": SCHEMA, "kind": "note", "host": host}
                    text = f"per-process memory stopped: {error}"
                    stream.write(json.dumps({**line, "note": text}) + "\n")
                for pid in {p for rows in record.get("gpu_processes", ()) for p, _ in rows}:
                    # Ray and SGLang set their title after start: keep the latest one
                    title = process_title(pid)
                    if title is not None and titles.get(pid) != title:
                        titles[pid] = title
                        line = {"schema": SCHEMA, "kind": "process", "host": host}
                        stream.write(json.dumps({**line, "pid": pid, "title": title}) + "\n")
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            time.sleep(interval)
    return path


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--interval", type=float, default=0.1)
    p.add_argument(
        "--duration", type=float, help="stop after this many seconds (default: until SIGTERM)"
    )
    p.add_argument("--per-process", action="store_true", help="also record GPU memory per process")
    args = p.parse_args()
    run(args.out, args.interval, args.duration, args.per_process)


if __name__ == "__main__":
    main()
