# SPDX-License-Identifier: Apache-2.0
"""Phase marks and a per-node HBM sampler, so every memory sample carries the phase it was taken in."""

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# "Every few seconds" (requirement from the run owner); this is the chosen period.
SAMPLE_SECONDS = 5.0


def _root():
    return Path(os.environ["RLK_PLUGIN_OUTPUT"])


def mark_phase(node_ip, source, name):
    """Record the phase ``source`` (one process) is in. One file per source, replaced atomically."""
    directory = _root() / "phase-marks" / node_ip
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{source}.json"
    temporary = path.with_suffix(f".{os.getpid()}.pending")
    temporary.write_text(json.dumps(dict(phase=name, t_epoch=time.time())))
    temporary.replace(path)


def read_phase_marks(node_ip):
    marks = {}
    for path in sorted((_root() / "phase-marks" / node_ip).glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue  # being replaced; the next sample reads it
        marks[path.stem] = record["phase"]
    return marks


def sample_once(handles, node_ip):
    import amdsmi

    return dict(
        t_utc=datetime.now(timezone.utc).isoformat(),
        t_epoch=time.time(),
        node_ip=node_ip,
        phases=read_phase_marks(node_ip),
        gpus=[
            dict(
                pci_bus_id=amdsmi.amdsmi_get_gpu_device_bdf(handle).lower(),
                vram_used_raw=amdsmi.amdsmi_get_gpu_vram_usage(handle)["vram_used"],
            )
            for handle in handles
        ],
    )


def start_sampler(node_ip, period=SAMPLE_SECONDS):
    """Append one line per period for every GPU of this node to hbm-<node_ip>.jsonl (daemon thread)."""
    path = _root() / f"hbm-{node_ip}.jsonl"
    stop = threading.Event()

    def run():
        import amdsmi

        with path.open("a", buffering=1) as stream:
            try:
                amdsmi.amdsmi_init()
                handles = amdsmi.amdsmi_get_processor_handles()
                while not stop.is_set():
                    stream.write(json.dumps(sample_once(handles, node_ip)) + "\n")
                    stop.wait(period)
            except Exception as error:  # an unreadable GPU is evidence too: keep it in the file
                stream.write(json.dumps(dict(t_epoch=time.time(), error=repr(error))) + "\n")

    thread = threading.Thread(target=run, name="rlk-hbm-sampler", daemon=True)
    thread.start()
    return stop
