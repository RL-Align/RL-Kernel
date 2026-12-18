# SPDX-License-Identifier: Apache-2.0
"""Per-request seeds and the merged generated-batch files of the Plugin regression."""

import json
import os
from pathlib import Path


def request_seed(index, session_id, n):
    """Dataset row index * rollout.n + session id: the sample's global index and, when seeding, its seed.

    Unique per sample and independent of the engine."""
    return int(index) * int(n) + int(session_id)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.pending")
    temporary.write_text(json.dumps(value))
    temporary.replace(path)


def assemble_generated_batches(run_directory, engines):
    """Merge the per-sample files into v<k>-generate/generated-batch.json, the M4 harness layout.

    Step ``s`` (verl global step, from 1) generates with the weights of version ``s - 1``: the policy is
    synchronised to the rollout before each step's generation and updated after it.
    """
    root = Path(run_directory)
    written = []
    for directory in sorted((root / "generated-samples").glob("step*")):
        step = int(directory.name.removeprefix("step"))
        samples = sorted(
            (json.loads(p.read_text()) for p in directory.glob("sample-*.json")), key=lambda s: s["global_sample_index"]
        )
        target = root / f"v{step - 1}-generate" / "generated-batch.json"
        write_json(
            target,
            dict(
                weight_version=step - 1,
                engines=engines,
                sample_indices=[s["global_sample_index"] for s in samples],
                generation_source="verl AgentLoopWorkerTQ (RecordingAgentLoopWorker)",
                samples=samples,
                response_tokens=sum(len(s["response_ids"]) for s in samples),
            ),
        )
        written.append(target)
    return written
