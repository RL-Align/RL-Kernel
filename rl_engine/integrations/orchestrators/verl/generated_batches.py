# SPDX-License-Identifier: Apache-2.0
"""Per-request seeds and the merged generated-batch files of the Plugin regression."""

import hashlib
import json
import os
from pathlib import Path


def sample_key(index, session_id):
    """Names one sample: the prompt's dataset ``index`` field (a UUID string for DAPO) and its replicate number."""  # noqa: E501
    return f"{index}-{int(session_id)}"


def request_seed(index, session_id):
    """Per-request seed: the first 62 bits of sha256 of the sample key.

    It depends only on the prompt's dataset index and the replicate number, so it is the same in every
    rollout layout. Dataset ``index`` is not an integer (DAPO: UUID string), so it is hashed, not multiplied.
    """  # noqa: E501
    return (
        int.from_bytes(hashlib.sha256(sample_key(index, session_id).encode()).digest()[:8], "big")
        >> 2
    )


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.pending")
    temporary.write_text(json.dumps(value))
    temporary.replace(path)


def assemble_generated_batches(run_directory, engines):
    """Merge the per-sample files into v<k>-generate/generated-batch.json.

    Step ``s`` (verl global step, from 1) generates with the weights of version ``s - 1``: the policy is
    synchronised to the rollout before each step's generation and updated after it.
    """  # noqa: E501
    root = Path(run_directory)
    written = []
    for directory in sorted((root / "generated-samples").glob("step*")):
        step = int(directory.name.removeprefix("step"))
        samples = sorted(
            (json.loads(p.read_text()) for p in directory.glob("sample-*.json")),
            key=lambda s: (s["step"], s["sample_index"], s["rollout_n"]),
        )
        target = root / f"v{step - 1}-generate" / "generated-batch.json"
        write_json(
            target,
            dict(
                weight_version=step - 1,
                engines=engines,
                sample_keys=[s["sample_key"] for s in samples],
                generation_source="verl AgentLoopWorkerTQ (RecordingAgentLoopWorker)",
                samples=samples,
                response_tokens=sum(len(s["response_ids"]) for s in samples),
            ),
        )
        written.append(target)
    return written
