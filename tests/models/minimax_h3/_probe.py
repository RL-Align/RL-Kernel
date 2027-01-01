# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Python in a child process: for a device-side assert, which would poison pytest's CUDA context,
and for process-wide state (threads, hash seed, denormals, missing modules)."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path


def run_probe(script, *args, **env):
    """Run ``script`` with ``args`` from the repository root, with ``env`` added."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *map(str, args)],
        cwd=Path(__file__).resolve().parents[3],
        env={**os.environ, "CUDA_LAUNCH_BLOCKING": "1", **env},
        capture_output=True,
        text=True,
        timeout=300,
    )


def probe_json(script, *args, **env):
    """The JSON that a successful ``script`` prints as its last line."""
    done = run_probe(script, *args, **env)
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def assert_probe_fails(script, *args, message="device-side assert triggered"):
    """The child must stop with ``message``: by default the kernels' own bounds assertion."""
    done = run_probe(script, *args)
    assert done.returncode != 0 and message in done.stderr, (args, done.stdout, done.stderr)
