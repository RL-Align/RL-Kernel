# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native calls in a child process: a device-side assert would poison pytest's CUDA context."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path


def run_probe(script, *args):
    """Run ``script`` with ``args``; it launches the native call and synchronizes."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *map(str, args)],
        cwd=Path(__file__).resolve().parents[3],
        env={**os.environ, "CUDA_LAUNCH_BLOCKING": "1"},
        capture_output=True,
        text=True,
        timeout=300,
    )


def assert_probe_fails(script, *args, message="device-side assert triggered"):
    """The child must stop with ``message``: by default the kernels' own bounds assertion."""
    done = run_probe(script, *args)
    assert done.returncode != 0 and message in done.stderr, (args, done.stdout, done.stderr)
