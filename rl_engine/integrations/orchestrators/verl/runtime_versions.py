# SPDX-License-Identifier: Apache-2.0
"""Immutable source checks for the audited ROCm Plugin interfaces."""

import ctypes
import importlib.metadata as metadata
import importlib.util
import json
import os
import platform
import subprocess
from pathlib import Path

PINS = {
    "verl": ("verl", "cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e"),
    "vllm": ("vllm", "c07d58dc82d75f7d1a947b3264b460384ec3e18d"),
    "megatron-core": ("megatron.core", "97b50bdd936022ef58031c35db6d10581c181be0"),
}
# The reviewed packages of each architecture. gfx950 also pins Triton (4cff872c drops the fill value
# of masked async loads) and HIP (rocm-systems#10005).
RUNTIMES = {
    "gfx942": {"torch": "2.13.0+rocm10.0.0", "transformers": "5.13.1", "amd-aiter": "0.1.29"},
    "gfx950": {
        "torch": "2.12.0+rocm7.14.0a20260608",
        "transformers": "5.18.0",
        "amd-aiter": "0.1.29",
        "triton": "3.8.0+git669b31ac.rocm10.0.0",
        "rocm-sdk-core": "7.14.1",
    },
}


def profile_architecture(profile):
    # The two-node files say VERIFY_GFX942_OR_GFX950, but only gfx942 is accepted for them.
    return "gfx950" if profile["hardware"]["architecture"] == "gfx950" else "gfx942"


def source_revision(distribution, module):
    dist = metadata.distribution(distribution)
    direct = dist.read_text("direct_url.json")
    if direct:
        revision = json.loads(direct).get("vcs_info", {}).get("commit_id")
        if revision:
            return revision
    spec = importlib.util.find_spec(module)
    if spec is not None and spec.origin:
        directory = Path(spec.origin).parent
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True
        )
        if result.returncode == 0:
            dirty = subprocess.run(["git", "-C", str(directory), "diff", "--quiet", "HEAD"])
            if dirty.returncode:
                raise ValueError(f"{distribution} has uncommitted source changes")
            return result.stdout.strip()
    raise ValueError(f"cannot attest {distribution} source; install the pinned git revision")


def reviewed_commit(value):
    """Return ``value`` if it is a full lowercase 40-character commit id."""
    if len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("RL_KERNEL_COMMIT must identify the reviewed 40-character Plugin commit")
    return value


def reviewed_packages(packages, pins):
    """Check the versions of ``packages`` and the source revisions of ``pins``, and return them."""
    versions = {}
    for distribution, (module, expected) in pins.items():
        revision = source_revision(distribution, module)
        if revision != expected:
            raise ValueError(f"{distribution}: actual source {revision} != pinned {expected}")
        versions[distribution] = dict(commit=revision, version=metadata.version(distribution))
    for distribution, expected in packages.items():
        actual = metadata.version(distribution)
        if actual != expected:
            raise ValueError(f"{distribution} {actual} != pinned {expected}")
        versions[distribution] = actual
    return versions


def runtime_identity(profile):
    import torch

    packages = dict(RUNTIMES[profile_architecture(profile)])
    build = packages.pop("torch")
    if torch.__version__ != build or not torch.version.hip:
        raise ValueError(f"{profile['name']} requires the pinned ROCm torch {build} build")
    pins = dict(PINS)
    pins["RL-Kernel"] = ("rl_engine", reviewed_commit(os.environ.get("RL_KERNEL_COMMIT", "")))
    versions = reviewed_packages(packages, pins)
    hip = ctypes.CDLL("libamdhip64.so")
    for name in ("hipRuntimeGetVersion", "hipDriverGetVersion"):
        function = getattr(hip, name)
        function.argtypes, function.restype = [ctypes.POINTER(ctypes.c_int)], ctypes.c_int
        value = ctypes.c_int()
        if function(ctypes.byref(value)):
            raise RuntimeError(f"{name} failed")
        versions[name] = value.value
    versions["RCCL"] = list(torch.cuda.nccl.version())
    versions["hip_build"] = torch.version.hip
    versions["megatron-bridge"] = metadata.version("megatron-bridge")
    versions["triton"] = metadata.version("triton")
    versions["transformer-engine"] = metadata.version("transformer-engine")
    versions["torch"] = str(torch.__version__)
    versions["kernel"] = platform.release()
    driver_version = Path("/sys/module/amdgpu/version")
    versions["amdgpu_module"] = (
        driver_version.read_text().strip() if driver_version.exists() else "unavailable"
    )
    return versions
