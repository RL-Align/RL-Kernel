# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Regenerate ``base_schedule_rng_upstream_fixture.json`` from NVIDIA's pinned sampler.

The upstream module is executed as-is on CPU; ``randn`` and ``shift_sigma`` are wrapped only to
record their results, and guidance is switched off through upstream's own config. ``linspace``
and ``randn`` bits depend on the CPU's SIMD dispatch, so each run records one profile; run from
the repository root once per profile (``ATEN_CPU_CAPABILITY=default``, ``avx2``, ``avx512``):
``python -m tests.reference.sana_video25.make_upstream_fixture <sampler.py>``
"""

import hashlib
import json
import pathlib
import platform
import sys
import types

import torch

from rl_engine.moe.contract import tensor_sha256 as sha

COMMIT = "21146e6d9b154bb9e5821d8c8f4f22afec7746d6"  # NVlabs/Sana
BLOB_SHA = "d8b981ac57a916b1eecc02da24763198e025b018"  # diffusion/scheduler/sana_video25_sampler.py
FIXTURE = pathlib.Path(__file__).with_name("base_schedule_rng_upstream_fixture.json")
CASES = [(42, (1, 2, 2, 2, 3), (1, 4, 3)), (7, (2, 2, 1, 2, 2), (2, 3, 2))]  # seed, video, audio


def stub(video, audio, sigma_v, sigma_a, step=None):
    """Text-agnostic denoiser shared with the tests; power-of-two coefficients only."""
    v = 0.5 * video - 0.25 * video.flip(-1) + 0.125 * sigma_v.view(-1, 1, 1, 1, 1)
    return v, 0.5 * audio.roll(1, dims=1) - 0.375 * audio + 0.25 * sigma_a.view(-1, 1, 1)


def cpu_profile():
    """The SIMD dispatch level; newer PyTorch reports x86 without AVX as ``DEFAULT``."""
    name = torch.backends.cpu.get_cpu_capability()
    if platform.machine() not in ("x86_64", "AMD64"):
        return f"{platform.machine()} {name}"  # no x86 baseline applies
    return "NO AVX" if name == "DEFAULT" else name


def bits(tensor):
    return [f"{v & 0xFFFFFFFF:08x}" for v in tensor.cpu().contiguous().view(torch.int32).tolist()]


class _Recorder:
    """Stands in for ``torch`` inside the upstream module and keeps a digest of every ``randn``."""

    def __init__(self):
        self.draws = []

    def __getattr__(self, name):
        return getattr(torch, name)

    def randn(self, *args, **kwargs):
        draw = torch.randn(*args, **kwargs)
        self.draws.append(sha(draw))  # hashed now, so later in-place use cannot change the record
        return draw


def run_case(source, seed, video_shape, audio_shape):
    up = types.ModuleType("upstream_sana_video25_sampler")
    exec(compile(source, "<upstream>", "exec"), up.__dict__)  # upstream's own code
    video, audio = up.initial_noise(video_shape, audio_shape, seed, torch.device("cpu"))
    up.torch, tables, shift_sigma = _Recorder(), [], up.shift_sigma
    up.shift_sigma = lambda sigma, shift: tables.append(shift_sigma(sigma, shift)) or tables[-1]
    calls, seen = [], []

    def model(v, a, sigma_v, sigma_a, *_):
        calls.append([sha(v), sha(a)])
        seen.append(len(up.torch.draws))
        return stub(v, a, sigma_v, sigma_a)

    text, mask = torch.zeros(audio_shape[0], 1, 1), torch.ones(audio_shape[0], 1, dtype=torch.bool)
    cfg = up.AVSamplerConfig(video_cfg_high_noise=1.0, video_cfg=1.0, audio_cfg=1.0)  # no guidance
    final = up.sample_av(model, video, audio, text, mask, text, mask, 24, cfg, seed)
    # Draws made after call i and before call i + 1 belong to update i, video first.
    steps = [sum(n <= k for n in seen) - 1 for k in range(len(up.torch.draws))]
    streams = [("video", "audio")[steps[:k].count(i)] for k, i in enumerate(steps)]
    draws = [list(row) for row in zip(steps, streams, up.torch.draws, strict=True)]
    case = {"seed": seed, "video_shape": list(video_shape), "audio_shape": list(audio_shape)}
    case |= {"calls": calls, "draws": draws, "final": [sha(final[0]), sha(final[1])]}
    return tables, case


def main():
    source = pathlib.Path(sys.argv[1]).read_bytes()
    blob = hashlib.sha1(b"blob %d\x00" % len(source) + source).hexdigest()
    if blob != BLOB_SHA:
        raise SystemExit(f"upstream blob sha {blob} != pinned {BLOB_SHA}; refusing to regenerate")
    runs = [run_case(source, *case) for case in CASES]
    (video, audio), cases = runs[0][0], [case for _, case in runs]
    profile = {"video_sigmas": bits(video), "audio_sigmas": bits(audio), "cases": cases}
    upstream = {"commit": COMMIT, "blob_sha1": BLOB_SHA, "torch": torch.__version__}
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8")) if FIXTURE.exists() else {}
    if fixture.get("upstream") != upstream:
        fixture = {"upstream": upstream, "profiles": {}}
    profiles, name = fixture["profiles"], cpu_profile()
    # A profile identical to a recorded one is stored as that profile's name.
    profiles[name] = next((k for k, v in profiles.items() if v == profile and k != name), profile)
    rows = [f'  "{k}": {json.dumps(v)}' for k, v in sorted(profiles.items())]
    text = f'{{\n "upstream": {json.dumps(upstream)},\n "profiles": {{\n' + ",\n".join(rows)
    FIXTURE.write_text(text + "\n }\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
