# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Regenerate ``latent_flow_objective_upstream_fixture.json`` from NVIDIA's pinned training script.

The statements of its training step from the text dropout to the loss are executed as-is on CPU,
except the random draws and ``zero_grad``. Sealed values replace the draws, the outputs of the
encoders and the predictions of the model. Needs PyYAML. Run from the repository root:
``python -m tests.reference.sana_video25.make_objective_fixture <Sana checkout>``
"""

import ast
import hashlib
import json
import math
import pathlib
import sys
import types

import torch

from rl_engine.moe.contract import tensor_sha256
from tests.reference.sana_video25.make_upstream_fixture import BLOB_SHA, COMMIT

BLOBS = {
    "train_video_scripts/train_sana_video25.py": "78c13e730bc864a76ec46d8a1dbcd7513baf6f40",
    "diffusion/scheduler/sana_video25_sampler.py": BLOB_SHA,
    "configs/sana_video25/SanaVideo25_768p.yaml": "24b281b386cad8fa6b9c71fbc916512d2ed81836",
}
FIXTURE = pathlib.Path(__file__).with_name("latent_flow_objective_upstream_fixture.json")
CASES = [([0.3], [False]), ([0.6, 0.9], [True, False])]  # clock and text dropout per sample


def describe(tensors):
    return [f"{t.dtype} {list(t.shape)} {tensor_sha256(t)}" for t in tensors]


def sealed_case(k):
    """Latents and noise are multiples of 1/4096, some inexact in both bfloat16 and float16.
    Each prediction is its target plus multiples of 1/128, so the float32 losses are exact in any
    summation order, on any CPU.
    """

    def ramp(scale, step, *shape):
        values = torch.arange(math.prod(shape)) * step % (2 * scale - 1) - scale + 1
        return values.reshape(shape) / scale

    clock, drop = (torch.tensor(values) for values in CASES[k])
    batch = len(clock)
    video, noise_v = ramp(4096, 1211, batch, 2, 2, 2, 4), ramp(4096, 3401, batch, 2, 2, 2, 4)
    audio, noise_a = ramp(4096, 2307, batch, 4, 4), ramp(4096, 4503, batch, 4, 4)
    latents = {"video": video, "audio": audio, "noise_v": noise_v, "noise_a": noise_a}
    conditions = {
        "clock": clock,
        "drop": drop,
        "text": ramp(8, 7, batch, 3, 4).bfloat16(),
        "text_mask": torch.tensor([[True, True, False], [True, True, True]][:batch]),
        "null_text": ramp(8, 4, 1, 3, 4).bfloat16(),
        "null_mask": torch.tensor([[True, False, False]]),
    }
    pred_v = noise_v - video + ramp(128, 37, batch, 2, 2, 2, 4)
    pred_a = noise_a - audio + ramp(128, 91, batch, 4, 4)
    return latents, conditions, [pred_v.requires_grad_(), pred_a.requires_grad_()]


def run_step(step, total, upstream, k):
    (latents, conditions, predictions), denoiser_inputs = sealed_case(k), []
    scope = latents | conditions | {"u": conditions["clock"]}
    scope["model"] = lambda *args: denoiser_inputs.extend(args[:6]) or predictions
    exec(step, upstream, scope)
    losses = [scope["loss_v"], scope["loss_a"], eval(total, upstream, scope)]
    losses[2].backward()
    return {
        "denoiser_inputs": describe(denoiser_inputs),
        "losses": describe(losses),
        "gradients": describe(p.grad for p in predictions),
    }


def main():
    import yaml

    sources = [(pathlib.Path(sys.argv[1]) / path).read_bytes() for path in BLOBS]
    for source, (path, want) in zip(sources, BLOBS.items(), strict=True):
        blob = hashlib.sha1(b"blob %d\x00" % len(source) + source).hexdigest()
        if blob != want:
            raise SystemExit(f"{path}: blob sha {blob} != pinned {want}; refusing to regenerate")
    train = types.SimpleNamespace(**yaml.safe_load(sources[2])["train"])
    upstream = {"F": torch.nn.functional, "config": types.SimpleNamespace(train=train), "fps": 24.0}
    exec(sources[1], upstream)  # imports torch and defines shift_sigma
    loop = next(node for node in ast.walk(ast.parse(sources[0])) if isinstance(node, ast.For))
    # Not run: the encoders (0), the random draws (1, 4, 6) and zero_grad (11).
    statements = [loop.body[i] for i in (2, 3, 5, 7, 8, 9, 10)]
    step = compile(ast.Module(statements, []), "<upstream>", "exec")
    # The sum that statement 12 calls backward() on.
    total = compile(ast.Expression(loop.body[12].value.func.value), "<upstream>", "eval")
    cases = [run_step(step, total, upstream, k) for k in range(len(CASES))]
    fixture = {"upstream": {"commit": COMMIT, "blobs": BLOBS}, "cases": cases}
    FIXTURE.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
