# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Regenerate ``latent_flow_objective_upstream_fixture.json`` from NVIDIA's pinned training script.

The statements from the text dropout to ``backward()`` are executed as-is on CPU. Sealed latents
and text take the place of the encoders before them, the random calls return the sealed draws and
the model returns the sealed predictions. Needs PyYAML. Run from the repository root:
``python -m tests.reference.sana_video25.make_objective_fixture <Sana checkout>``
"""

import ast
import contextlib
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


def describe(tensor):
    return f"{tensor.dtype} {list(tensor.shape)} {tensor_sha256(tensor)}"


def sealed_case(k):
    """Inputs under upstream's names, and the two predictions.

    Latents and noise are multiples of 1/4096, which bfloat16 and float16 cannot hold. Each
    prediction is its target plus multiples of 1/128, so the float32 losses are exact in any
    summation order, on any CPU.
    """

    def fill(scale, step, *shape):
        values = torch.arange(math.prod(shape)) * step % (2 * scale - 1) - scale + 1
        return values.reshape(shape) / scale

    clock, drop = (torch.tensor(values) for values in CASES[k])
    b = len(clock)
    video, noise_v = fill(4096, 1211, b, 2, 2, 2, 4), fill(4096, 3401, b, 2, 2, 2, 4)
    audio, noise_a = fill(4096, 2307, b, 4, 4), fill(4096, 4503, b, 4, 4)
    inputs = {
        "video": video,
        "audio": audio,
        "noise_v": noise_v,
        "noise_a": noise_a,
        "clock": clock,
        "drop": drop,
        "text": fill(8, 7, b, 3, 4).bfloat16(),
        "text_mask": torch.tensor([[True, True, False], [True, True, True]][:b]),
        "null_text": fill(8, 4, 1, 3, 4).bfloat16(),
        "null_mask": torch.tensor([[True, False, False]]),
    }
    pred_v = noise_v - video + fill(128, 37, b, 2, 2, 2, 4)
    pred_a = noise_a - audio + fill(128, 91, b, 4, 4)
    return inputs, [pred_v.requires_grad_(), pred_a.requires_grad_()]


def run_step(statements, shift_sigma, train, k):
    (inputs, preds), calls = sealed_case(k), []
    noise = iter([inputs["noise_v"], inputs["noise_a"]])
    sealed_torch = types.SimpleNamespace(
        rand=lambda *_, **__: 1 - inputs["drop"].float(),  # 0 is below the dropout rate, 1 is not
        randn=lambda *_, **__: None,
        sigmoid=lambda _: inputs["clock"],
        randn_like=lambda _: next(noise),
        where=torch.where,
        autocast=lambda *_, **__: contextlib.nullcontext(),
        bfloat16=torch.bfloat16,
    )
    scope = {
        **inputs,
        "torch": sealed_torch,
        "F": torch.nn.functional,
        "shift_sigma": shift_sigma,
        "config": types.SimpleNamespace(train=types.SimpleNamespace(**train)),
        "model": lambda *args: calls.append(args) or preds,
        "optimizer": types.SimpleNamespace(zero_grad=lambda **_: None),
        "device": "cpu",
        "fps": 24.0,
    }
    exec(compile(ast.Module(statements, []), "<upstream>", "exec"), scope)
    total = ast.Expression(statements[-1].value.func.value)  # the sum upstream calls backward() on
    losses = [scope["loss_v"], scope["loss_a"], eval(compile(total, "<upstream>", "eval"), scope)]
    return {
        "denoiser_inputs": [describe(t) for t in calls[0][:6]],
        "losses": [describe(loss) for loss in losses],
        "gradients": [describe(p.grad) for p in preds],
    }


def main():
    import yaml

    sources = [(pathlib.Path(sys.argv[1]) / path).read_bytes() for path in BLOBS]
    for source, (path, want) in zip(sources, BLOBS.items(), strict=True):
        blob = hashlib.sha1(b"blob %d\x00" % len(source) + source).hexdigest()
        if blob != want:
            raise SystemExit(f"{path}: blob sha {blob} != pinned {want}; refusing to regenerate")
    sampler = types.ModuleType("upstream_sana_video25_sampler")
    exec(compile(sources[1], "<upstream>", "exec"), sampler.__dict__)
    loop = next(node for node in ast.walk(ast.parse(sources[0])) if isinstance(node, ast.For))
    statements = loop.body[1:13]  # body[0] runs the encoders, body[12] is backward()
    train = yaml.safe_load(sources[2])["train"]
    cases = [run_step(statements, sampler.shift_sigma, train, k) for k in range(len(CASES))]
    fixture = {"upstream": {"commit": COMMIT, "blobs": BLOBS}, "cases": cases}
    FIXTURE.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
