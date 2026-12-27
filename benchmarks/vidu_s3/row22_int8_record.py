# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 22: record the INT8 GEMM calls of the released engine.

Runs the released offline CLI (four GPUs) with its INT8 Mini backbone and INT8 refiner and writes,
to a private folder given by ``--out``:

* ``shapes-rank<r>.json``: how often each (layer, rows, N, K, group) was projected;
* ``*.pt``: the inputs of blocks 0, 11 and 23 for the first call and, in the backbone, a call well
  inside the rollout: the FP rows ``x`` where the released code quantizes inside the linear, the
  INT8 rows ``q`` with scales ``s`` on its pre-quantized paths (refiner QKV, projection and FC2).

With ``--latents`` it writes ``latents.pt`` instead: the first denoising velocities and the latent
of every chunk before the refiner. Run it once per precision (``--backbone-gemm-backend bf16`` with
a model root whose Mini backbone is the BF16 export) for the model-level gap of the gate.

The recordings derive from real weights, so they stay out of the repository. The released code is
not changed: a few of its functions are wrapped at run time.

Usage (in the released environment)::

    row22_int8_record.py --upstream U --out DIR -- avatar --variant mini --duration 4 \
        --model-root M --output out.mp4
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import sys
from pathlib import Path

BLOCKS = (0, 11, 23)
CALLS = {"backbone": (1, 30), "refiner": (1,)}
VELOCITIES = 12


def latents_worker(vt_args: list[str]) -> None:
    import torch
    from engine.apps import validate_transformers as vt
    from engine.transformer.models.dense_backbone import ViduS3DenseBackbone as Backbone

    velocities: list[dict] = []
    methods = {"forward": Backbone.forward, "editing_step": Backbone.editing_step}

    def wrap(name: str):
        def step_fn(self, video, *args, **kwargs):
            velocity, saved = methods[name](self, video, *args, **kwargs)
            step = args[0] if name == "forward" else args[1]  # editing: (source, step, ...)
            keep = step > 0 and len(velocities) < VELOCITIES
            if keep and not torch.cuda.is_current_stream_capturing():
                call = {"step": step, "input": video.cpu(), "velocity": velocity.cpu()}
                velocities.append(call)
            return velocity, saved

        return step_fn

    for name in methods:
        setattr(Backbone, name, wrap(name))
    generate = vt.generate_low_res

    def generate_low_res(*args, **kwargs):
        latents = generate(*args, **kwargs)
        if int(os.environ["RANK"]) == 0:
            record = {"velocities": velocities, "latents": latents}
            torch.save(record, Path(os.environ["ROW22_OUT"]) / "latents.pt")
        torch.distributed.barrier()
        raise SystemExit(0)  # the refiner and the VAE are not part of this measurement

    vt.generate_low_res = generate_low_res
    sys.argv = ["validate_transformers", *vt_args]
    vt.main()


def worker(vt_args: list[str]) -> None:
    import torch
    from engine.apps import validate_transformers as vt
    from engine.transformer.triton_ops import int8

    out, rank = Path(os.environ["ROW22_OUT"]), int(os.environ["RANK"])
    weights: dict[int, tuple[str, str, torch.Tensor]] = {}
    shapes: collections.Counter = collections.Counter()
    calls: collections.Counter = collections.Counter()

    def scan() -> None:
        for obj in gc.get_objects():
            kind = type(obj).__name__
            if kind not in ("ViduS3DenseBackbone", "ViduS3DenseRefiner") or not obj.vidu_blocks:
                continue
            role = "backbone" if kind.endswith("Backbone") else "refiner"
            for name, buf in obj.named_buffers():
                if name.endswith(".weight") and buf.dtype == torch.int8:
                    weights[buf.data_ptr()] = (role, name.removesuffix(".weight"), buf)

    def find(weight) -> tuple[str, str, int]:
        """Role, layer name and first output row of ``weight`` (a rank may use a row shard)."""
        for attempt in range(2):
            for role, name, buf in weights.values():
                offset = weight.data_ptr() - buf.data_ptr()
                if 0 <= offset < buf.numel():
                    return role, name, offset // buf.shape[1]
            if attempt == 0:
                scan()
        raise RuntimeError("an INT8 weight belongs to no released layer")

    def save(kind: str, weight, rows: int, tensors: dict) -> None:
        role, name, first = find(weight)
        if rank or int(name.split(".")[1]) not in BLOCKS:
            return
        if torch.cuda.is_current_stream_capturing():  # the refiner's warm-up calls come first
            return
        calls[kind, role, name, rows] += 1
        n = calls[kind, role, name, rows]
        if n in CALLS[role]:
            tensors = {k: v.cpu() for k, v in tensors.items()}
            meta = {"role": role, "layer": name, "first": first, "n": weight.shape[0]}
            torch.save({**meta, **tensors}, out / f"{role}.{name}.m{rows}.c{n}.{kind}.pt")

    linear, matmul = int8.int8_linear, int8.int8_matmul
    inside_linear = False

    def int8_linear(x, weight, weight_scale):
        nonlocal inside_linear
        rows = x.reshape(-1, x.shape[-1])
        save("x", weight, rows.shape[0], {"x": rows})
        inside_linear = True
        try:
            return linear(x, weight, weight_scale)
        finally:
            inside_linear = False

    def int8_matmul(q, s, weight, weight_scale, output):
        role, name, _ = find(weight)
        short = ".".join(p for p in name.split(".") if not p.isdigit())
        m, k = q.shape
        shapes[role, short, m, weight.shape[0], k, k // weight_scale.shape[1]] += 1
        if not inside_linear:
            save("q", weight, m, {"q": q, "s": s})
        matmul(q, s, weight, weight_scale, output)

    int8.int8_linear, int8.int8_matmul = int8_linear, int8_matmul
    sys.argv = ["validate_transformers", *vt_args]
    try:
        vt.main()
    finally:
        keys = ("role", "layer", "rows", "n", "k", "group")
        table = [{**dict(zip(keys, k)), "calls": v} for k, v in sorted(shapes.items())]
        (out / f"shapes-rank{rank}.json").write_text(json.dumps(table, indent=1))


class _Launch(Exception):
    pass


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        (latents_worker if os.environ["ROW22_LATENTS"] == "1" else worker)(sys.argv[2:])
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--latents", action="store_true")
    ap.add_argument("--backbone-gemm-backend", choices=("int8", "bf16"), default="int8")
    ap.add_argument("cli", nargs="+", help="arguments of the released offline CLI, after --")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(args.upstream)
    sys.path.insert(0, os.getcwd())
    from engine.apps import offline_inference

    command: list[str] = []

    def capture(_path, argv):
        command.extend(str(a) for a in argv)
        raise _Launch

    execv, os.execv = os.execv, capture  # type: ignore[assignment]
    sys.argv = ["offline_inference", *args.cli]
    try:
        offline_inference.main()
    except _Launch:
        pass
    finally:
        os.execv = execv
    if not command:
        sys.exit("the released CLI returned without launching")
    at = command.index("engine.apps.validate_transformers")
    os.environ.update(ROW22_OUT=str(out), PYTHONPATH=os.getcwd())
    os.environ["ROW22_LATENTS"] = str(int(args.latents))
    if args.backbone_gemm_backend == "bf16":  # INT8 is what the published export selects by itself
        command += ["--backbone-gemm-backend", "bf16"]
    me = str(Path(__file__).resolve())
    os.execv(command[0], [*command[: at - 1], me, "worker", *command[at + 1 :]])


if __name__ == "__main__":
    main()
