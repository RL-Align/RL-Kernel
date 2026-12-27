# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 47, training part: BF16 training on chunks from BF16 and quantized rollouts.

Reads the sessions ``row47_quant_rollout.py`` left in its private directory and trains the same
LoRA adapter on the BF16 weights with the strict kernels, once per source of the chunks:

* ``bf16``: chunks of the BF16 rollout (released kernels), the reference;
* ``strict``: chunks of the BF16 rollout with the strict kernels, the floor;
* ``quant``: chunks of the quantized rollout;
* ``seed``: chunks of a BF16 rollout from another noise seed, an ordinary change of sample;
* ``noise``: the ``bf16`` chunks again with other training noise.

Everything else is equal between the first four arms: weights, adapter start, conditioning,
training noise, time steps, loss and optimizer. The arm enters through the history (the KV of
earlier chunks, rebuilt in BF16 from the arm's committed latents) and through the chunk itself.

Two losses, both functions of the velocity at ``x_t = (1 - t) x_0 + t eps`` on the released time
steps, with ``x_0`` the arm's chunk:

* ``flow``: ``|v - (eps - x_0)|^2``, the regression on own samples that forward-process RL
  (DiffusionNFT-like) weights by a reward; here every weight is 1;
* ``pull``: ``|v - v_teacher|^2`` against a hidden adapter on the same inputs, a stand-in for a
  critic with a target that does not depend on the noise.

One update run is one draw: a single chunk with a large gradient in its first steps can steer it
through Adam's moments. ``--orders`` repeats it from several sessions with other training noise.

``train`` runs one arm (one process, one or more GPUs) and stores its gradients and adapter
privately; ``compare`` sets the arms against ``bf16`` and writes public numbers only.

Usage::

    row47_quant_training.py train --weights W --rollout R --model avatar-mini --arm quant \\
        --cases official:42 late:42 --chunks 1 2 4 8 --out DIR
    row47_quant_training.py compare DIR --out report.json
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass, replace  # noqa: E402
from itertools import product  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
from torch import Tensor  # noqa: E402

from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.lora import LoRASpec  # noqa: E402
from rl_engine.models.vidu_s3.replay_provider import ReplayProvider  # noqa: E402
from rl_engine.validation.models.vidu_s3_trajectory import Ledger  # noqa: E402

SCHEMA = "vidu_s3.row47_training.v1"
ARMS = ("bf16", "strict", "quant", "seed", "noise")
LOSSES = ("flow", "pull")


class NoLedger(Ledger):
    """The forward without its digests (they are not compared here)."""

    def __init__(self) -> None:
        super().__init__("none")

    def record(self, *args: Any, **kw: Any) -> None:  # type: ignore[override]
        pass

    def record_noise(self, *args: Any, **kw: Any) -> None:  # type: ignore[override]
        pass


# ------------------------------------------------------------------------------------ sessions


def as_tokens(latent: Tensor) -> Tensor:
    """``[1, C, F, h, w]`` or ``[tokens, C]`` to ``[tokens, C]``."""
    if latent.ndim == 2:
        return latent
    return latent[0].permute(1, 2, 3, 0).flatten(0, 2)


def merge_ranks(parts: Sequence[Tensor], tokens: int) -> Tensor:
    """A committed latent from its per-rank records: rank slices, or the same tensor on all."""
    first = as_tokens(parts[0])
    if len(first) == tokens:
        if any(not torch.equal(as_tokens(p), first) for p in parts[1:]):
            raise ValueError("ranks recorded different whole latents")
        return first
    whole = torch.cat([as_tokens(p) for p in parts])
    if len(whole) != tokens:
        raise ValueError(f"rank slices hold {len(whole)} tokens, expected {tokens}")
    return whole


@dataclass
class Session:
    inputs: S.AvatarInputs | S.EditingInputs
    trace: list[S.ChunkTrace]
    x0: list[Tensor]  # per chunk [tokens, C] FP32


def commit_step(chunk: int, editing: bool, sink_frames: int, chunk_frames: int) -> int:
    if editing:
        return 1
    return 0 if chunk <= (sink_frames - 1) // chunk_frames else 1


def other_seed(root: pathlib.Path, name: str, seed: int) -> int:
    """The next seed the case was rolled out with, the first one after the last."""
    seeds = sorted(int(p.name.rsplit("-s", 1)[1]) for p in (root / "private").glob(f"{name}-s*"))
    if seed not in seeds or len(seeds) < 2:
        raise ValueError(f"{name}: no rollout with a seed other than {seed}")
    return seeds[(seeds.index(seed) + 1) % len(seeds)]


def load_session(
    root: pathlib.Path, cfg: Any, name: str, seed: int, arm: str, device: Any = "cuda:0"
) -> Session:
    source = "bf16" if arm in ("seed", "noise") else arm
    chosen = other_seed(root, name, seed) if arm == "seed" else seed
    where = root / "private" / f"{name}-s{chosen}"
    conditions = torch.load(where / "conditions.pt", map_location=device, weights_only=True)
    latents = torch.load(where / "latents.pt", weights_only=True)[f"{source}.free"]
    ranks = [torch.load(p, weights_only=True)[source] for p in sorted(where.glob("commits-rank*"))]
    x0 = [as_tokens(t).float() for t in latents]
    numerics, editing = cfg.numerics, not cfg.is_avatar
    trace = []
    for c in range(len(x0)):
        step = commit_step(c, editing, numerics.sink_frames, numerics.chunk_frames)
        committed = merge_ranks([r[c] for r in ranks], len(x0[c]))
        trace.append(S.ChunkTrace(c, step, committed.to(device)))
    inputs: S.AvatarInputs | S.EditingInputs
    if editing:
        refs = S.References(conditions["references"], conditions["reference_grids"])
        inputs = S.EditingInputs(
            conditions["grid"], tuple(conditions["source"]), refs, conditions["caption"], seed
        )
    else:
        n = len(conditions["audio"])
        inputs = S.AvatarInputs(
            conditions["grid"],
            conditions["head"],
            tuple(conditions["audio"]),
            tuple(conditions["prompts"]),
            (None,) * n,
            seed,
        )
    return Session(inputs, trace, x0)


def training_noise(name: str, chunk: int, step: int, shape: Sequence[int]) -> Tensor:
    """The same for every arm: a function of the case name, the chunk and the time step."""
    key = hashlib.sha256(f"row47/{name}/{chunk}/{step}".encode()).digest()
    g = torch.Generator(device="cpu").manual_seed(int.from_bytes(key[:7], "little"))
    return torch.randn(tuple(shape), generator=g)


# ------------------------------------------------------------------------------------ gradients


def evaluate(s: Any, x: Tensor, chunk: int, step: int) -> Tensor:
    """One velocity of ``chunk`` in FP32; the session holds its history."""
    if s.editing:
        return s.editing_forward(x.to(S.BF), chunk, step)[0].float()
    if s.fx.is_pro:
        return s.pro_forward(x, chunk, step)[0].float()
    return s.mini_forward(x.to(S.BF), chunk, step)[0].float()


def velocities_at(
    s: Any, session: Session, name: str, chunk: int, steps: Sequence[int]
) -> Iterator[tuple[Tensor, Tensor]]:
    """``(v, eps - x0)`` at the training points of one chunk, one evaluation at a time."""
    x0 = session.x0[chunk].to(s.fx.device)
    s.cache.before_chunk()
    s._new_history()
    s.prepare_streams(chunk)
    for step in steps:
        t = float(s.timesteps[step])
        eps = training_noise(name, chunk, step, x0.shape).to(x0.device)
        yield evaluate(s, (1 - t) * x0 + t * eps, chunk, step), eps - x0
    s._new_history()


def walk(
    provider: ReplayProvider, session: Session, chunks: Iterable[int]
) -> Iterable[tuple[Any, int]]:
    """Stream over the trace; yields the session right before each chunk of ``chunks``."""
    wanted = set(chunks)
    with provider._bound() as (_, kernels):
        s = provider.fx.session_type(
            provider.fx,
            session.inputs,
            kernels,
            NoLedger(),
            record_layers=False,
            detach_commits=True,
        )
        for tr in session.trace[: max(wanted) + 1]:
            if tr.chunk in wanted:
                yield s, tr.chunk
            if tr.chunk < max(wanted):
                with torch.no_grad():
                    s.recompute_prefix_chunk(tr)


def chunk_gradients(
    provider: ReplayProvider,
    session: Session,
    name: str,
    chunks: Sequence[int],
    loss: str,
    targets: Mapping[int, list[Tensor]] | None,
) -> tuple[dict[int, float], dict[int, dict[str, Tensor]]]:
    """Per chunk: the loss and the FP32 gradient of every adapter tensor it reaches."""
    assert provider.adapter is not None
    names = [f"{k}.{n}" for k in provider.adapter.tensors for n in ("A", "B")]
    params = provider.adapter.parameters()
    values: dict[int, float] = {}
    grads: dict[int, dict[str, Tensor]] = {}
    steps = range(len(provider.fx.cfg.numerics.timesteps) - 1, 0, -1)
    for s, chunk in walk(provider, session, chunks):
        total: dict[str, Tensor] = {}
        values[chunk] = 0.0
        with torch.enable_grad():
            for i, (v, own) in enumerate(velocities_at(s, session, name, chunk, steps)):
                goal = own if loss == "flow" else targets[chunk][i]  # type: ignore[index]
                term = (v - goal).square().mean() / len(steps)
                # one evaluation's graph at a time; the per-chunk streams are shared by all
                term.backward(retain_graph=i + 1 < len(steps))
                values[chunk] += float(term.detach())
                for n, p in zip(names, params, strict=True):
                    if p.grad is not None:
                        g = p.grad.float()
                        total[n] = total[n] + g if n in total else g
                        p.grad = None
                del v, term
        grads[chunk] = total
    return values, grads


def teacher_targets(
    teacher: ReplayProvider, session: Session, name: str, chunks: Sequence[int]
) -> dict[int, list[Tensor]]:
    steps = range(len(teacher.fx.cfg.numerics.timesteps) - 1, 0, -1)
    out = {}
    with torch.no_grad():
        for s, chunk in walk(teacher, session, chunks):
            out[chunk] = [v for v, _ in velocities_at(s, session, name, chunk, steps)]
    return out


def mean_gradient(grads: Mapping[Any, Mapping[str, Tensor]]) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for g in grads.values():
        for n, t in g.items():
            out[n] = out[n] + t if n in out else t.clone()
    return {n: t / len(grads) for n, t in out.items()}


def engine_distance(provider: ReplayProvider, session: Session, chunk: int) -> float:
    """Our BF16 forward against the engine's latent of ``chunk``: relative L2, same history."""
    s = provider.fx.session_type(
        provider.fx, session.inputs, provider.kernels, NoLedger(), record_layers=False
    )
    with torch.no_grad():
        for tr in session.trace[:chunk]:
            s.recompute_prefix_chunk(tr)
            if s.editing or tr.chunk > 0:
                s.draw_noise(tr.chunk)
        latent, _ = s.evaluate_chunk(chunk, s.draw_noise(chunk))
    ref = session.x0[chunk].to(latent.device)
    return float((latent.float() - ref).norm() / ref.norm())


def shifted(session: Session) -> Session:
    """``session`` with the per-chunk condition of the chunk before: audio, or source frame."""
    inp = session.inputs
    if isinstance(inp, S.EditingInputs):
        wrong: Any = replace(inp, source=(inp.source[-1], *inp.source[:-1]))
    else:
        wrong = replace(inp, audio=(*inp.audio[:2], *inp.audio[1:-1]))
    return Session(wrong, session.trace, session.x0)


# ---------------------------------------------------------------------------------------- train


def train(a: argparse.Namespace) -> int:
    from benchmarks.vidu_s3.row44_full_model_gate import (
        ATTENTION,
        DENSE,
        base_checksums,
        full_linear_fn,
        load_fixture,
        placed_adapter,
    )
    from benchmarks.vidu_s3.streaming_replay_gate import kernels_for

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(a.cpu_threads)
    out = pathlib.Path(a.out)
    (out / "private").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def say(text: str) -> None:
        print(f"[{a.arm} {time.time() - t0:7.1f}s] {text}", flush=True)

    fx, _ = load_fixture(pathlib.Path(a.weights), a.model, torch.cuda.device_count(), a.layers)
    base = base_checksums(fx)
    spec = LoRASpec(a.rank, 2.0 * a.rank, kinds=DENSE)

    def provider(seed: int, b_zero: bool) -> ReplayProvider:
        return ReplayProvider(
            fx,
            None,
            component=fx.cfg.variant,
            adapter=placed_adapter(fx, spec, seed=seed, b_zero=b_zero),
            kernels=kernels_for("full", fx.cfg, replay=True),
            attention=ATTENTION["full"],
            linear_fn=full_linear_fn("full"),
        )

    cases = [(c.rsplit(":", 1)[0], int(c.rsplit(":", 1)[1])) for c in a.cases]
    root = pathlib.Path(a.rollout)
    say("weights loaded")
    record: dict[str, Any] = {"losses": {}, "engine_rel_l2": None, "updates": {}}
    store: dict[str, Any] = {"grads": {}, "adapter": {}}
    with S.deterministic_algorithms(), torch.autograd.set_multithreading_enabled(False):
        sessions = {c: load_session(root, fx.cfg, *c, a.arm) for c in cases}
        teacher, student = provider(77, False), provider(3, True)

        def gradients(who: ReplayProvider, c: tuple[str, int], loss: str, draw: str) -> Any:
            key = f"{c[0]}/{c[1]}/{draw}" + ("/other" if a.arm == "noise" else "")
            targets = None
            if loss == "pull":
                targets = teacher_targets(teacher, sessions[c], key, a.chunks)
            return chunk_gradients(who, sessions[c], key, a.chunks, loss, targets)

        if a.arm in ("bf16", "strict", "quant"):
            record["engine_rel_l2"] = engine_distance(student, sessions[cases[0]], a.check_chunk)
            wrong = shifted(sessions[cases[0]])
            record["engine_rel_l2_shifted"] = engine_distance(student, wrong, a.check_chunk)
            say(f"engine: {record['engine_rel_l2']}, shifted {record['engine_rel_l2_shifted']}")
        for loss in a.losses:
            for c in cases:
                key = f"{loss}/{c[0]}/{c[1]}"
                values, grads = gradients(student, c, loss, "start")
                record["losses"][key] = values
                store["grads"][key] = {
                    k: {n: t.cpu() for n, t in g.items()} for k, g in grads.items()
                }
            say(f"{loss}: gradients at the start adapter")
        for loss, order in product(a.losses if a.steps else (), range(a.orders)):
            student = provider(3, True)
            assert student.adapter is not None
            params = student.adapter.parameters()
            names = [f"{k}.{n}" for k in student.adapter.tensors for n in ("A", "B")]
            masters = [p.detach().float().clone() for p in params]
            opt = torch.optim.Adam(masters, lr=a.lr)
            curve = []
            for k in range(a.steps):
                c = cases[(k + order * len(cases) // a.orders) % len(cases)]
                values, grads = gradients(student, c, loss, f"update{order}.{k}")
                mean = mean_gradient(grads)
                for n, m in zip(names, masters, strict=True):
                    m.grad = mean.get(n)
                opt.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for p, m in zip(params, masters, strict=True):
                        p.copy_(m)
                curve.append(sum(values.values()) / len(values))
                if k + 1 in {*a.save_steps, a.steps}:
                    store["adapter"][f"{loss}/{order}/{k + 1}"] = {
                        n: m.cpu().clone() for n, m in zip(names, masters, strict=True)
                    }
            record["updates"][f"{loss}/{order}"] = curve
            say(f"{loss}: {a.steps} updates, order {order}")
    assert student.adapter is not None
    torch.save(store, out / "private" / f"{a.arm}{a.tag}.pt")
    record |= {
        "schema": SCHEMA,
        "arm": a.arm,
        "model": a.model,
        "layers": len(fx.layer_ids),
        "layers_total": fx.cfg.num_layers,
        "chunks": a.chunks,
        "cases": a.cases,
        "rank": a.rank,
        "lr": a.lr,
        "steps": a.steps,
        "orders": a.orders,
        "base_untouched": base == base_checksums(fx),
        "adapter_targets": len(student.adapter.tensors),
        "profile": student.profile.name,
        "seconds": round(time.time() - t0, 1),
        "peak_memory_gib": round(
            max(torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count()))
            / 2**30,
            1,
        ),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
    }
    (out / f"train-{a.arm}{a.tag}.json").write_text(json.dumps(record, indent=1) + "\n")
    say("done")
    return 0


# -------------------------------------------------------------------------------------- compare


def cosine_and_ratio(x: Mapping[str, Tensor], ref: Mapping[str, Tensor]) -> dict[str, float]:
    """Cosine, norm ratio and relative L2 of ``x`` against ``ref`` over all their tensors."""
    if set(x) != set(ref):
        raise ValueError(f"tensor sets differ: {sorted(set(x) ^ set(ref))[:3]}")
    dot = xx = rr = 0.0
    for n, r in ref.items():
        a, b = x[n].double().flatten(), r.double().flatten()
        dot += float(a @ b)
        xx += float(a @ a)
        rr += float(b @ b)
    return _summary(dot, xx, rr)


def _summary(dot: float, xx: float, rr: float) -> dict[str, float]:
    if xx == 0 or rr == 0:
        return {"cosine": math.nan, "norm_ratio": math.nan, "rel_l2": math.nan}
    return {
        "cosine": dot / math.sqrt(xx * rr),
        "norm_ratio": math.sqrt(xx / rr),
        "rel_l2": math.sqrt(max(0.0, xx + rr - 2 * dot) / rr),
    }


def update_product(x: Mapping[str, Tensor], ref: Mapping[str, Tensor]) -> dict[str, float]:
    """:func:`cosine_and_ratio` of the weight updates ``B A`` without forming them."""
    dot = xx = rr = 0.0

    def inner(p: Mapping[str, Tensor], q: Mapping[str, Tensor], key: str) -> float:
        ap, bp = p[f"{key}.A"].double(), p[f"{key}.B"].double()
        aq, bq = q[f"{key}.A"].double(), q[f"{key}.B"].double()
        return float(((bp.T @ bq) * (ap @ aq.T)).sum())

    for key in sorted({n[:-2] for n in ref}):
        dot += inner(x, ref, key)
        xx += inner(x, x, key)
        rr += inner(ref, ref, key)
    return _summary(dot, xx, rr)


def add(total: Mapping[str, Tensor], g: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {**total, **{n: total[n] + t if n in total else t for n, t in g.items()}}


def pooled(
    sums: Mapping[tuple[str, str, int], Sequence[Any]], group: Callable[[str, str, int], str]
) -> dict[str, dict[str, float]]:
    """The two arms' mean gradients over every chunk of a group of sessions, compared."""
    totals: dict[str, list[Any]] = {}
    for k, (x, r, n) in sums.items():
        old = totals.get(group(*k), [{}, {}, 0])
        totals[group(*k)] = [add(old[0], x), add(old[1], r), old[2] + n]
    return {
        k: cosine_and_ratio(
            {name: t / n for name, t in x.items()}, {name: t / n for name, t in r.items()}
        )
        for k, (x, r, n) in totals.items()
    }


def layer_of(name: str) -> int:
    return int(name.split(".")[1])


def compare(a: argparse.Namespace) -> int:
    root = pathlib.Path(a.dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(arm: str) -> Any:
        return torch.load(root / "private" / f"{arm}.pt", map_location="cpu", weights_only=True)

    def gpu(g: Mapping[str, Tensor]) -> dict[str, Tensor]:
        return {n: t.to(device) for n, t in g.items()}

    runs = {p.stem.removeprefix("train-"): json.loads(p.read_text()) for p in root.glob("train-*")}
    ref = load("bf16")
    report: dict[str, Any] = {"schema": SCHEMA, "runs": runs, "arms": {}}
    if (root / "private" / "bf16-repeat.pt").exists():
        report["repeat_bitwise"] = _same(ref, load("bf16-repeat"))
    for arm in ARMS[1:]:
        if arm not in runs:
            continue
        mine = load(arm)
        rows, layers = [], []
        sums: dict[tuple[str, str, int], list[Any]] = {}  # per session: summed gradients, count
        for key, chunks in ref["grads"].items():
            loss, name, seed = key.split("/")
            for chunk, g in chunks.items():
                x, r = gpu(mine["grads"][key][chunk]), gpu(g)
                x, r = _nonzero(x, r)
                row = {"loss": loss, "case": name, "seed": int(seed), "chunk": chunk}
                rows.append(row | cosine_and_ratio(x, r))
                for layer in sorted({layer_of(n) for n in r}):
                    pick = {n for n in r if layer_of(n) == layer}
                    part = cosine_and_ratio({n: x[n] for n in pick}, {n: r[n] for n in pick})
                    layers.append(row | {"layer": layer, **part})
                old = sums.get((loss, name, int(seed)), [{}, {}, 0])
                sums[loss, name, int(seed)] = [add(old[0], x), add(old[1], r), old[2] + 1]
        report["arms"][arm] = {
            "gradient": rows,
            "gradient_by_layer": layers,
            "batch_gradient": pooled(sums, lambda loss, name, seed: loss),
            "batch_gradient_by_case": pooled(sums, lambda loss, name, seed: f"{loss}/{name}"),
            "batch_gradient_by_seed": pooled(sums, lambda loss, name, seed: f"{loss}/{seed}"),
            "update": {
                key: update_product(gpu(mine["adapter"][key]), gpu(ad))
                for key, ad in ref["adapter"].items()
            },
        }
    pathlib.Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v["batch_gradient"] | v["update"] for k, v in report["arms"].items()}))
    return 0


def _nonzero(x: dict[str, Tensor], r: dict[str, Tensor]) -> tuple[Any, Any]:
    """Without the tensors that are zero in both (``A`` while ``B`` is zero)."""
    keep = [n for n in r if bool(r[n].any()) or bool(x[n].any())]
    return {n: x[n] for n in keep}, {n: r[n] for n in keep}


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, Tensor):
        return isinstance(b, Tensor) and torch.equal(a, b)
    if isinstance(a, Mapping):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    return a == b


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--weights", required=True, help="root holding <model>/backbone/bf16/")
    p.add_argument("--rollout", required=True, help="output directory of the rollout part")
    p.add_argument("--model", required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--cases", nargs="+", required=True, help="name:seed")
    p.add_argument("--chunks", type=int, nargs="+", required=True)
    p.add_argument("--check-chunk", type=int, default=2, help="chunk of the engine cross-check")
    p.add_argument("--losses", nargs="+", choices=LOSSES, default=list(LOSSES))
    p.add_argument("--steps", type=int, default=0, help="Adam updates after the gradient part")
    p.add_argument("--orders", type=int, default=3, help="update runs, each from another session")
    p.add_argument("--save-steps", type=int, nargs="*", default=[1])
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--layers", type=int, default=None, help="smoke: first N blocks only")
    p.add_argument("--tag", default="", help="suffix of the output files (a repeat run)")
    p.add_argument("--cpu-threads", type=int, default=16)
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("dir")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    return train(a) if a.cmd == "train" else compare(a)


if __name__ == "__main__":
    sys.exit(main())
