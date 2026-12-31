# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 26: Euler step and sealed noise ledger gate.

usage: python benchmarks/vidu_s3/row26_flow_step_gate.py --out row26.json [--quick]

* Pro ``x + (next_t - t) * v32`` and Mini ``x + v_bf16 * (s - t)`` (the released eager
  expressions, reused) bitwise vs the golden at every released step pair, plus a
  non-schedule ``dt`` (reported); every Mini ``dt`` is checked to be bf16-exact;
* three Mini Avatar and three Pro chunks run exactly as the released loops (noise draw,
  bf16 rounding, Euler steps, bf16 output) vs :class:`SealedNoise` + the strict steps;
* the noise ledger of a replay matches the stream; a shifted seed is caught;
  ``renoise_avatar_head`` is bitwise the golden.

Arch notes: elementwise only, no fusion; expected identical bytes on every GPU. The
noise is CPU-generated.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch  # noqa: E402

from benchmarks.vidu_s3._gate import Gate, parse_args, rand  # noqa: E402
from rl_engine.backends.cuda.vidu_s3 import flow_step as fs  # noqa: E402
from rl_engine.models.vidu_s3.config import NUMERICS  # noqa: E402
from rl_engine.reference.vidu_s3 import ops  # noqa: E402
from rl_engine.validation.models.vidu_s3_trajectory import Ledger, gate_report  # noqa: E402

BF = torch.bfloat16


def main() -> int:
    a = parse_args(__doc__)
    gate = Gate("vidu_s3.row26_flow_step")
    tokens = 3 * (16 if a.quick else 30) * (16 if a.quick else 52)
    for variant in ("avatar-pro", "avatar-mini", "editing-pro"):
        ts = NUMERICS[variant].timesteps
        pairs = [(ts[s], ts[s - 1]) for s in range(len(ts) - 1, 0, -1)]
        x = rand(tokens, 48, seed=1, dtype=torch.float32)
        if variant.endswith("mini"):
            dts = [nt - t for t, nt in pairs]
            exact = all(torch.tensor(d).to(BF).double().item() == d for d in dts)
            gate.flag(f"{variant}.dt_bf16_exact", exact, dts=dts)
        for t, nt in pairs + [(0.3, 0.1)]:
            gated = (t, nt) != (0.3, 0.1)
            if variant.endswith("pro"):
                for vd in (torch.float32, BF):
                    v = rand(tokens, 48, seed=2, dtype=vd)
                    gate.bitwise(
                        f"{variant}.step[{t}->{nt}].v={vd}",
                        fs.euler_step_pro(x, v, t, nt),
                        ops.euler_step_pro(x, v, t, nt),
                        gated=gated,
                    )
            else:
                v = rand(tokens, 48, seed=2, scale=2.0)
                x32, xbf = fs.euler_step_mini(x, v, t, nt)
                ref = ops.euler_step_mini(x, v, t, nt)
                gate.bitwise(f"{variant}.step[{t}->{nt}]", x32, ref, gated=gated)
                gate.bitwise(f"{variant}.step[{t}->{nt}].bf16", xbf, ref.to(BF), gated=gated)

    # Released chunk loops vs sealed noise + strict steps.
    for variant, bf16_round in (("avatar-mini", True), ("avatar-pro", False)):
        seed = 20261208
        ts = NUMERICS[variant].timesteps
        released = torch.Generator(device="cpu").manual_seed(seed)
        ledger = Ledger(f"{variant}.stream")
        sealed = fs.SealedNoise(seed, bf16_round=bf16_round, ledger=ledger)
        g = torch.Generator(device="cpu").manual_seed(3)
        ok = True
        for chunk in (1, 2, 3):
            noise = torch.randn((tokens, 48), generator=released, device="cpu", dtype=torch.float32)
            ours = sealed.chunk_noise(chunk, tokens).cuda()
            if bf16_round:
                video = noise.cuda().to(BF).float()
            else:
                video = noise.cuda()
            ok = ok and torch.equal(ours, video)
            for step in range(len(ts) - 1, 0, -1):
                s, t = ts[step - 1], ts[step]
                if bf16_round:
                    v = torch.randn(tokens, 48, generator=g).to(BF).cuda()
                    video = video + v * (s - t)
                    ours, ours_bf = fs.euler_step_mini(ours, v, t, s)
                else:
                    v = torch.randn(tokens, 48, generator=g).cuda()
                    video = video + (s - t) * v
                    ours = fs.euler_step_pro(ours, v, t, s)
                ok = ok and torch.equal(ours, video)
            if bf16_round:
                ok = ok and torch.equal(ours_bf, video.to(BF))
        gate.flag(f"{variant}.released_chunk_loop_x3", ok, kind="bitwise")
        replay = Ledger(f"{variant}.replay")
        again = fs.SealedNoise(seed, bf16_round=bf16_round, ledger=replay)
        for chunk in (1, 2, 3):
            again.chunk_noise(chunk, tokens)
        rep = gate_report(ledger, replay)
        gate.flag(
            f"{variant}.noise_ledger_replay",
            rep["pass"] and rep["noise_draws"] == 3,
            **{"draws": rep["noise_draws"]},
        )
        shifted = Ledger("shifted")
        fs.SealedNoise(seed + 1, bf16_round=bf16_round, ledger=shifted).chunk_noise(1, tokens)
        rep = gate_report(ledger, shifted)
        gate.flag(f"{variant}.noise_ledger_catches_shifted_seed", not rep["pass"])
        gate.digest(f"{variant}.noise.chunk1", sealed_first(seed, bf16_round, tokens))

    head = rand(1024, 48, seed=4, dtype=torch.float32)
    sealed = fs.SealedNoise(77, bf16_round=False)
    gate.bitwise(
        "renoise_avatar_head", sealed.renoise_head(head, 0.3), ops.renoise_head(head, 0.3, 77)
    )
    x = rand(tokens, 48, seed=5, dtype=torch.float32)
    v = rand(tokens, 48, seed=6)
    gate.time("mini.step", lambda: fs.euler_step_mini(x, v, 0.953125, 0.75))
    return gate.finish(a.out)


def sealed_first(seed: int, bf16_round: bool, tokens: int) -> torch.Tensor:
    return fs.SealedNoise(seed, bf16_round=bf16_round).chunk_noise(1, tokens)


if __name__ == "__main__":
    raise SystemExit(main())
