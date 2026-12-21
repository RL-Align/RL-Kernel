# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 41 gate: strict training replay provider with the real LoRA arithmetic.

For tiny Avatar-Mini and Avatar-Pro fixtures (random weights, no checkpoint) it checks, with the
contract arithmetic of row 29 (``lora_linear``, nonzero ``B``):

* the provider refuses a performance profile and an attention backend outside the strict list;
* a replay window equals the rollout bitwise (every window entry, every prefix KV, the noise
  draws) when both ran the same adapter version, and is reported off-policy after an update;
* two replays of one window agree bitwise on velocities and on every adapter gradient;
* only the adapter trains (base weights get no gradient); every video-stream target gets a
  gradient and the targets without one are conditioning (audio / caption) streams only, listed
  in the report notes;
* the prefix is detached: the autograd work of a window does not depend on the prefix length;
* a small optimizer step changes the replay output (an effective update), which is what row 44
  builds on.

Usage: ``python benchmarks/vidu_s3/row41_replay_provider_gate.py --out report.json [--quick]``
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch  # noqa: E402

from benchmarks.vidu_s3._gate import Gate, digest, parse_args  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.lora import LoRASpec, init_adapter  # noqa: E402
from rl_engine.models.vidu_s3.profile import ProfileError  # noqa: E402
from rl_engine.models.vidu_s3.replay_provider import (  # noqa: E402
    ProviderError,
    ReplayProvider,
    unreached,
)

DENSE = ("qkv", "proj", "mlp_fc1", "mlp_fc2")


def raises(exc, fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


def build(variant: str, chunks: int):
    cfg = S.tiny_config(variant, 2)
    fx = S.random_fixture(cfg, seed=1, device="cuda")
    inputs = S.random_inputs(cfg, chunks=chunks, seed=2, device="cuda")
    ad = init_adapter(
        cfg,
        range(cfg.num_layers),
        LoRASpec(8, 16.0, kinds=DENSE),
        seed=3,
        device="cuda",
        b_zero=False,
    )
    return cfg, fx, inputs, ad


def grad_digest(grads) -> str:
    flat = [g.float().flatten() for _, g in sorted(grads.items()) if g is not None]
    return digest(torch.cat(flat))


def run_variant(g: Gate, variant: str, chunks: int) -> None:
    cfg, fx, inputs, ad = build(variant, chunks)
    tag = variant
    g.flag(
        f"{tag}.refuses_performance_profile",
        raises(
            ProviderError,
            ReplayProvider,
            fx,
            inputs,
            component=variant,
            profile=("released_w4a8" if variant.endswith("pro") else "released_int8"),
        ),
    )
    g.flag(
        f"{tag}.refuses_sage_attention",
        raises(
            ProfileError, ReplayProvider, fx, inputs, component=variant, attention=("sage_sm90",)
        ),
    )
    p = ReplayProvider(fx, inputs, component=variant, adapter=ad, gemm="tc")
    window = (2, chunks)
    with S.deterministic_algorithms():
        ro = p.rollout()
        out = p.forward(ro.trace, window)
        parity = S.parity_report(ro.ledger, out.ledger, window)
        g.flag(
            f"{tag}.replay_equals_rollout_on_policy",
            out.on_policy and parity["pass"],
            compared=parity["compared_entries"],
            first_drift=parity["first_drift"],
        )
        vel = torch.stack([r.velocity.detach().float().flatten() for r in out.records]).flatten()
        grads = p.backward(S.probe_loss(out.velocities()))
        gd1 = grad_digest(grads)
        g.digest(f"{tag}.window_velocities", vel)
        g.digests[f"{tag}.adapter_grads"] = gd1
        finite = all(bool(torch.isfinite(x.float()).all()) for x in grads.values() if x is not None)
        g.flag(
            f"{tag}.grads_finite_and_nonzero",
            finite
            and any(
                bool((x != 0).any()) for k, x in grads.items() if k.endswith(".B") and x is not None
            ),
        )
        miss = unreached(grads)
        g.flag(
            f"{tag}.video_stream_targets_all_trained",
            not any(".x_" in k or "x_mlp" in k for k in miss),
            unreached=len(miss),
        )
        g.flag(
            f"{tag}.unreached_are_conditioning_streams_only",
            all(".a_" in k or ".c_" in k or "a_mlp" in k or "c_mlp" in k for k in miss),
        )
        g.note(f"{tag}: targets without gradient: {sorted({k.rsplit('.', 1)[0] for k in miss})}")
        g.flag(
            f"{tag}.base_weights_frozen", all(w.grad is None for b in fx.blocks for w in b.values())
        )
        # second, independent replay of the same window
        for t in p.parameters():
            t.grad = None
        out2 = p.forward(ro.trace, window)
        grads2 = p.backward(S.probe_loss(out2.velocities()))
        vel2 = torch.stack([r.velocity.detach().float().flatten() for r in out2.records]).flatten()
        g.bitwise(f"{tag}.velocities_repeat_bitwise", vel2, vel, kind="deterministic")
        g.flag(f"{tag}.adapter_grads_repeat_bitwise", grad_digest(grads2) == gd1)
        # detached prefix: autograd work does not grow with the prefix
        counts = {a: p.forward(ro.trace, (a, a)) for a in range(2, chunks + 1)}
        g.flag(
            f"{tag}.grad_work_independent_of_prefix",
            len({o.grad_calls for o in counts.values()}) == 1 and len(counts) >= 2,
            grad_calls=sorted({o.grad_calls for o in counts.values()}),
            nograd_calls=[o.nograd_calls for o in counts.values()],
        )
        # an optimizer step is an effective update and makes the replay off-policy
        before = vel.clone()
        with torch.no_grad():
            for t in p.parameters():
                if t.grad is not None:
                    t.sub_(0.05 * t.grad.sign().to(t.dtype))
        ad.version += 1
        out3 = p.forward(ro.trace, window)
        after = torch.stack([r.velocity.detach().float().flatten() for r in out3.records]).flatten()
        g.flag(
            f"{tag}.update_changes_replay",
            not torch.equal(after, before) and not out3.on_policy,
            max_abs=float((after - before).abs().max()),
        )


def main() -> int:
    a = parse_args(__doc__ or "")
    g = Gate("vidu_s3.row41_replay_provider (RFC #1015 row 41)")
    chunks = 3 if a.quick else 4
    for variant in ("avatar-mini", "avatar-pro"):
        run_variant(g, variant, chunks)
    return g.finish(a.out)


if __name__ == "__main__":
    sys.exit(main())
