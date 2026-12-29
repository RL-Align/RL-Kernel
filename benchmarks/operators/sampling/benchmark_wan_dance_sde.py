# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Wan Dance-SDE versus VeRL-Omni, one prepared stochastic interval per Phase A shape.

Use Diffusers 0.43.0 and set VERL_OMNI to the upstream checkout.

    ref=c5e99261b882025ce4fd5855c9d766008a544ee9
    d=$(mktemp -d)
    p=verl_omni/pipelines
    git -C "$VERL_OMNI" show "$ref:$p/schedulers/flow_match_sde.py" > "$d/flow_match_sde.py"
    git -C "$VERL_OMNI" show "$ref:$p/wan22_dance_grpo/common.py" > "$d/wan_common.py"
    PYTHONPATH="$d" python -m benchmarks.operators.sampling.benchmark_wan_dance_sde
"""

import json
from functools import partial

import numpy as np
import torch
from flow_match_sde import FlowMatchSDEDiscreteScheduler
from wan_common import apply_cfg, sd3_time_shift

from rl_engine.models.wan import require_fixture
from rl_engine.ops.sampling.dance_sde import DanceSDETransition
from rl_engine.validation.models.native_reference import environment, measure_steps


def benchmark(name, device="cuda"):
    checkpoint = "wan2.1-t2v-1.3b" if name.startswith("wan13") else "wan2.2-ti2v-5b"
    fixture = require_fixture(name, checkpoint)
    spec, latent = fixture["sampler"], fixture["latent"]
    shape = (2, *(latent[k] for k in ("channels", "frames", "height", "width")))
    scale, eta = spec["cfg_scale"], spec.get("noise_level", 0.7)
    steps, index = spec["num_inference_steps"], 3
    scheduler = FlowMatchSDEDiscreteScheduler()
    grid = torch.from_numpy(np.linspace(1.0, 0.0, steps + 1)).float()
    sigmas = sd3_time_shift(spec["shift"], grid).numpy()
    scheduler.set_timesteps(steps, device=device, sigmas=sigmas[:-1])
    # Freeze the step index on both paths. sample_previous_step does not advance it.
    scheduler._init_step_index(scheduler.timesteps[index])
    s, sn = scheduler.sigmas[index : index + 2]
    transition = DanceSDETransition(s, sn, noise_level=eta, device=device)

    seed = fixture["seeds"]["data"]
    rng = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(shape, device=device, generator=rng)
    predictions = torch.randn(2, *shape, device=device, dtype=torch.bfloat16, generator=rng) * 0.25
    pos, neg = predictions.requires_grad_().unbind()
    native_rng = rng.clone_state()

    def native(action=None):
        return scheduler.sample_previous_step(
            sample=x,
            model_output=apply_cfg(pos, neg, scale).float(),
            generator=native_rng,
            prev_sample=action,
            noise_level=eta,
            sde_type="dance_sde",
        )

    def strict(action=None):
        noise = torch.randn(shape, device=device, generator=rng) if action is None else None
        return transition(
            x, pos, negative_model_output=neg, cfg_scale=scale, noise=noise, prev_sample=action
        )[:4]

    with torch.no_grad():
        action = native()[0]

    def score(step):
        return step(action)[1].sum()

    def train(step):
        return torch.autograd.grad(score(step), (pos, neg))

    def replay(step):
        _, logp, mean, std = step(action)
        return mean, std, logp, *torch.autograd.grad(logp.sum(), (pos, neg))

    def errors():
        # Differentiate the FP64 Gaussian at the same BF16-rounded CFG velocity.
        v = apply_cfg(pos, neg, scale).detach().double().requires_grad_()
        sigma, end = scheduler.sigmas[index : index + 2].to(device, torch.float64)
        dt = sigma - end
        drift = v + 0.5 * eta**2 * (x.double() + (1 - sigma) * v) / sigma
        mean, std = x.double() - dt * drift, eta * dt.sqrt()
        lp = torch.distributions.Normal(mean, std).log_prob(action.double()).flatten(1).mean(1)
        (dv,) = torch.autograd.grad(lp.sum(), v)
        noise = torch.randn(shape, device=device, generator=rng.clone_state())
        golden = (mean, std, lp, scale * dv, (1 - scale) * dv, mean + std * noise)
        with torch.no_grad():
            sampled = strict()[0]
        actual = (*replay(strict), sampled)
        names = ("mean", "std", "logp", "dpos", "dneg", "sample")

        def compare(reference):
            return {
                key: (a.double() - b.double()).abs().max().item()
                for key, a, b in zip(names, actual, reference, strict=True)
            }

        return {"native": compare((*replay(native), action)), "fp64": compare(golden)}

    report = dict(
        shape=shape,
        seed=seed,
        cfg=scale,
        noise_level=eta,
        index=index,
        sigmas=[s.item(), sn.item()],
        max_abs=errors(),
    )
    arms = {"native": native, "strict": strict}
    report["timing"] = measure_steps(
        {
            **{k + "_sample": torch.no_grad()(fn) for k, fn in arms.items()},
            **{k + "_replay": torch.no_grad()(partial(fn, action)) for k, fn in arms.items()},
            **{k + "_train": partial(train, fn) for k, fn in arms.items()},
        }
    )
    # Both graphs stay live here. Use peak_extra_bytes for backward-only allocations.
    report["backward"] = measure_steps(
        {
            k: partial(torch.autograd.grad, score(fn), (pos, neg), retain_graph=True)
            for k, fn in arms.items()
        }
    )
    return report


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    info = environment(packages=("torch", "diffusers"), sources=())
    info.update(eager=True, deterministic=True, cfg_dtype="bfloat16", latent_dtype="float32")
    cases = {name: benchmark(name) for name in ("wan13-short", "wan13-long", "wan5-recipe")}
    print(json.dumps(dict(environment=info, cases=cases), allow_nan=False))
