# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU checks for Wan row 03(b)."""

import json
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from rl_engine.models.wan import load_checkpoint_profile
from rl_engine.validation.common.artifacts import check_tensors, save_shard, sha256_file, write_json
from rl_engine.validation.common.native_limits import METRICS
from tools.validation.models import wan_calibration as cal

pytestmark = pytest.mark.ws1


def test_native_block_round_trip():
    pytest.importorskip("diffusers")
    import diffusers.models.transformers.transformer_wan as wan

    torch.manual_seed(1352)
    block = wan.WanTransformerBlock(32, 64, 2, cross_attn_norm=True).bfloat16().eval()
    reference = deepcopy(block)
    config = load_checkpoint_profile("wan2.1-t2v-1.3b")["config"]
    config.update(num_attention_heads=2, attention_head_dim=16, ffn_dim=64)
    fixture = dict(cal.require_fixture("wan13-short", "wan2.1-t2v-1.3b"), tokens=7, text_tokens=5)

    x, text, time, upstream = (torch.randn(1, n, 32, dtype=torch.bfloat16) for n in (7, 5, 6, 7))
    phase = torch.randn(1, 7, 1, 8).repeat_interleave(2, -1)
    rope = (phase.cos(), phase.sin())

    def objective():
        pos = block(x, text, time, rope)
        neg = block(x, -text, time, rope)
        return -((neg + 5 * (pos - neg)).float() * upstream).sum()

    block.requires_grad_(False)
    inputs, digest = cal.capture(block, objective)
    assert torch.equal(inputs["encoder_hidden_states"], text)
    assert torch.equal(inputs["dy"], -5 * upstream)

    block.requires_grad_(True)
    with cal._precision("cpu"):
        for dtype in cal.PRECISIONS.values():
            with cal._execution("cpu", dtype):
                actual, _ = cal.replay_block(block.to(dtype), inputs, digest)
            specs, _ = cal._specs(config, fixture, dtype)
            assert len(actual) == 59
            check_tensors(actual, specs)
            # Independent native backward with the original inputs, without calibration hooks.
            leaves = [t.detach().to(dtype).requires_grad_() for t in (x, text, time)]
            reference.zero_grad(set_to_none=True)
            dispatch = wan.dispatch_attention_fn
            with patch.object(wan, "dispatch_attention_fn", wraps=dispatch) as sdpa:
                y = reference.to(dtype)(*leaves, rope)
            y.backward((-5 * upstream).to(dtype))
            assert torch.equal(actual["output"], y)
            q, k = sdpa.call_args_list[0].args[:2]
            assert torch.equal(actual["rope_q"], q) and torch.equal(actual["rope_k"], k)
            params = dict(reference.named_parameters())
            for name, value in (dict(zip(cal.INPUTS, leaves, strict=True)) | params).items():
                assert torch.equal(actual[f"grad.{name}"], value.grad), name


def test_execution_policy(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with patch.object(torch.cuda, "is_initialized", return_value=True):
        with pytest.raises(RuntimeError, match="fresh process"), cal._precision("cuda"):
            pass

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cuda = torch.backends.cuda
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False, warn_only=True)
        for dtype in cal.PRECISIONS.values():
            with pytest.raises(ArithmeticError), cal._execution("cuda", dtype):
                assert torch.are_deterministic_algorithms_enabled()
                assert not torch.is_deterministic_algorithms_warn_only_enabled()
                assert cuda.flash_sdp_enabled() == (dtype == torch.bfloat16)
                assert cuda.mem_efficient_sdp_enabled() == (dtype == torch.float32)
                assert not cuda.cudnn_sdp_enabled() and not cuda.math_sdp_enabled()
                raise ArithmeticError
            assert not torch.are_deterministic_algorithms_enabled()
            assert torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)

    flash = "aten::_scaled_dot_product_flash_attention"
    cal._check_sdpa({flash: 2}, 1, "cuda", torch.bfloat16)
    for count, dtype in ((2, torch.float32), (1, torch.bfloat16)):
        with pytest.raises(ValueError, match="SDPA"):
            cal._check_sdpa({flash: count}, 1, "cuda", dtype)


def test_limits_and_holdout_gate(tmp_path):
    profile = load_checkpoint_profile("wan2.2-ti2v-5b")
    profile["config"].update(
        num_attention_heads=2, attention_head_dim=16, ffn_dim=64, out_channels=1
    )
    fixture = cal.require_fixture("wan5-recipe", profile["checkpoint_id"])
    fixture.update(tokens=7, text_tokens=5, latent=dict(frames=1, height=2, width=14))
    arms = cal._arm_specs(profile["config"], fixture)
    sdpa = {"aten::_scaled_dot_product_attention_math": 2}
    model_sdpa = {"aten::_scaled_dot_product_attention_math": 4 * profile["config"]["num_layers"]}

    samples = []
    results = {"block": {}, "base": {}}
    holdout_seeds = {0: 60, 3: 58}
    text = torch.ones(1, 5, 32, dtype=torch.bfloat16)
    for i, (prompt, seed, steps, role) in enumerate(cal._sampling_plan(fixture)):
        rollout = holdout_seeds[steps[0]] if seed is None else seed
        seeds = dict(data=rollout, rollout=rollout, sampling=rollout * 10)
        window = [steps[0], steps[0] + 1]
        for step in steps:
            name = f"p{i}-s{step}"
            path = tmp_path / name
            path.mkdir()
            idx = len(samples) + 1
            x = torch.full((1, 2, 1, 1, 2, 14), float(idx))
            t = torch.tensor([[42.75 - step]])
            model_in = dict(
                all_latents=x, all_timesteps=t, prompt_embeds=text, negative_prompt_embeds=-text
            )
            hidden = torch.full((1, 7, 32), idx, dtype=torch.bfloat16)
            block_in = dict(
                hidden_states=hidden, encoder_hidden_states=text, time_proj=hidden[:, :6]
            )
            sample = dict(
                name=name,
                prompt=prompt,
                step=step,
                seeds=seeds,
                role=role,
                window=window,
                model_id=cal._input_id(model_in),
                block_id=cal._input_id(block_in),
            )
            meta = {"sampling": json.dumps(cal._sampling_metadata(sample, t), sort_keys=True)}
            sample["model_input"] = save_shard(
                path / "model_input.safetensors", model_in, metadata=meta
            )
            sample["block_input"] = save_shard(path / "block_input.safetensors", block_in)
            samples.append(sample)

            for arm, specs_by_dtype in arms.items():
                in_key = sample["block_input"] if arm == "block" else sample["model_input"]
                kernels = sdpa if arm == "block" else model_sdpa
                run = results[arm].setdefault(name, {})
                for label, dtype in cal.PRECISIONS.items():
                    specs = specs_by_dtype[dtype]
                    tensors = {k: torch.ones(s, dtype=dt) for k, (s, dt) in specs.items()}
                    if dtype == torch.bfloat16:
                        target = "output" if arm == "block" else "cfg"
                        tensors[target].add_(1 / 8 if name == "p4-s0" else 1 / 128)
                        if name == "p8-s4":
                            tensors[target].flatten()[0] = 2
                    sha = (
                        save_shard(path / f"{arm}.{label}.safetensors", tensors)
                        if role == "calibration"
                        else "0" * 64
                    )
                    run[label] = dict(input=in_key, sdpa=kernels, sha256=sha)
                if role != "calibration":
                    target = "output" if arm == "block" else "cfg"
                    run["errors"] = {
                        k: dict(
                            relative_l2=1 / 128 if k == target else 0.0,
                            max_abs_over_rms=1 / 128 if k == target else 0.0,
                        )
                        for k in specs_by_dtype[torch.bfloat16]
                    }

    selected, _ = cal.calibration_samples(samples[::-1], fixture)
    assert Counter(s["step"] for s in selected) == {0: 3, 1: 4, 2: 2, 3: 4, 4: 3}
    provenance = dict(
        runner_sha256="a" * 64,
        native_runner_sha256="b" * 64,
        versions=dict(torch="2", diffusers="1", safetensors="1"),
        revisions=dict(verl_omni="c", vllm_omni="d"),
        execution=cal._execution_config("cpu"),
    )
    rope = save_shard(tmp_path / "rope.safetensors", dict(cos=torch.ones(1), sin=torch.zeros(1)))
    manifest = dict(provenance, pilot=False, rope=rope, samples=samples)
    write_json(tmp_path / "samples.json", manifest)
    replay = dict(
        provenance,
        device="cpu",
        samples=sha256_file(tmp_path / "samples.json"),
        adapter=None,
        results=results,
    )
    replay_file = tmp_path / "replay.json"
    write_json(replay_file, replay)

    cal.limits(tmp_path, manifest, profile, fixture)
    output = tmp_path / "limits.json"
    report = json.loads(output.read_text())
    assert report["replay_sha256"] == sha256_file(replay_file)
    assert report["checks"] == {
        "p3-s0": "regression",
        "p9-s0": "holdout",
        "p9-s1": "holdout",
        "p10-s3": "holdout",
        "p10-s4": "holdout",
    }
    frozen = report["results"]["block"]["limits"]["output"]
    assert frozen["relative_l2"] == 0.25 and frozen["relative_l2_source"] == "p4-s0"
    assert frozen["max_abs_over_rms"] == 2 and frozen["max_abs_over_rms_source"] == "p8-s4"

    # Give each check a different failure so swapped results cannot pass.
    failures = {}
    for arm, runs in results.items():
        for i, (name, role) in enumerate(report["checks"].items()):
            errors = runs[name]["errors"]
            tensor, metric = sorted(errors)[i // 2], METRICS[i % 2]
            errors[tensor][metric] = 3.0
            failures[f"{arm} {role} {name}"] = [f"{tensor}.{metric}"]
    write_json(replay_file, replay)
    with pytest.raises(ValueError, match="exceeded"):
        cal.limits(tmp_path, manifest, profile, fixture)
    assert json.loads((tmp_path / "diagnostics.json").read_text())["exceeded"] == failures
    assert not output.exists() and not (tmp_path / "digests.json").exists()
