# SPDX-License-Identifier: Apache-2.0
"""Single-node, TP=CP=PP=1 Qwen3-8B V0/update/V1 consistency check."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch

from .ascend_qwen3_8b import DEFAULT_CONFIG_DIR, load_profile, validate_paired_profiles


def paired_config():
    config = json.loads((DEFAULT_CONFIG_DIR / "qwen3-8b-consistency.json").read_text())
    native, strict = [
        load_profile(DEFAULT_CONFIG_DIR / config["roles"][role]) for role in ("native", "rl_kernel")
    ]
    validate_paired_profiles(native, strict)
    if config["pair_id"] != native["pair"]["pair_id"]:
        raise ValueError("profile identity differs from the reference pair")
    prompt = config["prompt"]
    if not prompt or any(
        type(x) is not int or not 0 <= x < native["model"]["vocab_size"] for x in prompt
    ):
        raise ValueError("invalid prompt")
    if type(config["tokens"]) is not int or not 1 <= config["tokens"] <= 128 - len(prompt):
        raise ValueError("invalid generation length")
    if not 0 < config["learning_rate"] < math.inf:
        raise ValueError("expected a finite positive learning rate")
    return config


def digest(weight):
    return hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def compare(rows, actor):
    if not rows or len(rows) != len(actor):
        raise ValueError("empty or incomplete replay")
    observed = torch.tensor([r["logp"] for r in rows], dtype=torch.float32)
    replay = torch.tensor(actor, dtype=torch.float32)
    if observed.shape != replay.shape or not (
        observed.isfinite().all() and replay.isfinite().all()
    ):
        raise ValueError("invalid replay shape or non-finite logprobs")
    different = observed.view(torch.int32) != replay.view(torch.int32)
    first = int(different.nonzero()[0].item()) if different.any() else None
    return {
        "valid_tokens": len(rows),
        "bit_mismatches": int(different.sum()),
        "max_abs_diff": float((observed - replay).abs().max()),
        "first_difference": first,
    }


def worker(model, *, role, phase, path=None):
    from .dense_operators import bind_prefill

    norm = model.model.norm.weight
    if norm.device.type != "npu" or len(model.model.layers) != 36:
        raise RuntimeError("expected full Qwen3-8B on Ascend")
    if phase == "v0":
        if role == "rl_kernel":
            bind_prefill(model)
    else:
        from safetensors.torch import load_file

        if model.dense_version != "v0":
            raise RuntimeError("invalid rollout update order")
        with torch.no_grad():
            norm.copy_(load_file(path)["model.norm.weight"])
    model.dense_version = phase
    return {
        "version": phase,
        "weight": digest(norm),
        "device": str(norm.device),
        "backend": type(model).__name__,
    }


def read_worker(model):
    return (
        model.dense_version,
        digest(model.model.norm.weight),
        getattr(model, "dense_head_calls", 0),
    )


def check_ack(acks, phase, expected):
    if len(acks) != 1 or acks[0]["version"] != phase or acks[0]["weight"] != expected:
        raise RuntimeError(f"missing or stale worker acknowledgement for {phase}")


def generate(engine, params, prompt, count, seen):
    rows = []
    prefix = list(prompt)
    for _ in range(count):
        (result,) = engine.generate([{"prompt_token_ids": prefix.copy()}], params, use_tqdm=False)
        (output,) = result.outputs
        if not result.finished or result.request_id in seen or result.prompt_token_ids != prefix:
            raise RuntimeError("stale, unfinished or mismatched rollout request")
        seen.add(result.request_id)
        (target,) = output.token_ids
        rows.append(
            {
                "request_id": result.request_id,
                "prefix": prefix.copy(),
                "target": target,
                "logp": output.logprobs[0][target].logprob,
            }
        )
        prefix.append(target)
    return rows


def run(engine, params, config, directory, report, actor_python, actor_path):
    role = config["role"]
    seen = set()
    expected = None
    for phase in ("v0", "v1"):
        if engine.llm_engine.has_unfinished_requests():
            raise RuntimeError("in-flight requests at weight boundary")
        if phase == "v1" and not engine.reset_prefix_cache():
            raise RuntimeError("failed to reset prefix cache")
        acks = engine.apply_model(
            partial(worker, role=role, phase=phase, path=str(directory / "v1.safetensors"))
        )
        if not acks:
            raise RuntimeError("no rollout worker acknowledged model installation")
        if phase == "v0":
            expected = acks[0]["weight"]
        check_ack(acks, phase, expected)
        entry = {"workers": acks, "prefix_cache_reset": phase == "v1", "inflight_at_boundary": 0}
        report["phases"][phase] = entry
        rows = generate(engine, params, config["prompt"], config["tokens"], seen)
        entry["rows"] = rows
        (state,) = engine.apply_model(read_worker)
        if state[0] != phase or state[1] != expected:
            raise RuntimeError("worker changed during rollout")
        if role == "rl_kernel" and state[2] != len(seen):
            raise RuntimeError("RL-Kernel head did not run once per token")
        # Never expose rollout probabilities to the independently loaded actor.
        request = {
            **config,
            "weight": expected,
            "rows": [{"prefix": r["prefix"], "target": r["target"]} for r in rows],
        }
        entry["verified_head_calls"] = state[2] if role == "rl_kernel" else None
        (directory / f"{phase}.json").write_text(json.dumps(request, allow_nan=False))
        env = os.environ.copy()
        if actor_path:
            env["PYTHONPATH"] = os.pathsep.join([actor_path, env.get("PYTHONPATH", "")])
        subprocess.run(
            [
                actor_python,
                "-m",
                "rl_engine.integrations.orchestrators.verl.dense_actor",
                str(directory),
                phase,
            ],
            env=env,
            check=True,
        )
        actor = json.loads((directory / f"{phase}-actor.json").read_text())
        if actor["phase"] != phase or actor["weight"] != expected:
            raise RuntimeError("stale actor replay")
        entry["actor"] = actor
        entry.update(compare(rows, actor["logprobs"]))
        if phase == "v0":
            if actor["updated_weight"] == expected:
                raise RuntimeError("unchanged weights")
            expected = actor["updated_weight"]
    report["bit_mismatches"] = sum(x["bit_mismatches"] for x in report["phases"].values())
    report["passed"] = report["bit_mismatches"] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--role", choices=("native", "rl_kernel"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--actor-python", default=sys.executable)
    parser.add_argument("--actor-path", default=None)
    args = parser.parse_args()
    config = {
        **paired_config(),
        "role": args.role,
        "checkpoint": str(args.checkpoint.resolve()),
        "sampling": "greedy, raw FP32 logprobs",
        "mask": "all valid, causal",
        "positions": "zero-based contiguous",
        "trainable": "model.norm.weight",
        "optimizer": "SGD",
        "cache": "full prefix per request, prefix caching disabled",
    }
    sources = [
        Path(__file__).with_name(name)
        for name in ("dense_consistency.py", "dense_actor.py", "dense_operators.py")
    ]
    sources.append(DEFAULT_CONFIG_DIR / "qwen3-8b-consistency.json")
    sources.extend(DEFAULT_CONFIG_DIR / name for name in config["roles"].values())
    report = {
        "schema": "qwen3_dense.v0_v1.v1",
        "config": config,
        "phases": {},
        "passed": False,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "command": [
            "python",
            "-m",
            "rl_engine.integrations.orchestrators.verl.dense_consistency",
            *sys.argv[1:],
        ],
        "topology": {"nodes": 1, "tp": 1, "cp": 1, "pp": 1, "workers": 1},
        "untested": ["cached decode", "multi-worker", "full-parameter update", "PPO"],
    }
    try:
        from rl_engine.models.qwen3.reference import verify_hf_weight_snapshot
        from rl_engine.models.qwen3.spec import Qwen3DenseSpec

        spec = Qwen3DenseSpec.from_manifest()
        verify_hf_weight_snapshot(spec, args.checkpoint)
        report.update(
            model=spec.model_id, snapshot=spec.weight_content_hash, model_revision=spec.revision
        )
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM, SamplingParams

        engine = LLM(
            model=config["checkpoint"],
            dtype="bfloat16",
            max_model_len=128,
            max_num_seqs=1,
            max_num_batched_tokens=128,
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            gpu_memory_utilization=0.48,
            skip_tokenizer_init=True,
            logprobs_mode="raw_logprobs",
            generation_config="vllm",
            seed=config["seed"],
        )
        report.update(
            chip=torch.npu.get_device_name(0),
            cann=torch.version.cann,
            software={n: version(n) for n in ("torch", "torch_npu", "vllm", "vllm-ascend")},
        )
        params = SamplingParams(temperature=0, max_tokens=1, logprobs=1, detokenize=False)
        with tempfile.TemporaryDirectory() as tmp:
            run(engine, params, config, Path(tmp), report, args.actor_python, args.actor_path)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
