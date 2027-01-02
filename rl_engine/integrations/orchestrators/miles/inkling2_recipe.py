# SPDX-License-Identifier: Apache-2.0
"""INK-75: pinned, preconverted checkpoint GRPO launch planning."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from rl_engine.integrations.common import inkling2_strict_env as strict_env

MILES_REVISION = "1e1d3fe833fcd79c072c35149a56937536492559"
RECIPE_SCRIPT = "scripts/run_inkling2_mini.py"
# The recipe turns the prefix cache off, so Miles' default cache-aware policy finds no
# cache hits and can overload one engine, up to the memory limit of its GPU.
ROUTER_POLICY = "round_robin"
# Do not invoke the upstream prepare() path: it downloads an unpinned revision.
# CUDA native and strict both run this entry with the same arguments; strict
# differs only in the RL_KERNEL_INKLING2_* environment (inkling2_strict_env).
NATIVE_ENTRY = (
    "import sys; from scripts.run_inkling2_mini import ScriptArgs, execute; "
    "execute(ScriptArgs(num_nodes=1, num_gpus_per_node=int(sys.argv[1]), "
    "num_rollout=int(sys.argv[2]), model_dir=sys.argv[3], data_dir=sys.argv[4], "
    "output_dir=sys.argv[5], extra_args=' '.join(sys.argv[6:])))"
)


def plan(
    miles_root,
    model_dir,
    data_dir,
    output_dir,
    *,
    platform,
    mode,
    steps,
    gpus=8,
    ep=None,
    qualified_entry=None,
    readback_dir=None,
    arith=None,
):
    """Return cwd, argv, the added environment and the manifest of one arm.

    ``ep`` is the expert parallel degree; the default is the recipe's own, one
    expert group over all GPUs. A smaller degree is passed to the CUDA recipe as
    one extra argument and leaves ``gpus // ep`` replicas of every expert.

    CUDA: both modes run the pinned upstream recipe script with ``ROUTER_POLICY``
    as an extra argument (same argv, same ``recipe_sha256``); strict only adds
    the strict worker environment, which ``launch`` records in ``run.json``. ROCm
    still needs a separately qualified worker launcher because the upstream recipe
    hardcodes FA4; it consumes this same explicit manifest.
    """
    if platform not in ("cuda", "rocm") or mode not in ("native", "strict"):
        raise ValueError("unknown platform or execution mode")
    if steps not in (1, 10, 100, 200) or gpus not in (2, 4, 8):
        raise ValueError("unsupported rollout count or GPU count")
    ep = gpus if ep is None else ep
    if ep not in (2, 4, 8) or gpus % ep:
        raise ValueError("the expert parallel degree must divide the GPU count")
    if platform == "rocm" and ep != gpus:
        raise ValueError("the ROCm worker is qualified with one expert group over all GPUs")
    root = Path(miles_root).resolve()
    model_dir, data_dir, output_dir = map(
        lambda p: Path(p).resolve(), (model_dir, data_dir, output_dir)
    )
    cuda = platform == "cuda"
    if cuda and gpus != 8:
        raise ValueError("the pinned CUDA recipe uses eight GPUs")
    if cuda and qualified_entry is not None:
        raise ValueError("CUDA arms run the pinned recipe; strict is set by environment only")
    if not cuda and qualified_entry is None:
        raise RuntimeError("a qualified ROCm worker entry is required")
    env: dict[str, str] = {}
    if cuda and mode == "strict":
        env = strict_env.strict_launch_env(
            readback_dir=Path(readback_dir or output_dir / "readback"), arith_version=arith
        )
    spec = dict(
        platform=platform,
        mode=mode,
        steps=steps,
        gpus=gpus,
        checkpoint=str(model_dir / "Inkling-2-Mini-bf16"),
        dataset=str(data_dir / "dapo-math-17k/dapo-math-17k.jsonl"),
        output_dir=str(output_dir),
        miles_revision=MILES_REVISION,
        precision="bf16-dequant",
        algorithm="grpo",
        ep=ep,
        rollout_tp=1,
        router_policy=ROUTER_POLICY,
        prompts=32,
        samples=8,
        response_length=4096,
        sequence_length=6144,
        temperature=1.0,
        optimizer="adam",
        lr=1e-6,
        global_batch=256,
        micro_batch=1,
        kl_coef=0.0,
        entropy_coef=0.0,
        eps_clip=0.2,
        eps_clip_high=0.28,
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.98,
        recipe_script=RECIPE_SCRIPT,
        arith=env.get(strict_env.ARITH),
        environment=dict(env),
    )
    if cuda:
        argv = [
            sys.executable,
            "-c",
            NATIVE_ENTRY,
            str(gpus),
            str(steps),
            str(model_dir),
            str(data_dir),
            str(output_dir),
            "--sglang-router-policy",
            ROUTER_POLICY,
        ]
        if ep != gpus:
            argv += ["--expert-model-parallel-size", str(ep)]
    else:
        entry = Path(qualified_entry).resolve()
        argv = [sys.executable, str(entry), "--manifest", str(output_dir / "run.json")]
    return {"cwd": str(root), "argv": argv, "env": env, "manifest": spec}


def launch_environment(added: dict, base=None) -> dict:
    """``base`` without inherited strict variables, plus ``added``; PYTHONPATH is prepended."""
    base = dict(os.environ if base is None else base)
    for key in list(base):
        if key.startswith(strict_env.PREFIX):
            del base[key]
    out = {**base, **added}
    if "PYTHONPATH" in added and base.get("PYTHONPATH"):
        out["PYTHONPATH"] = os.pathsep.join((added["PYTHONPATH"], base["PYTHONPATH"]))
    return out


def launch(run):
    root = run["cwd"]
    revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if revision != MILES_REVISION:
        raise RuntimeError("Miles revision mismatch")
    if subprocess.check_output(
        ["git", "-C", root, "status", "--porcelain", "-uno"], text=True
    ).strip():
        raise RuntimeError("Miles checkout has tracked modifications")
    spec = run["manifest"]
    import torch

    actual = "rocm" if torch.version.hip is not None else "cuda"
    if not torch.cuda.is_available() or actual != spec["platform"]:
        raise RuntimeError("actual GPU platform mismatch")
    if torch.cuda.device_count() < spec["gpus"]:
        raise RuntimeError("insufficient visible GPUs")
    for rank in range(spec["gpus"]):
        props = torch.cuda.get_device_properties(rank)
        if actual == "rocm" and props.gcnArchName.split(":")[0] != "gfx950":
            raise RuntimeError("initial ROCm recipe requires gfx950")
        if actual == "cuda" and "B200" not in props.name:
            raise RuntimeError("the CUDA recipe requires B200")
    checkpoint = Path(spec["checkpoint"])
    for name in ("model.safetensors.index.json", "config.json", "hf_quant_config.json"):
        if not (checkpoint / name).is_file():
            raise RuntimeError(f"missing preconverted checkpoint file: {name}")
    quant = json.loads((checkpoint / "hf_quant_config.json").read_text())
    if any(g["compute_dtype"] in ("nvfp4", "mxfp8") for g in quant["model"]["parameter_groups"]):
        raise RuntimeError("expected BF16-dequant sidecar")
    if not Path(spec["dataset"]).is_file():
        raise RuntimeError("missing prepared dataset")
    env = launch_environment(run.get("env", {}))
    if spec["mode"] == "strict" and not strict_env.strict_enabled(env):
        raise RuntimeError("strict arm without the strict worker environment")
    recipe = Path(root) / spec["recipe_script"]
    record = {
        **spec,
        "recipe_sha256": hashlib.sha256(recipe.read_bytes()).hexdigest(),
        "environment": {**strict_env.recorded(env), **{"PYTHONPATH": env.get("PYTHONPATH", "")}},
    }
    out = Path(spec["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    subprocess.run(run["argv"], cwd=root, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("miles-root", "model-dir", "data-dir", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--platform", choices=("cuda", "rocm"), required=True)
    parser.add_argument("--mode", choices=("native", "strict"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--ep", type=int, help="expert parallel degree (default: --gpus)")
    parser.add_argument("--qualified-entry", help="ROCm only")
    parser.add_argument("--readback-dir", help="CUDA strict: provenance directory")
    parser.add_argument("--arith", choices=tuple(strict_env.ARITH_BACKENDS), help="CUDA strict")
    parser.add_argument("--execute", action="store_true")
    args = vars(parser.parse_args())
    execute = args.pop("execute")
    run = plan(**args)
    if execute:
        launch(run)
    else:
        print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
