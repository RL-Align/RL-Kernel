# SPDX-License-Identifier: Apache-2.0
"""Launch the guarded M1F and M2F candidates through the pinned official verl trainer."""

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

from .runtime_versions import reviewed_commit

CONFIG = "rl_engine.integrations.orchestrators.verl.verl_config"
EXECUTABLE_PROFILES = ("M1F-1", "M1F-2", "M2F-1", "M2F-2", "M2F-3")
PROFILES = ("M1F-1", "M1F-2") + tuple(
    f"{family}-{i}" for family in ("M2F", "M4") for i in range(1, 6)
)


def load_profile(name):
    if name not in PROFILES:
        raise ValueError(f"unknown Recipe profile: {name}")
    return json.loads(files(CONFIG).joinpath("topologies", name.lower() + ".json").read_text())


def validate_geometry(profile):
    hardware, actor, rollout = (profile[k] for k in ("hardware", "actor", "rollout"))
    nodes, gpus = hardware["nodes"], hardware["gpus_per_node"]
    world = nodes * gpus
    expected = {(n, g) for n in range(nodes) for g in range(gpus)}
    if profile["model"]["original_layers"] != 43:
        raise ValueError("full original 43-layer model required")
    if (actor["tp"], actor["etp"], actor["cp"]) != (1, 1, 1):
        raise ValueError("Recipe actor requires TP=ETP=CP=1")
    if world != actor["pp"] * actor["dense_dp"] or actor["dense_dp"] != (
        actor["ep"] * actor["expert_dp"]
    ):
        raise ValueError("dense DP and expert DP disagree with physical ranks")
    if len(actor["layer_split"]) != actor["pp"] or sum(actor["layer_split"]) != 43:
        raise ValueError("Actor PP split must cover 43 original layers")
    if (rollout["ep"], rollout["dp"], rollout["pp"]) != (1, 1, 1):
        raise ValueError("Recipe has independent Rollout engines, each with EP=DP=PP=1")
    if world != rollout["instances"] * rollout["tp"]:
        raise ValueError("Rollout engines do not cover the allocated GPUs")
    for role, groups, count, size in (
        ("Actor", actor["stage_rank_map"], actor["pp"], actor["dense_dp"]),
        ("Rollout", rollout["engine_rank_map"], rollout["instances"], rollout["tp"]),
    ):
        flat = [tuple(pair) for group in groups for pair in group]
        if (
            len(groups) != count
            or any(len(group) != size for group in groups)
            or len(flat) != world
            or set(flat) != expected
        ):
            raise ValueError(f"{role}: missing, duplicate or invalid physical rank")
    return profile


def verify_rank_mapping(planned, observed):
    """Compare ordered physical ranks; callers must supply actual worker receipts."""
    if observed != planned:
        raise ValueError("actual ordered node/GPU rank mapping differs from Recipe")


def blockers(profile):
    if profile["name"] in EXECUTABLE_PROFILES:
        return []
    actor = profile["actor"]
    reasons = [
        "Only M1F-1/2 and M2F-1/2/3 have a Plugin runtime placement/residency and regression admission path.",  # noqa: E501
        "This topology needs independent AMD GPU qualification; no fallback is permitted.",
    ]
    if actor["pp"] != 2 or actor["dense_dp"] != actor["ep"] * actor["expert_dp"]:
        reasons.append("Native packed EP engine requires PP2 and dense DP = EP x expert DP.")
    if profile["name"].endswith(("-4", "-5")):
        reasons.append(
            "Cross-node TP/EP placement needs an official placement adapter and RCCL evidence."
        )
    return reasons


def launch_plan(profile, *, checkpoint, train, validation):
    validate_geometry(profile)
    actor, rollout, hardware = (profile[k] for k in ("actor", "rollout", "hardware"))
    args = [
        "python",
        "-m",
        "verl.trainer.main_ppo",
        "--config-path",
        "pkg://" + CONFIG,
        "--config-name",
        "dsv4_rocm_m2f1" if profile["name"] in EXECUTABLE_PROFILES else "dsv4_rocm_grpo",
    ]
    values = {
        "actor_rollout_ref.model.path": checkpoint,
        "data.train_files": [train],
        "data.val_files": [validation],
        "data.seed": profile["grpo"]["seed"],
        "trainer.nnodes": hardware["nodes"],
        "trainer.n_gpus_per_node": hardware["gpus_per_node"],
        "actor_rollout_ref.actor.megatron.pipeline_model_parallel_size": actor["pp"],
        "actor_rollout_ref.actor.megatron.expert_model_parallel_size": actor["ep"],
        "actor_rollout_ref.actor.megatron.expert_tensor_parallel_size": actor["etp"],
        "actor_rollout_ref.rollout.tensor_model_parallel_size": rollout["tp"],
        "actor_rollout_ref.rollout.pipeline_model_parallel_size": rollout["pp"],
        "actor_rollout_ref.rollout.data_parallel_size": rollout["dp"],
        "actor_rollout_ref.rollout.expert_parallel_size": rollout["ep"],
        "actor_rollout_ref.rollout.enforce_eager": hardware["architecture"] != "gfx950",
        "actor_rollout_ref.actor.megatron.seed": profile["grpo"]["seed"],
        "actor_rollout_ref.actor.data_loader_seed": profile["grpo"]["seed"],
        "actor_rollout_ref.rollout.seed": profile["grpo"]["seed"],
        "ray_kwargs.ray_init.runtime_env.env_vars.RLK_DSV4_PP_SPLIT": ",".join(
            map(str, actor["layer_split"])
        ),
    }
    args += [key + "=" + json.dumps(value, separators=(",", ":")) for key, value in values.items()]
    return dict(
        profile=profile["name"],
        status="BLOCKED" if blockers(profile) else "REQUIRES_RUNTIME_PREFLIGHT",
        command=shlex.join(args),
        argv=args,
        environment={"RLK_DSV4_PP_SPLIT": ",".join(map(str, actor["layer_split"]))},
        nodes=hardware["nodes"],
        actor=actor,
        rollout=rollout,
        blockers=blockers(profile),
        note="Planning only. CPU geometry is not runtime placement or GPU acceptance.",
    )


def m2f1_arguments(
    plan,
    *,
    node_ips,
    ray_address,
    output,
    steps,
    learning_rate,
    weight_decay,
    record_raw_data=False,
    per_request_seed=True,
    deterministic_batch_order=True,
    rl_kernel_commit=None,
    lr_decay_style=None,
    fixed_data_order=False,
):
    """The verl command line of one run.

    ``rl_kernel_commit`` defaults to the environment variable RL_KERNEL_COMMIT that the Recipe's run_plugin.sh requires.
    Both it and the metrics file are passed to Ray as resolved values: the verl pin does not resolve interpolations
    inside ``runtime_env.env_vars``, and a Ray cluster started elsewhere does not inherit this process's environment.
    """  # noqa: E501
    commit = reviewed_commit(
        os.environ.get("RL_KERNEL_COMMIT", "") if rl_kernel_commit is None else rl_kernel_commit
    )
    count = plan["nodes"]
    if len(node_ips) != count or len(set(node_ips)) != count or not all(node_ips):
        raise ValueError(f"supply {count} ordered, distinct Ray node IPs")
    if node_ips != sorted(node_ips):
        raise ValueError("node IP order must match official verl's lexicographic placement order")
    if steps < 3 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(
            "the Plugin regression requires at least three updates and a positive finite learning rate"  # noqa: E501
        )
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight decay must be finite and nonnegative")
    args = list(plan["argv"])
    args[6] = "dsv4_rocm_m2f1"
    values = {
        "ray_kwargs.ray_init.address": ray_address,
        "ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_NODE_IPS": ",".join(node_ips),
        "ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_PROFILE": plan["profile"],
        "ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_OUTPUT": str(output),
        "ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_PER_REQUEST_SEED": (
            "1" if per_request_seed else "0"
        ),
        "ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_DETERMINISTIC_ORDER": (
            "1" if deterministic_batch_order else "0"
        ),
        "ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_RECORD": (
            "1" if record_raw_data else "0"
        ),
        "ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_COMMIT": commit,
        "ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH": str(
            output / "metrics.jsonl"
        ),
        "trainer.default_local_dir": str(output / "trainer"),
        "trainer.total_training_steps": steps,
        "actor_rollout_ref.actor.optim.lr": learning_rate,
        "actor_rollout_ref.actor.optim.weight_decay": weight_decay,
    }
    if lr_decay_style is not None:
        values["actor_rollout_ref.actor.optim.lr_decay_style"] = lr_decay_style
    if fixed_data_order:
        values["data.shuffle"] = False
    if deterministic_batch_order:
        # verl imports the sampler module in the driver with importlib (pkg:// form); it orders the batch by data.  # noqa: E501
        values["trainer.v1.sampler.custom_sampler.path"] = (
            "pkg://rl_engine.integrations.orchestrators.verl.ordered_replay_buffer"
        )
        values["trainer.v1.sampler.custom_sampler.name"] = "OrderedReplayBuffer"
    if record_raw_data or per_request_seed:
        # With both off the official AgentLoopManagerTQ runs.
        values["+actor_rollout_ref.rollout.agent.agent_loop_manager_class"] = (
            "rl_engine.integrations.orchestrators.verl.recording."
            + ("RecordingAgentLoopManager" if record_raw_data else "SeededAgentLoopManager")
        )
    return args + [key + "=" + json.dumps(value) for key, value in values.items()]


def checkpoint_identity(checkpoint, sources_lock, checkpoint_lock):
    """What the run record says about the checkpoint, each value with the file it was read from.

    The revision is read from the recipe's sources lock (key model.revision). The checkpoint lock is
    recorded in full per shard with the sha256 of the lock file itself. Nothing here compares
    the local shards with the Hugging Face listing; the record only states what the two lock files say.
    """  # noqa: E501
    sources_path, lock_path = Path(sources_lock), Path(checkpoint_lock)
    sources = json.loads(sources_path.read_text())["model"]
    lock = json.loads(lock_path.read_text())
    if Path(lock["model_directory"]) != Path(checkpoint):
        raise ValueError("checkpoint lock describes a different model directory than --checkpoint")
    return dict(
        huggingface_repo=sources["repo"],
        huggingface_revision=sources["revision"],
        revision_source=dict(
            file=str(sources_path), key="model.revision", file_sha256=_file_sha256(sources_path)
        ),
        checkpoint_lock=dict(
            file=str(lock_path),
            file_sha256=_file_sha256(lock_path),
            model_directory=lock["model_directory"],
            index_sha256=lock["index_sha256"],
            shards=lock["shards"],
            snapshot_identity=lock["snapshot_identity"],
            safetensors_sha256=lock["safetensors_sha256"],
            safetensors_bytes=lock["safetensors_bytes"],
        ),
    )


def _file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime_preflight(profile, checkpoint, train, validation, node_ips, ray_address):
    from .runtime_versions import runtime_identity

    runtime = runtime_identity(profile)
    model = Path(checkpoint)
    config = json.loads((model / "config.json").read_text())
    if config.get("num_hidden_layers") != 43:
        raise ValueError("the Plugin regression must use the original complete 43-layer checkpoint")
    assets = {}
    for path in (train, validation):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        with Path(path).open("rb") as stream:
            assets[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    for path in model.glob("*token*"):
        if path.is_file():
            with path.open("rb") as stream:
                assets[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    from contextlib import ExitStack

    from rl_engine.integrations.common.original_checkpoint import OriginalCheckpointSource

    with ExitStack() as stack:
        source = OriginalCheckpointSource(model, stack)
        if not all(
            name in source.keys()
            for name in ("embed.weight", "head.weight", "layers.42.attn.wq_a.weight")
        ):
            raise ValueError("checkpoint does not expose original DSV4 tensor names")
    import ray

    ray.init(address=ray_address, ignore_reinit_error=True)
    live = {node["NodeManagerAddress"]: node for node in ray.nodes() if node["Alive"]}
    gpu_nodes = {ip for ip, node in live.items() if node["Resources"].get("GPU", 0) > 0}
    if gpu_nodes != set(node_ips):
        raise ValueError(
            "the Plugin regression requires a dedicated Ray cluster with exactly the selected GPU nodes"  # noqa: E501
        )
    if any(ip not in live or live[ip]["Resources"].get("GPU", 0) != 8 for ip in node_ips):
        raise ValueError("each selected live Ray node must expose exactly eight allocated GPUs")
    # Actual physical mapping is attested by the Engine before model allocation,
    # and by every vLLM worker before admission. Ray retains all scheduling.
    ray.shutdown()
    return dict(
        runtime=runtime,
        asset_sha256=assets,
        runtime_image_digest=os.environ.get("RUNTIME_IMAGE_DIGEST", "UNRECORDED"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument(
        "--sources-lock",
        help="recipe sources.lock.json (model.revision); with --checkpoint-lock the run record carries the "  # noqa: E501
        "checkpoint identity, and the lock must describe --checkpoint",
    )
    parser.add_argument("--checkpoint-lock", help="checkpoint.lock.json of the local checkpoint")
    parser.add_argument(
        "--record-raw-data",
        action="store_true",
        help="debug run: write raw samples, micro-batch tensors and losses, grad norm, timers and HBM "  # noqa: E501
        "samples; its step time is not a performance result",
    )
    parser.add_argument(
        "--no-per-request-seed",
        action="store_true",
        help="leave sampling_params as official verl builds them; the default seeds "
        "every request from a hash of its dataset index and replicate number",
    )
    parser.add_argument(
        "--no-deterministic-batch-order",
        action="store_true",
        help="keep verl's batch order (sample completion order); the default orders the batch by dataset "  # noqa: E501
        "index in the replay buffer and the micro-batches of each rank by token rows",
    )
    parser.add_argument(
        "--lr-decay-style",
        choices=("constant", "linear"),
        help="learning-rate decay of the actor optimizer; the config's own value (constant) applies when absent. "  # noqa: E501
        "The Recipe fixes learning rate and weight decay but not the decay, so a run that must match another "  # noqa: E501
        "optimizer states it here",
    )
    parser.add_argument(
        "--fixed-data-order",
        action="store_true",
        help="data.shuffle=false: the dataloader yields the parquet rows in file order; the default keeps verl's "  # noqa: E501
        "shuffle. A run that must see the same prompts as another run states it here",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--node-ips")
    parser.add_argument("--ray-address")
    parser.add_argument("--output")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    args = parser.parse_args()
    plan = launch_plan(
        load_profile(args.profile),
        checkpoint=args.checkpoint,
        train=args.train,
        validation=args.validation,
    )
    if plan["blockers"]:
        print(json.dumps(plan, indent=2))
        return 0 if args.dry_run else 2
    complete = all(
        value is not None
        for value in (
            args.node_ips,
            args.ray_address,
            args.output,
            args.learning_rate,
            args.weight_decay,
        )
    )
    if (args.sources_lock is None) != (args.checkpoint_lock is None):
        parser.error("--sources-lock and --checkpoint-lock are given together or not at all")
    if args.dry_run and not complete:
        print(json.dumps(plan, indent=2))
        return 0
    if not complete:
        parser.error(
            "execution requires node IPs, Ray address, fresh output, learning rate and weight decay"
        )
    output = Path(args.output)
    if not output.is_absolute() or (not args.dry_run and output.exists()):
        raise ValueError("output must be a new absolute shared run directory")
    command = m2f1_arguments(
        plan,
        node_ips=args.node_ips.split(","),
        ray_address=args.ray_address,
        output=output,
        steps=args.steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        record_raw_data=args.record_raw_data,
        per_request_seed=not args.no_per_request_seed,
        deterministic_batch_order=not args.no_deterministic_batch_order,
        lr_decay_style=args.lr_decay_style,
        fixed_data_order=args.fixed_data_order,
    )
    if args.dry_run:
        plan.update(argv=command, command=shlex.join(command))
        print(json.dumps(plan, indent=2))
        return 0
    runtime = runtime_preflight(
        load_profile(args.profile),
        args.checkpoint,
        args.train,
        args.validation,
        args.node_ips.split(","),
        args.ray_address,
    )
    identity = (
        None
        if args.sources_lock is None
        else checkpoint_identity(args.checkpoint, args.sources_lock, args.checkpoint_lock)
    )
    output.mkdir(parents=True)
    (output / "launch.json").write_text(
        json.dumps(
            dict(
                profile=args.profile,
                record_raw_data=args.record_raw_data,
                per_request_seed=not args.no_per_request_seed,
                deterministic_batch_order=not args.no_deterministic_batch_order,
                lr_decay_style=args.lr_decay_style,
                fixed_data_order=args.fixed_data_order,
                argv=command,
                runtime=runtime,
                checkpoint_identity=identity,
                steps=args.steps,
                node_ips=args.node_ips.split(","),
            ),
            indent=2,
        )
    )
    environment = dict(os.environ, **plan["environment"])
    command[0] = sys.executable
    result = subprocess.run(command, env=environment)
    from .generated_batches import assemble_generated_batches

    if args.record_raw_data:
        assemble_generated_batches(output, engines=plan["rollout"]["instances"])
    if result.returncode == 0:
        from .m2f1_report import verify_run

        (output / "qualification.json").write_text(json.dumps(verify_run(output), indent=2))
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
