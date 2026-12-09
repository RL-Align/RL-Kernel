# SPDX-License-Identifier: Apache-2.0
"""Inspect exact Recipe geometry and reject unimplemented full-model launches."""

import argparse
import json
import shlex
from importlib.resources import files

CONFIG = "rl_engine.integrations.orchestrators.verl.verl_config"
PROFILES = tuple(f"{family}-{i}" for family in ("M2F", "M4") for i in range(1, 6))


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
    actor = profile["actor"]
    reasons = [
        "Original 43-layer sharded checkpoint is unsupported by the native single-file importer.",
        "Full-model hybrid capacity and strict TP/EP execution need AMD qualification.",
        "Official placement lacks attestation for every ordered Recipe rank/communicator map.",
        "20-step raw-logprob, effective GRPO update and IPC readback GPU regression is NOT_RUN.",
    ]
    if actor["ep"] == 8:
        reasons.append("Native packed engine and expert loader admit EP1/EP4 only; EP8 is BLOCKED.")
    if actor["pp"] != 2 or actor["expert_dp"] != 1:
        reasons.append(
            "Native EP4 engine requires PP2, dense DP4 and expert DP1; this layout is BLOCKED."
        )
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
        "dsv4_rocm_grpo",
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
        status="BLOCKED",
        command=shlex.join(args),
        argv=args,
        environment={"RLK_DSV4_PP_SPLIT": ",".join(map(str, actor["layer_split"]))},
        actor=actor,
        rollout=rollout,
        blockers=blockers(profile),
        note="Planning only. CPU geometry is not runtime placement or GPU acceptance.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = launch_plan(
        load_profile(args.profile),
        checkpoint=args.checkpoint,
        train=args.train,
        validation=args.validation,
    )
    print(json.dumps(plan, indent=2))
    # Never silently replace 43L, reduce precision, change rank maps, or fall back
    # to the Fork. Retain a useful inspectable command while the blockers remain.
    return 0 if args.dry_run else 2


if __name__ == "__main__":
    raise SystemExit(main())
