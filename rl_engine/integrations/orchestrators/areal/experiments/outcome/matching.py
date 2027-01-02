# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Check that two runs of a comparison differ only in their arm.

The protocol (``controls.matched``) requires the arms of a comparison to share checkpoint,
data, reward and grader, algorithm and hyperparameters, sampling, optimizer, effective
batch, staleness setting, hardware and layout, software revisions and CUDA graph mode.
This module compares what two run directories record (``run_spec.json``, ``launch/
config.yaml``, ``revisions.json``) plus fingerprints of the data and of the code that decides
any of those, key by key. Every key must match except:

- **arm-only keys**: the arm itself (``arm``, ``arm.json`` except its ``launcher``), the protocol's
  ``arms.<arm>.areal_overrides`` keys whose values differ between the two arms, and the
  launcher's per-arm worker environment and command (``*.scheduling_spec.*.cmd`` /
  ``env_vars``) except the vLLM server arguments, which carry the CUDA graph mode;
- **run-local keys**: run id, trial name and the run's own output paths;
- **allowed revision keys** named by the caller (e.g. the RL-Kernel commit of a handoff tree
  that only adds files; the code fingerprints and ``_C`` hash must still match).

Every compared key is assigned to one protocol control, so the result reads as the
protocol's list; keys no rule names go to ``other`` and must match too.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.matching \\
        --reference RUN_B0 --candidate RUN_B1 [--allow-revision-key KEY ...] [--out FILE]

A run directory written by ``run_arm --dry-run`` works as the candidate, so the check runs
before a launch (``pilot_a.py``) as well as after it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome.spec import REPO_ROOT
from rl_engine.integrations.orchestrators.areal.experiments.protocol import ARM_ONLY_KEYS

SCHEMA = "rlkernel.areal.outcome.matching.v1"
CONTROLS = (
    "checkpoint", "data_order_and_split", "reward_and_grader", "algorithm_and_hyperparameters",
    "rollout_and_eval_sampling", "optimizer", "effective_batch", "staleness_setting",
    "hardware_and_layout", "software_revisions", "cuda_graph_mode", "protocol", "other",
)  # fmt: skip
# (source, dotted-key prefix) -> control; the longest matching prefix wins.
RULES: dict[tuple[str, str], str] = {
    ("spec", "model"): "checkpoint",
    ("spec", "model_name"): "checkpoint",
    ("config", "actor.path"): "checkpoint",
    ("config", "actor.dtype"): "checkpoint",
    ("revisions", "model"): "checkpoint",
    ("spec", "train_data"): "data_order_and_split",
    ("spec", "seed"): "data_order_and_split",
    ("spec", "max_prompt_length"): "data_order_and_split",
    ("config", "train_dataset"): "data_order_and_split",
    ("config", "valid_dataset"): "data_order_and_split",
    ("config", "seed"): "data_order_and_split",
    ("config", "vllm.seed"): "data_order_and_split",
    ("data", ""): "data_order_and_split",
    ("code", "grader"): "reward_and_grader",
    ("code", "train_dapo"): "reward_and_grader",
    ("code", "eval_heldout"): "reward_and_grader",
    ("code", "prepare_data"): "data_order_and_split",
    ("config", "actor.overlong"): "reward_and_grader",
    ("config", "actor.reward_norm"): "reward_and_grader",
    ("config", "actor"): "algorithm_and_hyperparameters",
    ("config", "total_train_steps"): "algorithm_and_hyperparameters",
    ("config", "total_train_epochs"): "algorithm_and_hyperparameters",
    ("spec", "steps"): "algorithm_and_hyperparameters",
    ("spec", "config_overrides"): "algorithm_and_hyperparameters",
    ("spec", "lm_head_chunk_size"): "algorithm_and_hyperparameters",
    ("config", "gconfig"): "rollout_and_eval_sampling",
    ("spec", "temperature"): "rollout_and_eval_sampling",
    ("spec", "top_p"): "rollout_and_eval_sampling",
    ("spec", "max_new_tokens"): "rollout_and_eval_sampling",
    ("config", "actor.optimizer"): "optimizer",
    ("spec", "batch_size"): "effective_batch",
    ("spec", "n_samples"): "effective_batch",
    ("spec", "max_tokens_per_mb"): "effective_batch",
    ("config", "actor.ppo_n_minibatches"): "effective_batch",
    ("config", "actor.mb_spec"): "effective_batch",
    ("config", "train_dataset.batch_size"): "effective_batch",
    ("config", "gconfig.n_samples"): "effective_batch",
    ("spec", "max_offpolicyness"): "staleness_setting",
    ("spec", "mode"): "staleness_setting",
    ("config", "rollout.max_head_offpolicyness"): "staleness_setting",
    ("spec", "n_nodes"): "hardware_and_layout",
    ("spec", "n_gpus_per_node"): "hardware_and_layout",
    ("spec", "n_gpus"): "hardware_and_layout",
    ("spec", "train_tp"): "hardware_and_layout",
    ("spec", "train_cp"): "hardware_and_layout",
    ("spec", "rollout_tp"): "hardware_and_layout",
    ("spec", "rollout_dp"): "hardware_and_layout",
    ("spec", "scheduler"): "hardware_and_layout",
    ("config", "cluster"): "hardware_and_layout",
    ("config", "scheduler"): "hardware_and_layout",
    ("config", "actor.backend"): "hardware_and_layout",
    ("config", "actor.scheduling_spec"): "hardware_and_layout",
    ("config", "rollout.scheduling_spec"): "hardware_and_layout",
    ("config", "rollout.backend"): "hardware_and_layout",
    ("revisions", "gpus"): "hardware_and_layout",
    ("revisions", ""): "software_revisions",
    ("code", ""): "software_revisions",
    ("spec", "vllm_execution"): "cuda_graph_mode",
    ("spec", "max_num_seqs"): "cuda_graph_mode",
    ("config", "vllm"): "cuda_graph_mode",
    ("env", "RL_KERNEL_AREAL_VLLM_SERVER_ARGS"): "cuda_graph_mode",
    ("spec", "protocol"): "protocol",
    ("spec", "protocol_id"): "protocol",
    ("spec", "protocol_version"): "protocol",
    ("spec", "phase"): "protocol",
    ("spec", "baseline_id"): "protocol",
    ("spec", "deviations_from_protocol"): "protocol",
    ("code", "protocol"): "protocol",
    ("arm", "launcher"): "software_revisions",
}
# Never compared: they name the run, not its settings.
RUN_LOCAL = {
    "spec": ("run_id",),
    "config": (
        "trial_name", "cluster.fileroot", "cluster.name_resolve.nfs_record_root",
        "stats_logger.fileroot",
    ),
    "revisions": ("schema", "created", "gpus.visible"),
}  # fmt: skip
# Worker environment that names the run's own files.
RUN_LOCAL_ENV = (
    "RL_KERNEL_AREAL_STATS_JSONL", "RL_KERNEL_READBACK_DIR", "RL_KERNEL_AREAL_PROFILE_DIR",
)  # fmt: skip
# Worker environment that is a matched control even though it sits in the per-arm blocks;
# compared in each block that sets it.
MATCHED_ENV = ("RL_KERNEL_AREAL_VLLM_SERVER_ARGS",)
ARM_KEYS_SPEC = ("arm",)
# What AReaL's numerics-backend hook loads is the arm itself; recorded with the arm-only values.
ARM_KEYS_CONFIG = ("actor.megatron.numerics_backend", "actor.megatron.numerics_options")
SCHEDULING_BLOCKS = ("actor.scheduling_spec", "rollout.scheduling_spec")

# Files that decide data, reward, grading, evaluation, the protocol and the launch, relative
# to the repository root; hashed per tree (``code_fingerprint``).
OUTCOME = "rl_engine/integrations/orchestrators/areal/experiments/outcome"
CODE_FILES = {
    "protocol.yaml": "configs/integrations/orchestrators/areal/protocol_v0.yaml",
    "protocol.module": "rl_engine/integrations/orchestrators/areal/experiments/protocol.py",
    "software.baseline": "configs/integrations/orchestrators/areal/baseline_v0.yaml",
    "grader": f"{OUTCOME}/grader.py",
    "train_dapo": f"{OUTCOME}/train_dapo.py",
    "eval_heldout": f"{OUTCOME}/eval_heldout.py",
    "prepare_data": f"{OUTCOME}/prepare_data.py",
    "software.capture": f"{OUTCOME}/capture.py",
    "software.launcher": f"{OUTCOME}/launcher.py",
    "software.run_arm": f"{OUTCOME}/run_arm.py",
    "software.spec": f"{OUTCOME}/spec.py",
    "software.arms": f"{OUTCOME}/arms.py",
}
# Kernel and runtime code (directories): the round-1 code every pilot-a arm runs.
CODE_DIRS = {
    "software.csrc": "csrc",
    "software.backends": "rl_engine/backends",
    "software.engines": "rl_engine/integrations/engines",
    "software.common": "rl_engine/integrations/common",
    "software.distributed": "rl_engine/distributed",
    "software.prototype": "rl_engine/integrations/orchestrators/areal",
}
CODE_SUFFIXES = (".py", ".cu", ".cuh", ".cpp", ".h", ".hpp", ".yaml", ".sh")


# --------------------------------------------------------------------------- inputs


def flatten(payload: Any, prefix: str = "") -> dict[str, Any]:
    """Dotted keys for nested mappings and lists (``a.0.b``); leaves as they are."""

    flat: dict[str, Any] = {}
    if isinstance(payload, Mapping):
        if not payload and prefix:
            flat[prefix] = {}
        for key, value in payload.items():
            flat.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    elif (
        isinstance(payload, list)
        and payload
        and any(isinstance(v, (Mapping, list)) for v in payload)
    ):
        for index, value in enumerate(payload):
            flat.update(flatten(value, f"{prefix}.{index}" if prefix else str(index)))
    else:
        flat[prefix] = payload
    return flat


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dir_digest(root: Path) -> str | None:
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    count = 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if (
            not path.is_file()
            or path.suffix not in CODE_SUFFIXES
            or "__pycache__" in rel
            or rel.startswith("experiments/")  # the outcome package, hashed file by file
        ):
            continue
        digest.update(rel.encode() + b"\0" + _sha256(path).encode() + b"\n")
        count += 1
    return f"{digest.hexdigest()[:16]}:{count}"


def code_fingerprint(tree: str | Path) -> dict[str, str | None]:
    """sha256 (16 hex) of each decisive file and a digest per kernel/runtime directory."""

    root = Path(tree)
    out: dict[str, str | None] = {}
    for name, rel in CODE_FILES.items():
        path = root / rel
        out[name] = _sha256(path)[:16] if path.is_file() else None
    for name, rel in CODE_DIRS.items():
        out[name] = _dir_digest(root / rel)
    return out


def data_fingerprint(train_data: str | Path | None) -> dict[str, Any] | None:
    """The prepared data's checksums from ``<data root>/manifest.json`` (prepare_data)."""

    if not train_data:
        return None
    manifest = Path(train_data).parent / "manifest.json"
    if not manifest.is_file():
        return None
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    files = payload.get("files") or {}
    return {
        name: {"sha256": entry.get("sha256"), "rows": entry.get("rows")}
        for name, entry in sorted(files.items())
        if isinstance(entry, Mapping)
    }


def read_object(path: Path) -> dict[str, Any] | None:
    """The JSON object in ``path``, or ``None`` if the file does not hold one."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:  # not JSON, or not UTF-8
        return None
    return payload if isinstance(payload, dict) else None


@dataclass
class RunArtefacts:
    """What one run directory records about its settings."""

    name: str
    spec: dict[str, Any]
    config: dict[str, Any]
    revisions: dict[str, Any]
    arm: dict[str, Any]
    code: dict[str, Any] | None = None
    data: dict[str, Any] | None = None
    graders: list[str] = field(default_factory=list)
    unreadable_evals: list[str] = field(default_factory=list)

    @classmethod
    def from_dir(
        cls, run_dir: Path, *, tree: str | Path | None = None, data: bool = True
    ) -> RunArtefacts:
        def load(rel: str) -> dict[str, Any]:
            path = run_dir / rel
            if not path.is_file():
                return {}
            text = path.read_text(encoding="utf-8")
            if path.suffix in (".yaml", ".yml"):
                import yaml

                return dict(yaml.safe_load(text) or {})
            return dict(json.loads(text))

        spec = load("run_spec.json")
        code = load("code_fingerprint.json") or None
        if code is None and tree is not None:
            code = code_fingerprint(tree)
        graders: set[str] = set()
        unreadable = []
        for path in sorted((run_dir / "eval").rglob("step_*.json")):
            payload = read_object(path)
            if payload is None:
                unreadable.append(path.relative_to(run_dir).as_posix())
            else:
                graders.add(str(payload.get("grader_sha256")))
        return cls(
            name=run_dir.name,
            spec=spec,
            config=load("launch/config.yaml"),
            revisions=load("revisions.json"),
            arm=load("arm.json"),
            code=code,
            data=data_fingerprint(spec.get("train_data")) if data else None,
            graders=sorted(graders),
            unreadable_evals=unreadable,
        )


# --------------------------------------------------------------------------- comparison


def control_for(source: str, key: str) -> str:
    best, best_len = "other", -1
    for (rule_source, prefix), control in RULES.items():
        if rule_source != source:
            continue
        if prefix == "" or key == prefix or key.startswith(prefix + "."):
            if len(prefix) > best_len:
                best, best_len = control, len(prefix)
    return best


def _under(key: str, prefixes: Sequence[str]) -> bool:
    return any(key == p or key.startswith(p + ".") for p in prefixes)


def arm_override_keys(protocol: Mapping[str, Any] | None, arms: Sequence[str]) -> set[str]:
    """Protocol ``arms.<arm>.areal_overrides`` keys whose values differ between the arms."""

    if not protocol:
        return set()
    blocks = [dict((protocol.get("arms", {}).get(a) or {}).get("areal_overrides") or {})
              for a in arms]  # fmt: skip
    keys = set().union(*blocks) if blocks else set()
    differ = {k for k in keys if len({json.dumps(b.get(k), default=str) for b in blocks}) > 1}
    # The protocol validator allows only these keys to differ between arms.
    return differ & set(ARM_ONLY_KEYS)


def _scheduling_split(flat: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(matched, arm-only) parts of the per-arm worker blocks of a flattened config.

    A matched environment variable is keyed per block (``env.<name>.<block>``, e.g.
    ``env.RL_KERNEL_AREAL_VLLM_SERVER_ARGS.actor.scheduling_spec.0``): every block that sets it
    is compared, and one block cannot overwrite another's value.
    """

    matched: dict[str, Any] = {}
    arm_only: dict[str, Any] = {}
    for key, value in flat.items():
        if not _under(key, SCHEDULING_BLOCKS):
            continue
        parts = key.split(".")
        if "env_vars" in parts:
            at = parts.index("env_vars")
            name = parts[at + 1] if parts[-1] != "env_vars" else ""
            if name in MATCHED_ENV:
                matched[f"env.{name}.{'.'.join(parts[:at])}"] = value
            elif name not in RUN_LOCAL_ENV:
                arm_only[f"config.{key}"] = value
        elif parts[-1] == "cmd":
            arm_only[f"config.{key}"] = value
        else:
            matched[f"config.{key}"] = value
    return matched, arm_only


def _comparable(
    run: RunArtefacts, protocol_arm_keys: set[str]
) -> tuple[dict[tuple[str, str], Any], dict[str, Any]]:
    """{(source, key): value} to compare, and the arm-only values for the record."""

    values: dict[tuple[str, str], Any] = {}
    # The launcher that ran the arm is a matched control; the rest of arm.json is the arm.
    arm_only: dict[str, Any] = {
        "arm.json": {k: v for k, v in run.arm.items() if k != "launcher"},
        "spec.arm": run.spec.get("arm"),
    }
    if run.arm:
        values[("arm", "launcher")] = run.arm.get("launcher")
    for key, value in flatten(run.spec).items():
        if _under(key, RUN_LOCAL["spec"]) or _under(key, ARM_KEYS_SPEC):
            continue
        rest = key.partition(".")[2] if key.startswith("config_overrides.") else None
        if rest is not None and _under(rest, sorted(protocol_arm_keys)):
            arm_only[f"spec.{key}"] = value
            continue
        values[("spec", key)] = value
    config = flatten(run.config)
    matched_sched, sched_arm = _scheduling_split(config)
    arm_only.update(sched_arm)
    for key, value in config.items():
        if _under(key, RUN_LOCAL["config"]) or _under(key, SCHEDULING_BLOCKS):
            continue
        if _under(key, sorted(protocol_arm_keys)) or _under(key, ARM_KEYS_CONFIG):
            arm_only[f"config.{key}"] = value
            continue
        values[("config", key)] = value
    for key, value in matched_sched.items():
        source, _, rest = key.partition(".")
        values[(source, rest)] = value
    for key, value in flatten(run.revisions).items():
        if not _under(key, RUN_LOCAL["revisions"]):
            values[("revisions", key)] = value
    for key, value in (run.code or {}).items():
        values[("code", key)] = value
    for key, value in flatten(run.data or {}).items():
        values[("data", key)] = value
    return values, arm_only


def compare(
    reference: RunArtefacts,
    candidate: RunArtefacts,
    *,
    protocol: Mapping[str, Any] | None = None,
    allow_revision_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Key-by-key comparison grouped by protocol control; ``matched`` is the verdict."""

    arms = [str(reference.spec.get("arm")), str(candidate.spec.get("arm"))]
    protocol_arm_keys = arm_override_keys(protocol, arms)
    ref_values, ref_arm = _comparable(reference, protocol_arm_keys)
    cand_values, cand_arm = _comparable(candidate, protocol_arm_keys)
    notes: list[str] = []
    # Fingerprints are compared only when both runs have them; a missing one is a note.
    for source, attr, what in (("code", "code", "code fingerprint"),
                               ("data", "data", "data manifest")):  # fmt: skip
        absent = [label for label, run in (("reference", reference), ("candidate", candidate))
                  if getattr(run, attr) is None]  # fmt: skip
        if absent:
            notes.append(f"no {what} for {' and '.join(absent)}: {source} not compared")
            for values in (ref_values, cand_values):
                for pair in [k for k in values if k[0] == source]:
                    del values[pair]
    controls: dict[str, dict[str, Any]] = {
        name: {"compared": 0, "differences": []} for name in CONTROLS
    }
    allowed: list[dict[str, Any]] = []
    missing = object()
    for source, key in sorted(set(ref_values) | set(cand_values)):
        a = ref_values.get((source, key), missing)
        b = cand_values.get((source, key), missing)
        control = control_for(source, key)
        controls[control]["compared"] += 1
        if a == b:
            continue
        entry = {
            "key": f"{source}.{key}",
            "reference": None if a is missing else a,
            "candidate": None if b is missing else b,
        }
        if a is missing or b is missing:
            entry["missing_in"] = "reference" if a is missing else "candidate"
        if source == "revisions" and _under(key, allow_revision_keys):
            allowed.append(entry)
            continue
        controls[control]["differences"].append(entry)
    graders = {"reference": reference.graders, "candidate": candidate.graders}
    if reference.graders and candidate.graders and reference.graders != candidate.graders:
        controls["reward_and_grader"]["differences"].append(
            {"key": "eval.grader_sha256", **graders}
        )
    for run in (reference, candidate):
        if run.unreadable_evals:
            files = ", ".join(run.unreadable_evals)
            notes.append(f"{run.name}: evaluation files that cannot be read: {files}")
    for name in CONTROLS:
        controls[name]["matched"] = not controls[name]["differences"]
    mismatched = [name for name in CONTROLS if not controls[name]["matched"]]
    return {
        "schema": SCHEMA,
        "reference": {"run": reference.name, "arm": arms[0]},
        "candidate": {"run": candidate.name, "arm": arms[1]},
        # Trial names carry the launch time, so they tell a rerun from the run it replaces.
        "trials": {
            "reference": reference.config.get("trial_name"),
            "candidate": candidate.config.get("trial_name"),
        },
        "matched": not mismatched,
        "mismatched_controls": mismatched,
        "controls": controls,
        "arm_only": {"reference": ref_arm, "candidate": cand_arm},
        "protocol_arm_keys": sorted(protocol_arm_keys),
        "allowed_revision_differences": allowed,
        "eval_grader_sha256": graders,
        "notes": notes,
    }


def summary_lines(result: Mapping[str, Any]) -> list[str]:
    lines = [
        f"{result['reference']['run']} ({result['reference']['arm']}) vs "
        f"{result['candidate']['run']} ({result['candidate']['arm']}): "
        + ("MATCHED" if result["matched"] else f"NOT MATCHED {result['mismatched_controls']}")
    ]
    for name, control in result["controls"].items():
        if control["compared"] or control["differences"]:
            lines.append(
                f"  {name}: {control['compared']} keys, "
                + ("ok" if control["matched"] else f"{len(control['differences'])} differ")
            )
            for diff in control["differences"][:5]:
                lines.append(
                    f"    {diff['key']}: {diff.get('reference')!r} vs {diff.get('candidate')!r}"
                )
    for diff in result["allowed_revision_differences"]:
        lines.append(f"  allowed: {diff['key']}")
    lines.extend(f"  note: {note}" for note in result["notes"])
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", type=Path, required=True, help="the B0 run directory")
    parser.add_argument("--candidate", type=Path, required=True, help="the arm's run directory")
    parser.add_argument("--reference-tree", type=Path, help="RL-Kernel tree of the reference")
    parser.add_argument(
        "--candidate-tree", type=Path, help=f"RL-Kernel tree of the candidate (default {REPO_ROOT})"
    )
    parser.add_argument("--protocol", type=Path, help="default: protocol_v0.yaml")
    parser.add_argument("--allow-revision-key", action="append", default=[])
    parser.add_argument("--out", type=Path, help="default: <candidate>/matching.json")
    args = parser.parse_args(argv)
    from rl_engine.integrations.orchestrators.areal.experiments.protocol import load_protocol

    reference = RunArtefacts.from_dir(args.reference, tree=args.reference_tree)
    candidate = RunArtefacts.from_dir(args.candidate, tree=args.candidate_tree or REPO_ROOT)
    result = compare(
        reference,
        candidate,
        protocol=load_protocol(args.protocol),
        allow_revision_keys=args.allow_revision_key,
    )
    out = args.out or args.candidate / "matching.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n")
    print("\n".join(summary_lines(result)))
    return 0 if result["matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
