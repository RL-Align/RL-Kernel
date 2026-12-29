# SPDX-License-Identifier: MIT
"""Wrap the pinned recipe's report packager with unique, offline W&B IDs."""

import json
import shlex
import sys
from pathlib import Path


def namespace_id(run_name, run_id):
    return (run_name + "_" + run_id).replace("-", "_")


class NamespacedWandb:
    def __init__(self, wandb, run_name):
        self.wandb = wandb
        self.run_name = run_name

    def __getattr__(self, name):
        return getattr(self.wandb, name)

    def init(self, **kwargs):
        kwargs["id"] = namespace_id(self.run_name, kwargs["id"])
        return self.wandb.init(**kwargs)


def sync_instructions(ids, entity, project, base):
    ui = (
        "https://wandb.ai"
        if base == "https://api.wandb.ai"
        else "https://forge.coreweave.com/wandb"
    )
    lines = [
        "# Sync the offline runs",
        "",
        "Authenticate separately; this archive contains no credentials.",
        "",
        "```bash",
        "export WANDB_BASE_URL=" + shlex.quote(base),
        "wandb login --host " + shlex.quote(base),
    ]
    for rid in ids:
        lines.append(f"wandb sync wandb/wandb/offline-run-*-{rid}")
    lines.extend(["```", "", f"Project: {ui}/{entity}/{project}", ""])
    return "\n".join(lines)


def main():
    scripts, run, runtime, result, entity, project, base = sys.argv[1:]
    run, runtime, result = map(Path, (run, runtime, result))
    sys.path.insert(0, scripts)
    import package_report
    import wandb

    original = package_report.wr.upload

    def upload(module, *args, **kwargs):
        ids = original(NamespacedWandb(module, run.name), *args, **kwargs)
        return [namespace_id(run.name, rid) for rid in ids]

    package_report.wr.upload = upload
    package_report.sync_md = sync_instructions
    info = package_report.build(
        [run],
        result / "dsv4-7l-report.zip",
        runtime_lock=runtime,
        entity=entity,
        project=project,
        base_url=base,
        wandb=wandb,
        matrix_dir=result / "matrix",
        wandb_dir=result / "wandb",
    )
    if not info["runs"]:
        raise RuntimeError("No offline W&B run was generated")
    (result / "report.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
