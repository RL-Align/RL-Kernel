# SPDX-License-Identifier: MIT
"""Prepare and run the strict DSV4 seven-layer matrix on an allocated AMD host."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from uuid import uuid4

RECIPES_SHA = "0ae7df3949eb490f94caf19afb4f534dc4428647"
RLK_SHA = "501241800bbd06280707f911ff9c15e58b66e98d"
RLK_TREE = "b88274558cf72c4e1ba9ce6709e97eca0b02752f"
VERL_SHA = "31290b9af3b1225e928fb9385a1014557fc7484e"
VERL_TREE = "c7e20d68a3620bc0e56033c4df223fabd47bed3e"
BOOK = Path("models/deepseek-v4/rocm/seven-layer")
MODEL_SHA = "62cbd4407a498f44552b1d2216b1f1a6b7cc5fac105669b4c0a3f8f2e73bebfe"
DAPO_SHA = "534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941"
DAPO_REV = "65877096c24ffa7abc4e4fa5edb95cf3413a5674"
MODEL_REV = "60d8d70770c6776ff598c94bb586a859a38244f1"
HERE = Path(__file__).resolve().parent
COPY_MANIFEST = HERE / "results/native_grpo_pp2_dp1_20261117/data-manifest.json"
REPORT_REQUIREMENTS = ("matplotlib==3.10.3", "wandb==0.19.11")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_env():
    # Credentials are not forwarded to training, builds, or offline reporting.
    return {k: v for k, v in os.environ.items() if not k.startswith("WANDB_")} | {
        "PYTHONDONTWRITEBYTECODE": "1"
    }


def run(*args, **kwargs):
    return subprocess.run([str(a) for a in args], check=True, env=safe_env(), **kwargs)


def output(*args):
    return run(*args, capture_output=True, text=True).stdout.strip()


def git(repo, *args):
    return output("git", "-C", repo, *args)


def stage_file(src, dst):
    """Never overwrite an existing input. Prefer hard links for immutable assets."""
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        require(dst.is_file(), f"Missing input: {dst}")
        return
    require(src.is_file(), f"Missing input: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        require(digest(src) == digest(dst), f"Existing asset differs: {dst}")
        return
    tmp = dst.with_name(dst.name + ".partial")
    require(not tmp.exists(), f"Retained incomplete asset: {tmp}")
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    tmp.rename(dst)


def prepare_recipes(work):
    repo = work / "recipes"
    lock_path = BOOK / "sources.lock.json"
    if not repo.exists():
        repo.mkdir()
        git(repo, "init")
        git(repo, "remote", "add", "origin", "https://github.com/RL-Align/recipes.git")
        git(repo, "fetch", "--depth=1", "origin", RECIPES_SHA)
        git(repo, "checkout", "--detach", "FETCH_HEAD")
    require(
        not git(repo, "status", "--porcelain"), "Recipes checkout is dirty; retain and inspect it"
    )
    git(repo, "cat-file", "-e", RECIPES_SHA + "^{commit}")
    require(
        not git(
            repo, "diff", "--name-only", RECIPES_SHA, "HEAD", "--", ".", f":(exclude){lock_path}"
        ),
        "Recipes executor differs from pinned source",
    )
    pins = json.loads(git(repo, "show", f"{RECIPES_SHA}:{lock_path}"))
    pins["kernel"].update(commit=RLK_SHA, tree=RLK_TREE)
    pins["verl"].update(commit=VERL_SHA, tree=VERL_TREE)
    if load(repo / lock_path) != pins:
        require(git(repo, "rev-parse", "HEAD") == RECIPES_SHA, "Unexpected existing source lock")
        write(repo / lock_path, pins)
        git(repo, "add", lock_path)
        git(
            repo,
            "-c",
            "user.name=RL-Align launcher",
            "-c",
            "user.email=launcher@rlalign.ai",
            "commit",
            "-m",
            "Pin DSV4 N1-N5 runtime sources",
        )
    return repo, pins


def prepare_assets(work, repo, pins):
    model = work / "models/DeepSeek-V4-Flash-7L"
    if os.environ.get("MODEL_PATH"):
        src = Path(os.environ["MODEL_PATH"]).resolve()
        for name in (
            "checkpoint.lock.json",
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "original-config.json",
        ):
            stage_file(src / name, model / name)
    elif not (model / "checkpoint.lock.json").is_file():
        require(
            os.environ.get("MODEL_CACHE"),
            "Set MODEL_PATH to a prepared 7L model or MODEL_CACHE to opt in to original shard downloads",  # noqa: E501
        )
        model.parent.mkdir(parents=True, exist_ok=True)
        run(
            sys.executable,
            repo / "scripts/seven_layer/prepare_checkpoint.py",
            "--reuse-cache",
            Path(os.environ["MODEL_CACHE"]).resolve(),
            "--output",
            model,
        )
    lock = load(model / "checkpoint.lock.json")
    cfg = load(model / "config.json")
    require(
        lock["source_revision"] == MODEL_REV
        and lock["original_layers"] == list(range(7))
        and lock["safetensors_sha256"] == MODEL_SHA,
        "Checkpoint does not match the original seven-layer lock",
    )
    require(
        cfg["num_hidden_layers"] == 7
        and cfg["num_nextn_predict_layers"] == 0
        and cfg["compress_ratios"] == [0, 0, 4, 128, 4, 128, 4],
        "Unexpected model geometry",
    )
    require(digest(model / "model.safetensors") == MODEL_SHA, "Checkpoint SHA256 mismatch")
    require(digest(model / "config.json") == lock["config_sha256"], "Model config SHA256 mismatch")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        require(digest(model / name) == lock["tokenizer_sha256"][name], f"{name} SHA256 mismatch")

    data = work / "data/dapo-raw/dapo-math-17k.parquet"
    if os.environ.get("DATA_PATH"):
        src = Path(os.environ["DATA_PATH"]).resolve()
        stage_file(src / data.name if src.is_dir() else src, data)
    elif not data.exists():
        require(os.environ.get("DOWNLOAD_DAPO") == "1", "Set DATA_PATH or DOWNLOAD_DAPO=1")
        data.parent.mkdir(parents=True, exist_ok=True)
        partial = data.with_suffix(".partial")
        url = f"https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/resolve/{DAPO_REV}/data/{data.name}"  # noqa: E501
        with urllib.request.urlopen(url, timeout=120) as src, partial.open("xb") as dst:
            shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
        require(digest(partial) == DAPO_SHA, "Downloaded DAPO SHA256 mismatch")
        partial.rename(data)
    require(digest(data) == DAPO_SHA, "DAPO parquet differs from the pinned original dataset")
    data_lock = dict(
        repo=pins["datasets"]["dapo"]["repo"],
        revision=DAPO_REV,
        file=data.name,
        bytes=data.stat().st_size,
        sha256=DAPO_SHA,
        lfs_sha256=DAPO_SHA,
        scope="Original verified DAPO parquet; not GPU acceptance",
    )
    path = work / "evidence/data.lock.json"
    if path.exists():
        previous = load(path)
        require(
            all(previous[k] == data_lock[k] for k in ("repo", "revision", "sha256")),
            "Existing data lock differs",
        )
    else:
        write(path, data_lock)
    return model


def gpu_arch(repo, gpus):
    # Map the real selected ordinals through PCI/DRM/KFD, not a product label.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / "scripts"))
    from node import allocation, idle

    rows = allocation(gpus)
    idle(gpus)
    architectures = {}
    for node in Path("/sys/class/kfd/kfd/topology/nodes").iterdir():
        props = dict(line.split(" ", 1) for line in (node / "properties").read_text().splitlines())
        value = int(props.get("gfx_target_version", 0))
        gpu = int((node / "gpu_id").read_text())
        if gpu and value:
            architectures[gpu] = {90402: "gfx942", 90500: "gfx950"}.get(value, str(value))
    targets = {architectures.get(row["kfd_gpu_id"]) for row in rows}
    require(
        len(targets) == 1 and targets <= {"gfx942", "gfx950"},
        f"Expected homogeneous gfx942/gfx950 GPU pool, found {targets}",
    )
    arch = targets.pop()
    require(os.environ.get("GPU_ARCH", arch) == arch, "GPU_ARCH disagrees with selected hardware")
    return arch


def prepare_runtime(work, repo, pins, arch):
    commit = git(repo, "rev-parse", "HEAD")
    runtime = work / "runtime"
    original = runtime / f"runtime-{commit[:12]}.lock.json"
    final = runtime / f"runtime-{commit[:12]}-{arch}.lock.json"
    if final.exists():
        info = load(final)
        require(
            info["recipe_commit"] == commit
            and info["sources"] == pins
            and info["gpu_arch"] == arch,
            "Existing architecture runtime lock differs",
        )
        require(
            output("docker", "image", "inspect", "--format={{.Id}}", info["image_id"])
            == info["image_id"],
            "Locked runtime image not present",
        )
        return final
    if not original.exists():
        base = pins["base_image"]["reference"]
        present = subprocess.run(
            ["docker", "image", "inspect", base],
            env=safe_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if present.returncode:
            run("docker", "pull", base)
        run(sys.executable, repo / "scripts/seven_layer/build.py", "--work", work)
    info = load(original)
    require(
        info["recipe_commit"] == commit and info["sources"] == pins, "Base runtime lock differs"
    )
    require(
        output("docker", "image", "inspect", "--format={{.Id}}", info["image"]) == info["image_id"],
        "Base runtime tag changed; refuse a different image",
    )
    if arch == "gfx950":
        tag = f"rl-align/dsv4-seven-layer:gfx950-{commit[:12]}"
        dockerfile = (
            "ARG BASE_IMAGE\nFROM ${BASE_IMAGE}\nUSER root\n"
            "COPY scripts/rebuild_gfx950.sh /tmp/rebuild_gfx950.sh\n"
            "RUN bash /tmp/rebuild_gfx950.sh\n"
            "RUN python /opt/recipes/scripts/binary_manifest.py > /opt/recipe-build/binaries.json\n"
        )
        command = [
            "docker",
            "build",
            "--pull=false",
            "--file",
            "-",
            "--tag",
            tag,
            "--build-arg",
            "BASE_IMAGE=" + info["image"],
            str(repo),
        ]
        run(*command, input=dockerfile, text=True)
        info["gfx950_build"] = dict(
            base_image_id=info["image_id"],
            command=command,
            rebuild_script_sha256=digest(repo / "scripts/rebuild_gfx950.sh"),
        )
        info["image"] = tag
        info["image_id"] = output("docker", "image", "inspect", "--format={{.Id}}", tag)
    info["gpu_arch"] = arch
    write(final, info)
    return final


def cpu_container(work, image, *args):
    run(
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--mount",
        f"type=bind,source={work},target={work}",
        "-e",
        "HOME=/tmp",
        "-e",
        "HIP_VISIBLE_DEVICES=",
        "-e",
        "CUDA_VISIBLE_DEVICES=",
        "--entrypoint",
        "/opt/dsv4-venv/bin/python",
        image,
        *args,
    )


def prepare_requests(work, repo, runtime, model):
    image = load(runtime)["image_id"]
    profiles = work / "profiles"
    suite = work / "evidence/fixed-input-suite.json"
    if not profiles.exists() and not suite.exists():
        run(sys.executable, repo / "scripts/seven_layer/matrix.py", "prepare", "--work", work)
    require(
        profiles.is_dir() and suite.is_file(), "Incomplete existing profile/fixed audit preparation"
    )
    # Reconstruct the expected fixed suite from the committed generator in a
    # scratch location, never overwrite the retained work/evidence files.
    import tempfile

    with tempfile.TemporaryDirectory(dir=work, prefix="profile-check-") as temp:
        scratch = Path(temp)
        (scratch / "models").mkdir()
        (scratch / "models/DeepSeek-V4-Flash-7L").symlink_to(model, target_is_directory=True)
        run(sys.executable, repo / "scripts/seven_layer/matrix.py", "prepare", "--work", scratch)
        require(
            load(suite) == load(scratch / "evidence/fixed-input-suite.json"),
            "Fixed audit suite differs",
        )
        for group in ("N1", "N2", "N3", "N4", "N5"):
            require(
                load(profiles / f"{group}.json") == load(scratch / "profiles" / f"{group}.json"),
                f"Profile differs: {group}",
            )
    requests = work / "data/requests-N"
    if requests.exists():
        lock = load(requests / "requests.lock.json")
        require(
            lock["model_sha256"] == MODEL_SHA
            and lock["tokenizer_sha256"] == digest(model / "tokenizer.json"),
            "Existing requests do not match the checkpoint/tokenizer",
        )
        for name, checksum in lock["files"].items():
            require(
                Path(name).name == name and digest(requests / name) == checksum,
                f"Request hash mismatch: {name}",
            )
        # Request builder identity must match the actual runtime, even on reuse.
        cpu_container(
            work,
            image,
            "-c",
            "import hashlib,inspect,json,sys; from verl.utils.tokenizer.deepseek import DeepSeekV4ContinuousTokenBuilder as B; "  # noqa: E501
            "p=json.load(open(sys.argv[1])); assert hashlib.sha256(open(inspect.getfile(B),'rb').read()).hexdigest()==p['builder_source_sha256']",  # noqa: E501
            requests / "requests.lock.json",
        )
        return
    copy_rows = work / "data/copy-rows.json"
    copy_parquet = work / "data/copy-train.parquet"
    rows = load(COPY_MANIFEST)["rows"]
    if copy_rows.exists():
        require(load(copy_rows) == rows, "Existing functional copy rows differ")
    else:
        write(copy_rows, rows)
    if not copy_parquet.exists():
        cpu_container(
            work,
            image,
            "-c",
            "import json,sys,pyarrow as pa,pyarrow.parquet as pq; "
            "pq.write_table(pa.Table.from_pylist(json.load(open(sys.argv[1]))),sys.argv[2])",
            copy_rows,
            copy_parquet,
        )
    cpu_container(
        work,
        image,
        "-c",
        "import json,sys,pyarrow.parquet as pq; "
        "assert pq.read_table(sys.argv[2]).to_pylist()==json.load(open(sys.argv[1]))",
        copy_rows,
        copy_parquet,
    )
    cpu_container(
        work,
        image,
        "/opt/recipes/scripts/seven_layer/prepare_requests.py",
        "--work",
        work,
        "--copy-parquet",
        copy_parquet,
    )


def prepare_report_python(work):
    root = work / "report-venv"
    python = root / "bin/python"
    if not python.exists():
        run(sys.executable, "-m", "venv", root)
    check = subprocess.run(
        [str(python), "-c", "import matplotlib,wandb"],
        env=safe_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if check.returncode:
        run(python, "-m", "pip", "install", *REPORT_REQUIREMENTS)
    run(python, "-c", "import matplotlib,wandb")
    return python


def report(work, repo, runtime, run_root, report_python):
    result = work / "results-N" / run_root.name
    result.mkdir(parents=True, exist_ok=False)
    scripts = repo / "scripts/seven_layer"
    run(
        sys.executable,
        scripts / "aggregate_matrix.py",
        "--run",
        run_root,
        "--output",
        result / "matrix",
        "--runtime-lock",
        runtime,
    )
    mode = os.environ.get("WANDB_MODE", "offline")
    require(mode in {"offline", "online"}, "WANDB_MODE must be offline or online")
    entity = os.environ.get("WANDB_ENTITY", "RL-Kernel")
    project = os.environ.get("WANDB_PROJECT", "dsv4-rocm-single-node")
    base = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")
    # The existing report tooling has stable IDs. Namespace every W&B run by
    # the immutable run directory so independent launches cannot overwrite it.
    run(
        report_python,
        HERE / "package_dsv4_rocm_report.py",
        scripts,
        run_root,
        runtime,
        result,
        entity,
        project,
        base,
    )
    print(f"Report: {result}", flush=True)
    if mode == "online":
        require(os.environ.get("WANDB_API_KEY"), "WANDB_MODE=online requires WANDB_API_KEY")
        dirs = sorted((result / "wandb/wandb").glob("offline-run-*"))
        require(dirs, "No offline W&B runs to sync")
        env = {**safe_env(), "WANDB_API_KEY": os.environ["WANDB_API_KEY"], "WANDB_BASE_URL": base}
        links = []
        for directory in dirs:
            subprocess.run(
                [str(report_python.parent / "wandb"), "sync", str(directory)], env=env, check=True
            )
            rid = directory.name.rsplit("-", 1)[-1]
            # Actual run IDs use underscores (no hyphens).
            ui = (
                "https://wandb.ai"
                if base == "https://api.wandb.ai"
                else "https://forge.coreweave.com/wandb"
            )
            links.append(f"{ui}/{entity}/{project}/runs/{rid}")
        write(result / "wandb-links.json", links)
        print("\n".join(links), flush=True)
    return result


def main(groups):
    work = Path(os.environ.get("WORK", "./dsv4-rocm-n1-n5-work")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    require(sys.version_info >= (3, 11), "Host Python 3.11+ required")
    require("," not in str(work), "Docker bind mount path cannot contain commas")
    for tool in ("git", "docker", "rocm-smi"):
        require(shutil.which(tool), f"Missing host tool: {tool}")
    require(Path("/dev/kfd").exists(), "ROCm /dev/kfd is unavailable")
    require(os.environ.get("WANDB_MODE", "offline") in {"offline", "online"}, "Invalid WANDB_MODE")
    require(
        os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")
        in {"https://api.wandb.ai", "https://api.forge.coreweave.com"},
        "Unsupported W&B server",
    )
    if os.environ.get("WANDB_MODE") == "online":
        require(os.environ.get("WANDB_API_KEY"), "WANDB_MODE=online requires WANDB_API_KEY")
    gpus = list(map(int, os.environ.get("GPUS", "0 1 2 3 4 5 6 7").split()))
    with (work / ".amd-launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        repo, pins = prepare_recipes(work)
        arch = gpu_arch(repo, gpus)
        model = prepare_assets(work, repo, pins)
        runtime = prepare_runtime(work, repo, pins, arch)
        prepare_requests(work, repo, runtime, model)
        report_python = prepare_report_python(work)
        policy = work / "evidence/amd-exclusive-policy.json"
        if policy.exists():
            require(load(policy) == {"shared_contexts": []}, "Unexpected resource policy")
        else:
            write(policy, {"shared_contexts": []})
        qualification = output(
            sys.executable,
            repo / "scripts/seven_layer/qualify.py",
            "--work",
            work,
            "--runtime-lock",
            runtime,
            "--resource-policy",
            policy,
            "--gpus",
            *gpus,
        ).splitlines()[-1]
        receipt = Path(qualification)
        require(receipt.is_file() and load(receipt)["status"] == "PASS", "GPU qualification failed")
        launch = work / "launches" / uuid4().hex
        launch.mkdir(parents=True)
        run_receipt = launch / "run-root.txt"
        env = {
            **safe_env(),
            "RLK_PREPARED": "1",
            "RECIPES_DIR": str(repo),
            "WORK": str(work),
            "RUNTIME_LOCK": str(runtime),
            "RESOURCE_POLICY": str(policy),
            "HEALTH_RECEIPT": str(receipt),
            "EXPECTED_RLK_SHA": RLK_SHA,
            "RUN_RECEIPT": str(run_receipt),
        }
        command = ["bash", str(HERE / "run_deepseek_v4_flash_rocm_n1_n5.sh"), *groups]
        with (launch / "driver.log").open("w") as log:
            with subprocess.Popen(
                command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            ) as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = proc.wait()
        write(
            launch / "status.json",
            dict(
                executor_exit_code=code,
                runtime=str(runtime),
                health_receipt=str(receipt),
                report_status="PENDING",
            ),
        )
        if run_receipt.exists():
            root = Path(run_receipt.read_text().strip()).resolve()
            require(root.parent == work / "runs-N", "Invalid run receipt path")
            try:
                result = report(work, repo, runtime, root, report_python)
            except Exception as error:
                write(
                    launch / "status.json",
                    dict(
                        executor_exit_code=code,
                        run_root=str(root),
                        report_status="FAIL",
                        report_error=str(error),
                    ),
                )
                raise
            write(
                launch / "status.json",
                dict(
                    executor_exit_code=code,
                    run_root=str(root),
                    report_status="PASS",
                    report=str(result),
                ),
            )
        else:
            write(
                launch / "status.json",
                dict(
                    executor_exit_code=code,
                    report_status="NOT_RUN",
                    reason="No completed executor run receipt; retain driver log and raw phase artifacts",  # noqa: E501
                ),
            )
            require(False, f"Execution stopped before reportable summary; see {launch}")
        return code


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (RuntimeError, OSError, subprocess.CalledProcessError, KeyError, ValueError) as exc:
        sys.exit(f"AMD launcher failed: {exc}")
