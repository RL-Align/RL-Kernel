# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-safe checks for the ``qwen3_6_miles_h100`` hardware manifest (RFC #642, Task 3).

Guards the review invariants: the H100 build recipe lives in a lintable
standalone script (not a JSON string), the CUDA 13.0 toolchain pins replace the
transitive nvcc 13.5 stack, every recorded wheel hash is well formed, nothing
unverifiable is fabricated, and the build script / Dockerfile match the
manifest.
"""

import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_REL = Path("configs/hardware/qwen3_6_miles_h100.json")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$", re.ASCII)

CUDA_BUILD_WHEEL_PINS = {
    "nvidia-cuda-nvcc": "13.0.88",
    "nvidia-cuda-nvrtc": "13.0.88",
    "nvidia-cuda-crt": "13.0.88",
    "nvidia-nvvm": "13.0.88",
    "nvidia-cuda-cccl": "13.0.85",
}


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((ROOT / MANIFEST_REL).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def extension_build(manifest: dict) -> dict:
    return manifest["extension_build"]


def test_manifest_is_valid_json_with_the_expected_id(manifest):
    assert (ROOT / MANIFEST_REL).is_file()
    assert manifest["manifest_id"] == "qwen3_6_miles_h100"
    assert manifest["version"] == 1


def test_build_recipe_is_extracted_into_a_standalone_script(extension_build):
    script_rel = Path(extension_build["build_script"])
    script = ROOT / script_rel
    assert script.is_file(), f"missing build script {script_rel}"

    command = extension_build["command"]
    assert command == f"source {script_rel.as_posix()}"
    # The ~70-line build function must not come back as an inline JSON string.
    assert "_rlk_build_h100_ext()" not in command
    assert "python setup.py build_ext" not in command


def test_build_script_has_no_bash_syntax_errors(extension_build):
    if shutil.which("bash") is None:  # pragma: no cover - Windows checkouts
        pytest.skip("bash is not installed")
    script = ROOT / extension_build["build_script"]
    result = subprocess.run(
        ["bash", "-n", str(script)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_build_script_passes_shellcheck_when_installed(extension_build):
    if shutil.which("shellcheck") is None:
        pytest.skip("shellcheck is not installed")
    script = ROOT / extension_build["build_script"]
    result = subprocess.run(
        ["shellcheck", str(script)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_build_script_uses_plain_local_and_cross_checks_manifest(manifest, extension_build):
    script_text = (ROOT / extension_build["build_script"]).read_text(encoding="utf-8")

    assert "local -I" not in script_text
    assert "local _rlk_nvcc_version" in script_text
    assert "local _rlk_status" in script_text

    # Cross-check CUDA_HOME, CCCL barrier path, and cuda-compat deb metadata with JSON.
    assert extension_build["cuda_home"] == "site-packages/nvidia/cu13"
    assert 'CUDA_HOME="$_rlk_site_pkgs/nvidia/cu13"' in script_text

    assert "include/cccl/cuda/barrier" in script_text
    assert "include/cccl/cuda/barrier" in extension_build["command_note"]
    assert "include/cuda/barrier" not in script_text
    assert "include/cuda/barrier" not in extension_build["command_note"]

    compat = extension_build["cuda_compat"]
    expected_deb = f"{compat['package']}_{compat['version']}_amd64.deb"
    assert expected_deb in script_text
    assert compat["deb_sha256"] in script_text


def _make_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _setup_fake_h100_env(tmp_path: Path, *, with_cccl_barrier: bool) -> tuple[Path, Path, Path]:
    repo = tmp_path / "repo"
    venv = tmp_path / "miles-venv"
    fake_bin = tmp_path / "fake-bin"
    site_pkgs = venv / "lib" / "python3.12" / "site-packages"
    cu13 = site_pkgs / "nvidia" / "cu13"
    driver_dir = tmp_path / "driver-lib"
    for directory in (
        repo,
        venv / "bin",
        fake_bin,
        cu13 / "bin",
        cu13 / "lib",
        driver_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    if with_cccl_barrier:
        barrier = cu13 / "include" / "cccl" / "cuda" / "barrier"
        barrier.parent.mkdir(parents=True, exist_ok=True)
        barrier.write_text("// stub barrier\n", encoding="utf-8")

    (cu13 / "lib" / "libcudart.so.13").write_text("", encoding="utf-8")
    (driver_dir / "libcuda.so.1").write_text("", encoding="utf-8")
    (repo / "setup.py").write_text("# stub\n", encoding="utf-8")

    (venv / "bin" / "activate").write_text(
        f'export VIRTUAL_ENV="{venv}"\nexport PATH="{venv / "bin"}:$PATH"\n',
        encoding="utf-8",
    )
    _make_executable(
        venv / "bin" / "python",
        f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == "-c" ]]; then
    printf '%s\\n' "{site_pkgs}"
    exit 0
fi
if [[ "${{1:-}}" == "setup.py" ]]; then
    printf '%s\\n' "$*" > "{repo / 'setup_args.txt'}"
    exit 0
fi
exit 1
""",
    )
    _make_executable(
        cu13 / "bin" / "nvcc",
        '#!/usr/bin/env bash\nprintf "Cuda compilation tools, release 13.0, V13.0.88\\n"\n',
    )
    _make_executable(
        fake_bin / "nvidia-smi",
        '#!/usr/bin/env bash\nprintf "580.95.05\\n"\n',
    )
    _make_executable(
        fake_bin / "dpkg",
        '#!/usr/bin/env bash\n[[ "$1" == "--compare-versions" ]] && exit 1\nexit 2\n',
    )
    return repo, venv, fake_bin


def test_build_script_source_checks_cccl_and_leaks_no_globals(tmp_path, extension_build):
    if shutil.which("bash") is None:  # pragma: no cover - Windows checkouts
        pytest.skip("bash is not installed")

    script = ROOT / extension_build["build_script"]
    expected_exports = {
        "CUDA_HOME",
        "CXX",
        "KERNEL_ALIGN_FORCE_SM90",
        "LD_LIBRARY_PATH",
        "LIBRARY_PATH",
        "PATH",
        "PYTHONPATH",
        "VIRTUAL_ENV",
    }

    # 1) Missing include/cccl/cuda/barrier fails cleanly under `set -u` without leaks.
    repo_bad, venv_bad, bin_bad = _setup_fake_h100_env(tmp_path / "bad", with_cccl_barrier=False)
    env = {
        "PATH": f"{bin_bad}:/usr/bin:/bin",
        "MILES_VENV": str(venv_bad),
        "HOME": os.environ.get("HOME", "/tmp"),
    }
    bad_cmd = f"""
set -u
cd "{repo_bad}"
before=$(compgen -v | sort)
set +e
source "{script}"
rc=$?
set -e
after=$(compgen -v | sort)
funcs=$(declare -F | grep -E '_rlk_' || true)
printf 'RC=%d\\n' "$rc"
printf 'FUNCS=%s\\n' "$funcs"
comm -13 <(printf '%s\\n' "$before") <(printf '%s\\n' "$after") \\
    | grep -vE '^(before|rc|BASH_REMATCH)$' || true
"""
    res_bad = subprocess.run(
        ["bash", "-c", bad_cmd], env=env, capture_output=True, text=True, check=False
    )
    assert res_bad.returncode == 0, res_bad.stdout + res_bad.stderr
    assert "RC=1" in res_bad.stdout
    assert "FUNCS=\n" in res_bad.stdout
    assert "include/cccl/cuda/barrier is not readable" in res_bad.stderr
    leaked_bad = [
        line
        for line in res_bad.stdout.splitlines()
        if line and not line.startswith(("RC=", "FUNCS=")) and line not in expected_exports
    ]
    assert leaked_bad == []

    # 2) Valid CCCL barrier + mocked driver succeeds under `set -u` and leaks no helper globals.
    repo_ok, venv_ok, bin_ok = _setup_fake_h100_env(tmp_path / "ok", with_cccl_barrier=True)
    patched_script = tmp_path / "build_h100_ext_test.sh"
    patched_script.write_text(
        script.read_text(encoding="utf-8").replace(
            "/usr/lib/x86_64-linux-gnu", str(tmp_path / "ok" / "driver-lib")
        ),
        encoding="utf-8",
    )
    env_ok = {
        "PATH": f"{bin_ok}:/usr/bin:/bin",
        "MILES_VENV": str(venv_ok),
        "HOME": os.environ.get("HOME", "/tmp"),
    }
    ok_cmd = f"""
set -u
cd "{repo_ok}"
before=$(compgen -v | sort)
source "{patched_script}"
rc=$?
after=$(compgen -v | sort)
funcs=$(declare -F | grep -E '_rlk_' || true)
printf 'RC=%d\\n' "$rc"
printf 'CUDA_HOME=%s\\n' "$CUDA_HOME"
printf 'KERNEL_ALIGN_FORCE_SM90=%s\\n' "$KERNEL_ALIGN_FORCE_SM90"
printf 'FUNCS=%s\\n' "$funcs"
comm -13 <(printf '%s\\n' "$before") <(printf '%s\\n' "$after") \\
    | grep -vE '^(before|rc|BASH_REMATCH)$' || true
"""
    res_ok = subprocess.run(
        ["bash", "-c", ok_cmd], env=env_ok, capture_output=True, text=True, check=False
    )
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr
    assert "RC=0" in res_ok.stdout
    assert "KERNEL_ALIGN_FORCE_SM90=1" in res_ok.stdout
    assert "FUNCS=\n" in res_ok.stdout
    assert (repo_ok / "setup_args.txt").read_text(encoding="utf-8").strip() == (
        "setup.py build_ext --inplace"
    )
    leaked_ok = [
        line
        for line in res_ok.stdout.splitlines()
        if line
        and not line.startswith(("RC=", "CUDA_HOME=", "KERNEL_ALIGN_FORCE_SM90=", "FUNCS="))
        and line not in expected_exports
    ]
    assert leaked_ok == []


def test_smoke_check_runs_the_miles_ci_check(manifest):
    assert manifest["smoke_check"] == "python tools/checks/ci_smoke.py --miles --expect-sm 90"
    assert (ROOT / "tools/checks/ci_smoke.py").is_file()


def test_cuda_build_wheel_pins_use_the_cuda_130_line(manifest):
    pins = manifest["packages"]["cuda_build_wheels"]
    assert {k: v for k, v in pins.items() if k.startswith("nvidia-")} == CUDA_BUILD_WHEEL_PINS
    # The transitive nvcc 13.5 stack must not be recorded as a pin anywhere.
    assert "nvidia_cuda_nvcc" not in manifest["packages"]
    assert manifest["packages"]["nvidia_cuda_runtime"] == "13.0.96"


def test_extension_build_pins_nvcc_13088(extension_build):
    assert extension_build["nvcc"] == "13.0.88"


def test_transitive_135_toolchain_is_only_documented(manifest):
    """Every remaining 13.5.37 mention must live in a ``*_note`` provenance field."""

    def visit(node, key=None):
        if isinstance(node, dict):
            for child_key, value in node.items():
                yield from visit(value, child_key)
        elif isinstance(node, list):
            for value in node:
                yield from visit(value, key)
        elif isinstance(node, str) and "13.5.37" in node:
            yield key, node

    offenders = [key for key, _ in visit(manifest) if key is None or not key.endswith("note")]
    assert offenders == []


def test_provenance_and_unverified_fields_are_truthful(manifest):
    assert "provenance_note" in manifest
    assert "provenance_note" not in manifest["packages"]
    assert "unverified" in manifest["hardware"]["driver_version_note"].lower()
    assert "unverified" in manifest["python_note"].lower()
    assert "unverified" in manifest["upstream_recipe_base_image_note"].lower()


def test_removed_build_env_vars_stay_removed(extension_build):
    assert "nvcc_append_flags" not in extension_build
    assert "torch_cuda_arch_list" not in extension_build
    script = ROOT / extension_build["build_script"]
    script_text = script.read_text(encoding="utf-8")
    assert "NVCC_APPEND_FLAGS=" not in script_text
    assert "TORCH_CUDA_ARCH_LIST=" not in script_text
    assert "KERNEL_ALIGN_FORCE_SM90=1" in script_text


def test_validation_container_digest_is_not_fabricated(manifest):
    assert manifest["validation_container_digest"] is None
    note = manifest["validation_container_digest_note"]
    assert "crictl inspecti" in note
    assert manifest["validation_container"].endswith("25.06-cu12.9-py3.12-ubuntu24.04")


def collect_sha256_fields(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "sha256":
                yield value
            else:
                yield from collect_sha256_fields(value)
    elif isinstance(node, list):
        for value in node:
            yield from collect_sha256_fields(value)


def test_every_recorded_wheel_hash_is_well_formed(manifest):
    hashes = list(collect_sha256_fields(manifest))
    assert hashes, "manifest lost its wheel hash inventory"
    for digest in hashes:
        assert SHA256_PATTERN.fullmatch(digest), f"malformed sha256 {digest!r}"


def test_te_wheel_inventory_is_complete(manifest):
    te = manifest["packages"]["transformer_engine"]
    filenames = [wheel["filename"] for wheel in te["wheels"]]
    assert filenames == [
        "transformer_engine-2.17.0+miles-py3-none-any.whl",
        "transformer_engine_cu13-2.17.0+miles-py3-none-manylinux_2_28_x86_64.whl",
        "transformer_engine_torch-2.17.0+miles-cp312-cp312-linux_x86_64.whl",
    ]
    assert te["source"]["revision"] == "6d8b505ba7777094415ffa9f5f4cf0e1ea7e46b7"


def test_fla_wheels_and_patch_are_recorded(manifest):
    fla = manifest["packages"]["flash_linear_attention"]
    assert [wheel["filename"] for wheel in fla["wheels"]] == [
        "flash_linear_attention-0.5.2-py3-none-any.whl",
        "fla_core-0.5.2-py3-none-any.whl",
    ]
    patch_rel = Path(fla["patch"])
    patch = ROOT / patch_rel
    assert patch.is_file(), f"missing FLA patch {patch_rel.as_posix()}"
    assert "next_power_of_2" in patch.read_text(encoding="utf-8")


def test_sglang_router_records_both_sides_of_the_discrepancy(manifest):
    router = manifest["packages"]["sglang_router"]
    assert router["wheel_release"]["sha256"] != router["worker_reupload"]["sha256"]
    assert "DISCREPANCY" in router["note"]
    assert SHA256_PATTERN.fullmatch(router["pypi_alternative"]["sha256"])


def test_sglang_wheel_hash_matches_the_pypi_release(manifest):
    wheel = manifest["packages"]["sglang"]["wheel"]
    assert wheel["filename"] == "sglang-0.5.22-cp312-cp312-manylinux_2_34_x86_64.whl"
    assert wheel["sha256"] == "3505e3744366201296f94d244b3e7d3b0bb91b69726dc15e994070adb338ea2f"


def test_dockerfile_reproduces_the_h100_overlay(manifest, extension_build):
    dockerfile_rel = Path("docker/Dockerfile.qwen3_6_miles_h100")
    dockerfile = ROOT / dockerfile_rel
    assert dockerfile.is_file(), f"missing {dockerfile_rel.as_posix()}"
    text = dockerfile.read_text(encoding="utf-8")
    non_comment = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))

    assert "FROM nvcr.io/nvidia/pytorch:25.06-cu12.9-py3.12-ubuntu24.04" in text
    assert "crictl inspecti" in text
    assert "UNVERIFIED" in text

    # Venv lives at /opt/venv/miles outside /opt/rl-kernel so bind-mounts do not hide it.
    assert "VIRTUAL_ENV=/opt/venv/miles" in non_comment
    assert "MILES_VENV=/opt/venv/miles" in non_comment
    assert 'PATH="/opt/venv/miles/bin:$PATH"' in non_comment
    assert "/opt/rl-kernel/venv/miles" not in text
    assert "COPY . /opt/rl-kernel" in non_comment

    # Explicit torch==2.14.1+cu130 and no redundant humming-kernels install or broken --hash.
    assert "torch==2.14.1+cu130" in non_comment
    assert "https://download.pytorch.org/whl/cu130" in non_comment
    assert "--hash=" not in non_comment
    assert "humming-kernels" not in non_comment

    # Verified sglang and sglang-router wheels checked via sha256sum before install.
    sglang_wheel = manifest["packages"]["sglang"]["wheel"]
    router_wheel = manifest["packages"]["sglang_router"]["pypi_alternative"]
    assert f"{sglang_wheel['sha256']}  {sglang_wheel['filename']}" in text
    assert f"{router_wheel['sha256']}  {router_wheel['filename']}" in text

    # All three Transformer Engine wheels (including _cu13 and _torch) must be installed explicitly.
    assert "transformer_engine-*.whl" not in non_comment
    for wheel in manifest["packages"]["transformer_engine"]["wheels"]:
        assert f"./{wheel['filename']}" in non_comment

    assert extension_build["build_script"] in text
    for pin, version in CUDA_BUILD_WHEEL_PINS.items():
        assert f"{pin}=={version}" in non_comment
    assert "docker/patch/fla_kda_hoist_next_power_of_2.patch" in non_comment


def test_dockerfile_does_not_build_the_extension_at_image_build_time():
    """docker build runs GPU-less; the extension build belongs to the worker runtime."""

    text = (ROOT / "docker/Dockerfile.qwen3_6_miles_h100").read_text(encoding="utf-8")
    run_lines = [line.strip() for line in text.splitlines() if line.strip().startswith("RUN")]
    for line in run_lines:
        assert "build_h100_ext.sh" not in line or line.startswith("#"), line
