# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json
import os
import shlex
import shutil
import sys

import pytest
import yaml

from rl_engine.integrations.orchestrators.areal import injection, launch
from rl_engine.integrations.orchestrators.areal.worker_entry import (
    CONFIG_FLAG,
    DEFAULT_SERVER_MODULE,
)

ADAPTER_ENV = {
    "RLK_AREAL_CONFIG": "unused",
    "RL_KERNEL_AREAL_STRICT_AT_START": "1",
    "RL_KERNEL_MEGATRON_STRICT_MOE": "1",
    "RL_KERNEL_VLLM_STRICT_MOE": "1",
    "RL_KERNEL_UNRECOGNIZED_SETTING": "1",
    "VIME_RL_KERNEL_UNRECOGNIZED_SETTING": "1",
}


@pytest.mark.parametrize("strategy", ["cmd", "env", "native"])
def test_generated_strict_config_runs_stock_rpc_in_off_mode(tmp_path, monkeypatch, strategy):
    stock = [sys.executable, "-m", DEFAULT_SERVER_MODULE]
    strict_dir = tmp_path / "strict with spaces"
    user_path = os.pathsep.join([str(tmp_path), f"{strict_dir}-unrelated"])
    source = {
        "scheduler": {"type": "local", "other": "keep"},
        "actor": {
            "backend": "megatron:d1p1t1",
            "path": "test-model",
            "megatron": {"sequence_parallel": False},
            "scheduling_spec": [
                {
                    "cmd": shlex.join(stock),
                    "env_vars": {"PYTHONPATH": user_path, "USER_KEY": "keep"},
                }
            ],
        },
        "rollout": {"backend": "vllm:d1p1t1"},
    }
    input_path = tmp_path / "input.yaml"
    input_path.write_text(yaml.safe_dump(source))
    train = tmp_path / "train.py"
    plan = launch.prepare(
        areal_config=input_path,
        mode="strict",
        injection=strategy,
        work_dir=strict_dir,
        script=str(train),
        real_vocab_size=60,
        canonical_vocab_size=64,
    )
    generated = plan.yaml_path.read_text()
    raw_actor = yaml.safe_load(generated)["actor"]
    raw_spec = raw_actor["scheduling_spec"][0]
    if strategy == "cmd":
        assert shlex.split(raw_spec["cmd"])[2:] == [
            injection.WORKER_ENTRY_MODULE,
            CONFIG_FLAG,
            str(plan.config_path),
        ]
    elif strategy == "env":
        assert raw_spec["env_vars"]["PYTHONPATH"].split(os.pathsep)[0] == str(strict_dir)
    else:
        assert raw_actor["megatron"]["numerics_backend"] == "rl_kernel"

    server = tmp_path / "areal" / "infra" / "rpc" / "rpc_server.py"
    server.parent.mkdir(parents=True)
    (tmp_path / "areal" / "__init__.py").touch()
    marker = tmp_path / "rpc.json"
    server.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        f"assert {injection.WORKER_ENTRY_MODULE!r} not in sys.modules\n"
        f"Path({str(marker)!r}).write_text(json.dumps(sys.argv[1:]))\n"
    )
    train.write_text(
        "import os, shlex, subprocess, sys, yaml\n"
        f"assert not set({list(ADAPTER_ENV)!r}).intersection(os.environ)\n"
        f"assert os.environ['PYTHONPATH'] == {user_path!r}\n"
        "with open(sys.argv[2]) as config:\n"
        "    spec = yaml.safe_load(config)['actor']['scheduling_spec'][0]\n"
        "env = {**os.environ, **spec['env_vars']}\n"
        "subprocess.run([*shlex.split(spec['cmd']), '--scheduler-test', 'two words'], "
        "env=env, check=True)\n"
    )
    for name, value in ADAPTER_ENV.items():
        monkeypatch.setenv(name, value)
    if strategy == "env":
        monkeypatch.setenv("RLK_AREAL_CONFIG", str(plan.config_path))
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(strict_dir), user_path]))
    else:
        monkeypatch.setenv("PYTHONPATH", user_path)

    moved = tmp_path / "moved"
    moved.mkdir()
    moved_yaml = shutil.copy2(plan.yaml_path, moved)
    shutil.copy2(plan.config_path, moved)
    monkeypatch.delenv("RLK_AREAL_CONFIG", raising=False)
    if strategy == "env":
        monkeypatch.setenv("RLK_AREAL_CONFIG", str(moved / launch.CONFIG_FILE_NAME))
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(moved), user_path]))

    off_dir = tmp_path / "off"
    assert (
        launch.main(
            [
                "--areal-config",
                str(moved_yaml),
                "--mode",
                "off",
                "--work-dir",
                str(off_dir),
                "--script",
                str(train),
            ]
        )
        == 0
    )
    result = yaml.safe_load((off_dir / launch.CONFIG_YAML_NAME).read_text())
    assert result["scheduler"] == source["scheduler"]
    actor = result["actor"]
    assert actor["path"] == "test-model"
    assert actor["megatron"]["sequence_parallel"] is False
    assert "numerics_backend" not in actor["megatron"]
    assert "numerics_options" not in actor["megatron"]
    assert "enable_chunked_logits" not in actor["megatron"]
    assert "lm_head_loss_chunk_size" not in actor["megatron"]
    assert shlex.split(actor["scheduling_spec"][0]["cmd"]) == stock
    assert actor["scheduling_spec"][0]["env_vars"] == {"PYTHONPATH": user_path, "USER_KEY": "keep"}
    assert json.loads(marker.read_text()) == ["--scheduler-test", "two words"]
    assert plan.yaml_path.read_text() == generated


@pytest.mark.parametrize("as_string", [True, False])
def test_off_preserves_worker_rpc_arguments_and_command_shape(as_string):
    worker = [
        "/some path/custom-python",
        "-m",
        injection.WORKER_ENTRY_MODULE,
        "--port",
        "3210",
        f"{CONFIG_FLAG}=/strict config.json",
        "--",
        "two words",
    ]
    unrelated = ["python", "-m", "custom.rpc", "--rlk-configuration", "keep"]
    document = {
        "ref": {
            "scheduling_spec": [
                {"cmd": shlex.join(worker) if as_string else worker},
                {"cmd": unrelated},
            ]
        }
    }

    clean = injection.clean_off_environment(document, worker_python=worker[0])
    command, custom = clean["ref"]["scheduling_spec"]
    stock = [worker[0], "-m", DEFAULT_SERVER_MODULE, "--port", "3210", "--", "two words"]
    assert command["cmd"] == (shlex.join(stock) if as_string else stock)
    assert custom["cmd"] == unrelated


@pytest.mark.parametrize(
    "command",
    [
        f"python -m {injection.WORKER_ENTRY_MODULE}",
        f"python -m {injection.WORKER_ENTRY_MODULE} {CONFIG_FLAG} --port 32",
        f"python -m {injection.WORKER_ENTRY_MODULE} {CONFIG_FLAG} 'open",
        ["python", "-m", injection.WORKER_ENTRY_MODULE, CONFIG_FLAG],
        ["python", "custom.py", f"{CONFIG_FLAG}=config.json"],
        f"python custom.py {CONFIG_FLAG} config.json",
    ],
)
def test_off_rejects_partial_wrappers_and_orphan_config_flags(command):
    document = {"rollout": {"scheduling_spec": [{}, {"cmd": command}]}}
    with pytest.raises(ValueError, match=r"rollout\.scheduling_spec\[1\]\.cmd"):
        injection.clean_off_environment(document)


def test_off_removes_a_bootstrap_only_pythonpath(tmp_path):
    assert (
        injection.clean_off_env_vars(
            {
                "PYTHONPATH": str(tmp_path),
                "RLK_AREAL_CONFIG": str(tmp_path / launch.CONFIG_FILE_NAME),
            }
        )
        == {}
    )


@pytest.mark.parametrize(
    "user_config",
    [
        {"lm_head_loss_chunk_size": 0},
        {"lm_head_loss_chunk_size": 512},
        {"enable_chunked_logits": True},
        {"enable_chunked_logits": None, "lm_head_loss_chunk_size": 0},
    ],
)
def test_off_restores_only_injected_chunked_keys(tmp_path, monkeypatch, user_config):
    source = tmp_path / "source.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "scheduler": {"type": "local"},
                "actor": {"backend": "megatron:d1p1t1", "megatron": user_config},
                "rollout": {"backend": "vllm:d1p1t1"},
            }
        )
    )
    generated = tmp_path / "strict" / "custom.yaml"
    assert (
        launch.main(
            [
                "--mode",
                "strict",
                "--injection",
                "native",
                "--script",
                "train.py",
                "--dry-run",
                "--areal-config",
                str(source),
                "--output",
                str(generated),
                "--real-vocab-size",
                "60",
                "--canonical-vocab-size",
                "64",
            ]
        )
        == 0
    )
    monkeypatch.setenv(
        "RLK_AREAL_CONFIG", str(generated.with_name(f"{generated.name}.{launch.CONFIG_FILE_NAME}"))
    )
    generated_yaml = generated.read_text()
    unrelated = generated.with_name("unrelated.yaml")
    unrelated.write_text(generated_yaml + "# Different content\n")
    for config, matches in ((generated, True), (unrelated, False)):
        off = launch.prepare(
            areal_config=config,
            mode="off",
            work_dir=tmp_path / "off",
            script="train.py",
        )
        result = yaml.safe_load(off.yaml_path.read_text())
        expected = user_config if matches else yaml.safe_load(generated_yaml)["actor"]["megatron"]
        assert result["actor"]["megatron"] == {
            k: v for k, v in expected.items() if k not in ("numerics_backend", "numerics_options")
        }


@pytest.mark.parametrize("pythonpath", ["/work:/src", ":/work::", "", None])
def test_repeated_env_injection_restores_exact_pythonpath(tmp_path, pythonpath):
    environmental = {} if pythonpath is None else {"PYTHONPATH": pythonpath}
    config = {"actor": {"scheduling_spec": [{"env_vars": environmental}]}}
    settings = launch.ArealConfig.from_mapping({launch.MODE_FIELD: "strict"})
    for name in ("a", "b"):
        directory = tmp_path / name
        config, _ = injection.EnvHookInjection().rewrite(
            config,
            config=settings,
            python=sys.executable,
            config_path=directory / launch.CONFIG_FILE_NAME,
        )
        env = config["actor"]["scheduling_spec"][0]["env_vars"]
        expected = str(directory) if pythonpath is None else f"{directory}:{pythonpath}"
        assert env["PYTHONPATH"] == expected
    assert (
        injection.clean_off_environment(config)["actor"]["scheduling_spec"][0]["env_vars"]
        == environmental
    )


def test_off_removes_only_the_first_pythonpath_entry():
    env = {"PYTHONPATH": "/work:/work:/src", "RLK_AREAL_CONFIG": "/work/config.json"}
    assert injection.clean_off_env_vars(env) == {"PYTHONPATH": "/work:/src"}


@pytest.mark.parametrize("prefix", ["env -S", "bash -c", "echo"])
def test_off_rejects_indirect_worker_commands(prefix):
    worker = f"python -m {injection.WORKER_ENTRY_MODULE} {CONFIG_FLAG} /config.json"
    for cmd in (f"{prefix} {shlex.quote(worker)}", f"{prefix} {worker}"):
        with pytest.raises(ValueError, match=r"actor\.scheduling_spec\[0\]\.cmd"):
            injection.clean_off_environment({"actor": {"scheduling_spec": [{"cmd": cmd}]}})


def test_off_rejects_duplicate_worker_config_flags():
    cmd = f"python -m {injection.WORKER_ENTRY_MODULE} {CONFIG_FLAG} /a {CONFIG_FLAG}=/b"
    with pytest.raises(ValueError, match=r"actor\.scheduling_spec\[0\]\.cmd"):
        injection.clean_off_environment({"actor": {"scheduling_spec": [{"cmd": cmd}]}})


@pytest.mark.parametrize("prefix", ["env -S", "echo", "orphan"])
def test_off_validates_disabled_reference_commands(prefix, monkeypatch):
    monkeypatch.delenv("UNUSED_KEY", raising=False)
    worker = f"python -m {injection.WORKER_ENTRY_MODULE} {CONFIG_FLAG} /config.json"
    command = (
        f"python custom.py {CONFIG_FLAG} /config.json"
        if prefix == "orphan"
        else (f"{prefix} {shlex.quote(worker)}")
    )
    document = {
        "actor": {"kl_ctl": 0},
        "ref": {
            "path": "${oc.env:UNUSED_KEY}",
            "scheduling_spec": [{}, {"cmd": command}],
        },
    }

    with pytest.raises(ValueError, match=r"ref\.scheduling_spec\[1\]\.cmd"):
        injection.clean_off_environment(document)


def test_off_scrubs_disabled_reference_without_resolving_its_model_path(monkeypatch):
    monkeypatch.delenv("UNUSED_KEY", raising=False)
    path = "${oc.env:UNUSED_KEY}"
    document = {
        "actor": {"kl_ctl": 0},
        "ref": {
            "path": path,
            "scheduling_spec": [{"env_vars": {**ADAPTER_ENV, "KEEP": "yes"}}],
            "megatron": {"numerics_backend": "rl_kernel", "sequence_parallel": False},
        },
    }

    assert injection.clean_off_environment(document)["ref"] == {
        "path": path,
        "scheduling_spec": [{"env_vars": {"KEEP": "yes"}}],
        "megatron": {"sequence_parallel": False},
    }


@pytest.mark.parametrize("rollout_spec", [{}, {"scheduling_spec": None}, {"scheduling_spec": []}])
def test_native_off_restores_inherited_chunked_keys_and_synthetic_rollout(tmp_path, rollout_spec):
    document = {
        "scheduler": {"type": "local"},
        "actor": {"backend": "megatron:d1p1t1", "megatron": {"sequence_parallel": False}},
        "ref": {"backend": "megatron:d2p1t1", "megatron": "${actor.megatron}"},
        "rollout": {"backend": "vllm:d1p1t1", **rollout_spec},
    }
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(document))
    strict = launch.prepare(
        areal_config=source,
        mode="strict",
        injection="native",
        work_dir=tmp_path / "strict",
        script="train.py",
        real_vocab_size=60,
        canonical_vocab_size=64,
    )
    generated = yaml.safe_load(strict.yaml_path.read_text())
    assert generated["rollout"]["scheduling_spec"]
    provenance = json.loads(strict.config_path.read_text())["rl_kernel_areal_provenance"]
    edits = provenance["chunked_edits"]
    assert edits["actor"] == edits["ref"]
    assert set(edits["ref"]) == {"enable_chunked_logits", "lm_head_loss_chunk_size"}

    off = launch.prepare(
        areal_config=strict.yaml_path, mode="off", work_dir=tmp_path / "off", script="train.py"
    )
    restored = yaml.safe_load(off.yaml_path.read_text())
    for role in ("actor", "ref"):
        assert restored[role]["megatron"] == document["actor"]["megatron"]
    assert restored["rollout"] == document["rollout"]


def test_off_uses_the_input_yamls_sidecar_for_identical_generated_configs(tmp_path, monkeypatch):
    plans = {}
    for chunk_size in (0, 1024):
        source = tmp_path / f"source-{chunk_size}.yaml"
        source.write_text(
            yaml.safe_dump(
                {
                    "scheduler": {"type": "local"},
                    "actor": {
                        "backend": "megatron:d1p1t1",
                        "megatron": {"lm_head_loss_chunk_size": chunk_size},
                    },
                    "rollout": {"backend": "vllm:d1p1t1"},
                }
            )
        )
        plans[chunk_size] = launch.prepare(
            areal_config=source,
            mode="strict",
            injection="native",
            work_dir=tmp_path / f"strict-{chunk_size}",
            script="train.py",
            real_vocab_size=60,
            canonical_vocab_size=64,
        )

    assert plans[0].yaml_path.read_bytes() == plans[1024].yaml_path.read_bytes()
    monkeypatch.setenv("RLK_AREAL_CONFIG", str(plans[0].config_path))
    for chunk_size, strict in plans.items():
        off = tmp_path / f"off-{chunk_size}"
        assert (
            launch.main(
                [
                    "--areal-config",
                    str(strict.yaml_path),
                    "--mode",
                    "off",
                    "--work-dir",
                    str(off),
                    "--script",
                    "train.py",
                    "--dry-run",
                ]
            )
            == 0
        )
        restored = yaml.safe_load((off / launch.CONFIG_YAML_NAME).read_text())
        assert restored["actor"]["megatron"]["lm_head_loss_chunk_size"] == chunk_size

    plans[1024].config_path.unlink()
    off_without_sidecar = launch.prepare(
        areal_config=plans[1024].yaml_path,
        mode="off",
        work_dir=tmp_path / "off-without-sidecar",
        script="train.py",
    )
    restored = yaml.safe_load(off_without_sidecar.yaml_path.read_text())
    assert restored["actor"]["megatron"]["lm_head_loss_chunk_size"] == 1024


def test_off_restores_identical_outputs_in_the_same_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("RLK_AREAL_CONFIG", raising=False)
    directory = tmp_path / "strict"
    for name, chunk_size in (("A", 0), ("B", 1024)):
        source = tmp_path / f"baseline-{name}.yaml"
        source.write_text(
            yaml.safe_dump(
                {
                    "scheduler": {"type": "local"},
                    "actor": {
                        "backend": "megatron:d1p1t1",
                        "megatron": {"lm_head_loss_chunk_size": chunk_size},
                    },
                    "rollout": {"backend": "vllm:d1p1t1"},
                }
            )
        )
        launch.prepare(
            areal_config=source,
            mode="strict",
            injection="native",
            output=directory / f"{name}.yaml",
            script="train.py",
            real_vocab_size=60,
            canonical_vocab_size=64,
        )

    assert (directory / "A.yaml").read_bytes() == (directory / "B.yaml").read_bytes()
    for name, chunk_size in (("A", 0), ("B", 1024)):
        output = directory / f"{name}_off.yaml"
        assert (
            launch.main(
                [
                    "--areal-config",
                    str(directory / f"{name}.yaml"),
                    "--mode",
                    "off",
                    "--output",
                    str(output),
                    "--script",
                    "train.py",
                    "--dry-run",
                ]
            )
            == 0
        )
        restored = yaml.safe_load(output.read_text())
        assert restored["actor"]["megatron"] == {"lm_head_loss_chunk_size": chunk_size}

    renamed = directory / "renamed.yaml"
    shutil.copy2(directory / "A.yaml", renamed)
    off = launch.prepare(
        areal_config=renamed, mode="off", work_dir=tmp_path / "off", script="train.py"
    )
    assert yaml.safe_load(off.yaml_path.read_text())["actor"]["megatron"] == {
        "enable_chunked_logits": True,
        "lm_head_loss_chunk_size": 1024,
    }


@pytest.mark.parametrize(
    ("identity", "restored_chunk_size"),
    [("exact", 0), ("hardlink", 0), ("copy", 1024), ("wrong-digest", 1024), ("shell", 1024)],
)
def test_off_prefers_file_bound_embedded_provenance_to_named_sibling(
    tmp_path, monkeypatch, identity, restored_chunk_size
):
    strict = tmp_path / "strict.yaml"
    recorded_dir = tmp_path / "recorded"
    recorded_dir.mkdir()
    embedded = recorded_dir / f"{strict.name}.{launch.CONFIG_FILE_NAME}"
    env = {"RLK_AREAL_CONFIG": str(embedded)} if identity != "shell" else {}
    monkeypatch.delenv("RLK_AREAL_CONFIG", raising=False)
    if identity == "shell":
        monkeypatch.setenv("RLK_AREAL_CONFIG", str(embedded))

    document = {
        "scheduler": {"type": "local"},
        "actor": {
            "backend": "megatron:d1p1t1",
            "megatron": {"lm_head_loss_chunk_size": 4096},
            "scheduling_spec": [{"env_vars": env}],
        },
    }
    strict.write_text(yaml.safe_dump(document), encoding="utf-8")
    digest = hashlib.sha256(strict.read_bytes()).hexdigest()
    recorded_yaml = strict
    if identity == "hardlink":
        recorded_yaml = recorded_dir / strict.name
        recorded_yaml.hardlink_to(strict)
    elif identity == "copy":
        recorded_yaml = recorded_dir / strict.name
        shutil.copyfile(strict, recorded_yaml)

    def provenance(path, yaml_digest, original):
        return {
            "rl_kernel_areal_provenance": {
                "provenance_by_output": {
                    strict.name: {
                        "yaml_path": str(path),
                        "yaml_sha256": yaml_digest,
                        "restoration": {
                            "chunked_edits": {
                                "actor": {
                                    "lm_head_loss_chunk_size": {
                                        "written": 4096,
                                        "original": original,
                                    }
                                }
                            }
                        },
                    }
                }
            }
        }

    embedded.write_text(
        json.dumps(
            provenance(recorded_yaml, "0" * 64 if identity == "wrong-digest" else digest, 0)
        ),
        encoding="utf-8",
    )
    shared = strict.with_name(launch.CONFIG_FILE_NAME)
    shared.write_text(
        json.dumps(provenance(tmp_path / "other-run" / strict.name, digest, 1024)), encoding="utf-8"
    )
    output = tmp_path / "off.yaml"
    assert (
        launch.main(
            [
                "--areal-config",
                str(strict),
                "--mode",
                "off",
                "--output",
                str(output),
                "--script",
                "train.py",
                "--dry-run",
            ]
        )
        == 0
    )
    restored = yaml.safe_load(output.read_bytes())
    assert restored["actor"]["megatron"] == {"lm_head_loss_chunk_size": restored_chunk_size}


def test_off_uses_sidecar_embedded_in_scheduling_env(tmp_path, monkeypatch):
    monkeypatch.delenv("RLK_AREAL_CONFIG", raising=False)
    source = tmp_path / "source.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "scheduler": {"type": "local"},
                "actor": {
                    "backend": "megatron:d1p1t1",
                    "megatron": {"lm_head_loss_chunk_size": 0},
                    "scheduling_spec": [{"env_vars": {"RLK_AREAL_CONFIG": "embedded.json"}}],
                },
                "rollout": {"backend": "vllm:d1p1t1"},
            }
        )
    )
    strict = launch.prepare(
        areal_config=source,
        mode="strict",
        injection="native",
        work_dir=tmp_path / "strict",
        script="train.py",
        real_vocab_size=60,
        canonical_vocab_size=64,
    )
    strict.config_path.rename(strict.yaml_path.with_name("embedded.json"))
    off = launch.prepare(
        areal_config=strict.yaml_path, mode="off", work_dir=tmp_path / "off", script="train.py"
    )
    assert yaml.safe_load(off.yaml_path.read_text())["actor"]["megatron"] == {
        "lm_head_loss_chunk_size": 0
    }


def test_native_off_preserves_omitted_and_explicit_empty_scheduling_env(tmp_path):
    specs = [{}, {"env_vars": {}}, {"env_vars": {"KEEP": "user"}}]
    document = {
        "scheduler": {"type": "local"},
        "actor": {"backend": "megatron:d1p1t1", "scheduling_spec": specs},
        "ref": {"backend": "megatron:d1p1t1", "scheduling_spec": specs},
        "rollout": {"backend": "vllm:d1p1t1", "scheduling_spec": specs},
    }
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(document))
    for name in ("strict", "strict-again"):
        strict = launch.prepare(
            areal_config=source,
            mode="strict",
            injection="native",
            work_dir=tmp_path / name,
            script="train.py",
            real_vocab_size=60,
            canonical_vocab_size=64,
        )
        source = strict.yaml_path

    off = launch.prepare(
        areal_config=source, mode="off", work_dir=tmp_path / "off", script="train.py"
    )
    restored = yaml.safe_load(off.yaml_path.read_text())
    for role in ("actor", "ref", "rollout"):
        assert restored[role]["scheduling_spec"] == specs

    provenance = json.loads(strict.config_path.read_text())["rl_kernel_areal_provenance"]
    assert provenance["created_env_vars"] == {"rollout": [0]}


@pytest.mark.parametrize("strategy", ["cmd", "env"])
@pytest.mark.parametrize("mode", ["off", "observe", "strict"])
def test_explicit_outputs_keep_worker_runtime_config_isolated(tmp_path, strategy, mode):
    document = {
        "scheduler": {"type": "local"},
        "actor": {"backend": "megatron:d1p1t1", "scheduling_spec": [{}]},
        "rollout": {"backend": "vllm:d1p1t1"},
    }
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(document))
    options = dict(
        areal_config=source,
        injection=strategy,
        script="train.py",
    )
    vocab = dict(canonical_vocab_size=64, real_vocab_size=60)
    strict = launch.prepare(**options, **vocab, mode="strict", output=tmp_path / "run.yaml")
    original = strict.config_path.read_bytes()
    sibling = launch.prepare(
        **options,
        **(vocab if mode == "strict" else {}),
        mode=mode,
        output=tmp_path / "run.yml",
        readback_dir=str(tmp_path / "readback"),
    )

    assert strict.config_path != sibling.config_path
    assert strict.config_path.read_bytes() == original
    assert json.loads(original)[launch.MODE_FIELD] == "strict"
    assert json.loads(sibling.config_path.read_bytes())[launch.MODE_FIELD] == mode
    for plan in (strict, sibling):
        if plan.mode == "off":
            continue
        spec = yaml.safe_load(plan.yaml_path.read_bytes())["actor"]["scheduling_spec"][0]
        if strategy == "cmd":
            config_path = shlex.split(spec["cmd"])[-1]
        else:
            config_path = spec["env_vars"]["RLK_AREAL_CONFIG"]
        assert config_path == str(plan.config_path)


def test_off_default_output_preserves_legacy_runtime_config(tmp_path):
    legacy_config = tmp_path / launch.CONFIG_FILE_NAME
    legacy_data = {
        launch.MODE_FIELD: "strict",
        "rl_kernel_areal_provenance": {
            "yaml_path": str(tmp_path / "active.yaml"),
            "sha256": "active-digest",
        },
    }
    legacy_config.write_text(json.dumps(legacy_data))
    source = tmp_path / "source.yaml"
    source.write_text("scheduler: {type: local}\n")

    off = launch.prepare(areal_config=source, mode="off", work_dir=tmp_path, script="train.py")

    assert off.config_path != legacy_config
    assert json.loads(legacy_config.read_bytes()) == legacy_data
    assert json.loads(off.config_path.read_bytes())[launch.MODE_FIELD] == "off"


@pytest.mark.parametrize("fallback", ["embedded", "shell"])
def test_off_stops_on_ambiguous_legacy_sibling_even_with_fallback(tmp_path, monkeypatch, fallback):
    sibling_dir = tmp_path / "siblings"
    sibling_dir.mkdir()
    copied = sibling_dir / "B_copy.yaml"
    external = tmp_path / "old.json"
    monkeypatch.delenv("RLK_AREAL_CONFIG", raising=False)
    spec = {"env_vars": {"RLK_AREAL_CONFIG": str(external)}} if fallback == "embedded" else {}
    document = {
        "scheduler": {"type": "local"},
        "actor": {
            "megatron": {"enable_chunked_logits": True},
            "scheduling_spec": [spec],
        },
    }
    copied.write_text(yaml.safe_dump(document))
    digest = hashlib.sha256(copied.read_bytes()).hexdigest()

    def entry(path, original):
        return {
            "yaml_path": str(path),
            "yaml_sha256": digest,
            "restoration": {
                "chunked_edits": {
                    "actor": {"enable_chunked_logits": {"written": True, "original": original}}
                }
            },
        }

    a = entry(sibling_dir / "A.yaml", False)
    b = entry(sibling_dir / "B.yaml", None)
    legacy = sibling_dir / launch.CONFIG_FILE_NAME
    legacy.write_text(
        json.dumps(
            {"rl_kernel_areal_provenance": {"provenance_by_output": {"A.yaml": a, "B.yaml": b}}}
        )
    )
    external.write_text(
        json.dumps(
            {
                "rl_kernel_areal_provenance": {
                    "provenance_by_output": {copied.name: entry(copied, False)}
                }
            }
        )
    )
    if fallback == "shell":
        monkeypatch.setenv("RLK_AREAL_CONFIG", str(external))

    def off(output):
        return launch.prepare(
            areal_config=copied, mode="off", script="train.py", output=tmp_path / output
        )

    restored = off("ambiguous-off.yaml")
    assert yaml.safe_load(restored.yaml_path.read_bytes())["actor"]["megatron"] == {
        "enable_chunked_logits": True
    }
    legacy.unlink()
    restored = off("unambiguous-off.yaml")
    assert yaml.safe_load(restored.yaml_path.read_bytes())["actor"]["megatron"] == {
        "enable_chunked_logits": False
    }


@pytest.mark.parametrize("strategy", ["cmd", "env", "native"])
@pytest.mark.parametrize("baseline_env", [{}, {"env_vars": {}}, {"env_vars": {"KEEP": "user"}}])
def test_off_restores_scheduling_env_across_strategies(tmp_path, strategy, baseline_env):
    specs = [baseline_env, {"env_vars": {}}]
    document = {
        "scheduler": {"type": "local"},
        "actor": {
            "backend": "megatron:d1p1t1",
            "kl_ctl": 0.1,
            "megatron": {"sequence_parallel": False},
            "scheduling_spec": specs,
        },
        "ref": {"backend": "megatron:d1p1t1", "scheduling_spec": specs},
        "rollout": {"backend": "vllm:d1p1t1", "scheduling_spec": specs},
    }
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(document))
    strict = launch.prepare(
        areal_config=source,
        mode="strict",
        injection=strategy,
        output=tmp_path / "strict.yaml",
        script="train.py",
        real_vocab_size=60,
        canonical_vocab_size=64,
    )
    provenance = json.loads(strict.config_path.read_bytes())["rl_kernel_areal_provenance"]
    injected_roles = {"cmd": ("actor", "ref"), "env": ("actor",), "native": ("rollout",)}
    assert provenance["created_env_vars"] == (
        {role: [0] for role in injected_roles[strategy]} if not baseline_env else {}
    )

    off = launch.prepare(
        areal_config=strict.yaml_path,
        mode="off",
        output=tmp_path / "off.yaml",
        script="train.py",
    )
    restored = yaml.safe_load(off.yaml_path.read_bytes())
    for role in ("actor", "ref", "rollout"):
        for before, after in zip(specs, restored[role]["scheduling_spec"], strict=True):
            assert after.get("env_vars") == before.get("env_vars")
            assert ("env_vars" in after) == ("env_vars" in before)


def _provenance_collision_fixture(tmp_path, *, reference=None):
    source_dir = tmp_path / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    source = source_dir / "input.yaml"
    env = {} if reference is None else {"RLK_AREAL_CONFIG": reference}
    document = {
        "scheduler": {"type": "local"},
        "actor": {
            "backend": "megatron:d1p1t1",
            "megatron": {"enable_chunked_logits": True, "lm_head_loss_chunk_size": 1024},
            "scheduling_spec": [{"env_vars": env}],
        },
        "rollout": {"backend": "vllm:d1p1t1", "scheduling_spec": [{"env_vars": {}}]},
    }
    source.write_bytes(yaml.safe_dump(document).encode("utf-8"))
    return source


def _write_collision_sidecar(source, sidecar, *, output_name=None):
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    restoration = {
        "chunked_edits": {"actor": {"enable_chunked_logits": {"written": True, "original": False}}}
    }
    if output_name is None:
        provenance = {"yaml_path": str(source.resolve()), "sha256": digest, **restoration}
    else:
        provenance = {
            "provenance_by_output": {
                output_name: {
                    "yaml_path": str(source.resolve()),
                    "yaml_sha256": digest,
                    "restoration": restoration,
                }
            }
        }
    sidecar.write_text(json.dumps({"rl_kernel_areal_provenance": provenance}), encoding="utf-8")
    return sidecar


def _attempt_collision(
    source,
    *,
    output=None,
    verify_output=None,
    work_dir=None,
    injection="native",
    entrypoint="prepare",
):
    if entrypoint == "prepare":
        return launch.prepare(
            areal_config=source,
            mode="off",
            output=output,
            verify_output=verify_output,
            work_dir=work_dir,
            injection=injection,
            script="train.py",
        )
    args = [
        "--areal-config",
        str(source),
        "--mode",
        "off",
        "--injection",
        injection,
        "--script",
        "train.py",
    ]
    if output is not None:
        args.extend(["--output", str(output)])
    if verify_output is not None:
        args.extend(["--verify-output", str(verify_output)])
    if work_dir is not None:
        args.extend(["--work-dir", str(work_dir)])
    if entrypoint == "dry-run":
        args.append("--dry-run")

    def should_not_run(command, environment):
        pytest.fail("the aliased output reached the launcher")

    return launch.main(args, run=should_not_run)


def test_cli_dry_run_protects_direct_provenance_sidecar(tmp_path):
    source = _provenance_collision_fixture(tmp_path)
    sidecar = _write_collision_sidecar(
        source, source.with_name(f"{source.name}.{launch.CONFIG_FILE_NAME}")
    )
    before = sidecar.read_bytes()
    with pytest.raises(SystemExit, match="must differ from"):
        _attempt_collision(source, output=sidecar, entrypoint="dry-run")
    assert sidecar.read_bytes() == before


@pytest.mark.parametrize(
    ("output_kind", "injection"),
    [
        ("yaml", "native"),
        ("runtime-json", "native"),
        ("runtime-lock", "native"),
        ("sitecustomize", "env"),
        ("verify-output", "native"),
    ],
)
def test_prepare_protects_embedded_sidecar_from_every_output(tmp_path, output_kind, injection):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    if output_kind == "yaml":
        output = sidecar = output_dir / "generated.yaml"
        verify = None
    elif output_kind == "runtime-json":
        output = output_dir / "generated"
        sidecar = output.with_name(f"{output.name}.{launch.CONFIG_FILE_NAME}")
        verify = None
    elif output_kind == "runtime-lock":
        output = output_dir / "generated-lock"
        sidecar = output.with_name(f"{output.name}.rlk-areal-config.lock")
        verify = None
    elif output_kind == "sitecustomize":
        output, verify = output_dir / "generated.yaml", None
        sidecar = output_dir / launch.SITECUSTOMIZE_NAME
    else:
        output = output_dir / "generated.yaml"
        sidecar = verify = output_dir / "verify-output.json"
    reference = os.path.relpath(sidecar, tmp_path / "source")
    source = _provenance_collision_fixture(tmp_path, reference=reference)
    _write_collision_sidecar(source, sidecar)
    before = sidecar.read_bytes()
    with pytest.raises(SystemExit, match="must differ from"):
        _attempt_collision(source, output=output, verify_output=verify, injection=injection)
    assert sidecar.read_bytes() == before


@pytest.mark.parametrize("alias", ["direct", "relative", "symlink", "hardlink"])
@pytest.mark.parametrize("entrypoint", ["prepare", "main", "dry-run"])
def test_off_rejects_verify_output_alias_and_still_restores_strict_input(
    tmp_path, monkeypatch, alias, entrypoint
):
    document = {
        "scheduler": {"type": "local"},
        "actor": {
            "backend": "megatron:d1p1t1",
            "megatron": {"lm_head_loss_chunk_size": 0},
        },
        "rollout": {"backend": "vllm:d1p1t1"},
    }
    source = tmp_path / "input.yaml"
    source.write_text(yaml.safe_dump(document))
    strict = launch.prepare(
        areal_config=source,
        mode="strict",
        injection="native",
        work_dir=tmp_path / "strict",
        script="train.py",
        real_vocab_size=60,
        canonical_vocab_size=64,
    )
    sidecar = strict.config_path
    assert sidecar.name == launch.CONFIG_FILE_NAME
    yaml_before, sidecar_before = strict.yaml_path.read_bytes(), sidecar.read_bytes()
    generated = yaml.safe_load(yaml_before)
    assert generated["actor"]["megatron"]["enable_chunked_logits"] is True
    assert generated["actor"]["megatron"]["lm_head_loss_chunk_size"] > 0
    assert generated["rollout"]["scheduling_spec"]

    if alias == "direct":
        verdict = sidecar
    elif alias == "relative":
        monkeypatch.chdir(tmp_path)
        verdict = sidecar.relative_to(tmp_path)
    else:
        verdict = tmp_path / "alias.json"
        if alias == "symlink":
            verdict.symlink_to(sidecar)
        else:
            verdict.hardlink_to(sidecar)

    rejected = tmp_path / "rejected"
    with pytest.raises(SystemExit, match=r"--verify-output .* must differ from"):
        _attempt_collision(
            strict.yaml_path, verify_output=verdict, work_dir=rejected, entrypoint=entrypoint
        )
    assert not rejected.exists()
    assert strict.yaml_path.read_bytes() == yaml_before
    assert sidecar.read_bytes() == sidecar_before

    off = launch.prepare(
        areal_config=strict.yaml_path, mode="off", work_dir=tmp_path / "off", script="train.py"
    )
    restored = yaml.safe_load(off.yaml_path.read_bytes())
    assert restored["actor"]["megatron"] == document["actor"]["megatron"]
    assert restored["rollout"] == document["rollout"]


def test_prepare_protects_shell_configured_sidecar(tmp_path, monkeypatch):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    source = _provenance_collision_fixture(tmp_path)
    sidecar = _write_collision_sidecar(source, output_dir / "shell.json")
    monkeypatch.setenv("RLK_AREAL_CONFIG", str(sidecar))
    before = sidecar.read_bytes()
    with pytest.raises(SystemExit, match="must differ from"):
        _attempt_collision(source, output=sidecar, entrypoint="main")
    assert sidecar.read_bytes() == before


def test_prepare_protects_present_shared_sibling_sidecar(tmp_path):
    source = _provenance_collision_fixture(tmp_path)
    shared = _write_collision_sidecar(
        source, source.parent / launch.CONFIG_FILE_NAME, output_name=launch.CONFIG_YAML_NAME
    )
    before = shared.read_bytes()
    with pytest.raises(SystemExit, match="must differ from"):
        _attempt_collision(source, work_dir=source.parent)
    assert shared.read_bytes() == before
    assert not (source.parent / launch.CONFIG_YAML_NAME).exists()


@pytest.mark.parametrize("fallback", ["embedded", "shell"])
def test_prepare_protects_external_candidate_when_shared_sibling_wins(
    tmp_path, monkeypatch, fallback
):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    external = output_dir / "external.json"
    reference = os.path.relpath(external, tmp_path / "source") if fallback == "embedded" else None
    source = _provenance_collision_fixture(tmp_path, reference=reference)
    _write_collision_sidecar(source, external)
    shared = _write_collision_sidecar(
        source, source.parent / launch.CONFIG_FILE_NAME, output_name=source.name
    )
    if fallback == "shell":
        monkeypatch.setenv("RLK_AREAL_CONFIG", str(external))
    else:
        monkeypatch.delenv("RLK_AREAL_CONFIG", raising=False)
    external_before, shared_before = external.read_bytes(), shared.read_bytes()
    with pytest.raises(SystemExit, match="must differ from"):
        _attempt_collision(source, output=external)
    assert external.read_bytes() == external_before
    assert shared.read_bytes() == shared_before
