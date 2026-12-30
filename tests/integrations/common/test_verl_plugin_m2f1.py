# SPDX-License-Identifier: Apache-2.0
"""CPU evidence-contract checks; no AMD training or capacity claim."""

import copy
import json

import pytest
import torch

from rl_engine.integrations.orchestrators.verl.generated_batches import request_seed
from rl_engine.integrations.orchestrators.verl.m2f1 import (
    strict_response_parity,
    validate_actor_placement,
)
from rl_engine.integrations.orchestrators.verl.m2f1_report import verify_run
from rl_engine.integrations.orchestrators.verl.plugin_launch import (
    EXECUTABLE_PROFILES,
    launch_plan,
    load_profile,
    m2f1_arguments,
    runtime_preflight,
)


def node_ips(name):
    return [f"node{i}" for i in range(load_profile(name)["hardware"]["nodes"])]


def placement(name="M2F-1"):
    """Records as Megatron orders ranks (tp-cp-ep-dp-pp, TP=CP=1): EP rank = dp % EP, expert DP = dp // EP."""  # noqa: E501
    actor = load_profile(name)["actor"]
    architecture = "gfx950" if name.startswith("M1F") else "gfx942"
    dense, ep, stages = actor["dense_dp"], actor["ep"], actor["pp"]
    records = []
    for rank in range(stages * dense):
        pp, dp = divmod(rank, dense)
        node, gpu = divmod(rank, 8)
        stage = pp * dense
        records.append(
            dict(
                rank=rank,
                pp=pp,
                dp=dp,
                ep=dp % ep,
                expert_dp=dp // ep,
                node_ip=f"node{node}",
                physical_gpu=gpu,
                device=dict(pci_bus_id=str(gpu), architecture=f"{architecture}:sramecc+"),
                runtime=dict(commit="CPU_FIXTURE"),
                groups=dict(
                    dp=list(range(stage, stage + dense)),
                    ep=[stage + dp // ep * ep + i for i in range(ep)],
                    pp=[dp + p * dense for p in range(stages)],
                    expert_dp=[stage + dp % ep + i * ep for i in range(dense // ep)],
                ),
            )
        )
    return records


@pytest.mark.parametrize(
    "field,value",
    [
        ("node_ip", "wrong"),
        ("physical_gpu", 7),
        ("ep", 1),
        ("expert_dp", 1),
        ("device", dict(pci_bus_id="0", architecture="gfx90a")),
        ("runtime", dict(commit="other")),
        ("groups", {}),
    ],
)
@pytest.mark.parametrize("name", EXECUTABLE_PROFILES)
def test_actual_placement_rejects_different_physical_or_communicator_map(name, field, value):
    profile = load_profile(name)
    records = placement(name)
    validate_actor_placement(records, node_ips(name), profile)
    records[0][field] = value
    with pytest.raises(ValueError):
        validate_actor_placement(records, node_ips(name), profile)


@pytest.mark.parametrize("name,other", [("M1F-1", "gfx942"), ("M2F-1", "gfx950")])
def test_placement_rejects_the_architecture_of_the_other_profiles(name, other):
    records = placement(name)
    for record in records:
        record["device"]["architecture"] = other
    with pytest.raises(ValueError, match="operator path"):
        validate_actor_placement(records, node_ips(name), load_profile(name))


def test_expert_dp2_placement_names_the_replica_groups():
    records = placement("M2F-3")
    assert records[5]["ep"] == 1 and records[5]["expert_dp"] == 1
    assert records[5]["groups"]["ep"] == [4, 5, 6, 7]
    assert records[5]["groups"]["expert_dp"] == [1, 5]
    # the M2F-1 grid (expert DP1) is not the M2F-3 grid
    with pytest.raises(ValueError):
        validate_actor_placement(placement("M2F-1"), ["node0", "node1"], load_profile("M2F-3"))


def test_strict_response_bits_include_signed_zero_and_ignore_padding():
    left = torch.tensor([[0.0, -1.0, float("nan")]])
    right = torch.tensor([[0.0, -1.0, 77.0]])
    mask = torch.tensor([[1, 1, 0]])
    assert strict_response_parity(left, right, mask)["compared_tokens"] == 2
    right[0, 0] = -0.0
    with pytest.raises(RuntimeError, match="bit mismatches"):
        strict_response_parity(left, right, mask)
    with pytest.raises(TypeError):
        strict_response_parity(left.bfloat16(), right, mask)
    with pytest.raises(ValueError):
        strict_response_parity(left, left, torch.ones_like(mask))
    with pytest.raises(ValueError):
        strict_response_parity(left, left, mask * 2)


def test_execution_command_requires_explicit_optimizer_and_three_updates(tmp_path):
    plan = launch_plan(
        load_profile("M2F-1"), checkpoint="/model path", train="/train", validation="/val"
    )
    kwargs = dict(
        rl_kernel_commit="a" * 40,
        node_ips=["node0", "node1"],
        ray_address="auto",
        output=tmp_path,
        steps=3,
        learning_rate=1e-4,
        weight_decay=0.0,
    )
    command = m2f1_arguments(plan, **kwargs)
    assert command[:3] == ["python", "-m", "verl.trainer.main_ppo"]
    assert command[6] == "dsv4_rocm_m2f1"
    assert "actor_rollout_ref.actor.optim.weight_decay=0.0" in command
    for bad in (
        dict(steps=2),
        dict(node_ips=["node0", "node0"]),
        dict(node_ips=["node1", "node0"]),
        dict(learning_rate=float("nan")),
        dict(weight_decay=-1.0),
    ):
        with pytest.raises(ValueError):
            m2f1_arguments(plan, **dict(kwargs, **bad))
    one_node = launch_plan(
        load_profile("M1F-1"), checkpoint="/model path", train="/train", validation="/val"
    )
    m2f1_arguments(one_node, **dict(kwargs, node_ips=["node0"]))
    with pytest.raises(ValueError, match="supply 1 ordered"):
        m2f1_arguments(one_node, **kwargs)


def test_preflight_cannot_execute_on_cpu():
    if torch.version.hip:
        pytest.skip("CPU-only negative preflight")
    profile = load_profile("M2F-1")
    with pytest.raises(ValueError, match="pinned ROCm torch"):
        runtime_preflight(profile, "/missing", "/missing", "/missing", ["node0", "node1"], "auto")


@pytest.mark.parametrize("name", EXECUTABLE_PROFILES)
@pytest.mark.parametrize(
    "family,build", [("M1F", "2.12.0+rocm7.14.0a20260608"), ("M2F", "2.13.0+rocm10.0.0")]
)
def test_each_profile_accepts_only_the_runtime_of_its_architecture(
    monkeypatch, name, family, build
):
    monkeypatch.setattr(torch, "__version__", build)
    monkeypatch.setattr(torch.version, "hip", "double")
    monkeypatch.delenv("RL_KERNEL_COMMIT", raising=False)
    # With an accepted torch build the next check is the missing commit.
    match = "RL_KERNEL_COMMIT" if name.startswith(family) else "pinned ROCm torch"
    with pytest.raises(ValueError, match=match):
        runtime_preflight(load_profile(name), "/missing", "/missing", "/missing", [], "auto")


def write_raw_records(root, profile, version, world):
    """Generated batch of version - 1 and the update tensors/losses of the last stage ranks."""
    grpo, rollout = profile["grpo"], profile["rollout"]
    total = grpo["train_batch_prompts"] * grpo["responses_per_prompt"]
    samples = [
        dict(
            id=f"s{i}",
            step=1,
            sample_index=f"row-{i // 16}",
            rollout_n=i % 16,
            sample_key=f"row-{i // 16}-{i % 16}",
            seed=request_seed(f"row-{i // 16}", i % 16),
            prompt_ids=[1, 2],
            response_ids=[3, 4, 5],
            rollout_logprobs=[-0.5, -0.25, -1.0],
            raw_reward=1.0,
            engine_index=[i % rollout["instances"]],
        )
        for i in range(total)
    ]
    directory = root / f"v{version - 1}-generate"
    directory.mkdir()
    (directory / "generated-batch.json").write_text(
        json.dumps(dict(weight_version=version - 1, samples=samples))
    )
    for rank in range(world):
        (root / f"actor-gradients-rank{rank}-v{version}.json").write_text(
            json.dumps(
                {"weight": dict(sha256="a" * 64, l2_norm=1.0, dtype="torch.float32", shape=[2])}
            )
        )
        (root / f"micro-batch-order-rank{rank}-v{version}.json").write_text(
            json.dumps([dict(sample_keys=None, fields_present=[], rows=16)])
        )
    for rank in range(world - profile["actor"]["dense_dp"], world):
        (root / f"native-loss-rank{rank}-v{version}.json").write_text(
            json.dumps([dict(value=0.5, finite=True)])
        )
        torch.save(
            dict(current=torch.zeros(1)), root / f"update-forward-rank{rank}-v{version}-micro0.pt"
        )


def build_receipts(tmp_path, name, with_recording=True):
    def write(file, value):
        (tmp_path / file).write_text(json.dumps(value))

    profile = load_profile(name)
    rollout = profile["rollout"]
    actors = placement(name)
    world = len(actors)
    write(
        "launch.json",
        dict(profile=name, record_raw_data=with_recording, steps=3, node_ips=node_ips(name)),
    )
    write("actor-placement.json", dict(ranks=actors))
    metrics = []
    for version in range(4):
        spec = dict(shape=[16, 2], dtype="torch.bfloat16", sha256=f"{version:064x}")
        write(
            f"policy-v{version}.json",
            dict(weight_version=version, checkpoint="f" * 64, manifest={"embed.weight": spec}),
        )
        for engine in range(rollout["instances"]):
            for tp in range(rollout["tp"]):
                node, gpu = rollout["engine_rank_map"][engine][tp]
                actor = actors[node * 8 + gpu]
                record = {
                    key: actor[key] for key in ("device", "runtime", "node_ip", "physical_gpu")
                }
                record.update(
                    engine=engine,
                    tp_rank=tp,
                    weight_version=version,
                    checkpoint="f" * 64,
                    parameter_load_completed=True,
                    **(dict(gpu_memory_utilization=0.5) if with_recording else {}),
                    sync_seconds=0.1,
                    peak_allocated_bytes=1024,
                    verified_original_tensors={
                        "embed.weight": dict(
                            shape=[16 // rollout["tp"], 2],
                            dtype=spec["dtype"],
                            sha256=f"{tp + version:064x}",
                            logical_sha256=spec["sha256"],
                            tp_partition=dict(
                                axis=0,
                                start=tp * 16 // rollout["tp"],
                                stop=(tp + 1) * 16 // rollout["tp"],
                                logical_shape=spec["shape"],
                            ),
                        )
                    },
                )
                write(f"rollout-engine{engine}-tp{tp}-v{version}.json", record)
        if not version:
            continue
        for rank in range(world):
            write(
                f"actor-rank{rank}-v{version}.json",
                dict(
                    rank=rank,
                    weight_version=version,
                    placement=actors[rank],
                    gradients_finite=True,
                    gradients_nonzero=True,
                    changed_parameters=["weight"],
                    **(
                        dict(
                            grad_norm_before_clipping=1.5,
                            timers=[
                                dict(name="optimizer_step", wall_seconds=0.1, device_seconds=0.1)
                            ],
                        )
                        if with_recording
                        else {}
                    ),
                    peak_allocated_bytes=2048,
                    parity=(
                        []
                        if rank < world - profile["actor"]["dense_dp"]
                        else [
                            dict(
                                compared_tokens=9,
                                mismatch_count=0,
                                mean_abs_logprob_diff=0.0,
                                nonzero_advantages=1,
                            )
                        ]
                    ),
                ),
            )
        if with_recording:
            write_raw_records(tmp_path, profile, version, world)
        metrics.append(
            dict(
                step=version,
                data={"perf/throughput": 100.0, "perf/time_per_step": 1.0, "timing_s/step": 1.0},
            )
        )
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(m) for m in metrics))
    for ip in node_ips(name) if with_recording else ():
        line = dict(t_epoch=1.0, node_ip=ip, phases={"actor-rank0": "actor_idle"}, gpus=[])
        (tmp_path / f"hbm-{ip}.jsonl").write_text(json.dumps(line) + "\n")
    return tmp_path


@pytest.fixture
def receipts(tmp_path):
    return build_receipts(tmp_path, "M2F-1")


@pytest.mark.parametrize("name", [n for n in EXECUTABLE_PROFILES if n != "M2F-1"])
def test_complete_receipts_for_other_executable_profiles(tmp_path, name):
    report = verify_run(build_receipts(tmp_path, name))
    assert report["effective_updates"] == 3 and report["mismatch_count"] == 0
    dense_dp = load_profile(name)["actor"]["dense_dp"]
    assert report["steps"][0]["compared_tokens"] == 9 * dense_dp


def test_four_tp4_engines_must_all_report_and_agree(tmp_path):
    root = build_receipts(tmp_path, "M2F-2")
    path = root / "rollout-engine3-tp3-v2.json"
    record = json.loads(path.read_text())
    record["verified_original_tensors"]["embed.weight"]["sha256"] = "bad"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="disagree"):
        verify_run(root)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        verify_run(root)


def test_complete_receipts_and_performance_window(receipts):
    report = verify_run(receipts)
    assert report["effective_updates"] == 3 and report["mismatch_count"] == 0
    assert report["steps"][0]["compared_tokens"] == 72
    assert report["steps"][0]["tokens_per_second"] == 1600
    assert report["amd_historical_comparison"].startswith("NOT_RUN")
    with pytest.raises(ValueError):
        verify_run(receipts, warmup=1, measured=3)


@pytest.mark.parametrize(
    "name,field,value",
    [
        ("actor-rank8-v2.json", "parity", []),
        ("actor-rank0-v3.json", "changed_parameters", []),
        ("actor-rank1-v1.json", "gradients_nonzero", False),
        ("rollout-engine1-tp7-v3.json", "weight_version", 2),
        ("rollout-engine1-tp0-v1.json", "verified_original_tensors", {}),
        ("rollout-engine0-tp0-v0.json", "checkpoint", "wrong"),
    ],
)
def test_receipts_reject_missing_effective_updates_or_engine_evidence(receipts, name, field, value):
    path = receipts / name
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        verify_run(receipts)


def test_tp_gap_or_cross_engine_byte_difference_fails(receipts):
    path = receipts / "rollout-engine1-tp0-v3.json"
    record = json.loads(path.read_text())
    original = copy.deepcopy(record)
    record["verified_original_tensors"]["embed.weight"]["sha256"] = "bad"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="disagree"):
        verify_run(receipts)
    for engine in range(2):
        original["engine"] = engine
        original["verified_original_tensors"]["embed.weight"]["tp_partition"]["start"] = 1
        (receipts / f"rollout-engine{engine}-tp0-v3.json").write_text(json.dumps(original))
    with pytest.raises(ValueError, match="partition"):
        verify_run(receipts)


def test_recording_worker_seeds_each_request_and_writes_the_raw_sample(tmp_path, monkeypatch):
    pytest.importorskip("verl")
    pytest.importorskip("transfer_queue")
    import asyncio
    import types

    from rl_engine.integrations.orchestrators.verl import recording

    worker_class = recording.RecordingAgentLoopWorker
    base = recording._WORKER_BASE
    seen = {}

    async def fake_run(self, sampling_params, trajectory, *, agent_name, trace=True, **kwargs):
        seen.update(sampling_params=sampling_params, trajectory=trajectory)
        recording._SERVED.get().append(
            (
                "10.0.0.1:8000",
                types.SimpleNamespace(__ray_call__=types.SimpleNamespace(remote=engine_of)),
            )
        )
        final = types.SimpleNamespace(
            prompt_ids=[1, 2],
            response_ids=[3, 4],
            response_mask=[1, 1],
            response_logprobs=[-0.5, -0.25],
            reward_score=1.0,
            extra_fields=dict(
                reward_extra_info=dict(acc=True), min_global_steps=0, max_global_steps=0
            ),
            metrics=types.SimpleNamespace(model_dump=lambda: dict(generate_sequences=0.5)),
        )
        await self._agent_loop_postprocess(final, False, **kwargs)

    async def engine_of(function):
        return 2

    async def no_postprocess(self, output, validate, **kwargs):
        return None

    monkeypatch.setattr(base, "_run_agent_loop", fake_run)
    monkeypatch.setattr(base, "_agent_loop_postprocess", no_postprocess)
    monkeypatch.setenv("RLK_PLUGIN_OUTPUT", str(tmp_path))
    worker = object.__new__(worker_class)
    worker.rollout_config = types.SimpleNamespace(n=16)
    worker._rlk_in_flight, worker._rlk_engine_of_server = 0, {}
    worker._rlk_mark = lambda name: None
    asyncio.run(
        worker._run_agent_loop(
            dict(temperature=1.0),
            dict(validate=False, step=1),
            agent_name="single_turn_agent",
            index="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            session_id=5,
            uid="u3",
            global_steps=1,
        )
    )
    seed = request_seed("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", 5)
    assert (
        seen["sampling_params"] == dict(temperature=1.0, seed=seed)
        and seen["trajectory"]["seed"] == seed
    )
    record = json.loads(
        (
            tmp_path
            / "generated-samples"
            / "step1"
            / "sample-aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa-5.json"
        ).read_text()
    )
    assert (record["engine_index"], record["server_address"]) == ([2], ["10.0.0.1:8000"])
    assert record["prompt_ids"] == [1, 2] and record["response_ids"] == [3, 4]
    assert record["rollout_logprobs"] == [-0.5, -0.25] and record["raw_reward"] == 1.0
    assert (
        record["seed"] == seed and record["sample_key"] == "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa-5"
    )
    assert (record["sample_index"], record["rollout_n"], record["group_id"]) == (
        "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        5,
        "u3",
    )


def test_checkpoint_identity_is_read_from_the_two_lock_files(tmp_path):
    import hashlib

    from rl_engine.integrations.orchestrators.verl.plugin_launch import checkpoint_identity

    sources = tmp_path / "sources.lock.json"
    sources.write_text(json.dumps(dict(model=dict(repo="org/model", revision="abc123"))))
    shards = {"model-00001-of-00002.safetensors": dict(sha256="a" * 64, bytes=1)}
    lock = tmp_path / "checkpoint.lock.json"
    lock.write_text(
        json.dumps(
            dict(
                model_directory="/models/m",
                index_sha256="b" * 64,
                shards=shards,
                snapshot_identity="s",
                safetensors_sha256="c" * 64,
                safetensors_bytes=1,
            )
        )
    )
    record = checkpoint_identity("/models/m", sources, lock)
    assert record["huggingface_revision"] == "abc123" and record["huggingface_repo"] == "org/model"
    assert record["revision_source"]["key"] == "model.revision"
    assert record["checkpoint_lock"]["file_sha256"] == hashlib.sha256(lock.read_bytes()).hexdigest()
    assert record["checkpoint_lock"]["shards"] == shards
    assert record["checkpoint_lock"]["index_sha256"] == "b" * 64
    with pytest.raises(ValueError, match="different model directory"):
        checkpoint_identity("/models/other", sources, lock)


@pytest.mark.parametrize("name", EXECUTABLE_PROFILES)
def test_receipts_without_recording_need_no_recording_files(tmp_path, name):
    root = build_receipts(tmp_path, name, with_recording=False)
    assert not list(root.glob("hbm-*")) and not list(root.glob("v*-generate"))
    report = verify_run(root)
    assert report["effective_updates"] == 3 and "hbm_samples" not in report


def test_recording_run_without_hbm_samples_still_gets_its_report_and_says_so(tmp_path):
    root = build_receipts(tmp_path, "M2F-1", with_recording=True)
    launch = json.loads((root / "launch.json").read_text())
    assert launch["record_raw_data"] is True
    assert verify_run(root)["hbm_samples"] == dict(status="VERIFIED")
    (root / "hbm-node0.jsonl").unlink()
    report = verify_run(root)
    assert report["status"] == "RECEIPTS_VERIFIED"
    assert report["hbm_samples"] == dict(status="MISSING", reason="hbm-node0.jsonl is absent")


@pytest.mark.parametrize(
    "content, status, reason",
    [
        (None, "MISSING", "is absent"),
        ("", "MISSING", "has no records"),
        ("\n \n", "MISSING", "has no records"),
        ("null\n", "INVALID", "not a JSON object"),
        ("[]\n", "INVALID", "not a JSON object"),
        ("3\n", "INVALID", "not a JSON object"),
        ("{not json\n", "INVALID", "unreadable"),
        ('{"error": "sampler failed"}\n', "INVALID", "error record"),
        ('{"phases": null}\n', "INVALID", "phase names"),
        ('{"phases": {"actor-rank0": "actor_idle"}}\nnull\n', "INVALID", "not a JSON object"),
    ],
)
def test_hbm_sample_files_are_reported_as_missing_or_invalid_and_never_stop_the_report(
    tmp_path, content, status, reason
):
    root = build_receipts(tmp_path, "M2F-1", with_recording=True)
    path = root / "hbm-node1.jsonl"
    path.unlink()
    if content is not None:
        path.write_text(content)
    report = verify_run(root)
    assert report["status"] == "RECEIPTS_VERIFIED"
    assert report["hbm_samples"]["status"] == status and reason in report["hbm_samples"]["reason"]


def test_an_hbm_sample_file_that_cannot_be_read_is_invalid(tmp_path, monkeypatch):
    root = build_receipts(tmp_path, "M2F-1", with_recording=True)
    read_text = type(root).read_text

    def refuse(path, *args, **kwargs):
        if path.name == "hbm-node1.jsonl":
            raise PermissionError(13, "Permission denied")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(type(root), "read_text", refuse)
    report = verify_run(root)
    assert report["status"] == "RECEIPTS_VERIFIED"
    assert (
        report["hbm_samples"]["status"] == "INVALID"
        and "PermissionError" in report["hbm_samples"]["reason"]
    )


def test_missing_and_invalid_hbm_samples_do_not_hide_each_other(tmp_path):
    root = build_receipts(tmp_path, "M2F-1", with_recording=True)
    (root / "hbm-node0.jsonl").unlink()
    (root / "hbm-node1.jsonl").write_text("null\n")
    hbm = verify_run(root)["hbm_samples"]
    assert hbm["status"] == "INVALID" and "hbm-node0.jsonl is absent" in hbm["reason"]


def test_decay_style_and_data_order_are_chosen_by_the_run_not_by_the_config():
    plan = launch_plan(load_profile("M2F-1"), checkpoint="/c", train="/t", validation="/v")
    kwargs = dict(
        rl_kernel_commit="a" * 40,
        node_ips=["a", "b"],
        ray_address="x:1",
        output=__import__("pathlib").Path("/o"),
        steps=3,
        learning_rate=1e-4,
        weight_decay=0.0,
    )
    default = m2f1_arguments(plan, **kwargs)
    assert not any(
        a.startswith(("data.shuffle", "actor_rollout_ref.actor.optim.lr_decay_style"))
        for a in default
    )
    chosen = m2f1_arguments(plan, lr_decay_style="linear", fixed_data_order=True, **kwargs)
    assert (
        'actor_rollout_ref.actor.optim.lr_decay_style="linear"' in chosen
        and "data.shuffle=false" in chosen
    )


def test_recording_flag_selects_manager_and_environment():
    plan = launch_plan(load_profile("M2F-2"), checkpoint="/c", train="/t", validation="/v")
    kwargs = dict(
        rl_kernel_commit="a" * 40,
        node_ips=["a", "b"],
        ray_address="x:1",
        output=__import__("pathlib").Path("/o"),
        steps=3,
        learning_rate=1e-4,
        weight_decay=0.0,
    )
    on = m2f1_arguments(plan, record_raw_data=True, **kwargs)
    off = m2f1_arguments(plan, **kwargs)
    assert any(a.endswith('.RecordingAgentLoopManager"') for a in on)
    assert any(a.endswith('.SeededAgentLoopManager"') for a in off)
    plain = m2f1_arguments(plan, per_request_seed=False, **kwargs)
    assert not any("agent_loop_manager_class" in a for a in plain)
    assert 'ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_PER_REQUEST_SEED="0"' in plain
    assert 'ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_PER_REQUEST_SEED="1"' in off
    both = m2f1_arguments(plan, record_raw_data=True, per_request_seed=False, **kwargs)
    assert any(a.endswith('.RecordingAgentLoopManager"') for a in both)
    assert 'ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_RECORD="1"' in on
    assert 'ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_RECORD="0"' in off


def test_seed_off_leaves_sampling_params_untouched(monkeypatch):
    pytest.importorskip("verl")
    pytest.importorskip("transfer_queue")
    import asyncio
    import types

    from rl_engine.integrations.orchestrators.verl import recording

    seen = {}

    async def fake_run(self, sampling_params, trajectory, *, agent_name, trace=True, **kwargs):
        seen.update(sampling_params=sampling_params, trajectory=trajectory)

    monkeypatch.setattr(recording._WORKER_BASE, "_run_agent_loop", fake_run)
    monkeypatch.setenv("RLK_PLUGIN_PER_REQUEST_SEED", "0")
    worker = object.__new__(recording.SeededAgentLoopWorker)
    worker.rollout_config = types.SimpleNamespace(n=16)
    params, trajectory = dict(temperature=1.0), dict(validate=False)
    asyncio.run(
        worker._run_agent_loop(
            params,
            trajectory,
            agent_name="a",
            index="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            session_id=5,
        )
    )
    assert seen["sampling_params"] == dict(temperature=1.0) and seen["trajectory"] == dict(
        validate=False
    )


def test_seeded_worker_adds_only_the_seed(tmp_path, monkeypatch):
    pytest.importorskip("verl")
    pytest.importorskip("transfer_queue")
    import asyncio
    import types

    from rl_engine.integrations.orchestrators.verl import recording

    worker_class = recording.SeededAgentLoopWorker
    seen = {}

    async def fake_run(self, sampling_params, trajectory, *, agent_name, trace=True, **kwargs):
        seen.update(sampling_params=sampling_params, trajectory=trajectory)

    monkeypatch.setattr(recording._WORKER_BASE, "_run_agent_loop", fake_run)
    monkeypatch.setenv("RLK_PLUGIN_OUTPUT", str(tmp_path))
    worker = object.__new__(worker_class)
    worker.rollout_config = types.SimpleNamespace(n=16)
    asyncio.run(
        worker._run_agent_loop(
            dict(temperature=1.0),
            dict(validate=False),
            agent_name="a",
            index="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            session_id=5,
        )
    )
    assert seen["sampling_params"] == dict(
        temperature=1.0, seed=request_seed("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", 5)
    )
    assert list(tmp_path.iterdir()) == []


def test_raw_records_are_required(tmp_path):
    root = build_receipts(tmp_path, "M2F-1")
    path = root / "v1-generate" / "generated-batch.json"
    batch = json.loads(path.read_text())
    batch["samples"][0]["rollout_logprobs"] = batch["samples"][0]["rollout_logprobs"][:-1]
    path.write_text(json.dumps(batch))
    with pytest.raises(ValueError, match="incomplete raw generated sample"):
        verify_run(root)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        verify_run(root)


def test_recorded_seeds_must_match_the_launch_mode(tmp_path):
    root = build_receipts(tmp_path, "M2F-1")
    launch = json.loads((root / "launch.json").read_text())
    launch["per_request_seed"] = False
    (root / "launch.json").write_text(json.dumps(launch))
    with pytest.raises(ValueError, match="seeds differ from the launch mode"):
        verify_run(root)


def test_hbm_samples_without_phase_names_are_reported_not_fatal(tmp_path):
    root = build_receipts(tmp_path, "M2F-1")
    (root / "hbm-node1.jsonl").write_text(json.dumps(dict(t_epoch=1.0, phases={}, gpus=[])) + "\n")
    report = verify_run(root)
    assert report["status"] == "RECEIPTS_VERIFIED"
    assert (
        report["hbm_samples"]["status"] == "INVALID"
        and "phase names" in report["hbm_samples"]["reason"]
    )


def test_seed_is_a_function_of_dataset_index_and_replicate_only(tmp_path):
    from rl_engine.integrations.orchestrators.verl.generated_batches import (
        assemble_generated_batches,
        sample_key,
        write_json,
    )

    uuids = ["aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"]
    seeds = {(u, n): request_seed(u, n) for u in uuids for n in range(16)}
    assert len(set(seeds.values())) == 32 and all(0 <= v < 2**62 for v in seeds.values())
    assert request_seed(uuids[0], 3) == request_seed(uuids[0], "3") == seeds[uuids[0], 3]
    assert request_seed(7, 1) == request_seed("7", 1)  # integer dataset indices work too
    assert sample_key(uuids[0], 3) == uuids[0] + "-3"
    for step, rows in ((1, (("b", 1), ("a", 0))), (2, (("a", 0),))):
        for index, n in rows:
            write_json(
                tmp_path / "generated-samples" / f"step{step}" / f"sample-{index}-{n}.json",
                dict(
                    step=step,
                    sample_index=index,
                    rollout_n=n,
                    sample_key=f"{index}-{n}",
                    seed=None,
                    response_ids=[1, 2],
                ),
            )
    written = assemble_generated_batches(tmp_path, engines=4)
    assert [p.parent.name for p in written] == ["v0-generate", "v1-generate"]
    batch = json.loads(written[0].read_text())
    assert batch["weight_version"] == 0 and batch["sample_keys"] == ["a-0", "b-1"]
    assert batch["response_tokens"] == 4 and batch["engines"] == 4


def test_hbm_sample_carries_gpu_identity_and_phases(tmp_path, monkeypatch):
    import sys
    import types

    from rl_engine.integrations.orchestrators.verl import hbm

    monkeypatch.setenv("RLK_PLUGIN_OUTPUT", str(tmp_path))
    fake = types.SimpleNamespace(
        amdsmi_get_gpu_device_bdf=lambda h: f"0000:{h:02X}:00.0",
        amdsmi_get_gpu_vram_usage=lambda h: dict(vram_total=100, vram_used=h),
    )
    monkeypatch.setitem(sys.modules, "amdsmi", fake)
    hbm.mark_phase("node0", "actor-rank0", "actor_update_forward_backward")
    hbm.mark_phase("node0", "rollout-engine1", "rollout_weight_sync")
    line = hbm.sample_once([3, 4], "node0")
    assert line["phases"] == {
        "actor-rank0": "actor_update_forward_backward",
        "rollout-engine1": "rollout_weight_sync",
    }
    assert line["gpus"] == [
        dict(pci_bus_id="0000:03:00.0", vram_used_raw=3),
        dict(pci_bus_id="0000:04:00.0", vram_used_raw=4),
    ]


def test_server_visible_devices_are_made_consistent(monkeypatch):
    from rl_engine.integrations.orchestrators.verl.m2f1 import reconcile_visible_devices

    monkeypatch.setenv("RLK_PLUGIN_M2F1", "1")
    # a TP4 engine on GPUs 4-7: verl sets CUDA_VISIBLE_DEVICES, the container keeps all eight in HIP
    environ = dict(CUDA_VISIBLE_DEVICES="4,5,6,7", HIP_VISIBLE_DEVICES="0,1,2,3,4,5,6,7")
    assert reconcile_visible_devices(environ) == "4,5,6,7"
    assert environ["HIP_VISIBLE_DEVICES"] == "4,5,6,7"
    same = dict(CUDA_VISIBLE_DEVICES="0,1", HIP_VISIBLE_DEVICES="0,1")
    only_hip = dict(HIP_VISIBLE_DEVICES="3")
    assert reconcile_visible_devices(same) is None and reconcile_visible_devices(only_hip) is None
    assert only_hip == dict(HIP_VISIBLE_DEVICES="3")
    monkeypatch.delenv("RLK_PLUGIN_M2F1")
    other = dict(CUDA_VISIBLE_DEVICES="4", HIP_VISIBLE_DEVICES="0,1,2,3")
    assert reconcile_visible_devices(other) is None and other["HIP_VISIBLE_DEVICES"] == "0,1,2,3"


def test_missing_gradient_hashes_fail_a_recording_run(tmp_path):
    root = build_receipts(tmp_path, "M2F-1")
    (root / "actor-gradients-rank3-v2.json").write_text(json.dumps({"weight": None}))
    with pytest.raises(ValueError, match="gradient hashes on rank 3"):
        verify_run(root)


def test_order_switch_selects_the_replay_buffer_and_environment():
    plan = launch_plan(load_profile("M2F-1"), checkpoint="/c", train="/t", validation="/v")
    kwargs = dict(
        rl_kernel_commit="a" * 40,
        node_ips=["a", "b"],
        ray_address="x:1",
        output=__import__("pathlib").Path("/o"),
        steps=3,
        learning_rate=1e-4,
        weight_decay=0.0,
    )
    on = m2f1_arguments(plan, **kwargs)
    off = m2f1_arguments(plan, deterministic_batch_order=False, **kwargs)
    name = "RLK_PLUGIN_DETERMINISTIC_ORDER"
    assert f'ray_kwargs.ray_init.runtime_env.env_vars.{name}="1"' in on
    assert f'ray_kwargs.ray_init.runtime_env.env_vars.{name}="0"' in off
    assert (
        'trainer.v1.sampler.custom_sampler.path="pkg://rl_engine.integrations.orchestrators.verl.ordered_replay_buffer"'  # noqa: E501
        in on
    )
    assert 'trainer.v1.sampler.custom_sampler.name="OrderedReplayBuffer"' in on
    assert not any("custom_sampler" in a for a in off)


@pytest.mark.parametrize("manager_name", ["SeededAgentLoopManager", "RecordingAgentLoopManager"])
def test_worker_class_of_each_manager_constructs_as_a_ray_actor(manager_name):
    """The manager passes its worker class to ray.remote; construction must reach verl's base constructor.

    The base constructor then fails on the missing config, which proves the super() chain
    (worker -> AgentLoopWorkerTQ -> AgentLoopWorker) ran inside a real Ray actor process. This does not
    construct a working worker (no tokenizer, model config or servers) and uses no GPU.
    """  # noqa: E501
    pytest.importorskip("verl")
    pytest.importorskip("transfer_queue")
    ray = pytest.importorskip("ray")
    from rl_engine.integrations.orchestrators.verl import recording

    worker = ray.remote(getattr(recording, manager_name).worker_class)
    ray.init(num_cpus=2, include_dashboard=False, logging_level="ERROR", ignore_reinit_error=True)
    try:
        handle = worker.remote(None, None, None, None)
        with pytest.raises(ray.exceptions.RayActorError) as error:
            ray.get(handle.__ray_ready__.remote())
    finally:
        ray.shutdown()
    text = str(error.value)
    assert "actor_rollout_ref" in text and "super(type, obj)" not in text
