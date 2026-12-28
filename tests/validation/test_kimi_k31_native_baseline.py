"""CPU tests for the native recipe contract (RFC #924 row 03; launcher tests from #986 / #991)."""

import gzip
import json
from argparse import Namespace

import pytest

from tools.validation import kimi_k31_native_collect as collect
from tools.validation import kimi_k31_native_evidence as evidence
from tools.validation import kimi_k31_native_probe as probe
from tools.validation.kimi_k31_native_baseline import (
    IMAGE_DIGEST,
    MANIFEST_DIGEST,
    MODEL,
    MODEL_REV,
    PINS,
    build_plan,
    check_checkpoint_report,
    pinned_shard_sizes,
    require_gpu_names,
)


def args(**updates):
    values = dict(
        run_id="native-42",
        steps=2,
        seed=42,
        image_digest=IMAGE_DIGEST,
        megatron_revision="b" * 40,
        sglang_revision=PINS["image"]["sglang"],
        checkpoint="/models/Kimi-K3.1-Pro",
        data_dir="/data",
        save_dir="/out",
        miles_dir="/src/miles",
        megatron_dir="/src/megatron",
        sglang_dir="/src/sglang",
        pin="image",
        gpu_sku="B200",
    )
    values.update(updates)
    return Namespace(**values)


def test_pinned_native_plan():
    plan = build_plan(args())
    assert plan["model"] == MODEL
    assert plan["model_revision"] == MODEL_REV
    assert plan["miles_revision"] == PINS["image"]["miles"]
    assert plan["topology"]["nodes"] * plan["topology"]["gpus_per_node"] == 32
    assert plan["topology"]["gpu"] == "H200" and plan["topology"]["gpu_actual"] == "B200"
    assert plan["workload"]["algorithm"] == "score_centering"
    assert "--hf-checkpoint" in plan["argv"]
    assert plan["env"] == {"MILES_SCRIPT_EXTERNAL_RAY": "1"}
    assert plan["observation_only"] == {}


def test_observation_switches_are_recorded_and_seed_stays_last():
    plan = build_plan(args(evidence_dir="/runs/r1", extra_env_vars="NCCL_SOCKET_IFNAME=ib0"))
    argv = plan["argv"]
    assert argv[-1] == "--extra-args=--seed 42"
    assert argv[argv.index("--save-interval") + 1] == "1"
    assert (
        argv[argv.index("--save-debug-rollout-data") + 1] == "/runs/r1/rollout_data/{rollout_id}.pt"
    )
    assert set(plan["observation_only"]) == {"--save-interval", "--save-debug-rollout-data"}
    assert plan["site_env"] == "NCCL_SOCKET_IFNAME=ib0"


@pytest.mark.parametrize(
    "updates",
    [
        {"steps": 1},
        {"image_digest": "latest"},
        {"image_digest": "sha256:" + "a" * 64},
        {"sglang_revision": "abc"},
        {"sglang_revision": "c" * 40},
        {"pin": "main"},
        {"gpu_sku": "H100"},
        {"extra_env_vars": "A=1; rm -rf /"},
        {"run_id": "../escape"},
        {"run_id": "-native"},
        {"checkpoint": "/tmp/a;bad"},
        {"seed": -1},
    ],
)
def test_invalid_plan(updates):
    with pytest.raises(ValueError):
        build_plan(args(**updates))


def resources(count):
    return {"Alive": True, "Resources": {"GPU": count}}


@pytest.mark.parametrize("counts,total", [([1], 1), ([8] * 4, 33), ([8, 8, 8, 7], 32)])
def test_wrong_cluster_resources(counts, total):
    from tools.validation.kimi_k31_native_baseline import require_cluster_resources

    with pytest.raises(ValueError):
        require_cluster_resources([resources(count) for count in counts], {"GPU": total})


def test_expected_cluster_resources():
    from tools.validation.kimi_k31_native_baseline import require_cluster_resources

    require_cluster_resources([resources(0), *[resources(8)] * 4], {"GPU": 32})


def test_reject_reserved_ray_gpu_capacity():
    from tools.validation.kimi_k31_native_baseline import require_cluster_resources

    nodes = [resources(8)] * 4
    with pytest.raises(ValueError, match="unreserved"):
        require_cluster_resources(nodes, {"GPU": 32}, {"GPU": 24})
    require_cluster_resources(nodes, {"GPU": 32}, {"GPU": 32})


def test_preflight_confirmation_before_external_checks(tmp_path):
    from tools.validation.kimi_k31_native_baseline import preflight

    with pytest.raises(ValueError, match="Confirm GPU"):
        preflight(args(confirm_cluster=False), {}, tmp_path)


def test_gpu_names():
    require_gpu_names(["NVIDIA B200"] * 32, "B200")
    with pytest.raises(ValueError):
        require_gpu_names(["NVIDIA B200"] * 31 + ["NVIDIA H200"], "B200")
    with pytest.raises(ValueError):
        require_gpu_names(["NVIDIA B200"] * 16, "B200")


def test_local_cuda_inventory_rejected_for_cluster_recipe():
    torch = pytest.importorskip("torch")
    if not torch.version.cuda or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        pytest.skip("requires one visible NVIDIA CUDA device")
    from tools.validation.kimi_k31_native_baseline import require_cluster_resources

    assert torch.ones(1, device="cuda").item() == 1
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    count = torch.cuda.device_count()
    with pytest.raises(ValueError, match="four live 8-GPU nodes"):
        require_cluster_resources([resources(count)], {"GPU": count})


# --- checkpoint report reuse -----------------------------------------------------------------


def _ckpt(tmp_path, sizes):
    for name, size in sizes.items():
        (tmp_path / name).write_bytes(b"\0" * size)
    return {
        "mode": "full",
        "manifest_digest": MANIFEST_DIGEST,
        "all_shards_verified_locally": True,
        "shard_digests_verified": True,
        "verified_shards_count": 96,
        "unverified_shards_count": 0,
        "verified_shards": sorted(sizes),
    }


def test_pinned_manifest_has_96_shards():
    sizes = pinned_shard_sizes()
    assert len(sizes) == 96 and all(v > 0 for v in sizes.values())


def test_checkpoint_report_reuse(tmp_path):
    sizes = {f"model-{i:05d}-of-000096.safetensors": 3 + i for i in range(1, 97)}
    report = _ckpt(tmp_path, sizes)
    check_checkpoint_report(report, tmp_path, sizes)
    (tmp_path / "model-00007-of-000096.safetensors").write_bytes(b"\0")
    with pytest.raises(ValueError, match="resized"):
        check_checkpoint_report(report, tmp_path, sizes)


@pytest.mark.parametrize(
    "key,value",
    [
        ("mode", "quick"),
        ("manifest_digest", "0" * 64),
        ("verified_shards_count", 95),
        ("unverified_shards_count", 1),
        ("shard_digests_verified", False),
    ],
)
def test_checkpoint_report_rejected(tmp_path, key, value):
    sizes = {f"model-{i:05d}-of-000096.safetensors": 1 for i in range(1, 97)}
    report = _ckpt(tmp_path, sizes)
    report[key] = value
    with pytest.raises(ValueError):
        check_checkpoint_report(report, tmp_path, sizes)


# --- probe -----------------------------------------------------------------------------------

ROW = {"id": "p0", "input_ids": [5, 6, 7, 8, 9], "prompt_len": 3}


def test_probe_payload_matches_miles_prefill_scoring():
    p = probe.payload(ROW)
    assert p["logprob_start_len"] == 2 and p["lora_path"] == "miles_lora"
    assert p["sampling_params"]["max_new_tokens"] == 0 and p["return_logprob"] is True


def test_probe_response_alignment():
    meta = {"input_token_logprobs": [[None, 7, None], [-0.5, 8, None], [-1.25, 9, None]]}
    assert probe.response_logprobs(ROW, meta) == ([8, 9], [-0.5, -1.25])
    with pytest.raises(ValueError):
        probe.response_logprobs(ROW, {"input_token_logprobs": [[-0.5, 1, None], [-1.0, 9, None]]})
    assert probe.fp32_bits(-0.5) == "bf000000"


def test_probe_discovers_urls(tmp_path):
    log = tmp_path / "native.log"
    log.write_text("router at http://192.0.2.3:30000 ok\nengine http://192.0.2.4:15000/generate\n")
    assert probe.discover(log) == ["http://192.0.2.3:30000", "http://192.0.2.4:15000"]


def test_probe_window_opens_only_on_miles_rollout():
    access = 'INFO:     192.0.2.4:1 - "POST /{} HTTP/1.1" {}\n'
    log = access.format("generate", "400 Bad Request")
    assert probe.rollout_window(log, 0) == (0, 0)
    log += access.format("release_memory_occupation", "200 OK")
    log += access.format("resume_memory_occupation", "200 OK")
    log += access.format("register_lora_adapter", "200 OK")
    # weights resumed, KV cache still released: closed
    assert probe.rollout_window(log, 0) == (1, 0)
    log += access.format("generate", "200 OK") * 3
    assert probe.rollout_window(log, 0) == (1, 3)
    assert probe.rollout_window(log, 4) == (1, 0)  # the probe's own completions do not count
    log += access.format("release_memory_occupation", "200 OK")
    assert probe.rollout_window(log, 0) == (2, 0)


# --- evidence gates --------------------------------------------------------------------------


def _record(version, values):
    return {
        "engine": "http://e:1",
        "window": int(version),
        "weight_version": "default",
        "rows": [
            {
                "id": "p0",
                "token_ids": [8, 9],
                "logprobs": values,
                "bits": [probe.fp32_bits(v) for v in values],
            }
        ],
    }


def _run(tmp_path, *, grad="0.73", second=(-0.4, -1.25), saves=(b"a", b"b")):
    run, save = tmp_path / "run", tmp_path / "save"
    (run / "rollout_data").mkdir(parents=True)
    (run / "native.log").write_text(
        f"step 0: {{'train/grad_norm': {grad}, 'train/lr-pg_0': 1e-05}}\n"
    )
    for i in (0, 1):
        (run / "rollout_data" / f"{i}.pt").write_bytes(b"x")
    recs = [_record("1", [-0.5, -1.25]), _record("2", list(second))]
    (run / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    for i, data in enumerate(saves, 1):
        d = save / f"iter_{i:07d}"
        d.mkdir(parents=True)
        (d / "adapter.safetensors").write_bytes(data)
    return run, save


def test_evidence_all_pass(tmp_path):
    ev = evidence.evaluate(*_run(tmp_path))
    assert ev["all_pass"], ev
    assert ev["gates"]["N3_probe_logprobs_changed"]["tokens_changed"] == 1


@pytest.mark.parametrize(
    "kw,gate",
    [
        ({"grad": "0.0"}, "N1_optimizer_update"),
        ({"grad": "nan"}, "N1_optimizer_update"),
        ({"saves": (b"a", b"a")}, "N2_adapter_changed"),
        ({"saves": (b"a",)}, "N2_adapter_changed"),
        ({"second": (-0.5, -1.25)}, "N3_probe_logprobs_changed"),
    ],
)
def test_evidence_gate_fails(tmp_path, kw, gate):
    ev = evidence.evaluate(*_run(tmp_path, **kw))
    assert not ev["gates"][gate]["pass"] and not ev["all_pass"]


# --- redacted bundle -------------------------------------------------------------------------


def test_collect_redacts_and_scans(tmp_path):
    run, save = _run(tmp_path)
    (run / "plan.json").write_text(
        json.dumps({"run_id": "native-1", "argv": [f"{run}/x", "/home/u/ckpt"]})
    )
    evidence.main(["--run", str(run), "--save", str(save)])
    with (run / "native.log").open("a") as log:
        log.write(
            "rank0 at 198.51.100.40:6379 node 0000:1b:00.0 "
            "GPU-12345678-1234-1234-1234-123456789abc\n"
            "url http%3A%2F%2F198.51.100.1%3A80 local 127.0.0.1 path /scratch/x/y\n"
        )
    out = tmp_path / "bundle"
    assert collect.main([str(run), str(out)]) == 0
    text = gzip.open(out / "native.log.gz").read().decode()
    assert "198.51.100.40" not in text and "198.51.100.1" not in text and "127.0.0.1" in text
    assert "<pci>" in text and "<gpu-uuid>" in text and "/scratch" not in text
    plan = (out / "plan.json").read_text()
    assert "<RUN>/x" in plan and "/home/u" not in plan
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["all_pass"] is True and manifest["schema"] == "kimi-k31.native-run.v1"


def test_collect_refuses_residue(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "exit.json").write_text('{"note": "SECRETWORD"}')
    assert collect.main([str(run), str(tmp_path / "b"), "--extra-secret", "SECRETWORD"]) == 0
    assert "SECRETWORD" not in (tmp_path / "b" / "exit.json").read_text()
    assert collect.residue("ip 203.0.113.7 here", []) == ["203.0.113.7"]
