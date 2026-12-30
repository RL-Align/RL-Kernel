# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU checks of the multi-step mitigation comparison: arms, schedule, reward, replay, metrics."""

import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

from benchmarks.models.qwen3_next import mitigation_cases as cases
from benchmarks.models.qwen3_next import qwen3_next_mitigation as mitigation

# --------------------------------------------------------------------------- arms


def test_every_arm_shares_the_loop_and_changes_only_its_switches():
    assert set(cases.ARMS) == {"s0", "s1_tis", "s2_icepop", "s3_r3", "s4_fp16", "strict"}
    for name in cases.ARMS:
        policy = cases.arm_policy(name)
        assert policy["use_rollout_logprobs"] is False
        assert policy["global_batch_size"] == cases.PROMPTS_PER_STEP * cases.SAMPLES_PER_PROMPT
        # VIME sizes the LR schedule from these (num_rollout is 3 in the training profile).
        size = 3 * policy["rollout_batch_size"] * policy["n_samples_per_prompt"]
        assert size // policy["global_batch_size"] > 0
    assert cases.arm_policy("s0") == cases.BASE_POLICY
    assert cases.arm_policy("s1_tis")["use_tis"] and cases.arm_policy("s1_tis")["tis_clip"] == 2
    icepop = cases.arm_policy("s2_icepop")
    assert (icepop["tis_clip_low"], icepop["tis_clip"]) == (0.5, 2.0)
    assert cases.arm_policy("s3_r3")["use_rollout_routing_replay"] and cases.ARMS["s3_r3"]["r3"]
    assert cases.ARMS["s4_fp16"]["dtype"] == "float16"
    assert [n for n, arm in cases.ARMS.items() if arm["path"] == "strict"] == ["strict"]
    with pytest.raises(ValueError, match="Unknown arm"):
        cases.arm_policy("s9")


def test_icepop_names_vimes_own_function():
    import importlib.util

    module, function = cases.ICEPOP.rsplit(".", 1)
    spec = importlib.util.find_spec("vime")  # locates the package without importing it
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("VIME is not installed in this environment")
    root = Path(next(iter(spec.submodule_search_locations))).parent
    source = root / (module.replace(".", "/") + ".py")
    assert re.search(rf"^def {function}\(", source.read_text(), re.M)


def test_loop_fits_the_engine_and_actor_length():
    # The longest GSM8K chat prompt is about 300 tokens.
    assert 320 + cases.MAX_RESPONSE_TOKENS <= cases.MAX_MODEL_LEN
    assert cases.MAX_MODEL_LEN >= 1040  # the actor's certified minimum


# --------------------------------------------------------------------------- prompts


def test_qa_records_are_ordered_and_complete():
    lines = [json.dumps({"index": i, "question": f"q{i}", "answer": str(i)}) for i in (1, 0)]
    assert [row["question"] for row in cases.qa_records(lines)] == ["q0", "q1"]
    with pytest.raises(ValueError, match="indexed"):
        cases.qa_records(lines[:1])
    with pytest.raises(ValueError, match="answer"):
        cases.qa_records([json.dumps({"index": 0, "question": "q"})])


def test_prefilter_keeps_only_mixed_outcomes():
    assert cases.prefilter_keep({0: 0, 1: 3, 2: 8, 3: 1, 4: 7}) == [1, 3, 4]
    with pytest.raises(ValueError):
        cases.prefilter_keep({0: 9})


def test_schedule_is_deterministic_covers_the_pool_and_never_repeats_in_a_step():
    pool = list(range(20))
    first = cases.step_schedule(pool, 12, per_step=8, seed=3)
    assert first == cases.step_schedule(pool, 12, per_step=8, seed=3)
    assert first != cases.step_schedule(pool, 12, per_step=8, seed=4)
    assert all(len(step) == 8 == len(set(step)) for step in first)
    flat = [index for step in first for index in step]
    # Every question comes up in each pass of 20 before any comes up a third time.
    counts = {index: flat.count(index) for index in pool}
    assert max(counts.values()) - min(counts.values()) <= 1
    with pytest.raises(ValueError, match="fewer"):
        cases.step_schedule(list(range(5)), 1, per_step=8)


def test_sample_seeds_differ_within_a_step_and_match_across_arms():
    seeds = {
        cases.sample_seed(0, 5, slot, sample)
        for slot in range(cases.PROMPTS_PER_STEP)
        for sample in range(cases.SAMPLES_PER_PROMPT)
    }
    assert len(seeds) == cases.PROMPTS_PER_STEP * cases.SAMPLES_PER_PROMPT
    assert cases.sample_seed(0, 5, 1, 2) == cases.sample_seed(0, 5, 1, 2)
    assert cases.sample_seed(0, 5, 1, 2) != cases.sample_seed(1, 5, 1, 2)


# --------------------------------------------------------------------------- reward


@pytest.mark.parametrize(
    ("text", "answer", "reward"),
    [
        ("so \\boxed{18}.", "18", 1.0),
        ("\\boxed{18.00}", "18", 1.0),
        ("\\boxed{\\$1,000}", "1000", 1.0),
        ("\\boxed{\\text{70 dollars}}", "70", 1.0),
        ("\\boxed{50\\%}", "50", 1.0),
        ("\\boxed{\\frac{7}{2}}", "3.5", 1.0),
        ("first \\boxed{3} then \\boxed{4}", "4", 1.0),
        ("first \\boxed{3} then \\boxed{4}", "3", 0.0),
        ("the answer is 18", "18", 0.0),
        ("\\boxed{17}", "18", 0.0),
        ("\\boxed{x+1}", "18", 0.0),
        ("\\boxed{{18}", "18", 0.0),
    ],
)
def test_gsm8k_reward_reads_the_last_boxed_number(text, answer, reward):
    assert cases.gsm8k_reward(text, answer, "stop") == reward


def test_truncated_responses_score_zero():
    assert cases.gsm8k_reward("\\boxed{18}", "18", "length") == 0.0


def test_group_normalization_matches_vimes_rollout_manager():
    torch = pytest.importorskip("torch")
    raw = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    rewards = torch.tensor(raw).reshape(-1, 4)
    rewards = rewards - rewards.mean(dim=-1, keepdim=True)
    expected = (rewards / (rewards.std(dim=-1, keepdim=True) + 1e-6)).flatten().tolist()
    got = cases.group_normalized(raw, 4)
    assert all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(got, expected))
    assert got[4:8] == [0.0] * 4  # a uniform group carries no advantage
    with pytest.raises(ValueError, match="whole groups"):
        cases.group_normalized(raw[:5], 4)


def test_mixed_group_fraction():
    assert cases.mixed_group_fraction([1, 0, 1, 1, 1, 1, 1, 1], 4) == 0.5


# --------------------------------------------------------------------------- data parallel


def test_dp_partition_is_round_robin_and_even():
    assert cases.dp_partition(8, 2) == [[0, 2, 4, 6], [1, 3, 5, 7]]
    assert cases.dp_partition(32, 1) == [list(range(32))]
    with pytest.raises(ValueError, match="evenly"):
        cases.dp_partition(5, 2)


# --------------------------------------------------------------------------- routing replay


def test_routed_experts_cover_every_token_but_the_last():
    cases.check_routed_experts((99, 48, 10), 100, 48, 10)
    with pytest.raises(ValueError):
        cases.check_routed_experts((100, 48, 10), 100, 48, 10)


def test_replay_row_mask_mirrors_vimes_padding_and_sequence_parallel_slice():
    # One sequence of 5 tokens: 4 routed rows + 1 pad row, padded to a multiple of TP=2 (6).
    full = cases.replay_row_mask([5], 2, 0, False)
    assert full == [True, True, True, True, False, False]
    assert cases.replay_row_mask([5], 2, 0, True) == full[:3]
    assert cases.replay_row_mask([5], 2, 1, True) == full[3:]
    assert cases.replay_row_mask([3, 2], 1, 0, False) == [True, True, False, True, False]


def test_routing_agreement_compares_expert_sets_on_real_rows():
    part = cases.routing_agreement(
        [[1, 2], [3, 4], [5, 6]], [[2, 1], [3, 9], [7, 8]], [True, True, False]
    )
    assert part == {"tokens": 2, "identical": 1, "shared_sum": 1.5}
    merged = cases.merge_agreement([part, {"tokens": 2, "identical": 2, "shared_sum": 2.0}])
    assert merged["identical_set_fraction"] == 0.75
    assert merged["shared_expert_fraction"] == 3.5 / 4
    assert cases.merge_agreement([])["tokens"] == 0
    with pytest.raises(ValueError, match="repeats"):
        cases.routing_agreement([[1, 1]], [[1, 2]], [True])


# --------------------------------------------------------------------------- metrics


def test_gap_is_trainer_minus_rollout():
    gap = cases.gap_metrics([[-1.0, -2.0]], [[-1.0, -1.5]])
    assert gap["bitwise_equal_fraction"] == 0.5
    assert gap["abs_delta"]["max"] == 0.5
    assert gap["kl_k1"] == -0.25  # mean(-(trainer - rollout))


def test_gap_refuses_nonfinite_logprobs_on_either_side():
    # -inf vs -inf compares equal, but its delta is NaN and would poison every mean.
    for rollout, trainer in (
        ([[-math.inf, -1.0]], [[-math.inf, -1.0]]),
        ([[-1.0, -1.0]], [[-1.0, math.nan]]),
        ([[math.inf, -1.0]], [[-1.0, -1.0]]),
    ):
        with pytest.raises(ValueError, match="Non-finite"):
            cases.gap_metrics(rollout, trainer)


def test_gap_compares_fp32_bit_patterns_not_float_equality():
    # +0.0 == -0.0 as floats, but the two FP32 patterns differ.
    gap = cases.gap_metrics([[0.0, -1.0]], [[-0.0, -1.0]])
    assert gap["bitwise_equal_fraction"] == 0.5
    assert cases.gap_metrics([[0.0, -1.0]], [[0.0, -1.0]])["bitwise_equal_fraction"] == 1.0
    # One FP32 ulp apart is a different pattern.
    ulp = struct.unpack(
        "<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", -1.0))[0] + 1)
    )[0]
    assert cases.gap_metrics([[-1.0]], [[ulp]])["bitwise_equal_fraction"] == 0.0


def test_strict_zero_gap_gate_fails_on_signed_zero_and_nonfinite():
    source = Path(mitigation.__file__).read_text()
    gate = source[source.index('self.options["require_zero_gap"]') :]
    assert 'record["gap"]["bitwise_equal_fraction"] != 1.0' in gate[:400]


def test_stability_summary_flags_spikes_skips_and_reward_drift():
    steps = [
        {"step": i, "grad_norm": 1.0, "reward_mean": 0.5, "update_skipped": False}
        for i in range(10)
    ]
    steps[3]["grad_norm"] = 9.0
    steps[5]["grad_norm"] = float("nan")
    steps[5]["update_skipped"] = True
    steps[9]["reward_mean"] = 0.0
    summary = cases.stability_summary(steps)
    assert summary["grad_norm_spike_steps"] == [3]
    assert summary["non_finite_grad_steps"] == [5]
    assert summary["skipped_update_steps"] == [5]
    assert summary["reward_first_window_mean"] == 0.5
    assert summary["reward_last_window_mean"] == 0.0


# --------------------------------------------------------------------------- orchestration


def test_engine_request_ids_match_by_prefix():
    ids = ["3-abcd1234", "13-ffff0000", "1-00000000"]
    assert mitigation._match_request(ids, "3") == "3-abcd1234"
    with pytest.raises(RuntimeError, match="matches"):
        mitigation._match_request(ids, "4")


def test_stock_engine_returns_routing_only_for_r3_and_syncs_over_nccl():
    manifest = {"checkpoint": "/ckpt"}
    plain = mitigation.stock_engine_arguments(manifest, "bfloat16", False)
    r3 = mitigation.stock_engine_arguments(manifest, "float16", True)
    assert not plain["enable_return_routed_experts"] and r3["enable_return_routed_experts"]
    assert r3["dtype"] == "float16" and plain["weight_transfer_config"] == {"backend": "nccl"}
    assert not plain["enforce_eager"] and plain["tensor_parallel_size"] == 4
    assert plain["worker_cls"].endswith("mitigation_workers.StockFingerprintWorker")
    assert "moe_backend" not in plain and r3["moe_backend"] == "triton"


def test_cli_roles():
    base = ["--run", "r", "--out", "o"]
    assert mitigation.parse_args(["prefilter", *base, "--qa", "q"]).role == "prefilter"
    args = mitigation.parse_args(["run", *base, "--qa", "q", "--pool", "p", "--arm", "strict"])
    assert (args.arm, args.steps, args.seed) == ("strict", 100, 0)
    with pytest.raises(SystemExit):
        mitigation.parse_args(["run", *base, "--qa", "q"])
    with pytest.raises(SystemExit):
        mitigation.parse_args(["prefilter", *base])
    with pytest.raises(SystemExit):
        mitigation.parse_args(["run", *base, "--qa", "q", "--pool", "p", "--steps", "0"])


def test_fingerprint_sees_every_bit():
    torch = pytest.importorskip("torch")
    workers = pytest.importorskip("benchmarks.models.qwen3_next.mitigation_workers")
    value = torch.arange(1000, dtype=torch.float32).to(torch.bfloat16)
    first = workers.tensor_fingerprint(value)
    assert first == workers.tensor_fingerprint(value.clone())
    changed = value.clone()
    changed.view(torch.int16)[500] += 1  # one ULP
    assert workers.tensor_fingerprint(changed) != first
    swapped = value.clone()
    swapped[[1, 2]] = swapped[[2, 1]]
    assert workers.tensor_fingerprint(swapped)[1] != first[1]  # order-sensitive part


def test_stop_process_group_reaps_children(tmp_path):
    """A failed run must not leave grandchildren (vLLM engine core, workers) on the GPUs."""
    pid_file = tmp_path / "child.pid"
    child = (
        "import subprocess, sys, time;"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']);"
        f"open({str(pid_file)!r}, 'w').write(str(c.pid));"
        "time.sleep(600)"
    )
    leader = subprocess.Popen([sys.executable, "-c", child], start_new_session=True)
    for _ in range(200):
        if pid_file.exists() and pid_file.read_text():
            break
        time.sleep(0.05)
    grandchild = int(pid_file.read_text())
    mitigation.stop_process_group(leader, grace=5)
    assert leader.returncode is not None
    with pytest.raises(ProcessLookupError):
        os.killpg(leader.pid, 0)
    with pytest.raises(ProcessLookupError):
        os.kill(grandchild, 0)


def test_merge_memory_takes_the_worst_rank():
    ranks = [
        {"optimizer": {"peak_allocated": 100.0, "peak_reserved": 120.0, "free": 40.0}},
        {"optimizer": {"peak_allocated": 110.0, "peak_reserved": 115.0, "free": 30.0}},
    ]
    assert mitigation.merge_memory(ranks) == {
        "optimizer": {"peak_allocated": 110.0, "peak_reserved": 120.0, "free": 30.0}
    }
    assert ranks[0]["optimizer"]["peak_allocated"] == 100.0  # inputs untouched


def test_strict_trainer_gets_the_engine_nccl_settings():
    pytest.importorskip("vllm")
    before = dict(os.environ)
    settings = mitigation.engine_nccl_settings()
    assert settings["NCCL_PROTO"] == "Simple" and settings["NCCL_MAX_NCHANNELS"] == "1"
    assert all(name.startswith("NCCL_") for name in settings)
    assert dict(os.environ) == before  # read from a scratch environment only


def test_stock_engine_compiles_without_the_shared_aot_cache():
    base = {"OMP_NUM_THREADS": "16", "VLLM_PLUGINS": ""}
    for name, arm in cases.ARMS.items():
        if arm["path"] == "strict":
            continue
        env = mitigation.rollout_environment(base, arm)
        assert env["VLLM_USE_AOT_COMPILE"] == "0", name
        assert env["TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER"] == "0", name
        assert env["CUDA_VISIBLE_DEVICES"] == mitigation.ROLLOUT_GPUS
    assert "VLLM_USE_AOT_COMPILE" not in base


def test_engine_startup_limit_leaves_room_for_a_normal_start():
    # B200 engine startup measured 256-414 s; the limit must not cut a slow start short.
    assert mitigation.ENGINE_STARTUP_LIMIT_S >= 4 * 414


def test_fp16_loss_scale_starts_where_updates_can_land():
    # 2**32 (Megatron's default) skipped every update of the B200 FP16 gate.
    scale = mitigation.FP16_INITIAL_LOSS_SCALE
    assert scale <= 2.0**16 and math.log2(scale).is_integer()


class _ScaledOptimizer:
    """Megatron's MixedPrecisionOptimizer in miniature: step() prepares grads again."""

    def __init__(self, grad, scale, overflow=False):
        self.grad, self.scale, self.overflow, self.updates = grad, scale, overflow, 0

    def prepare_grads(self):
        self.grad /= self.scale
        self.updates += 1
        return self.overflow

    def step(self):
        if self.prepare_grads():
            return False, None, None
        return True, self.grad, 0


def _vime_fp16_step(optimizer):
    # VIME's train_one_step with check_for_nan_in_loss_and_grad off.
    if optimizer.prepare_grads():
        return None
    return optimizer.step()[1]


def test_fp16_gradients_unscale_once_per_step():
    plain = _ScaledOptimizer(0.7 * 2.0**15, 2.0**15)
    assert _vime_fp16_step(plain) == pytest.approx(0.7 / 2.0**15)  # VIME's double unscale
    fixed = _ScaledOptimizer(0.7 * 2.0**15, 2.0**15)
    with mitigation.PrepareGradsOnce(fixed) as once:
        assert _vime_fp16_step(fixed) == pytest.approx(0.7)
    assert (once.calls, fixed.updates) == (2, 1)
    assert fixed.prepare_grads == once.original  # restored after the step


def test_fp16_overflow_still_skips_the_step():
    skipped = _ScaledOptimizer(math.inf, 2.0**16, overflow=True)
    with mitigation.PrepareGradsOnce(skipped) as once:
        assert _vime_fp16_step(skipped) is None
    assert (once.calls, skipped.updates) == (1, 1)


def test_grad_clipping_is_chunked_below_the_tensor_table(monkeypatch):
    import types

    calls = []

    def scale(noop, lists, coeff):
        assert sum(len(part) for part in lists) <= 100
        for src, dst in zip(*lists, strict=True):
            dst[0] = src[0] * coeff

    def l2norm(noop, lists):
        return "norm"

    def applier(op, noop, lists, *args):
        calls.append(len(lists[0]))
        return op(noop, lists, *args)

    clip_grads = types.SimpleNamespace(multi_tensor_applier=applier, multi_tensor_scale_impl=scale)
    optimizer = types.ModuleType("megatron.core.optimizer")
    optimizer.clip_grads = clip_grads
    monkeypatch.setitem(sys.modules, "megatron.core.optimizer", optimizer)
    chunked = mitigation.install_chunked_grad_clipping(limit=100)
    assert mitigation.install_chunked_grad_clipping(limit=100) is chunked  # once only
    grads = [[float(i)] for i in range(257)]
    clip_grads.multi_tensor_applier(scale, None, [grads, grads], 0.5)
    assert calls == [50] * 5 + [7]
    assert grads == [[i * 0.5] for i in range(257)]
    assert clip_grads.multi_tensor_applier(l2norm, None, [grads]) == "norm"  # not chunked


def test_every_trainer_loads_kernels_from_memory():
    source = Path(mitigation.__file__).read_text()
    assert 'trainer_env["TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER"] = "0"' in source


# --------------------------------------------------------------------------- forward-only


def test_forward_only_flag_defaults_off_and_reaches_the_trainer():
    flags = ["run", "--run", "r", "--out", "o", "--qa", "q", "--pool", "p"]
    assert mitigation.parse_args(flags).forward_only is False
    assert mitigation.parse_args([*flags, "--forward-only"]).forward_only is True
    source = Path(mitigation.__file__).read_text()
    forward = source[source.index("def orchestrate_forward_only") : source.index("def parse_args")]
    assert '"--forward-only"' in forward and '"--replays"' in forward
    assert '"forward_only": args.forward_only' in source


def test_forward_only_step_stops_before_the_update():
    """The branch sits between the old-logprob pass and everything that needs gradients."""
    source = Path(mitigation.__file__).read_text()
    step = source[source.index("    def step(self") : source.index("    def _gather_logprobs")]
    branch = step.index("if self.forward_only:")
    assert step.index("forward_only(get_log_probs_and_entropy") < branch
    for later in ("compute_advantages_and_returns(self.args", "train_one_step(", "self.sync()"):
        assert branch < step.index(later), later
    # The replay rows of this step must not reach the next step's routing diagnostic.
    assert "RoutingReplay.clear_all()" in step[branch : step.index("return self._record", branch)]
    # No optimizer, no DDP wrapper, no weight-transfer engine in a forward-only run.
    assert "training=not self.forward_only" in source
    run = source[source.index("    def run(self") :]
    assert (
        "self.connect_client()" in run and "if not self.forward_only:\n            identity" in run
    )


def test_forward_only_records_have_no_update_and_still_summarize(tmp_path):
    trainer = object.__new__(mitigation.Trainer)
    trainer.strict, trainer.forward_only, trainer.out = False, True, tmp_path
    (tmp_path / "steps").mkdir()
    (tmp_path / "tokens").mkdir()
    payload = {
        "requests": [{}, {}],
        "results": [
            {"tokens": [1, 2], "finish_reason": "stop", "vllm_logprobs": [-1.0, -2.0]},
            {"tokens": [3], "finish_reason": "stop", "vllm_logprobs": [-0.5]},
        ],
        "raw_rewards": [1.0, 0.0],
    }
    trainer_lp = {0: [-1.0, -2.0], 1: [-0.25]}
    record = trainer._record(
        0, [3], payload, trainer_lp, [], None, {"rollout_s": 1.0}, {"memory_gib": {}}
    )
    assert record["grad_norm"] is None and record["update_skipped"] is None
    assert record["gap"]["bitwise_equal_fraction"] == pytest.approx(2 / 3)
    summary = cases.stability_summary([record])
    assert summary["skipped_update_steps"] == [] and summary["non_finite_grad_steps"] == []


def test_memory_cap_makes_a_big_gpu_as_small_as_an_h100():
    source = Path(mitigation.__file__).read_text()
    assert 'os.environ.get("MITIGATION_MEMORY_CAP_GIB")' in source
    assert "set_per_process_memory_fraction" in source


def test_forward_only_records_first_and_scores_after_the_engine_is_gone():
    """One 4-GPU node holds the engine or the trainer, so the two phases never overlap."""
    source = Path(mitigation.__file__).read_text()
    forward = source[source.index("def orchestrate_forward_only") : source.index("def parse_args")]
    assert forward.index('"record"') < forward.index("stop_process_group(process)")
    assert forward.index("stop_process_group(process)") < forward.index('"trainer"')
    assert mitigation.FORWARD_ONLY_GPUS == "0,1,2,3"
    for gpus in ("FORWARD_ONLY_GPUS",):
        assert forward.count(gpus) >= 3
    assert "ROLLOUT_GPUS" not in forward and "TRAIN_GPUS" not in forward


class _Engine:
    """Stands in for the rollout server: a reply that depends only on the request."""

    def __init__(self):
        self.calls = []

    def call(self, command, payload=None):
        self.calls.append(command)
        if command == "shutdown":
            return None
        return {
            "seconds": 1.5,
            "results": [
                {"tokens": [r["seed"]], "marker": r["prompt"]} for r in payload["requests"]
            ],
        }


def test_recorded_rollouts_replay_exactly(tmp_path):
    import numpy as np

    prompts = {3: [1, 2, 3], 5: [4, 5]}
    schedule = [[3, 5], [5, 3]]

    class Engine(_Engine):
        def call(self, command, payload=None):
            reply = super().call(command, payload)
            if command == "generate":
                reply["results"][0]["routed_experts"] = np.arange(6, dtype=np.int16).reshape(3, 2)
            return reply

    engine = Engine()
    mitigation.record_replies(engine, prompts, 7, schedule, tmp_path)
    assert engine.calls == ["generate", "generate"] and len(list(tmp_path.glob("*.pkl"))) == 2
    replay = mitigation.ReplayClient(tmp_path)
    for step, questions in enumerate(schedule):
        payload = mitigation.generate_payload(
            mitigation.rollout_requests(prompts, 7, step, questions)
        )
        reply = replay.call("generate", payload)
        assert reply["seconds"] == 1.5 and len(reply["results"]) == len(questions) * (
            cases.SAMPLES_PER_PROMPT
        )
        assert reply["results"][0]["routed_experts"].dtype == np.int16
    assert replay.call("shutdown") is None


def test_replay_refuses_a_different_schedule_or_a_weight_update(tmp_path):
    prompts = {3: [1, 2, 3]}
    mitigation.record_replies(_Engine(), prompts, 7, [[3]], tmp_path)
    replay = mitigation.ReplayClient(tmp_path)
    other_seed = mitigation.generate_payload(mitigation.rollout_requests(prompts, 8, 0, [3]))
    other_step = mitigation.generate_payload(mitigation.rollout_requests(prompts, 7, 1, [3]))
    for payload in (other_seed, other_step):
        with pytest.raises(RuntimeError, match="No recorded reply"):
            replay.call("generate", payload)
    with pytest.raises(RuntimeError, match="cannot answer"):
        replay.call("update_weights", {})
    with pytest.raises(RuntimeError, match="already recorded"):
        mitigation.record_replies(_Engine(), prompts, 7, [[3]], tmp_path)


def test_record_role_needs_the_questions_like_a_run():
    flags = ["record", "--run", "r", "--out", "o", "--replays", "rep"]
    with pytest.raises(SystemExit):
        mitigation.parse_args(flags)
    parsed = mitigation.parse_args([*flags, "--qa", "q", "--pool", "p", "--forward-only"])
    assert parsed.role == "record" and str(parsed.replays) == "rep"
