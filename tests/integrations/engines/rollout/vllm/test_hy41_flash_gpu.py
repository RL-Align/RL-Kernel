# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash rollout in vLLM with unmerged LoRA, on the shrunk F4 fixture or the release.

``vl`` and ``text`` need one GPU. ``tp2`` and ``tp4`` shard every module over 2 or 4 GPUs;
``ep2`` and ``ep4`` add expert parallelism, where each rank holds whole experts instead. They
run the VL architecture, which the release resolves to, and skip with fewer GPUs.

``release_tp8`` and ``release_ep8`` run the same checks on the released BF16 weights, whose
directory ``RL_KERNEL_HY41_RELEASE`` names (440 GB), with text prompts and adapters on five
layers. There vLLM's own repeats of a long prompt differ by about 0.035 per token on average, so
each adapter is made strong enough to change the reference by much more than that.
``release_ep8`` is the parallel layout of the release's own serving command.

vLLM is the native engine here, so differences from the PyTorch reference are measured and
reported, not required to be zero. ``RL_KERNEL_HY41_REFERENCE`` is the ``PYTHONPATH`` of a
Transformers that has ``hy_v4_flash`` (and of ``accelerate`` for the release); without it the
reference tests skip. ``RL_KERNEL_HY41_REPORT`` names a JSON file for the measured numbers.
"""

import json
import os
import pathlib
import random
import subprocess
import sys

import pytest
import torch

pytest.importorskip("vllm.models.hy_v4_flash", reason="needs a vLLM with hy_v4_flash")

from rl_engine.integrations.hy41_flash import prefix_cache, rollout_logprobs  # noqa: E402
from tests.helpers import hy41_flash_fixture as fixture  # noqa: E402

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]

ROOT = pathlib.Path(__file__).resolve().parents[5]
GROUPS = list(fixture.target_groups())
REPORT: dict = {"fixture": fixture.MARK, "targets": {}}
LAYOUTS = ["vl", "text", "tp2", "ep2", "tp4", "ep4", "release_ep8", "release_tp8"]


@pytest.fixture(autouse=True)
def report():
    yield
    if path := os.environ.get("RL_KERNEL_HY41_REPORT"):
        pathlib.Path(path).write_text(json.dumps(REPORT, indent=2))


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("hy41")


MIN_CHANGE = 0.2  # of the reference's log-probs by a release adapter; vLLM's noise is 0.035


class Suite:
    """A checkpoint with its prompts, adapters and reference scores."""

    def __init__(self, work, release: str | None) -> None:
        self.work, self.release = work, release
        self.gains: dict[str | None, float] = {}
        self.bf16: dict[str | None, torch.Tensor] = {}  # the reference in BF16; fixture: FP32
        if release:
            config = json.loads((pathlib.Path(release) / "config.json").read_text())
            self.config = config["text_config"]
            kinds = self.config["layer_types"]
            window = [i for i, kind in enumerate(kinds) if kind == "sliding_attention"]
            # The dense layer, both sparse MoE layers after it, the first and last window layer.
            sparse = [i for i in range(len(kinds)) if i not in window][:3]
            self.groups = fixture.target_groups(self.config, {*sparse, window[0], window[-1]})
            self.checkpoint = release
            self.short = self.encode((ROOT / "LICENSE").read_text())[:192]
            self.long = self.encode((ROOT / "README.md").read_text())[:2600]
            every = [name for names in self.groups.values() for name in names]
            self.scales, self.gain = fixture.weight_scales(release, every), 0.5
        else:
            rng = random.Random(0)
            self.config, self.groups = fixture.TEXT_CONFIG, fixture.target_groups()
            self.checkpoint = str(fixture.write_checkpoint(work / "vl", vl=True))
            self.short = [rng.randrange(4000) for _ in range(192)]
            self.long = [rng.randrange(4000) for _ in range(2600)]
            self.scales, self.gain = None, 1.0
        assert len(self.long) == 2600  # more than IndexPool's 2,048 tokens
        assert list(self.groups) == GROUPS
        every = [name for names in self.groups.values() for name in names]
        self.adapters = {g: self.adapter(g, names) for g, names in self.groups.items()}
        self.adapters["zero"] = self.adapter("zero", every, gain=0.0)
        self.adapters["all"] = self.adapter("all", every, gain=0.3)
        self.zeros = {
            g: self.adapter(f"zero.{g}", names, gain=0.0) for g, names in self.groups.items()
        }
        self._reference = None

    def tokenizer(self):
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(pathlib.Path(self.release) / "tokenizer.json"))

    def encode(self, text: str) -> list[int]:
        return self.tokenizer().encode(text, add_special_tokens=False).ids

    def adapter(self, label, names, *, gain: float = 1.0, seed: int = 1) -> str:
        out = self.work / ("release" if self.release else "fixture") / label
        gain *= self.gain
        fixture.write_adapter(
            out, names, gain=gain, seed=seed, config=self.config, scales=self.scales
        )
        return str(out)

    def reference(self) -> dict | None:
        """Log-probs of both prompts from Transformers with a plain B(Ax), by adapter."""
        path = os.environ.get("RL_KERNEL_HY41_REFERENCE")
        if self._reference is None and path:
            runs = [(None, 1.0)] + [
                (name, gain)
                for name in self.adapters
                for gain in (
                    (2.0, 4.0, 8.0, 16.0, 32.0) if self.release and name != "zero" else (1.0,)
                )
            ]
            fp32 = self._run_reference(path, runs, "float32")
            bf16 = self._run_reference(path, runs, "bfloat16") if self.release else fp32
            self._reference, self.bf16 = {}, {}
            for name, gain in runs:
                before = self._reference.get(name)
                if before is None or _mean(before, fp32[None, 1.0]) < MIN_CHANGE:
                    self._reference[name], self.bf16[name] = fp32[name, gain], bf16[name, gain]
                    self.gains[name] = gain
            for name, gain in self.gains.items():
                if gain != 1.0:
                    self._scale_adapter(self.adapters[name], gain)
        return self._reference

    def _run_reference(self, path: str, runs, dtype: str) -> dict:
        jobs = [
            {"adapter": self.adapters.get(name), "gain": gain, "token_ids": ids}
            for name, gain in runs
            for ids in (self.short, self.long)
        ]
        tag = f"{'release' if self.release else 'fixture'}-{dtype}"
        jobs_path, out = self.work / f"{tag}-jobs.json", self.work / f"{tag}-reference.json"
        jobs_path.write_text(json.dumps(jobs))
        env = {**os.environ, "PYTHONPATH": path}
        if not self.release:  # one GPU is enough
            env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        script = ROOT / "tests/helpers/hy41_flash_reference.py"
        command = [sys.executable, script, self.checkpoint, jobs_path, out, dtype]
        subprocess.run(command, env=env, check=True)
        scores = json.loads(out.read_text())
        return {
            run: torch.tensor(scores[2 * i] + scores[2 * i + 1]).double()
            for i, run in enumerate(runs)
        }

    @staticmethod
    def _scale_adapter(path: str, gain: float) -> None:
        from safetensors.torch import load_file, save_file

        file = pathlib.Path(path) / "adapter_model.safetensors"
        tensors = load_file(file)
        save_file({k: t * gain if ".lora_B." in k else t for k, t in tensors.items()}, file)


_suites: dict[bool, Suite] = {}


@pytest.fixture(scope="module", params=LAYOUTS)
def layout(request):
    ranks = int(request.param[-1]) if request.param[-1].isdigit() else 1
    if torch.cuda.device_count() < ranks:
        pytest.skip(f"needs {ranks} GPUs")
    return request.param, ranks


@pytest.fixture(scope="module")
def suite(layout, work):
    release = layout[0].startswith("release")
    path = os.environ.get("RL_KERNEL_HY41_RELEASE")
    if release and not path:
        pytest.skip("RL_KERNEL_HY41_RELEASE is not set")
    if release not in _suites:
        _suites[release] = Suite(work, path if release else None)
    _suites[release].reference()  # before vLLM takes the GPUs
    return _suites[release]


@pytest.fixture(scope="module")
def reference(suite):
    if suite.reference() is None:
        pytest.skip("RL_KERNEL_HY41_REFERENCE is not set")
    return suite.reference()


def _plugin_path(work) -> str:
    """The checkout, plus its vLLM plugin entry point if RL-Kernel is not installed."""
    info = work / "plugin" / "rl_kernel_checkout-0.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: rl-kernel-checkout\nVersion: 0\n")
    target = "rl_engine.integrations.engines.rollout.vllm.runtime:register_vllm_plugin"
    (info / "entry_points.txt").write_text(f"[vllm.general_plugins]\nrl_kernel = {target}\n")
    return os.pathsep.join([str(ROOT), str(info.parent), os.environ.get("PYTHONPATH", "")])


@pytest.fixture(scope="module")
def llm(layout, suite, work):
    from vllm import LLM

    name, ranks = layout
    vl = name != "text"
    checkpoint = suite.checkpoint if vl else str(fixture.write_checkpoint(work / name))
    env = pytest.MonkeyPatch()
    env.setenv("RL_KERNEL_HY41_ROLLOUT", "1")
    env.setenv("PYTHONPATH", _plugin_path(work))
    env.syspath_prepend(str(work / "plugin"))
    env.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    engine = LLM(
        model=checkpoint,
        tensor_parallel_size=ranks,
        enable_expert_parallel="ep" in name[-3:],
        skip_tokenizer_init=True,
        language_model_only=vl,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=8,
        max_loras=2,
        max_cpu_loras=4,
        max_model_len=4096,
        max_num_batched_tokens=2048,  # the long prompt is prefilled in two chunks
        max_num_seqs=8,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.7 if suite.release else 0.3,
        enforce_eager=True,
        worker_extension_cls=rollout_logprobs.WORKER_EXTENSION,
    )
    engine.rlk_name, engine.rlk_ranks, engine.rlk_suite = name, ranks, suite
    yield engine
    engine.llm_engine.engine_core.shutdown()
    del engine
    env.undo()


_ids: dict[str, int] = {}


def _lora(name, path, **kw):
    from vllm.lora.request import LoRARequest

    return LoRARequest(name, _ids.setdefault(name, len(_ids) + 1), path, **kw)


def _score(llm, lora=None) -> torch.Tensor:
    """vLLM's log-probs of the tokens of both prompts, one request at a time."""
    from vllm import SamplingParams

    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
    out = []
    for ids in (llm.rlk_suite.short, llm.rlk_suite.long):
        prompt = {"prompt_token_ids": ids}
        result = llm.generate(prompt, params, lora_request=lora, use_tqdm=False)[0]
        out += [step[t].logprob for t, step in zip(ids[1:], result.prompt_logprobs[1:])]
    scores = torch.tensor(out).double()
    assert scores.isfinite().all()  # the closest-pair checks below could skip a NaN run
    return scores


def _mean(a, b) -> float:
    return float((a - b).abs().mean())


def _spread(runs, others) -> list[dict]:
    """Differences of each run from each other run, for both prompts apart."""
    cut, rows = 191, []
    for i, a in enumerate(runs):
        for j, b in enumerate(others):
            for name, part in (("short", slice(cut)), ("long", slice(cut, None))):
                diff = (a[part] - b[part]).abs()
                changed = diff.nonzero().flatten()
                rows.append(
                    {
                        "pair": [i, j],
                        "prompt": name,
                        "max": float(diff.max()),
                        "mean": float(diff.mean()),
                        "changed": len(changed),
                        "first_changed": int(changed[0]) if len(changed) else None,
                    }
                )
    return rows


@pytest.fixture(scope="module")
def base(llm):
    """Four runs without an adapter; the first one after start-up is only reported."""
    cold, *runs = [_score(llm) for _ in range(4)]
    arch = llm.rlk_name
    REPORT[f"base_cold_vs_warm_{arch}"] = _spread([cold], runs)
    REPORT[f"base_warm_vs_warm_{arch}"] = _spread(runs[:1], runs[1:])
    REPORT[f"base_scores_{arch}"] = [run.tolist() for run in (cold, *runs)]
    return runs


def _noise(base) -> float:
    """The engine's own run-to-run mean difference; 0 if warm runs are bit-identical."""
    return max(_mean(a, b) for a in base for b in base)


def _gap(runs, base) -> float:
    return min(_mean(run, want) for run in runs for want in base)


def _short_changes(runs, base) -> list[int]:
    """Changed log-probs of the short prompt in each run; vLLM repeats that prompt bit for bit."""
    short = slice(191)
    assert all(torch.equal(run[short], base[0][short]) for run in base)
    return [int((run[short] != base[0][short]).sum()) for run in runs]


def _within_noise(runs, base) -> bool:
    """Like another run of ``base``; the closest pairs of two samples of runs vary somewhat."""
    return _gap(runs, base) <= 1.5 * _noise(base)


def test_model_class(llm):
    text = llm.rlk_name == "text"
    want = "RlkHYV4FlashForCausalLM" if text else "RlkHYV4FlashVLForConditionalGeneration"
    layouts = llm.collective_rpc("rlk_model_layout")
    assert [model for model, _, _ in layouts] == [want] * llm.rlk_ranks
    # With expert parallelism the ranks split the experts; otherwise each has a part of all.
    split = llm.rlk_ranks if "ep" in llm.rlk_name[-3:] else 1
    size = llm.rlk_suite.config["n_routed_experts"] // split
    assert sorted(first for _, first, _ in layouts) == [
        rank * size if split > 1 else 0 for rank in range(llm.rlk_ranks)
    ]
    assert {count for _, _, count in layouts} == {size}


def test_base_matches_reference(llm, base, reference):
    drift = _mean(base[0], reference[None])
    kind = "release" if llm.rlk_suite.release else "fixture"
    REPORT[f"reference_scores_{kind}"] = {str(k): v.tolist() for k, v in reference.items()}
    REPORT[f"bf16_reference_scores_{kind}"] = {
        str(k): v.tolist() for k, v in llm.rlk_suite.bf16.items()
    }
    REPORT[f"gains_{kind}"] = {str(k): v for k, v in llm.rlk_suite.gains.items()}
    REPORT[f"base_vs_reference_mean_{llm.rlk_name}"] = drift
    # Independent random log-softmax values over 4,096 tokens would differ by more than 1.
    assert drift < 0.4


def test_release_is_coherent(llm, base):
    suite = llm.rlk_suite
    if not suite.release:
        pytest.skip("random weights")
    from vllm import SamplingParams

    prompt = {"prompt_token_ids": suite.encode("The capital of France is the city of")}
    params = SamplingParams(max_tokens=8, temperature=0.0)
    text = suite.tokenizer().decode(
        list(llm.generate(prompt, params, use_tqdm=False)[0].outputs[0].token_ids)
    )
    REPORT[f"generated_{llm.rlk_name}"] = text
    REPORT[f"mean_logprob_{llm.rlk_name}"] = [float(p.mean()) for p in base[0].split([191, 2599])]
    assert "Paris" in text
    assert min(REPORT[f"mean_logprob_{llm.rlk_name}"]) > -4


def _finalizes_two_ways(llm) -> bool:
    """Whether vLLM uses FlashInfer's BF16 LoRA experts (``TrtLlmBf16LoRAExperts``).

    They need a multiple of 128 as each rank's expert width. A batch without any adapter then
    skips the LoRA code and lets FlashInfer sum the experts; with one, vLLM's own kernel does.
    """
    ranks = 1 if "ep" in llm.rlk_name[-3:] else llm.rlk_ranks
    return llm.rlk_suite.config["moe_intermediate_size"] // ranks % 128 == 0


def test_zero_b_changes_nothing(llm, base, suite):
    runs = [_score(llm, _lora("zero", suite.adapters["zero"])) for _ in range(3)]
    arch = llm.rlk_name
    REPORT[f"zero_b_vs_base_{arch}"] = _spread(runs, base)
    REPORT[f"zero_b_scores_{arch}"] = [run.tolist() for run in runs]
    changed = _short_changes(runs, base)
    if any(changed):  # name the modules that do it
        by_group = {g: _score(llm, _lora(f"zero.{g}", p)) for g, p in suite.zeros.items()}
        changed = dict(zip(by_group, _short_changes(by_group.values(), base)))
        REPORT[f"zero_b_changed_{arch}"] = changed
        assert _finalizes_two_ways(llm), f"changed log-probs of the short prompt: {changed}"
        # Two roundings of the same sum: one result for every adapter, no further from FP32.
        short = slice(191)
        assert all(torch.equal(run[short], runs[0][short]) for run in by_group.values())
        if (want := suite.reference()) is not None:
            far = [_mean(run[short], want[None][short]) for run in (runs[0], base[0])]
            REPORT[f"zero_b_and_base_vs_reference_{arch}"] = far
            assert far[0] < 2 * far[1]
    assert _within_noise(runs, base)


@pytest.mark.parametrize("group", [*GROUPS, "all"])
def test_target_alone(llm, base, suite, reference, group):
    """The adapter changes the output, and changes it as the reference's same adapter does.

    Strong adapters amplify rounding: with all targets adapted, the release's reference in BF16,
    vLLM's precision, can be 0.3 from the one in FP32 while each block agrees to BF16 rounding.
    So the release is compared with both, and must be about as close to FP32 as BF16 allows."""
    got = _score(llm, _lora(group, suite.adapters[group]))
    names = [name for name in reference if name != "zero"]
    drift = {n: min(_mean(got, reference[n]), _mean(got, suite.bf16[n])) for n in names}
    row = {
        "change_mean": _mean(got, base[0]),
        "change_max": float((got - base[0]).abs().max()),
        "reference_change_mean": _mean(reference[group], reference[None]),
        "vs_reference_mean": _mean(got, reference[group]),
        "vs_nearer_reference_mean": drift[group],
        "bf16_vs_fp32_reference_mean": _mean(suite.bf16[group], reference[group]),
        "vs_reference_max": float((got - reference[group]).abs().max()),
        "vs_reference_without_lora_mean": drift[None],
    }
    REPORT["targets"][f"{llm.rlk_name}:{group}"] = row
    REPORT.setdefault("target_scores", {})[f"{llm.rlk_name}:{group}"] = got.tolist()
    assert _gap([got], base) > _noise(base)
    assert drift[group] < 0.5 * drift[None]
    assert min(drift, key=drift.get) == group  # not some other projection's effect
    if suite.release:
        rounding = max(row["bf16_vs_fp32_reference_mean"], _noise(base))
        assert row["vs_reference_mean"] < 1.5 * rounding


def test_bad_adapter_is_refused_and_the_engine_survives(llm, base, suite):
    from safetensors.torch import load_file, save_file

    path = pathlib.Path(suite.adapter("bad", suite.groups["sparse.kv_a_proj_with_mqa"]))
    tensors = load_file(path / "adapter_model.safetensors")
    key = "base_model.model.model.layers.0.self_attn.kv_a_proj_with_mqa.lora_B.weight"
    tensors[key] = tensors[key][:512].clone()  # the rope rows vLLM would leave at zero
    save_file(tensors, path / "adapter_model.safetensors")
    with pytest.raises(Exception, match="expected"):
        llm.llm_engine.add_lora(_lora("bad", str(path)))
    runs = [_score(llm) for _ in range(3)]
    REPORT[f"base_after_adapters_{llm.rlk_name}"] = _spread(runs, base)
    assert not any(_short_changes(runs, base))
    assert _within_noise(runs, base)


def _generate(llm, lora=None, salt=None, score=None):
    from vllm import SamplingParams

    prompt = {"prompt_token_ids": llm.rlk_suite.long, **({"cache_salt": salt} if salt else {})}
    params = SamplingParams(
        max_tokens=4, temperature=0.0, logprobs=20, logprob_token_ids=score, ignore_eos=True
    )
    return llm.generate(prompt, params, lora_request=lora, use_tqdm=False)[0]


def _first_gap(a, b, tokens) -> float:
    """Mean difference of the first step's log-probs of ``tokens``, averaged over the runs."""

    def mean(outs, token) -> float:
        return sum(out.outputs[0].logprobs[0][token].logprob for out in outs) / len(outs)

    gap = sum(abs(mean(a, t) - mean(b, t)) for t in tokens) / len(tokens)
    assert gap < float("inf")  # also fails for NaN
    return gap


def test_stale_prefix_pages_are_detected(llm, suite):
    names = suite.groups["sparse.kv_a_proj_with_mqa"] + suite.groups["window.kv_a_proj_with_mqa"]
    path = suite.adapter("policy", names, seed=1)
    old = prefix_cache.adapter_digest(path)
    guard = prefix_cache.PrefixCacheGuard(lambda event: None)
    llm.reset_prefix_cache()

    lora = _lora("policy", path)
    guard.check("policy", path, old)
    assert _generate(llm, lora).num_cached_tokens == 0
    assert _generate(llm, lora).num_cached_tokens > 0  # the cache works for this model

    new = prefix_cache.adapter_digest(suite.adapter("policy", names, seed=2))
    llm.llm_engine.add_lora(_lora("policy", path, load_inplace=True))
    salt = prefix_cache.adapter_salt(new)
    # The new adapter's 20 best tokens; the old pages can rank none of them among their best.
    best = _generate(llm, lora, salt=f"{salt}.0").outputs[0].logprobs[0]
    score = sorted(best, key=lambda t: best[t].rank)[:20]
    stale = [_generate(llm, lora, score=score) for _ in range(3)]
    fresh = [_generate(llm, lora, f"{salt}{s}", score) for s in ("", ".1", ".2")]
    # vLLM reuses the old adapter's pages without a message, and the result is wrong ...
    assert all(out.num_cached_tokens > 0 for out in stale)
    assert all(out.num_cached_tokens == 0 for out in fresh)
    # ... which the guard refuses; the salt or a reset gives the right pages.
    with pytest.raises(prefix_cache.StalePrefixCacheError):
        guard.check("policy", path, new)
    guard.check("policy", path, new, salt)
    clean = []
    for _ in range(3):
        llm.reset_prefix_cache()
        guard.invalidated("adapter update")
        guard.check("policy", path, new)
        clean.append(_generate(llm, lora, score=score))
    assert all(out.num_cached_tokens == 0 for out in clean)
    row = {
        "cached_tokens": stale[0].num_cached_tokens,
        "stale_vs_fresh": _first_gap(stale, fresh, score),
        "reset_vs_fresh": _first_gap(clean, fresh, score),
    }
    REPORT[f"stale_prefix_{llm.rlk_name}"] = row
    # vLLM's recomputation of a long prompt is not always bit-identical, stale pages are far off.
    assert row["reset_vs_fresh"] < 0.25 * row["stale_vs_fresh"]


def test_rollout_logprobs_come_from_the_sampler(llm, suite):
    from vllm import SamplingParams

    rollout_logprobs.enable(llm)
    loras = [
        None,
        _lora("dense.up_proj", suite.adapters["dense.up_proj"]),
        _lora("all", suite.adapters["all"]),
    ]
    prompts = [{"prompt_token_ids": ids} for ids in (suite.short, suite.long, suite.short[:64])]
    params = SamplingParams(max_tokens=16, temperature=1.0, seed=7, logprobs=0)
    outputs = llm.generate(prompts, params, lora_request=loras, use_tqdm=False)
    ledger = rollout_logprobs.read_ledger(llm, [o.request_id for o in outputs], drop=False)
    records = rollout_logprobs.collect(llm, outputs)
    assert [r.adapter_id for r in records] == [0, loras[1].lora_int_id, loras[2].lora_int_id]
    assert all(len(r.logprobs) == 4 * len(r.token_ids) > 0 for r in records)

    # The actor's scores of the same tokens: one full pass instead of prefill plus decode.
    record, lora = records[2], loras[2]
    tokens = [*suite.short[:64], *record.token_ids]
    scoring = SamplingParams(max_tokens=1, prompt_logprobs=0)
    scored = llm.generate({"prompt_token_ids": tokens}, scoring, lora_request=lora, use_tqdm=False)[
        0
    ].prompt_logprobs[64:]
    actor = [step[t].logprob for t, step in zip(record.token_ids, scored)]
    REPORT[f"rescore_max_{llm.rlk_name}"] = max(abs(a - b) for a, b in zip(actor, record.values()))
    for scores in (rollout_logprobs.fp32_bytes(actor), record.logprobs):  # even if bit-equal
        echoed = rollout_logprobs.RolloutLogprobs(
            record.request_id, record.token_ids, scores, record.logprobs_mode, lora.lora_int_id, ""
        )
        with pytest.raises(rollout_logprobs.LogprobSourceError):
            rollout_logprobs.check_source(echoed, ledger)
