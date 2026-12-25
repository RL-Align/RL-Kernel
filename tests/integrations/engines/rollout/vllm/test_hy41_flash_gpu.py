# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash rollout in vLLM with unmerged LoRA, on one GPU and the shrunk F4 fixture.

vLLM is the native engine here, so differences from the PyTorch reference are measured and
reported, not required to be zero. ``RL_KERNEL_HY41_REFERENCE`` names a directory with a
Transformers that has ``hy_v4_flash``; without it the reference tests skip.
``RL_KERNEL_HY41_REPORT`` names a JSON file for the measured numbers.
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
GROUPS = fixture.target_groups()
_rng = random.Random(0)
SHORT = [_rng.randrange(4000) for _ in range(192)]
LONG = [_rng.randrange(4000) for _ in range(2600)]  # more than IndexPool's 2,048 tokens
REPORT: dict = {"fixture": fixture.MARK, "targets": {}}


@pytest.fixture(scope="module", autouse=True)
def report():
    yield
    if path := os.environ.get("RL_KERNEL_HY41_REPORT"):
        pathlib.Path(path).write_text(json.dumps(REPORT, indent=2))


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("hy41")


@pytest.fixture(scope="module")
def adapters(work):
    paths = {g: str(fixture.write_adapter(work / g, names)) for g, names in GROUPS.items()}
    every = [name for names in GROUPS.values() for name in names]
    paths["zero"] = str(fixture.write_adapter(work / "zero", every, gain=0.0))
    paths["all"] = str(fixture.write_adapter(work / "all", every, gain=0.3))
    return paths


@pytest.fixture(scope="module")
def reference(work, adapters):
    """Log-probs of SHORT and LONG from Transformers with a plain B(Ax), by adapter."""
    path = os.environ.get("RL_KERNEL_HY41_REFERENCE")
    if not path:
        pytest.skip("RL_KERNEL_HY41_REFERENCE is not set")
    checkpoint = fixture.write_checkpoint(work / "reference", vl=True)
    names = [None, *adapters]
    jobs = [
        {"adapter": adapters.get(name), "token_ids": ids} for name in names for ids in (SHORT, LONG)
    ]
    (work / "jobs.json").write_text(json.dumps(jobs))
    script = ROOT / "tests/helpers/hy41_flash_reference.py"
    subprocess.run(
        [sys.executable, script, checkpoint, work / "jobs.json", work / "reference.json"],
        env={**os.environ, "PYTHONPATH": path},
        check=True,
    )
    scores = json.loads((work / "reference.json").read_text())
    return {
        name: torch.tensor(scores[2 * i] + scores[2 * i + 1]).double()
        for i, name in enumerate(names)
    }


def _plugin_path(work) -> str:
    """The checkout, plus its vLLM plugin entry point if RL-Kernel is not installed."""
    info = work / "plugin" / "rl_kernel_checkout-0.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: rl-kernel-checkout\nVersion: 0\n")
    target = "rl_engine.integrations.engines.rollout.vllm.runtime:register_vllm_plugin"
    (info / "entry_points.txt").write_text(f"[vllm.general_plugins]\nrl_kernel = {target}\n")
    return os.pathsep.join([str(ROOT), str(info.parent), os.environ.get("PYTHONPATH", "")])


@pytest.fixture(scope="module", params=["vl", "text"])
def llm(request, work):
    from vllm import LLM

    vl = request.param == "vl"
    env = pytest.MonkeyPatch()
    env.setenv("RL_KERNEL_HY41_ROLLOUT", "1")
    env.setenv("PYTHONPATH", _plugin_path(work))
    env.syspath_prepend(str(work / "plugin"))
    env.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    engine = LLM(
        model=str(fixture.write_checkpoint(work / request.param, vl=vl)),
        skip_tokenizer_init=True,
        language_model_only=vl,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=8,
        max_loras=2,
        max_cpu_loras=4,
        max_model_len=4096,
        max_num_batched_tokens=2048,  # LONG is prefilled in two chunks
        max_num_seqs=8,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.3,
        enforce_eager=True,
        worker_extension_cls=rollout_logprobs.WORKER_EXTENSION,
    )
    engine.rlk_vl = vl
    yield engine
    engine.llm_engine.engine_core.shutdown()
    del engine
    env.undo()


_ids: dict[str, int] = {}


def _lora(name, path, **kw):
    from vllm.lora.request import LoRARequest

    return LoRARequest(name, _ids.setdefault(name, len(_ids) + 1), path, **kw)


def _score(llm, lora=None) -> torch.Tensor:
    """vLLM's log-probs of the fixed tokens of SHORT and LONG, one request at a time."""
    from vllm import SamplingParams

    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
    out = []
    for ids in (SHORT, LONG):
        prompt = {"prompt_token_ids": ids}
        result = llm.generate(prompt, params, lora_request=lora, use_tqdm=False)[0]
        out += [step[t].logprob for t, step in zip(ids[1:], result.prompt_logprobs[1:])]
    return torch.tensor(out).double()


@pytest.fixture(scope="module")
def base(llm):
    first, second = _score(llm), _score(llm)
    noise = float((first - second).abs().max())
    REPORT[f"base_repeat_max_{'vl' if llm.rlk_vl else 'text'}"] = noise
    return first, noise


def _mean(a, b) -> float:
    return float((a - b).abs().mean())


def test_model_class(llm):
    want = "RlkHYV4FlashVLForConditionalGeneration" if llm.rlk_vl else "RlkHYV4FlashForCausalLM"
    assert set(llm.collective_rpc("rlk_model_class")) == {want}


def test_base_matches_reference(llm, base, reference):
    drift = _mean(base[0], reference[None])
    REPORT[f"base_vs_reference_mean_{'vl' if llm.rlk_vl else 'text'}"] = drift
    # Independent random log-softmax values over 4,096 tokens would differ by more than 1.
    assert drift < 0.4


def test_zero_b_changes_nothing(llm, base, adapters):
    diff = float((_score(llm, _lora("zero", adapters["zero"])) - base[0]).abs().max())
    REPORT[f"zero_b_max_{'vl' if llm.rlk_vl else 'text'}"] = diff
    assert diff <= base[1]


@pytest.mark.parametrize("group", [*GROUPS, "all"])
def test_target_alone(llm, base, adapters, reference, group):
    """The adapter changes the output, and changes it as the reference's same adapter does."""
    got = _score(llm, _lora(group, adapters[group]))
    drift = {name: _mean(got, want) for name, want in reference.items() if name != "zero"}
    row = {
        "change_mean": _mean(got, base[0]),
        "change_max": float((got - base[0]).abs().max()),
        "reference_change_mean": _mean(reference[group], reference[None]),
        "vs_reference_mean": drift[group],
        "vs_reference_max": float((got - reference[group]).abs().max()),
        "vs_reference_without_lora_mean": drift[None],
    }
    REPORT["targets"][f"{'vl' if llm.rlk_vl else 'text'}:{group}"] = row
    assert row["change_max"] > base[1]
    assert drift[group] < 0.5 * drift[None]
    assert min(drift, key=drift.get) == group  # not some other projection's effect


def test_bad_adapter_is_refused_and_the_engine_survives(llm, base, work):
    from safetensors.torch import load_file, save_file

    path = fixture.write_adapter(work / "bad", GROUPS["sparse.kv_a_proj_with_mqa"])
    tensors = load_file(path / "adapter_model.safetensors")
    key = "base_model.model.model.layers.0.self_attn.kv_a_proj_with_mqa.lora_B.weight"
    tensors[key] = tensors[key][:512].clone()  # the rope rows vLLM would leave at zero
    save_file(tensors, path / "adapter_model.safetensors")
    with pytest.raises(Exception, match="expected"):
        llm.llm_engine.add_lora(_lora("bad", str(path)))
    assert _mean(_score(llm), base[0]) <= base[1]


def _generate(llm, lora=None, salt=None, tokens=4):
    from vllm import SamplingParams

    prompt = {"prompt_token_ids": LONG, **({"cache_salt": salt} if salt else {})}
    params = SamplingParams(max_tokens=tokens, temperature=0.0, logprobs=0, ignore_eos=True)
    return llm.generate(prompt, params, lora_request=lora, use_tqdm=False)[0]


def _first(out) -> float:
    completion = out.outputs[0]
    return completion.logprobs[0][completion.token_ids[0]].logprob


def test_stale_prefix_pages_are_detected(llm, work):
    names = GROUPS["sparse.kv_a_proj_with_mqa"] + GROUPS["window.kv_a_proj_with_mqa"]
    path = str(work / "policy")
    old = prefix_cache.adapter_digest(fixture.write_adapter(path, names, seed=1))
    guard = prefix_cache.PrefixCacheGuard(lambda event: None)
    llm.reset_prefix_cache()

    lora = _lora("policy", path)
    guard.check("policy", path, old)
    assert _generate(llm, lora).num_cached_tokens == 0
    assert _generate(llm, lora).num_cached_tokens > 0  # the cache works for this model

    new = prefix_cache.adapter_digest(fixture.write_adapter(path, names, seed=2))
    llm.llm_engine.add_lora(_lora("policy", path, load_inplace=True))
    stale = _generate(llm, lora)
    fresh = _generate(llm, lora, salt=prefix_cache.adapter_salt(new))
    REPORT[f"stale_prefix_{'vl' if llm.rlk_vl else 'text'}"] = {
        "cached_tokens": stale.num_cached_tokens,
        "first_logprob_stale": _first(stale),
        "first_logprob_fresh": _first(fresh),
    }
    # vLLM reuses the old adapter's pages without a message, and the result is wrong ...
    assert stale.num_cached_tokens > 0 and fresh.num_cached_tokens == 0
    assert _first(stale) != _first(fresh)
    # ... which the guard refuses; the salt or a reset gives the right pages.
    with pytest.raises(prefix_cache.StalePrefixCacheError):
        guard.check("policy", path, new)
    guard.check("policy", path, new, prefix_cache.adapter_salt(new))
    llm.reset_prefix_cache()
    guard.invalidated("adapter update")
    guard.check("policy", path, new)
    clean = _generate(llm, lora)
    assert clean.num_cached_tokens == 0 and _first(clean) == _first(fresh)


def test_rollout_logprobs_come_from_the_sampler(llm, adapters):
    from vllm import SamplingParams

    rollout_logprobs.enable(llm)
    loras = [None, _lora("dense.up_proj", adapters["dense.up_proj"]), _lora("all", adapters["all"])]
    prompts = [{"prompt_token_ids": ids} for ids in (SHORT, LONG, SHORT[:64])]
    params = SamplingParams(max_tokens=16, temperature=1.0, seed=7, logprobs=0)
    outputs = llm.generate(prompts, params, lora_request=loras, use_tqdm=False)
    ids = [out.request_id for out in outputs]
    ledger = {}
    for part in llm.collective_rpc("rlk_logprob_ledger", args=(ids, False)):
        ledger.update(part)
    records = rollout_logprobs.collect(llm, outputs)
    assert [r.adapter_id for r in records] == [0, loras[1].lora_int_id, loras[2].lora_int_id]
    assert all(len(r.logprobs) == 4 * len(r.token_ids) > 0 for r in records)

    # The actor's scores of the same tokens: one full pass instead of prefill plus decode.
    record, lora = records[2], loras[2]
    tokens = [*SHORT[:64], *record.token_ids]
    scoring = SamplingParams(max_tokens=1, prompt_logprobs=0)
    scored = llm.generate({"prompt_token_ids": tokens}, scoring, lora_request=lora, use_tqdm=False)[
        0
    ].prompt_logprobs[64:]
    actor = [step[t].logprob for t, step in zip(record.token_ids, scored)]
    REPORT[f"rescore_max_{'vl' if llm.rlk_vl else 'text'}"] = max(
        abs(a - b) for a, b in zip(actor, record.values())
    )
    for scores in (rollout_logprobs.fp32_bytes(actor), record.logprobs):  # even if bit-equal
        echoed = rollout_logprobs.RolloutLogprobs(
            record.request_id, record.token_ids, scores, record.logprobs_mode, lora.lora_int_id, ""
        )
        with pytest.raises(rollout_logprobs.LogprobSourceError):
            rollout_logprobs.check_source(echoed, ledger)
