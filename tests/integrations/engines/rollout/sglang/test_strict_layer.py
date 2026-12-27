# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the generic strict SGLang layer (W3) and the Muse package (W4).

Pattern: [I] ae646522b ``tests/integrations/inkling2/test_sglang_strict_package.py`` (stubs
for what needs a server). Pure-Python parts run everywhere; parts that import the pinned SGLang
are skipped where it is not installed.
"""

from __future__ import annotations

import importlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.engines.rollout.sglang import env, guards, parallel, paged_kv, recorder
from rl_engine.integrations.engines.rollout.sglang.muse_glimmer.names import MuseGeometry, sglang_slice
from rl_engine.integrations.engines.rollout.sglang.weights_view import (
    SGLangWeightViews,
    tensor_digest,
    verify_against_checkpoint,
)
from rl_engine.models.muse_glimmer.serving import StrictServingError

HAVE_SGLANG = importlib.util.find_spec("sglang") is not None
needs_sglang = pytest.mark.skipif(not HAVE_SGLANG, reason="pinned sglang-miles not installed")


# ------------------------------------------------------------------------------------ env
def test_mode_fails_closed():
    with pytest.raises(env.StrictEnvError, match="refusing to guess"):
        env.selected_mode({})
    assert env.selected_mode({env.MODE: "strict"}) == "strict"
    assert env.selected_mode({env.STRICT: "0"}) == "passthrough"
    with pytest.raises(env.StrictEnvError):
        env.selected_mode({env.MODE: "native"})
    with pytest.raises(env.StrictEnvError, match="unknown"):
        env.selected_mode({env.MODE: "strict", "RL_KERNEL_MUSE_SGLANG_MDOE": "x"})
    with pytest.raises(env.StrictEnvError):
        env.flag01(env.CHECK_SLOTS, {env.CHECK_SLOTS: "yes"})
    with pytest.raises(env.StrictEnvError):
        env.backend({env.BACKEND: "torch"})
    with pytest.raises(NotImplementedError):
        env.lora_mode({env.LORA_MODE: "strict_only"})


def test_l1_switch_without_l1_support_raises(monkeypatch):
    monkeypatch.setattr(env, "_l1_module", lambda name: None)
    with pytest.raises(env.StrictEnvError, match="gen-1 L1"):
        env.l1_switches({env.GEN2: "1"})
    with pytest.raises(env.StrictEnvError, match="GEN2_OPS"):
        env.l1_switches({env.GEN2_OPS: "seg8"})
    assert env.l1_switches({}) == {}


def test_contract_id_from_l1(monkeypatch):
    ids = ("muse_glimmer.l1[cuda]", "muse_glimmer.head.selected_logprob[cuda]")
    calls = []

    def evidence(**kw):
        calls.append(kw)
        return {"kernel_ids": ids + ("muse_glimmer.lora.muse-lora-v1",)}

    model = SimpleNamespace(kernel_ids=ids, lora=None, forward_evidence=evidence)
    monkeypatch.setattr(env, "l1_switches", lambda e=None: {})
    monkeypatch.delenv(env.GEN2, raising=False)
    assert env.contract_id(model) == "muse_glimmer.head.selected_logprob[cuda]+muse_glimmer.l1[cuda]"
    assert not calls
    cid = env.contract_id(model, lora=True)  # Track T's strict_contract formula
    assert cid == "+".join(sorted(ids + ("muse_glimmer.lora.muse-lora-v1",))) and calls[0]["lora"] == [True]
    monkeypatch.setenv(env.GEN2, "1")
    from rl_engine.integrations.common.muse_strict import Gen2ContractError

    with pytest.raises(Gen2ContractError, match="no gen-2 kernel"):
        env.contract_id(model)
    # a gen-2 SUBSET (one op) is refused too: a gated run runs every gen-2 and overlay op (item 28)
    sub = ids + ("muse_glimmer.gen2.seg8[k@abcdef012]",)
    model2 = SimpleNamespace(kernel_ids=sub, lora=None, forward_evidence=evidence)
    monkeypatch.setenv("RL_KERNEL_MUSE_OVERLAY", "1")
    with pytest.raises(Gen2ContractError, match="qkvg"):
        env.contract_id(model2)


def test_forwarded_env():
    e = {"RL_KERNEL_MUSE_X": "1", "SGLANG_EXTERNAL_MODEL_PACKAGE": env.PACKAGE, "HOME": "/h",
         "CUBLAS_WORKSPACE_CONFIG": ":16:8", "RL_KERNEL_STRICT_CANONICAL_TP": "1"}
    assert set(env.forwarded_env(e)) == set(e) - {"HOME"}


# ------------------------------------------------------------------------------------ TP
def test_tp_gt1_raises_item23():
    assert parallel.tp_context(1, 0).world == 1
    with pytest.raises(RuntimeError, match=r"TP>1 not yet qualified \(milestone TP-F\)"):
        parallel.tp_context(2, 0)


# ------------------------------------------------------------------------------------ guards
def _args(**kw):
    base = dict(
        tp_size=1, pp_size=1, dp_size=1, attn_cp_size=1, disable_radix_cache=True,
        disable_hybrid_swa_memory=True, language_model_only=True, disable_prefill_cuda_graph=True,
        disable_decode_cuda_graph=True, dtype="bfloat16", chunked_prefill_size=512, quantization=None,
        enable_torch_compile=False, enable_deterministic_inference=False, rl_on_policy_target=None,
        enable_hierarchical_cache=False, enable_return_hidden_states=False,
        enable_custom_logit_processor=False, enable_lora=None, max_device_loras=None, page_size=16,
        kv_cache_dtype="bfloat16", speculative_algorithm=None, enable_mixed_chunk=False, context_length=40960,
        enable_watermark=False, enable_dynamic_chunking=False, enable_two_batch_overlap=False, enable_mis=False,
        attn_dp_size=1, dcp_size=1, enable_memory_saver=False, sampling_backend=None,
        disable_flashinfer_autotune=True,
    )
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("sm100", [False, True])
def test_flashinfer_autotune_is_refused_on_sm100_builds_only(monkeypatch, sm100):
    monkeypatch.setattr(guards, "sm100_build", lambda: sm100)
    guards.check_server_args(_args(), variant="1.0")
    args = _args(disable_flashinfer_autotune=False)
    if sm100:
        with pytest.raises(StrictServingError, match="--disable-flashinfer-autotune is required"):
            guards.check_server_args(args, variant="1.0")
    else:
        guards.check_server_args(args, variant="1.0")


def test_server_args_guard():
    guards.check_server_args(_args(), variant="1.0")
    for bad in (
        dict(tp_size=2), dict(page_size=1), dict(disable_radix_cache=False), dict(chunked_prefill_size=8000),
        dict(chunked_prefill_size=None), dict(kv_cache_dtype="fp8_e4m3"), dict(disable_decode_cuda_graph=False),
        dict(enable_mixed_chunk=True), dict(context_length=262144), dict(quantization="fp8"),
        dict(rl_on_policy_target="qwen3_dense_true_on_policy_v1"), dict(speculative_algorithm="EAGLE"),
        dict(enable_lora=True, max_device_loras=2), dict(language_model_only=False),
        dict(enable_watermark=True), dict(enable_dynamic_chunking=True), dict(enable_two_batch_overlap=True),
        dict(enable_mis=True), dict(attn_dp_size=2), dict(dcp_size=2), dict(enable_memory_saver=True),
        dict(sampling_backend="my_custom"),
    ):
        with pytest.raises(StrictServingError):
            guards.check_server_args(_args(**bad), variant="1.0")
    with pytest.raises(StrictServingError, match="API drift"):
        args = _args()
        del args.disable_hybrid_swa_memory
        guards.check_server_args(args, variant="1.0")


@needs_sglang
def test_request_guard():
    def req(**kw):
        p = dict(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, max_new_tokens=16, frequency_penalty=0.0,
                 presence_penalty=0.0, repetition_penalty=1.0, logit_bias=None, json_schema=None,
                 regex=None, ebnf=None, structural_tag=None, custom_params=None, watermark=None)
        r = dict(rid="r", return_hidden_states=False, origin_input_ids=[1, 2], return_logprob=True,
                 return_sampling_mask=False, lora_id=None)
        lp = dict(top_logprobs_num=0, token_ids_logprob=None, token_ids_logprob_rows=None)
        for k, v in kw.items():
            (p if k in p else lp if k in lp else r)[k] = v
        return SimpleNamespace(sampling_params=SimpleNamespace(**p), logprob=SimpleNamespace(**lp), **r)

    guards.check_request(req())
    for bad in (dict(temperature=0.7), dict(top_k=1), dict(top_p=0.9), dict(min_p=0.1),
                dict(repetition_penalty=1.1), dict(logit_bias={1: 2.0}), dict(regex="a"),
                dict(top_logprobs_num=5), dict(return_hidden_states=True), dict(token_ids_logprob=[3]),
                dict(return_sampling_mask=True)):
        with pytest.raises(StrictServingError):
            guards.check_request(req(**bad))
    # on a LoRA server a request without the adapter is refused (only the admitted health check runs base)
    guards.SERVER["lora"] = True
    try:
        with pytest.raises(StrictServingError, match="no adapter"):
            guards.check_request(req())
        guards.check_request(req(lora_id="a"))
    finally:
        guards.SERVER["lora"] = False
    # a tokenizer-minted liveness probe (greedy, 1 token on [0], no logprobs) is admitted ...
    probe = dict(rid="HEALTH_CHECK_abc", temperature=1.0, top_k=1, origin_input_ids=[0], max_new_tokens=1,
                 return_logprob=False)
    n = guards.HEALTH_CHECKS["admitted"]
    guards.check_request(req(**probe))
    assert guards.HEALTH_CHECKS["admitted"] == n + 1
    # ... but nothing that only borrows its rid prefix
    for bad in (dict(origin_input_ids=[5, 6]), dict(max_new_tokens=64), dict(return_logprob=True)):
        with pytest.raises(StrictServingError):
            guards.check_request(req(**(probe | bad)))


def test_forward_guard_adapters():
    fb = SimpleNamespace(forward_mode=SimpleNamespace(name="EXTEND"), lora_ids=None, out_cache_loc_is_physical=True)
    assert guards.check_forward(fb, lora_enabled=False, installed_id=None) is None
    with pytest.raises(NotImplementedError):
        guards.check_forward(SimpleNamespace(forward_mode=SimpleNamespace(name="MIXED")), lora_enabled=False,
                             installed_id=None)
    with pytest.raises(RuntimeError, match="physical"):
        guards.check_forward(SimpleNamespace(forward_mode=SimpleNamespace(name="EXTEND"), lora_ids=None,
                                             out_cache_loc_is_physical=False), lora_enabled=False, installed_id=None)
    fb.lora_ids = ["a", "b"]
    with pytest.raises(RuntimeError, match="mixed adapter ids"):
        guards.check_forward(fb, lora_enabled=True, installed_id="a")
    with pytest.raises(RuntimeError, match="without LoRA"):
        guards.check_forward(fb, lora_enabled=False, installed_id=None)
    fb.lora_ids = ["a", "a"]
    with pytest.raises(RuntimeError, match="no adapter installed"):
        guards.check_forward(fb, lora_enabled=True, installed_id=None)
    with pytest.raises(RuntimeError, match="not the installed"):
        guards.check_forward(fb, lora_enabled=True, installed_id="b")
    assert guards.check_forward(fb, lora_enabled=True, installed_id="a") == "a"
    fb.lora_ids = [None, None]  # base batch (e.g. /health_generate) on a LoRA server
    assert guards.check_forward(fb, lora_enabled=True, installed_id="a") is None


# ------------------------------------------------------------------------------------ names / views
GEO = dict(q_heads=32, kv_heads=2, head_dim=128, intermediate=19968, vocab=202048)


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_qkv_gate_up_row_views(tp):
    g = MuseGeometry(**GEO, tp=tp)
    q = sglang_slice("model.language_model.layers.3.self_attn.q_proj.weight", g)
    k = sglang_slice("model.language_model.layers.3.self_attn.k_proj.weight", g)
    v = sglang_slice("model.language_model.layers.3.self_attn.v_proj.weight", g)
    assert q.param == k.param == v.param == "model.layers.3.self_attn.qkv_proj.weight"
    assert (q.start, q.rows) == (0, 32 // tp * 128)
    kv = max(1, 2 // tp) * 128
    assert (k.start, k.rows, v.start, v.rows) == (q.rows, kv, q.rows + kv, kv)
    gate = sglang_slice("model.language_model.layers.0.mlp.gate_proj.weight", g)
    up = sglang_slice("model.language_model.layers.0.mlp.up_proj.weight", g)
    assert (gate.start, gate.rows, up.start, up.rows) == (0, 19968 // tp, 19968 // tp, 19968 // tp)
    assert sglang_slice("model.language_model.layers.0.self_attn.gate_proj.weight", g).param.endswith(
        "self_attn.output_gate_proj.weight")
    assert sglang_slice("model.language_model.layers.0.pre_feedforward_layernorm.weight", g).param.endswith(
        ".post_attention_layernorm.weight")
    assert sglang_slice("model.language_model.layers.0.post_attention_layernorm.weight", g).param.endswith(
        ".post_attn_norm.weight")
    head = sglang_slice("lm_head.weight", g)
    assert head.rows == (202048 if tp == 1 else None)
    with pytest.raises(KeyError):
        sglang_slice("model.vision_tower.x.weight", g)


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = torch.nn.Linear(4, 6, bias=False).to(torch.bfloat16)
        lora = torch.nn.Module()
        lora.base_layer = torch.nn.Linear(4, 2, bias=False).to(torch.bfloat16)
        self.o = lora


def test_weight_views_zero_copy_and_digest():
    m = _Toy()
    table = {"q": SimpleNamespace(param="qkv.weight", start=0, rows=4),
             "k": SimpleNamespace(param="qkv.weight", start=4, rows=2),
             "o": SimpleNamespace(param="o.weight", start=0, rows=None)}
    views = SGLangWeightViews(m, table.__getitem__)
    q, k, o = views.get("q"), views.get("k"), views.get("o")
    assert q.data_ptr() == m.qkv.weight.data_ptr()
    assert k.data_ptr() == m.qkv.weight.data[4:].data_ptr()
    assert o.data_ptr() == m.o.base_layer.weight.data_ptr()  # .base_layer look-through
    d0 = dict(views.compute_digests())
    base0 = views.base_sha256()
    with torch.no_grad():
        m.qkv.weight.view(torch.int16)[5, 0] ^= 1  # one LSB of k
    d1 = views.compute_digests()
    assert d1["k"] != d0["k"] and d1["q"] == d0["q"] and views.base_sha256() != base0
    assert views.current()
    m.qkv.weight.data = m.qkv.weight.data.clone()
    assert not views.current()
    ref = {"q": q.clone(), "k": k.clone(), "o": o.clone()}
    rep = verify_against_checkpoint(views, ref.__getitem__, ["q", "k", "o"], lm_head_param=None)
    assert rep["checked"] == 3 and not rep["mismatched"]


@pytest.mark.parametrize("change", ["wrap", "add", "replace", "remove", "storage", "none"])
def test_weight_views_notice_every_registration_change(change):
    m = _Toy()
    m.act = torch.nn.Identity()
    views = SGLangWeightViews(m, None)
    names = [n for n, _ in m.named_parameters()]
    if change == "wrap":  # SGLang's LoRA manager: the same parameter under another name
        wrapper = torch.nn.Module()
        wrapper.base_layer, m.qkv = m.qkv, wrapper
    elif change == "add":
        m.act.extra = torch.nn.Parameter(torch.zeros(1))
    elif change == "replace":
        m.qkv.weight = torch.nn.Parameter(m.qkv.weight.data)
    elif change == "remove":
        del m.o.base_layer.weight
    elif change == "storage":
        m.qkv.weight.data = m.qkv.weight.data.clone()
    if change not in ("replace", "storage", "none"):
        assert [n for n, _ in m.named_parameters()] != names
    assert views.current() is (change == "none")


def test_verify_lm_head_padding_nonzero():
    m = torch.nn.Module()
    m.lm_head = torch.nn.Linear(4, 8, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        m.lm_head.weight[6:] = 0
    views = SGLangWeightViews(m, lambda n: SimpleNamespace(param="lm_head.weight", start=0, rows=6))
    ref = m.lm_head.weight.data[:6].clone()
    rep = verify_against_checkpoint(views, lambda n: ref, ["lm_head"], vocab=6)
    assert rep["padding"] == {"rows": 2, "nonzero": 0} and not rep["mismatched"]
    with torch.no_grad():
        m.lm_head.weight[7, 1] = 1
    assert verify_against_checkpoint(views, lambda n: ref, ["lm_head"], vocab=6)["mismatched"]


def test_tensor_digest_position_sensitive():
    a = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    assert tensor_digest(a) != tensor_digest(a.flip(0))
    assert tensor_digest(a) == tensor_digest(a.clone())


# ------------------------------------------------------------------------------------ paged KV
class _Pool:
    page_size = 16

    def __init__(self, layers, slots, heads):
        self.k = [torch.zeros(slots, heads, 128, dtype=torch.bfloat16) for _ in range(layers)]
        self.v = [torch.zeros(slots, heads, 128, dtype=torch.bfloat16) for _ in range(layers)]

    def get_key_buffer(self, i):
        return self.k[i]

    def get_value_buffer(self, i):
        return self.v[i]


def _batch(prefix, q, pages_of):
    """req_to_token with shuffled pages per request (page-aligned slots, like SGLang page 16)."""
    max_len = 8192
    r2t = torch.zeros(len(prefix), max_len, dtype=torch.int32)
    for b, pages in enumerate(pages_of):
        for p in range(max_len):
            r2t[b, p] = pages[p // 16] * 16 + p % 16 if p // 16 < len(pages) else 0
    out = torch.cat([r2t[b, prefix[b]: prefix[b] + q[b]].long() for b in range(len(prefix))])
    fb = SimpleNamespace(
        forward_mode=SimpleNamespace(name="EXTEND"), batch_size=len(prefix), extend_seq_lens_cpu=q,
        extend_prefix_lens_cpu=prefix, req_pool_indices=torch.arange(len(prefix)), out_cache_loc=out,
        seq_lens_cpu=torch.tensor([p + n for p, n in zip(prefix, q)]),
    )
    return fb, r2t


def test_paged_kv_tables_origin_and_slots():
    prefix, q = [0, 3000, 2047], [700, 17, 1]
    rng = torch.Generator().manual_seed(0)
    perm = torch.randperm(2000, generator=rng).tolist()
    pages_of = [perm[i * 400:(i + 1) * 400] for i in range(3)]
    fb, r2t = _batch(prefix, q, pages_of)
    pool = _Pool(4, 2000 * 16, 2)
    types = ("sliding_attention",) * 3 + ("full_attention",)
    kv = paged_kv.SGLangPagedKV(fb, layer_types=types, layer_ids=range(4), kv_heads_local=2,
                                check_slots=True, pool=pool, req_to_token=r2t)
    assert kv.layout.q_lens == (700, 17, 1) and kv.layout.starts == (0, 3000, 2047)
    origin = kv.step_kv.kv_origin["sliding_attention"].tolist()
    assert origin == [0, 512, 0]  # floor(max(start - 2047, 0) / 512) * 512
    t = kv.step_kv.tables["sliding_attention"]
    assert t[1, 0].item() == pages_of[1][512 // 16]
    assert kv.step_kv.tables["full_attention"][1, 0].item() == pages_of[1][0]
    assert kv.step_kv.k_caches[0].shape == (2000, 16, 2, 128)
    assert kv.step_kv.k_caches[0].data_ptr() == pool.k[0].data_ptr()
    fb.out_cache_loc = fb.out_cache_loc.clone()
    fb.out_cache_loc[3] += 1
    with pytest.raises(RuntimeError, match="out_cache_loc disagrees"):
        paged_kv.SGLangPagedKV(fb, layer_types=types, layer_ids=range(4), kv_heads_local=2,
                               check_slots=True, pool=pool, req_to_token=r2t)


def test_deferred_checks_flag_every_error():
    ok = torch.tensor([[3, 1], [0, 0]], dtype=torch.int32), torch.tensor([[2], [3]], dtype=torch.int32)
    bits = torch.tensor([paged_kv.FLAG_SLOT_RANGE, paged_kv.FLAG_SLOT_DUPLICATE,
                         paged_kv.FLAG_PAGE_SLIDING, paged_kv.FLAG_PAGE_FULL], dtype=torch.int32)

    def flag(slots, tables=ok):
        out = paged_kv.SGLangPagedKV._flag_errors(torch.tensor(slots), tables, 4, bits)
        assert out.dtype == torch.int32 and out.shape == (1,)
        return int(out)

    assert flag([63, 0, 17]) == flag([5]) == 0
    assert flag([64, 0]) == flag([3, -1]) == paged_kv.FLAG_SLOT_RANGE
    assert flag([9, 2, 9]) == paged_kv.FLAG_SLOT_DUPLICATE
    for value in (-1, 4):
        assert flag([1], (ok[0], torch.full_like(ok[1], value))) == paged_kv.FLAG_PAGE_FULL
        assert flag([1, 1], (torch.full_like(ok[0], value), ok[1])) == 2 | paged_kv.FLAG_PAGE_SLIDING


def test_paged_kv_refuses_page_size():
    fb, r2t = _batch([0], [5], [[1]])
    pool = _Pool(1, 64, 2)
    pool.page_size = 1
    with pytest.raises(RuntimeError, match="page size"):
        paged_kv.SGLangPagedKV(fb, layer_types=("sliding_attention",), layer_ids=[0], kv_heads_local=2,
                               pool=pool, req_to_token=r2t)


# ------------------------------------------------------------------------------------ recorder
def test_strict_head_reads_the_step_projection():
    from rl_engine.integrations.engines.rollout.sglang.logprob import StrictHead

    def refuse(*_):
        raise AssertionError("second LM-head GEMM")

    hidden, ids = torch.zeros(3, 8), torch.arange(3)
    two_pass = StrictHead(refuse, lambda h, i: ("selected", h.shape[0]), 16)
    assert two_pass.sample is None and two_pass.output_logprob(hidden, None, ids) == ("selected", 3)
    one_pass = StrictHead(refuse, refuse, 16, sample=refuse, sampled_logprob=lambda s, i: (s, i))
    kept = SimpleNamespace(z=torch.zeros(3, 16))
    assert one_pass.output_logprob(hidden, kept, ids) == (kept, ids)
    # a step without its projection, or with another step's rows, never falls back to a GEMM
    for bad in (None, SimpleNamespace(z=torch.zeros(4, 16))):
        with pytest.raises(RuntimeError, match="no one-pass projection"):
            one_pass.output_logprob(hidden, bad, ids)
    with pytest.raises(ValueError, match="both"):
        StrictHead(refuse, refuse, 16, sample=refuse)


def test_replayed_logprob_carries_the_step_flags(monkeypatch):
    from rl_engine.integrations.engines.rollout.sglang import graphs
    from rl_engine.integrations.engines.rollout.sglang.logprob import StrictHead

    def sampled(sample, ids, *, flag, flag_bit):
        bad = (ids < 0) | (ids >= 16)
        return sample.z[:, 0], flag.expand(ids.shape[0]) | (bad.int() * flag_bit)

    head = StrictHead(None, None, 16, sample=lambda h: None, sampled_logprob=sampled)
    hidden, sample = torch.zeros(3, 4), SimpleNamespace(z=torch.arange(3.0)[:, None])
    flag = torch.zeros(1, dtype=torch.int32)
    graph = SimpleNamespace(flag=flag, describe=lambda code: f"graph {code & ~graphs.FLAG_TARGET}")
    monkeypatch.setitem(graphs.STATE, "model", SimpleNamespace(rlk_graph=graph))
    monkeypatch.setitem(graphs.STATE, "step_flag", None)
    for name in ("flag_snapshots", "flag_checks"):
        monkeypatch.setitem(graphs.STATE, name, 0)

    def step(ids):
        graphs.require_flags_read()
        graphs.STATE["step_flag"] = flag
        with pytest.raises(RuntimeError, match="never read"):
            graphs.require_flags_read()
        out = SimpleNamespace()
        with graphs.replay_flags(out) as s:
            lp, s.flags = head.replayed_logprob(hidden, sample, torch.tensor(ids), s.flag, graphs.FLAG_TARGET)
        assert lp.tolist() == [0.0, 1.0, 2.0] and not graphs.flags_pending()
        return out

    graphs.check_flags(step([0, 15, 3]))
    out = step([0, 16, 3])
    flag.fill_(4)  # the next replay's bits: not this step's
    with pytest.raises(RuntimeError, match="0x20.*sampled id outside the vocabulary"):
        graphs.check_flags(out)
    with pytest.raises(RuntimeError, match="0x4: graph 4"):
        graphs.check_flags(step([0, 1, 2]))
    assert graphs.STATE["flag_snapshots"] == graphs.STATE["flag_checks"] == 3
    with pytest.raises(RuntimeError, match="no device flags pending"):
        with graphs.replay_flags(SimpleNamespace()):
            pass
    graphs.STATE["step_flag"] = flag
    with pytest.raises(RuntimeError, match="were dropped"):
        with graphs.replay_flags(SimpleNamespace()):
            pass
    monkeypatch.setitem(graphs.STATE, "flag_snapshots", 6)
    with pytest.raises(RuntimeError, match="3 steps' device flags were never read"):
        graphs.require_flags_read()
    for missing in (None, SimpleNamespace(z=torch.zeros(2, 1))):
        with pytest.raises(RuntimeError, match="no one-pass projection"):
            head.replayed_logprob(hidden, missing, torch.zeros(3), flag, 32)


def test_sample_buffers_only_inside_the_capture_window(monkeypatch):
    from rl_engine.integrations.engines.rollout.sglang import graphs

    model = SimpleNamespace(rlk_graph=SimpleNamespace(sample_buffers="buffers"))
    monkeypatch.setitem(graphs.STATE, "model", model)
    monkeypatch.setitem(graphs.STATE, "capturing", False)
    assert graphs.sample_buffers() is None
    monkeypatch.setitem(graphs.STATE, "capturing", True)
    assert graphs.sample_buffers() == "buffers"


def test_recorder_lines(tmp_path, monkeypatch):
    monkeypatch.setenv(env.READBACK_DIR, str(tmp_path))
    recorder.write_line({"kind": "lora_install", "x": 1})
    (f,) = list(tmp_path.glob("sglang-gpu*-*.jsonl"))
    assert json.loads(f.read_text())["x"] == 1


# ------------------------------------------------------------------------------------ package (real pinned SGLang)
@needs_sglang
def test_api_check_pinned_and_drift(monkeypatch):
    from rl_engine.integrations.engines.rollout.sglang import api_check

    assert api_check.problems() == []
    monkeypatch.setitem(api_check.PINNED_SHA256, "layers/sampler.py", "0" * 64)
    api_check._RESULT.clear()
    monkeypatch.delenv(env.ALLOW_UNPINNED, raising=False)
    with pytest.raises(api_check.SGLangApiDrift, match="layers/sampler.py"):
        api_check.verify()
    monkeypatch.setenv(env.ALLOW_UNPINNED, "1")
    assert api_check.verify() == "unpinned"
    api_check._RESULT.clear()


@needs_sglang
def test_package_import_fails_closed(monkeypatch):
    for name in [m for m in sys.modules if m.startswith("rl_engine.integrations.engines.rollout.sglang.models")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delenv(env.MODE, raising=False)
    monkeypatch.delenv(env.STRICT, raising=False)
    with pytest.raises(env.StrictEnvError):
        importlib.import_module(env.PACKAGE)
    for name in [m for m in sys.modules if m.startswith(env.PACKAGE)]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setenv(env.MODE, "strict")
    import rl_engine.integrations.engines.rollout.sglang.models.muse_glimmer as ours

    # a broken submodule must raise at package import (not be skipped by SGLang's registry)
    for name in [m for m in sys.modules if m.startswith(env.PACKAGE)]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, env.PACKAGE + ".muse_glimmer", None)
    with pytest.raises(ImportError):
        importlib.import_module(env.PACKAGE)
    from sglang.srt.models import muse_glimmer as native

    assert [c.__name__ for c in ours.EntryClass] == [c.__name__ for c in native.EntryClass]
    assert all(issubclass(o, n) for o, n in zip(ours.EntryClass, native.EntryClass))


# ------------------------------------------------------------------------------------ LoRA targets
def test_miles_glob_targets_resolve_to_l1_hosts():
    from rl_engine.integrations.engines.rollout.sglang import lora_intercept
    from rl_engine.models.muse_glimmer.lora import LORA_TARGETS, MuseLoraConfig

    globs = ["*.self_attn.q_proj", "*.self_attn.k_proj", "*.self_attn.v_proj", "*.self_attn.o_proj",
             "*.mlp.gate_proj", "*.mlp.up_proj", "*.mlp.down_proj"]
    peft = {"peft_type": "LORA", "r": 32, "lora_alpha": 64, "target_modules": globs, "lora_dropout": 0.0,
            "bias": "none", "task_type": "CAUSAL_LM"}
    assert MuseLoraConfig.from_peft_config(lora_intercept.l1_peft(peft)).targets == LORA_TARGETS
    plain = dict(peft, target_modules=list(LORA_TARGETS))
    assert lora_intercept.l1_peft(plain) is plain
    # Miles' bare-leaf glob also hits the attention output gate: L1 must refuse it
    with pytest.raises(Exception, match="never a LoRA target"):
        MuseLoraConfig.from_peft_config(lora_intercept.l1_peft(dict(peft, target_modules=["*.gate_proj"])))
    with pytest.raises(RuntimeError, match="matches no Muse"):
        lora_intercept.l1_peft(dict(peft, target_modules=["*.mlp.experts"]))
