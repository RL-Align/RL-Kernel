# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the SGLang strict package glue (SGLang itself is stubbed)."""

import importlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import weights as W


def test_checkpoint_names_follow_sglang_loader():
    assert W.sglang_param_name("model.llm.embed.weight") == ("llm.embed_tokens.weight", None)
    assert W.sglang_param_name("model.llm.unembed.weight") == ("llm.lm_head.weight", None)
    assert W.sglang_param_name("model.llm.layers.7.attn.wr_du.weight") == (
        "llm.layers.7.attn.qkvr.weight",
        3,
    )
    assert W.sglang_param_name("model.llm.layers.7.attn.wo_ud.weight") == (
        "llm.layers.7.attn.wo_ud.weight",
        None,
    )
    assert W.sglang_param_name("model.llm.layers.7.mlp.w13_weight") == (
        "llm.layers.7.mlp.experts.w13_weight",
        None,
    )


class _Attn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.split_sizes = [4, 2, 2, 3, 4, 1, 0]
        self.qkvr = torch.nn.Module()
        self.qkvr.weight = torch.nn.Parameter(torch.arange(16 * 5.0).view(16, 5))


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.llm = torch.nn.Module()
        self.llm.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.llm.layers[0].attn = _Attn()


def test_qkvr_shards_are_row_views():
    model = _Model()
    views = W.SGLangWeightViews(model)
    fused = model.llm.layers[0].attn.qkvr.weight.data
    for i, (name, start, size) in enumerate(
        [
            ("wq_du", 0, 4),
            ("wk_dv", 4, 2),
            ("wv_dv", 6, 2),
            ("wr_du", 8, 3),
            ("gate_attn", 11, 4),
            ("attn_sink_proj", 15, 1),
        ]
    ):
        got = views.get(f"model.llm.layers.0.attn.{name}.weight")
        assert torch.equal(got, fused[start : start + size]), i
        assert got.data_ptr() == fused[start].data_ptr() and got.is_contiguous()
    fused.add_(1)  # an in-place update is seen through the view
    assert torch.equal(views.get("model.llm.layers.0.attn.wk_dv.weight"), fused[4:6])
    assert views.current()
    view = views.get("model.llm.layers.0.attn.wr_du.weight")
    before = view._version
    model.llm.layers[0].attn.qkvr.weight.data.copy_(fused)  # how SGLang's loaders write
    assert view._version == before  # the view cannot see it ...
    views.mark_updated()
    assert view._version > before  # ... until the binding bumps it
    with pytest.raises(KeyError):
        views.get("model.llm.layers.0.attn.missing.weight")
    model.llm.layers[0].attn.qkvr.weight.data = fused.clone()  # new storage: views are stale
    assert not views.current()


_CURRENT: dict = {}


def _stub_sglang(monkeypatch, backend):
    ctx = ModuleType("sglang.srt.model_executor.forward_context")
    ctx.get_attn_backend = lambda: backend
    ctx.get_token_to_kv_pool = lambda: _CURRENT["batch"].token_to_kv_pool
    ctx.get_req_to_token_pool = lambda: _CURRENT["batch"].req_to_token_pool
    for name in ("sglang", "sglang.srt", "sglang.srt.model_executor"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, ctx.__name__, ctx)


class _Mode:
    def __init__(self, decode):
        self.decode = decode
        self.name = "DECODE" if decode else "EXTEND"

    def is_decode(self):
        return self.decode

    def is_extend(self):
        return not self.decode

    def is_target_verify(self):
        return False

    def is_draft_extend(self):
        return False


class _Pool:
    page_size = 4

    def __init__(self):
        self.k = {v: torch.zeros(64, 2, 3) for v in range(3)}
        self.v = {v: torch.zeros(64, 2, 3) for v in range(3)}

    def get_key_buffer(self, layer):
        return self.k[layer]

    def get_value_buffer(self, layer):
        return self.v[layer]

    def translate_loc_from_full_to_swa(self, locs):
        return locs + 32


class _Backend:
    def __init__(self, conv):
        self.conv = conv

    def conv_state_metadata(self, layer, forward_batch):
        return SimpleNamespace(cache_indices=torch.tensor([5, 2]))

    def sconv_state(self, *, layer_id, stream):
        return self.conv[(layer_id, stream)]


def _config():
    return SimpleNamespace(local_layer_ids=[0], num_hidden_layers=2, loop_core_layers=range(1, 2))


def _batch(decode, pool):
    req_to_token = torch.zeros(4, 16, dtype=torch.int64)
    req_to_token[1] = torch.arange(16) + 16
    req_to_token[3] = torch.arange(16)
    fb = SimpleNamespace(
        forward_mode=_Mode(decode),
        batch_size=2,
        req_pool_indices=torch.tensor([1, 3]),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        token_to_kv_pool=pool,
    )
    if decode:
        fb.seq_lens_cpu = torch.tensor([6, 3])
    else:
        fb.extend_seq_lens_cpu = [3, 2]
        fb.extend_prefix_lens_cpu = [0, 4]
    _CURRENT["batch"] = fb
    return fb


def test_cache_segments_tables_and_conv(monkeypatch):
    conv = {(v, s): torch.full((8, 3, 6), 9.0) for v in range(3) for s in range(6)}
    _stub_sglang(monkeypatch, _Backend(conv))
    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import cache as C

    pool = _Pool()
    ext = C.SGLangStrictCache(_batch(False, pool), _config())
    assert ext.segments == [(0, 3, 0), (3, 5, 4)] and ext.num_rows == 5
    assert ext.physical_layer(2) == 1 and ext.is_local(0) and not ext.is_local(2)
    assert ext.kv_buffers(2)[0] is pool.k[2]
    # req 1 -> slots 16.. (pages 4..), req 3 -> slots 0.. (pages 0, 1); SWA stub: slot + 32
    full, ps = ext.block_table(2)
    assert ps == 4 and full.tolist() == [[4, 4], [0, 1]]
    assert ext.block_table(0)[0].tolist() == [[12, 12], [8, 9]]
    assert ext.conv_buffer(2, "k") is conv[(2, 0)] and ext.conv_buffer(0, "k") is conv[(0, 2)]
    state = ext.conv_state(0, "attn")  # rows of slots 5 and 2
    assert state.shape == (2, 3, 6)
    assert bool((state[0] == 0).all()) and bool((state[1] == 9).all())  # request 0 is new
    assert ext.conv_state_ref(0, "attn") is None  # CPU pool: the gather/scatter pair serves
    ext.set_conv_state(2, "k", torch.ones(2, 3, 6))
    assert bool((conv[(2, 0)][5] == 1).all()) and bool((conv[(2, 0)][2] == 1).all())
    assert bool((conv[(2, 0)][0] == 9).all())

    monkeypatch.setenv(C.CHECK_SLOTS, "1")
    assert C.SGLangStrictCache(_batch(False, pool), _config()).block_table(0)[0].tolist() == [
        [12, 12],
        [8, 9],
    ]
    shuffled = _batch(False, pool)
    shuffled.req_to_token_pool.req_to_token[3, 5] = 63  # a written slot outside its page
    with pytest.raises(RuntimeError, match="page-aligned"):
        C.SGLangStrictCache(shuffled, _config()).block_table(2)

    dec = C.SGLangStrictCache(_batch(True, pool), _config())
    assert dec.segments == [(0, 1, 5), (1, 2, 2)] and dec.is_decode


def test_graph_safe_decode_cache(monkeypatch):
    conv = {(v, s): torch.full((8, 3, 6), 9.0) for v in range(3) for s in range(6)}
    _stub_sglang(monkeypatch, _Backend(conv))
    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import cache as C

    pool = _Pool()
    fb = _batch(True, pool)
    fb.seq_lens_cpu = None  # never read in the graph-safe form
    dec = C.SGLangStrictCache(fb, _config(), decode_positions=torch.tensor([5, 2]))
    assert dec.num_rows == 2 and dec.is_decode and dec.width == 4  # req_to_token width 16 / 4
    full = dec.block_table(2)[0]
    # seq 6 -> pages 4, 5 then the current page; seq 3 -> page 0 then the current page
    assert full.tolist() == [[4, 5, 5, 5], [0, 0, 0, 0]]
    assert dec.block_table(0)[0].tolist() == [[12, 13, 13, 13], [8, 8, 8, 8]]
    assert bool((dec.conv_state(0, "attn") == 9).all())  # decode rows keep their state
    with pytest.raises(RuntimeError, match="DECODE only"):
        C.SGLangStrictCache(_batch(False, pool), _config(), decode_positions=torch.tensor([0]))


def test_recorder_routes_readback_and_evidence(monkeypatch, tmp_path):
    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import env, recorder

    seg = SimpleNamespace(row_start=0, row_end=2, prefix_len=3, seq_len=5)
    cache = SimpleNamespace(num_rows=2, is_decode=False, requests=[seg])
    fb = SimpleNamespace(rids=["r0"], req_pool_indices=torch.tensor([4]))
    records = [{"fallback": None, "kernel": "attention=a;moe=m;gemm=g"}] * 48
    good = SimpleNamespace(
        evidence={
            "fallback_free": True,
            "logical_visits": 48,
            "complete": True,
            "records": records,
        },
        routes=torch.zeros(2, 48, 8, dtype=torch.int32),
    )
    monkeypatch.setenv(env.ROUTES_DIR, str(tmp_path / "routes"))
    monkeypatch.setenv(env.READBACK_DIR, str(tmp_path / "readback"))
    recorder.record_forward(fb, cache, good)
    saved = torch.load(next((tmp_path / "routes").iterdir()))
    assert saved["requests"][0]["key"] == "r0" and saved["requests"][0]["positions"] == (3, 5)
    assert saved["requests"][0]["routes"].shape == (2, 48, 8)
    (line,) = next((tmp_path / "readback").iterdir()).read_text().splitlines()
    row = json.loads(line)
    assert row["side"] == "sglang" and row["logical_visits"] == 48 and row["fallback_free"]
    assert row["fallbacks"] == [] and row["arith"] == "v2" and row["backends"]["gemm"] == "tc"
    assert set(row["ptxas"]) == {"TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH"}
    assert row["kernels"] == ["attention=a;moe=m;gemm=g"]
    monkeypatch.setenv(env.MOE_BACKEND, "reference")  # diagnostic override: not a gate run
    recorder.record_forward(fb, cache, good)
    row = json.loads(next((tmp_path / "readback").iterdir()).read_text().splitlines()[-1])
    assert not row["fallback_free"] and row["fallbacks"] == ["override:moe=reference"]
    bad = SimpleNamespace(
        evidence={"fallback_free": False, "logical_visits": 47, "records": []}, routes=good.routes
    )
    with pytest.raises(RuntimeError, match="evidence"):
        recorder.record_forward(fb, cache, bad)


def test_mode_follows_the_shared_switch():
    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import env

    assert env.selected_mode({}) == "passthrough"
    assert env.selected_mode({env.STRICT: "1"}) == "strict"
    assert env.selected_mode({env.STRICT: "1", env.SGLANG_MODE: "passthrough"}) == "passthrough"
    assert env.backend_names({}) == {
        "arith": "v2",
        "gemm": "tc",
        "attention": "triton",
        "moe": "triton",
        "logprob": "unembed",
        "overrides": [],
    }
    assert env.backend_names({env.ARITH: "v1"})["gemm"] == "det"
    assert env.backend_names({env.ARITH: "v3"})["logprob"] == "lm_head_tc"
    pinned: dict = {}
    assert env.pin_arith(pinned) == "v2" and pinned[env.ARITH] == "v2"
    v2 = env.backend_names({env.ARITH: "v2"})
    assert (v2["gemm"], v2["attention"], v2["moe"], v2["overrides"]) == (
        "tc",
        "triton",
        "triton",
        [],
    )
    diag = env.backend_names({env.ATTENTION_BACKEND: "reference"})
    assert diag["attention"] == "reference" and diag["overrides"] == ["attention=reference"]
    with pytest.raises(ValueError):
        env.arith({env.ARITH: "v4"})
    assert not env.decode_graph({})
    with pytest.raises(ValueError, match="v2"):
        env.decode_graph({env.DECODE_GRAPH: "1", env.ARITH: "v1"})
    assert env.decode_graph({env.DECODE_GRAPH: "1", env.ARITH: "v2"})
    assert env.decode_graph({env.DECODE_GRAPH: "1", env.ARITH: "v3"})
    assert env.backend_names({env.ARITH: "v3"})["gemm"] == "tc"
    with pytest.raises(ValueError, match="v2"):
        env.decode_graph({env.DECODE_GRAPH: "1", env.ARITH: "v2", env.MOE_BACKEND: "reference"})
    with pytest.raises(ValueError):
        env.selected_mode({env.STRICT: "yes"})


def test_pin_ptxas_keeps_an_explicit_choice(monkeypatch):
    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import env

    chosen = {env.PTXAS_BLACKWELL: "/some/ptxas"}
    assert env.pin_ptxas(chosen) == "/some/ptxas"
    record = env.ptxas_record(chosen)
    assert record["TRITON_PTXAS_PATH"] is None
    assert record["TRITON_PTXAS_BLACKWELL_PATH"] == {"path": "/some/ptxas", "release": None}
    monkeypatch.setattr("shutil.which", lambda name: None)
    empty: dict = {}
    assert env.pin_ptxas(empty) is None and env.PTXAS_BLACKWELL not in empty


_LOGPROB = "rl_engine.integrations.engines.rollout.sglang.inkling2_strict.logprob"


def _import_logprob(monkeypatch, sampler, pool, processor=object, metadata=object, batch=object):
    """The strict logprob module on a stubbed SGLang; drop it from sys.modules afterwards."""
    stubs = {
        "sglang": {},
        "sglang.srt": {},
        "sglang.srt.layers": {},
        "sglang.srt.layers.logits_processor": {"LogitsMetadata": metadata},
        "sglang.srt.layers.sampler": {"Sampler": sampler},
        "sglang.srt.model_executor": {},
        "sglang.srt.model_executor.forward_batch_info": {"ForwardBatch": batch},
        "sglang.srt.models": {},
        "sglang.srt.models.inkling2": {"Inkling2LogitsProcessor": processor},
        "sglang.srt.sampling": {},
        "sglang.srt.sampling.sampler_params": {"SamplerParamsPool": pool},
    }
    for name, members in stubs.items():
        module = ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, _LOGPROB, raising=False)
    return importlib.import_module(_LOGPROB)


def test_temperature_is_checked_at_admission_without_a_device_read(monkeypatch):
    class Pool:
        def write(self, reqs):
            return len(reqs)

    class Sampler:
        def forward(self, *args, **kwargs):
            return None

    logprob = _import_logprob(monkeypatch, Sampler, Pool)
    logprob.install_sampler_hook()

    def req(temperature, top_k):
        params = SimpleNamespace(temperature=temperature, top_k=top_k)
        return SimpleNamespace(sampling_params=params)

    assert Pool().write([req(0.7, 100)]) == 1  # no strict model: native behaviour
    monkeypatch.setitem(logprob._STRICT, "head", object())
    assert Pool().write([req(1.0, 100), req(0.7, 1)]) == 2
    with pytest.raises(RuntimeError, match="temperature-1"):
        Pool().write([req(1.0, 100), req(0.7, 100)])
    sys.modules.pop(_LOGPROB, None)


@pytest.mark.parametrize("fused", [True, False])
def test_sampled_logprob_uses_the_lse_that_came_with_the_logits(monkeypatch, fused):
    """The processor sends lse along with the hidden rows; the sampler hook uses it for the
    live rows of a replayed batch, and falls back to selected_logprob without it."""
    vocab, valid, width = 12, 10, 16

    class Batch:
        forward_mode = SimpleNamespace(is_decode=lambda: True, is_extend=lambda: False)
        extend_return_logprob = False

    class Metadata:
        from_forward_batch = staticmethod(lambda batch: batch)

    class Processor:
        def forward(self, input_ids, hidden, lm_head, *args):
            logits = self._compute_lm_head(hidden, lm_head)
            again = self._compute_lm_head(hidden, lm_head)  # never the buffer handed out before
            assert again is not logits and torch.equal(again, logits)
            return SimpleNamespace(
                next_token_logits=logits, hidden_states=None, input_token_logprobs=None
            )

    class Sampler:
        def forward(self, output, *args, **kwargs):
            output.next_token_logits.zero_()  # SGLang may edit the logits in place
            return torch.tensor([3, 7])

    logprob = _import_logprob(
        monkeypatch,
        Sampler,
        type("Pool", (), {"write": lambda self, reqs: None}),
        Processor,
        Metadata,
        Batch,
    )
    weight = torch.randn(vocab, width, generator=torch.Generator().manual_seed(0)).bfloat16()

    def valid_logits(hidden):
        return hidden.float() @ weight[:valid].float().T

    def selected(hidden, ids):
        return torch.log_softmax(valid_logits(hidden), -1).gather(1, ids[:, None])[:, 0]

    used = []

    def sampling_logits(hidden):
        logits = valid_logits(hidden)
        return head.pad(logits), torch.logsumexp(logits, -1)

    def sampled(hidden, ids, lse):
        used.append(lse)
        assert hidden.shape[1] == width
        return valid_logits(hidden).gather(1, ids[:, None])[:, 0] - lse

    extra = (sampling_logits, sampled) if fused else ()
    head = logprob.StrictHead(valid_logits, selected, vocab, width, *extra)
    monkeypatch.setitem(logprob._STRICT, "head", head)
    monkeypatch.setitem(logprob._STRICT, "replay_emit", None)
    logprob.install_sampler_hook()
    processor = Processor.__new__(logprob.StrictLogitsProcessor)
    processor.rlk_head = head
    hidden = torch.randn(5, width, generator=torch.Generator().manual_seed(1)).bfloat16()
    output = processor.forward(None, hidden, None, Batch())
    assert torch.isinf(output.next_token_logits[:, valid:]).all()
    assert output.hidden_states.shape == (5, width + (8 if fused else 0))
    assert torch.equal(output.hidden_states[:, :width], hidden)
    ids = Sampler().forward(output, None, True, None, None, None)  # two live rows of five
    torch.testing.assert_close(output.next_token_logprobs, selected(hidden[:2], ids))
    if fused:
        assert torch.equal(used[0], torch.logsumexp(valid_logits(hidden), -1)[:2])
    assert len(used) == int(fused)
    sys.modules.pop(_LOGPROB, None)
