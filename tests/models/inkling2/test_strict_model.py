# SPDX-License-Identifier: Apache-2.0
"""INK-56 P1: strict model modes agree bitwise (tiny random config, one GPU)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + Triton")


def _tiny():
    from rl_engine.models.inkling2.strict import StrictInkling2Config

    # Small hidden/expert sizes, real head geometry (head_dim 128, d_rel 16,
    # extent 1024): the ARITH v2 Triton kernels pin those.
    return StrictInkling2Config(
        hidden=256,
        vocab_size=512,
        valid_vocab=500,
        n_heads=4,
        n_kv_heads=2,
        head_dim=128,
        d_rel=16,
        rel_extent=1024,
        sliding_window=40,
        num_experts=16,
        moe_hidden=128,
        gate_rank=64,  # the fused v3 message gate is rank 64, as released
    )


@pytest.fixture(scope="module")
def model():
    from rl_engine.models.inkling2.strict import StrictInkling2Model, random_weights

    return StrictInkling2Model(random_weights(_tiny(), device="cuda", seed=3))


def _doc(seed: int, length: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 500, (length,), generator=gen).cuda()


def _targets(doc: torch.Tensor) -> torch.Tensor:
    return torch.cat((doc[1:], doc.new_full((1,), -100)))


def _full(model, docs):
    tokens = torch.cat(docs)
    positions = torch.cat([torch.arange(len(d), device="cuda") for d in docs])
    targets = torch.cat([_targets(d) for d in docs])
    with torch.no_grad():
        out = model.forward_full(tokens, positions, targets=targets)
    return out, list(out.logprob.split([len(d) for d in docs]))


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32)


def test_full_matches_prefill_and_decode(model):
    from rl_engine.models.inkling2.strict import StrictKVPool

    doc = _doc(0, 150)
    out, (full,) = _full(model, [doc])
    assert out.evidence["fallback_free"] and out.evidence["logical_visits"] == 48
    assert out.routes.shape == (150, 48, 8)
    for chunk in (150, 64, 7, 1):
        pool = StrictKVPool(model.config, num_pages=4, page_size=128)
        state = model.new_sequence(pool)
        rows, targets = [], _targets(doc)
        start = 0
        prefill = min(chunk, 100)
        rows.append(
            model.prefill_chunk([state], [doc[:prefill]], targets=[targets[:prefill]]).logprob
        )
        start = prefill
        while start < len(doc):
            if chunk == 1:
                step = model.decode_step([state], doc[start : start + 1], targets=targets[start])
            else:
                stop = min(start + chunk, len(doc))
                step = model.prefill_chunk(
                    [state], [doc[start:stop]], targets=[targets[start:stop]]
                )
            rows.append(step.logprob)
            start += step.logprob.numel()
        assert torch.equal(_bits(torch.cat(rows)), _bits(full)), chunk


def test_packing_and_batch_are_bitwise(model):
    docs = [_doc(i, n) for i, n in enumerate((90, 17, 130, 1, 45, 64, 70, 33))]
    _, alone = _full(model, docs[:1])
    _, packed = _full(model, docs)
    _, reordered = _full(model, docs[::-1])
    assert torch.equal(_bits(alone[0]), _bits(packed[0]))
    for a, b in zip(packed, reordered[::-1], strict=True):
        assert torch.equal(_bits(a), _bits(b))


def test_batched_decode_matches_single(model):
    from rl_engine.models.inkling2.strict import StrictKVPool

    docs = [_doc(10 + i, 60 + 7 * i) for i in range(8)]
    _, full = _full(model, docs)
    pool = StrictKVPool(model.config, num_pages=64, page_size=16)
    states = [model.new_sequence(pool) for _ in docs]
    prompt = [5 + 3 * i for i in range(8)]
    got = [
        [x]
        for x in model.prefill_chunk(
            states,
            [d[:p] for d, p in zip(docs, prompt, strict=True)],
            targets=[_targets(d)[:p] for d, p in zip(docs, prompt, strict=True)],
        ).logprob.split(prompt)
    ]
    for step in range(max(len(d) for d in docs)):
        live = [i for i, d in enumerate(docs) if prompt[i] + step < len(d)]
        if not live:
            break
        tok = torch.stack([docs[i][prompt[i] + step] for i in live])
        tgt = torch.stack([_targets(docs[i])[prompt[i] + step] for i in live])
        lp = model.decode_step([states[i] for i in live], tok, targets=tgt).logprob
        for j, i in enumerate(live):
            got[i].append(lp[j : j + 1])
    for i in range(8):
        assert torch.equal(_bits(torch.cat(got[i])), _bits(full[i])), i


def test_attention_chunking_is_bitwise():
    from rl_engine.models.inkling2.strict.attention import reference_attention

    torch.manual_seed(0)
    n, h, hk, d, e = 300, 4, 2, 16, 24
    q = torch.randn(n, h, d, device="cuda").bfloat16()
    k = torch.randn(n, hk, d, device="cuda").bfloat16()
    v = torch.randn(n, hk, d, device="cuda").bfloat16()
    rel = torch.randn(n, h, e, device="cuda").bfloat16()
    pos = torch.arange(n, device="cuda")
    seg = torch.zeros(n, dtype=torch.long, device="cuda")
    table = torch.arange(n, device="cuda", dtype=torch.int32)[None]
    for window in (None, 40):
        ref = reference_attention(q, k, v, rel, pos, seg, table, 1, window=window, scale=0.25)
        small = reference_attention(
            q, k, v, rel, pos, seg, table, 1, window=window, scale=0.25, budget_bytes=1
        )
        assert torch.equal(ref[0], small[0]) and torch.equal(ref[1], small[1])
        last = reference_attention(
            q[-1:], k, v, rel[-1:], pos[-1:], seg[:1], table, 1, window=window, scale=0.25
        )
        assert torch.equal(last[0], ref[0][-1:]) and torch.equal(last[1], ref[1][-1:])


def test_forward_full_backward_runs(model):
    doc = _doc(5, 40)
    weights = model.weights
    weights.layers[3].wq.requires_grad_(True)
    try:
        out = model.forward_full(doc, torch.arange(40, device="cuda"), targets=_targets(doc))
        out.logprob.sum().backward()
        grad = weights.layers[3].wq.grad
        assert grad is not None and bool(torch.isfinite(grad).all())
    finally:
        weights.layers[3].wq.requires_grad_(False)
        weights.layers[3].wq.grad = None


def test_separate_local_page_table(model):
    """Local (window) visits may live in other pages, as in SGLang's SWA sub-pool."""
    from rl_engine.models.inkling2.strict import StrictKVPool

    doc = _doc(7, 90)
    _, (full,) = _full(model, [doc])
    pool = StrictKVPool(model.config, num_pages=32, page_size=8)
    state = model.new_sequence(pool)
    state.local_pages = pool.allocate(12)[::-1]
    targets = _targets(doc)
    rows = [model.prefill_chunk([state], [doc[:50]], targets=[targets[:50]]).logprob]
    for i in range(50, 90):
        rows.append(model.decode_step([state], doc[i : i + 1], targets=targets[i]).logprob)
    assert torch.equal(_bits(torch.cat(rows)), _bits(full))


def test_decoder_input_replaces_the_embedding(model):
    """``embed(tokens)`` is what a forward computes itself; replaced (image) rows give the same
    bits in a whole-sequence forward, packed, and in chunks that cut the replaced span."""
    from rl_engine.models.inkling2.strict import StrictKVPool

    doc, other = _doc(21, 150), _doc(22, 60)
    pos, tgt = torch.arange(150, device="cuda"), _targets(doc)
    _, (text,) = _full(model, [doc])
    with torch.no_grad():
        rows = model.embed(doc)
        same = model.forward_full(doc, pos, targets=tgt, decoder_input=rows).logprob
        assert torch.equal(_bits(same), _bits(text))
        rows = rows.clone()
        rows[20:90] = rows[20:90].flip(0) * 2  # stands for image rows
        full = model.forward_full(doc, pos, targets=tgt, decoder_input=rows).logprob
        assert not torch.equal(_bits(full), _bits(text))
        packed = model.forward_full(
            torch.cat((other, doc)),
            torch.cat((torch.arange(60, device="cuda"), pos)),
            targets=torch.cat((_targets(other), tgt)),
            decoder_input=torch.cat((model.embed(other), rows)),
        ).logprob
        assert torch.equal(_bits(packed[60:]), _bits(full))
        for chunk in (64, 33):
            state = model.new_sequence(StrictKVPool(model.config, num_pages=4, page_size=128))
            got = [
                model.prefill_chunk(
                    [state],
                    [doc[i : i + chunk]],
                    targets=[tgt[i : i + chunk]],
                    decoder_input=rows[i : i + chunk],
                ).logprob
                for i in range(0, 150, chunk)
            ]
            assert torch.equal(_bits(torch.cat(got)), _bits(full)), chunk
        with pytest.raises(ValueError, match="decoder_input"):
            model.forward_full(doc, pos, decoder_input=rows[:-1])


def test_mutation_hook_identity_and_evidence(model):
    """Diagnostics hook: identity mutation keeps bits, but never counts as strict evidence."""
    doc = _doc(11, 70)
    pos = torch.arange(70, device="cuda")
    sites: dict[str, int] = {}

    def identity(site, visit, fn, *args, **kwargs):
        sites[site] = sites.get(site, 0) + 1
        return fn(*args, **kwargs)

    with torch.no_grad():
        base = model.forward_full(doc, pos, targets=_targets(doc))
        mutated = model.forward_full(doc, pos, targets=_targets(doc), mutation=identity)
    assert torch.equal(_bits(base.logprob), _bits(mutated.logprob))
    assert sites["visit"] == 48 and sites["lm_head"] == 1
    assert base.evidence["fallback_free"] and not base.evidence["mutated"]
    assert not mutated.evidence["fallback_free"] and mutated.evidence["mutated"]

    class Repeat:
        pass_order = (0, 0)

        def __call__(self, site, visit, fn, *args, **kwargs):
            return fn(*args, **kwargs)

    with pytest.raises(ValueError, match="pass_order"):
        model.forward_full(doc, pos, mutation=Repeat())


def test_gemm_backend_switch(model, monkeypatch):
    """RL_KERNEL_INKLING2_GEMM_BACKEND selects the dense GEMM; default det, no fallback."""
    from rl_engine.models.inkling2.strict import ops

    doc = _doc(13, 20)
    pos = torch.arange(20, device="cuda")
    calls = []

    def recording_det(a, b):
        calls.append(tuple(a.shape))
        return ops.gemm_fp32(a, b)

    ops.register_gemm_backend("test-recording-det", recording_det, "test.recording_det")
    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", "v1")
    monkeypatch.delenv(ops.GEMM_BACKEND_ENV, raising=False)
    with torch.no_grad():
        base = model.forward_full(doc, pos, targets=_targets(doc))
        assert "gemm=" + ops.GEMM_KERNEL_ID in base.evidence["records"][0]["kernel"]
        monkeypatch.setenv(ops.GEMM_BACKEND_ENV, "test-recording-det")
        switched = model.forward_full(doc, pos, targets=_targets(doc))
        assert calls and "gemm=test.recording_det" in switched.evidence["records"][0]["kernel"]
        assert torch.equal(_bits(base.logprob), _bits(switched.logprob))
        monkeypatch.setenv(ops.GEMM_BACKEND_ENV, "no-such-backend")
        with pytest.raises(KeyError, match="not registered"):
            model.forward_full(doc, pos, targets=_targets(doc))


@pytest.mark.parametrize("arith", ["v2", "v3"])
def test_arith_v2_modes_bitwise(model, monkeypatch, arith):
    """ARITH v2/v3 (tensor-core arithmetic, v3 with fused norms): own bits, same invariance."""
    from rl_engine.models.inkling2.strict import StrictKVPool

    docs = [_doc(20 + i, n) for i, n in enumerate((130, 41, 77))]
    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", "v1")
    _, v1 = _full(model, docs[:1])
    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", "v2")
    _, v2 = _full(model, docs[:1])
    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", arith)
    out, (alone,) = _full(model, docs[:1])
    assert out.evidence["arith"] == arith and out.evidence["fallback_free"]
    assert out.evidence["records"][0]["kernel"].startswith(f"arith={arith};")
    assert not torch.equal(_bits(alone), _bits(v1[0]))  # the switch took effect
    if arith == "v3":
        assert not torch.equal(_bits(alone), _bits(v2[0]))
    _, packed = _full(model, docs[::-1])
    assert torch.equal(_bits(packed[-1]), _bits(alone))
    doc, targets = docs[0], _targets(docs[0])
    for page_size, chunk in ((128, 1), (16, 9)):  # paged kernel / gathered-chunk path
        pool = StrictKVPool(model.config, num_pages=16, page_size=page_size)
        state = model.new_sequence(pool)
        rows = [model.prefill_chunk([state], [doc[:60]], targets=[targets[:60]]).logprob]
        start = 60
        while start < len(doc):
            stop = min(start + chunk, len(doc))
            step = model.prefill_chunk([state], [doc[start:stop]], targets=[targets[start:stop]])
            rows.append(step.logprob)
            start = stop
        assert torch.equal(_bits(torch.cat(rows)), _bits(alone)), page_size


def test_arith_v2_fused_logprob_equals_logits_path(model, monkeypatch):
    """Trainer contract: v2 selected_logprob == batch-invariant logp of model.logits()."""
    from rl_engine.backends.shared.triton.logprob.batch_invariant_logp import (
        TritonBatchInvariantLogpOp,
    )

    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", "v2")
    doc = _doc(31, 70)
    with torch.no_grad():
        out = model.forward_full(doc, torch.arange(70, device="cuda"), targets=_targets(doc))
        via_logits = TritonBatchInvariantLogpOp()(
            model.logits(out.hidden), _targets(doc), ignore_index=-100
        )
    assert torch.equal(_bits(out.logprob), _bits(via_logits))


@pytest.mark.parametrize("layout", ["interleaved", "stacked"])
def test_arith_v2_moe_routed_equals_grouped(model, layout):
    """EP path (grouped_* on gathered rows) == EP1 triton_moe rows, bit for bit."""
    from rl_engine.models.inkling2.moe_triton import (
        grouped_down,
        grouped_gate_up_act,
        plan_routes,
        routed_expert_mlp,
    )

    lw = model.weights.layers[2]
    x = torch.randn(37, model.config.hidden, device="cuda").bfloat16()
    ids = torch.stack(
        [torch.randperm(model.config.num_experts, device="cuda")[:8] for _ in range(37)]
    )
    w13 = lw.w13
    if layout == "stacked":  # TorchTitan [E, 2, F, D] from the interleaved checkpoint rows
        e, two_f, d = w13.shape
        w13 = w13.view(e, two_f // 2, 2, d).permute(0, 2, 1, 3).contiguous()
    with torch.no_grad():
        routed, plan = routed_expert_mlp(x, ids, w13, lw.w2, w13_layout=layout)
        again = plan_routes(ids, model.config.num_experts)
        gathered = x.index_select(0, again.row_token.long())
        h = grouped_gate_up_act(gathered, w13, again.expert_offsets, w13_layout=layout)
        grouped = grouped_down(h, lw.w2, again.expert_offsets)
    assert torch.equal(routed.view(torch.int16), grouped.view(torch.int16))


@pytest.mark.parametrize("arith", ["v2", "v3"])
def test_arith_v2_backward_is_deterministic(model, monkeypatch, arith):
    """Not a gate (WS2 relies on it): two v2 backward passes give identical gradient bits."""
    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", arith)
    w = model.weights
    params = {"embed": w.embed, "unembed": w.unembed, "output_query": w.output_query}
    for i in (0, 5, 6):
        lw = w.layers[i]
        for name in ("wq", "wk", "wr", "sink", "wo", "router", "w13", "w2", "rel_proj"):
            params[f"layers.{i}.{name}"] = getattr(lw, name)
        params[f"layers.{i}.mlp_norm"] = lw.mlp_norm
        params[f"layers.{i}.mlp_sconv"] = lw.mlp_sconv
    params["layers.6.controllers.k.down"] = w.layers[6].controllers["k"].down
    params["layers.5.k_sconv_proj"] = w.layers[5].k_sconv_proj
    docs = [_doc(40, 90), _doc(41, 50)]
    tokens = torch.cat(docs)
    positions = torch.cat([torch.arange(len(d), device="cuda") for d in docs])
    targets = torch.cat([_targets(d) for d in docs])
    grads = []
    try:
        for p in params.values():
            p.requires_grad_(True)
        for _ in range(2):
            for p in params.values():
                p.grad = None
            out = model.forward_full(tokens, positions, targets=targets)
            out.logprob.sum().backward()
            grads.append({k: p.grad.clone() for k, p in params.items()})
    finally:
        for p in params.values():
            p.requires_grad_(False)
            p.grad = None
    differing = [
        k
        for k in params
        if not torch.equal(
            grads[0][k].view(-1).view(torch.uint8), grads[1][k].view(-1).view(torch.uint8)
        )
    ]
    assert not differing, f"v2 backward not deterministic for: {differing}"


class _StaticCache:
    """StrictCache with fixed-width GPU tables and per-visit conv rows (graph-friendly)."""

    def __init__(self, cfg, batch: int, pages_per_seq: int, page_size: int = 128):
        from rl_engine.models.inkling2.strict import StrictKVPool

        self.pool = StrictKVPool(cfg, num_pages=batch * pages_per_seq, page_size=page_size)
        self.table = torch.arange(batch * pages_per_seq, device="cuda", dtype=torch.int32).view(
            batch, pages_per_seq
        )
        taps = cfg.sconv_kernel - 1
        self.conv = {
            n: torch.zeros(
                (cfg.num_visits, batch, taps, cfg.kv_dim if n in ("k", "v") else cfg.hidden),
                device="cuda",
                dtype=torch.bfloat16,
            )
            for n in ("k", "v", "attn", "mlp")
        }
        self.segments: list = []

    def kv_buffers(self, visit):
        return self.pool.kv_buffers(visit)

    def block_table(self, visit):
        return self.table, self.pool.page_size

    def conv_state(self, visit, name):
        return self.conv[name][visit]

    def set_conv_state(self, visit, name, value):
        self.conv[name][visit].copy_(value)


@pytest.mark.parametrize("side_stream", [False, True])
@pytest.mark.parametrize("arith", ["v2", "v3"])
def test_arith_v2_decode_cuda_graph_replay(model, monkeypatch, arith, side_stream):
    """v2 decode=True captures in a CUDA graph; replays equal eager decode bit for bit."""
    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", arith)
    visit_stream = torch.cuda.Stream() if side_stream else None
    monkeypatch.setattr(model, "side_stream", visit_stream)
    waits = []
    wait_stream = torch.cuda.Stream.wait_stream

    def counted(self, other):
        if self is visit_stream:
            waits.append(torch.cuda.is_current_stream_capturing())
        return wait_stream(self, other)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", counted)
    cfg = model.config
    docs = [_doc(50 + i, n) for i, n in enumerate((70, 45, 90))]
    prompts = [40, 20, 61]
    steps = 12

    def prefill(cache):
        rows, segments = [], []
        for d, p in zip(docs, prompts, strict=True):
            segments.append((len(rows), len(rows) + p, 0))
            rows.extend(d[:p].tolist())
        cache.segments = segments
        model.forward_cached(torch.tensor(rows, device="cuda"), None, cache)

    def step_inputs(i):
        tok = torch.stack([d[p + i] for d, p in zip(docs, prompts, strict=True)])
        pos = torch.tensor([p + i for p in prompts], device="cuda")
        tgt = torch.stack([_targets(d)[p + i] for d, p in zip(docs, prompts, strict=True)])
        return tok, pos, tgt

    eager_cache = _StaticCache(cfg, 3, 2)
    graph_cache = _StaticCache(cfg, 3, 2)
    warm_cache = _StaticCache(cfg, 3, 2)
    with torch.no_grad():
        prefill(eager_cache)
        prefill(graph_cache)
        prefill(warm_cache)
        eager = []
        for i in range(steps):
            tok, pos, tgt = step_inputs(i)
            out = model.forward_cached(tok, pos, eager_cache, targets=tgt, decode=True)
            eager.append(out.logprob.clone())
        tok, pos, tgt = (t.clone() for t in step_inputs(0))
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm up (compiles, caches) off the captured cache
            model.forward_cached(tok, pos, warm_cache, targets=tgt, decode=True)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = model.forward_cached(tok, pos, graph_cache, targets=tgt, decode=True)
        replayed = []
        for i in range(steps):
            new_tok, new_pos, new_tgt = step_inputs(i)
            tok.copy_(new_tok)
            pos.copy_(new_pos)
            tgt.copy_(new_tgt)
            graph.replay()
            replayed.append(captured.logprob.clone())
    torch.cuda.synchronize()
    # the side stream serves every visit of the captured forward and no eager one
    assert waits == ([True] * cfg.num_visits if side_stream else [])
    _, full = _full(model, docs)  # decode=True rows equal the training forward too
    for i in range(steps):
        assert torch.equal(_bits(replayed[i]), _bits(eager[i])), i
        expected = torch.stack([f[p + i] for f, p in zip(full, prompts, strict=True)])
        assert torch.equal(_bits(eager[i]), _bits(expected)), i


@pytest.mark.parametrize("arith", ["v2", "v3"])
def test_arith_v2_sees_in_place_weight_updates(model, monkeypatch, arith):
    """Engines update weights via ``param.data.copy_`` (a different tensor object): never stale."""
    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", arith)
    doc = _doc(61, 40)
    lw = model.weights.layers[3]
    saved = {name: getattr(lw, name).clone() for name in ("gate", "wr", "mlp_norm")}
    with torch.no_grad():
        _, (before,) = _full(model, [doc])
        try:
            for name, value in saved.items():
                getattr(lw, name).data.copy_(value * 1.5)
            _, (updated,) = _full(model, [doc])
        finally:
            for name, value in saved.items():
                getattr(lw, name).data.copy_(value)
        _, (restored,) = _full(model, [doc])
    assert not torch.equal(_bits(updated), _bits(before))
    assert torch.equal(_bits(restored), _bits(before))


def test_default_arith_is_v2(model, monkeypatch):
    """With no RL_KERNEL_INKLING2_ARITH the contract default (v2) applies."""
    from rl_engine.models.inkling2.strict.arith import arith_version

    monkeypatch.delenv("RL_KERNEL_INKLING2_ARITH", raising=False)
    assert arith_version() == "v2"
    doc = _doc(71, 20)
    with torch.no_grad():
        out = model.forward_full(doc, torch.arange(20, device="cuda"), targets=_targets(doc))
    assert out.evidence["arith"] == "v2"
    assert out.evidence["records"][0]["kernel"].startswith("arith=v2;")


def test_kernel_id_records_ptxas_build(model, monkeypatch, tmp_path):
    """The ptxas build Triton would use is part of the kernel id (no path)."""
    major, _ = torch.cuda.get_device_capability()
    var = "TRITON_PTXAS_BLACKWELL_PATH" if major >= 10 else "TRITON_PTXAS_PATH"
    monkeypatch.delenv(var, raising=False)
    default = model.kernel_id
    ptxas = [f for f in default.split(";") if f.startswith("ptxas=")]
    assert len(ptxas) == 1 and ptxas[0] not in ("ptxas=unknown", "ptxas=none")
    assert str(tmp_path) not in default
    fake = tmp_path / "ptxas-fake"
    fake.write_text(
        "#!/bin/sh\necho 'Cuda compilation tools, release 99.9, V99.9.1'\n"
        "echo 'Build fake_99.9/compiler.1_0'\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv(var, str(fake))
    assert "ptxas=fake_99.9/compiler.1_0;" in model.kernel_id
