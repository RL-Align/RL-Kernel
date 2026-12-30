# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Check paged layouts, dynamic request boundaries and Ascend eager and decode graph hooks."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from rl_engine.backends.ascend.attention.vllm_paged_dense import paged_dense_attention
from rl_engine.integrations.engines.rollout.vllm import ascend_attention as hooks
from rl_engine.integrations.engines.rollout.vllm import ascend_block_norm as block_norm_hooks
from rl_engine.integrations.engines.rollout.vllm import ascend_qk as qk_hooks
from rl_engine.integrations.engines.rollout.vllm import runtime
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.reference.attention.standard_attn import NativeAttentionOp
from rl_engine.runtime.plan import IntegrationPlan


def metadata(actual, starts, lengths, table):
    return NS(
        num_actual_tokens=actual,
        causal=True,
        query_start_loc_gpu=torch.tensor(starts, dtype=torch.int32),
        seq_lens_gpu=torch.tensor(lengths, dtype=torch.int32),
        block_tables=torch.tensor(table, dtype=torch.int32),
    )


def run(q, cache, meta, bnsd=False, kernel=None):
    out = torch.full_like(q, float("nan"))
    return paged_dense_attention(
        kernel or NativeAttentionOp(),
        q,
        cache,
        meta,
        out,
        num_kv_heads=2,
        scale=q.size(-1) ** -0.5,
        use_bnsd=bnsd,
    )


def reference(query, k, v):
    return (
        NativeAttentionOp()
        .forward(
            query.transpose(0, 1)[None],
            k.transpose(0, 1)[None],
            v.transpose(0, 1)[None],
            causal=True,
        )
        .squeeze(0)
        .transpose(0, 1)
    )


@pytest.mark.parametrize("bnsd", [False, True])
@pytest.mark.parametrize("stacked", [False, True])
def test_mixed_chunked_prefill_decode_shared_prefix_and_padding(bnsd, stacked):
    # Request 0 uses blocks 2,0. Request 1 reuses block 2 and appends block 1.
    q = torch.randn(8, 4, 8)
    k, v = torch.randn(2, 3, 4, 2, 8)
    cache = (k, v)
    if bnsd:
        cache = tuple(x.transpose(1, 2).contiguous() for x in cache)
    if stacked:
        cache = torch.stack(cache)
    meta = metadata(3, [0, 2, 3, 8], [6, 5, 0], [[2, 0, -1], [2, 1, -1]])
    meta.seq_lens = torch.tensor([1, 1])
    meta.query_start_loc = torch.tensor([0, 1, 2])
    result = run(q, cache, meta, bnsd)
    for sl, block, n in [(slice(0, 2), 0, 2), (slice(2, 3), 1, 1)]:
        expected = reference(
            q[sl], torch.cat([k[2], k[block, :n]]), torch.cat([v[2], v[block, :n]])
        )
        torch.testing.assert_close(result[sl], expected)
    assert not result[3:].count_nonzero()


def test_dynamic_length_and_replaced_request():
    q = torch.randn(1, 4, 8)
    k, v = torch.randn(2, 3, 128, 2, 8)
    meta = metadata(1, [0, 1], [1], [[2, 0, 1]])
    for length in (127, 128, 129, 255, 256, 257, 11):
        meta.seq_lens_gpu[0] = length
        if length == 11:
            meta.block_tables[0, 0] = 1
        order = meta.block_tables[0].long()
        expected = reference(q, k[order].flatten(0, 1)[:length], v[order].flatten(0, 1)[:length])
        torch.testing.assert_close(run(q, (k, v), meta), expected)


@pytest.mark.parametrize(
    "starts,lengths,table,error",
    [
        ([1, 2], [2], [[0]], "start at zero"),
        ([0, 1], [2], [[0]], "does not cover"),
        ([0, 3], [3], [[0]], "boundary"),
        ([0, 2], [1], [[0]], "shorter"),
        ([0, 2], [5], [[0]], "cannot cover"),
        ([0, 2], [2], [[-1]], "outside"),
        ([0, 2], [2], [[2]], "outside"),
        ([0, 1, 2], [2], [[0], [1]], "missing KV"),
    ],
)
def test_invalid_schedule_rejected(starts, lengths, table, error):
    with pytest.raises(ValueError, match=error):
        run(torch.randn(2, 4, 8), torch.randn(2, 2, 4, 2, 8), metadata(2, starts, lengths, table))


def test_no_optimistic_length_fallback():
    meta = metadata(1, [0, 1], [1], [[0]])
    meta.seq_lens_cpu_upper_bound = meta.seq_lens_gpu
    meta.seq_lens_gpu = None
    with pytest.raises(ValueError, match="exact"):
        run(torch.randn(1, 4, 8), torch.randn(2, 1, 4, 2, 8), meta)


class Backend:
    def __init__(self):
        self.vllm_config = NS(
            model_config=NS(enforce_eager=True),
            parallel_config=NS(
                tensor_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
        )
        self.head_size = 128
        self.num_heads = 4
        self.num_kv_heads = 2
        self.use_bnsd_kv_cache = False
        self.scale = 128**-0.5
        self.kv_cache_dtype = torch.bfloat16
        self.writes = 0

    def forward(self, q, k, v, cache, meta, out):
        if meta is None:
            return out.zero_()
        self.writes += 1
        cache[0][0, : len(k)] = k
        cache[1][0, : len(v)] = v
        return self.forward_impl(q, k, v, cache, meta, out)

    def forward_impl(self, *args):
        pytest.fail("native attention ran on R")


@pytest.mark.parametrize(
    "field",
    ["tensor_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"],
)
def test_unsupported_parallelism(field):
    impl = Backend()
    setattr(impl.vllm_config.parallel_config, field, 2)
    with pytest.raises(RuntimeError, match="TP=1"):
        hooks._validate_impl(impl, Backend)


def test_full_graph_is_rejected():
    impl = Backend()
    impl.vllm_config.model_config.enforce_eager = False
    with pytest.raises(RuntimeError, match="enforce_eager"):
        hooks._validate_impl(impl, Backend)


@pytest.mark.parametrize("case", ["P/P", "R/P", "P/R", "R/R"])
def test_route_selection(monkeypatch, case):
    calls = []
    monkeypatch.setattr(runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(runtime, "set_active_integration", lambda *_: None)
    monkeypatch.setattr(hooks, "install_ascend_attention", lambda *_: calls.append("attention"))
    monkeypatch.setattr(qk_hooks, "install_ascend_qk", lambda *_: lambda: None)
    for key in (
        "RL_KERNEL_VLLM_INTEGRATION",
        "RL_KERNEL_ATTENTION_CASE",
        "RL_KERNEL_FFN_CASE",
        "RL_KERNEL_LOGP_CASE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_ATTENTION_BACKEND", "existing")
    plan = IntegrationPlan.from_case_ids(attention=case)
    runtime.configure_vllm_environment(plan)
    runtime.install_vllm_integration(plan)
    assert calls == (["attention"] if case.endswith("/R") else [])
    assert os.environ["VLLM_ATTENTION_BACKEND"] == "existing"


def test_instance_hooks_keep_framework_cache_write_and_profile_out_of_evidence(monkeypatch):
    # This mock eager forward runs outside the vLLM worker forward context.
    monkeypatch.setattr(hooks, "_capturing", lambda: False)

    class Linear:
        pass

    class Qwen:
        def __init__(self):
            self.attn = NS(impl=Backend())
            for name in ("qkv_proj", "o_proj"):
                setattr(
                    self,
                    name,
                    NS(
                        weight=torch.ones(4, 4, dtype=torch.bfloat16),
                        bias=None,
                        tp_size=1,
                        quant_method=Linear(),
                    ),
                )

    for path, attrs in (
        ("vllm.model_executor.layers.linear", dict(UnquantizedLinearMethod=Linear)),
        ("vllm.model_executor.models.qwen3", dict(Qwen3Attention=Qwen)),
        ("vllm_ascend.attention.attention_v1", dict(AscendAttentionBackendImpl=Backend)),
        ("vllm_ascend.ops.linear", dict(AscendUnquantizedLinearMethod=Linear)),
    ):
        monkeypatch.setitem(sys.modules, path, NS(**attrs))
    monkeypatch.setattr(hooks, "DetGemmAscendOp", lambda: NS(linear=torch.nn.functional.linear))
    monkeypatch.setattr(hooks, "DeterministicAttentionAscendOp", NativeAttentionOp)
    integration = VllmIntegration(
        IntegrationPlan.from_case_ids(attention="P/R"), rl_kernel_operators={}
    )
    hooks.install_ascend_attention(integration)
    layer = Qwen()
    for proj in (layer.qkv_proj, layer.o_proj):
        assert proj.skip_weight_nz_conversion
        assert torch.equal(proj.forward(torch.ones_like(proj.weight))[0], proj.weight * 4)
    impl = layer.attn.impl
    q = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    k, v = torch.randn(2, 2, 2, 128, dtype=q.dtype)
    cache = torch.zeros(2, 1, 4, 2, 128, dtype=q.dtype)
    out = torch.empty_like(q)
    impl.forward(q, k, v, cache, None, out)
    with pytest.raises(RuntimeError, match="zero calls"):
        integration.assert_strict_ready()
    with pytest.raises(RuntimeError, match="BF16 NPU"):
        impl.forward_impl(q, k, v, cache, None, out)
    # Exercise the assembled CPU reference by mocking the device check only.
    monkeypatch.setattr(hooks, "_is_npu_tensor", lambda _: True)
    impl.forward_impl(q, k, v, cache, metadata(0, [0], [], []), out)
    assert integration.readback()["profile_calls"]["attention"] == 1
    with pytest.raises(RuntimeError, match="zero calls"):
        integration.assert_strict_ready()
    impl.forward(q, k, v, cache, metadata(2, [0, 2], [2], [[0]]), out)
    assert impl.writes == 1
    torch.testing.assert_close(out, reference(q, k, v))
    integration.assert_strict_ready()
    record = integration.readback()["operators"]["attention"]
    assert record["call_count"] == 1
    assert record["execution_mode"] == "eager"
    assert record["provenance"]["actual_backend"] == hooks.AscendRolloutAttention.backend_id


def test_failed_install_does_not_publish(monkeypatch):
    monkeypatch.setattr(runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(
        runtime,
        "set_active_integration",
        lambda *_: pytest.fail("published incomplete integration"),
    )

    def fail(integration):
        raise RuntimeError("missing extension")

    monkeypatch.setattr(hooks, "install_ascend_attention", fail)
    with pytest.raises(RuntimeError, match="missing extension"):
        runtime.install_vllm_integration(IntegrationPlan.from_case_ids(attention="P/R"))


def test_ascend_all_three_routes(monkeypatch):
    import rl_engine.backends.ascend.gemm.det_gemm as gemm

    calls = []
    monkeypatch.setattr(runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(runtime, "set_active_integration", lambda *_: calls.append("published"))
    monkeypatch.setattr(hooks, "install_ascend_attention", lambda *_: calls.append("attention"))
    monkeypatch.setattr(qk_hooks, "install_ascend_qk", lambda *_: lambda: None)
    monkeypatch.setattr(block_norm_hooks, "install_ascend_block_norm", lambda *_: lambda: None)
    monkeypatch.setattr(gemm, "DetGemmAscendOp", object)
    monkeypatch.setattr(runtime, "_patch_qwen_lm_head_padding", lambda: None)
    monkeypatch.setattr(runtime, "_patch_strict_lm_head_linear", lambda **kw: None)
    monkeypatch.setattr(runtime, "_patch_qwen_compute_logits", lambda *_: None)
    monkeypatch.setattr(runtime, "_patch_sampler", lambda *a, **kw: calls.append("logp"))
    monkeypatch.setattr(runtime, "_patch_qwen_ffn", lambda *_: calls.append("ffn"))
    runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    )
    assert sorted(calls[:-1]) == ["attention", "ffn", "logp"]
    assert calls[-1] == "published"


@pytest.mark.parametrize("bnsd", [False, True])
def test_real_ascend_attention_across_page_boundary(bnsd):
    from rl_engine.platforms.device import _npu_available

    if not _npu_available():
        pytest.skip("requires Ascend and the compiled _C_npu extension")
    kernel = hooks.DeterministicAttentionAscendOp()
    generator = torch.Generator().manual_seed(892)
    q = torch.randn(4, 8, 128, generator=generator, dtype=torch.bfloat16)
    k, v = torch.randn(2, 256, 2, 128, generator=generator, dtype=torch.bfloat16)
    # Logical block zero is physical block one.
    cache = []
    for x in (k, v):
        blocks = x.view(2, 128, 2, 128).flip(0)
        if bnsd:
            blocks = blocks.transpose(1, 2).contiguous()
        cache.append(blocks.to("npu"))
    meta = metadata(1, [0, 1], [127], [[1, 0]])
    meta.block_tables = meta.block_tables.to("npu")
    meta.query_start_loc_gpu = meta.query_start_loc_gpu.to("npu")
    meta.seq_lens_gpu = meta.seq_lens_gpu.to("npu")
    with torch.inference_mode():
        for count, length in [(4, 4), (1, 127), (1, 128), (1, 129), (4, 132)]:
            meta.num_actual_tokens = count
            meta.query_start_loc_gpu[1] = count
            meta.seq_lens_gpu[0] = length
            out = run(q.to("npu"), cache, meta, bnsd, kernel)
            dense = kernel.forward(
                *[
                    x.transpose(0, 1)[None].contiguous().to("npu")
                    for x in (q[:count], k[:length], v[:length])
                ],
                causal=True,
                scale=128**-0.5,
            )
            assert torch.equal(out[:count], dense[0].transpose(0, 1))
            assert not out[count:].cpu().count_nonzero()
            ref = reference(q[:count].float(), k[:length].float(), v[:length].float())
            torch.testing.assert_close(out[:count].float().cpu(), ref, atol=0.015, rtol=0.015)


def test_later_hook_failure_releases_attention(monkeypatch):
    restored = []
    monkeypatch.setattr(runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(hooks, "install_ascend_attention", lambda *_: lambda: restored.append(True))
    monkeypatch.setattr(qk_hooks, "install_ascend_qk", lambda *_: lambda: None)
    monkeypatch.setattr(block_norm_hooks, "install_ascend_block_norm", lambda *_: lambda: None)

    def fail(integration):
        raise RuntimeError("FFN unavailable")

    monkeypatch.setattr(runtime, "_patch_qwen_ffn", fail)
    with pytest.raises(RuntimeError, match="FFN unavailable"):
        runtime.install_vllm_integration(IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R"))
    assert restored == [True]


def test_unexpected_capture_is_rejected(monkeypatch):
    monkeypatch.setattr(torch, "npu", NS(is_current_stream_capturing=lambda: True), raising=False)
    with pytest.raises(RuntimeError, match="enforce_eager"):
        hooks.AscendRolloutAttention(None)(None, None, None, None, None, None, None)


def test_decode_graph_config():
    impl = Backend()
    impl.vllm_config.model_config.enforce_eager = False
    impl.vllm_config.compilation_config = NS(cudagraph_mode=NS(name="FULL_DECODE_ONLY"))
    hooks._validate_impl(impl, Backend)


@pytest.mark.parametrize("bnsd", [False, True])
@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_decode_graph_replay(bnsd, device):
    from rl_engine.platforms.device import _npu_available

    if device == "npu" and not _npu_available():
        pytest.skip("requires Ascend graph runtime and _C_npu")
    real = device == "npu"
    kernel = hooks.DeterministicAttentionAscendOp() if real else NativeAttentionOp()
    dtype = torch.bfloat16 if real else torch.float32
    torch.manual_seed(892)
    cache = torch.randn(2, 4, 128, 2, 128, dtype=dtype)
    cache[:, 3].fill_(float("nan"))
    if bnsd:
        cache = cache.transpose(2, 3).contiguous()
    cache = cache.to(device)
    q = torch.randn(2, 4, 128, dtype=dtype).to(device)
    out = torch.empty_like(q)
    meta = metadata(2, [0, 1, 2], [1, 1], [[0, -1], [1, -1]])
    meta.slot_mapping = torch.tensor([0, 128], device=device)
    meta.seq_lens_gpu = meta.seq_lens_gpu.to(device)
    meta.block_tables = meta.block_tables.to(device)
    meta.attn_state = NS(name="DecodeOnly")
    meta.max_query_len = 1

    def step():
        return paged_dense_attention(
            kernel,
            q,
            cache,
            meta,
            out,
            num_kv_heads=2,
            scale=128**-0.5,
            use_bnsd=bnsd,
            graph_decode=True,
        )

    with torch.inference_mode():
        if real:
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(3):
                    step()
            torch.npu.current_stream().wait_stream(stream)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                step()
            replay = graph.replay
        else:
            replay = step
        for lengths, pages, slots in [
            ([127, 128], [[1, -1], [0, 3]], [254, 127]),
            ([129, 0], [[2, 0], [-1, -1]], [0, -1]),
            ([128, 135], [[0, 3], [1, 2]], [127, 262]),
        ]:
            q.add_(0.125)
            meta.seq_lens_gpu.copy_(torch.tensor(lengths, dtype=torch.int32))
            meta.block_tables.copy_(torch.tensor(pages, dtype=torch.int32))
            meta.slot_mapping.copy_(torch.tensor(slots))
            replay()
            # Compare against the unpadded eager path after in-place metadata changes.
            meta.num_actual_tokens = 1 if slots[1] < 0 else 2
            expected = run(q, cache, meta, bnsd, kernel)
            if real:
                assert torch.equal(out, expected)
            else:
                torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
        meta.block_tables[0, 0] = 99
        replay()
        assert out[0].isnan().all()
        assert out[1].isfinite().all()


def test_graph_hook_uses_device_metadata(monkeypatch):
    monkeypatch.setattr(hooks, "_capturing", lambda: True)
    monkeypatch.setattr(hooks, "_is_npu_tensor", lambda x: True)
    impl = Backend()
    impl._rl_decode_graph = True
    op = hooks.AscendRolloutAttention(NativeAttentionOp())
    meta = metadata(0, [], [1, 0], [[0], [-1]])
    meta.slot_mapping = torch.tensor([0, -1])
    meta.attn_state = NS(name="DecodeOnly")
    meta.max_query_len = 1
    q = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    cache = torch.randn(2, 1, 4, 2, 128, dtype=q.dtype)
    out = torch.empty_like(q)
    op(impl, q, None, None, cache, meta, out)
    assert op.provenance["profile_only"]
    assert torch.equal(out[0], cache[1, 0, 0].repeat_interleave(2, dim=0))
    assert not out[1].count_nonzero()
    meta.seq_lens_gpu = None
    with pytest.raises(ValueError, match="resident"):
        op(impl, q, None, None, cache, meta, out)
    meta.max_query_len = 2
    with pytest.raises(RuntimeError, match="FULL_DECODE_ONLY"):
        op(impl, q, None, None, cache, meta, out)


def test_capturing_handles_none_and_active_extra_ctx(monkeypatch):
    monkeypatch.setattr(torch, "npu", NS(is_current_stream_capturing=lambda: False), raising=False)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        NS(_EXTRA_CTX=None),
    )
    assert hooks._capturing() is False

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        NS(_EXTRA_CTX=NS(capturing=False)),
    )
    assert hooks._capturing() is False

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        NS(_EXTRA_CTX=NS(capturing=True)),
    )
    assert hooks._capturing() is True
