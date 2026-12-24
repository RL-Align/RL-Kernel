# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from rl_engine.integrations.engines.rollout.vllm.runtime import register_vllm_plugin
from rl_engine.integrations.qwen4 import sampler
from rl_engine.integrations.qwen4.trace import first_drift, start_trace


def test_lazy_registration_is_opt_in(monkeypatch):
    registry = Mock()
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(ModelRegistry=registry))
    monkeypatch.delenv("RL_KERNEL_QWEN4_ROLLOUT", raising=False)
    register_vllm_plugin()
    registry.register_model.assert_not_called()
    monkeypatch.setenv("RL_KERNEL_QWEN4_ROLLOUT", "logprob")
    register_vllm_plugin()
    registry.register_model.assert_called_once_with(
        "Qwen4MoeForConditionalGeneration",
        "rl_engine.integrations.qwen4.vllm_model:RlkQwen4ForConditionalGeneration",
    )
    registry.register_model.reset_mock()
    monkeypatch.setenv("RL_KERNEL_QWEN4_ROLLOUT", "qsa_logprob")
    register_vllm_plugin()
    registry.register_model.assert_called_once_with(
        "Qwen4MoeForConditionalGeneration",
        "rl_engine.integrations.qwen4.vllm_model:StableQsaQwen4ForConditionalGeneration",
    )
    registry.register_model.reset_mock()
    monkeypatch.setenv("RL_KERNEL_QWEN4_ROLLOUT", "gdn_qsa_logprob")
    register_vllm_plugin()
    registry.register_model.assert_called_once_with(
        "Qwen4MoeForConditionalGeneration",
        "rl_engine.integrations.qwen4.vllm_model:TrainingGdnQwen4ForConditionalGeneration",
    )
    registry.register_model.reset_mock()
    monkeypatch.setenv("RL_KERNEL_QWEN4_ROLLOUT", "shared_logprob")
    register_vllm_plugin()
    registry.register_model.assert_called_once_with(
        "Qwen4MoeForConditionalGeneration",
        "rl_engine.integrations.qwen4.vllm_model:SharedQwen4ForConditionalGeneration",
    )
    monkeypatch.setenv("RL_KERNEL_QWEN4_ROLLOUT", "strict")
    with pytest.raises(NotImplementedError, match="decoder"):
        register_vllm_plugin()


@pytest.mark.parametrize("alternatives", [0, 5])
def test_sampler_uses_selected_ids_without_resampling(monkeypatch, alternatives):
    ids = torch.tensor([[1, 1, 2, 3, 4, 5], [0, 2, 0, 4, 5, 0]])[:, : 1 + alternatives]
    scores = torch.full(ids.shape, -3.0)
    if alternatives:
        scores[1, -1] = -torch.inf  # invalid slot padded with token ID zero
    output = SimpleNamespace(
        logprobs_tensors=SimpleNamespace(logprobs=scores, logprob_token_ids=ids),
        sampled_token_ids=ids[:, :1],
    )
    base = Mock(logprobs_mode="raw_logprobs", return_value=output)
    op = Mock(return_value=torch.tensor([-1.0, -2.0]))
    monkeypatch.setattr(sampler, "selected_logprobs", op)
    wrapped = sampler.Qwen4Sampler(base)
    logits = torch.randn(2, 6)
    assert wrapped(logits, None) is output
    base.assert_called_once_with(logits, None)
    assert op.call_args.args[1].tolist() == [1, 0]
    assert scores[:, 0].tolist() == [-1.0, -2.0]
    if alternatives:
        assert dict(zip(ids[0].tolist(), scores[0].tolist(), strict=True))[1] == -1.0
        assert scores[:, 1:].tolist() == [
            [-1.0, -3.0, -3.0, -3.0, -3.0],
            [-3.0, -2.0, -3.0, -3.0, -torch.inf],
        ]
    assert wrapped.add_request is base.add_request
    output.logprobs_tensors = None
    assert wrapped(logits, None) is output
    op.assert_called_once()
    base.logprobs_mode = "processed_logprobs"
    with pytest.raises(NotImplementedError, match="raw_logprobs"):
        sampler.Qwen4Sampler(base)


def test_trace_keeps_bytes_before_buffer_reuse():
    class Layer(torch.nn.Module):
        ple = None
        linear_attn = torch.nn.Identity()
        self_attn = torch.nn.Identity()

        def forward(self, x):
            return x, x, x

    layers = [Layer() for _ in range(4)]
    layers[3].self_attn.indexer = torch.nn.Identity()
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)),
        rlk_weight_version=3,
    )
    rows, handles = start_trace(model)
    x = torch.zeros(1, 4, 2048, dtype=torch.bfloat16)
    blocks = torch.tensor([[1, 0]], dtype=torch.int32)
    layers[3].self_attn.indexer((blocks, None))
    layers[3](layers[3].self_attn(x))
    blocks.zero_()
    layers[3].self_attn.indexer((blocks, None))
    x.neg_()
    layers[3](layers[3].self_attn(x))
    for hook in handles:
        hook.remove()
    layers[3](x)
    assert len(rows) == 10
    assert rows[0]["hash_scheme"] == "QW4-02"
    assert rows[0]["layer_type"] == "qsa"
    assert rows[0]["sublayer"] == "qsa_block_select"
    assert rows[0]["split_policy"] == "vllm_auto"
    assert rows[0]["tensor_hash"] != rows[5]["tensor_hash"]
    assert first_drift(rows, rows) is None
    assert first_drift(rows[:5], rows[5:])["actual"]["tensor_role"] == "qsa_blocks"
    assert first_drift(rows[1:5], rows[6:])["actual"]["tensor_role"] == "qsa"
    assert first_drift(rows, rows[:-1])["index"] == 9


def test_trace_with_qw4_53_provenance():
    gate = pytest.importorskip("rl_engine.validation.models.qwen4_strict_logp_gate")
    layer = torch.nn.Module()
    layer.ple = None
    layer.linear_attn = torch.nn.Identity()
    model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=[layer])))
    rows, handles = start_trace(model)
    x = torch.randn(2, 4)
    layer.linear_attn(x)
    for hook in handles:
        hook.remove()
    (row,) = rows
    assert row["hash_scheme"] == "QW4-02"
    execution = dict(
        requested_backend="cpu", actual_backend="cpu", kernel_id="identity", fallback_used=False
    )
    with pytest.raises(ValueError, match="gdn_state_hash"):
        gate.LayerTraceRecord.from_mapping(row | execution)
    state = torch.zeros(1)
    record = gate.LayerTraceRecord.from_mapping(
        dict(row, **execution, gdn_state_hash=gate.tensor_sha256(state))
    )
    assert record.tensor_hash == gate.tensor_sha256(x)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
def test_qwen4_vocab_bitwise_batch_invariance():
    gen = torch.Generator(device="cuda").manual_seed(923)
    z = torch.randn(4, 248320, device="cuda", generator=gen)
    ids = torch.tensor([0, 3879, 3880, 248319], device="cuda")
    actual = sampler.selected_logprobs(z, ids)
    single = torch.cat(
        [sampler.selected_logprobs(a[None], b[None]) for a, b in zip(z, ids, strict=True)]
    )
    assert torch.equal(actual.view(torch.int32), single.view(torch.int32))
    reference = z.double().log_softmax(-1).gather(1, ids[:, None]).flatten()
    torch.testing.assert_close(actual.double(), reference, atol=2e-6, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
def test_stable_qsa_writes_vllm_buffer_and_preserves_prepared_tensors():
    pytest.importorskip("vllm")
    pytest.importorskip("rl_engine._C")
    from vllm.platforms import current_platform

    from rl_engine.integrations.qwen4.qsa import _forward
    from rl_engine.kernels.ops.cuda.topk import StableTopkCudaOp
    from rl_engine.kernels.ops.pytorch.topk import stable_topk_per_row

    current_platform.import_kernels()
    select = StableTopkCudaOp()
    scores = torch.zeros(3, 516, device="cuda")
    visible = torch.tensor([511, 512, 513], device="cuda", dtype=torch.int32)
    output = torch.empty(3, 512, device="cuda", dtype=torch.int32)
    prepared = (scores, visible)
    workspace = torch.empty(1024 * 1024, device="cuda", dtype=torch.uint8)

    class Indexer:
        def forward(self):
            for op, rows in (
                (torch.ops._C.cooperative_topk, slice(0, 1)),
                (torch.ops._C.persistent_topk, slice(1, 3)),
            ):
                op(scores[rows], visible[rows], output[rows], workspace, 512, 516)
            return output, prepared

    actual, tensors = _forward(Indexer().forward, select)
    assert actual is output and tensors is prepared
    expected = stable_topk_per_row(scores, torch.zeros_like(visible), visible, 512)
    assert torch.equal(actual, expected)


def test_dummy_sampler_keeps_vllm_warmup_with_finite_rows():
    pytest.importorskip("vllm.models.qwen4_exp.nvidia.model_state")
    from rl_engine.integrations.qwen4.vllm_model import Qwen4ModelState

    hidden = torch.full((1, 2048), torch.nan)
    state = object.__new__(Qwen4ModelState)
    assert state.dummy_sampler_run(None, hidden) is False
    assert torch.isfinite(hidden).all()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
def test_training_gdn_checkpoint_and_decode(monkeypatch):
    pytest.importorskip("vllm")
    pytest.importorskip("rl_engine.ops.linear_attn.qwen4_gdn_backward")
    from rl_engine.contracts.operators.gdn import GDNContract
    from rl_engine.integrations.qwen4 import gdn

    run = gdn.training_forward()
    contract = GDNContract(8, 16, 128, 128, scale=128**-0.5)
    gen = torch.Generator(device="cuda").manual_seed(923)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    x, a, b = rand(7, 4096), rand(7, 16), rand(7, 16)
    weight, al, bias = rand(4096, 1, 4), rand(16).float(), rand(16).float()
    conv = rand(4, 4096, 3)
    state = torch.ones(4, 16, 128, 128, device="cuda")
    layer = SimpleNamespace(
        prefix="gdn",
        kv_cache=(conv, state),
        conv1d=SimpleNamespace(weight=weight),
        A_log=al,
        dt_bias=bias,
    )
    slot = torch.tensor([2], device="cuda")
    meta = SimpleNamespace(
        num_spec_decodes=0,
        num_prefills=1,
        num_decodes=0,
        num_actual_tokens=6,
        non_spec_state_indices_tensor=slot,
        prefill_has_initial_state=slot == 0,
        checkpoint=SimpleNamespace(offsets=[4], query_lens=[6], state_indices=slot - 1),
    )
    context = SimpleNamespace(attn_metadata={"gdn": meta})
    monkeypatch.setattr(gdn, "get_forward_context", lambda: context)
    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: True)

    def reference(n):
        return run(
            x[:n],
            weight,
            torch.zeros_like(conv[:1]).float(),
            a[:n],
            b[:n],
            al,
            bias,
            torch.zeros_like(state[:1]),
            slot.new_zeros(1),
            torch.tensor([0, n]),
            contract=contract,
        )

    out = x.new_empty(7, 16, 128)
    gdn._core(layer, None, run, contract, x[:6], b[:6], a[:6], out[:6])
    _, window4, checkpoint = reference(4)
    assert torch.equal(conv[1:2], window4.bfloat16())
    assert torch.equal(state[1:2], checkpoint)

    meta.num_prefills, meta.num_decodes, meta.num_actual_tokens = 0, 1, 1
    meta.checkpoint, meta.non_spec_state_indices_tensor = None, slot
    gdn._core(layer, None, run, contract, x[6:], b[6:], a[6:], out[6:])
    expected, window, final = reference(7)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(conv[2:3], window.bfloat16())
    assert torch.equal(state[2:3].view(torch.int32), final.view(torch.int32))

    # The continued row has moved to the front of a mixed batch. A new
    # prefill reuses a dirty slot. Padding must leave slot zero intact.
    old_conv, old_state = conv[0].clone(), state[0].clone()
    conv[2].copy_(conv[1])
    state[2].copy_(checkpoint[0])
    meta.num_prefills = 1
    meta.num_actual_tokens = 7
    meta.non_spec_state_indices_tensor = torch.tensor([2, 1, 0], device="cuda")
    meta.non_spec_query_start_loc = torch.tensor([0, 1, 7, 7], device="cuda", dtype=torch.int32)
    order = torch.tensor([4, 0, 1, 2, 3, 4, 5], device="cuda")
    gdn._core(layer, None, run, contract, x[order], b[order], a[order], out)
    assert torch.equal(out, expected[order])
    assert torch.equal(state[2], reference(5)[2][0])
    assert torch.equal(state[1], reference(6)[2][0])
    assert torch.equal(conv[0], old_conv) and torch.equal(state[0], old_state)

    # On the same mixed layout only the second request has a checkpoint.
    # Its offset is relative to that request, after the leading decode.
    conv[2].copy_(window4[0])
    state[2].copy_(checkpoint[0])
    meta.checkpoint = SimpleNamespace(
        query_lens=[1, 6], offsets=[0, 3], state_indices=torch.tensor([0, 3], device="cuda")
    )
    gdn._core(layer, None, run, contract, x[order], b[order], a[order], out)
    assert torch.equal(out, expected[order])
    _, history3, state3 = reference(3)
    assert torch.equal(conv[3], history3[0].bfloat16())
    assert torch.equal(state[3], state3[0])
    assert torch.equal(conv[0], old_conv) and torch.equal(state[0], old_state)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
def test_shared_projection_matches_prefix_suffix_and_reads_refit(monkeypatch):
    latency = pytest.importorskip("vllm.models.qwen4_exp.nvidia.low_latency_gemm")
    pytest.importorskip("rl_engine.models.qwen4.hc")
    pytest.importorskip("rl_engine.ops.mhc.qwen4_hc")
    from rl_engine.integrations.qwen4 import projections

    gen = torch.Generator(device="cuda").manual_seed(923)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    hc = SimpleNamespace(
        config=SimpleNamespace(rms_norm_eps=1e-6),
        hc_norm=SimpleNamespace(weight=rand(8192)),
        use_combine=True,
        input_mix_weight_down_block_inject=SimpleNamespace(weight=rand(272, 8192)),
        input_mix_weight_up=SimpleNamespace(weight=rand(8192, 256)),
    )

    def projection(rows, cols):
        return SimpleNamespace(
            quant_method=projections.UnquantizedLinearMethod(), weight=rand(rows, cols), bias=None
        )

    qkvz = projection(6144, 2048)
    qkvz.quant_method = latency.Qwen4ExpLowLatencyLinearMethod()
    router = projection(256, 2048)
    router.out_dtype = None
    router.quant_method = latency.Qwen4ExpLowLatencyLinearMethod()
    shared = SimpleNamespace(gate_up_proj=projection(512, 2048), down_proj=projection(2048, 256))
    layer = SimpleNamespace(
        mlp=SimpleNamespace(
            gate=router, shared_expert=shared, shared_expert_gate=projection(1, 2048)
        ),
        attn_hyper_connection=hc,
        mlp_hyper_connection=SimpleNamespace(),
        linear_attn=SimpleNamespace(
            norm=SimpleNamespace(
                norm_before_gate=True, activation="sigmoid", eps=1e-6, weight=rand(128)
            ),
            in_proj_qkvz=qkvz,
            in_proj_ba=projection(32, 2048),
            out_proj=projection(2048, 2048),
        ),
    )
    monkeypatch.setattr(projections, "LAYER_TYPES", ("linear_attention",))
    head = projection(4096, 2048)
    head.quant_method = latency.Qwen4ExpLowLatencyEmbeddingMethod()
    language_model = SimpleNamespace(
        model=SimpleNamespace(layers=[layer], hyper_connection_mixer=SimpleNamespace()),
        logits_processor=SimpleNamespace(head_dtype=None),
        lm_head=head,
    )
    projections.install_projections(language_model)
    hidden = rand(9, 2048)
    logits = head.quant_method.apply(head, hidden[-1:])
    assert torch.equal(logits, projections.linear_cuda(hidden, head.weight)[-1:])
    # The output gate is sigmoid even though the causal convolution uses SiLU.
    norm = layer.linear_attn.norm
    unit = torch.ones_like(norm.weight)
    assert torch.equal(norm.forward(unit, torch.zeros_like(unit)), norm.weight * 0.5)

    values, gate = rand(2120, 16, 128), rand(2120, 16, 128)
    full_norm = norm.forward(values, gate)
    for n in (1, 8):
        suffix = norm.forward(values[-n:], gate[-n:])
        assert torch.equal(full_norm[-n:].view(torch.int16), suffix.view(torch.int16))

    def run(x):
        _, mixed, injection = hc.mix(x)
        return (
            mixed,
            injection,
            router.quant_method.apply(router, mixed),
            qkvz.quant_method.apply(qkvz, mixed),
        )

    rows = rand(2120, 8192)
    full = run(rows)
    tail = run(rows[-8:])
    for x, y in zip(full, tail, strict=True):
        assert torch.equal(x[-8:].view(torch.int16), y.view(torch.int16))
    assert torch.count_nonzero(tail[-1])
    qkvz.weight = torch.zeros_like(qkvz.weight)
    assert torch.count_nonzero(run(rows[-8:])[-1]) == 0


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
def test_nvfp4_suffix_matches_full_prefill():
    ops = pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton")
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import qsa_store_nvfp4_cache
    from vllm.platforms import current_platform

    from rl_engine.integrations.qwen4.qsa import install_single_split

    if not current_platform.has_device_capability(110):
        pytest.skip("vLLM uses a different NVFP4 backend below SM110")

    gen = torch.Generator(device="cuda").manual_seed(923)

    def rand(heads):
        return torch.randn(2048, heads, 256, device="cuda", dtype=torch.bfloat16, generator=gen)

    # One TP2 partition. Each cache row stores 128 bytes and 16 scale bytes.
    cache = torch.empty(16, 1, 128, 288, device="cuda", dtype=torch.uint8)
    k, v = cache.transpose(1, 2).chunk(2, dim=-1)
    positions = torch.arange(2048, device="cuda")
    for bank in (k, v):
        qsa_store_nvfp4_cache(bank, positions, rand(1))
    query, gate = rand(8), rand(8)
    table = torch.arange(16, device="cuda", dtype=torch.int32)[None]
    blocks = torch.arange(512, device="cuda", dtype=torch.int32).repeat(2048, 1)
    requests = torch.zeros(2048, device="cuda", dtype=torch.int32)
    expected = torch.empty_like(query)
    ops.qsa_nvfp4_triton(query, k, v, blocks, table, requests, positions, 4, expected, gate)
    impl = SimpleNamespace(cache_head_size=144)
    install_single_split(impl)
    assert impl.rlk_split_policy == "nvfp4_triton_single_split"
    for n in (1, 8):
        output = torch.empty_like(query[-n:])
        impl.forward(
            SimpleNamespace(indexer=SimpleNamespace(compress_ratio=4)),
            query[-n:],
            cache,
            SimpleNamespace(num_actual_tokens=n, block_table=table),
            output,
            token_to_req=requests[-n:],
            use_prefill_config=n > 1,
            output_gate=gate[-n:],
            block_indices=blocks[-n:],
            positions=positions[-n:],
        )
        assert torch.isfinite(output).all() and torch.count_nonzero(output)
        assert torch.equal(output.view(torch.int16), expected[-n:].view(torch.int16))
