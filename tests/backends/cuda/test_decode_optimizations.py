from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from rl_engine.backends.cuda.attention.flash_attn import (
    StrictFlashAttention4Core,
    StrictFlashAttentionUnavailable,
    resolve_paged_decode_tile_mn,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@requires_cuda
@pytest.mark.parametrize("batch", [1, 4, 64])
def test_strided_linear_forward_backward_matches_contiguous(batch, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "cublaslt_nosplitk")
    from rl_engine.backends.cuda.gemm.det_gemm import DetGemmOp

    torch.manual_seed(1234)
    x = (
        torch.randn(batch, 1024, device="cuda", dtype=torch.bfloat16)[:, 512:]
        .detach()
        .requires_grad_()
    )
    w = (
        torch.randn(4096, 1024, device="cuda", dtype=torch.bfloat16)[:, 512:]
        .detach()
        .requires_grad_()
    )
    xc, wc = x.detach().contiguous().requires_grad_(), w.detach().contiguous().requires_grad_()
    op = DetGemmOp()
    result, reference = op.linear(x, w), op.linear(xc, wc)
    assert torch.equal(result, reference)
    dy = torch.randn_like(result)
    result.backward(dy)
    reference.backward(dy)
    assert torch.equal(x.grad, xc.grad)
    assert torch.equal(w.grad, wc.grad)


@requires_cuda
@pytest.mark.parametrize("batch", [1, 4, 64])
@pytest.mark.parametrize("length", [513, 4097, 7168])
@pytest.mark.parametrize("heads", [(4, 1), (8, 2), (16, 4)])
def test_small_query_tile_is_bitwise_equal_with_shuffled_pages(batch, length, heads):
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("Hopper query tile")
    torch.manual_seed(1234 + length)
    page = 16
    pages = (length + page - 1) // page
    q = torch.randn(batch, 1, heads[0], 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch * pages, page, heads[1], 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    kwargs = dict(
        page_table=torch.randperm(batch * pages, device="cuda", dtype=torch.int32).reshape(
            batch, pages
        ),
        seqused_k=torch.randint(
            max(1, length - 200), length + 1, (batch,), device="cuda", dtype=torch.int32
        ),
        max_seqlen_k=pages * page,
    )
    core = StrictFlashAttention4Core()
    assert core._paged_decode_fwd is not None
    result = core.forward_paged_bshd_with_lse(q, k, v, **kwargs)
    core._paged_decode_fwd = None
    reference = core.forward_paged_bshd_with_lse(q, k, v, **kwargs)
    assert torch.equal(result.out, reference.out)
    assert torch.equal(result.lse, reference.lse)


@requires_cuda
@pytest.mark.parametrize("batch", [1, 4, 64])
def test_captured_full_support_matches_independent_policy(batch):
    from vllm.v1.sample.ops import topk_topp_sampler as native

    from rl_engine.integrations.engines.rollout.vllm.sampling_support import (
        capture_support,
        install_capture,
    )
    from rl_engine.ops.sampling.policy import sampling_keep_mask

    torch.manual_seed(1234)
    logits = torch.randn(batch, 151936, device="cuda", dtype=torch.float32)
    p = torch.linspace(0.8, 1.0, batch, device="cuda")
    k = torch.full((batch,), logits.size(1), device="cuda", dtype=torch.int32)
    expected = sampling_keep_mask(logits, temperature=0.7, top_p=p, top_k=k)
    original = native.apply_top_k_top_p(logits.clone() / 0.7, k, p)
    install_capture()
    with capture_support(True) as support:
        result = native.apply_top_k_top_p(logits.clone() / 0.7, k, p)
    assert torch.equal(result, original)
    assert torch.equal(support["mask"], expected)
    with capture_support(False) as disabled:
        native.apply_top_k_top_p(logits.clone(), k, p)
    assert not disabled


@pytest.fixture
def paged_core(monkeypatch):
    def public_without_out(
        q,
        k,
        v,
        *,
        page_table,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        causal,
        num_splits,
        pack_gqa,
        deterministic,
        return_lse,
    ):
        assert return_lse and num_splits == 1
        lse = torch.full((q.size(0), q.size(2), q.size(1)), 2, dtype=torch.float32)
        return q + 1, lse

    core = StrictFlashAttention4Core(
        _op=public_without_out,
        _paged_op=public_without_out,
        _device_capability=(9, 0),
    )
    monkeypatch.setattr(core, "_validate_paged_bshd_inputs", lambda *_args, **_kwargs: None)
    return core


def test_packed_support_follows_the_varlen_api(paged_core):
    from rl_engine.backends.cuda.attention.strict_runtime import StrictCUDAAttentionRuntime

    dense_only = StrictFlashAttention4Core(_op=paged_core._op, _device_capability=(9, 0))
    assert not StrictCUDAAttentionRuntime(core=dense_only).supports_packed
    assert StrictCUDAAttentionRuntime(core=paged_core).supports_packed


@pytest.mark.parametrize("route", ["public", "public_kwargs", "decode"])
@pytest.mark.parametrize("writes_out", [True, False])
def test_paged_attention_requires_out_pointer_only_if_forwarded(paged_core, route, writes_out):
    public_without_out = paged_core._paged_op

    def public_accepts_out(q, k, v, *, out=None, **kwargs):
        result, lse = public_without_out(q, k, v, **kwargs)
        return (out.copy_(result) if writes_out else result), lse

    def public_accepts_kwargs(q, k, v, **kwargs):
        assert "out" in kwargs
        return public_accepts_out(q, k, v, **kwargs)

    def private_decode(q, k, v, *, out=None, tile_mn, **kwargs):
        assert tile_mn == (64, 128)
        assert "deterministic" not in kwargs
        result, lse = public_accepts_out(q, k, v, out=out, deterministic=True, **kwargs)
        return result, lse, None

    if route == "decode":
        paged_core._paged_decode_fwd = private_decode
    else:
        paged_core._paged_op = public_accepts_out if route == "public" else public_accepts_kwargs
    q = torch.ones(1, 1, 4, 128, dtype=torch.bfloat16)
    cache = torch.ones(1, 16, 1, 128, dtype=q.dtype)
    out = torch.zeros_like(q)
    kwargs = dict(
        page_table=torch.tensor([[0]], dtype=torch.int32),
        seqused_k=torch.tensor([16], dtype=torch.int32),
        max_seqlen_k=16,
        out=out,
    )
    if writes_out:
        result = paged_core.forward_paged_bshd_with_lse(q, cache, cache, **kwargs)
        assert result.out is out
        assert result.provenance["output_buffer_reused"] is True
        torch.testing.assert_close(out, q + 1)
        torch.testing.assert_close(result.lse, torch.full((1, 4, 1), 2.0))
    else:
        with pytest.raises(StrictFlashAttentionUnavailable, match="requested output buffer"):
            paged_core.forward_paged_bshd_with_lse(q, cache, cache, **kwargs)
        assert torch.count_nonzero(out) == 0


@pytest.mark.parametrize("provide_out", [True, False])
def test_paged_attention_accepts_public_op_without_out(paged_core, provide_out):
    q = torch.ones(1, 2, 2, 64, dtype=torch.bfloat16)
    cache = torch.ones(1, 16, 1, 64, dtype=q.dtype)
    out = torch.zeros_like(q) if provide_out else None
    result = paged_core.forward_paged_bshd_with_lse(
        q,
        cache,
        cache,
        page_table=torch.tensor([[0]], dtype=torch.int32),
        seqused_k=torch.tensor([16], dtype=torch.int32),
        max_seqlen_k=16,
        out=out,
    )
    if provide_out:
        assert result.out is out
    assert result.provenance["output_buffer_reused"] is False
    torch.testing.assert_close(result.out, q + 1)
    torch.testing.assert_close(result.lse, torch.full((1, 2, 2), 2.0))


def _paged_call(core, q, *, length=16, out=None):
    cache = torch.ones(1, 16, 1, 128, dtype=q.dtype)
    return core.forward_paged_bshd_with_lse(
        q,
        cache,
        cache,
        page_table=torch.tensor([[0]], dtype=torch.int32),
        seqused_k=torch.tensor([length], dtype=torch.int32),
        max_seqlen_k=length,
        out=out,
    )


def test_equal_paged_calls_are_prepared_once(paged_core, monkeypatch):
    prepared = []
    prepare = paged_core._prepare_paged_call

    def counted(*args, **kwargs):
        prepared.append(kwargs["max_seqlen_k"])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(paged_core, "_prepare_paged_call", counted)
    first, second = torch.ones(2, 1, 1, 4, 128, dtype=torch.bfloat16)
    assert torch.equal(_paged_call(paged_core, first).out, first + 1)
    result = _paged_call(paged_core, second * 3)
    assert torch.equal(result.out, second * 3 + 1)
    assert prepared == [16]

    shorter = _paged_call(paged_core, first, length=8)
    assert prepared == [16, 8]
    assert shorter.provenance is not result.provenance
    with pytest.raises(ValueError, match="out must have the same shape"):
        _paged_call(paged_core, first, length=8, out=torch.zeros(1, 1, 4, 64, dtype=torch.bfloat16))


def test_rejected_paged_result_is_checked_again(paged_core):
    accepted = paged_core._paged_op

    def wrong_lse(q, k, v, **kwargs):
        result, lse = accepted(q, k, v, **kwargs)
        return result, lse.to(torch.float64)

    paged_core._paged_op = wrong_lse
    q = torch.ones(1, 1, 4, 128, dtype=torch.bfloat16)
    for _attempt in range(2):
        with pytest.raises(StrictFlashAttentionUnavailable, match="incompatible output dtype"):
            _paged_call(paged_core, q)


@pytest.mark.parametrize("dense", [True, False])
def test_runtime_lets_the_kernel_write_a_dense_output(paged_core, monkeypatch, dense):
    from rl_engine.backends.cuda.attention.strict_runtime import StrictCUDAAttentionRuntime

    destinations = []

    def writes_out(q, k, v, *, out=None, **kwargs):
        destinations.append(out.data_ptr())
        return out.copy_(q + 1), torch.zeros(q.size(0), q.size(2), 1)

    paged_core._paged_op = writes_out
    monkeypatch.setattr(StrictCUDAAttentionRuntime, "_require_nvidia_cuda", lambda *_args: None)
    runtime = StrictCUDAAttentionRuntime(core=paged_core, communication=object())
    q = torch.randn(3, 4, 1, 128, dtype=torch.bfloat16)
    cache = torch.ones(1, 16, 1, 128, dtype=q.dtype)
    storage = torch.zeros(3, 4, 2, 128, dtype=q.dtype)
    out = torch.zeros_like(q) if dense else storage[:, :, :1]
    result = runtime.forward_paged_with_lse(
        q,
        cache,
        cache,
        page_table=torch.zeros(3, 1, dtype=torch.int32),
        seqused_k=torch.full((3,), 16, dtype=torch.int32),
        max_seqlen_k=16,
        scale=None,
        out=out,
    )
    assert result.out is out
    assert torch.equal(out, q + 1)
    assert (destinations == [out.data_ptr()]) is dense
    if not dense:
        assert not storage[:, :, 1:].any()


def _mock_fa4_config_module(*, reject_sm120_paged: bool = False):
    @dataclass(frozen=True)
    class FakeFwdConfig:
        device_capacity: int
        tile_m: int
        tile_n: int
        use_swapab: bool = False

    def fake_select(inputs):
        cap = inputs.device_arch // 10
        if (
            cap == 10
            and not inputs.causal
            and inputs.max_seqlen_q == 1
            and inputs.requested_use_swapab is not False
            and inputs.requested_tile_m is None
            and inputs.requested_tile_n is None
        ):
            return FakeFwdConfig(cap, 4, 256, use_swapab=True)
        if cap == 9:
            default_m = 192 if inputs.head_dim <= 64 else 128
            default_n = 80 if inputs.head_dim == 256 else 128
        elif cap == 10:
            default_m = 128
            default_n = 128
        elif cap == 12:
            # Matches real flash_attn_4-4.0.0b43 SM120 defaults:
            # hd > 64 -> (64, 64); hd <= 64 causal -> (64, 128); non-causal -> (128, 64).
            if inputs.head_dim > 64:
                default_m, default_n = 64, 64
            elif inputs.causal:
                default_m, default_n = 64, 128
            else:
                default_m, default_n = 128, 64
        else:
            raise ValueError(f"unsupported arch {inputs.device_arch}")
        tile_m = inputs.requested_tile_m or default_m
        tile_n = inputs.requested_tile_n or default_n
        if cap == 10 and tile_m != 128:
            raise ValueError("SM100 forward requires tile_m=128")
        return FakeFwdConfig(cap, tile_m, tile_n, use_swapab=False)

    def fake_validate(config, inputs):
        if inputs.device_arch // 10 == 10 and config.tile_m != 128:
            raise ValueError("SM100 forward requires tile_m=128")
        if reject_sm120_paged and inputs.device_arch // 10 == 12 and inputs.page_size is not None:
            raise ValueError("SM120 forward does not support paged KV")

    return SimpleNamespace(
        select_fwd_config=fake_select,
        validate_fwd_config=fake_validate,
    )


@pytest.mark.parametrize(
    ("capability", "head_dim", "expected"),
    [
        ((9, 0), 64, (64, 128)),
        ((9, 0), 128, (64, 128)),
        ((9, 0), 256, (64, 80)),
        ((10, 0), 64, (128, 128)),
        ((10, 0), 128, (128, 128)),
        ((10, 0), 256, (128, 128)),
        ((10, 3), 128, (128, 128)),
        ((12, 0), 64, (64, 128)),
        ((12, 0), 128, None),
        ((12, 0), 256, None),
    ],
)
def test_resolve_paged_decode_tile_mn_matrix(capability, head_dim, expected):
    config_module = _mock_fa4_config_module()
    resolved = resolve_paged_decode_tile_mn(
        q_heads=14,
        kv_heads=2,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        page_size=16,
        capability=capability,
        config_module=config_module,
    )
    assert resolved == expected
    if capability[0] == 12 and head_dim > 64:
        # Paged default is already (64, 64), matching dense causal tile_n=64 without overriding.
        paged_default = config_module.select_fwd_config(
            SimpleNamespace(
                device_arch=120,
                head_dim=head_dim,
                causal=False,
                page_size=16,
                max_seqlen_q=1,
                requested_use_swapab=None,
                requested_tile_m=None,
                requested_tile_n=None,
            )
        )
        assert (paged_default.tile_m, paged_default.tile_n) == (64, 64)


def test_resolve_paged_decode_tile_mn_degrades_safely_on_b38_sm120_refusal():
    config_module = _mock_fa4_config_module(reject_sm120_paged=True)
    assert (
        resolve_paged_decode_tile_mn(
            q_heads=14,
            kv_heads=2,
            head_dim=64,
            dtype=torch.bfloat16,
            page_size=16,
            capability=(12, 0),
            config_module=config_module,
        )
        is None
    )


@pytest.mark.parametrize(
    ("capability", "head_dim", "q_heads", "kv_heads", "expected_tile"),
    [
        ((12, 0), 64, 16, 4, (64, 128)),
        ((12, 0), 128, 14, 2, None),
        ((12, 0), 128, 4, 4, None),
        ((9, 0), 256, 8, 2, (64, 80)),
        ((10, 0), 128, 16, 4, (128, 128)),
    ],
)
def test_paged_decode_forwards_resolved_tile_mn_across_architectures(
    monkeypatch, capability, head_dim, q_heads, kv_heads, expected_tile
):
    recorded = []

    def public_op(
        q,
        k,
        v,
        *,
        page_table=None,
        seqused_k=None,
        max_seqlen_k=None,
        softmax_scale=None,
        causal=False,
        num_splits=1,
        pack_gqa=False,
        deterministic=True,
        return_lse=True,
        **kwargs,
    ):
        del (
            page_table,
            seqused_k,
            max_seqlen_k,
            softmax_scale,
            causal,
            num_splits,
            pack_gqa,
            deterministic,
            return_lse,
            kwargs,
        )
        lse = torch.zeros((q.size(0), q.size(2), q.size(1)), dtype=torch.float32)
        return q, lse

    def private_decode(q, k, v, *, tile_mn, **kwargs):
        recorded.append(tile_mn)
        lse = torch.ones((q.size(0), q.size(2), q.size(1)), dtype=torch.float32)
        return q + 2, lse, None

    core = StrictFlashAttention4Core(
        _op=public_op,
        _paged_op=public_op,
        _config_module=_mock_fa4_config_module(),
        _device_capability=capability,
    )
    core._paged_decode_fwd = private_decode
    monkeypatch.setattr(core, "_validate_paged_bshd_inputs", lambda *_args, **_kwargs: None)

    q = torch.ones(1, 1, q_heads, head_dim, dtype=torch.bfloat16)
    cache = torch.ones(1, 16, kv_heads, head_dim, dtype=torch.bfloat16)
    result = core.forward_paged_bshd_with_lse(
        q,
        cache,
        cache,
        page_table=torch.tensor([[0]], dtype=torch.int32),
        seqused_k=torch.tensor([16], dtype=torch.int32),
        max_seqlen_k=16,
    )
    if expected_tile is None:
        assert recorded == []
        assert result.provenance["query_tile_m"] == "library_default"
        assert result.provenance["paged_tile_mn"] == "library_default"
    else:
        assert recorded == [expected_tile]
        assert result.provenance["query_tile_m"] == expected_tile[0]
        assert result.provenance["paged_tile_mn"] == list(expected_tile)


def test_paged_decode_cpu_tensor_skips_cuda_capability_query(monkeypatch):
    def public_op(
        q,
        k,
        v,
        *,
        page_table=None,
        seqused_k=None,
        max_seqlen_k=None,
        softmax_scale=None,
        causal=False,
        num_splits=1,
        pack_gqa=False,
        deterministic=True,
        return_lse=True,
        **_kwargs,
    ):
        return q, torch.zeros((q.size(0), q.size(2), q.size(1)), dtype=torch.float32)

    def fail_capability(*_args, **_kwargs):
        raise AssertionError("CPU tensors must not query torch.cuda.get_device_capability")

    monkeypatch.setattr(torch.cuda, "get_device_capability", fail_capability)
    core = StrictFlashAttention4Core(
        _op=public_op,
        _paged_op=public_op,
        _config_module=_mock_fa4_config_module(),
    )
    core._paged_decode_fwd = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("CPU default route should not invoke private decode")
    )
    monkeypatch.setattr(core, "_validate_paged_bshd_inputs", lambda *_args, **_kwargs: None)
    q = torch.ones(1, 1, 4, 64, dtype=torch.bfloat16)
    cache = torch.ones(1, 16, 1, 64, dtype=torch.bfloat16)
    result = core.forward_paged_bshd_with_lse(
        q,
        cache,
        cache,
        page_table=torch.tensor([[0]], dtype=torch.int32),
        seqused_k=torch.tensor([16], dtype=torch.int32),
        max_seqlen_k=16,
    )
    assert result.provenance["paged_tile_mn"] == "library_default"


@requires_cuda
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("heads", [(4, 4), (4, 1), (14, 2)])
def test_paged_decode_matches_dense_across_head_dims_and_gqa_ratios(head_dim, heads):
    core = StrictFlashAttention4Core()
    if core._paged_op is None:
        pytest.skip("FA4 paged op unavailable")
    q_heads, kv_heads = heads
    torch.manual_seed(2026 + head_dim + q_heads)
    page_size = 16
    length = 65
    pages = (length + page_size - 1) // page_size
    q_full = torch.randn(1, length, q_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    q = q_full[:, -1:, ...].contiguous()
    k_pages = torch.randn(pages, page_size, kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    v_pages = torch.randn_like(k_pages)
    page_table = torch.arange(pages, device="cuda", dtype=torch.int32).unsqueeze(0)
    seqused = torch.tensor([length], device="cuda", dtype=torch.int32)
    try:
        paged = core.forward_paged_bshd_with_lse(
            q,
            k_pages,
            v_pages,
            page_table=page_table,
            seqused_k=seqused,
            max_seqlen_k=length,
        )
    except (StrictFlashAttentionUnavailable, ValueError) as exc:
        pytest.skip(f"FA4 paged decode unsupported on this GPU: {exc}")
    k_dense = k_pages.reshape(1, pages * page_size, kv_heads, head_dim)[:, :length].contiguous()
    v_dense = v_pages.reshape(1, pages * page_size, kv_heads, head_dim)[:, :length].contiguous()
    positions = torch.arange(length, device="cuda", dtype=torch.int64).expand(1, -1)
    dense = core.forward_bshd_with_lse(
        q_full,
        k_dense,
        v_dense,
        causal=True,
        query_position_ids=positions,
        key_position_ids=positions,
    )
    assert torch.equal(paged.out, dense.out[:, -1:])
    assert torch.equal(paged.lse, dense.lse[:, :, -1:])
