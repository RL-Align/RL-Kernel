# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 39: the strict wrappers behind Miles' Kimi-K3.1 Megatron signatures (CUDA).

Each wrapper is checked against a mirror of the Miles function it replaces (Miles revision
e48b55133a, ``miles_plugins/models/kimi_k3/ops.py``, ``miles/kernels/attention/dsa/topk.py``,
``miles/backends/training_utils/loss/hub/math_utils.py``) at Kimi-K3.1 shapes: same
semantics within rounding, plus the strict properties Miles' versions do not promise --
bitwise run-to-run determinism and row/batch invariance. Readback must count every visit.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_env as env
from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_ops
from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.readback import Readback

pytestmark = pytest.mark.ws1


def _ext_has(*names: str) -> bool:
    try:
        from rl_engine.backends.extension import _C, _EXT_AVAILABLE
    except ImportError:
        return False
    return bool(_EXT_AVAILABLE) and all(hasattr(_C, n) for n in names)


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="needs NVIDIA CUDA"
)


@pytest.fixture
def rb(tmp_path):
    return Readback("trainer", mode="strict", backends=env.backend_names({}), out_dir=tmp_path)


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


# ----------------------------------------------------------------- Miles mirrors
def miles_situ_and_mul(x, beta=4.0, linear_beta=25.0):
    gate, linear = torch.chunk(x.float(), 2, dim=-1)
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    linear = linear_beta * torch.tanh(linear / linear_beta)
    return (gate * linear).to(x.dtype)


class MilesKimiRMSNorm(torch.nn.Module):
    def __init__(self, hidden, eps, dtype=torch.bfloat16):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden, device="cuda", dtype=dtype))
        self.eps = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        normalized = hidden_states.float()
        normalized = normalized * torch.rsqrt(
            normalized.square().mean(dim=-1, keepdim=True) + self.eps
        )
        return self.weight * normalized.to(input_dtype)


def miles_attn_res_aggregate(prefix_sum, block_residual, score_proj, score_norm, output_norm):
    rows = torch.cat((block_residual, prefix_sum.unsqueeze(-2)), dim=-2)
    rows_float = rows.float()
    normalized = rows_float * torch.rsqrt(
        rows_float.square().mean(dim=-1, keepdim=True) + score_norm.eps
    )
    score_weight = score_norm.weight.float() * score_proj.weight.squeeze(0).float()
    scores = (normalized * score_weight).sum(dim=-1)
    probabilities = torch.softmax(scores, dim=-1)
    mixed = (probabilities.unsqueeze(-1) * rows_float).sum(dim=-2).to(rows.dtype)
    return output_norm(mixed)


def miles_torch_dsa_topk(logits, topk, row_starts=None, row_ends=None):
    k = min(topk, logits.shape[-1])
    score, indices = torch.topk(logits, k, dim=-1)
    indices = indices.to(torch.int32).masked_fill(score == -torch.inf, -1)
    if k < topk:
        indices = torch.cat(
            [indices, indices.new_full((*indices.shape[:-1], topk - k), -1)], dim=-1
        )
    return indices


def miles_compute_log_probs(logits, tokens):
    return torch.log_softmax(logits.float(), dim=-1).gather(-1, tokens.unsqueeze(-1))


# ----------------------------------------------------------------- SiTU-GLU
@requires_cuda
@pytest.mark.skipif(not _ext_has("situ_glu_fwd"), reason="rl_engine._C without situ_glu")
def test_situ_and_mul_matches_miles_and_is_row_invariant(rb):
    fn = strict_ops.make_situ_and_mul("cuda", rb)
    x = (torch.randn(1024, 2 * 3072, device="cuda", generator=_gen()) * 3).bfloat16()
    x.requires_grad_()
    out = fn(x)
    ref = miles_situ_and_mul(x.detach())
    torch.testing.assert_close(out.float(), ref.float(), rtol=1.6e-2, atol=1e-2)
    assert torch.equal(fn(x.detach()), out.detach())
    assert torch.equal(fn(x.detach()[37:301]), out.detach()[37:301])
    out.float().sum().backward()
    assert torch.isfinite(x.grad.float()).all()
    empty = fn(x.detach()[:0])
    assert empty.shape == (0, 3072)
    assert rb.snapshot()["ops"]["situ_glu"]["visits"] == 3


# ----------------------------------------------------------------- AttnRes
@requires_cuda
@pytest.mark.skipif(not _ext_has("attn_res_fwd"), reason="rl_engine._C without attn_res")
def test_attn_res_aggregate_matches_miles_and_is_row_invariant(rb):
    hidden, k, tokens = 7168, 2, 512
    fn = strict_ops.make_attn_res_aggregate("cuda", rb)
    g = _gen(1)
    prefix = (
        (torch.randn(tokens, 1, hidden, device="cuda", generator=g)).bfloat16().requires_grad_()
    )
    block = (
        (torch.randn(tokens, 1, k, hidden, device="cuda", generator=g)).bfloat16().requires_grad_()
    )
    score_norm = MilesKimiRMSNorm(hidden, 1e-5)
    with torch.no_grad():
        score_norm.weight.copy_(1 + 0.1 * torch.randn(hidden, device="cuda", generator=g))
    score_proj = torch.nn.Linear(hidden, 1, bias=False, device="cuda", dtype=torch.bfloat16)
    out = fn(prefix, block, score_proj, score_norm, torch.nn.Identity())
    ref = miles_attn_res_aggregate(
        prefix.detach(), block.detach(), score_proj, score_norm, torch.nn.Identity()
    )
    assert out.shape == ref.shape == (tokens, 1, hidden)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1.6e-2, atol=2e-2)
    sub = fn(
        prefix.detach()[100:200],
        block.detach()[100:200],
        score_proj,
        score_norm,
        torch.nn.Identity(),
    )
    assert torch.equal(sub, out.detach()[100:200])
    out.float().square().sum().backward()
    assert torch.isfinite(prefix.grad.float()).all() and torch.isfinite(block.grad.float()).all()
    assert (
        score_proj.weight.grad is not None and torch.isfinite(score_proj.weight.grad.float()).all()
    )
    with pytest.raises(strict_ops.StrictBindingError):
        fn(prefix.detach(), block.detach()[:, :, :0], score_proj, score_norm, torch.nn.Identity())


# ----------------------------------------------------------------- RMSNorm
@requires_cuda
@pytest.mark.skipif(not _ext_has("rmsnorm_forward", "rmsnorm_backward_dx"), reason="no rmsnorm")
def test_rmsnorm_forward_matches_miles_and_has_fixed_order_dw(rb):
    norm = MilesKimiRMSNorm(1536, 1e-5)
    with torch.no_grad():
        norm.weight.copy_(1 + 0.1 * torch.randn(1536, device="cuda", generator=_gen(2)))
    forward = strict_ops.make_rms_norm_forward("canonical", rb, te=False)
    x = torch.randn(2048, 1, 1536, device="cuda", generator=_gen(3)).bfloat16().requires_grad_()
    out = forward(norm, x)
    torch.testing.assert_close(out.float(), norm(x.detach()).float(), rtol=1.6e-2, atol=1e-2)
    assert torch.equal(forward(norm, x.detach()[5:77]), out.detach()[5:77])
    dy = torch.randn_like(out)
    out.backward(dy)
    dw1 = norm.weight.grad.clone()
    norm.weight.grad = None
    forward(norm, x.detach()).backward(dy)
    assert torch.equal(dw1, norm.weight.grad)
    assert rb.snapshot()["ops"]["rmsnorm"]["visits"] == 3


# ----------------------------------------------------------------- DSA top-k
@requires_cuda
@pytest.mark.skipif(
    not _ext_has("stable_topk_per_row_out"), reason="rl_engine._C without stable_topk"
)
def test_dsa_topk_selects_miles_set_with_global_columns(rb):
    topk, seqlens = 2048, (3072, 1024)
    total = sum(seqlens)
    starts, ends = [], []
    offset = 0
    for n in seqlens:
        for t in range(n):
            starts.append(offset)
            ends.append(offset + t + 1)
        offset += n
    row_starts = torch.tensor(starts, device="cuda", dtype=torch.int32)
    row_ends = torch.tensor(ends, device="cuda", dtype=torch.int32)
    logits = torch.randn(total, total, device="cuda", generator=_gen(4))
    cols = torch.arange(total, device="cuda")
    outside = (cols[None] < row_starts[:, None]) | (cols[None] >= row_ends[:, None])
    logits = logits.masked_fill(outside, float("-inf"))
    fn = strict_ops.make_dsa_topk_fn("cuda", rb)
    got = fn(logits, topk, row_starts, row_ends)
    ref = miles_torch_dsa_topk(logits, topk, row_starts, row_ends)
    assert got.dtype == torch.int32 and got.shape == ref.shape == (total, topk)
    for row in (0, 1, 2047, 2048, 2049, 3071, 3072, 3500, total - 1):
        a = set(got[row].tolist()) - {-1}
        b = set(ref[row].tolist()) - {-1}
        assert a == b, row
        assert (got[row] == -1).sum() == (ref[row] == -1).sum()
    assert int((got >= 0).sum(1).max()) == topk  # rows past 2048 keys really evict
    sub = fn(logits[3000:3200], topk, row_starts[3000:3200], row_ends[3000:3200])
    assert torch.equal(sub, got[3000:3200])
    with pytest.raises(strict_ops.StrictBindingError):
        fn(logits.bfloat16(), topk, row_starts, row_ends)
    with pytest.raises(strict_ops.StrictBindingError):
        fn(logits, topk)


# ----------------------------------------------------------------- selected logp
@requires_cuda
@pytest.mark.skipif(
    not _ext_has("deterministic_logp_tile_stats", "deterministic_logp_backward"),
    reason="rl_engine._C without the WS2 logp kernels",
)
def test_compute_log_probs_matches_miles_and_is_invariant(rb):
    vocab = 163840
    fn = strict_ops.make_compute_log_probs(
        "cuda", rb, num_vocab_tiles=env.ARITH_PARAMS["v1"]["logp_num_vocab_tiles"]
    )
    g = _gen(5)
    logits = (torch.randn(257, vocab, device="cuda", generator=g) * 4).requires_grad_()
    tokens = torch.randint(0, vocab, (257,), device="cuda", generator=g)
    out = fn(logits, tokens, None)
    assert out.shape == (257, 1)
    ref = miles_compute_log_probs(logits.detach(), tokens)
    torch.testing.assert_close(out.detach(), ref, rtol=1e-5, atol=1e-4)
    assert torch.equal(fn(logits.detach(), tokens, None), out.detach())
    assert torch.equal(fn(logits.detach()[9:40], tokens[9:40], None), out.detach()[9:40])
    out.sum().backward()
    ref_logits = logits.detach().clone().requires_grad_()
    miles_compute_log_probs(ref_logits, tokens).sum().backward()
    torch.testing.assert_close(logits.grad, ref_logits.grad, rtol=1e-4, atol=1e-6)
    with pytest.raises(strict_ops.StrictBindingError):
        fn(logits.detach(), tokens, None, true_on_policy_mode=True)
    with pytest.raises(strict_ops.StrictBindingError):
        fn(logits.detach(), tokens, None, sampling_mask=torch.ones_like(logits, dtype=torch.bool))


def miles_selected_log_probs_and_entropy(logits, ids, vocab, temperature=1.0):
    """Miles' score-centering scoring at TP 1: true-vocabulary log-softmax, ``-1`` ids give 0."""
    z = logits.float()[:, :vocab] / temperature
    logp = torch.log_softmax(z, dim=-1)
    out = torch.where(ids >= 0, logp.gather(-1, ids.clamp_min(0)), 0.0)
    entropy = -(logp.exp() * logp).sum(-1)
    return out, entropy


@requires_cuda
@pytest.mark.skipif(
    not _ext_has("deterministic_logp_tile_stats", "deterministic_logp_backward"),
    reason="rl_engine._C without the WS2 logp kernels",
)
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_score_centering_selected_logp_matches_miles_and_is_invariant(rb, temperature):
    """--loss-type score_centering at K3.1 shapes: sampled token + top-128 candidates."""
    width = 163840
    vocab = width - 77  # a true vocabulary smaller than the padded one
    fn = strict_ops.make_selected_log_probs_and_entropy(
        "cuda", rb, num_vocab_tiles=env.ARITH_PARAMS["v1"]["logp_num_vocab_tiles"]
    )
    g = _gen(11)
    rows = 300
    logits = (torch.randn(rows, width, device="cuda", generator=g) * 4).requires_grad_()
    base = torch.randint(0, vocab, (rows, 1), device="cuda", generator=g)
    ids = (base + torch.arange(129, device="cuda") * 1283) % vocab
    ids[:40, 100:] = -1  # fewer candidates than K
    out, entropy = fn(logits, ids, vocab_size=vocab, temperature=temperature, chunk_size=512)
    assert out.shape == (rows, 129) and entropy.shape == (rows,)
    ref, ref_entropy = miles_selected_log_probs_and_entropy(
        logits.detach(), ids, vocab, temperature
    )
    torch.testing.assert_close(out.detach(), ref, rtol=1e-5, atol=1e-4)
    assert bool((out.detach()[:40, 100:] == 0).all())
    # bitwise: run to run, chunking and sub-batch rows
    again = fn(logits.detach(), ids, vocab_size=vocab, temperature=temperature, chunk_size=512)[0]
    assert torch.equal(again, out.detach())
    chunked = fn(logits.detach(), ids, vocab_size=vocab, temperature=temperature, chunk_size=64)[0]
    assert torch.equal(chunked, out.detach())
    part = fn(logits.detach()[17:90], ids[17:90], vocab_size=vocab, temperature=temperature)[0]
    assert torch.equal(part, out.detach()[17:90])
    # backward: Miles' gradient within rounding, bitwise reproducible, nothing on padding
    weights = torch.randn(rows, 129, device="cuda", generator=g)
    (out * weights).sum().backward()
    grad = logits.grad.clone()
    ref_logits = logits.detach().clone().requires_grad_()
    ref2, _ = miles_selected_log_probs_and_entropy(ref_logits, ids, vocab, temperature)
    (ref2 * weights).sum().backward()
    torch.testing.assert_close(grad[:, :vocab], ref_logits.grad[:, :vocab], rtol=1e-4, atol=1e-6)
    assert bool((grad[:, vocab:] == 0).all())
    logits.grad = None
    out2 = fn(logits, ids, vocab_size=vocab, temperature=temperature, chunk_size=512)[0]
    (out2 * weights).sum().backward()
    assert torch.equal(logits.grad, grad)
    # entropy path (Miles: observed entropy of the same true-vocabulary distribution)
    _, ent = fn(logits.detach(), ids, vocab_size=vocab, temperature=temperature, with_entropy=True)
    torch.testing.assert_close(ent, ref_entropy, rtol=1e-5, atol=1e-4)
    # BF16 logits as the score-centering forward hands them (fp32_output off)
    bf = logits.detach().bfloat16()
    out_bf = fn(bf, ids, vocab_size=vocab, temperature=temperature)[0]
    ref_bf, _ = miles_selected_log_probs_and_entropy(bf, ids, vocab, temperature)
    torch.testing.assert_close(out_bf, ref_bf, rtol=1e-5, atol=1e-4)
    # fail closed / Miles' own argument checks
    with pytest.raises(strict_ops.StrictBindingError):
        fn(logits.detach(), ids, vocab_size=vocab, sampling_support=True)
    with pytest.raises(strict_ops.StrictBindingError):
        fn(logits.detach().double(), ids, vocab_size=vocab)
    with pytest.raises(ValueError):
        fn(logits.detach(), ids.clamp_max(vocab - 1) + 77, vocab_size=vocab)
    snap = rb.snapshot()
    assert snap["ops"]["logp"]["entries"]["selected_log_probs_and_entropy"]["cuda"] >= 7


# ----------------------------------------------------------------- KDA
@requires_cuda
@pytest.mark.skipif(not _ext_has("kda_recurrent_fwd"), reason="rl_engine._C without KDA")
def test_kda_recurrence_matches_reference_and_isolates_sequences(rb):
    from rl_engine.contracts.operators.kda import KDAContract
    from rl_engine.reference.linear_attn.kda import kda_sequence_reference

    heads, dim, seqlens = 4, 128, (96, 64)
    total = sum(seqlens)
    g = _gen(6)

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()

    q, k, v = rnd(1, total, heads, dim), rnd(1, total, heads, dim), rnd(1, total, heads, dim)
    beta_logits, decay = rnd(1, total, heads), rnd(1, total, heads * dim)
    A_log = torch.randn(heads, device="cuda", generator=g) * 0.1
    dt_bias = torch.randn(heads * dim, device="cuda", generator=g) * 0.1
    cu = torch.tensor([0, seqlens[0], total], device="cuda", dtype=torch.int32)
    fn = strict_ops.make_kda_recurrence("cuda", rb)
    q.requires_grad_()
    out = fn(
        q,
        k,
        v,
        beta_logits,
        decay,
        A_log,
        dt_bias,
        gate_lower_bound=-5.0,
        cu_seqlens=cu,
        cp_context=None,
    )
    assert out.shape == (1, total, heads, dim)
    contract = KDAContract(
        num_heads=heads, num_v_heads=heads, head_k_dim=dim, head_v_dim=dim, lower_bound=-5.0
    )
    ref, _ = kda_sequence_reference(
        q[0].detach(), k[0], v[0], decay[0].reshape(total, heads, dim), beta_logits[0],
        A_log, dt_bias, cu.cpu(), contract,
    )  # fmt: skip
    torch.testing.assert_close(out[0].float(), ref.float(), rtol=3e-2, atol=3e-2)
    tail = slice(seqlens[0], None)
    second = fn(
        q.detach()[:, tail], k[:, tail], v[:, tail], beta_logits[:, tail], decay[:, tail],
        A_log, dt_bias, gate_lower_bound=-5.0,
        cu_seqlens=torch.tensor([0, seqlens[1]], device="cuda", dtype=torch.int32),
        cp_context=None,
    )  # fmt: skip
    assert torch.equal(second[0], out.detach()[0, seqlens[0] :])
    out.float().sum().backward()
    assert torch.isfinite(q.grad.float()).all()
    with pytest.raises(strict_ops.StrictBindingError):
        fn(q.detach(), k, v, beta_logits, decay, A_log, dt_bias, gate_lower_bound=-5.0,
           cu_seqlens=cu, cp_context=object())  # fmt: skip
    assert rb.snapshot()["ops"]["kda"]["visits"] == 2
