# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH v4 MLA seams: trainer packed prefill == rollout chunked prefill + decode, bitwise.

The trainer seam (``strict_full.make_forward_mla``) runs two packed sequences in one forward;
the rollout seam (``full_seams._strict_mla_forward``) serves the same two requests as an extend
batch, a chunked-prefill continuation and decode steps, through its per-request caches. Every
token's attention output must carry the same bits on both sides. The GEMM, RMSNorm and top-k
kernels are replaced by row-invariant CPU references (the kernels' own invariances are covered by
their CUDA tests); what is under test is the seams' indexing: packed causal ranges vs request-local
positions, the caches, the top-k offsets and the gather.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_math as sm

H, QL, KVL, NOPE, EXTRA, VH, HEADS = 16, 8, 8, 4, 2, 4, 2
IDX_H, IDX_D, TOPK = 2, 8, 3


def _row_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # FP64 per-element products, one fixed-length reduction per output: row-invariant
    y = (x.double().unsqueeze(-2) * w.double()).sum(-1)
    return y.to(torch.bfloat16)


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


@pytest.fixture
def cpu_kernels(monkeypatch):
    monkeypatch.setattr(sm, "det_tree_linear", _row_linear)
    monkeypatch.setattr(sm, "canonical_rmsnorm", _rmsnorm)


class _Lin:
    def __init__(self, w: torch.Tensor):
        self.weight = w

    def __call__(self, x: torch.Tensor):
        return sm.strict_linear(x, self.weight), None


def _weights(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def r(*shape, s=0.3):
        return (torch.randn(*shape, generator=g) * s).to(torch.bfloat16)

    return {
        "q_a": r(QL, H),
        "q_b": r(HEADS * (NOPE + EXTRA), QL),
        "kv_a": r(KVL + EXTRA, H),
        "kv_b": r(HEADS * (NOPE + VH), KVL),
        "g": r(HEADS * VH, H),
        "o": r(H, HEADS * VH),
        "q_a_norm": (1 + r(QL, s=0.1).float()).to(torch.bfloat16),
        "kv_a_norm": (1 + r(KVL, s=0.1).float()).to(torch.bfloat16),
        "wq_b": r(IDX_H * IDX_D, QL),
        "wk": r(IDX_D, H),
        "wproj": r(IDX_H, H),
        "k_norm_w": torch.ones(IDX_D),
        "k_norm_b": torch.zeros(IDX_D),
    }


def _ns(**kw):
    return types.SimpleNamespace(**kw)


def _trainer_attn(w):
    ind = _ns(num_heads=IDX_H, head_dim=IDX_D, wq_b=_ns(weight=w["wq_b"]), wk=_ns(weight=w["wk"]),
              k_norm=_ns(weight=w["k_norm_w"], bias=w["k_norm_b"]),
              weights_proj=_ns(weight=w["wproj"]))  # fmt: skip
    return _ns(
        local_num_heads=HEADS, qk_nope_head_dim=NOPE, qk_extra_head_dim=EXTRA, v_head_dim=VH,
        kv_lora_rank=KVL, indexer=ind, index_topk=TOPK, cp_size=1, tp_group=None,
        q_a_proj=_Lin(w["q_a"]), q_b_proj=_Lin(w["q_b"]), kv_a_proj_with_mqa=_Lin(w["kv_a"]),
        kv_b_proj=_Lin(w["kv_b"]), g_proj=_Lin(w["g"]), o_proj=_Lin(w["o"]),
        q_a_layernorm=_ns(weight=w["q_a_norm"]), kv_a_layernorm=_ns(weight=w["kv_a_norm"]),
    )  # fmt: skip


def _rollout_attn(w):
    ind = _ns(n_heads=IDX_H, head_dim=IDX_D, index_topk=TOPK, wq_b=_ns(weight=w["wq_b"]),
              wk=_ns(weight=w["wk"]), weights_proj=_ns(weight=w["wproj"]),
              k_norm=_ns(weight=w["k_norm_w"], bias=w["k_norm_b"]))  # fmt: skip
    return _ns(
        num_local_heads=HEADS, qk_nope_head_dim=NOPE, qk_rope_head_dim=EXTRA, v_head_dim=VH,
        kv_lora_rank=KVL, q_lora_rank=QL, indexer=ind, layer_id=3, next_skip_topk=None,
        fused_qkv_a_proj_with_mqa=_Lin(torch.cat([w["q_a"], w["kv_a"]])),
        q_b_proj=_Lin(w["q_b"]), kv_b_proj=_Lin(w["kv_b"]), g_proj=_Lin(w["g"]),
        o_proj=_Lin(w["o"]), q_a_layernorm=_ns(weight=w["q_a_norm"]),
        kv_a_layernorm=_ns(weight=w["kv_a_norm"]),
    )  # fmt: skip


def _install_trainer_fakes(monkeypatch):
    mappings = types.ModuleType("megatron.core.tensor_parallel.mappings")
    mappings.copy_to_tensor_model_parallel_region = lambda x, group=None: x
    layers = types.ModuleType("miles_plugins.models.kimi_k3.layers")
    layers._linear = lambda module, x: module(x)[0]
    parents = ("megatron", "megatron.core", "megatron.core.tensor_parallel", "miles_plugins",
               "miles_plugins.models", "miles_plugins.models.kimi_k3")  # fmt: skip
    for name in parents:
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel.mappings", mappings)
    monkeypatch.setitem(sys.modules, "miles_plugins.models.kimi_k3.layers", layers)


_ATTN_BACKEND = _ns(req_to_token_pool=None)


def _install_forward_context(monkeypatch):
    """SGLang keeps the request table on the active attention backend (forward context), not
    on ``ForwardBatch``: the fake batch has no ``req_to_token_pool`` on purpose."""
    fc = types.ModuleType("sglang.srt.model_executor.forward_context")
    fc.has_forward_context = lambda: True
    fc.get_req_to_token_pool = lambda: _ATTN_BACKEND.req_to_token_pool
    for name in ("sglang", "sglang.srt", "sglang.srt.model_executor"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.forward_context", fc)
    # ``from pkg import mod`` reads the package attribute first: with the real SGLang loaded
    # (the image), the attribute still points at the real module, so replace it too.
    monkeypatch.setattr(
        sys.modules["sglang.srt.model_executor"], "forward_context", fc, raising=False
    )


def _batch(mode: str, slots: list[int], lens: list[int] | None, pool: torch.Tensor):
    _ATTN_BACKEND.req_to_token_pool = _ns(req_to_token=pool)
    return _ns(
        forward_mode=_ns(is_decode=lambda: mode == "decode"),
        extend_seq_lens_cpu=lens,
        req_pool_indices=torch.tensor(slots),
    )


def test_trainer_packed_equals_rollout_chunked_prefill_and_decode(cpu_kernels, monkeypatch):
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_full

    _install_trainer_fakes(monkeypatch)
    _install_forward_context(monkeypatch)
    monkeypatch.setattr(strict_full, "_active", lambda op: True)
    monkeypatch.setattr(strict_full, "_visit", lambda *a, **k: None)
    monkeypatch.setattr(full_seams, "_on", lambda seam: True)
    bumps: list[str] = []
    monkeypatch.setattr(full_seams, "_bump", bumps.append)
    monkeypatch.setattr(full_seams, "_CACHES", full_seams._RequestCaches())

    w = _weights()
    g = torch.Generator().manual_seed(7)
    la, lb = 6, 7
    xa = (torch.randn(la, H, generator=g)).to(torch.bfloat16)
    xb = (torch.randn(lb, H, generator=g)).to(torch.bfloat16)

    # trainer: both sequences packed in one THD forward
    tr = _trainer_attn(w)
    fwd = strict_full.make_forward_mla(lambda *a: pytest.fail("native ran"))
    packed = _ns(qkv_format="thd", cu_seqlens_q=torch.tensor([0, la, la + lb]))
    want = fwd(tr, torch.cat([xa, xb]).unsqueeze(1), packed).squeeze(1)

    # rollout: A prefill 3 + B chunk 4, then B chunk 3, then A decodes 3 steps
    ro = _rollout_attn(w)
    rfwd = full_seams._strict_mla_forward(ro, lambda *a, **k: pytest.fail("native ran"))
    pool = torch.zeros(4, 16, dtype=torch.int32)  # slot A = 2, slot B = 1
    got_a, got_b = [], []
    out = rfwd(torch.tensor([0, 1, 2, 0, 1, 2, 3]), torch.cat([xa[:3], xb[:4]]),
               _batch("extend", [2, 1], [3, 4], pool))  # fmt: skip
    got_a.append(out[:3])
    got_b.append(out[3:])
    got_b.append(rfwd(torch.tensor([4, 5, 6]), xb[4:], _batch("extend", [1], [3], pool)))
    for p in range(3, la):
        got_a.append(rfwd(torch.tensor([p]), xa[p : p + 1], _batch("decode", [2], None, pool)))
    got = torch.cat([torch.cat(got_a), torch.cat(got_b)])

    assert got.dtype == want.dtype == torch.bfloat16
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    # top-k is smaller than the later rows' key ranges, so selection is exercised
    assert la > TOPK and lb > TOPK
    # ledger: 5 forwards over 6 request chunks; the MLA seam's own q_a / kv_a norms (the
    # rmsnorm kernel) and stable top-k (dsa_topk_select) count under those seams too
    assert {s: bumps.count(s) for s in ("mla", "rmsnorm", "dsa_topk")} == {
        "mla": 5,
        "rmsnorm": 10,
        "dsa_topk": 6,
    }


def test_request_cache_grows_with_positions_not_context_length():
    """The cache's position axis follows the largest position seen, so a 1M-token request table
    does not allocate a 1M-wide cache per layer (row 53 OOM); growth keeps the filled prefix."""
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams

    caches = full_seams._RequestCaches()
    pool = torch.zeros(3, 1 << 20, dtype=torch.int32)
    lat, k8, ksc = caches.get(0, pool, 5, 4, 2, torch.float8_e4m3fn, torch.device("cpu"))
    assert lat.shape == (3, 1024, 4) and k8.shape == (3, 1024, 2) and ksc.shape == (3, 1024)
    lat[1, :5] = torch.arange(20, dtype=torch.bfloat16).view(5, 4)
    ksc[1, :5] = torch.arange(5, dtype=torch.float32)
    assert caches.get(0, pool, 1024, 4, 2, torch.float8_e4m3fn, torch.device("cpu"))[0] is lat
    lat2, _, ksc2 = caches.get(0, pool, 1025, 4, 2, torch.float8_e4m3fn, torch.device("cpu"))
    assert lat2.shape[1] == 2048  # max(1025, 1.5 x 1024) rounded up to 1024
    assert torch.equal(lat2[1, :5], lat[1, :5]) and torch.equal(ksc2[1, :5], ksc[1, :5])
    assert not lat2[:, 1024:].any()
    narrow = torch.zeros(3, 16, dtype=torch.int32)
    assert (
        caches.get(1, narrow, 7, 4, 2, torch.float8_e4m3fn, torch.device("cpu"))[0].shape[1] == 16
    )
    with pytest.raises(RuntimeError, match="outside the request table"):
        caches.get(1, narrow, 17, 4, 2, torch.float8_e4m3fn, torch.device("cpu"))


def test_rollout_mla_skips_dp_attention_padding(cpu_kernels, monkeypatch):
    """DP attention pads a rank's batch to a multiple of the attention TP size (row 53: one real
    token in an 8-row batch). Padding rows are no requests: the real rows keep the unpadded bits,
    in extend, decode and a decode batch relabelled as 1-token extends, and nothing is cached for
    them."""
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams

    _install_forward_context(monkeypatch)
    monkeypatch.setattr(full_seams, "_on", lambda seam: True)
    bumps: list[str] = []
    monkeypatch.setattr(full_seams, "_bump", bumps.append)
    fwd = full_seams._strict_mla_forward(
        _rollout_attn(_weights()), lambda *a, **k: pytest.fail("native ran")
    )
    x = torch.randn(10, H, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    pool = torch.zeros(4, 16, dtype=torch.int32)
    steps = [  # mode, slots, extend lengths, positions, rows of x
        ("extend", [2, 1], [3, 2], [0, 1, 2, 0, 1], slice(0, 5)),
        ("decode", [2, 1], None, [3, 2], slice(5, 7)),
        ("extend", [2, 1], [1, 1], [4, 3], slice(7, 9)),
        ("extend", [1], [1], [4], slice(9, 10)),
    ]

    def run(pad_to: int) -> list[torch.Tensor]:
        monkeypatch.setattr(full_seams, "_CACHES", full_seams._RequestCaches())
        outs = []
        for mode, slots, lens, pos, rows in steps:
            h, n = x[rows], len(pos)
            extra = -n % pad_to
            junk = torch.full((extra, H), 7.0, dtype=torch.bfloat16)
            row_pad = extra if mode == "decode" else 0
            batch = _batch(mode, slots + [0] * row_pad, lens, pool)
            batch._original_num_tokens = n
            out = fwd(torch.tensor(pos + [0] * extra), torch.cat([h, junk]), batch)
            assert out.shape[0] == n + extra and torch.isfinite(out).all()
            outs.append(out[:n])
        return outs

    layout = {**full_seams.LAYOUT, "mla_rows": 0, "mla_padding_rows": 0}
    monkeypatch.setattr(full_seams, "LAYOUT", layout)
    plain, plain_bumps = run(1), bumps.count("dsa_topk")
    assert (layout["mla_rows"], layout["mla_padding_rows"]) == (10, 0)
    padded = run(8)
    assert (layout["mla_rows"], layout["mla_padding_rows"]) == (20, 3 + 6 + 6 + 7)
    for a, b in zip(plain, padded):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert bumps.count("dsa_topk") == 2 * plain_bumps == 14  # one per real request chunk
    assert not full_seams._CACHES.layers[3][0][0].any()  # slot 0 (padding) never written

    idle = _batch("extend", [0], [8], pool)
    idle._original_num_tokens = 0
    assert full_seams._token_requests(idle, 8) == []
    short = _batch("extend", [1], [2], pool)
    short._original_num_tokens = 3
    with pytest.raises(RuntimeError, match="cover 2 of 3 real tokens"):
        full_seams._token_requests(short, 8)
