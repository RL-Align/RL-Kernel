# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #642 Task 46: the Qwen3.6 SGLang rollout adapter on stand-in modules (CPU).

The stand-ins carry the class names, attribute names and call order of SGLang's Qwen3.5-MoE
path (``sglang-miles``; see ``docs/integrations/engines/rollout/sglang/qwen3-5-moe.md``), with
small numerics. SGLang itself is not a CI dependency; the GPU evidence on SGLang's own model is
``tools/validation/models/qwen3_5_moe_sglang_rollout.py``.
"""

from __future__ import annotations

import contextlib
import json
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.engines.rollout.sglang import logprob_capture as lc
from rl_engine.integrations.engines.rollout.sglang import qwen3_5_moe as adapter
from rl_engine.integrations.engines.rollout.sglang import srt_plugin as plugin
from rl_engine.reference.rope.qwen3_6_partial_rope import NativeQwen3_6PartialRoPEOp

HIDDEN = 32
HEADS, KV_HEADS, HEAD = 2, 1, 256
EXPERTS = 4
VOCAB = 64
DIGEST = "f" * 64
REAL_IDENTITY = adapter.sglang_identity
REAL_GDN_OPS = adapter.GDN_OPS  # rl_engine.ops.linear_attn where importable (Tasks 21-23)


@pytest.fixture(autouse=True)
def _validated_sglang(monkeypatch):
    """The stand-ins run as if a validated SGLang were installed (CI has none)."""

    identity = {
        "dist_version": "test",
        "source_root": "/sglang",
        "files": {name: "0" * 64 for name in adapter.SOURCE_FILES},
        "digest": DIGEST,
        "tested": "stand-in",
    }
    monkeypatch.setattr(adapter, "sglang_identity", lambda root=None: dict(identity))
    # The stand-ins have no GDN state pool: GDN binding is tested with explicit fake operators.
    monkeypatch.setattr(adapter, "GDN_OPS", None)
    monkeypatch.setattr(
        adapter,
        "BOUND_FAMILIES",
        {k: v for k, v in adapter.BOUND_FAMILIES.items() if k not in adapter.GDN_FAMILIES},
    )


# -- stand-ins with SGLang's names --------------------------------------------------------------


class UnquantizedLinearMethod:
    pass


class _Linear(torch.nn.Module):
    """SGLang's parallel linears return ``(output, bias)``."""

    def __init__(self, k: int, n: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter((torch.randn(n, k) / 8).to(torch.bfloat16), False)
        self.quant_method = UnquantizedLinearMethod()
        self.tp_size = 1

    def forward(self, x):
        return x @ self.weight.t(), None


def _gemma(x, weight, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * (1.0 + weight.float())).to(x.dtype)


class GemmaRMSNorm(torch.nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter((torch.randn(dim) / 10).to(torch.bfloat16), False)
        self.variance_epsilon = 1e-6

    def forward(self, x):
        return _gemma(x, self.weight, self.variance_epsilon)


class RadixLinearAttention(torch.nn.Module):
    layer_id, num_k_heads, num_v_heads, head_k_dim, head_v_dim = 0, 1, 2, 2, 2

    def forward(self, x):
        return x * 0.5


class RMSNormGated(torch.nn.Module):
    def forward(self, x, z):
        return x * torch.sigmoid(z.float()).to(x.dtype)


class Qwen3_5GatedDeltaNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.in_proj_qkvz = _Linear(HIDDEN, 2 * HIDDEN)
        self.in_proj_ba = _Linear(HIDDEN, 8)
        self.out_proj = _Linear(HIDDEN, HIDDEN)
        self.attn = RadixLinearAttention()
        self.norm = RMSNormGated()

    def forward(self, h):
        qkvz, _ = self.in_proj_qkvz(h)
        ba, _ = self.in_proj_ba(h)
        core = self.attn(qkvz[:, :HIDDEN] + ba.sum(-1, keepdim=True))
        out, _ = self.out_proj(self.norm(core, qkvz[:, HIDDEN:]))
        return out


class TopK(torch.nn.Module):
    def forward(self, h, router_logits):
        return torch.topk(router_logits.float().softmax(-1), 2, dim=-1)


class FusedMoE(torch.nn.Module):
    def forward(self, h, topk_output):
        weights, _ids = topk_output
        return h * weights.sum(-1, keepdim=True).to(h.dtype)


class SiluAndMul(torch.nn.Module):
    def forward(self, x):
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up


class Qwen2MoeMLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj = _Linear(HIDDEN, 2 * HIDDEN)
        self.act_fn = SiluAndMul()
        self.down_proj = _Linear(HIDDEN, HIDDEN)

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(self.act_fn(gate_up))
        return out


class Qwen2MoeSparseMoeBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate = _Linear(HIDDEN, EXPERTS)
        self.topk = TopK()
        self.experts = FusedMoE()
        self.shared_expert = Qwen2MoeMLP()

    def forward(self, h):
        router, _ = self.gate(h)
        routed = self.experts(h, self.topk(h, router))
        return routed + self.shared_expert(h)


class Qwen3_5LinearDecoderLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_layernorm = GemmaRMSNorm(HIDDEN)
        self.linear_attn = Qwen3_5GatedDeltaNet()
        self.post_attention_layernorm = GemmaRMSNorm(HIDDEN)
        self.mlp = Qwen2MoeSparseMoeBlock()

    def forward(self, positions, h):
        h = h + self.linear_attn(self.input_layernorm(h))
        return h + self.mlp(self.post_attention_layernorm(h))


_TABLES = adapter.text_rope_tables(theta=1e7, positions=64)
_ROPE = NativeQwen3_6PartialRoPEOp()


def fused_qk_gemma_rmsnorm_rope_gate(
    q_gate,
    k,
    q_weight,
    k_weight,
    cos_sin_cache,
    positions,
    eps,
    nh,
    nkv,
    hd,
    rotary_dim,
    *,
    has_gate,
    mrope_axis_map=None,
):
    """Stand-in for SGLang's fused kernel: the same arithmetic as the bound composition."""

    del cos_sin_cache, rotary_dim, has_gate, mrope_axis_map
    rows = q_gate.shape[0]
    heads = q_gate.view(rows, nh, 2 * hd)
    q, gate = heads[..., :hd], heads[..., hd:]
    q = _gemma(q.reshape(-1, hd), q_weight, eps).view(rows, nh, hd)
    k = _gemma(k.reshape(-1, hd), k_weight, eps).view(rows, nkv, hd)
    text = adapter.text_positions(positions)
    q = _ROPE(q, *_TABLES, text).view(rows, -1)
    k = _ROPE(k, *_TABLES, text).view(rows, -1)
    return q, k, gate.reshape(rows, -1)


class _Rotary:
    rotary_dim = 64
    cos_sin_cache = None
    axis_map = None


class RadixAttention(torch.nn.Module):
    def forward(self, q, k, v):
        return q + k.repeat(1, HEADS) * 0.0 + v.repeat(1, HEADS) * 0.0


class Qwen3_5AttentionDecoderLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_heads, self.num_kv_heads, self.head_dim = HEADS, KV_HEADS, HEAD
        self.q_size, self.kv_size = HEADS * HEAD, KV_HEADS * HEAD
        self.attn_output_gate = True
        self.input_layernorm = GemmaRMSNorm(HIDDEN)
        self.post_attention_layernorm = GemmaRMSNorm(HIDDEN)
        self.qkv_proj = _Linear(HIDDEN, 2 * self.q_size + 2 * self.kv_size)
        self.o_proj = _Linear(self.q_size, HIDDEN)
        self.q_norm = GemmaRMSNorm(HEAD)
        self.k_norm = GemmaRMSNorm(HEAD)
        self.rotary_emb = _Rotary()
        self.attn = RadixAttention()
        self.mlp = Qwen2MoeSparseMoeBlock()

    def forward_prepare_cuda_fused(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
        q, k, gate = fused_qk_gemma_rmsnorm_rope_gate(
            q_gate,
            k,
            self.q_norm.weight,
            self.k_norm.weight,
            None,
            positions,
            1e-6,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            64,
            has_gate=True,
        )
        return q, k, v, gate

    def self_attention(self, positions, hidden_states):
        q, k, v, gate = self.forward_prepare_cuda_fused(positions, hidden_states)
        out = self.attn(q, k, v) * torch.sigmoid(gate.float()).to(q.dtype)
        return self.o_proj(out)[0]

    def forward(self, positions, h):
        h = h + self.self_attention(positions, self.input_layernorm(h))
        return h + self.mlp(self.post_attention_layernorm(h))


class Qwen3_5MoeForCausalLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(VOCAB, HIDDEN).to(torch.bfloat16)
        self.layers = torch.nn.ModuleList(
            [Qwen3_5LinearDecoderLayer() for _ in range(3)] + [Qwen3_5AttentionDecoderLayer()]
        )
        self.norm = GemmaRMSNorm(HIDDEN)

    def forward(self, input_ids, positions):
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(positions, h)
        return self.norm(h)


class LogitsProcessor(torch.nn.Module):
    def forward(self, hidden, lm_head):
        return hidden.float() @ lm_head.weight.float().t()


class Qwen3_5MoeForConditionalGeneration(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            rope_parameters={"rope_theta": 1e7}, max_position_embeddings=64, vocab_size=VOCAB
        )
        self.model = Qwen3_5MoeForCausalLM()
        self.lm_head = torch.nn.Module()
        self.lm_head.weight = torch.nn.Parameter(
            (torch.randn(VOCAB, HIDDEN) / 8).to(torch.bfloat16), False
        )
        self.logits_processor = LogitsProcessor()

    def forward(self, input_ids, positions):
        return self.logits_processor(self.model(input_ids, positions), self.lm_head)


def _model() -> Qwen3_5MoeForConditionalGeneration:
    torch.manual_seed(0)
    return Qwen3_5MoeForConditionalGeneration()


def _inputs(rows: int = 5):
    ids = torch.arange(rows) % VOCAB
    return ids, torch.arange(rows)


def _server_args(**overrides):
    args = dict(disable_cuda_graph=True, tp_size=1)
    args.update(overrides)
    return SimpleNamespace(**args)


def _install(model, mode="observe", **kwargs):
    kwargs.setdefault("server_args", _server_args())
    if mode != "observe":
        kwargs.setdefault("rope_op", _ROPE)
    return adapter.install_qwen3_5_moe_sglang(model, mode=mode, **kwargs)


# -- discovery ----------------------------------------------------------------------------------


def test_discovery_lists_every_site_with_its_family():
    found = adapter.discover(_model())
    assert found.problems == []
    paths = {site.path: site.families for site in found.sites}
    assert paths["model.layers.0.linear_attn.attn"] == (
        "gdn_conv",
        "gdn_gating",
        "gdn_recurrence",
        "gdn_state",
    )
    assert paths["model.layers.3.forward_prepare_cuda_fused"] == ("qk_norm", "rope")
    assert paths["model.layers.3.attn"] == ("full_attention",)
    assert paths["model.layers.3.self_attention"] == ("attention_gate",)
    assert paths["model.layers.2.mlp"] == ("moe_combine",)
    assert paths["model.layers.2.mlp.experts"] == ("experts",)
    assert paths["logits_processor"] == ("lm_head",)
    assert [kind for _, kind, _ in found.layers] == ["linear"] * 3 + ["attention"]
    families = adapter.families_in(found.sites, tp=1)
    assert "tp_reduction" not in families
    assert set(families) == set(adapter.FAMILIES) - {"tp_reduction"}
    assert "tp_reduction" in adapter.families_in(found.sites, tp=2)


def test_binding_rope_exposes_the_qk_norm_modules():
    found = adapter.discover(_model(), bind={"rope"})
    paths = {site.path: site.families for site in found.sites}
    assert paths["model.layers.3.forward_prepare_cuda_fused"] == ("rope",)
    assert paths["model.layers.3.q_norm"] == ("qk_norm",)
    assert paths["model.layers.3.k_norm"] == ("qk_norm",)


def test_discovery_problems_name_the_module():
    model = _model()
    model.model.layers[0].linear_attn.out_proj.quant_method = SimpleNamespace()
    model.model.layers[3].attn_output_gate = False
    model.model.layers[1].linear_attn.in_proj_ba.weight.data = torch.zeros(8, HIDDEN)
    problems = adapter.discover(model).problems
    assert any("layers.0.linear_attn.out_proj: quantized" in p for p in problems)
    assert any("layers.3: no attention output gate" in p for p in problems)
    assert any("layers.1.linear_attn.in_proj_ba: weight dtype torch.float32" in p for p in problems)


def test_other_architectures_are_refused_before_any_change():
    class Qwen3NextForCausalLM(torch.nn.Module):
        pass

    with pytest.raises(RuntimeError, match="expected Qwen3_5MoeForConditionalGeneration"):
        _install(Qwen3NextForCausalLM())


# -- gates --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("flag", "value", "needle"),
    [
        ("disable_cuda_graph", False, "CUDA graphs are enabled"),
        ("enable_torch_compile", True, "enable_torch_compile"),
        ("speculative_algorithm", "EAGLE", "speculative decoding"),
        ("quantization", "fp8", "quantization='fp8'"),
        ("enable_lora", True, "LoRA"),
        ("pp_size", 2, "pipeline parallelism"),
        ("enable_dp_attention", True, "data-parallel attention"),
        ("moe_a2a_backend", "deepep", "moe_a2a_backend='deepep'"),
        ("enable_mixed_chunk", True, "enable_mixed_chunk"),
    ],
)
def test_server_settings_that_bypass_a_forward_are_refused(flag, value, needle):
    model = _model()
    forwards = {
        site.path: site.owner.__dict__.get(site.attribute) for site in adapter.discover(model).sites
    }
    with pytest.raises(RuntimeError, match=needle.replace("(", r"\(").replace(")", r"\)")):
        _install(model, server_args=_server_args(**{flag: value}))
    # Nothing changed: every instance attribute is as it was.
    after = {
        site.path: site.owner.__dict__.get(site.attribute) for site in adapter.discover(model).sites
    }
    assert after == forwards


def test_allreduce_fusion_is_refused_only_under_tp():
    args = _server_args(enable_flashinfer_allreduce_fusion=True)
    assert adapter.check_server_args(args, tp=1) == []
    assert "bypasses norm.forward" in adapter.check_server_args(args, tp=2)[0]


def test_untested_sglang_source_is_refused_unless_allowed(monkeypatch):
    identity = adapter.sglang_identity()
    identity.update(digest="a" * 64, tested=None)
    monkeypatch.setattr(adapter, "sglang_identity", lambda root=None: dict(identity))
    with pytest.raises(RuntimeError, match="not a validated revision"):
        _install(_model())
    handle = _install(_model(), allow_untested=True)
    assert any(o.startswith("allow_untested:") for o in handle.overrides)
    with pytest.raises(RuntimeError, match="not a validated revision"):
        _install(_model(), mode="strict", allow_untested=True)


def test_source_identity_hashes_the_seam_files(tmp_path):
    for name in adapter.SOURCE_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    first = REAL_IDENTITY(tmp_path)
    assert first["digest"] is not None and first["tested"] is None
    assert "not a validated revision" in adapter.source_refusal(first)
    (tmp_path / adapter.SOURCE_FILES[0]).write_text("changed")
    assert REAL_IDENTITY(tmp_path)["digest"] != first["digest"]
    (tmp_path / adapter.SOURCE_FILES[1]).unlink()
    missing = REAL_IDENTITY(tmp_path)
    assert missing["digest"] is None
    assert "lacks the adapter's seam files" in adapter.source_refusal(missing)


# -- modes and readback -------------------------------------------------------------------------


def test_observe_counts_every_site_without_changing_numerics():
    model = _model()
    ids, pos = _inputs()
    expected = model(ids, pos)
    handle = _install(model)
    adapter.guard_model_forward(handle, model)
    for _ in range(2):
        assert torch.equal(model(ids, pos), expected)
    assert handle.forwards == 2
    assert handle.readback() == []
    assert all(site.bound is None for site in handle.sites)
    assert handle.implementations["model.layers.3.forward_prepare_cuda_fused"] == (
        "native: fused_qk_gemma_rmsnorm_rope_gate"
    )
    assert handle.implementations["model.layers.0.linear_attn.in_proj_qkvz"] == (
        "native: _Linear.UnquantizedLinearMethod.apply"
    )
    handle.remove()
    assert not any(site.attribute in site.owner.__dict__ for site in adapter.discover(model).sites)
    assert "forward" not in model.__dict__


def test_readback_names_a_bypassed_site():
    model = _model()
    handle = _install(model, mode="partial")
    adapter.guard_model_forward(handle, model)
    layer = model.model.layers[0].linear_attn
    # SGLang taking another path: the gated norm's module forward is skipped.
    original = type(layer).forward

    def bypass(self, h):
        qkvz, _ = self.in_proj_qkvz(h)
        ba, _ = self.in_proj_ba(h)
        core = self.attn(qkvz[:, :HIDDEN] + ba.sum(-1, keepdim=True))
        out, _ = self.out_proj(core)
        return out

    layer.forward = bypass.__get__(layer)
    with pytest.raises(RuntimeError, match=r"model.layers.0.linear_attn.norm: ran 0 times in 1"):
        model(*_inputs())
    layer.forward = original.__get__(layer)
    # The forward ran (and is counted); the worker stops on the error instead of serving it.
    assert handle.forwards == 1
    assert handle.readback() == ["model.layers.0.linear_attn.norm: ran 0 times in 1 forwards"]


def test_a_forward_that_raises_is_not_counted():
    model = _model()
    handle = _install(model, mode="partial")
    adapter.guard_model_forward(handle, model)

    def boom(*args, **kwargs):
        raise ValueError("out of memory")

    model.model.layers[3].mlp.experts.forward = boom
    with pytest.raises(ValueError, match="out of memory"):
        model(*_inputs())
    assert handle.forwards == 0 and sum(handle.calls.values()) == 0


def test_observe_reports_a_bypass_instead_of_stopping():
    model = _model()
    handle = _install(model)
    adapter.guard_model_forward(handle, model)
    model.model.layers[3].attn.forward = lambda q, k, v: q
    model(*_inputs())
    assert handle.readback() == ["model.layers.3.attn: ran 0 times in 1 forwards"]
    assert handle.report()["readback"] == handle.readback()


def test_partial_binds_rope_and_lists_native_fallbacks():
    model = _model()
    ids, pos = _inputs()
    expected = model(ids, pos)
    handle = _install(model, mode="partial", shadow=True)
    adapter.guard_model_forward(handle, model)
    out = model(ids, pos)
    # The stand-in fused kernel has the bound composition's arithmetic: same bits.
    assert torch.equal(out, expected)
    site = "model.layers.3.forward_prepare_cuda_fused"
    assert handle.implementations[site] == adapter.BOUND_FAMILIES["rope"]
    assert handle.implementations["model.layers.3.q_norm"] == "native: GemmaRMSNorm"
    assert handle.readback() == []
    assert handle.shadow[site] == {
        name: {"calls": 1, "bitwise_equal": 1, "max_abs_diff": 0.0} for name in ("q", "k", "gate")
    }
    report = handle.report()
    assert report["families"]["rope"]["status"] == "bound"
    assert report["families"]["gdn_recurrence"]["status"] == "unbound"
    assert report["native_fallbacks"] == len(handle.sites) - 1
    assert report["engine_config"]["rope_table"]["contract"] == adapter.ROPE_TABLE_CONTRACT


def test_partial_rope_matches_the_reference_rotation():
    model = _model()
    layer = model.model.layers[3]
    handle = _install(model, mode="partial")
    hidden = torch.randn(3, HIDDEN).to(torch.bfloat16)
    positions = torch.tensor([5, 6, 7])
    q, k, v, gate = layer.forward_prepare_cuda_fused(positions, hidden)
    qkv = hidden @ layer.qkv_proj.weight.t()
    q_gate = qkv[:, : 2 * layer.q_size].view(3, HEADS, 2 * HEAD)
    cos, sin = adapter.text_rope_tables(theta=1e7, positions=64)
    q_ref = _ROPE(
        layer.q_norm(q_gate[..., :HEAD].reshape(-1, HEAD)).view(3, HEADS, HEAD), cos, sin, positions
    )
    assert torch.equal(q, q_ref.view(3, -1))
    assert torch.equal(gate, q_gate[..., HEAD:].reshape(3, -1))
    assert torch.equal(v, qkv[:, 2 * layer.q_size + layer.kv_size :])
    assert k.shape == (3, KV_HEADS * HEAD)
    handle.remove()


def test_mrope_positions_must_be_text_positions():
    pos = torch.arange(4)
    assert torch.equal(adapter.text_positions(torch.stack([pos, pos, pos])), pos)
    with pytest.raises(RuntimeError, match="M-RoPE rows differ"):
        adapter.text_positions(torch.stack([pos, pos + 1, pos]))


def test_rope_tables_follow_the_declared_formula():
    cos, sin = adapter.text_rope_tables(theta=1e7, positions=8)
    assert cos.shape == sin.shape == (8, 32) and cos.dtype == torch.float32
    j = torch.arange(32, dtype=torch.float64)
    angle = 7 * (1e7 ** (-2 * j / 64))
    assert torch.equal(cos[7], torch.cos(angle).float())
    assert torch.equal(sin[7], torch.sin(angle).float())


def test_strict_refuses_every_unbound_family_before_any_change():
    model = _model()
    with pytest.raises(RuntimeError) as error:
        _install(model, mode="strict", capture=_capture(model))
    message = str(error.value)
    assert "strict mode needs an RL-Kernel operator for every family" in message
    for family in ("projection", "gdn_recurrence", "full_attention", "experts", "lm_head"):
        assert f"{family} (Task" in message
    assert "rope (Task" not in message and "target_logprob (Task" not in message
    assert "forward" not in model.__dict__
    assert "forward_prepare_cuda_fused" not in model.model.layers[3].__dict__


def test_strict_with_every_family_bound_installs(monkeypatch):
    model = _model()
    monkeypatch.setattr(
        adapter, "BOUND_FAMILIES", {name: f"op:{name}" for name in adapter.FAMILIES}
    )
    handle = _install(
        model,
        mode="strict",
        capture=_capture(model),
        gdn_ops=_FakeGDNOps(),
        linear_backend=object(),
        server_args=_server_args(disable_radix_cache=True),
    )
    assert handle.unbound == {}
    handle.remove()


# -- GDN binding --------------------------------------------------------------------------------

_gdn_decode_fused_proj_conv = True  # SGLang's qwen3_5 module global, here in the stand-ins' module


class _FakeGDNOps:
    """Records what the adapter hands the Task 21-23 operators; simple exact arithmetic."""

    def __init__(self) -> None:
        self.calls: list = []

    @staticmethod
    def GDNContract(**fields):
        return SimpleNamespace(**fields)

    def causal_conv1d_sequence(self, x, weight, state, indices, cu, *, bias, activation):
        self.calls.append(("conv", indices.tolist(), cu.tolist(), state.clone(), activation))
        return x * 2, state + 1

    def gated_delta_rule_recurrent(self, x, a, b, A_log, dt_bias, state, indices, cu, *, contract):
        self.calls.append(("recurrence", indices.tolist(), cu.tolist(), state.clone(), contract))
        hv, v = contract.num_v_heads, contract.value_dim
        return x[:, : hv * v].reshape(-1, hv, v), state + 10


def _gdn_attn():
    return SimpleNamespace(
        layer_id=0,
        num_k_heads=1,
        num_v_heads=2,
        head_k_dim=2,
        head_v_dim=2,
        conv_weights=torch.ones(8, 4),
        bias=None,
        activation="silu",
        A_log=torch.zeros(2),
        dt_bias=torch.zeros(2),
    )


def _gdn_backend(slots):
    conv = torch.arange(4 * 8 * 3, dtype=torch.float32).view(4, 8, 3)
    ssm = torch.arange(4 * 2 * 2 * 2, dtype=torch.float32).view(4, 2, 2, 2)
    cache = SimpleNamespace(conv=[conv], temporal=ssm)
    return SimpleNamespace(
        req_to_token_pool=SimpleNamespace(mamba2_layer_cache=lambda layer_id: cache),
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=torch.tensor(slots, dtype=torch.int32)
        ),
        cache=cache,
    )


def test_bound_gdn_gathers_zeroes_fresh_requests_and_scatters_state():
    ops, attn = _FakeGDNOps(), _gdn_attn()
    backend = _gdn_backend([2, 0])
    conv0, ssm0 = backend.cache.conv[0].clone(), backend.cache.temporal.clone()
    batch = SimpleNamespace(
        forward_mode=_Mode(False), extend_seq_lens_cpu=[3, 1], extend_prefix_lens_cpu=[0, 5]
    )
    x = torch.randn(4, 8)
    out = adapter.bind_gdn(attn, backend, ops)(batch, x, torch.zeros(4, 2), torch.zeros(4, 2))
    assert out.shape == (1, 4, 2, 2)
    assert torch.equal(out[0], (x * 2)[:, :4].reshape(4, 2, 2))
    kind, indices, cu, conv_in, activation = ops.calls[0]
    assert (kind, indices, cu, activation) == ("conv", [0, 1], [0, 3, 4], "silu")
    # Request 0 is fresh (no prefix): zero state; request 1 resumes slot 0's state.
    assert torch.equal(conv_in[0], torch.zeros(8, 3)) and torch.equal(conv_in[1], conv0[0])
    contract = ops.calls[1][4]
    assert (contract.num_k_heads, contract.num_v_heads, contract.key_dim) == (1, 2, 2)
    assert contract.scale == 2**-0.5 and contract.use_qk_l2norm
    conv, ssm = backend.cache.conv[0], backend.cache.temporal
    assert torch.equal(conv[2], torch.ones(8, 3)) and torch.equal(conv[0], conv0[0] + 1)
    assert torch.equal(ssm[2], torch.full((2, 2, 2), 10.0)) and torch.equal(ssm[0], ssm0[0] + 10)
    assert torch.equal(conv[[1, 3]], conv0[[1, 3]]) and torch.equal(ssm[[1, 3]], ssm0[[1, 3]])


def test_bound_gdn_decode_resumes_every_request_and_refuses_the_fused_input():
    ops, attn = _FakeGDNOps(), _gdn_attn()
    backend = _gdn_backend([3, 1, 0])
    conv0 = backend.cache.conv[0].clone()
    bound = adapter.bind_gdn(attn, backend, ops)
    bound(
        SimpleNamespace(forward_mode=_Mode(True)),
        torch.randn(3, 8),
        torch.zeros(3, 2),
        torch.zeros(3, 2),
    )
    assert ops.calls[0][2] == [0, 1, 2, 3]
    assert torch.equal(ops.calls[0][3], conv0[[3, 1, 0]])
    with pytest.raises(RuntimeError, match="fused projection/conv decode input"):
        x = torch.zeros(1)
        bound(SimpleNamespace(forward_mode=_Mode(True)), (x, x), x, x)
    with pytest.raises(RuntimeError, match="no state slot"):
        adapter.bind_gdn(attn, _gdn_backend([-1]), ops)(
            SimpleNamespace(forward_mode=_Mode(True)),
            torch.randn(1, 8),
            torch.zeros(1, 2),
            torch.zeros(1, 2),
        )


def test_partial_binds_gdn_when_the_operators_exist():
    model = _model()
    with pytest.raises(RuntimeError, match="radix cache is on"):
        _install(model, mode="partial", gdn_ops=_FakeGDNOps(), linear_backend=object())
    with pytest.raises(RuntimeError, match="needs SGLang's linear-attention backend"):
        _install(
            model,
            mode="partial",
            gdn_ops=_FakeGDNOps(),
            server_args=_server_args(disable_radix_cache=True),
        )
    handle = _install(
        model,
        mode="partial",
        gdn_ops=_FakeGDNOps(),
        linear_backend=object(),
        server_args=_server_args(disable_radix_cache=True),
    )
    assert handle.implementations["model.layers.0.linear_attn.attn"] == adapter.GDN_OPERATOR
    assert "gdn_recurrence" not in handle.unbound
    assert handle.report()["families"]["gdn_conv"]["status"] == "bound"
    assert globals()["_gdn_decode_fused_proj_conv"] is False
    handle.remove()
    assert globals()["_gdn_decode_fused_proj_conv"] is True
    assert "forward" not in model.model.layers[0].linear_attn.attn.__dict__


def test_observe_never_binds_gdn():
    handle = _install(_model(), gdn_ops=_FakeGDNOps(), linear_backend=object())
    assert "gdn_recurrence" in handle.unbound
    assert globals()["_gdn_decode_fused_proj_conv"] is True


# -- target-logprob capture ---------------------------------------------------------------------


def _reference_logprob(hidden, weight, ids):
    logits = hidden.double() @ weight.double().t()
    return torch.log_softmax(logits, -1).gather(-1, ids[:, None]).squeeze(-1).float()


def _capture(model, path=None):
    return lc.TargetLogprobCapture(
        lm_head=model.lm_head,
        vocab_size=VOCAB,
        path=path,
        logprob_fn=_reference_logprob,
    )


class _Mode:
    def __init__(self, decode: bool) -> None:
        self.decode = decode

    def is_decode(self):
        return self.decode

    def is_extend(self):
        return not self.decode


def test_capture_records_the_sampled_rows_in_extend_and_decode(tmp_path):
    model = _model()
    capture = _capture(model, tmp_path / "rank0-target-logprobs.jsonl")
    hidden = torch.randn(7, HIDDEN).to(torch.bfloat16)
    extend = SimpleNamespace(
        forward_mode=_Mode(False),
        extend_seq_lens_cpu=[4, 3],
        seq_lens=torch.tensor([4, 3]),
        rids=["a", "b"],
    )
    capture.on_hidden(hidden)
    ids = torch.tensor([3, 9])
    sglang = SimpleNamespace(
        next_token_logprobs=_reference_logprob(hidden[[3, 6]], model.lm_head.weight, ids)
    )
    capture.on_sample(extend, ids, sglang)
    decode = SimpleNamespace(
        forward_mode=_Mode(True), positions=torch.tensor([4, 3]), rids=["a", "b"]
    )
    capture.on_hidden(hidden[:2])
    capture.on_sample(decode, torch.tensor([[1], [2]]), SimpleNamespace(next_token_logprobs=None))
    rows = [
        json.loads(line)
        for line in (tmp_path / "rank0-target-logprobs.jsonl").read_text().splitlines()
    ]
    assert [(r["rid"], r["position"], r["token"], r["mode"]) for r in rows] == [
        ("a", 3, 3, "extend"),
        ("b", 2, 9, "extend"),
        ("a", 4, 1, "decode"),
        ("b", 3, 2, "decode"),
    ]
    expected = _reference_logprob(hidden[[3, 6]], model.lm_head.weight, ids)
    assert [r["logprob_bits"] for r in rows[:2]] == lc.float_bits(expected)
    report = capture.report()
    assert report["rows"] == 4 and report["forwards"] == 2
    assert report["vs_sglang_sampler"] == {
        "rows_compared": 2,
        "bitwise_equal": 2,
        "max_abs_diff": 0.0,
    }


def test_capture_keeps_no_rows_in_memory():
    model = _model()
    capture = _capture(model)
    hidden = torch.randn(2, HIDDEN).to(torch.bfloat16)
    ids = torch.tensor([3, 9])
    exact = _reference_logprob(hidden, model.lm_head.weight, ids)
    decode = SimpleNamespace(
        forward_mode=_Mode(True), positions=torch.tensor([4, 3]), rids=["a", "b"]
    )
    for sglang in (exact, exact + torch.tensor([0.0, 0.25]), None):
        capture.on_hidden(hidden)
        capture.on_sample(decode, ids, SimpleNamespace(next_token_logprobs=sglang))
    assert not any(isinstance(v, list) for v in vars(capture).values())
    report = capture.report()
    assert report["rows"] == 6 and report["forwards"] == 3
    compared = report["vs_sglang_sampler"]
    assert (compared["rows_compared"], compared["bitwise_equal"]) == (4, 3)
    assert compared["max_abs_diff"] == pytest.approx(0.25, abs=1e-5)


@pytest.mark.parametrize("replace", [False, True], ids=["in-place copy", "new parameter"])
def test_capture_follows_a_weight_update(replace):
    model = _model()
    capture = _capture(model)
    hidden = torch.randn(2, HIDDEN).to(torch.bfloat16)
    ids = torch.tensor([3, 9])
    before = capture.logprobs(hidden, ids)
    updated = torch.randn_like(model.lm_head.weight)
    if replace:
        model.lm_head.weight = torch.nn.Parameter(updated, requires_grad=False)
    else:
        model.lm_head.weight.data.copy_(updated)
    after = capture.logprobs(hidden, ids)
    assert lc.float_bits(after) == lc.float_bits(_reference_logprob(hidden, updated, ids))
    assert lc.float_bits(after) != lc.float_bits(before)


def test_capture_refuses_a_sample_without_a_forward():
    capture = _capture(_model())
    with pytest.raises(RuntimeError, match="without a backbone forward"):
        capture.on_sample(SimpleNamespace(forward_mode=_Mode(True)), torch.tensor([1]), None)
    with pytest.raises(RuntimeError, match="auxiliary hidden states"):
        capture.on_hidden((torch.zeros(1), []))


def test_tp_capture_refuses_at_construction_without_the_collective(monkeypatch):
    from rl_engine.distributed.algorithms import collectives

    def unavailable(group, **kwargs):
        raise RuntimeError("the RL-Kernel CUDA extension is required")

    monkeypatch.setattr(collectives, "collective_for_group", unavailable)
    with pytest.raises(RuntimeError, match="needs RL-Kernel's deterministic collective"):
        lc.TargetLogprobCapture(
            lm_head=SimpleNamespace(weight=torch.zeros(4, 2)),
            vocab_size=8,
            tp=2,
            tp_group=object(),
        )
    monkeypatch.setattr(collectives, "collective_for_group", lambda group, **kwargs: None)
    with pytest.raises(RuntimeError, match="over SGLang's TP group"):
        lc.TargetLogprobCapture(
            lm_head=SimpleNamespace(weight=torch.zeros(4, 2)),
            vocab_size=8,
            tp=2,
            tp_group=object(),
        )


def test_float_bits_keep_signed_zero():
    assert lc.float_bits(torch.tensor([0.0, -0.0])) == [0, -(2**31)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (Triton)")
def test_capture_kernel_matches_a_float64_reference_and_is_batch_invariant():
    torch.manual_seed(1)
    weight = (torch.randn(1000, 256) / 16).to(torch.bfloat16).cuda()
    hidden = torch.randn(9, 256).to(torch.bfloat16).cuda()
    ids = torch.randint(0, 1000, (9,)).cuda()
    capture = lc.TargetLogprobCapture(lm_head=SimpleNamespace(weight=weight), vocab_size=1000)
    full = capture.logprobs(hidden, ids)
    one = capture.logprobs(hidden[4:5], ids[4:5])
    assert lc.float_bits(full[4:5]) == lc.float_bits(one)
    ref = _reference_logprob(hidden.float(), weight.float(), ids)
    torch.testing.assert_close(full.cpu(), ref.cpu(), rtol=0, atol=2e-5)


# -- plugin -------------------------------------------------------------------------------------


def test_plugin_config_round_trips_through_the_environment():
    assert plugin.SGLangRolloutConfig.from_environment({}) is None
    assert plugin.SGLangRolloutConfig.from_environment({plugin.MODE_ENV: "off"}) is None
    config = plugin.SGLangRolloutConfig(mode="partial", readback_dir="/r", shadow=True)
    assert plugin.SGLangRolloutConfig.from_environment(config.to_environment()) == config
    with pytest.raises(ValueError, match="mode must be one of"):
        plugin.SGLangRolloutConfig.from_environment({plugin.MODE_ENV: "fast"})
    with pytest.raises(ValueError, match="expected one of"):
        plugin.SGLangRolloutConfig.from_environment(
            {plugin.MODE_ENV: "observe", plugin.SHADOW_ENV: "2"}
        )
    with pytest.raises(ValueError, match="refused in strict"):
        plugin.SGLangRolloutConfig(mode="strict", allow_untested=True)


def test_disabled_plugin_registers_nothing(monkeypatch):
    monkeypatch.delenv(plugin.MODE_ENV, raising=False)
    # Would raise ImportError (no SGLang in CI) if it tried to register a hook.
    plugin.register_sglang_srt_plugin()


class _Runner:
    def __init__(self, model, **server_args):
        self.model = model
        self.server_args = _server_args(**server_args)
        self.attn_backend = None

    def sample(self, logits_output, forward_batch):
        return torch.tensor([1, 2])


def _load_plugin(monkeypatch, env):
    """Load the plugin as SGLang's ``load_plugins()`` does: an entry point that raises is logged
    and dropped, and the engine goes on. Returns the hooks the plugin registered."""

    for name in (*plugin.SETTINGS_ENV, *env):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    hooks = []
    registry = types.ModuleType("sglang.srt.plugins.hook_registry")
    registry.HookType = SimpleNamespace(AFTER="after")
    registry.HookRegistry = SimpleNamespace(register=lambda *args: hooks.append(args))
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    with contextlib.suppress(Exception):
        plugin.register_sglang_srt_plugin()
    return hooks


_BAD_SETTINGS = [
    ({plugin.MODE_ENV: "partail"}, "mode must be one of"),
    ({plugin.MODE_ENV: "partial", plugin.MODULES_ENV: "atention"}, "atention"),
    ({plugin.MODE_ENV: "observe", plugin.MODULES_ENV: "attention"}, "observe binds no module"),
    ({plugin.MODE_ENV: "partial", plugin.CAPTURE_ENV: "maybe"}, plugin.CAPTURE_ENV),
    ({plugin.MODE_ENV: "strict", plugin.UNTESTED_ENV: "1"}, "refused in strict"),
]


@pytest.mark.parametrize(("env", "reason"), _BAD_SETTINGS)
def test_settings_that_cannot_be_read_stop_the_worker(tmp_path, monkeypatch, env, reason):
    """SGLang must not serve its own numerics because an adapter setting was misspelled."""

    hooks = _load_plugin(monkeypatch, {**env, plugin.READBACK_ENV: str(tmp_path)})
    assert [(target, kind) for target, _, kind in hooks] == [(plugin.TARGET, "after")]
    model = _model()
    worker = SimpleNamespace(model_runner=_Runner(model))
    with pytest.raises(RuntimeError, match=f"invalid RL_KERNEL_SGLANG_.*{reason}"):
        hooks[0][1](None, worker)
    assert "forward" not in model.__dict__
    report = json.loads((tmp_path / "sglang" / "rank0.json").read_text())
    assert reason in report["refused"]
    assert report["mode"] == env[plugin.MODE_ENV]
    assert report["settings"] == {**env, plugin.READBACK_ENV: str(tmp_path)}


@pytest.mark.parametrize("readback", [None, "file"])
def test_bad_settings_stop_the_worker_without_a_report(tmp_path, monkeypatch, readback):
    env = {plugin.MODE_ENV: "partial", plugin.MODULES_ENV: "atention"}
    if readback is not None:
        (tmp_path / readback).write_text("not a directory")
        env[plugin.READBACK_ENV] = str(tmp_path / readback)
    hooks = _load_plugin(monkeypatch, env)
    with pytest.raises(RuntimeError, match="atention"):
        hooks[0][1](None, SimpleNamespace(model_runner=_Runner(_model())))


def test_a_disabled_plugin_ignores_the_other_settings(monkeypatch):
    env = {plugin.MODE_ENV: "off", plugin.MODULES_ENV: "atention"}
    assert _load_plugin(monkeypatch, env) == []


def test_plugin_installs_captures_and_writes_reports(tmp_path, monkeypatch):
    model = _model()
    runner = _Runner(model)
    monkeypatch.setattr(
        plugin,
        "_capture",
        lambda model, tp, directory: _capture(model, directory / "rank0-target-logprobs.jsonl"),
    )
    config = plugin.SGLangRolloutConfig(mode="observe", readback_dir=str(tmp_path))
    handle = plugin.install_in_model_runner(runner, config)
    ids, pos = _inputs(2)
    model(ids, pos)
    batch = SimpleNamespace(forward_mode=_Mode(True), positions=pos, rids=["x", "y"])
    runner.sample(SimpleNamespace(next_token_logprobs=None), batch)
    report = json.loads((tmp_path / "sglang" / "rank0.json").read_text())
    assert report["mode"] == "observe" and report["forwards"] == 1 and report["readback"] == []
    assert getattr(runner, plugin.HANDLE) is handle
    rows = (tmp_path / "sglang" / "rank0-target-logprobs.jsonl").read_text().splitlines()
    assert [json.loads(r)["rid"] for r in rows] == ["x", "y"]
    handle.remove()
    assert "sample" not in runner.__dict__ and "forward" not in model.__dict__


def _failing_capture(monkeypatch, message="No space left on device"):
    def on_sample(*_args):
        raise OSError(message)

    def build(model, tp, directory):
        capture = _capture(model, directory / "rank0-target-logprobs.jsonl")
        capture.on_sample = on_sample
        return capture

    monkeypatch.setattr(plugin, "_capture", build)


def _step(runner, model):
    ids, pos = _inputs(2)
    model(ids, pos)
    batch = SimpleNamespace(forward_mode=_Mode(True), positions=pos, rids=["x", "y"])
    return runner.sample(SimpleNamespace(next_token_logprobs=None), batch)


def test_a_capture_error_does_not_stop_an_observed_engine(tmp_path, monkeypatch):
    _failing_capture(monkeypatch)
    model = _model()
    runner = _Runner(model)
    config = plugin.SGLangRolloutConfig(mode="observe", readback_dir=str(tmp_path))
    handle = plugin.install_in_model_runner(runner, config)
    for _ in range(3):
        assert _step(runner, model).tolist() == [1, 2]
    report = json.loads((tmp_path / "sglang" / "rank0.json").read_text())
    assert report["forwards"] == 3
    assert report["capture_error"] == "OSError: No space left on device"
    handle.remove()


@pytest.mark.parametrize(("mode", "tp"), [("partial", 1), ("observe", 2)])
def test_a_capture_error_stops_a_bound_or_tp_engine(tmp_path, monkeypatch, mode, tp):
    """At TP > 1 the capture is a collective: a rank that dropped out would hang the others."""

    _failing_capture(monkeypatch)
    monkeypatch.setattr(adapter, "discover", _discover_any_tp)
    monkeypatch.setattr(adapter, "BOUND_FAMILIES", {"target_logprob": "capture"})
    model = _model()
    runner = _Runner(model, tp_size=tp)
    config = plugin.SGLangRolloutConfig(mode=mode, readback_dir=str(tmp_path))
    handle = plugin.install_in_model_runner(runner, config)
    with pytest.raises(OSError, match="No space left"):
        _step(runner, model)
    handle.remove()


_DISCOVER = adapter.discover


def _discover_any_tp(model, *, tp=1, bind=()):
    return _DISCOVER(model, tp=1, bind=bind)  # the stand-ins are unsharded


def test_a_report_that_cannot_be_written_does_not_stop_an_observed_engine(tmp_path):
    model = _model()
    runner = _Runner(model)
    config = plugin.SGLangRolloutConfig(
        mode="observe", readback_dir=str(tmp_path), capture_logprobs=False
    )
    handle = plugin.install_in_model_runner(runner, config)
    report = tmp_path / "sglang" / "rank0.json"
    report.unlink()
    report.mkdir()  # every later write raises
    assert _step(runner, model).tolist() == [1, 2]
    assert handle.forwards == 1
    handle.remove()


def test_no_readback_directory_means_no_capture(monkeypatch):
    """The rows have nowhere to go, so the per-token lm_head pass is not run either."""

    monkeypatch.setattr(plugin, "_capture", lambda *_: pytest.fail("capture was built"))
    runner = _Runner(_model())
    handle = plugin.install_in_model_runner(runner, plugin.SGLangRolloutConfig(mode="observe"))
    assert handle.capture is None and "sample" not in runner.__dict__
    assert "target_logprob" in handle.unbound
    assert any("no readback directory" in line for line in handle.overrides)
    handle.remove()
    with pytest.raises(RuntimeError, match="strict needs a readback directory"):
        plugin.install_in_model_runner(runner, plugin.SGLangRolloutConfig(mode="strict"))


def test_plugin_writes_the_refusal_and_stops_the_worker(tmp_path):
    runner = _Runner(_model(), disable_cuda_graph=False)
    config = plugin.SGLangRolloutConfig(
        mode="observe", readback_dir=str(tmp_path), capture_logprobs=False
    )
    with pytest.raises(RuntimeError, match="CUDA graphs are enabled"):
        plugin.install_in_model_runner(runner, config)
    refused = json.loads((tmp_path / "sglang" / "rank0.json").read_text())
    assert "CUDA graphs are enabled" in refused["refused"]


@pytest.mark.skipif(
    not torch.cuda.is_available() or REAL_GDN_OPS is None,
    reason="needs CUDA and rl_engine.ops.linear_attn (RFC #642 Tasks 21-23)",
)
@pytest.mark.parametrize("phase", ["conv", "recurrence", "bound"])
def test_bound_gdn_request_is_batch_invariant_on_gpu(phase):
    """Request 0 alone and in a batch of four, prefill then 16 decode steps, same bits.

    Qwen3.6 GDN geometry at TP1 (16 K heads, 32 V heads, dim 128, conv width 4); SGLang's state
    pool layout (conv ``[slots, C, 3]`` BF16, temporal ``[slots, HV, V, K]`` FP32).
    """

    ops = REAL_GDN_OPS
    dev = torch.device("cuda")
    hk, hv, d = 16, 32, 128
    channels = 2 * hk * d + hv * d
    gen = torch.Generator(device="cpu").manual_seed(0)

    def rand(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * scale).to(dtype)

    attn = SimpleNamespace(
        layer_id=0,
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=d,
        head_v_dim=d,
        conv_weights=rand(channels, 4, scale=0.5).to(dev),
        bias=None,
        activation="silu",
        A_log=rand(hv, dtype=torch.float32).to(dev),
        dt_bias=rand(hv).to(dev),
    )
    prompts = [11, 9, 15, 2]
    steps = 16
    # Per-request inputs: request r's rows are the same whatever batch it runs in.
    rows = {
        r: (rand(n + steps, channels), rand(n + steps, hv), rand(n + steps, hv))
        for r, n in enumerate(prompts)
    }

    def run(requests):
        conv = torch.zeros(8, channels, 3, dtype=torch.bfloat16, device=dev)
        ssm = torch.zeros(8, hv, d, d, dtype=torch.float32, device=dev)
        slots = [5, 2, 7, 1][: len(requests)]
        cache = SimpleNamespace(conv=[conv], temporal=ssm)
        backend = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(mamba2_layer_cache=lambda layer_id: cache),
            forward_metadata=SimpleNamespace(
                mamba_cache_indices=torch.tensor(slots, dtype=torch.int32, device=dev)
            ),
        )
        bound = adapter.bind_gdn(attn, backend, ops)
        outs = []
        for step in range(steps + 1):
            if step == 0:
                take = [slice(0, prompts[r]) for r in requests]
                batch = SimpleNamespace(
                    forward_mode=_Mode(False),
                    extend_seq_lens_cpu=[prompts[r] for r in requests],
                    extend_prefix_lens_cpu=[0] * len(requests),
                )
            else:
                take = [slice(prompts[r] + step - 1, prompts[r] + step) for r in requests]
                batch = SimpleNamespace(forward_mode=_Mode(True))
            x, a, b = (
                torch.cat([rows[r][i][t] for r, t in zip(requests, take)]).to(dev) for i in range(3)
            )
            if phase == "bound":
                out = bound(batch, x, a, b)[0]
            else:
                lengths = [t.stop - t.start for t in take]
                cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
                idx = torch.arange(len(requests), device=dev)
                state = conv[: len(requests)] if phase == "conv" else ssm[: len(requests)]
                if phase == "conv":
                    out, new = ops.causal_conv1d_sequence(
                        x, attn.conv_weights, state, idx, cu, activation="silu"
                    )
                    conv[: len(requests)] = new
                else:
                    out, new = ops.gated_delta_rule_recurrent(
                        x,
                        a,
                        b,
                        attn.A_log,
                        attn.dt_bias,
                        state,
                        idx,
                        cu,
                        contract=adapter.gdn_contract(attn, ops),
                    )
                    ssm[: len(requests)] = new
            outs.append(out[: prompts[requests[0]] if step == 0 else 1].clone())
        return outs

    with torch.no_grad():
        single, batch = run([0]), run([0, 1, 2, 3])
    differ = [
        step
        for step, (s, b) in enumerate(zip(single, batch, strict=True))
        if not torch.equal(
            s.view(torch.int16) if s.dtype == torch.bfloat16 else s,
            b.view(torch.int16) if b.dtype == torch.bfloat16 else b,
        )
    ]
    assert differ == [], f"{phase}: request 0 differs alone vs in a batch at steps {differ}"


# -- miles plan mapping (RFC #642 Task 44) -------------------------------------------------------


def _miles(enabled=True, readback_dir="/r", readback_disabled=False, **cases):
    from rl_engine.integrations.orchestrators.miles.config import MilesConfig
    from rl_engine.runtime.plan import IntegrationPlan

    return MilesConfig(
        enabled=enabled,
        plan=IntegrationPlan.from_case_ids(**cases),
        readback_dir=readback_dir,
        readback_disabled=readback_disabled,
    )


def test_module_families_are_known_and_disjoint():
    names = [name for families in adapter.MODULE_FAMILIES.values() for name in families]
    assert len(names) == len(set(names))
    assert set(names) <= set(adapter.FAMILIES)
    assert set(adapter.GDN_FAMILIES) <= set(adapter.MODULE_FAMILIES["attention"])


def _serve(monkeypatch, *families):
    """Pretend ``families`` have an RL-Kernel operator (none of ffn / logp has one yet)."""

    extra = {name: f"op:{name}" for name in families}
    monkeypatch.setattr(adapter, "BOUND_FAMILIES", {**adapter.BOUND_FAMILIES, **extra})


def test_partial_with_modules_binds_only_the_selected_modules(monkeypatch):
    site = "model.layers.3.forward_prepare_cuda_fused"
    _serve(monkeypatch, "lm_head")
    handle = _install(_model(), mode="partial", modules=["logp"])
    assert handle.implementations[site] != adapter.BOUND_FAMILIES["rope"]
    # Every family of an unselected module says so, whether or not it has an operator.
    for name in ("rope", "full_attention"):
        assert handle.unbound[name] == "native by plan (attention rollout = production)"
    assert handle.unbound["router"] == "native by plan (ffn rollout = production)"
    assert handle.unbound["projection"].startswith("Task 12;")  # belongs to no module
    assert handle.report()["modules"] == ["logp"]
    handle.remove()
    handle = _install(_model(), mode="partial", modules=["attention"])
    assert handle.implementations[site] == adapter.BOUND_FAMILIES["rope"]
    assert "rope" not in handle.unbound
    handle.remove()
    handle = _install(_model(), mode="partial")
    assert handle.report()["modules"] is None
    handle.remove()


def test_modules_without_attention_never_bind_gdn(monkeypatch):
    # No linear-attention backend or radix-cache setting: GDN stays native, so neither is needed.
    _serve(monkeypatch, "experts")
    handle = _install(_model(), mode="partial", gdn_ops=_FakeGDNOps(), modules=["ffn"])
    assert handle.unbound["gdn_recurrence"] == "native by plan (attention rollout = production)"
    assert globals()["_gdn_decode_fused_proj_conv"] is True
    handle.remove()


@pytest.mark.parametrize("modules", [["ffn"], ["logp"], ["attention", "ffn", "logp"]])
def test_a_selected_module_that_would_stay_native_is_refused(modules):
    """The capture runs beside SGLang's sampler, so it does not make ``logp`` RL-Kernel."""

    model = _model()
    with pytest.raises(RuntimeError, match="no RL-Kernel operator would run") as error:
        _install(model, mode="partial", modules=modules, capture=_capture(model))
    for module in set(modules) - {"attention"}:
        assert f"{module} (" in str(error.value)
    assert "attention (" not in str(error.value)
    assert "forward" not in model.model.layers[0].mlp.gate.__dict__


def test_report_tells_the_capture_from_a_served_operator():
    model = _model()
    families = _install(model, mode="partial", capture=_capture(model)).report()["families"]
    assert families["rope"]["status"] == "bound" and families["rope"]["served"] is True
    assert families["target_logprob"]["status"] == "bound"
    assert families["target_logprob"]["served"] is False
    assert families["router"]["served"] is False


def test_module_selection_is_checked_before_any_change():
    model = _model()
    with pytest.raises(ValueError, match="unknown modules"):
        _install(model, mode="partial", modules=["mlp"])
    with pytest.raises(ValueError, match="strict mode binds every module"):
        _install(model, mode="strict", modules=["logp"])


def test_plugin_config_modules_round_trip_and_checks():
    config = plugin.SGLangRolloutConfig(mode="partial", modules=("logp", "attention"))
    assert config.modules == ("attention", "logp")
    env = config.to_environment()
    assert env[plugin.MODULES_ENV] == "attention,logp"
    assert plugin.SGLangRolloutConfig.from_environment(env) == config
    every = plugin.SGLangRolloutConfig(mode="partial")
    assert every.to_environment()[plugin.MODULES_ENV] == ""
    assert plugin.SGLangRolloutConfig.from_environment(every.to_environment()) == every
    with pytest.raises(ValueError, match="non-empty subset"):
        plugin.SGLangRolloutConfig(mode="partial", modules=("mlp",))
    with pytest.raises(ValueError, match="observe binds no module"):
        plugin.SGLangRolloutConfig(mode="observe", modules=("logp",))
    with pytest.raises(ValueError, match="strict mode binds every module"):
        plugin.SGLangRolloutConfig(mode="strict", modules=("logp",))


@pytest.mark.parametrize(
    ("cases", "mode", "modules"),
    [
        ({}, "observe", None),
        ({"attention": "R/P", "ffn": "R/P", "logp": "R/P"}, "observe", None),
        ({"attention": "P/R"}, "partial", ("attention",)),
        ({"attention": "R/R", "ffn": "R/P", "logp": "R/P"}, "partial", ("attention",)),
    ],
)
def test_miles_plan_maps_the_rollout_side(cases, mode, modules):
    config = plugin.SGLangRolloutConfig.from_miles_config(_miles(**cases))
    assert (config.mode, config.modules, config.readback_dir) == (mode, modules, "/r")
    assert plugin.SGLangRolloutConfig.from_environment(config.to_environment()) == config


@pytest.mark.parametrize("strict", [False, True])
def test_miles_plan_with_a_module_nothing_serves_is_refused(strict):
    every = _miles(attention="R/R", ffn="R/R", logp="R/R")
    with pytest.raises(ValueError, match=r"no RL-Kernel operator would run.*ffn \(.*logp \("):
        plugin.SGLangRolloutConfig.from_miles_config(every, strict=strict)


@pytest.mark.parametrize("module", ["ffn", "logp"])
def test_miles_plan_with_one_unserved_module_is_refused(module):
    with pytest.raises(ValueError, match=rf"no RL-Kernel operator would run.*{module} \("):
        plugin.SGLangRolloutConfig.from_miles_config(_miles(**{module: "P/R"}))


def test_miles_plan_with_every_module_served_maps_to_partial_or_strict(monkeypatch):
    _serve(monkeypatch, "experts", "lm_head")
    every = _miles(attention="R/R", ffn="R/R", logp="R/R")
    config = plugin.SGLangRolloutConfig.from_miles_config(every)
    # The modules stay named, so an engine that cannot serve one of them refuses too.
    assert (config.mode, config.modules) == ("partial", ("attention", "ffn", "logp"))
    assert plugin.SGLangRolloutConfig.from_miles_config(every, strict=True).mode == "strict"


def test_miles_plan_disabled_strict_and_readback():
    assert plugin.SGLangRolloutConfig.from_miles_config(_miles(enabled=False)) is None
    with pytest.raises(ValueError, match=r"production: \['ffn', 'logp'\]"):
        plugin.SGLangRolloutConfig.from_miles_config(_miles(attention="P/R"), strict=True)
    off = _miles(readback_dir=None, readback_disabled=True, attention="P/R")
    assert plugin.SGLangRolloutConfig.from_miles_config(off).readback_dir is None
