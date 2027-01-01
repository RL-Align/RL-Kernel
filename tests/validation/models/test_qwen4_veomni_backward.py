# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Exercise the VeOmni calling convention without a VeOmni dependency."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rl_engine.models.qwen4.spec import LAYER_TYPES
from rl_engine.validation.models.qwen4_veomni_backward import VeOmniBackward, check_veomni_backward
from tests.validation.models.qwen4_chain_fixture import IDS, SEED, H, roundtrip


class Mix(nn.Module):
    def forward(self, x):
        return x.unflatten(-1, (4, H)).mean(-2), x, None


class Indexer(nn.Module):
    def __init__(self):
        super().__init__()
        self.index_qk_proj = nn.Linear(H, H, bias=False)
        self.q_layernorm = nn.RMSNorm(H)
        self.k_layernorm = nn.RMSNorm(H)

    def forward(self, x):
        n = x.size(1)
        ids = torch.arange(n, dtype=torch.int32)
        return F.pad(ids.expand(1, n, n).masked_fill(ids > ids[:, None], -1), (0, 19 - n), value=-1)


class Quant(nn.Module):
    def forward(self, k, v, *, stage):
        self.last_provenance = SimpleNamespace(
            kv_fp4_enabled=True,
            ste_mode="identity",
            kv_fp4_scale_hash="test",
            backend="standalone_pytorch",
        )
        return roundtrip(k), roundtrip(v)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.indexer = Indexer()
        self.kv_fp4_fake_quant = Quant()
        self.kv = nn.Linear(H, 2 * H)

    def forward(self, x):
        self.indexer(x)
        k, v = self.kv(x).unsqueeze(1).chunk(2, dim=-1)
        k, v = self.kv_fp4_fake_quant(k, v, stage="post_qk_norm_post_rope")
        return F.scaled_dot_product_attention(x[:, None], k, v, is_causal=True)[:, 0], None


class Experts(nn.Module):
    def forward(self, x, ids, weights):
        return x * weights[:, :1]


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = Experts()
        self.router = nn.Linear(H, 2)

    def forward(self, x):
        weights = self.router(x[0]).softmax(-1)
        ids = torch.arange(2).expand_as(weights)
        return self.experts(x[0], ids, weights)[None]


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=4,
            layer_types=LAYER_TYPES[:4],
            hc_count=4,
            split_ngram_parts=1,
            num_experts=2,
            num_experts_per_tok=2,
            hidden_size=H,
            vocab_size=32,
            indexer_budget=16,
            indexer_compress_ratio=4,
            num_key_value_heads=1,
            head_dim=H,
        )
        self.embed_tokens = nn.Embedding(32, H)
        self.layers = nn.ModuleList()
        for i in range(4):
            layer = nn.Module()
            layer.attn_hyper_connection = Mix()
            layer.mlp_hyper_connection = Mix()
            layer.mlp = MoE()
            layer.ple = None
            if i == 1:
                layer.ple = nn.Module()
                layer.ple.value_proj = nn.Linear(H, H)
                emb = layer.ple.ple_embedding = nn.Module()
                emb.ngram_embedding = nn.ModuleDict({"shard_0": nn.Embedding(32, H, _freeze=True)})
                for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                    emb.register_buffer(name, torch.arange(3))
            if i < 3:
                layer.linear_attn = nn.Linear(H, H)
            else:
                layer.self_attn = Attention()
            self.layers.append(layer)

    def forward(self, *, input_ids, use_cache):
        assert not use_cache and torch.is_grad_enabled()
        x = self.embed_tokens(input_ids).repeat(1, 1, 4)
        for layer in self.layers:
            if layer.ple:
                rows = layer.ple.ple_embedding.ngram_embedding["shard_0"](input_ids)
                x = x + layer.ple.value_proj(rows).repeat(1, 1, 4)
            h, _, _ = layer.attn_hyper_connection(x)
            y = layer.linear_attn(h) if hasattr(layer, "linear_attn") else layer.self_attn(h)[0]
            x = x + y.repeat(1, 1, 4)
            h, _, _ = layer.mlp_hyper_connection(x)
            x = x + layer.mlp(h).repeat(1, 1, 4)
        return SimpleNamespace(last_hidden_state=x[..., :H])


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(923)
        return VeOmniBackward(Decoder(), nn.Linear(H, 32)).eval()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_next_token_replay(model, stream, shared, tmp_path):
    model.bfloat16()
    other = model if shared else copy.deepcopy(model)
    report = check_veomni_backward(
        model, other, IDS, SEED[:-1], exact=True, scratch_dir=tmp_path if stream else None
    )
    assert report.passed and report.comparisons[0].shape == (len(IDS) - 1,)
    assert len(report.unused_parameters) == 3
    assert set(report.unused_parameters) == set(model.unused)
    assert "param.model.language_model.layers.1.ple.value_proj.weight" in report.violations
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stream", [False, True])
def test_materialized_indexer_zero_fails(model, tmp_path, stream):
    other = copy.deepcopy(model)
    leaf = other.get_parameter(other.unused[0])
    old = leaf.grad = torch.ones_like(leaf)
    other.lm_head.register_forward_hook(lambda m, a, y: y + leaf.sum() * 0)
    with pytest.raises(ValueError, match="index_qk_proj.weight: unexpected gradient"):
        check_veomni_backward(
            model, other, IDS, SEED[:-1], scratch_dir=tmp_path if stream else None
        )
    assert leaf.grad is old and not list(tmp_path.iterdir())


@pytest.mark.parametrize("site", ["routes", "selection", "metadata", "ste", "table"])
def test_invalid_live_request(model, site):
    other = copy.deepcopy(model)
    layers = other.model.language_model.layers
    if site == "routes":
        layers[0].mlp.experts.register_forward_pre_hook(lambda m, a: (a[0], a[1].flip(1), a[2]))
        error = "routes: replay decisions differ"
    elif site == "selection":
        layers[3].self_attn.indexer.register_forward_hook(lambda m, a, y: y.flip(-1))
        error = "selection: replay decisions differ"
    elif site == "metadata":
        layers[1].ple.ple_embedding.layer_multipliers.add_(1)
        error = "lookup metadata"
    elif site == "ste":
        layers[3].self_attn.kv_fp4_fake_quant.register_forward_hook(
            lambda m, a, y: (y[0].detach(), y[1])
        )
        error = "detached"
    else:
        other.get_parameter(other.frozen_ple[0]).requires_grad_()
        error = "frozen"
    with pytest.raises(ValueError, match=error):
        check_veomni_backward(model, other, IDS, SEED[:-1])
    assert not other._forward_hooks and not layers[1].attn_hyper_connection._forward_pre_hooks


@pytest.mark.parametrize("site", ["tied", "placement", "quant", "causality", "duplicates", "train"])
def test_reject_invalid_provider(model, site):
    text = model.model.language_model
    attn = text.layers[3].self_attn
    if site == "tied":
        model.lm_head.weight = nn.Parameter(text.embed_tokens.weight.detach())
        error = "untied"
    elif site == "placement":
        text.layers[0].ple = nn.Identity().eval()
        error = "PLE placement"
    elif site == "quant":
        del attn.kv_fp4_fake_quant
        error = "QW4-07"
    elif site == "causality":
        attn.indexer.register_forward_hook(lambda m, a, y: y.fill_(2))
        error = "causal"
    elif site == "duplicates":
        attn.indexer.register_forward_hook(lambda m, a, y: y.clamp_max_(0))
        error = "duplicate"
    else:
        text.layers[0].mlp.train()
        error = "eval mode"
    with pytest.raises(ValueError, match=error):
        model(IDS)
    assert not text.layers[0].attn_hyper_connection._forward_hooks


def test_next_token_accuracy_and_alignment(model):
    from rl_engine.validation.models.qwen4_ws1_backward_chain import check_backward_chain

    other = copy.deepcopy(model)
    assert check_veomni_backward(model, other, IDS, SEED[:-1]).passed
    with pytest.raises(ValueError, match="matching"):
        check_backward_chain(
            model,
            other,
            IDS,
            IDS[:-1],
            SEED[:-1],
            num_layers=4,
            frozen_ple=model.frozen_ple,
            unused_parameters=model.unused,
        )
    for invalid in (("unknown",), model.frozen_ple, model.unused * 2):
        with pytest.raises(ValueError, match="unique trainable"):
            check_backward_chain(
                model,
                other,
                IDS,
                IDS[1:],
                SEED[:-1],
                num_layers=4,
                frozen_ple=model.frozen_ple,
                unused_parameters=invalid,
            )


def test_live_provenance_and_rejected_fallback(model):
    model(IDS)
    first = model.provenance
    assert [item["layer_id"] for item in first] == list(range(4))
    assert first[0]["activation_dtypes"]["gdn"] == "torch.float32"
    assert first[3]["kv"]["actual_backend"] == "standalone_pytorch"
    assert first[3]["kv"]["scale_hash"] == "test"
    assert first[3]["kv"]["fallback_state"] is None
    model.model.language_model.layers[3].self_attn.kv_fp4_fake_quant.require_cuda_backend = True
    with pytest.raises(ValueError, match="unexpected K/V profile"):
        model(IDS)
    assert model.provenance[3]["kv"]["fallback_state"] is True
    assert first[3]["kv"]["fallback_state"] is None


def test_reject_stale_kv_provenance(model):
    hook = model.model.language_model.layers[3].self_attn.kv_fp4_fake_quant
    hook.call_count = 1
    hook.require_cuda_backend = True

    def stale(module, args, output):
        module.last_provenance.backend = "qw4_21_cuda"

    hook.register_forward_hook(stale)
    with pytest.raises(ValueError, match="layers.3.qsa: unexpected K/V profile"):
        model(IDS)
