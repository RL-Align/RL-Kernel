# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reduced QW4-31 graph for testing the validator, independent of unmerged operators.

One short request, replayed route IDs, and all causal QSA blocks selected. Width,
rank, expert count and vocabulary are deliberately small. No checkpoint loader.
"""

import copy

import torch
from torch import nn
from torch.nn import functional as F

from rl_engine.kernels.ops.pytorch.mhc.dsv4_mhc import fma_f32
from rl_engine.models.qwen4.spec import LAYER_TYPES, OFFICIAL_FINGERPRINT
from rl_engine.moe.mx_format import e2m1_decode, e2m1_encode
from rl_engine.validation.models.qwen4_ws1_backward_chain import check_backward_chain
from tests.validation.models.qwen4_gdn_fixture import TinyGDN

H = 16
C = OFFICIAL_FINGERPRINT["hc_count"]
IDS = torch.tensor([1, 4, 2, 9, 7, 3, 4, 2, 5, 6, 7])
SEED = torch.linspace(-0.3, 0.5, len(IDS))
TABLE = "layers.1.ple.table.weight"


class StreamNorm(nn.Module):
    """Normalize each stream independently, with distinct channel weights."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(C, H))

    def forward(self, x):
        normalized = F.rms_norm(x.float(), (H,), eps=1e-6)
        return (normalized * (1 + self.weight.float())).to(x.dtype)


class HC(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = StreamNorm()
        self.down = nn.Linear(C * H, 8 + C, bias=False)
        self.up = nn.Linear(8, C * H, bias=False)

    def forward(self, streams, *, golden):
        normalized = self.norm(streams)
        low, injection = self.down(normalized.flatten(1)).split((8, C), -1)
        gates = self.up(F.silu(low.float() / C).to(low.dtype)).view_as(streams)
        if golden:
            mixed = torch.zeros_like(streams[:, 0], dtype=torch.float32)
            for i in range(C):
                mixed = torch.addcmul(
                    mixed, normalized[:, i].float(), gates[:, i].float().sigmoid()
                )
            mixed = mixed / C
        else:
            mixed = (normalized.float() * gates.float().sigmoid()).mean(1)
        gain = 2 * (injection.float() / C).sigmoid()
        return mixed.to(streams.dtype), gain.unsqueeze(-1)


class PLE(nn.Module):
    """Precomputed lookup IDs; only the table stays frozen."""

    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(32, H, _freeze=True)
        self.key = nn.Linear(H, C * H, bias=False)
        self.value = nn.Linear(H, H, bias=False)
        self.norm_key = StreamNorm()
        self.norm_query = StreamNorm()
        self.norm_conv = StreamNorm()
        self.conv = nn.Conv1d(C * H, C * H, 4, dilation=3, groups=C * H, bias=False)

    def forward(self, x, ids):
        embedding = self.table(ids).to(x.dtype)
        key = self.norm_key(self.key(embedding).view_as(x))
        dot = (key * self.norm_query(x)).sum(-1, keepdim=True) / H**0.5
        gate = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()
        gated = gate * self.value(embedding)[:, None, :]
        conv = self.conv(F.pad(self.norm_conv(gated).flatten(1).T, (9, 0)))
        return x + (gated + F.silu(conv.T).reshape_as(x))


def roundtrip(x):
    # One E4M3FN scale per 16 values, E2M1 codes, identity STE.
    data = x.detach().float().reshape(-1, 16)
    scale = (data.abs().amax(-1, keepdim=True) * (1 / 6)).clamp(2**-9, 448)
    scale = scale.to(torch.float8_e4m3fn).float()
    restored = e2m1_decode(e2m1_encode(data / scale)) * scale
    # Subtracting positive zero preserves negative zero in the quantized value.
    return restored.view_as(x).to(x.dtype) - (x.detach() - x)


class QSA(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkvg = nn.Linear(H, 6 * H, bias=False)
        self.q_norm = nn.RMSNorm(H, eps=1e-6)
        self.k_norm = nn.RMSNorm(H, eps=1e-6)
        self.out = nn.Linear(2 * H, H, bias=False)
        self.quantize_k = self.quantize_v = roundtrip

    @staticmethod
    def rotate(x):
        # In text the three mRoPE axes have equal positions. Rotate 1/4 of d.
        theta = OFFICIAL_FINGERPRINT["rope_parameters"]["rope_theta"]
        freq = torch.tensor([1.0, theta**-0.5], device=x.device)
        angle = torch.arange(x.size(1), device=x.device)[:, None] * freq
        a, b, rest = x.float().split((2, 2, H - 4), -1)
        c, s = angle.cos(), angle.sin()
        return torch.cat((a * c - b * s, b * c + a * s, rest), -1).to(x.dtype)

    def forward(self, x, trace, *, golden):
        q, k, v, gate = self.qkvg(x).split((2 * H, H, H, 2 * H), -1)
        q = self.rotate(self.q_norm(q.reshape(-1, 2, H).transpose(0, 1)))
        k = self.rotate(self.k_norm(k[None]))
        v = v[None]
        trace["qsa.k_in"], trace["qsa.v_in"] = k, v
        k, v = self.quantize_k(k), self.quantize_v(v)
        trace["qsa.k_out"], trace["qsa.v_out"] = k, v
        if golden:
            # Explicit causal attention vs the candidate's SDPA VJP.
            scores = q @ k.transpose(-2, -1) / H**0.5
            mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
            y = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v
        else:
            y = F.scaled_dot_product_attention(q, k.expand_as(q), v.expand_as(q), is_causal=True)
        return self.out(y.transpose(0, 1).flatten(1) * gate.sigmoid())


class MoE(nn.Module):
    """Two replayed routed experts and one gated shared expert."""

    def __init__(self):
        super().__init__()
        self.router = nn.Linear(H, 4, bias=False)
        self.gate_up = nn.Linear(H, 3 * 2 * H, bias=False)
        self.down = nn.Parameter(torch.randn(3, H, H) / H**0.5)
        self.shared_gate = nn.Linear(H, 1, bias=False)

    def forward(self, x):
        routes = self.router(x).float().softmax(-1)[:, (0, 2)]
        routes = routes / routes.sum(-1, keepdim=True)
        weights = torch.cat((routes, self.shared_gate(x).float().sigmoid()), -1)
        gate, up = self.gate_up(x).view(-1, 3, 2 * H).chunk(2, -1)
        experts = torch.einsum("teh,eoh->teo", F.silu(gate) * up, self.down)
        return (weights[..., None] * experts.float()).sum(1).to(x.dtype)


def write_back(streams, gain, update):
    """FP32 FMA with one residual cast, and the FP32 multiply-add VJP."""
    residual = streams.float()
    pending = update[:, None, :].float()
    # The software FMA uses nextafter, which has no autograd derivative.
    with torch.no_grad():
        fused = fma_f32(gain, pending, residual)
    linear = residual + gain * pending
    return (fused - (linear.detach() - linear)).to(streams.dtype)


class Layer(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.ple = PLE() if i + 1 in OFFICIAL_FINGERPRINT["ple_layer_ids"] else None
        self.hc_attention = HC()
        self.attention = TinyGDN(H) if LAYER_TYPES[i] == "linear_attention" else QSA()
        self.hc_moe = HC()
        self.moe = MoE()

    def forward(self, x, ids, *, golden):
        trace = {}
        if self.ple is not None:
            x = trace["ple"] = self.ple(x, ids)
        mixed, gain = self.hc_attention(x, golden=golden)
        trace["hc_attention"] = mixed
        if isinstance(self.attention, TinyGDN):
            update = trace["gdn"] = self.attention(mixed, golden=golden)
        else:
            update = trace["qsa"] = self.attention(mixed, trace, golden=golden)
        x = write_back(x, gain, update)
        mixed, gain = self.hc_moe(x, golden=golden)
        trace["hc_moe"] = mixed
        update = trace["moe"] = self.moe(mixed)
        return write_back(x, gain, update), trace


class TinyChain(nn.Module):
    def __init__(self, num_layers=4):
        super().__init__()
        self.golden = False
        self.embedding = nn.Embedding(32, H)
        self.layers = nn.ModuleList(Layer(i) for i in range(num_layers))
        self.norm = nn.RMSNorm(H, eps=1e-6)
        self.lm_head = nn.Linear(H, 32, bias=False)

    def forward(self, ids):
        x = self.embedding(ids)[:, None, :].expand(-1, C, -1)
        trace = {}
        for i, layer in enumerate(self.layers):
            x, local = layer(x, ids, golden=self.golden)
            trace.update({f"layers.{i}.{name}": t for name, t in local.items()})
        return self.lm_head(self.norm(x.mean(1))), trace


def models(dtype=torch.float32, depth=4, exact=False):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(923)
        candidate = TinyChain(depth).to(dtype)
    golden = copy.deepcopy(candidate)
    if not exact:
        golden.float()
        golden.golden = True
    return golden, candidate


def check(golden, candidate, *, ids=IDS, seed=SEED, exact=False, scratch_dir=None):
    return check_backward_chain(
        golden,
        candidate,
        ids,
        ids.roll(-1),
        seed,
        num_layers=len(candidate.layers),
        frozen_ple=(TABLE,),
        exact=exact,
        scratch_dir=scratch_dir,
    )
