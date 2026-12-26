# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent eager FP64 Muse Glimmer text forward, written from the manifest's
``frozen_semantics`` and HF tensor names only.

It shares no code with ``rl_engine.models.muse_glimmer.model`` or ``rl_engine.ops``: tensors are
read by their HF names and every constant comes from the text config through the source the
frozen semantics names. A form it does not implement fails an assertion instead of being
guessed, so a manifest change cannot silently pass. It judges composition (norm placement,
eps, gates, RoPE layers, window, head transform) within a tolerance, not bytes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
from torch import Tensor

PREFIX = "model.language_model."
F64 = torch.float64


def _check_forms(sem: Mapping) -> None:
    embedding, decoder, final = sem["embedding"], sem["decoder_norm"], sem["final_norm"]
    assert embedding["form"] == "weightless_rmsnorm_after_lookup"
    assert embedding["scale_by_sqrt_hidden"] is False
    assert decoder["form"] == "centered_rmsnorm_one_plus_weight"
    assert final["form"] == "rmsnorm_times_weight"
    assert sem["norm_residual_order"] == [
        "input_layernorm",
        "self_attn",
        "post_attention_layernorm",
        "residual_add",
        "pre_feedforward_layernorm",
        "mlp",
        "post_feedforward_layernorm",
        "residual_add",
    ]
    qk = sem["qk_norm"]
    assert qk["form"] == "weightless_rmsnorm_per_head" and qk["applies_to"] == ["q", "k"]
    assert qk["k_scale"] is None
    assert qk["order"] == ["proj", "qk_norm", "q_scale", "rope", "kv_cache_write"]
    assert sem["attention"]["softmax_scale"] == "head_dim**-0.5"
    rope = sem["rope"]
    assert (rope["type"], rope["layout"], rope["layers"]) == (
        "default",
        "rotate_half",
        "sliding_attention",
    )
    assert rope["layer_rope_theta_zero_means"] == "nope"
    gate = sem["output_gate"]
    assert (gate["form"], gate["granularity"], gate["input"], gate["bias"]) == (
        "sigmoid",
        "elementwise",
        "input_layernorm_output",
        False,
    )
    assert gate["applied_to"] == "flattened_attention_output_before_o_proj"
    assert sem["local_window"]["mask"] == "attend iff 0 <= q_pos - k_pos < sliding_window"
    assert sem["local_window"]["positions"] == "absolute"
    assert sem["global_layers"] == {"mask": "causal", "positional_encoding": "none"}
    assert (sem["ffn"]["form"], sem["ffn"]["activation"]) == ("swiglu", "silu")
    assert sem["ffn"]["order"] == "down(silu(gate(x)) * up(x))"
    assert sem["logits"]["formula"] == "T * tanh(z * output_multiplier / T)"


def _rms(x: Tensor, eps: float) -> Tensor:
    return x * (x.pow(2).mean(-1, keepdim=True) + eps).pow(-0.5)


def _rope(x: Tensor, positions: Tensor, theta: float, channels: int) -> Tensor:
    d = x.shape[-1]
    assert channels == d, "partial rotary is not a frozen form"
    inv = theta ** (-torch.arange(0, d, 2, dtype=F64, device=x.device) / d)
    angle = positions.to(F64)[:, None] * inv[None]
    cos, sin = (torch.cat((f, f), -1)[:, None, :] for f in (angle.cos(), angle.sin()))
    half = torch.cat((-x[..., d // 2 :], x[..., : d // 2]), -1)
    return x * cos + half * sin


def _attention(q: Tensor, k: Tensor, v: Tensor, scale: float, window: int | None) -> Tensor:
    """One whole sequence from position 0: ``q [T, Hq, D]``, ``k/v [T, Hk, D]``."""
    t, hq, _ = q.shape
    group = hq // k.shape[1]
    k, v = (x.repeat_interleave(group, dim=1) for x in (k, v))
    pos = torch.arange(t, device=q.device)
    lag = pos[:, None] - pos[None, :]
    visible = lag >= 0
    if window is not None:
        visible &= lag < window
    out = torch.empty_like(q)
    for h in range(hq):
        s = (q[:, h] @ k[:, h].T) * scale
        p = torch.softmax(s.masked_fill(~visible, float("-inf")), dim=-1)
        out[:, h] = p @ v[:, h]
    return out


class MuseOracle:
    """FP64 Muse text model over HF-named tensors ``get`` (a mapping or a getter).

    :meth:`hidden` runs embedding, layers and final norm; :meth:`embed`, :meth:`layer` and
    :meth:`final_norm` are its stages, for teacher-forced per-layer checks. ``x`` is always the
    HF hidden state (the residual stream) of packed whole sequences ``lens``.
    """

    def __init__(
        self,
        get: Callable[[str], Tensor] | Mapping[str, Tensor],
        text: Mapping,
        sem: Mapping,
        *,
        device: torch.device | str = "cpu",
    ):
        _check_forms(sem)
        self.fetch = get.__getitem__ if isinstance(get, Mapping) else get
        self.text, self.sem, self.device = text, sem, torch.device(device)

    def w(self, name: str) -> Tensor:
        return self.fetch(PREFIX + name).to(device=self.device, dtype=F64)

    def eps(self, source: str) -> float:
        return float(self.text[source])

    def _norm(self, prefix: str, name: str, x: Tensor) -> Tensor:
        eps = self.eps(self.sem["decoder_norm"]["eps"][name])
        return _rms(x, eps) * (1.0 + self.w(f"{prefix}{name}.weight"))

    def embed(self, input_ids: Tensor) -> Tensor:
        table = self.fetch(PREFIX + "embed_tokens.weight")
        x = table[input_ids.to(table.device)].to(device=self.device, dtype=F64)
        return _rms(x, self.eps(self.sem["embedding"]["norm_eps_source"]))

    def layer(self, i: int, x: Tensor, lens: Sequence[int]) -> Tensor:
        text, sem = self.text, self.sem
        prefix, kind = f"layers.{i}.", text["layer_types"][i]
        theta = float(text["layer_rope_theta"][i])
        assert (theta != 0) == (kind == sem["rope"]["layers"]), "RoPE schedule mismatch"
        d = int(text["head_dim"])
        hq, hk = int(text["num_attention_heads"]), int(text["num_key_value_heads"])
        qk_eps = self.eps(sem["qk_norm"]["eps_source"])
        x = x.to(device=self.device, dtype=F64)
        u = self._norm(prefix, "input_layernorm", x)
        t = u.shape[0]
        q = (u @ self.w(prefix + "self_attn.q_proj.weight").T).view(t, hq, d)
        k = (u @ self.w(prefix + "self_attn.k_proj.weight").T).view(t, hk, d)
        v = (u @ self.w(prefix + "self_attn.v_proj.weight").T).view(t, hk, d)
        q = _rms(q, qk_eps) * float(text[sem["qk_norm"]["q_scale"]])
        k = _rms(k, qk_eps)
        window = int(text["sliding_window"]) if kind == "sliding_attention" else None
        rows, first = [], 0
        for n in lens:
            sl = slice(first, first + n)
            qs, ks = q[sl], k[sl]
            if theta:
                pos = torch.arange(n, device=self.device)
                qs = _rope(qs, pos, theta, int(sem["rope"]["rotated_channels"]))
                ks = _rope(ks, pos, theta, int(sem["rope"]["rotated_channels"]))
            rows.append(_attention(qs, ks, v[sl], d**-0.5, window))
            first += n
        attn = torch.cat(rows).reshape(t, hq * d)
        attn = attn * torch.sigmoid(u @ self.w(prefix + "self_attn.gate_proj.weight").T)
        o = attn @ self.w(prefix + "self_attn.o_proj.weight").T
        x = x + self._norm(prefix, "post_attention_layernorm", o)
        m = self._norm(prefix, "pre_feedforward_layernorm", x)
        act = torch.nn.functional.silu(m @ self.w(prefix + "mlp.gate_proj.weight").T)
        y = (act * (m @ self.w(prefix + "mlp.up_proj.weight").T)) @ self.w(
            prefix + "mlp.down_proj.weight"
        ).T
        return x + self._norm(prefix, "post_feedforward_layernorm", y)

    def final_norm(self, x: Tensor) -> Tensor:
        x = x.to(device=self.device, dtype=F64)
        return _rms(x, self.eps(self.sem["final_norm"]["eps_source"])) * self.w("norm.weight")

    def hidden(self, input_ids: Tensor, lens: Sequence[int], *, layers: int | None = None):
        """FP64 final-normed hidden ``[T, hidden]``."""
        x = self.embed(input_ids)
        n = int(self.text["num_hidden_layers"]) if layers is None else int(layers)
        for i in range(n):
            x = self.layer(i, x, lens)
        return self.final_norm(x)

    def selected_logprob(self, hidden: Tensor, targets: Tensor) -> Tensor:
        lm_head = self.fetch("lm_head.weight")
        return oracle_selected_logprob(hidden, lm_head, targets, self.text, self.sem)


def oracle_selected_logprob(
    hidden: Tensor, lm_head: Tensor, targets: Tensor, text: Mapping, sem: Mapping, *, chunk=16384
) -> Tensor:
    """FP64 ``log_softmax(T * tanh(z * m / T))[target]``, vocabulary in chunks."""
    cap = float(text[sem["logits"]["T"]])
    m = float(text["output_multiplier"])
    h, targets = hidden.to(F64), targets.to(hidden.device)
    lse = torch.full((h.shape[0],), float("-inf"), dtype=F64, device=h.device)
    picked = torch.empty_like(lse)
    for lo in range(0, lm_head.shape[0], chunk):
        z = h @ lm_head[lo : lo + chunk].to(device=h.device, dtype=F64).T
        logits = cap * torch.tanh(z * m / cap)
        lse = torch.logaddexp(lse, torch.logsumexp(logits, -1))
        inside = (targets >= lo) & (targets < lo + logits.shape[1])
        rows = inside.nonzero().flatten()
        picked[rows] = logits[rows, targets[rows] - lo]
    return picked - lse
