# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Prior-art survey for the RFC #642 GDN operators (Tasks 21 and 23).

Measures, at the Qwen3.6-35B-A3B GDN geometry (16 key heads, 32 value heads,
head dim 128, conv width 4, 8192 conv channels, BF16 activations, FP32
recurrent state), every causal-conv and recurrence implementation that the
target stack ships next to the RL-Kernel operators:

* recurrence: RL-Kernel canonical, vLLM 0.30.0 packed decode (one call per
  token), vLLM fused_recurrent with the decode gates (#744), fla
  fused_recurrent and fla chunk with miles' gate expressions, SGLang packed
  decode (one call per token);
* conv: RL-Kernel, fla ``causal_conv1d`` (miles training), vLLM and SGLang
  ``causal_conv1d_fn`` (prefill) with ``causal_conv1d_update`` (decode).

For each: FP64 accuracy, bit agreement with RL-Kernel, batch-composition
invariance, temporal-chunk invariance, prefill == per-token decode, and
median latency. Candidates whose package is missing are reported as such.
Decode-only kernels have no prefill launch: prefill == decode is n/a, and their
long inputs are timed as a per-token loop under ``ms_token_loop_*``.

    python benchmarks/operators/linear_attn/gdn_prior_art.py --out result.json
    python benchmarks/operators/linear_attn/gdn_prior_art.py --plot result.json --figdir figs/
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import traceback

import torch
import torch.nn.functional as F

H, HV, K, V, W = 16, 32, 128, 128, 4
C = 2 * H * K + HV * V
SCALE = K**-0.5
DEV = "cuda"


# --------------------------------------------------------------------------- inputs
def _gen(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def rec_inputs(lengths, seed=0, blocks=None):
    g = _gen(seed)
    tokens = sum(lengths)
    blocks = blocks or len(lengths) + 1
    qkv = torch.randn(tokens, C, generator=g).bfloat16()
    a = torch.randn(tokens, HV, generator=g).bfloat16()
    b = torch.randn(tokens, HV, generator=g).bfloat16()
    # BF16-representable parameters (the checkpoint dtype), held in FP32.
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g).bfloat16().float()
    dt_bias = torch.randn(HV, generator=g).bfloat16().float()
    bank = torch.randn(blocks, HV, V, K, generator=g) * 0.05
    slots = torch.arange(len(lengths))
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    return {
        k: v.to(DEV)
        for k, v in dict(
            qkv=qkv, a=a, b=b, A_log=A_log, dt_bias=dt_bias, bank=bank, slots=slots
        ).items()
    } | {"cu": cu}


def conv_inputs(lengths, seed=0, blocks=None):
    g = _gen(seed)
    blocks = blocks or len(lengths) + 1
    x = torch.randn(sum(lengths), C, generator=g).bfloat16()
    w = (torch.randn(C, W, generator=g) * 0.5).bfloat16()
    bank = torch.zeros(blocks, C, W - 1).bfloat16()
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    return {
        "x": x.to(DEV),
        "w": w.to(DEV),
        "bank": bank.to(DEV),
        "slots": torch.arange(len(lengths), device=DEV),
        "cu": cu,
    }


def subset(inp, seq_ids, kind):
    """Inputs restricted to some sequences, keeping their own slots."""
    cu = inp["cu"].tolist()
    rows = torch.cat([torch.arange(cu[s], cu[s + 1]) for s in seq_ids]).to(DEV)
    lengths = [cu[s + 1] - cu[s] for s in seq_ids]
    out = dict(inp)
    for key in ("qkv", "a", "b") if kind == "rec" else ("x",):
        out[key] = inp[key].index_select(0, rows)
    out["slots"] = inp["slots"][list(seq_ids)]
    out["cu"] = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    return out


def split_tokens(inp, cut, kind):
    """(first `cut` tokens, rest) of a one-sequence input."""
    first, second = dict(inp), dict(inp)
    for key in ("qkv", "a", "b") if kind == "rec" else ("x",):
        first[key], second[key] = inp[key][:cut], inp[key][cut:]
    total = int(inp["cu"][-1])
    first["cu"], second["cu"] = torch.tensor([0, cut]), torch.tensor([0, total - cut])
    return first, second


# ------------------------------------------------------------------- recurrence runners
def rlk_rec(inp):
    from rl_engine.contracts.operators.gdn import GDNContract
    from rl_engine.ops.linear_attn import gated_delta_rule_recurrent

    contract = GDNContract(H, HV, K, V, scale=SCALE)
    return gated_delta_rule_recurrent(
        inp["qkv"],
        inp["a"],
        inp["b"],
        inp["A_log"],
        inp["dt_bias"],
        inp["bank"],
        inp["slots"],
        inp["cu"],
        contract=contract,
    )


def rlk_rec_beta_rounded(inp):
    """Survey-only: the RL-Kernel kernel with SGLang's BF16-rounded beta."""
    from rl_engine.backends.shared.triton.linear_attn.gated_delta_rule import (
        launch_gated_delta_rule_recurrent,
    )

    return launch_gated_delta_rule_recurrent(
        inp["qkv"],
        inp["a"],
        inp["b"],
        inp["A_log"],
        inp["dt_bias"],
        inp["bank"],
        inp["slots"],
        inp["cu"].to(DEV),
        num_k_heads=H,
        scale=SCALE,
        use_qk_l2norm=True,
        round_beta=True,
    )


def _decode_loop(kernel, inp):
    """One packed-decode call per token position; slot 0 is the providers' null slot."""
    bank = torch.cat([inp["bank"][:1] * 0, inp["bank"]]).contiguous()
    cu = inp["cu"].tolist()
    lengths = [hi - lo for lo, hi in zip(cu, cu[1:])]
    out = torch.empty(cu[-1], HV, V, device=DEV, dtype=inp["qkv"].dtype)
    for p in range(max(lengths, default=0)):
        seqs = [s for s, n in enumerate(lengths) if p < n]
        rows = torch.tensor([cu[s] + p for s in seqs], device=DEV)
        o = torch.zeros(len(seqs), 1, HV, V, device=DEV, dtype=inp["qkv"].dtype)
        kernel(
            inp["qkv"][rows].contiguous(),
            inp["a"][rows].contiguous(),
            inp["b"][rows].contiguous(),
            inp["A_log"],
            inp["dt_bias"],
            SCALE,
            bank,
            o,
            (inp["slots"][seqs] + 1).contiguous(),
            use_qk_l2norm_in_kernel=True,
        )
        out[rows] = o[:, 0]
    return out, bank[1:]


def vllm_decode(inp):
    from vllm.third_party.flash_linear_attention.ops import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )

    return _decode_loop(fused_recurrent_gated_delta_rule_packed_decode, inp)


def sglang_decode(inp):
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )

    return _decode_loop(fused_recurrent_gated_delta_rule_packed_decode, inp)


def _split_qkv(qkv):
    t = qkv.shape[0]
    q = qkv[:, : H * K].reshape(1, t, H, K).contiguous()
    k = qkv[:, H * K : 2 * H * K].reshape(1, t, H, K).contiguous()
    v = qkv[:, 2 * H * K :].reshape(1, t, HV, V).contiguous()
    return q, k, v


def vllm_fused(inp):
    """#744: vLLM fused_recurrent (time loop in one launch) + decode-formula gates."""
    from vllm.third_party.flash_linear_attention.ops import fused_recurrent_gated_delta_rule

    from rl_engine.ops.linear_attn import gdn_gates

    q, k, v = _split_qkv(inp["qkv"])
    g, beta = gdn_gates(inp["a"], inp["b"], inp["A_log"], inp["dt_bias"])
    t = q.shape[1]
    bank = torch.cat([inp["bank"][:1] * 0, inp["bank"]]).contiguous()
    cu = inp["cu"].tolist()
    lengths = [hi - lo for lo, hi in zip(cu, cu[1:])]
    slots = (inp["slots"].long() + 1)[:, None].expand(len(lengths), max(lengths)).contiguous()
    out, _ = fused_recurrent_gated_delta_rule(
        q,
        k,
        v,
        g=g.reshape(1, t, HV),
        beta=beta.reshape(1, t, HV),
        scale=SCALE,
        initial_state=bank,
        inplace_final_state=True,
        cu_seqlens=inp["cu"].to(DEV),
        ssm_state_indices=slots,
        use_qk_l2norm_in_kernel=True,
    )
    return out.reshape(t, HV, V), bank[1:]


def _miles_gates(inp):
    beta = inp["b"].sigmoid()  # input dtype, as miles' gdn_recurrence
    g = -inp["A_log"].float().exp() * F.softplus(inp["a"].float() + inp["dt_bias"])
    return g, beta


def _fla(kernel_name, inp):
    import fla.ops.gated_delta_rule as fla_gdr

    kernel = getattr(fla_gdr, kernel_name)
    q, k, v = _split_qkv(inp["qkv"])
    g, beta = _miles_gates(inp)
    t = q.shape[1]
    init = inp["bank"][inp["slots"]].contiguous()  # [N, HV, V, K]
    out, final = kernel(
        q,
        k,
        v,
        g=g.reshape(1, t, HV),
        beta=beta.reshape(1, t, HV),
        scale=SCALE,
        initial_state=init,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        state_v_first=True,
        cu_seqlens=inp["cu"].to(DEV),
    )
    bank = inp["bank"].clone()
    bank[inp["slots"]] = final.to(bank.dtype)
    return out.reshape(t, HV, V), bank


def fla_fused(inp):
    return _fla("fused_recurrent_gated_delta_rule", inp)


def fla_chunk(inp):
    return _fla("chunk_gated_delta_rule", inp)


REC = {
    "rlk_canonical": rlk_rec,
    "vllm_packed_decode": vllm_decode,
    "vllm_fused_recurrent_744": vllm_fused,
    "fla_fused_recurrent_miles_gates": fla_fused,
    "fla_chunk_miles_gates": fla_chunk,
    "sglang_packed_decode": sglang_decode,
    "rlk_kernel_beta_rounded_survey": rlk_rec_beta_rounded,
}


# One launch per token position, so there is no prefill launch to time.
DECODE_ONLY = ("vllm_packed_decode", "sglang_packed_decode")


def rec_oracle(inp):
    qkv = inp["qkv"].double()
    head = torch.arange(HV, device=DEV) // (HV // H)
    cu = inp["cu"].tolist()
    out = torch.empty(cu[-1], HV, V, device=DEV, dtype=torch.float64)
    bank = inp["bank"].double().clone()
    for s, (lo, hi) in enumerate(zip(cu, cu[1:])):
        S = bank[inp["slots"][s]].clone()
        for t in range(lo, hi):
            q = qkv[t, : H * K].reshape(H, K)
            k = qkv[t, H * K : 2 * H * K].reshape(H, K)
            v = qkv[t, 2 * H * K :].reshape(HV, V)
            q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * SCALE
            k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            q, k = q[head], k[head]
            gate = -torch.exp(inp["A_log"].double()) * F.softplus(
                inp["a"][t].double() + inp["dt_bias"].double()
            )
            S = S * torch.exp(gate)[:, None, None]
            delta = (v - torch.einsum("hvk,hk->hv", S, k)) * torch.sigmoid(inp["b"][t].double())[
                :, None
            ]
            S = S + delta[:, :, None] * k[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", S, q)
        bank[inp["slots"][s]] = S
    return out, bank


# ------------------------------------------------------------------------ conv runners
def rlk_conv(inp):
    from rl_engine.ops.linear_attn import causal_conv1d_sequence

    with torch.no_grad():
        return causal_conv1d_sequence(inp["x"], inp["w"], inp["bank"], inp["slots"], inp["cu"])


def _with_null_slot(inp):
    """Shift every slot by one: vLLM's conv kernels skip slot 0 (NULL_BLOCK_ID)."""
    out = dict(inp)
    out["bank"] = torch.cat([torch.zeros_like(inp["bank"][:1]), inp["bank"]])
    out["slots"] = inp["slots"] + 1
    return out


def _engine_conv(fn_mod, inp, sglang):
    bank = inp["bank"].clone()
    qsl = inp["cu"].to(DEV, torch.int32)
    kwargs = dict(
        cache_indices=inp["slots"].int(),
        has_initial_state=torch.ones(len(inp["slots"]), dtype=torch.bool, device=DEV),
        activation="silu",
    )
    if sglang:
        y = fn_mod.causal_conv1d_fn(
            inp["x"].transpose(0, 1),
            inp["w"],
            None,
            bank,
            qsl,
            seq_lens_cpu=(inp["cu"][1:] - inp["cu"][:-1]).tolist(),
            **kwargs,
        )
    else:
        y = fn_mod.causal_conv1d_fn(inp["x"].transpose(0, 1), inp["w"], None, bank, qsl, **kwargs)
    return y.transpose(0, 1), bank


def _engine_conv_decode(mod, inp):
    bank = inp["bank"].clone()
    cu = inp["cu"].tolist()
    lengths = [hi - lo for lo, hi in zip(cu, cu[1:])]
    out = torch.empty_like(inp["x"])
    for p in range(max(lengths, default=0)):
        seqs = [s for s, n in enumerate(lengths) if p < n]
        rows = torch.tensor([cu[s] + p for s in seqs], device=DEV)
        out[rows] = mod.causal_conv1d_update(
            inp["x"][rows].contiguous(),
            bank,
            inp["w"],
            None,
            "silu",
            conv_state_indices=inp["slots"][seqs].int().contiguous(),
        )
    return out, bank


def sglang_fused_proj_conv_decode(inp):
    """SGLang's default decode path: fused q|k|v|z unpack + conv state update."""
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkvzba_causal_conv1d_update_contiguous,
    )

    bank = inp["bank"].clone()
    cu = inp["cu"].tolist()
    lengths = [hi - lo for lo, hi in zip(cu, cu[1:])]
    out = torch.empty_like(inp["x"])
    for p in range(max(lengths, default=0)):
        seqs = [s for s, n in enumerate(lengths) if p < n]
        rows = torch.tensor([cu[s] + p for s in seqs], device=DEV)
        x = inp["x"][rows]
        qkvz = torch.cat(
            [x, torch.zeros(len(seqs), HV * V, device=DEV, dtype=x.dtype)], 1
        ).contiguous()
        ba = torch.zeros(len(seqs), 2 * HV, device=DEV, dtype=x.dtype)
        mixed, *_ = fused_qkvzba_causal_conv1d_update_contiguous(
            qkvz,
            ba,
            bank,
            inp["w"],
            None,
            inp["slots"][seqs].int().contiguous(),
            qkv_dim=C,
            v_dim=HV * V,
            num_v_heads=HV,
            head_v_dim=V,
            activation="silu",
        )
        out[rows] = mixed
    return out, bank


def vllm_conv(inp):
    import vllm.model_executor.layers.mamba.ops.causal_conv1d as m

    y, bank = _engine_conv(m, _with_null_slot(inp), sglang=False)
    return y, bank[1:]


def vllm_conv_decode(inp):
    import vllm.model_executor.layers.mamba.ops.causal_conv1d as m

    out, bank = _engine_conv_decode(m, _with_null_slot(inp))
    return out, bank[1:]


def sglang_conv(inp):
    import sglang.kernels.ops.mamba.causal_conv1d_triton as m

    return _engine_conv(m, inp, sglang=True)


def sglang_conv_decode(inp):
    import sglang.kernels.ops.mamba.causal_conv1d_triton as m

    return _engine_conv_decode(m, inp)


def fla_conv(inp, state=None):
    from fla.modules.conv.causal_conv1d import causal_conv1d

    y, final = causal_conv1d(
        inp["x"][None],
        weight=inp["w"],
        activation="silu",
        initial_state=state,
        output_final_state=True,
        backend="triton",
        cu_seqlens=inp["cu"].to(DEV),
    )
    return y[0], final


CONV = {
    "rlk": (rlk_conv, rlk_conv),
    "fla_causal_conv1d_miles": (fla_conv, None),
    "vllm_conv1d_fn+update": (vllm_conv, vllm_conv_decode),
    "sglang_conv1d_fn+update": (sglang_conv, sglang_conv_decode),
    "sglang_conv1d_fn+fused_proj_decode": (sglang_conv, sglang_fused_proj_conv_decode),
}


def conv_oracle(inp):
    x, w = inp["x"].double(), inp["w"].double()
    cu = inp["cu"].tolist()
    out = torch.empty_like(x)
    for s, (lo, hi) in enumerate(zip(cu, cu[1:])):
        window = torch.cat([inp["bank"][inp["slots"][s]].double().T, x[lo:hi]])
        acc = sum(window[j : j + hi - lo] * w[:, j] for j in range(W))
        out[lo:hi] = acc * torch.sigmoid(acc)
    return out


# ------------------------------------------------------------------------- measuring
def _eq(x, y):
    return x.shape == y.shape and bool(
        torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
    )


def _mismatch(x, y):
    """Fraction of elements whose bits differ (same equality rule as ``_eq``)."""
    if x.shape != y.shape or x.dtype != y.dtype:
        return 1.0
    as_int = {2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
    differ = x.contiguous().view(as_int) != y.contiguous().view(as_int)
    return float(differ.float().mean().item())


def _time(fn, inp, reps=20):
    fn(inp)
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(inp)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def _guard(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - the survey records failures per cell
        message = (str(exc).splitlines() or [""])[0][:200]
        return {
            "error": f"{type(exc).__name__}: {message}" if message else type(exc).__name__,
            "trace": traceback.format_exc(limit=3)[-600:],
        }


def survey_recurrence(reps):
    acc_inp = rec_inputs([256], seed=1)
    oracle_out, oracle_bank = rec_oracle(acc_inp)
    ref_out, ref_bank = rlk_rec(acc_inp)
    try:
        sg_out, sg_bank = sglang_decode(acc_inp)
    except Exception:  # noqa: BLE001 - SGLang optional
        sg_out = sg_bank = None
    batch_inp = rec_inputs([31, 7, 64, 1, 50], seed=2)
    one = rec_inputs([64], seed=3)
    results = {}
    for name, run in REC.items():

        def measure(name=name, run=run):
            r = {}
            with torch.no_grad():
                out, bank = run(acc_inp)
                slot = acc_inp["slots"][0]
                r["max_abs_err_out"] = float((out.double() - oracle_out).abs().max())
                r["max_abs_err_state"] = float(
                    (bank[slot].double() - oracle_bank[slot]).abs().max()
                )
                r["eq_rlk_out"] = _eq(out, ref_out)
                r["eq_rlk_state"] = _eq(bank[slot], ref_bank[slot])
                r["mismatch_frac_out_vs_rlk"] = _mismatch(out, ref_out)
                if sg_out is not None:
                    r["eq_sglang_decode_out"] = _eq(out, sg_out)
                    r["eq_sglang_decode_state"] = _eq(bank[slot], sg_bank[slot])
                full_out, full_bank = run(batch_inp)
                alone_out, alone_bank = run(subset(batch_inp, [2], "rec"))
                lo, hi = batch_inp["cu"][2].item(), batch_inp["cu"][3].item()
                r["batch_invariant"] = _eq(full_out[lo:hi], alone_out) and _eq(
                    full_bank[2], alone_bank[2]
                )
                whole_out, whole_bank = run(one)
                first, second = split_tokens(one, 37, "rec")
                o1, bank1 = run(first)
                second["bank"] = bank1
                o2, bank2 = run(second)
                r["chunk_invariant"] = _eq(torch.cat([o1, o2]), whole_out) and _eq(
                    bank2, whole_bank
                )
                outs, bank_d = [], one["bank"]
                for t in range(0 if name in DECODE_ONLY else 64):
                    step = dict(one)
                    step.update(
                        qkv=one["qkv"][t : t + 1],
                        a=one["a"][t : t + 1],
                        b=one["b"][t : t + 1],
                        bank=bank_d,
                        cu=torch.tensor([0, 1]),
                    )
                    o, bank_d = run(step)
                    outs.append(o)
                # A decode-only kernel would be compared with itself: n/a.
                r["prefill_equals_decode"] = (
                    _eq(torch.cat(outs), whole_out) and _eq(bank_d, whole_bank) if outs else None
                )
                long = "ms_token_loop" if name in DECODE_ONLY else "ms_prefill"
                r[f"{long}_1x4096"] = _time(run, rec_inputs([4096], seed=4), reps)
                r[f"{long}_16x512"] = _time(run, rec_inputs([512] * 16, seed=5), reps)
                r["ms_decode_128x1"] = _time(run, rec_inputs([1] * 128, seed=6), reps)
            return r

        results[name] = _guard(measure)
    return results


def survey_conv(reps):
    acc_inp = conv_inputs([300, 5, 77], seed=11)
    oracle = conv_oracle(acc_inp)
    ref_y, ref_bank = rlk_conv(acc_inp)
    one = conv_inputs([96], seed=12)
    results = {}
    for name, (prefill, decode) in CONV.items():

        def measure(prefill=prefill, decode=decode):
            r = {}
            with torch.no_grad():
                y, bank = prefill(acc_inp)
                r["max_abs_err_out"] = float((y.double() - oracle).abs().max())
                r["eq_rlk_out"] = _eq(y, ref_y)
                r["mismatch_frac_out_vs_rlk"] = _mismatch(y, ref_y)
                alone, alone_bank = prefill(subset(acc_inp, [2], "conv"))
                lo = acc_inp["cu"][2].item()
                # fla returns states in sequence order, the others a slot bank.
                alone_row = 0 if prefill is fla_conv else 2
                r["batch_invariant"] = _eq(y[lo:], alone) and _eq(bank[2], alone_bank[alone_row])
                whole, whole_state = prefill(one)
                first, second = split_tokens(one, 41, "conv")
                if prefill is fla_conv:
                    y1, s1 = fla_conv(first)
                    y2, s2 = fla_conv(second, state=s1)
                else:
                    y1, s1 = prefill(first)
                    second["bank"] = s1
                    y2, s2 = prefill(second)
                r["chunk_invariant"] = _eq(torch.cat([y1, y2]), whole) and _eq(s2, whole_state)
                if decode is not None:
                    dec = _rlk_conv_decode if decode is rlk_conv else decode
                    yd, sd = dec(one)
                    r["decode_eq_rlk_out"] = _eq(dec(acc_inp)[0], ref_y)
                    r["prefill_equals_decode"] = _eq(yd, whole) and _eq(sd, whole_state)
                else:
                    r["prefill_equals_decode"] = None
                r["ms_prefill_1x4096"] = _time(prefill, conv_inputs([4096], seed=13), reps)
                if decode is not None:
                    dec = _rlk_conv_decode if decode is rlk_conv else decode
                    r["ms_decode_128x1"] = _time(dec, conv_inputs([1] * 128, seed=14), reps)
            return r

        results[name] = _guard(measure)
    return results


def _rlk_conv_decode(inp):
    """One RL-Kernel call per token position (decode schedule)."""
    cu = inp["cu"].tolist()
    lengths = [hi - lo for lo, hi in zip(cu, cu[1:])]
    out = torch.empty_like(inp["x"])
    bank = inp["bank"]
    for p in range(max(lengths, default=0)):
        seqs = [s for s, n in enumerate(lengths) if p < n]
        rows = torch.tensor([cu[s] + p for s in seqs], device=DEV)
        step = dict(inp)
        step.update(
            x=inp["x"][rows], bank=bank, slots=inp["slots"][seqs], cu=torch.arange(len(seqs) + 1)
        )
        y, bank = rlk_conv(step)
        out[rows] = y
    return out, bank


def environment():
    env = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
    }
    for pkg in ("triton", "vllm", "sglang", "transformers"):
        try:
            env[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            env[pkg] = None
    try:
        import fla

        env["fla"] = fla.__version__
    except ImportError:
        env["fla"] = None
    return env


# --------------------------------------------------------------------------- plotting
def plot(result_path, figdir):
    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.load(open(result_path))
    os.makedirs(figdir, exist_ok=True)
    props = ["eq_rlk_out", "batch_invariant", "chunk_invariant", "prefill_equals_decode"]
    for kind in ("recurrence", "conv"):
        rows = data[kind]
        names = list(rows)
        fig, axes = plt.subplots(
            1, 3, figsize=(16, 0.55 * len(names) + 1.8), gridspec_kw={"width_ratios": [1.3, 1, 1.2]}
        )
        ax = axes[0]
        colors = {True: "#3b8a4a", False: "#c0392b", None: "#bbbbbb"}
        for i, name in enumerate(names):
            for j, p in enumerate(props):
                val = rows[name].get(p) if "error" not in rows[name] else None
                ax.add_patch(plt.Rectangle((j, i), 0.95, 0.9, color=colors[val]))
                ax.text(
                    j + 0.47,
                    i + 0.45,
                    {True: "yes", False: "no", None: "n/a"}[val],
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                )
        ax.set_xlim(0, len(props))
        ax.set_ylim(len(names), 0)
        ax.set_xticks(
            [j + 0.47 for j in range(len(props))],
            ["bits = RLK", "batch inv.", "chunk inv.", "prefill = decode"],
            fontsize=9,
        )
        ax.set_yticks([i + 0.45 for i in range(len(names))], names, fontsize=9)
        ax.set_title("bitwise properties")
        ax = axes[1]
        errs = [rows[n].get("max_abs_err_out", float("nan")) for n in names]
        ax.barh(range(len(names)), errs, color="#4a6fa5")
        ax.set_xscale("log")
        ax.set_yticks(range(len(names)), [])
        ax.invert_yaxis()
        ax.set_title("max |out - FP64 oracle|")
        ax = axes[2]
        keys = [
            k
            for k in ("ms_prefill_1x4096", "ms_prefill_16x512", "ms_decode_128x1")
            if any(k in rows[n] for n in names)
        ]
        height = 0.8 / max(len(keys), 1)
        palette = ["#4a6fa5", "#e08e45", "#7a9e3b"]
        for j, key in enumerate(keys):
            vals = [rows[n].get(key, float("nan")) for n in names]
            ax.barh(
                [i + j * height for i in range(len(names))],
                vals,
                height=height,
                color=palette[j],
                label=key.replace("ms_", ""),
            )
        ax.set_xscale("log")
        ax.set_yticks(range(len(names)), [])
        ax.invert_yaxis()
        ax.set_title("median latency (ms)")
        ax.legend(fontsize=8, loc="lower right")
        env = data["environment"]
        fig.suptitle(f"GDN {kind} prior art at Qwen3.6 geometry - {env['device']}", fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{figdir}/gdn_{kind}_prior_art.png", dpi=130)
        plt.close(fig)


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    parser.add_argument("--reps", type=_positive_int, default=20)
    parser.add_argument("--plot")
    parser.add_argument("--figdir", default=".")
    args = parser.parse_args()
    if args.plot:
        plot(args.plot, args.figdir)
        return
    result = {
        "environment": environment(),
        "geometry": {"H": H, "HV": HV, "K": K, "V": V, "W": W, "C": C},
        "recurrence": survey_recurrence(args.reps),
        "conv": survey_conv(args.reps),
    }
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
