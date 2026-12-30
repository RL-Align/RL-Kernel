# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #923 QW4-17: Qwen4-35B-A3B GDN recurrent decode on real weights.

Loads ``model.language_model.layers.<L>.linear_attn.*`` from the pinned
checkpoint (``configs/models/qwen4_35b_a3b.json``) and drives the real decode
inputs: seeded hidden states through the real ``in_proj_qkv`` / ``in_proj_a`` /
``in_proj_b`` and the real ``conv1d`` (SiLU), with the real ``A_log`` and
``dt_bias``. For FP32 state (the config's ``mamba_ssm_dtype``, vLLM's default
for this model) and BF16 state (``--mamba-ssm-cache-dtype bfloat16``) it
reports:

1. ``chain``: ``gated_delta_rule_recurrent`` prefill of several prompts, then
   ``--steps`` in-place ``gated_delta_rule_decode_`` steps, bitwise against one
   recurrent call over prompt + decode tokens (outputs and state);
2. ``batch_invariance``: a sequence decoded alone equals the same sequence in a
   batch of ``--batch`` with permuted slots, bit for bit;
3. ``tp_head_shards``: per-rank decode at TP 2/4/8 (``flat_qkv_tp_index`` rows,
   the rank's A_log/dt_bias/state heads) equals the slice of the full decode;
4. ``cuda_graph``: a captured decode step replayed over the chain equals eager;
5. ``vs_fp64``: decode outputs and final state against an FP64 recurrence; the
   FP32-state output error is gated at 4x the BF16 rounding of the FP64
   output. BF16 state is a named profile difference: its error and its
   distance from the FP32-state outputs are reported per decode step, not
   gated;
6. ``vllm_decode`` (needs vLLM; reported): vLLM's
   ``fused_recurrent_gated_delta_rule_packed_decode`` run over the same decode
   steps from the same prefill state; per-step output and state bit agreement;
7. ``timing``: one decode step at several batch sizes on a 513-slot bank:
   in-place decode, the functional recurrence (copies the bank) and vLLM, all
   given FP32 ``A_log``/``dt_bias`` (vLLM keeps an FP32 ``A_log`` parameter).

    python tools/validation/models/qwen4/qwen4_gdn_recurrent_decode_check.py \\
        --weights <dir with config.json, index and the layer's shards> --out report.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_gdn_projection_conv_check import (  # noqa: E402
    MANIFEST,
    bits,
    checkpoint_report,
    expected_tensors,
    load_layer,
    rel,
    same_bits,
    tensor_sha256,
)

from rl_engine.contracts.operators.gdn import GDNContract  # noqa: E402
from rl_engine.ops.linear_attn import (  # noqa: E402
    GDNProjectionGeometry,
    causal_conv1d_sequence,
    flat_qkv_tp_index,
    gated_delta_rule_decode_,
    gated_delta_rule_recurrent,
)

STATE_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
TP_SIZES = (2, 4, 8)


class Layer:
    """Real-weight decode inputs for one GDN layer."""

    def __init__(self, w, geom: GDNProjectionGeometry, seed: int, dev):
        self.w, self.geom, self.dev = w, geom, dev
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.hidden_size = w["in_proj_qkv.weight"].shape[1]
        self.contract = GDNContract(
            geom.num_k_heads,
            geom.num_v_heads,
            geom.head_k_dim,
            geom.head_v_dim,
            scale=geom.head_k_dim**-0.5,
            use_qk_l2norm=True,
        )
        self.A_log, self.dt_bias = w["A_log"], w["dt_bias"]

    def tokens(self, lengths: list[int]):
        """Post-conv ``mixed_qkv`` and ``a``/``b`` for packed fresh sequences."""
        T = sum(lengths)
        h = (torch.randn(T, self.hidden_size, generator=self.gen) * 0.5).bfloat16().to(self.dev)
        raw = F.linear(h, self.w["in_proj_qkv.weight"])
        conv_w = self.w["conv1d.weight"][:, 0]
        bank = torch.zeros(
            len(lengths), raw.shape[1], conv_w.shape[1] - 1, dtype=raw.dtype, device=self.dev
        )
        cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
        mixed, _ = causal_conv1d_sequence(
            raw, conv_w, bank, torch.arange(len(lengths), device=self.dev), cu
        )
        a = F.linear(h, self.w["in_proj_a.weight"])
        b = F.linear(h, self.w["in_proj_b.weight"])
        return mixed, a, b, cu


def recurrent(L, qkv, a, b, bank, slots, cu, A_log=None, dt_bias=None, contract=None):
    with torch.no_grad():
        return gated_delta_rule_recurrent(
            qkv,
            a,
            b,
            L.A_log if A_log is None else A_log,
            L.dt_bias if dt_bias is None else dt_bias,
            bank,
            slots,
            cu,
            contract=contract or L.contract,
        )


def decode(L, qkv, a, b, bank, slots, A_log=None, dt_bias=None, contract=None, out=None):
    with torch.no_grad():
        return gated_delta_rule_decode_(
            qkv,
            a,
            b,
            L.A_log if A_log is None else A_log,
            L.dt_bias if dt_bias is None else dt_bias,
            bank,
            slots,
            contract=contract or L.contract,
            out=out,
        )


def chain_rows(prompts, steps):
    """Row ids of each sequence's prompt and of each decode step in the packed P+D layout."""
    total = [p + steps for p in prompts]
    starts = [0, *torch.tensor(total).cumsum(0).tolist()][:-1]
    pre = torch.cat([torch.arange(s, s + p) for s, p in zip(starts, prompts, strict=True)])
    dec = [
        torch.tensor([s + p + k for s, p in zip(starts, prompts, strict=True)])
        for k in range(steps)
    ]
    return total, pre, dec


def fp64_recurrence(L, qkv, a, b, state0):
    """Independent FP64 recurrence of one sequence; returns per-token outputs and final state."""
    g = L.geom
    h, hv, kd, vd = g.num_k_heads, g.num_v_heads, g.head_k_dim, g.head_v_dim
    qkv, a, b = qkv.double().cpu(), a.double().cpu(), b.double().cpu()
    A_log, dt_bias = L.A_log.double().cpu(), L.dt_bias.double().cpu()
    S = state0.double().cpu().clone()
    head = torch.arange(hv) // (hv // h)
    outs = []
    for t in range(qkv.shape[0]):
        q = qkv[t, : h * kd].reshape(h, kd)
        k = qkv[t, h * kd : 2 * h * kd].reshape(h, kd)
        v = qkv[t, 2 * h * kd :].reshape(hv, vd)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * kd**-0.5
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        q, k = q[head], k[head]
        gate = -torch.exp(A_log) * F.softplus(a[t] + dt_bias)
        S = S * torch.exp(gate)[:, None, None]
        delta = (v - torch.einsum("hvk,hk->hv", S, k)) * torch.sigmoid(b[t])[:, None]
        S = S + delta[:, :, None] * k[:, None, :]
        outs.append(torch.einsum("hvk,hk->hv", S, q))
    return torch.stack(outs), S


def chain_checks(L, args, dev):
    prompts = [args.prompt, args.prompt // 2 + 3, 1, 17]
    steps = args.steps
    total, pre, dec = chain_rows(prompts, steps)
    qkv, a, b, full_cu = L.tokens(total)
    g = L.geom
    blocks = len(prompts) + 3
    slots = torch.tensor([5, 0, 3, 1], device=dev)
    pre_cu = torch.tensor([0, *torch.tensor(prompts).cumsum(0).tolist()])
    report = {"prompts": prompts, "steps": steps}
    finals = {}
    for name, dtype in STATE_DTYPES.items():
        bank = torch.zeros(
            blocks, g.num_v_heads, g.head_v_dim, g.head_k_dim, dtype=dtype, device=dev
        )
        want_out, want_bank = recurrent(L, qkv, a, b, bank, slots, full_cu)
        pre_out, live = recurrent(L, qkv[pre], a[pre], b[pre], bank, slots, pre_cu)
        got = torch.empty_like(want_out)
        got[pre.to(dev)] = pre_out
        prefill_bank = live.clone()
        for rows in dec:
            r = rows.to(dev)
            got[r] = decode(L, qkv[r], a[r], b[r], live, slots)
        finals[name] = {"out": got, "bank": live, "prefill_bank": prefill_bank}
        report[name] = {
            "outputs_bitwise": same_bits(got, want_out),
            "state_bitwise": same_bits(live, want_bank),
        }
    return report, (qkv, a, b, slots, prompts, pre, dec, finals)


def batch_invariance(L, args, dev):
    g, B = L.geom, args.batch
    qkv, a, b, _ = L.tokens([1] * B)
    out = {}
    perm = torch.randperm(B + 1, generator=L.gen)[:B].to(dev)
    for name, dtype in STATE_DTYPES.items():
        g0 = torch.Generator().manual_seed(args.seed + 1)
        bank = (
            torch.randn(B + 1, g.num_v_heads, g.head_v_dim, g.head_k_dim, generator=g0) * 0.05
        ).to(dtype)
        bank = bank.to(dev)
        live = bank.clone()
        batched = decode(L, qkv, a, b, live, perm)
        ok = True
        for row in (0, B // 2, B - 1):
            alone = bank[perm[row]].unsqueeze(0).clone()
            o = decode(
                L, qkv[row : row + 1], a[row : row + 1], b[row : row + 1], alone, perm.new_zeros(1)
            )
            ok &= same_bits(o[0], batched[row]) and same_bits(alone[0], live[perm[row]])
        out[name] = ok
    return out


def tp_head_shards(L, data, dev):
    qkv, a, b, slots, prompts, pre, dec, finals = data
    g = L.geom
    out = {}
    for name in STATE_DTYPES:
        prefill_bank = finals[name]["prefill_bank"]
        full_bank = prefill_bank.clone()
        r = dec[0].to(dev)
        full = decode(L, qkv[r], a[r], b[r], full_bank, slots)
        res = {}
        for tp in TP_SIZES:
            hv_r = g.num_v_heads // tp
            contract = GDNContract(
                g.num_k_heads // tp,
                hv_r,
                g.head_k_dim,
                g.head_v_dim,
                scale=g.head_k_dim**-0.5,
                use_qk_l2norm=True,
            )
            ok = True
            for rank in range(tp):
                rows = flat_qkv_tp_index(g, rank, tp).to(dev)
                heads = slice(rank * hv_r, (rank + 1) * hv_r)
                bank_r = prefill_bank[:, heads].contiguous()
                o = decode(
                    L,
                    qkv[r][:, rows].contiguous(),
                    a[r][:, heads].contiguous(),
                    b[r][:, heads].contiguous(),
                    bank_r,
                    slots,
                    A_log=L.A_log[heads].contiguous(),
                    dt_bias=L.dt_bias[heads].contiguous(),
                    contract=contract,
                )
                ok &= same_bits(o, full[:, heads]) and same_bits(
                    bank_r, full_bank[:, heads].contiguous()
                )
            res[f"tp{tp}"] = ok
        out[name] = res
    return out


def cuda_graph(L, data, dev):
    qkv, a, b, slots, prompts, pre, dec, finals = data
    out = {}
    for name in STATE_DTYPES:
        prefill_bank = finals[name]["prefill_bank"]
        static = [t[dec[0].to(dev)].clone() for t in (qkv, a, b)]
        buf = torch.empty(
            len(prompts), 1, L.geom.num_v_heads, L.geom.head_v_dim, dtype=qkv.dtype, device=dev
        )
        warm = prefill_bank.clone()
        decode(L, *static, warm, slots, out=buf)
        torch.cuda.synchronize()
        bank = prefill_bank.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            decode(L, *static, bank, slots, out=buf)
        bank.copy_(prefill_bank)
        ok = True
        for rows in dec:
            r = rows.to(dev)
            for dst, src in zip(static, (qkv[r], a[r], b[r]), strict=True):
                dst.copy_(src)
            graph.replay()
            ok &= same_bits(buf[:, 0], finals[name]["out"][r])
        ok &= same_bits(bank, finals[name]["bank"])
        out[name] = ok
    return out


def vs_fp64(L, data, dev):
    """Sequence 0 (the longest prompt): decode outputs and final state against FP64."""
    qkv, a, b, slots, prompts, pre, dec, finals = data
    p = prompts[0]
    rows = torch.cat([pre[:p], torch.stack([d[0] for d in dec])]).to(dev)
    g = L.geom
    zero = torch.zeros(g.num_v_heads, g.head_v_dim, g.head_k_dim)
    ref_out, ref_state = fp64_recurrence(L, qkv[rows], a[rows], b[rows], zero)
    ref_dec = ref_out[p:]
    dec_rows = torch.stack([d[0] for d in dec]).to(dev)
    report = {"sequence": 0, "prompt": p, "decode_steps": len(dec)}
    rounding = rel(ref_dec.to(torch.bfloat16).double(), ref_dec)
    report["bf16_rounding_of_fp64_rel_err"] = rounding
    fp32_dec = finals["float32"]["out"][dec_rows].cpu()
    for name in STATE_DTYPES:
        got = finals[name]["out"][dec_rows].cpu()
        state = finals[name]["bank"][slots[0]].cpu()
        per_step = [rel(got[k], ref_dec[k]) for k in range(got.shape[0])]
        report[name] = {
            "decode_out_rel_err": rel(got, ref_dec),
            "final_state_rel_err": rel(state, ref_state),
            "per_step_rel_err": {
                str(k + 1): per_step[k]
                for k in sorted({0, 7, 15, 31, len(per_step) - 1})
                if k < len(per_step)
            },
        }
        if name != "float32":
            report[name]["vs_fp32_state_out_rel"] = rel(got, fp32_dec.double())
            report[name]["vs_fp32_state_bitwise_fraction"] = float(
                (bits(got) == bits(fp32_dec)).float().mean()
            )
    return report


def vllm_decode(L, data, dev):
    try:
        import vllm
        from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
            fused_recurrent_gated_delta_rule_packed_decode as packed_decode,
        )
    except Exception as e:  # noqa: BLE001
        return {"skipped": f"vLLM not importable: {type(e).__name__}"}
    qkv, a, b, slots, prompts, pre, dec, finals = data
    g = L.geom
    report = {"vllm": vllm.__version__}
    # vLLM treats slot 0 as the null block: shift every slot by one.
    vslots = (slots + 1).to(torch.int32)
    A_log32, dt_bias32 = (
        L.A_log.float(),
        L.dt_bias.float(),
    )  # vLLM keeps A_log FP32; widening is exact
    for name in STATE_DTYPES:
        pb = finals[name]["prefill_bank"]
        bank = torch.cat([torch.zeros_like(pb[:1]), pb]).contiguous()
        first_out = first_state = None
        out_eq = state_eq = 0
        max_abs = 0.0
        ours = pb.clone()
        for k, rows in enumerate(dec):
            r = rows.to(dev)
            vout = torch.empty(
                len(prompts), 1, g.num_v_heads, g.head_v_dim, dtype=qkv.dtype, device=dev
            )
            packed_decode(
                mixed_qkv=qkv[r].contiguous(),
                a=a[r].contiguous(),
                b=b[r].contiguous(),
                A_log=A_log32,
                dt_bias=dt_bias32,
                scale=g.head_k_dim**-0.5,
                initial_state=bank,
                out=vout,
                ssm_state_indices=vslots,
                use_qk_l2norm_in_kernel=True,
            )
            o = decode(L, qkv[r], a[r], b[r], ours, slots)
            oe, se = same_bits(vout[:, 0], o), same_bits(bank[1:], ours)
            out_eq += oe
            state_eq += se
            if not oe and first_out is None:
                first_out = k + 1
            if not se and first_state is None:
                first_state = k + 1
            max_abs = max(max_abs, float((vout[:, 0].float() - o.float()).abs().max()))
        report[name] = {
            "steps": len(dec),
            "steps_out_bitwise": out_eq,
            "steps_state_bitwise": state_eq,
            "first_out_mismatch_step": first_out,
            "first_state_mismatch_step": first_state,
            "out_max_abs_diff": max_abs,
            "final_state_rel_diff": rel(bank[1:].double(), ours.double()),
        }
    return report


def timing(L, args, dev):
    try:
        from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
            fused_recurrent_gated_delta_rule_packed_decode as packed_decode,
        )
    except Exception:
        packed_decode = None
    g = L.geom
    blocks = 513
    rows = []
    A_log32, dt_bias32 = L.A_log.float(), L.dt_bias.float()
    for name, dtype in STATE_DTYPES.items():
        bank = torch.zeros(
            blocks, g.num_v_heads, g.head_v_dim, g.head_k_dim, dtype=dtype, device=dev
        )
        for B in (1, 8, 32, 128, 256):
            qkv, a, b, _ = L.tokens([1] * B)
            slots = torch.arange(1, B + 1, device=dev)
            cu = torch.arange(B + 1)
            buf = torch.empty(B, 1, g.num_v_heads, g.head_v_dim, dtype=qkv.dtype, device=dev)
            fns = {
                "decode_inplace": lambda: decode(
                    L, qkv, a, b, bank, slots, A_log=A_log32, dt_bias=dt_bias32, out=buf
                ),
                "recurrent_functional": lambda: recurrent(
                    L, qkv, a, b, bank, slots, cu, A_log=A_log32, dt_bias=dt_bias32
                ),
            }
            if packed_decode is not None:
                s32 = slots.to(torch.int32)
                fns["vllm_packed_decode"] = lambda: packed_decode(
                    mixed_qkv=qkv,
                    a=a,
                    b=b,
                    A_log=A_log32,
                    dt_bias=dt_bias32,
                    scale=g.head_k_dim**-0.5,
                    initial_state=bank,
                    out=buf,
                    ssm_state_indices=s32,
                    use_qk_l2norm_in_kernel=True,
                )
            row = {"state": name, "batch": B, "bank_slots": blocks}
            for fname, fn in fns.items():
                for _ in range(3):
                    fn()
                times = []
                for _ in range(args.repeats):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    e0.record()
                    fn()
                    e1.record()
                    torch.cuda.synchronize()
                    times.append(e0.elapsed_time(e1))
                row[fname + "_ms"] = statistics.median(times)
            rows.append(row)
    return {"repeats": args.repeats, "rows": rows}


def gates(report):
    g = {
        "checkpoint": all(
            v if isinstance(v, bool) else all(v.values()) for v in report["checkpoint"].values()
        ),
        "tensors": report["tensors_ok"],
    }
    if "chain" in report:
        c = report["chain"]
        g["chain"] = all(c[n]["outputs_bitwise"] and c[n]["state_bitwise"] for n in STATE_DTYPES)
        g["batch_invariance"] = all(report["batch_invariance"].values())
        g["tp_head_shards"] = all(all(v.values()) for v in report["tp_head_shards"].values())
        g["cuda_graph"] = all(report["cuda_graph"].values())
        f = report["vs_fp64"]
        g["fp32_state_vs_fp64"] = (
            f["float32"]["decode_out_rel_err"] <= 4 * f["bf16_rounding_of_fp64_rel_err"]
        )
    g["all"] = all(v is True for v in g.values())
    return g


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--prompt", type=int, default=448)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=923)
    parser.add_argument("--skip-shard-hash", action="store_true")
    parser.add_argument("--skip-vllm", action="store_true")
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    cfg = json.loads((args.weights / "config.json").read_text())
    geom = GDNProjectionGeometry.from_hf_config(cfg)
    text = cfg["text_config"]
    if text["layer_types"][args.layer] != "linear_attention":
        raise SystemExit(f"layer {args.layer} is not a GDN layer")
    prefix = manifest["gdn"]["tensor_prefix"].format(layer=args.layer)
    files = manifest["gdn"]["shards_by_layer"][str(args.layer)]
    report = {
        "layer": args.layer,
        "revision": manifest["model_identity"]["revision"],
        "mamba_ssm_dtype": text.get("mamba_ssm_dtype"),
        "checkpoint": checkpoint_report(args.weights, manifest, files, not args.skip_shard_hash),
    }
    w_cpu = load_layer(args.weights, prefix)
    expected = expected_tensors(geom, text["hidden_size"], text["linear_conv_kernel_dim"])
    report["tensors"] = {n: tensor_sha256(t) for n, t in w_cpu.items()}
    report["tensors_ok"] = sorted(w_cpu) == sorted(expected) and all(
        tuple(w_cpu[n].shape) == s and w_cpu[n].dtype == d for n, (s, d) in expected.items()
    )
    dev = torch.device("cuda")
    L = Layer({k: v.to(dev) for k, v in w_cpu.items()}, geom, args.seed, dev)
    report["chain"], data = chain_checks(L, args, dev)
    report["batch_invariance"] = batch_invariance(L, args, dev)
    report["tp_head_shards"] = tp_head_shards(L, data, dev)
    report["cuda_graph"] = cuda_graph(L, data, dev)
    report["vs_fp64"] = vs_fp64(L, data, dev)
    report["vllm_decode"] = (
        {"skipped": "--skip-vllm"} if args.skip_vllm else vllm_decode(L, data, dev)
    )
    report["timing"] = {"skipped": "--skip-timing"} if args.skip_timing else timing(L, args, dev)
    report["device"] = torch.cuda.get_device_name()
    report["torch"] = torch.__version__
    report["gates"] = gates(report)
    text_out = json.dumps(report, indent=1)
    print(text_out)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text_out + "\n")
    raise SystemExit(0 if report["gates"]["all"] else 1)


if __name__ == "__main__":
    main()
