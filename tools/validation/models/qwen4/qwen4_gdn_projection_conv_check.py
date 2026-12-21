# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #923 QW4-14: Qwen4-35B-A3B GDN projection layout and causal conv on real weights.

Loads ``model.language_model.layers.<L>.linear_attn.*`` from the pinned
checkpoint (``configs/models/qwen4_35b_a3b.json``) and reports:

1. ``checkpoint``: config, index and (optionally) shard SHA-256 against the
   manifest;
2. ``tensors``: names, shapes and dtypes against the Qwen4 geometry (flat
   ``in_proj_qkv``, separate ``in_proj_z/b/a``, ``conv1d`` [8192, 1, 4] without
   bias);
3. ``vllm_tp_bytes`` (needs vLLM; CPU only): builds vLLM's
   ``QwenGatedDeltaNetAttention`` for every rank at TP 1/2/4/8, loads the real
   tensors through vLLM's own weight mapper and weight loaders, and requires
   each rank's ``in_proj_qkvz``, ``in_proj_ba``, ``conv1d``, ``A_log``,
   ``dt_bias``, ``norm`` and ``out_proj`` to be byte-equal to the rows RL-Kernel
   selects with ``flat_qkvz_tp_index`` / ``ba_tp_index`` / ``flat_qkv_tp_index``;
4. ``conv`` (CUDA): ``causal_conv1d_sequence`` on the real conv weight and the
   real projection of seeded hidden states: pre-activation bitwise against the
   CPU golden (``reference/linear_attn/causal_conv1d.py``), SiLU output against
   it to output rounding, error against FP64, prefill-then-decode and chunked
   calls equal to one call, packing/slot invariance, TP channel shards equal to
   slices of the full conv, backward against FP64 autograd, run-to-run and
   per-shard backward bits;
5. ``vllm_conv`` (CUDA, needs vLLM; reported, not gated): vLLM's
   ``causal_conv1d_fn`` / ``causal_conv1d_update`` on the same inputs;
6. ``timing`` (CUDA): forward and forward+backward at Qwen4 widths.

    python tools/validation/models/qwen4/qwen4_gdn_projection_conv_check.py \\
        --weights <dir with config.json, index and the layer's shards> --out report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from rl_engine.ops.linear_attn import (
    GDNProjectionGeometry,
    ba_tp_index,
    causal_conv1d_sequence,
    flat_qkv_tp_index,
    flat_qkvz_tp_index,
)
from rl_engine.reference.linear_attn import CausalConv1dUpdateOp

MANIFEST = Path(__file__).resolve().parents[4] / "configs/models/qwen4_35b_a3b.json"
TP_SIZES = (1, 2, 4, 8)


def expected_tensors(geom: GDNProjectionGeometry, hidden: int, width: int):
    bf16 = torch.bfloat16
    return {
        "in_proj_qkv.weight": ((geom.qkv_dim, hidden), bf16),
        "in_proj_z.weight": ((geom.value_dim, hidden), bf16),
        "in_proj_b.weight": ((geom.num_v_heads, hidden), bf16),
        "in_proj_a.weight": ((geom.num_v_heads, hidden), bf16),
        "conv1d.weight": ((geom.qkv_dim, 1, width), bf16),
        "A_log": ((geom.num_v_heads,), bf16),
        "dt_bias": ((geom.num_v_heads,), bf16),
        "norm.weight": ((geom.head_v_dim,), bf16),
        "out_proj.weight": ((hidden, geom.value_dim), bf16),
    }


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(bits(a), bits(b)))


def rel(got: torch.Tensor, want: torch.Tensor) -> float:
    want = want.double()
    return float((got.double() - want).norm() / want.norm())


def load_layer(weights: Path, prefix: str) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    index = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for name in sorted(n for n in index if n.startswith(prefix)):
        with safe_open(str(weights / index[name]), framework="pt") as f:
            tensors[name[len(prefix) :]] = f.get_tensor(name)
    return tensors


def checkpoint_report(weights: Path, manifest: dict, files: list[str], hash_shards: bool):
    ident = manifest["model_identity"]
    snap = ident["weight_snapshot"]
    pinned = {s["filename"]: s["sha256"] for s in snap["shards"]}
    out = {
        "config_sha256_matches": file_sha256(weights / "config.json") == ident["config_sha256"],
        "index_sha256_matches": file_sha256(weights / snap["index_file"]) == snap["index_sha256"],
    }
    if hash_shards:
        out["shards_sha256_match"] = {f: file_sha256(weights / f) == pinned[f] for f in files}
    return out


def vllm_tp_bytes(cfg: dict, ckpt: dict[str, torch.Tensor], geom: GDNProjectionGeometry):
    """Per-rank parameters of vLLM's GDN layer after its own loaders, vs RL-Kernel rows."""
    try:
        import vllm
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.distributed import parallel_state as ps
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
        from vllm.model_executor.model_loader.weight_utils import default_weight_loader
        from vllm.platforms import current_platform
    except Exception as exc:  # pragma: no cover - depends on the environment
        return {"skipped": f"vLLM not importable: {type(exc).__name__}: {exc}"}
    try:
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel

        mapper, mapper_name = Qwen4ExpModel.hf_to_vllm_mapper, "Qwen4ExpModel"
    except Exception:
        from vllm.model_executor.models.qwen3_5 import Qwen3_5Model

        mapper, mapper_name = Qwen3_5Model.hf_to_vllm_mapper, "Qwen3_5Model"

    text = cfg["text_config"]
    hf = SimpleNamespace(**text)
    vc = VllmConfig()
    vc.model_config = SimpleNamespace(
        hf_text_config=hf,
        hf_config=hf,
        dtype=torch.bfloat16,
        enforce_eager=True,
        get_hidden_size=lambda: text["hidden_size"],
    )
    # Build every rank in this one CPU process: vLLM reads the TP rank and size
    # from parallel_state._TP; no process group is needed to construct or load.
    saved_tp, saved_device = ps._TP, current_platform.current_device
    current_platform.current_device = lambda: torch.device("cpu")
    pre = "model.language_model.layers.0.linear_attn."
    results, ok = {}, True
    try:
        for tp in TP_SIZES:
            local = geom.local(tp)
            for rank in range(tp):
                ps._TP = SimpleNamespace(
                    rank_in_group=rank,
                    world_size=tp,
                    rank=rank,
                    local_rank=0,
                    device_group=None,
                    cpu_group=None,
                )
                default = torch.get_default_dtype()
                torch.set_default_dtype(torch.bfloat16)  # as vLLM's model loader does
                try:
                    with set_current_vllm_config(vc):
                        layer = QwenGatedDeltaNetAttention(
                            hf,
                            vllm_config=vc,
                            # vLLM wants one integer (a layer id) per unique prefix.
                            prefix=f"model.layers.{100 * tp + rank}.linear_attn",
                            gqa_interleaved_layout=False,
                        )
                finally:
                    torch.set_default_dtype(default)
                params = dict(layer.named_parameters())
                for short, tensor in ckpt.items():
                    name, shard = mapper._map_name_with_shard(pre + short)
                    param = params[name.split("linear_attn.", 1)[1]]
                    loader = getattr(param, "weight_loader", default_weight_loader)
                    if shard is None:
                        loader(param, tensor)
                    else:
                        loader(param, tensor, shard)
                vh = slice(rank * local.num_v_heads, (rank + 1) * local.num_v_heads)
                vcols = slice(rank * local.value_dim, (rank + 1) * local.value_dim)
                qkvz = torch.cat([ckpt["in_proj_qkv.weight"], ckpt["in_proj_z.weight"]])
                ba = torch.cat([ckpt["in_proj_b.weight"], ckpt["in_proj_a.weight"]])
                want = {
                    "in_proj_qkvz.weight": qkvz[flat_qkvz_tp_index(geom, rank, tp)],
                    "in_proj_ba.weight": ba[ba_tp_index(geom, rank, tp)],
                    "conv1d.weight": ckpt["conv1d.weight"][flat_qkv_tp_index(geom, rank, tp)],
                    # vLLM keeps A_log in FP32 (exact widening of the BF16 checkpoint).
                    "A_log": ckpt["A_log"][vh].float(),
                    "dt_bias": ckpt["dt_bias"][vh],
                    "norm.weight": ckpt["norm.weight"],
                    "out_proj.weight": ckpt["out_proj.weight"][:, vcols],
                }
                row = {k: same_bits(params[k].data, v) for k, v in want.items()}
                row["param_names"] = sorted(params) == sorted(want)
                ok &= all(row.values())
                results[f"tp{tp}_rank{rank}"] = row
    finally:
        ps._TP, current_platform.current_device = saved_tp, saved_device
    return {
        "vllm_version": vllm.__version__,
        "weight_mapper": mapper_name,
        "all_byte_equal": ok,
        "ranks": results,
    }


def run(x, w, state, slots, cu, activation="silu"):
    return causal_conv1d_sequence(x, w, state, slots, cu, activation=activation)


def golden_loop(x, w, state, slots, cu, activation):
    """CPU golden: the vLLM decode update applied token by token (slot + 1: skip rule)."""
    op = CausalConv1dUpdateOp()
    bank = torch.cat([state[:1] * 0, state]).cpu()
    w, outs = w.cpu(), []
    for seq, (lo, hi) in enumerate(zip(cu.tolist(), cu.tolist()[1:])):
        slot = (slots[seq : seq + 1] + 1).cpu()
        for t in range(lo, hi):
            y, bank = op.forward_fp32(x[t : t + 1].cpu(), bank, w, slot, activation=activation)
            outs.append(y)
    return torch.cat(outs), bank[1:]


def fp64_conv(x, w, state, slots, cu, activation=True):
    outs, finals = [], state.double().clone()
    x, w, state = x.double(), w.double(), state.double()
    for seq, (lo, hi) in enumerate(zip(cu.tolist(), cu.tolist()[1:])):
        window = torch.cat([state[slots[seq]].T, x[lo:hi]])
        acc = sum(window[j : j + hi - lo] * w[:, j] for j in range(w.shape[1]))
        outs.append(acc * torch.sigmoid(acc) if activation else acc)
        finals = finals.index_put((slots[seq : seq + 1],), window[hi - lo :].T[None])
    return torch.cat(outs), finals


def conv_checks(w, geom, args, dev):
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    hidden_size = w["in_proj_qkv.weight"].shape[1]

    def hidden(n):
        return (torch.randn(n, hidden_size, generator=gen) * 0.5).bfloat16().to(dev)

    qkv_w = w["in_proj_qkv.weight"]
    conv_w = w["conv1d.weight"][:, 0]
    width = conv_w.shape[1]
    channels = geom.qkv_dim
    T = args.tokens
    mixed = F.linear(hidden(T), qkv_w)  # [T, 8192] BF16, flat q|k|v
    blocks = 4
    zero_bank = torch.zeros(blocks, channels, width - 1, dtype=mixed.dtype, device=dev)
    carried = F.linear(hidden(blocks * (width - 1)), qkv_w)  # real-valued boundary states
    rand_bank = carried.reshape(blocks, width - 1, channels).transpose(1, 2).contiguous()
    slot = torch.tensor([2], device=dev)
    cu = torch.tensor([0, T])
    out = {"tokens": T, "channels": channels, "width": width}

    # 1. Golden (CPU reference), fresh and carried state.
    g = args.golden_tokens
    gold = {}
    for name, bank in (("zero_state", zero_bank), ("carried_state", rand_bank)):
        gcu = torch.tensor([0, g])
        pre, pre_bank = run(mixed[:g], conv_w, bank, slot, gcu, activation=None)
        ref_pre, ref_bank = golden_loop(mixed[:g], conv_w, bank, slot, gcu, None)
        y, _ = run(mixed[:g], conv_w, bank, slot, gcu)
        ref_y, _ = golden_loop(mixed[:g], conv_w, bank, slot, gcu, "silu")
        ref_y = ref_y.to(y.dtype)
        gold[name] = {
            "preactivation_bitwise": same_bits(pre.cpu(), ref_pre.to(pre.dtype)),
            "state_bitwise": same_bits(pre_bank.cpu(), ref_bank),
            "silu_bitwise_fraction": float((bits(y.cpu()) == bits(ref_y)).float().mean()),
            "silu_max_abs_diff": float((y.float().cpu() - ref_y.float()).abs().max()),
            "silu_within_output_rounding": bool(
                torch.allclose(y.float().cpu(), ref_y.float(), rtol=2**-7, atol=1e-6)
            ),
        }
    out["golden"] = gold

    # 2. Accuracy against FP64 of the same BF16 inputs.
    y, bank = run(mixed, conv_w, rand_bank, slot, cu)
    y64, _ = fp64_conv(mixed, conv_w, rand_bank, slot, cu)
    out["rel_err_vs_fp64"] = rel(y, y64)
    out["bf16_rounding_of_fp64_rel_err"] = rel(y64.bfloat16(), y64)

    # 3. Prefill then decode, and chunked calls, equal to one call.
    splits = {
        "prefill_then_decode": [args.prompt] + [1] * (T - args.prompt),
        "chunks": [T // 3, 1, T - T // 3 - 2, 1],
    }
    carry = {}
    for name, sizes in splits.items():
        outs, b, start = [], rand_bank, 0
        for n in sizes:
            yy, b = run(mixed[start : start + n], conv_w, b, slot, torch.tensor([0, n]))
            outs.append(yy)
            start += n
        carry[name] = {
            "output_bitwise": same_bits(torch.cat(outs), y),
            "state_bitwise": same_bits(b, bank),
        }
    out["state_carry"] = carry

    # 4. Packing / slot invariance: same sequence between two other real sequences.
    before = F.linear(hidden(37), qkv_w)
    after = F.linear(hidden(101), qkv_w)
    packed_bank = rand_bank.clone()
    packed_bank[0] = rand_bank[2]
    yp, bp = run(
        torch.cat([before, mixed, after]),
        conv_w,
        packed_bank,
        torch.tensor([3, 0, 1], device=dev),
        torch.tensor([0, 37, 37 + T, 37 + T + 101]),
    )
    out["packing"] = {
        "output_bitwise": same_bits(yp[37 : 37 + T], y),
        "state_bitwise": same_bits(bp[0], bank[2]),
    }

    # 5. TP channel shards equal the full conv's channels.
    shards = {}
    for tp in TP_SIZES[1:]:
        ok = True
        for rank in range(tp):
            idx = flat_qkv_tp_index(geom, rank, tp).to(dev)
            yr, br = run(mixed[:, idx].contiguous(), conv_w[idx], rand_bank[:, idx], slot, cu)
            ok &= same_bits(yr, y[:, idx]) and same_bits(br, bank[:, idx])
        shards[f"tp{tp}"] = ok
    out["tp_channel_shards_bitwise"] = shards

    # 6. Backward (BF16 as the model runs) against FP64 autograd.
    bt = args.backward_tokens
    seqs = torch.tensor([0, bt // 4, bt // 4, bt])  # includes an empty sequence
    slots3 = torch.tensor([2, 0, 1], device=dev)
    leaves = [t.detach().clone().requires_grad_(True) for t in (mixed[:bt], conv_w, rand_bank)]
    yb, sb = run(*leaves, slots3, seqs)
    gy = torch.randn(yb.shape, generator=gen).to(dev, yb.dtype)
    gs = torch.randn(sb.shape, generator=gen).to(dev, sb.dtype)
    grads = torch.autograd.grad((yb * gy).sum() + (sb * gs).sum(), leaves)
    ref = [t.detach().double().requires_grad_(True) for t in leaves]
    y64b, s64b = fp64_conv(*ref, slots3, seqs)
    want = torch.autograd.grad((y64b * gy.double()).sum() + (s64b * gs.double()).sum(), ref)
    y2, s2 = run(*leaves, slots3, seqs)
    again = torch.autograd.grad((y2 * gy).sum() + (s2 * gs).sum(), leaves)
    names = ("x", "weight", "conv_state")
    back = {
        "tokens": bt,
        "rel_err_vs_fp64": {n: rel(a, b) for n, a, b in zip(names, grads, want)},
        "bf16_rounding_of_fp64_rel_err": {
            n: rel(b.to(a.dtype), b) for n, a, b in zip(names, grads, want)
        },
        "run_to_run_bitwise": all(same_bits(a, b) for a, b in zip(grads, again)),
    }
    shard_ok = {}
    for tp in (2, 4, 8):
        ok = True
        for rank in range(tp):
            idx = flat_qkv_tp_index(geom, rank, tp).to(dev)
            part = [
                t.detach()[:, idx].contiguous() if i != 1 else t.detach()[idx]
                for i, t in enumerate(leaves)
            ]
            part = [t.requires_grad_(True) for t in part]
            yr, sr = run(*part, slots3, seqs)
            gr = torch.autograd.grad((yr * gy[:, idx]).sum() + (sr * gs[:, idx]).sum(), part)
            ok &= same_bits(gr[0], grads[0][:, idx])
            ok &= same_bits(gr[1], grads[1][idx]) and same_bits(gr[2], grads[2][:, idx])
        shard_ok[f"tp{tp}"] = ok
    back["tp_channel_shards_bitwise"] = shard_ok
    out["backward"] = back
    return out, mixed, conv_w, rand_bank


def vllm_conv(mixed, conv_w, rand_bank, args, dev):
    try:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_fn,
            causal_conv1d_update,
        )
    except Exception as exc:  # pragma: no cover - depends on the environment
        return {"skipped": f"vLLM not importable: {type(exc).__name__}: {exc}"}
    T, p = mixed.shape[0], args.prompt
    slot = torch.tensor([2], device=dev)
    ours, ours_bank = run(mixed, conv_w, rand_bank, slot, torch.tensor([0, T]))
    y64, _ = fp64_conv(mixed, conv_w, rand_bank, slot, torch.tensor([0, T]))

    def compare(v, r, ref64):
        return {
            "bitwise_equal": same_bits(v, r),
            "bitwise_fraction": float((bits(v) == bits(r)).float().mean()),
            "max_abs_diff": float((v.float() - r.float()).abs().max()),
            "rel_err_vs_fp64": rel(v, ref64),
        }

    states = rand_bank.clone()  # dim-first [blocks, C, W-1], updated in place
    y_v = causal_conv1d_fn(
        mixed[:p].transpose(0, 1),
        conv_w,
        None,
        conv_states=states,
        query_start_loc=torch.tensor([0, p], dtype=torch.int32, device=dev),
        cache_indices=slot.to(torch.int32),
        has_initial_state=torch.tensor([True], device=dev),
        activation="silu",
    ).transpose(0, 1)
    dec = []
    for t in range(p, T):
        dec.append(
            causal_conv1d_update(
                mixed[t : t + 1],
                states,
                conv_w,
                None,
                "silu",
                conv_state_indices=slot.to(torch.int32),
            )
        )
    full = torch.cat([y_v] + dec)
    return {
        "prefill_vs_rlk": compare(y_v, ours[:p], y64[:p]),
        "decode_vs_rlk": compare(torch.cat(dec), ours[p:], y64[p:]),
        "prefill_then_decode_vs_rlk": compare(full, ours, y64),
        "final_state_bitwise": same_bits(states[2], ours_bank[2]),
        "rlk_rel_err_vs_fp64": rel(ours, y64),
    }


def timing(conv_w, geom, args, dev):
    """Median ms (CUDA events) at ``--bench-tokens``, full width and per-rank widths."""
    try:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    except Exception:
        causal_conv1d_fn = None
    T = args.bench_tokens
    rows = {}
    for tp in (1, 4):
        idx = flat_qkv_tp_index(geom, 0, tp).to(dev)
        c = idx.numel()
        x = torch.randn(T, c, device=dev).bfloat16()
        w = conv_w[idx].contiguous()
        bank = torch.zeros(1, c, w.shape[1] - 1, dtype=x.dtype, device=dev)
        slot, cu = torch.tensor([0], device=dev), torch.tensor([0, T])
        gy = torch.randn(T, c, device=dev).bfloat16()

        def fwd():
            run(x, w, bank, slot, cu)

        xl, wl = x.clone().requires_grad_(True), w.clone().requires_grad_(True)

        def fwd_bwd():
            y, _ = run(xl, wl, bank, slot, cu)
            torch.autograd.grad((y * gy).sum(), (xl, wl))

        fns = {"rlk_fwd": fwd, "rlk_fwd_bwd": fwd_bwd}
        if causal_conv1d_fn is not None:
            xt = x.transpose(0, 1)
            states = bank.clone()
            qsl = torch.tensor([0, T], dtype=torch.int32, device=dev)
            idx32 = slot.to(torch.int32)
            init = torch.tensor([False], device=dev)

            def vllm_fwd():
                causal_conv1d_fn(
                    xt,
                    w,
                    None,
                    conv_states=states,
                    query_start_loc=qsl,
                    cache_indices=idx32,
                    has_initial_state=init,
                    activation="silu",
                )

            fns["vllm_fwd"] = vllm_fwd
        row = {"channels": c}
        for name, fn in fns.items():
            for _ in range(3):
                fn()
            times = []
            for _ in range(args.repeats):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                fn()
                b.record()
                torch.cuda.synchronize()
                times.append(a.elapsed_time(b))
            row[name + "_ms"] = statistics.median(times)
        rows[f"tp{tp}"] = row
    return {"tokens": T, "repeats": args.repeats, "widths": rows}


def gates(report):
    g = {
        "checkpoint": all(
            v if isinstance(v, bool) else all(v.values()) for v in report["checkpoint"].values()
        ),
        "tensors": report["tensors_ok"],
    }
    vt = report["vllm_tp_bytes"]
    # Only an explicit --skip-vllm may skip this gate; a missing vLLM fails it.
    explicit_skip = vt.get("skipped") == "--skip-vllm"
    g["vllm_tp_bytes"] = "skipped" if explicit_skip else vt.get("all_byte_equal", False)
    c = report.get("conv")
    if c:
        g["golden_preactivation_and_state"] = all(
            v["preactivation_bitwise"] and v["state_bitwise"] for v in c["golden"].values()
        )
        g["golden_silu_to_output_rounding"] = all(
            v["silu_within_output_rounding"] for v in c["golden"].values()
        )
        g["state_carry"] = all(all(v.values()) for v in c["state_carry"].values())
        g["packing"] = all(c["packing"].values())
        g["tp_channel_shards"] = all(c["tp_channel_shards_bitwise"].values())
        b = c["backward"]
        g["backward_run_to_run"] = b["run_to_run_bitwise"]
        g["backward_tp_channel_shards"] = all(b["tp_channel_shards_bitwise"].values())
        # BF16 gradients: within 4x the error of rounding the FP64 gradient to BF16.
        g["backward_vs_fp64"] = all(
            b["rel_err_vs_fp64"][n] <= 4 * b["bf16_rounding_of_fp64_rel_err"][n]
            for n in b["rel_err_vs_fp64"]
        )
        g["forward_vs_fp64"] = c["rel_err_vs_fp64"] <= 4 * c["bf16_rounding_of_fp64_rel_err"]
    g["all"] = all(v is True or v == "skipped" for v in g.values())
    return g


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--prompt", type=int, default=449)
    parser.add_argument("--golden-tokens", type=int, default=48)
    parser.add_argument("--backward-tokens", type=int, default=256)
    parser.add_argument("--bench-tokens", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=923)
    parser.add_argument("--skip-shard-hash", action="store_true")
    parser.add_argument("--skip-vllm", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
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
        "geometry": vars(geom) | {"qkv_dim": geom.qkv_dim, "value_dim": geom.value_dim},
        "checkpoint": checkpoint_report(args.weights, manifest, files, not args.skip_shard_hash),
    }
    w_cpu = load_layer(args.weights, prefix)
    expected = expected_tensors(geom, text["hidden_size"], text["linear_conv_kernel_dim"])
    report["tensors"] = {
        n: {
            "shape": list(t.shape),
            "dtype": str(t.dtype).replace("torch.", ""),
            "sha256": tensor_sha256(t),
        }
        for n, t in w_cpu.items()
    }
    report["tensors_ok"] = sorted(w_cpu) == sorted(expected) and all(
        tuple(w_cpu[n].shape) == s and w_cpu[n].dtype == d for n, (s, d) in expected.items()
    )
    report["vllm_tp_bytes"] = (
        {"skipped": "--skip-vllm"} if args.skip_vllm else vllm_tp_bytes(cfg, w_cpu, geom)
    )

    if not args.cpu_only:
        dev = torch.device("cuda")
        w = {k: v.to(dev) for k, v in w_cpu.items()}
        conv, mixed, conv_w, rand_bank = conv_checks(w, geom, args, dev)
        report["conv"] = conv
        report["vllm_conv"] = (
            {"skipped": "--skip-vllm"}
            if args.skip_vllm
            else vllm_conv(mixed, conv_w, rand_bank, args, dev)
        )
        report["timing"] = timing(conv_w, geom, args, dev)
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
