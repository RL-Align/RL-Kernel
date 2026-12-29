# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 55: kernel latency of every Miles trainer seam item 39 binds, native vs strict.

Run inside the Miles Kimi-K3.1 image with the pinned Miles checkout importable. For each operator
group of ``ARITH=v1`` it times Miles' own function (the one the native arm runs) and the item-39
strict wrapper (``strict_ops.make_*``, what the strict arm runs) on the same inputs, at the
per-rank shapes of the reduced-fixture trainer (TP8, 4,096 packed tokens as two sequences of
3,072 + 1,024, so DSA evicts keys): SiTU-GLU on the dense MLP (2 x 4,224) and a routed expert
(2 x 3,072), AttnRes (hidden 7,168, two block rows), RMSNorm (hidden 7,168 via Transformer Engine,
latent 1,536 via Miles ``KimiRMSNorm``), DSA top-2048 on FP32 scores, the selected-token logprob
on a TP8 vocab shard (20,480) and the KDA recurrence (12 heads x 128).

Timing: CUDA events around each call, ``--warmup`` untimed calls then ``--iters`` timed calls per
(op, arm, pass); forward-only and forward+backward (``loss = out.float().sum()``) where the op is
differentiable. Raw per-call samples and the median go to ``--out`` (JSON). If a Miles function
cannot be imported, the Miles-semantics mirror from item 39's CUDA test is used and the row says
so (``native_impl``).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

TOKENS = 4096
SEQLENS = (3072, 1024)
HIDDEN = 7168
TP = 8
CONV_K = 4  # linear_attn_config.short_conv_kernel_size
NORM_EPS = 1e-5  # text_config.rms_norm_eps
try:  # the contract the trainer binds by default (item 39)
    from rl_engine.integrations.common.kimi_k31_strict_env import DEFAULT_ARITH as ARITH
except ImportError:  # pragma: no cover - item 39 before DEFAULT_ARITH
    ARITH = "v1"


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def time_calls(fn: Callable[[], Any], warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return samples


def _fwd_bwd(call: Callable[[], torch.Tensor], leaves: list[torch.Tensor]) -> Callable[[], None]:
    def run() -> None:
        for leaf in leaves:
            leaf.grad = None
        call().float().sum().backward()

    return run


def _no_grad(call: Callable[[], Any]) -> Callable[[], Any]:
    def run() -> Any:
        with torch.no_grad():
            return call()

    return run


def cases(rb: Any) -> list[dict[str, Any]]:
    from rl_engine.integrations.common import kimi_k31_strict_env as env
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_ops

    out: list[dict[str, Any]] = []

    # SiTU-GLU ---------------------------------------------------------------
    try:
        from miles_plugins.models.kimi_k3.ops import situ_and_mul as native_situ

        situ_impl = "miles_plugins.models.kimi_k3.ops.situ_and_mul"
    except Exception:  # pragma: no cover - outside the image
        from tests.integrations.orchestrators.miles.test_k31_megatron_strict_ops import (
            miles_situ_and_mul as native_situ,
        )

        situ_impl = "mirror(test_k31_megatron_strict_ops)"
    strict_situ = strict_ops.make_situ_and_mul("cuda", rb)
    for label, width in (("dense_mlp", 2 * 33792 // TP), ("routed_expert", 2 * 3072)):
        x = (
            (torch.randn(TOKENS, width, device="cuda", generator=_gen(1)) * 3)
            .bfloat16()
            .requires_grad_()
        )
        out.append(
            dict(op="situ_glu", case=label, shape=[TOKENS, width], native_impl=situ_impl,
                 strict_impl="situ-glu-cuda-v1", native=lambda x=x: native_situ(x),
                 strict=lambda x=x: strict_situ(x), leaves=[x])  # fmt: skip
        )

    # AttnRes ----------------------------------------------------------------
    try:
        from miles_plugins.models.kimi_k3.ops import attn_res_aggregate as native_attn_res

        attn_impl = "miles_plugins.models.kimi_k3.ops.attn_res_aggregate"
    except Exception:  # pragma: no cover
        from tests.integrations.orchestrators.miles.test_k31_megatron_strict_ops import (
            miles_attn_res_aggregate as native_attn_res,
        )

        attn_impl = "mirror(test_k31_megatron_strict_ops)"
    g = _gen(2)
    prefix = torch.randn(TOKENS, 1, HIDDEN, device="cuda", generator=g).bfloat16().requires_grad_()
    block = (
        torch.randn(TOKENS, 1, 2, HIDDEN, device="cuda", generator=g).bfloat16().requires_grad_()
    )
    score_norm = _kimi_rmsnorm(HIDDEN)
    score_proj = torch.nn.Linear(HIDDEN, 1, bias=False, device="cuda", dtype=torch.bfloat16)
    strict_attn = strict_ops.make_attn_res_aggregate("cuda", rb)
    ident = torch.nn.Identity()
    out.append(
        dict(op="attn_res", case="two_block_rows", shape=[TOKENS, 3, HIDDEN], native_impl=attn_impl,
             strict_impl="attn-res-cuda-v1",
             native=lambda: native_attn_res(prefix, block, score_proj, score_norm, ident),
             strict=lambda: strict_attn(prefix, block, score_proj, score_norm, ident),
             leaves=[prefix, block])  # fmt: skip
    )

    # RMSNorm ----------------------------------------------------------------
    strict_te = strict_ops.make_rms_norm_forward("canonical", rb, te=True)
    strict_kimi = strict_ops.make_rms_norm_forward("canonical", rb, te=False)
    try:
        import transformer_engine.pytorch as te

        te_norm = te.RMSNorm(HIDDEN, eps=1e-5, params_dtype=torch.bfloat16, device="cuda")
        te_impl = "transformer_engine.pytorch.RMSNorm"
    except Exception:  # pragma: no cover
        te_norm = _kimi_rmsnorm(HIDDEN)
        te_impl = "mirror(KimiRMSNorm)"
    x_h = (
        torch.randn(TOKENS, 1, HIDDEN, device="cuda", generator=_gen(3)).bfloat16().requires_grad_()
    )
    out.append(
        dict(op="rmsnorm", case="te_hidden", shape=[TOKENS, HIDDEN], native_impl=te_impl,
             strict_impl="canonical-rms-norm", native=lambda: te_norm(x_h),
             strict=lambda: strict_te(te_norm, x_h), leaves=[x_h, te_norm.weight])  # fmt: skip
    )
    kimi_norm = _kimi_rmsnorm(1536)
    x_l = torch.randn(TOKENS, 1, 1536, device="cuda", generator=_gen(4)).bfloat16().requires_grad_()
    out.append(
        dict(op="rmsnorm", case="kimi_latent_q", shape=[TOKENS, 1536], native_impl=_kimi_impl(),
             strict_impl="canonical-rms-norm", native=lambda: kimi_norm(x_l),
             strict=lambda: strict_kimi(kimi_norm, x_l),
             leaves=[x_l, kimi_norm.weight])  # fmt: skip
    )

    # DSA top-k --------------------------------------------------------------
    starts, ends, offset = [], [], 0
    for n in SEQLENS:
        for t in range(n):
            starts.append(offset)
            ends.append(offset + t + 1)
        offset += n
    row_starts = torch.tensor(starts, device="cuda", dtype=torch.int32)
    row_ends = torch.tensor(ends, device="cuda", dtype=torch.int32)
    logits = torch.randn(TOKENS, TOKENS, device="cuda", generator=_gen(5))
    cols = torch.arange(TOKENS, device="cuda")
    logits = logits.masked_fill(
        (cols[None] < row_starts[:, None]) | (cols[None] >= row_ends[:, None]), float("-inf")
    )
    from tests.integrations.orchestrators.miles.test_k31_megatron_strict_ops import (
        miles_torch_dsa_topk,
    )

    strict_topk = strict_ops.make_dsa_topk_fn("cuda", rb)
    out.append(
        dict(op="dsa_topk", case="top2048_fp32", shape=[TOKENS, TOKENS],
             native_impl="torch.topk (Miles torch DSA top-k backend semantics)",
             strict_impl="stable-topk-cuda-dsa-k31",
             native=lambda: miles_torch_dsa_topk(logits, 2048, row_starts, row_ends),
             strict=lambda: strict_topk(logits, 2048, row_starts, row_ends),
             leaves=None)  # fmt: skip
    )

    # selected logp ----------------------------------------------------------
    vocab_shard = 163840 // TP
    try:
        from miles.backends.training_utils.loss.hub.math_utils import (
            compute_log_probs as native_logp,
        )

        logp_impl = "miles...math_utils.compute_log_probs"
    except Exception:  # pragma: no cover
        native_logp = None
        logp_impl = "mirror(log_softmax+gather)"
    lg = (torch.randn(TOKENS, vocab_shard, device="cuda", generator=_gen(6)) * 4).requires_grad_()
    tokens = torch.randint(0, vocab_shard, (TOKENS,), device="cuda", generator=_gen(7))
    strict_logp = strict_ops.make_compute_log_probs(
        "cuda", rb, num_vocab_tiles=env.ARITH_PARAMS[ARITH]["logp_num_vocab_tiles"]
    )

    # one-rank TP group (the local shard of a TP8 vocab): both arms run their collectives over it
    import torch.distributed as dist

    group = dist.group.WORLD if dist.is_initialized() else None

    def native_logp_call() -> torch.Tensor:
        if native_logp is not None:
            return native_logp(lg, tokens, group)
        return torch.log_softmax(lg, dim=-1).gather(-1, tokens.unsqueeze(-1))

    out.append(
        dict(op="logp", case="tp8_vocab_shard", shape=[TOKENS, vocab_shard], native_impl=logp_impl,
             strict_impl="cuda-vocab-parallel-logp-ws2", native=native_logp_call,
             strict=lambda: strict_logp(lg, tokens, group), leaves=[lg])  # fmt: skip
    )

    # KDA --------------------------------------------------------------------
    try:
        from miles_plugins.models.linear_attn import kda_recurrence as native_kda

        kda_impl = "miles_plugins.models.linear_attn.kda_recurrence (fla chunk_kda)"
    except Exception as exc:  # pragma: no cover
        native_kda = None
        kda_impl = "unavailable"
        SKIPPED.append({"op": "kda", "reason": f"native import: {type(exc).__name__}: {exc}"})
    heads, dim = 96 // TP, 128
    g = _gen(8)

    def rnd(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()

    q, k, v = rnd(1, TOKENS, heads, dim), rnd(1, TOKENS, heads, dim), rnd(1, TOKENS, heads, dim)
    for leaf in (q, k, v):
        leaf.requires_grad_()
    beta_logits, decay = rnd(1, TOKENS, heads), rnd(1, TOKENS, heads * dim)
    a_log = torch.randn(heads, device="cuda", generator=g) * 0.1
    dt_bias = torch.randn(heads * dim, device="cuda", generator=g) * 0.1
    cu = torch.tensor([0, SEQLENS[0], TOKENS], device="cuda", dtype=torch.int32)
    strict_kda = strict_ops.make_kda_recurrence("cuda", rb)
    kw = dict(gate_lower_bound=-5.0, cu_seqlens=cu, cp_context=None)
    if native_kda is not None:
        out.append(
            dict(op="kda", case="12h_x_128", shape=[TOKENS, heads, dim], native_impl=kda_impl,
                 strict_impl="kda-recurrent-cuda-v1",
                 native=lambda: native_kda(q, k, v, beta_logits, decay, a_log, dt_bias, **kw),
                 strict=lambda: strict_kda(q, k, v, beta_logits, decay, a_log, dt_bias, **kw),
                 leaves=[q, k, v])  # fmt: skip
        )

    # KDA short conv (one of q / k / v per call) and gated output norm (item 39, ARITH v2) -----
    try:
        from miles_plugins.models.linear_attn import causal_short_conv as native_conv
        from miles_plugins.models.linear_attn import short_conv_backend

        conv_backend = short_conv_backend()
        conv_impl = f"miles_plugins.models.linear_attn.causal_short_conv (fla, {conv_backend})"
    except Exception as exc:  # pragma: no cover - outside the image
        native_conv = None
        SKIPPED.append({"op": "kda_conv", "reason": f"native import: {type(exc).__name__}: {exc}"})
    if hasattr(strict_ops, "make_causal_short_conv") and native_conv is not None:
        channels = heads * dim
        xc = rnd(1, TOKENS, channels).requires_grad_()
        wc = (torch.randn(channels, CONV_K, device="cuda", generator=g) * 0.5).requires_grad_()
        strict_conv = strict_ops.make_causal_short_conv("cuda", rb)
        out.append(
            dict(op="kda_conv", case=f"{channels}ch_k{CONV_K}", shape=[TOKENS, channels, CONV_K],
                 native_impl=conv_impl, strict_impl="k31-kda-short-conv-v1",
                 native=lambda: native_conv(xc, wc, "silu", conv_backend, cu, None),
                 strict=lambda: strict_conv(xc, wc, "silu", None, cu, None),
                 leaves=[xc, wc])  # fmt: skip
        )
    try:
        from fla.modules.fused_norm_gate import rms_norm_gated as native_norm_gated

        norm_impl = "fla.modules.fused_norm_gate.rms_norm_gated (sigmoid)"
    except Exception as exc:  # pragma: no cover
        native_norm_gated = None
        SKIPPED.append({"op": "kda_norm", "reason": f"native import: {type(exc).__name__}: {exc}"})
    if hasattr(strict_ops, "make_rms_norm_gated") and native_norm_gated is not None:
        xn = rnd(TOKENS * heads, dim).requires_grad_()
        gn = rnd(TOKENS * heads, dim).requires_grad_()
        wn = (1 + 0.1 * torch.randn(dim, device="cuda", generator=g)).requires_grad_()
        # every contract's dweight reduction that the strict op knows (v2 row fold, v3 tile tree)
        for tile_rows in sorted({p["kda_norm_dw_tile_rows"] for p in env.ARITH_PARAMS.values()}):
            try:
                strict_norm = strict_ops.make_rms_norm_gated("cuda", rb, dw_tile_rows=tile_rows)
            except TypeError:  # item 39 before ARITH v3: row fold only
                if tile_rows:
                    continue
                strict_norm = strict_ops.make_rms_norm_gated("cuda", rb)
            profile = env.KDA_NORM_CUDA_PROFILES.get(tile_rows, "rmsnorm-gated-sigmoid-cuda-v1")
            out.append(
                dict(op="kda_norm", case=f"{heads}h_x_{dim}_dw{tile_rows or 'fold'}",
                     shape=[TOKENS * heads, dim], native_impl=norm_impl, strict_impl=profile,
                     native=lambda: native_norm_gated(xn, gn, wn, None, "sigmoid", eps=NORM_EPS),
                     strict=lambda f=strict_norm: f(xn, gn, wn, None, "sigmoid", eps=NORM_EPS),
                     leaves=[xn, gn, wn])  # fmt: skip
            )
    return out


SKIPPED: list[dict[str, str]] = []


def _kimi_impl() -> str:
    try:
        from miles_plugins.models.kimi_k3.layers import KimiRMSNorm  # noqa: F401

        return "miles_plugins.models.kimi_k3.layers.KimiRMSNorm"
    except Exception:  # pragma: no cover
        return "mirror(KimiRMSNorm)"


def _kimi_rmsnorm(hidden: int) -> torch.nn.Module:
    try:
        from miles_plugins.models.kimi_k3.layers import KimiRMSNorm

        norm = KimiRMSNorm(hidden, eps=1e-5).cuda().to(torch.bfloat16)
    except Exception:  # pragma: no cover
        from tests.integrations.orchestrators.miles.test_k31_megatron_strict_ops import (
            MilesKimiRMSNorm,
        )

        norm = MilesKimiRMSNorm(hidden, 1e-5)
    with torch.no_grad():
        norm.weight.copy_(1 + 0.1 * torch.randn(hidden, device="cuda", generator=_gen(hidden)))
    return norm


def run(warmup: int, iters: int) -> dict[str, Any]:
    from rl_engine.integrations.common import kimi_k31_strict_env as env
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.readback import Readback

    rb = Readback("bench", mode="strict", backends=env.backend_names({}), out_dir=None)
    rows = []
    for case in cases(rb):
        row = {k: case[k] for k in ("op", "case", "shape", "native_impl", "strict_impl")}
        for arm in ("native", "strict"):
            call = case[arm]
            fwd = time_calls(_no_grad(call), warmup, iters)
            row[f"{arm}_fwd_ms"] = statistics.median(fwd)
            row[f"{arm}_fwd_samples_ms"] = fwd
            if case["leaves"]:
                fb = time_calls(_fwd_bwd(call, case["leaves"]), warmup, iters)
                row[f"{arm}_fwdbwd_ms"] = statistics.median(fb)
                row[f"{arm}_fwdbwd_samples_ms"] = fb
        row["strict_over_native_fwd"] = row["strict_fwd_ms"] / row["native_fwd_ms"]
        if "strict_fwdbwd_ms" in row:
            row["strict_over_native_fwdbwd"] = row["strict_fwdbwd_ms"] / row["native_fwdbwd_ms"]
        rows.append(row)
        print(
            f"{row['op']:9s} {row['case']:16s} fwd native {row['native_fwd_ms']:.3f} ms "
            f"strict {row['strict_fwd_ms']:.3f} ms x{row['strict_over_native_fwd']:.2f}",
            flush=True,
        )
    props = torch.cuda.get_device_properties(0)
    return {
        "schema": "kimi-k31.seam-latency.v1",
        "device": props.name,
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "warmup": warmup,
        "iters": iters,
        "tokens": TOKENS,
        "seqlens": list(SEQLENS),
        "tp": TP,
        "timing": "CUDA events per call, median of timed calls; forward under no_grad",
        "rows": rows,
        "skipped": SKIPPED,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    a = p.parse_args()
    import os

    import torch.distributed as dist

    if not dist.is_initialized():
        # Miles' vocab-parallel logp all-reduces over the default group even on one rank
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29531")
        torch.cuda.set_device(0)
        dist.init_process_group("nccl", rank=0, world_size=1)
    report = run(a.warmup, a.iters)
    dist.destroy_process_group()
    a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
