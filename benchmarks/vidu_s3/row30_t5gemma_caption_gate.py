# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 30 gate: the T5Gemma caption contract.

Standalone (CPU or one CUDA device), one JSON report. Checks, on a tiny
random-weight encoder built from the released encoder's classes (SDPA, GQA,
alternating sliding / full layers, softcapping, ``max_length`` 4096) and, with
``--encoder``, on the released 9B encoder half:

1. Encoder placement invariance: the bytes of a caption's states (non-pad rows)
   alone (the released single-string path: batch 1, no padding) vs the same
   caption batched with neighbours of other lengths, in several positions, the
   whole fixture, and padded to a fixed bucket. Reported per placement with the
   first layer whose bytes differ. A caption at exactly ``max_length`` (4096,
   truncated) is included. The SDPA and eager attention paths are both run.
2. Encoder determinism: repeated encodes give the same bytes.
3. Caption projection 3584 -> 4096 (``y_proj``) against a float64 evaluation of
   the same operands within the stated BF16 tolerance, deterministic, with row
   placement. With ``--checkpoint`` the real ``y_proj`` of a Vidu S3 snapshot.
4. Caption-state cache with the row 13 caption KV cache: encoded once per
   distinct prompt text, reused when the prompt is unchanged, re-encoded and the
   caption KV rebuilt when it changes.

``--compare a.json b.json`` checks that two reports (two processes) carry the
same digests. Usage: ``python benchmarks/vidu_s3/row30_t5gemma_caption_gate.py
--out report.json [--device cuda] [--encoder <dir>] [--checkpoint <snapshot>]``
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402

import torch  # noqa: E402

from rl_engine.validation.models import vidu_s3_caption as C  # noqa: E402
from rl_engine.validation.models.vidu_s3_trajectory import tensor_digest  # noqa: E402

BF = torch.bfloat16


def long_prompt(prompts: list[str], tokens: int) -> str:
    """Fixture words repeated until the prompt is longer than ``tokens`` (truncated later)."""
    words = " ".join(prompts).split()
    reps = tokens // len(words) + 2
    return " ".join(words * reps)


def encoder_arm(
    encoder: torch.nn.Module, tok: C.HashTokenizer, prompts: list[str], *, max_length: int
) -> dict:
    out: dict = {}
    short = invariance_summary(
        C.invariance(encoder, tok, prompts, max_length=128, bucket=64), "fixture"
    )
    out["fixture"] = short
    # one caption at exactly max_length (truncated) next to a short one
    pair = [prompts[0], long_prompt(prompts, max_length)]
    rows = C.invariance(encoder, tok, pair, max_length=max_length)
    out["max_length"] = invariance_summary(rows, f"max_length_{max_length}")
    ids, mask = tok([pair[1]], max_length=max_length, padding=False)
    out["max_length"]["long_caption_tokens"] = int(mask.sum())
    # determinism: same call twice, same bytes
    pl = C.placements(prompts, 2)[1]
    a, _ = C.encode_placement(encoder, tok, pl, max_length=128)
    b, _ = C.encode_placement(encoder, tok, pl, max_length=128)
    out["sdpa_calls"] = C.sdpa_call_kinds(encoder, tok, [prompts[-1], prompts[0]], max_length=128)
    out["repeat_equal"] = bool(torch.equal(a, b))
    out["digests"] = {r["key"]: r["digest"] for s in (short, out["max_length"]) for r in s["rows"]}
    return out


def invariance_summary(rows: list[dict], tag: str) -> dict:
    for r in rows:
        r["key"] = f"{tag}/c{r['caption']}/{r['placement']}"
    unequal = [r for r in rows if not r["equal"]]
    return {
        "placements": len(rows),
        "equal": len(rows) - len(unequal),
        "unequal": len(unequal),
        "invariant": not unequal,
        "unequal_padded_to_differs": all(r["padded_to"] != r["tokens"] for r in unequal),
        "equal_when_padded_to_own_length": all(
            r["equal"] for r in rows if r["padded_to"] == r["tokens"]
        ),
        "first_divergence_hidden_index": sorted(
            {r["first_divergence"]["hidden_index"] for r in unequal if r["first_divergence"]}
        ),
        "max_abs_diff": max(
            (r["first_divergence"]["max_abs_diff"] for r in unequal if r["first_divergence"]),
            default=0.0,
        ),
        "rows": rows,
    }


def projection_arm(
    weight: torch.Tensor, bias: torch.Tensor | None, device: str, *, seed: int, digests: bool
) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    dim_in = weight.shape[1]
    weight, bias = weight.to(device), None if bias is None else bias.to(device)
    out: dict = {"in_features": dim_in, "out_features": weight.shape[0], "cases": []}
    dig: dict = {}
    for tokens in (1, 5, 77, 4096):
        x = torch.randn(tokens, dim_in, generator=g).to(BF).to(device)
        y = C.project(x, weight, bias)
        again = C.project(x.clone(), weight, bias)
        case = {"tokens": tokens, **C.projection_check(y, x, weight, bias)}
        case["deterministic"] = bool(torch.equal(y, again))
        half = max(1, tokens // 2)
        case["row_prefix_equal"] = bool(torch.equal(C.project(x[:half], weight, bias), y[:half]))
        case["out_dtype"] = str(y.dtype)
        out["cases"].append(case)
        if digests:
            dig[f"proj/{tokens}"] = tensor_digest(y)
    out["within_tolerance"] = all(c["within_tolerance"] for c in out["cases"])
    out["deterministic"] = all(c["deterministic"] for c in out["cases"])
    out["digests"] = dig
    return out


def cache_arm(encoder, tok, prompts: list[str], device: str) -> dict:
    hidden = encoder.config.hidden_size
    g = torch.Generator(device="cpu").manual_seed(11)
    w = (torch.randn(256, hidden, generator=g) / hidden**0.5).to(BF).to(device)
    b = (0.02 * torch.randn(256, generator=g)).to(BF).to(device)

    def encode_text(text: str) -> torch.Tensor:
        ids, mask = tok([text], max_length=128, padding=False)
        h, _ = C.encode(encoder, ids, mask)
        return h[0]

    # unchanged prompt: caption KV built once, every later lookup hits
    s1 = C.CaptionStateCache(encode_text)
    steady = C.run_driver({0: prompts[1]}, s1, w, b, device=device)
    # prompt changes at chunk 2 and returns to the first prompt at chunk 4
    s2 = C.CaptionStateCache(encode_text)
    swap = C.run_driver({0: prompts[1], 2: prompts[2], 4: prompts[1]}, s2, w, b, device=device)
    # a second session whose chunk-4 states come from a warm cache vs fresh encodes
    s3 = C.CaptionStateCache(encode_text)
    s3.get(prompts[1])
    s3.get(prompts[2])
    warm = C.run_driver({0: prompts[1], 2: prompts[2], 4: prompts[1]}, s3, w, b, device=device)
    st = swap["stores"]
    return {
        "steady": {**steady, "encodes": s1.encodes, "state_hits": s1.hits},
        "swap": {**swap, "encodes": s2.encodes, "state_hits": s2.hits, "log": s2.log},
        "warm": {**warm, "encodes": s3.encodes, "state_hits": s3.hits},
        "checks": {
            "unchanged_one_caption_kv_build": len(steady["stores"]) == 1
            and steady["hits"] == steady["lookups"] - 1,
            "unchanged_one_encode": s1.encodes == 1,
            "changed_prompt_rebuilds_kv": len(st) == 3 and st[0]["digest"] != st[1]["digest"],
            "returning_prompt_same_kv_bytes": len(st) == 3 and st[0]["digest"] == st[2]["digest"],
            "state_cache_encodes_once_per_text": s2.encodes == 2 and s2.hits == 1,
            "warm_cache_no_encode_same_rollout": s3.encodes == 2
            and warm["final_latent"] == swap["final_latent"]
            and [x["digest"] for x in warm["stores"]] == [x["digest"] for x in st],
            "changed_prompt_changes_rollout": steady["final_latent"] != swap["final_latent"],
        },
        "digests": {
            "cache/steady/final": steady["final_latent"],
            "cache/swap/final": swap["final_latent"],
            **{f"cache/swap/kv{i}": x["digest"] for i, x in enumerate(st)},
        },
    }


def real_projection(checkpoint: pathlib.Path, device: str) -> dict:
    from safetensors import safe_open

    out = {}
    for variant in ("avatar-mini", "avatar-pro"):
        root = checkpoint / variant / "backbone" / "bf16"
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(str(root / index["c_embed.y_proj.weight"]), framework="pt") as f:
            w = f.get_tensor("c_embed.y_proj.weight")
            b = f.get_tensor("c_embed.y_proj.bias")
        out[variant] = projection_arm(w, b, device, seed=3, digests=False)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--encoder", help="local google/t5gemma-9b-9b-prefixlm-it directory")
    ap.add_argument("--checkpoint", help="Vidu S3 snapshot root (real y_proj arm)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()
    if args.compare:
        a, b = (json.loads(pathlib.Path(p).read_text())["digests"] for p in args.compare)
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        print(json.dumps({"keys": len(a), "identical": not diff, "differing": diff[:10]}))
        return 0 if not diff and a else 1
    dev = args.device
    torch.use_deterministic_algorithms(True)
    prompts = C.load_prompts()
    report: dict = {
        "device": dev,
        "gpu": torch.cuda.get_device_name() if dev.startswith("cuda") else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "released": C.RELEASED,
        "released_pp4_layout": [
            {"stage": i, "layers": [r.start, r.stop - 1], "count": len(r)}
            for i, r in enumerate(C.released_pp4_split())
        ],
        "prompts": len(prompts),
    }
    import transformers

    report["transformers"] = transformers.__version__
    tok = C.HashTokenizer()
    report["tiny"] = {}
    for attn in ("sdpa", "eager"):
        enc = C.tiny_encoder(attn=attn, device=dev)
        report["tiny"][attn] = encoder_arm(enc, tok, prompts, max_length=C.RELEASED["max_length"])
    if dev.startswith("cuda"):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        enc = C.tiny_encoder(attn="sdpa", device=dev)
        for name, backend in (
            ("efficient", SDPBackend.EFFICIENT_ATTENTION),
            ("flash", SDPBackend.FLASH_ATTENTION),
            ("cudnn", SDPBackend.CUDNN_ATTENTION),
            ("math", SDPBackend.MATH),
        ):
            try:
                with sdpa_kernel(backend):
                    arm = encoder_arm(enc, tok, prompts, max_length=C.RELEASED["max_length"])
                report["tiny"][f"sdpa_{name}"] = arm
            except RuntimeError as exc:  # a forced backend that cannot take every call
                report.setdefault("forced_backend_unsupported", {})[name] = str(exc)[:120]
    enc = C.tiny_encoder(attn="sdpa", device=dev)
    report["cache"] = cache_arm(enc, tok, prompts, dev)
    g = torch.Generator(device="cpu").manual_seed(5)
    w = (torch.randn(4096, 3584, generator=g) / 3584**0.5).to(BF)
    b = (0.02 * torch.randn(4096, generator=g)).to(BF)
    report["projection_random"] = projection_arm(w, b, dev, seed=7, digests=True)
    if args.checkpoint:
        report["projection_real"] = real_projection(pathlib.Path(args.checkpoint), dev)
    else:
        report["projection_real"] = {"status": "NOT RUN", "reason": "no checkpoint given"}
    if args.encoder:
        real = C.load_encoder(args.encoder, device=dev)
        rtok = C.HFTokenizer(args.encoder)
        report["real_encoder"] = encoder_arm(
            real, rtok, prompts, max_length=C.RELEASED["max_length"]
        )
        if dev.startswith("cuda"):
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel(SDPBackend.MATH):
                report["real_encoder_math"] = encoder_arm(
                    real, rtok, prompts, max_length=C.RELEASED["max_length"]
                )
    else:
        report["real_encoder"] = {"status": "NOT RUN", "reason": "no encoder weights given"}
    digests: dict = {}
    for attn, arm in report["tiny"].items():
        digests.update({f"tiny/{attn}/{k}": v for k, v in arm["digests"].items()})
    digests.update({f"tiny/{k}": v for k, v in report["cache"]["digests"].items()})
    digests.update(report["projection_random"]["digests"])
    if "digests" in report.get("real_encoder_math", {}):
        digests.update(
            {f"real_math/{k}": v for k, v in report["real_encoder_math"]["digests"].items()}
        )
    if "digests" in report["real_encoder"]:
        digests.update({f"real/{k}": v for k, v in report["real_encoder"]["digests"].items()})
    report["digests"] = digests
    report["pass"] = bool(
        all(a["repeat_equal"] for a in report["tiny"].values())
        and all(report["cache"]["checks"].values())
        and report["projection_random"]["within_tolerance"]
        and report["projection_random"]["deterministic"]
    )
    report["finding"] = {
        f"{k}_invariant_{arm}": v[arm]["invariant"]
        for k, v in report["tiny"].items()
        for arm in ("fixture", "max_length")
    }
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({"pass": report["pass"], "finding": report["finding"]}, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
