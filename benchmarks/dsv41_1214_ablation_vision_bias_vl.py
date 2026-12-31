# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1-1214 CUDA component ablations (#1125 row 19). Run in an isolated process.

    python -m benchmarks.dsv41_1214_ablation_vision_bias_vl --meta META \
        --vision-dir SUBSET --gate-layers 7 --output report.json

Requires #1135 and SM90 kernels. Supply the original 1214 checkpoint as both
directories, or use a compact subset with original shard names and manifest.json
(revision, source_index_sha256 and shards[].tensors[name].sha256). Include 266 visual
tensors plus gate.{weight,bias,bias_vl} for L0 (default) or L0-L6. The rest of the
seven-layer text fixture uses random weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rl_engine.validation.ablation.dsv41_1214_ablation_vision_bias_vl import (
    IMAGE_ID,
    Route,
    Scores,
    Trace,
    bits,
    check_layout,
    compare,
    compare_image,
    require,
    verify,
    verify_subset,
)

SEED = 1125
INDEX = "model.safetensors.index.json"


def load_subset(meta, folder, gates, report):
    from rl_engine.models.deepseek_v4.loader import SafetensorsDir
    from rl_engine.models.deepseek_v41 import loader, revisions

    identity = revisions.verify_checkpoint_identity(meta, "1214")
    full = json.loads((meta / INDEX).read_text())["weight_map"]
    audit = loader.audit_vision_shard_layout(full)
    require(audit["layout_kind"] == "multishard_00003_00034", "wrong vision layout")
    names = list(loader.vision_checkpoint_spec())
    keys = [
        f"layers.{i}.ffn.gate.{key}" for i in range(gates) for key in ("weight", "bias", "bias_vl")
    ]
    mapping = json.loads((folder / INDEX).read_text())["weight_map"]
    manifest = None
    if mapping == full:
        require(
            revisions.sha256_file(folder / INDEX) == identity["verified_files"][INDEX]["sha256"],
            "wrong full index",
        )
    else:
        require(mapping == {k: full[k] for k in names + keys}, "subset keys or shard map mismatch")
        manifest = json.loads((folder / "manifest.json").read_text())
    source = SafetensorsDir(folder)
    data = loader.load_vision_tensors(source)
    data.update({k: source[k] for k in keys})
    digest = verify_subset(data, gates, manifest, identity)
    report["weights"] = {
        "revision": identity["hf_revision"],
        "files": identity["verified_files"],
        "vision_tensors": len(names),
        "released_gate_layers": list(range(gates)),
        "subset_sha256": digest,
        "index": "compact" if manifest is not None else "original",
        "shards": audit["shards_touched"],
        "text": "random toy_config, 7 layers, expert width 256, Engram at L1",
    }
    return {key: x.cuda() for key, x in data.items()}


def prepare(meta, report):
    from tokenizers import Tokenizer

    from rl_engine.models.deepseek_v41 import image_processor as ip
    from rl_engine.models.deepseek_v41.prompt_encoding import encode_messages
    from tests.models.deepseek_v41.test_dsv41_vision_cuda import _synth_pil

    tok = SimpleNamespace(backend_tokenizer=Tokenizer.from_file(str(meta / "tokenizer.json")))
    calls = [
        {
            "id": k,
            "type": "function",
            "function": {"name": "inspect", "arguments": json.dumps({"item": "report" + k})},
        }
        for k in "ab"
    ]
    messages = [
        {"role": "user", "content": "Compare both results."},
        {"role": "assistant", "content": "", "tool_calls": calls},
    ]
    for k in "ba":
        messages.append(
            {
                "role": "tool",
                "tool_call_id": k,
                "content": [
                    {"type": "text", "text": k + " ok"},
                    {"type": "image_url", "image_url": {"url": k + ".png"}},
                ],
            }
        )
    prompt, media = encode_messages(messages, thinking_mode="chat", return_multi_modal_data=True)
    urls = [m["url"] for m in media["images"]]
    require(urls == ["a.png", "b.png"], "media order differs from tool call order")
    specs = {"a.png": (448, 448, 11), "b.png": (560, 420, 22), "c.png": (336, 672, 33)}
    pixels = {key: _synth_pil(*spec) for key, spec in specs.items()}
    args = ip.ImageArgs()
    ids, types, inputs = ip.prepare_vl_inputs(prompt, [pixels[k] for k in urls], tok, args)
    _, _, extra = ip.build_vl_inputs([IMAGE_ID], [pixels["c.png"]], IMAGE_ID, args)
    images = [replace(im, patches=im.patches.cuda()) for im in [*inputs, *extra]]
    check_layout(ids, types, images[:2], len(urls), images[0].patches.device)
    report["inputs"] = {
        "messages": messages,
        "order": urls,
        "raw_ids": ids,
        "token_types": types,
        "preprocess": asdict(args),
        "images": [
            {
                "name": key,
                "width_height_seed": specs[key],
                "rgb_sha256": hashlib.sha256(pixels[key].tobytes()).hexdigest(),
                "grid": [im.n_vit_h, im.n_vit_w],
                "prompt_span": [im.start, im.start + len(im.types)] if key in urls else None,
            }
            for key, im in zip(specs, images, strict=True)
        ],
    }
    return torch.tensor(ids, device="cuda"), images


@contextmanager
def observe_gemm(backend):
    """Count actual kernel launches, including shape-triggered fallback in vision_ops.linear."""
    import deep_gemm

    from rl_engine.models.deepseek_v41 import vision_ops

    counts = {"deepgemm": 0, "triton": 0}

    def counted(name, fn):
        def wrapper(*args, **kwargs):
            counts[name] += 1
            return fn(*args, **kwargs)

        return wrapper

    kernel = vision_ops._triton_bi_linear_kernel
    with (
        patch.object(kernel, "run", counted("triton", kernel.run)),
        patch.object(deep_gemm, "bf16_gemm_nt", counted("deepgemm", deep_gemm.bf16_gemm_nt)),
    ):
        yield counts
    require(counts[backend] == sum(counts.values()) == 1 + 4 * 32 + 2, f"vision fallback: {counts}")


def packed(tower, images, order, backend):
    # Invoke the real merge once. Collect its own tower stages, including the final aligner.
    inputs, types = [], [-1]
    for i in order:
        im = images[i]
        inputs.append(replace(im, start=len(types)))
        types.extend([*im.types.tolist(), -1])
    ids = [IMAGE_ID if t >= 0 else 1 for t in types]
    check_layout(ids, types, inputs, len(order), tower.device)
    merged = torch.zeros((len(ids), 5120), device=tower.device, dtype=torch.bfloat16)
    traces = []

    def encode(batch):
        out, stages = tower.encode_images_traced(batch)
        traces.extend(stages)
        return out

    with observe_gemm(backend) as counts, patch.object(tower, "encode_images", encode):
        tower.merge_image_embeddings(merged, inputs)
    require(
        not merged[torch.tensor(types, device=tower.device) < 0].view(torch.int16).any(),
        "merge changed text",
    )
    for im, trace in zip(inputs, traces, strict=True):
        span = merged[im.start : im.start + len(im.types)]
        for kind, source in enumerate(
            (tower.image_start, trace["aligner"], tower.image_newline, tower.image_end)
        ):
            rows = span[im.types.to(span.device) == kind]
            require(not bits(rows, source.expand_as(rows)).any(), "merge slot mismatch")
        trace["merged"] = span
    return traces, counts


def vision_controls(data, images, report):
    from rl_engine.models.deepseek_v41.vision import Dsv41VisionTower

    report["vision"] = {}
    for backend in ("triton", "deepgemm"):
        tower = Dsv41VisionTower.from_tensors(data, gemm_backend=backend)
        require(backend == tower.gemm_backend, "backend mismatch")
        cases = []
        report["vision"][backend] = cases
        base = []
        for i in range(len(images)):
            traces, counts = packed(tower, images, [i], backend)
            base.extend(traces)
            cases.append({"alone": i, "gemm_calls": counts})
        for name, order in (
            ("packed", [0, 1]),
            ("reverse", [1, 0]),
            ("repeat", [0, 1]),
            ("duplicate", [0, 0]),
            ("neighbors", [2, 0, 1]),
            ("portrait", [1, 2]),
        ):
            traces, counts = packed(tower, images, order, backend)
            results = [
                compare_image(base[i], t, images[i].n_vit_h, images[i].n_vit_w)
                for i, t in zip(order, traces, strict=True)
            ]
            failed = [
                (i, s)
                for i, d in zip(order, results, strict=True)
                for s, x in d.items()
                if x["differing_cells"]
            ]
            cases.append(
                {
                    "case": name,
                    "order": order,
                    "gemm_calls": counts,
                    "stages": results,
                    "expect": "bitwise",
                    "ok": not failed,
                }
            )
            require(not failed, f"{backend} {name} drift at {failed[:1]}")
        print(backend, "packing and merge passed", flush=True)


def step(m, seq, images, control, layer, caches, start, end):
    """Observe the two router entry points and the actual L1 gate in one prefill step."""
    from rl_engine.kernels.ops.cuda import router
    from rl_engine.models.deepseek_v41 import engram, model, moe
    from rl_engine.models.deepseek_v41.attention import Dsv41Batch

    n = end - start
    image = seq[start:end] == IMAGE_ID
    windows = engram.ngram_windows([seq], [torch.arange(start, end, device=seq.device)], 4)
    blocked = (windows == IMAGE_ID).long().cumsum(1) > 0
    padded = windows.masked_fill(blocked, m.config.engram_pad_token_id)
    expected = m.engram_hashes(windows if control == "allow_history" else padded)
    routes, gate = [], []
    text_route, vl_route = router.route_topk_cuda, moe.route_topk_vl_cuda
    engram_forward = model.engram_forward

    def capture_text(logits, bias, scale, **kwargs):
        i = len(routes)
        require(images is None or m.layers[i].bias_vl is None, f"L{i} missing VL dispatch")
        w, ids = text_route(logits, bias, scale, **kwargs)
        routes.append(Route(logits, ids, w))
        return w, ids

    def capture_vl(logits, bias, bias_vl, mask, scale):
        i = len(routes)
        require(images is not None and torch.equal(mask, image), f"L{i} wrong image mask")
        require(bias_vl is m.layers[i].bias_vl and bias_vl is not None, f"L{i} missing bias_vl")
        require(bias is m.layers[i].moe.router.bias and scale == 1.5, f"L{i} router parameters")
        # The VL wrapper itself calls the text kernel on two disjoint row groups.
        with patch.object(router, "route_topk_cuda", text_route):
            w, ids = vl_route(logits, bias, bias if i == layer else bias_vl, mask, scale)
        routes.append(Route(logits, ids, w))
        return w, ids

    def capture_gate(weights, streams, hashes, mask, eps, rows=None):
        require(weights is m.layers[1].engram and rows is None, "unexpected Engram layer")
        require(torch.equal(hashes, expected), "Engram hash does not match logical history")
        enabled = torch.ones_like(image) if control == "gate_on_images" else ~image
        if images is None:
            require(mask is None, "vision=False applied a mask")
        else:
            require(torch.equal(mask, enabled), "wrong Engram gate mask")
        before = streams.clone()
        output = engram_forward(weights, streams, hashes, mask, eps, rows=rows)
        if (~enabled).any():
            require(not bits(before[~enabled], output[~enabled]).any(), "masked gate changed input")
        gate.append((hashes, before, output))
        return output

    with ExitStack() as stack:
        stack.enter_context(patch.object(router, "route_topk_cuda", capture_text))
        stack.enter_context(patch.object(moe, "route_topk_vl_cuda", capture_vl))
        stack.enter_context(patch.object(model, "engram_forward", capture_gate))
        if control == "gate_on_images":
            stack.enter_context(
                patch.object(engram, "engram_image_gate_mask", return_value=torch.ones_like(image))
            )
        elif control == "allow_history":
            stack.enter_context(
                patch.object(engram, "mask_engram_windows_for_images", return_value=windows)
            )
        if images:
            merge = m.vision.merge_image_embeddings

            def checked_merge(embeds, inputs):
                with observe_gemm("triton"):
                    return merge(embeds, inputs)

            call = stack.enter_context(
                patch.object(m.vision, "merge_image_embeddings", side_effect=checked_merge)
            )
        batch = Dsv41Batch.from_lens([end], [n], m.config.sliding_window)
        hidden, streams = m.forward_batch(
            seq[start:end],
            batch,
            caches,
            engram_windows=windows,
            image_inputs=images,
            return_streams=True,
        )
    if images:
        call.assert_called_once()
    require(len(gate) == 1 and len(routes) == 7, "missing Engram or router execution")
    for route in routes:
        route.check(n)
    hashes, before, after = gate[0]
    require(hashes.shape == (n, 1, 24) and hashes.dtype == torch.long, "missing hashes")
    require(hidden.shape == (n, 5120) and hidden.dtype == torch.bfloat16, "invalid hidden")
    require(
        len(streams) == 7
        and all(
            x.shape == (n, 4, 5120) and x.dtype == torch.bfloat16 for x in (*streams, before, after)
        ),
        "missing streams",
    )
    return routes, streams, hidden, hashes, before, after


def forward(m, seq, images, control="repeat", layer=None, ends=None):
    caches = m.new_caches(1, seed=41)
    parts = []
    start = 0
    for end in [len(seq)] if ends is None else ends:
        require(start < end <= len(seq), "invalid chunk boundary")
        local = images
        if images:
            local = [
                replace(im, start=im.start - start) for im in images if start <= im.start < end
            ]
            require(all(im.start + len(im.types) <= end for im in local), "split inside image")
        parts.append(step(m, seq, local, control, layer, caches, start, end))
        start = end
    require(start == len(seq), "incomplete prefill")
    route_steps, stream_steps, *others = zip(*parts, strict=True)
    routes = [
        Route(
            torch.cat([r.logits for r in group]),
            torch.cat([r.ids for r in group]),
            torch.cat([r.weights for r in group]),
        )
        for group in zip(*route_steps, strict=True)
    ]
    streams = [torch.cat(group) for group in zip(*stream_steps, strict=True)]
    hidden, hashes, before, after = (torch.cat(group) for group in others)
    image = seq == IMAGE_ID
    pos = (~image[:-1] & ~image[1:]).nonzero().flatten()
    targets = seq[pos + 1]
    logp, _ = m.selected_logprob(hidden[pos], targets, temperature=1.0)
    return Trace(
        Scores(seq.clone(), pos, targets, logp), routes, streams, hidden, hashes, before, after
    )


def save_trace(folder: Path, name: str, trace: Trace):
    """Retain the actual router inputs and outputs for offline replay by logical position."""
    from safetensors.torch import save_file

    scores = trace.scores
    tensors = {
        "input_ids": scores.ids,
        "positions": scores.positions,
        "targets": scores.targets,
        "logp": scores.logp,
        "hashes": trace.hashes,
    }
    for i, route in enumerate(trace.routes):
        tensors[f"L{i}.logits"] = route.logits
        tensors[f"L{i}.ids"] = route.ids
        tensors[f"L{i}.weights"] = route.weights
    path = folder / f"{name}.safetensors"
    save_file({k: x.contiguous().cpu() for k, x in tensors.items()}, path)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@torch.no_grad()
def model_controls(data, seq, images, gates, meta, report, trace_dir=None):
    from rl_engine.models.deepseek_v41 import Dsv41Config, toy_config
    from rl_engine.models.deepseek_v41.engram import build_compressed_token_map
    from rl_engine.models.deepseek_v41.loader import load_model, random_checkpoint

    cfg = Dsv41Config.from_dict({**toy_config(), "moe_intermediate_size": 256})
    token_map, size = build_compressed_token_map(meta / "tokenizer.json")
    require(size == cfg.engram_compressed_vocab_size, "wrong Engram vocabulary")
    weights = random_checkpoint(cfg, seed=SEED, device="cuda")
    weights.update(data)

    def build(vision):
        return load_model(
            weights,
            cfg,
            token_map=token_map,
            max_model_len=1024,
            vision=vision,
            vision_gemm_backend="triton",
        )

    m = build(True)
    require(
        [x.index for x in m.layers if x.bias_vl is not None] == list(range(gates)),
        "unexpected bias_vl coverage",
    )
    require(m.vision.gemm_backend == "triton", "wrong model vision backend")
    for i in range(gates):
        r = m.layers[i].moe.router
        for key, t in (
            ("weight", r.gate_weight),
            ("bias", r.bias),
            ("bias_vl", m.layers[i].bias_vl),
        ):
            require(torch.equal(t, data[f"layers.{i}.ffn.gate.{key}"]), f"L{i} wrong {key}")

    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=False)
        report["traces"] = {}

    def record(ref, trial, control, layer=None):
        row = compare(ref, trial)
        if trace_dir is not None:
            traces = report["traces"]
            if control in ("text_only", "repeat"):
                name = "vision_off" if control == "text_only" else "reference"
                traces[name] = save_trace(trace_dir, name, ref)
            name = control if layer is None else f"{control}_L{layer}"
            traces[name] = save_trace(trace_dir, name, trial)
        row.update(
            control=control,
            intervention_layer=layer,
            ok=False,
            expect=(
                "detect"
                if control in ("text_bias", "gate_on_images", "allow_history")
                else "bitwise"
            ),
        )
        report["controls"].append(row)
        print(control, layer, row["first_stream"], row["logp"], flush=True)
        verify(row, control, layer)
        row["ok"] = True

    report["controls"] = []
    text = seq[seq != IMAGE_ID]
    off = build(False)
    require(off.vision is None and all(x.bias_vl is None for x in off.layers), "vision=False")
    record(forward(off, text, None), forward(m, text, []), "text_only")
    del off
    ref = forward(m, seq, images)
    report["inputs"].update(
        prediction_positions=ref.scores.positions.tolist(),
        targets=ref.scores.targets.tolist(),
        text_only_raw_ids=text.tolist(),
    )
    record(ref, forward(m, seq, images), "repeat")
    ends = [
        images[0].start + len(images[0].types),
        images[1].start,
        images[1].start + len(images[1].types),
        len(seq),
    ]
    report["inputs"]["chunk_ends"] = ends
    record(ref, forward(m, seq, images, ends=ends), "chunked")
    for i in range(gates):
        record(ref, forward(m, seq, images, "text_bias", i), "text_bias", i)
    for control in ("gate_on_images", "allow_history", "restored"):
        record(ref, forward(m, seq, images, control), control)


def run(args, report):
    from importlib.util import find_spec

    import rl_engine

    if find_spec("rl_engine.models.deepseek_v41.vision") is None:
        raise RuntimeError("requires row 24 (#1135) in the execution checkout")
    require(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
        "requires SM90 CUDA",
    )
    import tokenizers
    import triton

    import rl_engine._C as ext
    from rl_engine.kernels.ops.cuda.attention.flashmla import require_flashmla
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import require_deepgemm

    dev = torch.device(args.device)
    report["runtime"] = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "tokenizers": tokenizers.__version__,
        "engine": rl_engine.__file__,
        "extension": ext.__file__,
        "device": torch.cuda.get_device_name(),
        "deepgemm": str(require_deepgemm(dev)[1]),
        "flashmla": str(require_flashmla(dev)[1]),
        "hostname": platform.node(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "vision": ["triton", "deepgemm"],
        "model_vision": "triton",
        "router": "dsv4_router_topk",
        "selected_logprob": "dsv4-logprob-v1",
        "temperature": 1.0,
    }
    torch.manual_seed(SEED)
    data = load_subset(args.meta, args.vision_dir, args.gate_layers, report)
    seq, images = prepare(args.meta, report)
    vision_controls(data, images, report)
    model_controls(data, seq, images[:2], args.gate_layers, args.meta, report, args.trace_dir)
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["fallback"] = False
    report["status"] = "passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--vision-dir", type=Path, required=True)
    parser.add_argument("--gate-layers", type=int, choices=(1, 7), default=1)
    parser.add_argument("--scope", choices=("component",), default="component")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--trace-dir", type=Path, help="new directory for per-layer router traces")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "scope": args.scope,
        "row25": "pending independent trainer image encoding",
        "command": sys.orig_argv,
        "seed": SEED,
        "status": "failed",
        "fallback": None,
    }
    try:
        run(args, report)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
