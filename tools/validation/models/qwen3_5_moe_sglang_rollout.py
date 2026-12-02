# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Evidence tool for the Qwen3.6 SGLang rollout adapter (RFC #642 Task 46).

Subcommands:

``slice``
    Build a reduced-layer checkpoint from the pinned ``Qwen/Qwen3.6-35B-A3B`` shards: the first
    ``--layers`` decoder layers (default 4: three GDN layers and one full-attention layer, the
    RFC's diagnostic topology), the embedding, final norm, lm_head and the vision tower (SGLang
    builds it for ``Qwen3_5MoeForConditionalGeneration``; ``--language-model-only`` is not
    supported for this architecture; text requests never run it), with every tensor copied
    unchanged; MTP tensors are dropped and the config is cut to match. Every source
    shard is checked against the model manifest (``configs/models/qwen3_6_35b_a3b.json``)
    first. A development fixture until Task 8's fixture lands; never full-model evidence.

``run``
    Start an SGLang ``Engine`` on a checkpoint with the adapter's plugin enabled
    (``RL_KERNEL_SGLANG_ROLLOUT=<mode>``), generate a fixed token-id workload, and write
    ``run.json``: the outputs, SGLang's logprobs, and every rank's adapter report (sites,
    implementations, readback, captured target logprobs). With ``--expect-refusal`` the engine
    must fail to start and the rank reports must name the refusal.

The plugin is found through a ``*.dist-info`` entry-point shim on ``PYTHONPATH`` (so no
``pip install`` of RL-Kernel into the SGLang environment is needed); ``RL-Kernel`` itself must be
importable (``PYTHONPATH=<checkout>``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PLUGIN_GROUP = "sglang.srt.plugins"
PLUGIN_ENTRY = (
    "rl_kernel_qwen3_5_moe = "
    "rl_engine.integrations.engines.rollout.sglang.srt_plugin:register_sglang_srt_plugin"
)
# Token-id prompts (no tokenizer needed): four requests of different lengths.
PROMPTS = [
    [248044, 785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13],
    [248044, 3838, 374, 220, 17, 488, 220, 17, 30],
    [248044, 7985, 264, 32794, 911, 279, 9396, 13, 576, 9396, 374, 6303, 323, 279, 7578],
    [248044, 9707],
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# -- slice ------------------------------------------------------------------------------------


def _keep(name: str, layers: int) -> bool:
    if name.startswith("mtp."):
        return False
    if name.startswith("model.visual."):
        return True  # SGLang builds the vision tower for this architecture; text never runs it
    if name in ("lm_head.weight",):
        return True
    prefix = "model.language_model."
    if not name.startswith(prefix):
        return False
    rest = name[len(prefix) :]
    if rest.startswith("layers."):
        return int(rest.split(".")[1]) < layers
    return rest.startswith(("embed_tokens.", "norm."))


def slice_checkpoint(shards: Path, out: Path, manifest: Path, layers: int) -> dict[str, Any]:
    from safetensors import safe_open
    from safetensors.torch import save_file

    pinned = json.loads(manifest.read_text())["model_identity"]
    snapshot = pinned["weight_snapshot"]
    index_path = shards / snapshot["index_file"]
    if _sha256(index_path) != snapshot["index_sha256"]:
        raise SystemExit(f"{index_path}: index sha256 differs from the manifest")
    weight_map = json.loads(index_path.read_text())["weight_map"]
    wanted = sorted(name for name in weight_map if _keep(name, layers))
    files = sorted({weight_map[name] for name in wanted})
    expected = {s["filename"]: s["sha256"] for s in snapshot["shards"]}
    source = {}
    for name in files:
        sha = _sha256(shards / name)
        if sha != expected[name]:
            raise SystemExit(f"{name}: sha256 {sha} differs from the manifest")
        source[name] = sha
    tensors = {}
    for name in files:
        with safe_open(str(shards / name), framework="pt") as handle:
            for key in wanted:
                if weight_map[key] == name:
                    tensors[key] = handle.get_tensor(key)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    config = json.loads((shards / "config.json").read_text())
    text = config["text_config"]
    text["num_hidden_layers"] = layers
    text["layer_types"] = text["layer_types"][:layers]
    text["mtp_num_hidden_layers"] = 0
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for extra in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "generation_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ):
        if (shards / extra).is_file():
            (out / extra).write_bytes((shards / extra).read_bytes())
    record = {
        "fixture": f"qwen3_6_35b_a3b_first{layers}_layers",
        "model_id": pinned["model_id"],
        "revision": pinned["revision"],
        "manifest_id": json.loads(manifest.read_text())["manifest_id"],
        "layers": layers,
        "layer_types": text["layer_types"],
        "source_shards": source,
        "tensors": len(tensors),
        "tensor_names_sha256": hashlib.sha256("\n".join(wanted).encode()).hexdigest(),
        "model_safetensors_sha256": _sha256(out / "model.safetensors"),
        "config_changes": {
            "text_config.num_hidden_layers": layers,
            "text_config.layer_types": f"first {layers}",
            "text_config.mtp_num_hidden_layers": 0,
        },
        "dropped": "MTP tensors (vision tower kept, unused by text requests)",
    }
    (out / "fixture.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


# -- run --------------------------------------------------------------------------------------


def _plugin_shim(directory: Path) -> Path:
    info = directory / "rl_kernel_sglang_plugin_shim-0.0.0.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: rl-kernel-sglang-plugin-shim\nVersion: 0.0.0\n"
    )
    (info / "entry_points.txt").write_text(f"[{PLUGIN_GROUP}]\n{PLUGIN_ENTRY}\n")
    return directory


def _float_bits(value: float | None) -> int | None:
    if value is None:
        return None
    import struct

    return struct.unpack("<i", struct.pack("<f", value))[0]


def run(args: argparse.Namespace) -> dict[str, Any]:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    readback = out / "readback"
    shim = _plugin_shim(out / "plugin-shim")
    os.environ["PYTHONPATH"] = os.pathsep.join([str(shim), os.environ.get("PYTHONPATH", "")]).strip(
        os.pathsep
    )
    sys.path.insert(0, str(shim))
    os.environ["RL_KERNEL_SGLANG_ROLLOUT"] = args.mode
    os.environ["RL_KERNEL_SGLANG_READBACK_DIR"] = str(readback)
    os.environ["RL_KERNEL_SGLANG_SHADOW"] = "1" if args.shadow else "0"
    os.environ["RL_KERNEL_SGLANG_ALLOW_UNTESTED"] = "1" if args.allow_untested else "0"

    engine_args = dict(
        model_path=args.model,
        tp_size=args.tp,
        disable_cuda_graph=True,
        skip_tokenizer_init=True,
        mem_fraction_static=args.mem_fraction,
        max_running_requests=16,
        context_length=4096,
        random_seed=0,
        log_level="warning",
    )
    if args.tp > 1:
        engine_args["enforce_disable_flashinfer_allreduce_fusion"] = True
    if args.deterministic:
        engine_args["enable_deterministic_inference"] = True
    for item in args.engine_arg or ():
        key, value = item.split("=", 1)
        engine_args[key] = json.loads(value)
    result: dict[str, Any] = {
        "mode": args.mode,
        "tp": args.tp,
        "engine_args": engine_args,
        "shadow": args.shadow,
        "allow_untested": args.allow_untested,
    }
    # SGLang kills its parent process when a scheduler child fails (an adapter refusal is
    # one), so the engine runs in its own child process and session.
    request = out / "engine-request.json"
    response = out / "engine.json"
    response.unlink(missing_ok=True)
    request.write_text(
        json.dumps({"engine_args": engine_args, "new_tokens": args.new_tokens}, indent=2)
    )
    started = time.time()
    child = subprocess.run(
        [
            sys.executable,
            __file__,
            "engine",
            "--request",
            str(request),
            "--response",
            str(response),
        ],
        start_new_session=True,
        check=False,
    )
    result["engine_returncode"] = child.returncode
    if response.is_file():
        result.update(json.loads(response.read_text()))
    else:
        result["engine_start_error"] = f"engine process exited with {child.returncode}"
    result["seconds"] = round(time.time() - started, 1)
    ranks = {}
    for path in sorted((readback / "sglang").glob("rank*.json")):
        ranks[path.stem] = json.loads(path.read_text())
    result["ranks"] = ranks
    records = {}
    for path in sorted((readback / "sglang").glob("rank*-target-logprobs.jsonl")):
        records[path.name] = [json.loads(line) for line in path.read_text().splitlines() if line]
    result["captured"] = {name: len(rows) for name, rows in records.items()}
    result["checks"] = _checks(result, records, args)
    (out / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["checks"], indent=2))
    return result


def engine(request: Path, response: Path) -> int:
    """The engine phase of ``run``, in its own process: generate the fixed workload."""

    spec = json.loads(request.read_text())
    import sglang as sgl

    result: dict[str, Any] = {}
    try:
        server = sgl.Engine(**spec["engine_args"])
    except Exception as error:  # noqa: BLE001 - a refusal is an expected outcome
        result["engine_start_error"] = f"{type(error).__name__}: {error}"[-4000:]
        response.write_text(json.dumps(result, indent=2) + "\n")
        return 1
    params = {"temperature": 0.0, "max_new_tokens": spec["new_tokens"]}
    outputs = {}
    workloads = {"batch": PROMPTS, "single": PROMPTS[:1], "batch_repeat": PROMPTS}
    for name, prompts in workloads.items():
        got = server.generate(input_ids=prompts, sampling_params=params, return_logprob=True)
        rows = []
        for prompt, item in zip(prompts, got, strict=True):
            meta = item["meta_info"]
            logprobs = meta.get("output_token_logprobs") or []
            rows.append(
                {
                    "rid": meta.get("id"),
                    "prompt_len": len(prompt),
                    "output_ids": item.get("output_ids"),
                    "sglang_logprobs": [lp[0] for lp in logprobs],
                    "sglang_logprob_bits": [_float_bits(lp[0]) for lp in logprobs],
                }
            )
        outputs[name] = rows
    result["outputs"] = outputs
    server.shutdown()
    response.write_text(json.dumps(result, indent=2) + "\n")
    return 0


def _checks(result: dict[str, Any], records: dict[str, list], args) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    ranks = result["ranks"]
    if args.expect_refusal:
        refused = [r.get("refused", "") for r in ranks.values()]
        checks["engine_refused"] = "engine_start_error" in result
        checks["every_rank_refused"] = bool(refused) and all(refused) and len(refused) == args.tp
        checks["refusal_names"] = {
            needle: bool(refused) and all(needle in text for text in refused)
            for needle in args.expect_refusal
        }
        checks["pass"] = (
            checks["engine_refused"]
            and checks["every_rank_refused"]
            and all(checks["refusal_names"].values())
        )
        return checks
    checks["engine_started"] = "engine_start_error" not in result
    checks["ranks_reported"] = len(ranks) == args.tp
    checks["readback_clean"] = {name: not r.get("readback") for name, r in ranks.items()}
    checks["forwards"] = {name: r.get("forwards") for name, r in ranks.items()}
    impl = {}
    for name, report in ranks.items():
        counter: dict[str, int] = {}
        for site in report.get("sites", []):
            counter[site["implementation"]] = counter.get(site["implementation"], 0) + 1
        impl[name] = counter
    checks["implementations"] = impl
    # Captured logprobs: one record per sampled row; compare with SGLang's returned logprobs
    # for the decode rows, matched by (rid, position) order within each request.
    first = next(iter(records.values()), [])
    checks["capture_rows"] = len(first)
    compared = [r for r in first if r.get("sglang_logprob") is not None]
    checks["capture_vs_sglang"] = {
        "rows": len(compared),
        "bitwise_equal": sum(
            1 for r in compared if _float_bits(r["sglang_logprob"]) == r["logprob_bits"]
        ),
        "max_abs_diff": max(
            (abs(r["logprob"] - r["sglang_logprob"]) for r in compared), default=None
        ),
    }
    if len(records) > 1:
        rank_bits = [[r["logprob_bits"] for r in rows] for rows in records.values()]
        checks["capture_identical_across_ranks"] = all(b == rank_bits[0] for b in rank_bits)
    # The single request equals request 0 of the batch: does its capture match bit for bit?
    outputs = result.get("outputs", {})
    if outputs:
        batch_rid = outputs["batch"][0]["rid"]
        single_rid = outputs["single"][0]["rid"]
        by_rid: dict[Any, list] = {}
        for r in first:
            by_rid.setdefault(r["rid"], []).append((r["position"], r["token"], r["logprob_bits"]))
        a, b = by_rid.get(batch_rid, []), by_rid.get(single_rid, [])
        checks["batch_vs_single"] = {
            "rows": min(len(a), len(b)),
            "same_tokens": [x[1] for x in a] == [x[1] for x in b],
            "bitwise_equal_rows": sum(1 for x, y in zip(a, b) if x == y),
        }
        if "batch_repeat" in outputs:
            # The same batch again: run-to-run determinism of every request's capture.
            first_rids = [row["rid"] for row in outputs["batch"]]
            again_rids = [row["rid"] for row in outputs["batch_repeat"]]
            pairs = [(by_rid.get(x, []), by_rid.get(y, [])) for x, y in zip(first_rids, again_rids)]
            checks["batch_repeat"] = {
                "rows": sum(min(len(x), len(y)) for x, y in pairs),
                "bitwise_equal_rows": sum(1 for x, y in pairs for p, q in zip(x, y) if p == q),
            }
    checks["pass"] = (
        checks["engine_started"]
        and checks["ranks_reported"]
        and all(checks["readback_clean"].values())
        and checks["capture_rows"] > 0
    )
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("slice")
    s.add_argument("--shards", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--manifest", default="configs/models/qwen3_6_35b_a3b.json")
    s.add_argument("--layers", type=int, default=4)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--mode", choices=("observe", "partial", "strict"), required=True)
    r.add_argument("--tp", type=int, default=1)
    r.add_argument("--shadow", action="store_true")
    r.add_argument("--allow-untested", action="store_true")
    r.add_argument("--deterministic", action="store_true")
    r.add_argument("--new-tokens", type=int, default=16)
    r.add_argument("--mem-fraction", type=float, default=0.6)
    r.add_argument("--engine-arg", action="append", help="extra Engine kwarg key=<json>")
    r.add_argument(
        "--expect-refusal",
        action="append",
        help="the engine must refuse to start and every rank report must contain this text",
    )
    e = sub.add_parser("engine", help="internal: the engine phase of run, in a child process")
    e.add_argument("--request", required=True)
    e.add_argument("--response", required=True)
    args = parser.parse_args(argv)
    if args.command == "engine":
        return engine(Path(args.request), Path(args.response))
    if args.command == "slice":
        print(
            json.dumps(
                slice_checkpoint(
                    Path(args.shards), Path(args.out), Path(args.manifest), args.layers
                ),
                indent=2,
            )
        )
        return 0
    result = run(args)
    return 0 if result["checks"].get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
