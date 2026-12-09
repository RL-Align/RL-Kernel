# SPDX-License-Identifier: Apache-2.0
"""INK-36 / INK-58: real SGLang TP readback of the Inkling 2 Mini weights.

Launches one SGLang server on the checkpoint with ``--tp {1,2,4}``, reads every
TP rank's per-parameter GPU checksums back through ``/weights_checker``
(``checksum``), rebuilds each rank's expected tensors from the checkpoint with
:class:`~rl_engine.integrations.common.inkling2_weight_sync.SGLangLayout` and
SGLang's own checksum function, and compares. With ``--tp 2`` / ``--tp 4`` a
clean comparison is the runtime readback that
:func:`rl_engine.models.inkling2.topology_contracts.qualify_tp_ep` asks for.

Run inside the Miles/SGLang image (the expected side imports SGLang's
checksum), with one more visible GPU than ``--tp`` for the expected side::

    python -m rl_engine.integrations.common.inkling2_sglang_readback \\
        --checkpoint <Inkling-2-Mini-bf16> --tp 2 --out tp2.json
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

SERVER_ARGS = (
    "--attention-backend",
    "fa4",
    "--page-size",
    "128",
    "--disable-radix-cache",
    "--skip-server-warmup",
    "--disable-decode-cuda-graph",  # the server only answers weight checks
    "--disable-prefill-cuda-graph",
)


def _request(url: str, payload: dict | None, key: str, timeout: float = 600.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read() or b"{}")


def _get(url: str, key: str) -> dict:
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read() or b"{}")


def launch(
    checkpoint: str, tp: int, ep: int, port: int, gpus: str, log: Path, key: str, mem: float
):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus)
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        checkpoint,
        "--tp-size",
        str(tp),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--admin-api-key",
        key,
        "--mem-fraction-static",
        str(mem),
        *SERVER_ARGS,
    ]
    if ep > 1:
        command += ["--ep-size", str(ep)]
    handle = open(log, "w")
    process = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
    return process, command


def wait_ready(port: int, key: str, process, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"sglang server exited with {process.returncode}")
        try:
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/health", headers={"Authorization": f"Bearer {key}"}
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(10)
    raise TimeoutError("sglang server did not become healthy")


def expected_from_checkpoint(checkpoint: str, placements, device: str) -> dict:
    """``{placement: {sglang_name: checksum}}`` from the safetensors shards."""
    import torch
    from safetensors import safe_open
    from sglang.srt.model_executor.weight_checker import _hash_tensor

    from rl_engine.integrations.common.inkling2_weight_sync import SGLangLayout

    index = json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())
    by_file: dict[str, list[str]] = defaultdict(list)
    for name, filename in index["weight_map"].items():
        by_file[filename].append(name)
    layouts = {placement: SGLangLayout(placement) for placement in placements}
    out: dict = {placement: {} for placement in placements}
    for filename in sorted(by_file):
        with safe_open(str(Path(checkpoint) / filename), framework="pt", device=device) as f:
            for name in sorted(by_file[filename]):
                tensor = f.get_tensor(name)
                for placement, layout in layouts.items():
                    for sglang_name, local in layout.feed(name, tensor):
                        out[placement][sglang_name] = _hash_tensor(local.contiguous())
        torch.cuda.empty_cache()
    for layout in layouts.values():
        if layout.pending():
            raise ValueError(f"incomplete packed parameters {layout.pending()[:4]}")
    return out


def readback_report(args) -> dict:
    from rl_engine.integrations.common.inkling2_weight_sync import SGLangPlacement, compare_digests
    from rl_engine.models.inkling2.topology_contracts import (
        InklingTopology,
        TopologyEvidence,
        qualify_tp_ep,
    )

    key = secrets.token_hex(16)
    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    server_gpus = ",".join(str(i) for i in range(args.first_gpu, args.first_gpu + args.tp))
    process, command = launch(
        args.checkpoint,
        args.tp,
        args.ep,
        args.port,
        server_gpus,
        Path(args.out).with_suffix(".server.log"),
        key,
        args.mem_fraction,
    )
    timings = {}
    resolved: dict = {}
    try:
        start = time.time()
        wait_ready(args.port, key, process, args.timeout)
        timings["server_ready_s"] = round(time.time() - start, 1)
        info = _get(f"http://127.0.0.1:{args.port}/server_info", key)
        # This SGLang build resolves ep_size = tp_size for Inkling 2 (megamoe
        # all-to-all): attention is TP-sharded, experts EP-sharded.
        resolved = {
            k: info.get(k) for k in ("tp_size", "ep_size", "moe_a2a_backend", "moe_dp_size")
        }
        start = time.time()
        response = _request(
            f"http://127.0.0.1:{args.port}/weights_checker",
            {"action": "checksum", "skip_tensor_list": ["mlp.gate._one"]},
            key,
        )
        timings["readback_s"] = round(time.time() - start, 1)
    finally:
        process.terminate()
        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
    Path(args.out).with_suffix(".response.json").write_text(json.dumps(response))
    ranks = response.get("ranks") or []
    ep_size = int(resolved.get("ep_size") or args.ep)
    placements = [
        SGLangPlacement.from_parallelism_info(entry["parallelism_info"], ep_size=ep_size)
        for entry in ranks
    ]
    start = time.time()
    expected = expected_from_checkpoint(args.checkpoint, placements, args.expected_device)
    timings["expected_s"] = round(time.time() - start, 1)
    per_rank = []
    all_ok = bool(ranks)
    for entry, placement in zip(ranks, placements):
        comparison = compare_digests(expected[placement], entry["checksums"])
        all_ok &= comparison.ok
        per_rank.append(
            {
                "placement": placement.__dict__,
                "parallelism_info": entry["parallelism_info"],
                **comparison.to_dict(),
            }
        )
    topology = InklingTopology(tensor_parallel=args.tp, world_size=args.tp)
    evidence = None
    if all_ok:
        evidence = TopologyEvidence(
            framework="sglang",
            platform="cuda",
            topology=topology,
            attention_backend="fa4",
            router_backend="sglang.inkling2.route_topk",
            cache_isolation=True,
            reduction_order=(
                f"weights only: per-rank parameter readback equals the attention-TP{args.tp} / "
                f"MoE-EP{ep_size} shard layout"
            ),
            source=str(Path(args.out).name),
        )
    report = qualify_tp_ep(topology, evidence=evidence)
    return {
        "tp": args.tp,
        "ep": ep_size,
        "server_resolved": resolved,
        "checkpoint": Path(args.checkpoint).name,
        "server_command": [c if c != key else "<admin-key>" for c in command[1:]],
        "ranks": len(ranks),
        "all_ok": all_ok,
        "per_rank": per_rank,
        "timings": timings,
        "qualify_tp_ep": report.to_dict(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--port", type=int, default=30123)
    parser.add_argument("--first-gpu", type=int, default=0)
    parser.add_argument("--mem-fraction", type=float, default=0.55)
    parser.add_argument("--expected-device", default="cuda:0")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    report = readback_report(args)
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    print(
        json.dumps(
            {k: report[k] for k in ("tp", "ranks", "all_ok")}
            | {"status": report["qualify_tp_ep"]["status"]}
        )
    )
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
