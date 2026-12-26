# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Replay the published QW4-10 packed case and record exact rows and device activity."""

import hashlib
import json
import platform
import sys
from pathlib import Path

import torch

from rl_engine.models.qwen4.ple import PleHashLayout, ple_ngram_hash
from tools.validation.models.qwen4_ple_hash_golden import (
    EOS,
    PUBLISHED_MULTIPLIERS,
    PUBLISHED_PRIMES,
    PUBLISHED_REQUESTS,
    PUBLISHED_WINDOWS,
    oracle_rows,
    packed_inputs,
)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


root = Path.cwd()
expected_device, output_dir = sys.argv[1:]
out = Path(output_dir)
out.mkdir(parents=True, exist_ok=True)
source = Path(ple_ngram_hash.__code__.co_filename).resolve()
require(source == root / "rl_engine/models/qwen4/ple.py", f"Unexpected hash source {source}")
require(torch.cuda.is_available(), "PyTorch device unavailable")

device = torch.device("cuda:0")
name = torch.cuda.get_device_name(device)
capability = torch.cuda.get_device_capability(device)
arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", None)
environment = {
    "python": sys.version,
    "platform": platform.platform(),
    "torch": torch.__version__,
    "torch_git_version": torch.version.git_version,
    "torch_cxx11_abi": torch.compiled_with_cxx11_abi(),
    "torch_cuda": torch.version.cuda,
    "torch_hip": torch.version.hip,
    "name": name,
    "capability": capability,
    "gcnArchName": arch,
    "entry_point": f"{ple_ngram_hash.__module__}.{ple_ngram_hash.__name__}",
    "source": str(source),
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
}
(out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
if expected_device in ("RTX 3050 Ti", "H100"):
    require(torch.version.cuda and not torch.version.hip and expected_device in name, environment)
    require(capability == {"RTX 3050 Ti": (8, 6), "H100": (9, 0)}[expected_device], environment)
else:
    require(expected_device in ("MI350X", "MI355X"), expected_device)
    require(torch.version.hip and not torch.version.cuda, environment)
    require(arch and arch.split(":")[0] == "gfx950", environment)
    # Some AMD runtime versions expose the ASIC name in place of the marketing name.
    # The device inventory is also required to distinguish the two gfx950 SKUs.
    for sku in ("MI350X", "MI355X"):
        if sku in name.upper():
            require(sku == expected_device, environment)

expected = torch.tensor(
    oracle_rows(PUBLISHED_WINDOWS, PUBLISHED_MULTIPLIERS, PUBLISHED_PRIMES), dtype=torch.int64
)
layout = PleHashLayout.from_config(
    vocab_size=248320,
    eos_token_id=EOS,
    ngram_vocab_size_base=10_000_000,
    ple_layer_index=0,
    device=device,
)
ids, offsets, previous2 = packed_inputs(
    PUBLISHED_REQUESTS, [(EOS, EOS)] * len(PUBLISHED_REQUESTS), device
)

activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
with torch.profiler.profile(activities=activities) as profile:
    with torch.profiler.record_function("QW4-10 ple_ngram_hash"):
        rows = ple_ngram_hash(ids, offsets, previous2, layout)
    torch.cuda.synchronize(device)
require(
    rows.device == device and rows.dtype == torch.int64 and rows.is_contiguous(),
    "Expected contiguous int64 witness rows on the selected device",
)
require(rows.shape == expected.shape == (11, 16), f"Unexpected witness shape {rows.shape}")
actual = rows.cpu()
trace_path = out / "trace.json"
profile.export_chrome_trace(str(trace_path))
events = json.loads(trace_path.read_text())["traceEvents"]
kernels = sum(event.get("cat") == "kernel" for event in events)
aten_ops = {event["name"] for event in events if event.get("cat") == "cpu_op"}
actual_rows = actual.tolist()
expected_rows = expected.tolist()


def row_sha256(values):
    # Canonical row-major little-endian signed int64 bytes.
    raw = b"".join(value.to_bytes(8, "little", signed=True) for row in values for value in row)
    return hashlib.sha256(raw).hexdigest()


result = {
    "fixture": "published packed requests",
    "device": str(rows.device),
    "shape": list(rows.shape),
    "dtype": str(rows.dtype),
    "contiguous": rows.is_contiguous(),
    "mismatch_count": (actual != expected).sum().item(),
    "sha256": row_sha256(actual_rows),
    "oracle_sha256": row_sha256(expected_rows),
    "kernel_events": kernels,
    "rows": actual_rows,
    "expected_rows": expected_rows,
}
(out / "exact.json").write_text(json.dumps(result, indent=2) + "\n")
print(
    json.dumps(
        {key: value for key, value in result.items() if key not in ("rows", "expected_rows")}
    )
)
require(result["mismatch_count"] == 0, result)
require(
    result["sha256"] == "bed802c8ac13760993eefde708d08f2a717081c5c6596f061a1dab6fcea9f04e",
    "Published row SHA-256 mismatch",
)
required_ops = {
    "aten::searchsorted",
    "aten::index",
    "aten::mul",
    "aten::bitwise_xor",
    "aten::remainder",
}
require(required_ops <= aten_ops, f"Missing ATen operations {sorted(required_ops - aten_ops)}")
require(kernels > 0, "Profiler trace contains no device kernel events")
