# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Replay the published QW4-10 packed case and record exact rows and device activity."""

import hashlib
import json
import platform
import runpy
import sys
from itertools import accumulate, chain
from pathlib import Path

import torch

from rl_engine.models.qwen4.ple import PleHashLayout, ple_ngram_hash

root = Path.cwd()
expected_device, output_dir = sys.argv[1:]
out = Path(output_dir)
out.mkdir(parents=True, exist_ok=True)
source = Path(ple_ngram_hash.__code__.co_filename).resolve()
assert source == root / "rl_engine/models/qwen4/ple.py", source
assert torch.cuda.is_available(), "PyTorch device unavailable"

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
    assert torch.version.cuda and not torch.version.hip and expected_device in name, environment
    assert capability == {"RTX 3050 Ti": (8, 6), "H100": (9, 0)}[expected_device], environment
else:
    assert expected_device in ("MI350X", "MI355X"), expected_device
    assert torch.version.hip and not torch.version.cuda, environment
    assert arch and arch.split(":")[0] == "gfx950", environment
    # Some AMD runtime versions expose the ASIC name in place of the marketing name.
    # The device inventory is also required to distinguish the two gfx950 SKUs.
    for sku in ("MI350X", "MI355X"):
        if sku in name.upper():
            assert sku == expected_device, environment

cases = runpy.run_path("tests/models/qwen4/test_ple_ngram_hash.py")
eos, img, vid = (cases[key] for key in ("_EOS", "_IMAGE", "_VIDEO"))
requests = ((13, img, img, 17, eos, 19, 23), (), (248319, vid, 29), (37,))
windows = []
for request in requests:
    history = (eos, eos) + request
    for index, token in enumerate(request):
        older, previous = history[index : index + 2]
        windows.append((token, previous, eos if previous == eos else older))
expected = torch.tensor(
    cases["_oracle_rows"](windows, cases["_PUBLISHED_MULTIPLIERS"], cases["_PUBLISHED_PRIMES"]),
    dtype=torch.int64,
)
layout = PleHashLayout.from_config(
    vocab_size=248320,
    eos_token_id=eos,
    ngram_vocab_size_base=10_000_000,
    ple_layer_index=0,
    device=device,
)
ids = torch.tensor(list(chain.from_iterable(requests)), device=device)
offsets = torch.tensor(list(accumulate(map(len, requests), initial=0)), device=device)
previous2 = torch.full((len(requests), 2), eos, device=device)

activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
with torch.profiler.profile(activities=activities) as profile:
    with torch.profiler.record_function("QW4-10 ple_ngram_hash"):
        rows = ple_ngram_hash(ids, offsets, previous2, layout)
    torch.cuda.synchronize(device)
assert rows.device == device and rows.dtype == torch.int64 and rows.is_contiguous()
assert rows.shape == expected.shape == (11, 16)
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
assert result["mismatch_count"] == 0, result
assert result["sha256"] == "bed802c8ac13760993eefde708d08f2a717081c5c6596f061a1dab6fcea9f04e"
assert {
    "aten::searchsorted",
    "aten::index",
    "aten::mul",
    "aten::bitwise_xor",
    "aten::remainder",
} <= aten_ops, aten_ops
assert kernels, "Profiler trace contains no device kernel events"
