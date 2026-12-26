# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Opt-in lifecycle tests against an installed SGLang v0.5.22 CUDA worker."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.metadata import entry_points, version
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

import pytest

MODEL = os.getenv("RLK_SGLANG_GDN_TEST_MODEL")
pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not MODEL, reason="Set RLK_SGLANG_GDN_TEST_MODEL to run the CUDA suite"),
]

PREFIX = "gdn-test-"
PROMPT = list(range(1000, 1008))
PEER = list(range(2110, 2118))
HISTORY = list(range(4100, 4612))
TAIL = list(range(5700, 5706))


def _request(port, path, payload=None, *, timeout=180):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(f"http://127.0.0.1:{port}{path}", body, {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        content = response.read()
        return json.loads(content) if content else None


@contextmanager
def _server(root, *, radix):
    assert version("sglang") == "0.5.22"
    plugins = {ep.name for ep in entry_points(group="sglang.srt.plugins")}
    assert "rlk_gdn_test_fixture" in plugins
    assert "rl_kernel_gdn_state" not in plugins, "Reinstall RL-Kernel to refresh entry points"
    model = Path(MODEL).resolve()
    config = json.loads((model / "config.json").read_text())
    layer_types = config.get("text_config", config)["layer_types"]
    gdn_layers = [i for i, kind in enumerate(layer_types) if kind == "linear_attention"]
    assert gdn_layers, model
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--context-length",
        "2048",
        "--max-running-requests",
        "2" if radix else "1",
        "--max-mamba-cache-size",
        "16" if radix else "1",
        "--mamba-radix-cache-strategy",
        "extra_buffer" if radix else "auto",
        "--mem-fraction-static",
        "0.55",
        "--chunked-prefill-size",
        "256",
        "--disable-prefill-cuda-graph",
        "--disable-decode-cuda-graph",
        "--skip-server-warmup",
    ]
    if not radix:
        # Recheck admission while the cancelled row still counts against the
        # microbatch limit. Keep the physical pool at one slot to force reuse.
        command.extend(
            [
                "--disable-radix-cache",
                "--enable-priority-scheduling",
                "--pp-max-micro-batch-size",
                "2",
            ]
        )
    env = dict(
        os.environ,
        RLK_GDN_TEST_CONTROL=str(root),
        SGLANG_PLUGINS="rlk_gdn_test_fixture",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    log_path = root / "server.log"
    with log_path.open("wb") as log:
        worker = subprocess.Popen(
            command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            until = time.monotonic() + 240
            while True:
                try:
                    _request(port, "/model_info", timeout=2)
                    break
                except OSError:
                    if worker.poll() is not None or time.monotonic() >= until:
                        pytest.fail(log_path.read_text(errors="replace")[-7000:])
                    time.sleep(1)
            yield port, root, gdn_layers
        finally:
            worker.terminate()
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait(timeout=5)


@pytest.fixture(scope="module")
def radix_engine(tmp_path_factory):
    with _server(tmp_path_factory.mktemp("gdn-radix"), radix=True) as engine:
        yield engine


def _generate(engine, names, tokens, *, salt=None, count=3):
    sampling = {"temperature": 0, "max_new_tokens": count, "ignore_eos": True}
    salts = names if salt is None else salt
    if isinstance(names, list):
        rids = [PREFIX + name for name in names]
        sampling = [sampling] * len(names)
    else:
        rids = PREFIX + names
    return _request(
        engine[0],
        "/generate",
        {"rid": rids, "input_ids": tokens, "cache_salt": salts, "sampling_params": sampling},
    )


def _trace(engine, name):
    _, root, gdn_layers = engine
    rid = "dump-" + name
    _generate(engine, rid, [1990, 1991], count=1)
    trace = json.loads((root / f"{PREFIX}{rid}.json").read_text())
    by_tick = defaultdict(list)
    for record in _events(trace, "processed"):
        by_tick[record["forward_iter"]].append(record)

    for frame in trace["frames"]:
        tick = frame["tick"]
        delivered = frame["delivered"]
        assert frame["layers"] == gdn_layers, f"forward {tick} native GDN layers"
        assert [layer for layer, *_ in delivered] == gdn_layers, f"forward {tick} delivered layers"
        for layer, conv_ok, ssm_ok, slots, offsets in delivered:
            where = f"forward {tick} layer {layer}"
            assert conv_ok, f"{where} conv_states"
            assert ssm_ok, f"{where} ssm_states"
            assert slots == frame["slots"], f"{where} cache_indices"
            assert offsets == frame["offsets"], f"{where} query_start_loc"

        records = by_tick.pop(tick, [])
        rows = [(r["batch_row"], r["request_id"]) for r in records]
        assert rows == list(enumerate(frame["rids"])), f"forward {tick} completion rows"
        for record, length in zip(records, frame["seq_lens"], strict=True):
            where = f"forward {tick} row {record['batch_row']} {record['request_id']}"
            cancelled = frame["delay"] in ("cancel", "overshoot")
            retracted = frame["delay"] in ("cold", "warm") and record["request_id"].endswith(
                "-victim"
            )
            if cancelled or retracted:
                assert record["processed_length"] is None, where
            else:
                assert record["status"] in ("completed", "finished"), where
                assert record["processed_length"] == length, f"{where} processed_length"
    assert not by_tick, f"unexpected forward_iter values: {list(by_tick)}"
    return trace


def _frames(trace, rid):
    return [frame for frame in trace["frames"] if PREFIX + rid in frame["rids"]]


def _events(trace, kind):
    return (event for event in trace["events"] if event["kind"] == kind)


def _record(trace, tick, name):
    (record,) = [
        item
        for item in _events(trace, "processed")
        if item["forward_iter"] == tick and item["request_id"] == PREFIX + name
    ]
    return record


def _state(snapshot, row):
    return {family: states[row] for family, states in snapshot.items()}


def _inputs(frame, row):
    start, end = frame["offsets"][row : row + 2]
    return frame["inputs"][start:end], frame["positions"][start:end]


def _assert_equal_row(measured, row, reference, ref_row):
    assert _inputs(measured, row) == _inputs(reference, ref_row)
    assert len(measured["inputs"]) == len(reference["inputs"])
    assert _state(measured["after"], row) == _state(reference["after"], ref_row)
    assert measured["logits"][row] == reference["logits"][ref_row]


def _assert_prompt_and_decode(trace, name, frames, reference):
    for frame, control, length in zip(frames, reference, (8, 9, 10), strict=True):
        _assert_equal_row(frame, 0, control, 0)
        assert _record(trace, frame["tick"], name)["processed_length"] == length


def _wait_for_signal(path, request, timeout):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if request.done():
            request.result()
            pytest.fail(f"Request finished before {path.name} was signalled")
        if time.monotonic() >= deadline:
            pytest.fail(f"Timed out waiting for {path.name}")
        time.sleep(0.002)


def test_overlap_cancel_finishes_old_write_before_reset_and_slot_reuse(tmp_path):
    ready = tmp_path / "cancel-ready"
    # Close the server before joining any HTTP requests still blocked on a failed test.
    with ThreadPoolExecutor(max_workers=2) as executor, _server(tmp_path, radix=False) as engine:
        reference = _generate(engine, "cancel-reference", PEER)
        old = executor.submit(_generate, engine, "cancel-old", PROMPT, count=64)
        try:
            _wait_for_signal(ready, old, timeout=45)
            _request(engine[0], "/abort_request", {"rid": PREFIX + "cancel-old"}, timeout=3)
            replacement = executor.submit(_generate, engine, "cancel-new", PEER)
            _wait_for_signal(tmp_path / "cancel-replacement-dispatched", replacement, timeout=5)
        finally:
            (tmp_path / "cancel-continue").touch()
        assert old.result(timeout=45)["meta_info"]["finish_reason"]["type"] == "abort"
        new_output = replacement.result(timeout=45)
        assert new_output["output_ids"] == reference["output_ids"]
        assert new_output["meta_info"]["cached_tokens"] == 0
        trace = _trace(engine, "cancel")

    terminal, late = [frame for frame in _frames(trace, "cancel-old") if frame["delay"] is not None]
    new = _frames(trace, "cancel-new")
    cold = _frames(trace, "cancel-reference")
    (abort,) = _events(trace, "abort")
    (release,) = [event for event in _events(trace, "release") if late["tick"] in event["pending"]]
    (binding,) = [
        event
        for event in _events(trace, "bind")
        if event["binding"]["rid"] == PREFIX + "cancel-new"
    ]
    (old_result,) = [event for event in _events(trace, "result") if event["tick"] == late["tick"]]
    assert terminal["tick"] == int(ready.read_text()) and terminal["tick"] in abort["pending"]
    assert late["tick"] in binding["pending_at_start"]
    assert not release["binding"]["holds_state"]
    assert abort["order"] < release["order"] < binding["order"] < old_result["order"]
    assert late["slots"] == new[0]["slots"] == new[0]["clear"]["slots"]
    old_req, new_req = late["bindings"][0], new[0]["bindings"][0]
    assert old_req["request"] != new_req["request"] and old_req["row"] == new_req["row"]
    assert new_req["generation"] == old_req["generation"] + 1
    assert _record(trace, terminal["tick"], "cancel-old")["status"] == "discarded"
    assert _record(trace, late["tick"], "cancel-old")["status"] == "already_finished"
    assert late["after"] == new[0]["clear"]["before"]
    assert all(
        late["before"][key][0]["hash"] != late["after"][key][0]["hash"] for key in ("conv", "ssm")
    )
    assert new[0]["clear"]["after"] == new[0]["before"]
    assert all(row["nonzero"] == 0 for values in new[0]["before"].values() for row in values)
    _assert_prompt_and_decode(trace, "cancel-new", new, cold)


def test_overlap_eager_padding_keeps_state_and_completion_isolated(radix_engine):
    padded = _generate(radix_engine, "pad", PROMPT)
    real = _generate(radix_engine, ["pad-ref-a", "pad-ref-b"], [PROMPT, PEER])
    trace = _trace(radix_engine, "padding")
    pad_frames, ref_frames = _frames(trace, "pad"), _frames(trace, "pad-ref-a")
    assert padded["output_ids"] == real[0]["output_ids"]
    _assert_prompt_and_decode(trace, "pad", pad_frames, ref_frames)
    assert pad_frames[0]["offsets"] == [0, 8] and len(pad_frames[0]["inputs"]) == 16
    for frame in pad_frames[1:]:
        live, padding = frame["slots"]
        assert live > 0 and padding == 0
        assert frame["offsets"] == [0, 1, 2]


def _seed_checkpoint(trace, salt, copy, row=0):
    name = salt + "-seed"
    chunks = _frames(trace, name)
    expected = [(256, "completed"), (512, "finished")]
    for frame, (length, status) in zip(chunks, expected, strict=True):
        assert frame["phase"] == "EXTEND" and frame["rids"] == [PREFIX + name]
        record = _record(trace, frame["tick"], name)
        assert (record["processed_length"], record["status"]) == (length, status)
    last = chunks[-1]
    assert _state(last["after"], 0) == _state(copy["source_before"], row), name
    return last["checkpoint_slots"][0]


def test_overlap_prefix_clone_has_independent_writers(radix_engine):
    salts = ("shared", "reference-a", "reference-b")
    for salt in salts:
        seed = _generate(radix_engine, salt + "-seed", HISTORY, salt=salt, count=1)
        assert seed["meta_info"]["cached_tokens"] == 0
    tokens = [HISTORY + TAIL, HISTORY + list(range(6100, 6106))]
    clone = _generate(radix_engine, ["clone-a", "clone-b"], tokens, salt=["shared", "shared"])
    control = _generate(
        radix_engine, ["clone-ref-a", "clone-ref-b"], tokens, salt=["reference-a", "reference-b"]
    )
    trace = _trace(radix_engine, "clone")
    shared = _frames(trace, "clone-a")
    isolated = _frames(trace, "clone-ref-a")
    assert all(row["meta_info"]["cached_tokens"] == 512 for row in clone + control)
    assert [row["output_ids"] for row in clone] == [row["output_ids"] for row in control]
    assert len(shared) == len(isolated) == 3
    prefill = shared[0]
    reference_prefill = isolated[0]
    source = _seed_checkpoint(trace, salts[0], prefill["copy"])
    ref_a, ref_b = (
        _seed_checkpoint(trace, salt, reference_prefill["copy"], row)
        for row, salt in enumerate(salts[1:])
    )
    sources = {source, ref_a, ref_b}
    assert len(sources) == 3 and min(sources) > 0
    assert prefill["prefixes"] == reference_prefill["prefixes"] == [512, 512]
    assert prefill["copy"]["src"] == [source, source]
    assert reference_prefill["copy"]["src"] == [ref_a, ref_b]
    for frame in (prefill, reference_prefill):
        assert frame["copy"]["dst"] == frame["slots"]
        assert len(set(frame["slots"])) == 2 and sources.isdisjoint(frame["slots"])
    original = _state(prefill["copy"]["source_before"], 0)
    assert all(value["nonzero"] > 0 for value in original.values())
    for row in (0, 1):
        assert original == _state(reference_prefill["copy"]["source_before"], row)
        assert (
            original == _state(prefill["copy"]["dest_after"], row) == _state(prefill["before"], row)
        )
    for index, (actual, reference) in enumerate(zip(shared, isolated, strict=True)):
        assert actual["slots"] == prefill["slots"]
        assert _state(actual["source_after"], 0) == original
        assert _state(actual["after"], 0) != _state(actual["after"], 1)
        for row, name in enumerate(("clone-a", "clone-b")):
            _assert_equal_row(actual, row, reference, row)
            assert _record(trace, actual["tick"], name)["processed_length"] == 518 + index


@pytest.mark.parametrize("prefix_len", [0, 512])
def test_overlap_retraction_discards_old_result_and_replays_input(radix_engine, prefix_len):
    kind = "warm" if prefix_len else "cold"
    keeper, victim = kind + "-keep", kind + "-victim"
    prompt = HISTORY + TAIL if prefix_len else list(range(3050, 3062))
    salt, reference_salt = kind + "-replay", kind + "-reference"
    if prefix_len:
        for seed_salt in (salt, reference_salt):
            seed = _generate(radix_engine, seed_salt + "-seed", HISTORY, salt=seed_salt, count=1)
            assert seed["meta_info"]["cached_tokens"] == 0
    outputs = _generate(
        radix_engine, [keeper, victim], [PEER, prompt], salt=[keeper, salt], count=6
    )
    trace = _trace(radix_engine, kind + "-retract")
    victim_frames = _frames(trace, victim)
    (old,) = [frame for frame in victim_frames if frame["delay"] == kind]
    (resume,) = [
        frame
        for frame in victim_frames
        if frame["phase"] == "EXTEND"
        and frame["bindings"][frame["rids"].index(PREFIX + victim)]["retractions"] == 1
    ]
    (release,) = [event for event in _events(trace, "release") if old["tick"] in event["pending"]]
    (trigger,) = _events(trace, "retract")
    assert old["tick"] in trigger["pending"] and not release["binding"]["holds_state"]
    old_record = _record(trace, old["tick"], victim)
    assert old_record["status"] == "retracted"
    (resumed_launch,) = [
        event for event in _events(trace, "launch") if event["tick"] == resume["tick"]
    ]
    assert release["order"] < old_record["order"] < resumed_launch["order"]
    row = resume["rids"].index(PREFIX + victim)
    old_row = old["rids"].index(PREFIX + victim)
    new_binding, old_binding = resume["bindings"][row], old["bindings"][old_row]
    assert new_binding["request"] == old_binding["request"]
    if new_binding["row"] == old_binding["row"]:
        assert new_binding["generation"] > old_binding["generation"]
    committed = release["binding"]["outputs"]
    assert new_binding["outputs"] == committed
    replay = prompt + committed
    assert resume["prefixes"][row] == prefix_len and _inputs(resume, row)[0] == replay[prefix_len:]
    assert _record(trace, resume["tick"], victim)["processed_length"] == len(replay)
    reference = _generate(radix_engine, kind + "-reference", replay, salt=reference_salt, count=1)
    assert reference["meta_info"]["cached_tokens"] == prefix_len
    (baseline,) = _frames(_trace(radix_engine, kind + "-reference"), kind + "-reference")
    if prefix_len:
        first = victim_frames[0]
        first_row = first["rids"].index(PREFIX + victim)
        first_copy, resumed_copy, reference_copy = first["copy"], resume["copy"], baseline["copy"]
        source = _seed_checkpoint(trace, salt, first_copy)
        reference_source = _seed_checkpoint(trace, reference_salt, reference_copy)
        assert source > 0 and reference_source > 0 and source != reference_source
        for frame, row_id, copy, slot in (
            (first, first_row, first_copy, source),
            (resume, row, resumed_copy, source),
            (baseline, 0, reference_copy, reference_source),
        ):
            assert frame["prefixes"][row_id] == prefix_len
            assert copy["src"] == [slot] and copy["dst"] == [frame["slots"][row_id]]
            assert slot not in frame["slots"]
        original = _state(first_copy["source_before"], 0)
        assert all(value["nonzero"] > 0 for value in original.values())
        assert original == _state(reference_copy["source_before"], 0)
        assert original == _state(resumed_copy["source_before"], 0)
        assert original == _state(resumed_copy["dest_after"], 0) == _state(resume["before"], row)
        assert original == _state(resume["source_after"], 0)
    else:
        assert all(value["nonzero"] == 0 for value in _state(resume["before"], row).values())

    victim_output = next(item for item in outputs if item["meta_info"]["id"] == PREFIX + victim)
    assert victim_output["output_ids"][: len(committed) + 1] == committed + reference["output_ids"]
    _assert_equal_row(resume, row, baseline, 0)
