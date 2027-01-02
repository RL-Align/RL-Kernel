# SPDX-License-Identifier: Apache-2.0
"""QW4-64 regression tests with controlled cache and state faults."""

import json

import pytest
import torch

from rl_engine.validation.models import qwen4_long_context as lc


@pytest.mark.parametrize("length", lc.STAGES)
def test_geometry_counts_both_kv_banks_and_e4m3_scales(length):
    assert lc.kv_bytes(length) == {
        "payload": 5120 * length,
        "scales": 640 * length,
        "total": 5760 * length,
    }


@pytest.mark.parametrize("length", [0, -1, True, 4096.0, 1048577])
def test_invalid_geometry(length):
    with pytest.raises(ValueError, match="window"):
        lc.kv_bytes(length)


@pytest.mark.parametrize("length", [4096.0, 1024, 32769, *lc.STAGES[2:]])
def test_fixture_cannot_authorize_longer_runs(length):
    with pytest.raises(ValueError, match="fixture"):
        lc.run(length)


@pytest.mark.parametrize("length", lc.STAGES[:2])
def test_qsa_rollover_tail_and_long_range_ties(length):
    tokens = lc._check_qsa(length, "cpu")
    assert (tokens[:3] >= 0).sum(1).tolist() == [1, 3, 4]
    assert (tokens[3:10] >= 0).sum(1).tolist() == [2047, 2048, 2049, 2050, 2051, 2048, 2049]
    assert tokens[-2, -3:].tolist() == list(range(length - 4, length - 1))
    assert tokens[-1, -3:].tolist() == [-1] * 3
    assert tokens[-1, 0] >= length - 4 * 61


def test_catches_changed_block_order(monkeypatch):
    select = lc.qsa_select_blocks

    def perturb(*args, **kwargs):
        ids = select(*args, **kwargs)
        ids[-1, :2] = ids[-1, :2].flip(0)
        return ids

    monkeypatch.setattr(lc, "qsa_select_blocks", perturb)
    with pytest.raises(AssertionError, match="QSA blocks"):
        lc._check_qsa(4096, "cpu")


def test_paged_kv_partial_last_page_and_ignored_sentinels():
    tokens = lc._check_qsa(35, "cpu")
    result = lc._check_kv(35, "cpu", tokens)
    assert result["selected_tokens_checked"] == int((tokens != -1).sum())
    assert result["single_layer_pool_bytes_including_guard"] == 4 * 16 * 576
    assert result["logical_all_layer_bytes"]["total"] == 35 * 5760


@pytest.mark.parametrize(
    "byte,field", [(0, "payload"), (127, "payload"), (128, "scales"), (143, "scales")]
)
def test_catches_one_bit_in_v_on_second_chunk(monkeypatch, byte, field):
    pack = lc.pack_vllm_nvfp4_row

    def perturb(packed, scales):
        rows = pack(packed, scales)
        if len(rows) < 509:
            rows[-1, 1, 1, byte] ^= 1
        return rows

    monkeypatch.setattr(lc, "pack_vllm_nvfp4_row", perturb)
    with pytest.raises(AssertionError, match=f"NVFP4 {field} mismatch at row 512"):
        lc._check_kv(513, "cpu", lc._check_qsa(513, "cpu"))


def test_quantization_sensitive_to_writer_chunk_size(monkeypatch):
    quantize = lc.nvfp4_kv_quantize

    def perturb(x):
        packed, scales = quantize(x)
        if len(x) == 509:
            packed[0, 0, 0, 0] ^= 1
        return packed, scales

    monkeypatch.setattr(lc, "nvfp4_kv_quantize", perturb)
    with pytest.raises(AssertionError, match="NVFP4 payload mismatch at row 0"):
        lc._check_kv(513, "cpu", lc._check_qsa(513, "cpu"))


@pytest.mark.parametrize("length", lc.STAGES[:2])
def test_ple_full_prefix_and_every_shard_edge(length):
    result = lc._check_ple(length, "cpu")
    assert result["checkpoint_rows_per_shard"] == 1_250_028
    assert result["padded_rows_per_shard"] == 1_250_304
    assert result["hash_ids_checked"] == length * 16
    assert result["boundary_ids_checked"] == 256


def test_ple_rejects_shared_geometry_drift(monkeypatch):
    # A wrong split count used to change both the writer and reader together.
    monkeypatch.setitem(lc.SPEC, "split_ngram_parts", 64)
    with pytest.raises(AssertionError, match="PLE geometry"):
        lc._check_ple(2048, "cpu")


@pytest.mark.parametrize("rounding", [0, 1])
def test_ple_rejects_rounding_drift(monkeypatch, rounding):
    # Perturb only the checkpoint rounding or only the runtime padding.
    calls = iter([0, 1])
    ceil = lc.ceil
    monkeypatch.setattr(lc, "ceil", lambda x: ceil(x) + (next(calls) == rounding))
    with pytest.raises(AssertionError, match="PLE (lookup|placement)"):
        lc._check_ple(2048, "cpu")


def test_ple_bad_padded_stride_as_logical_divisor(monkeypatch):
    monkeypatch.setattr(lc, "_ple_addresses", lambda ids, span, stride: ids)
    with pytest.raises(AssertionError, match="PLE (lookup|placement)"):
        lc._check_ple(2048, "cpu")


def test_ple_lost_prefix(monkeypatch):
    original = lc.ple_ngram_hash

    def forget(ids, offsets, previous, layout):
        return original(ids, offsets, torch.full_like(previous, layout.eos_token_id), layout)

    monkeypatch.setattr(lc, "ple_ngram_hash", forget)
    with pytest.raises(AssertionError, match="PLE history mismatch at row 2042"):
        lc._check_ple(4096, "cpu")


def test_4k_report_does_not_claim_live_memory(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["probe", "--through", "4096"])
    threads = torch.get_num_threads()
    try:
        lc.main()
    finally:
        torch.set_num_threads(threads)
    (report,) = json.loads(capsys.readouterr().out)
    assert report["fixture_cuda_peak"] is None
    assert report["full_text_validated"] is False
    assert report["length"] == report["gdn_reduced_cpu"]["tokens"] == 4096
    assert report["qsa"]["max_selected_tokens"] == 2051


def test_cuda_cannot_fall_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="NVIDIA"):
        lc.run(4096, "cuda")


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("length", lc.STAGES[:2])
def test_cuda_component_parity(length):
    ext = pytest.importorskip("rl_engine._C")
    for symbol in (
        "stable_topk_per_row_out",
        "nvfp4_kv_quantize_forward",
        "nvfp4_kv_dequantize_forward",
        "nvfp4_kv_roundtrip_forward",
    ):
        if not hasattr(ext, symbol):
            pytest.skip(f"requires {symbol}")
    selected = lc._check_qsa(length, "cuda")
    lc._check_kv(length, "cuda", selected)
    lc._check_ple(length, "cuda")


def test_gdn_replays_both_banks():
    report = lc.check_gdn(17)
    assert report["tokens"] == 17 and report["restored_tokens"] == 4
    assert report["state_shape"] == [2, 2, 3] and report["state_dtype"] == "torch.float32"
    assert report["history_shape"] == [10, 3] and report["history_dtype"] == "torch.bfloat16"


@pytest.mark.parametrize(
    "bank,value,reason",
    [(0, 0.0, "recurrent mismatch"), (1, 0.0, "history mismatch"), (0, float("nan"), "non-finite")],
)
def test_gdn_rejects_corrupt_restore(monkeypatch, bank, value, reason):
    restore = lc._restore_gdn

    def corrupt(*args):
        pair = restore(*args)
        pair[bank][2].fill_(value)
        return pair

    monkeypatch.setattr(lc, "_restore_gdn", corrupt)
    with pytest.raises(AssertionError, match=reason):
        lc.check_gdn(11)


@pytest.fixture
def simulated_cuda(monkeypatch):
    # Exercise the scheduling guard without putting simulated peaks in a probe report.
    gib = 1 << 30
    calls = []
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda gpu: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda gpu: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda gpu: 2 * gib)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda gpu: (14 * gib, 16 * gib))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda gpu: 2 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda gpu: 3 * gib)

    def validate(length):
        calls.append(length)
        return length

    return calls, validate


def test_text_stage_order_and_kv_growth(simulated_cuda):
    calls, validate = simulated_cuda
    rows = list(lc.measure_text_stages(validate, through=lc.STAGES[-1], headroom_bytes=1 << 30))
    assert calls == [4096, 32768, 131072, 262144, 1048576]
    assert rows[2]["estimated_bytes"] == (3 << 30) + (131072 - 32768) * 5760


def test_text_peak_growth_stops_before_128k(simulated_cuda, monkeypatch):
    calls, validate = simulated_cuda
    peaks = iter([3 << 30, 6 << 30])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda gpu: next(peaks))
    with pytest.raises(MemoryError, match="131072"):
        list(lc.measure_text_stages(validate, through=131072, headroom_bytes=1 << 30))
    assert calls == [4096, 32768]


def test_changed_free_memory_stops_before_next_allocation(simulated_cuda, monkeypatch):
    calls, validate = simulated_cuda
    free = iter([14 << 30] * 4 + [1 << 30])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda gpu: (next(free), 16 << 30))
    with pytest.raises(MemoryError, match="131072"):
        list(lc.measure_text_stages(validate, through=131072, headroom_bytes=1 << 30))
    assert calls == [4096, 32768]


@pytest.mark.parametrize("through,margin", [(4097, 1), (32768.0, 1), (4096, 0), (4096, True)])
def test_invalid_stage_or_headroom_does_not_run(simulated_cuda, through, margin):
    calls, validate = simulated_cuda
    with pytest.raises(ValueError):
        list(lc.measure_text_stages(validate, through=through, headroom_bytes=margin))
    assert not calls


@pytest.mark.parametrize("peak", [0, 1 << 30, 16 << 30])
def test_bad_peak_blocks_next_stage(simulated_cuda, monkeypatch, peak):
    calls, validate = simulated_cuda
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda gpu: peak)
    with pytest.raises(MemoryError, match="peak"):
        list(lc.measure_text_stages(validate, through=131072, headroom_bytes=1 << 30))
    assert calls == [4096]


@pytest.mark.parametrize("result", [True, None, 4095, {"scope": "synthetic_components"}])
def test_short_or_synthetic_run_cannot_unlock_next_stage(simulated_cuda, result):
    with pytest.raises(ValueError, match="validated tokens"):
        list(lc.measure_text_stages(lambda n: result, through=131072, headroom_bytes=1 << 30))


def test_allocated_growth_inside_flat_reservations_blocks_128k(simulated_cuda, monkeypatch):
    calls, validate = simulated_cuda
    # Cached blocks hide a 4 GiB increase in actual demand from the reserved peak.
    allocated = iter([2 << 30, 6 << 30])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda gpu: 7 << 30)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda gpu: next(allocated))
    with pytest.raises(MemoryError, match="131072"):
        list(lc.measure_text_stages(validate, through=131072, headroom_bytes=1 << 30))
    assert calls == [4096, 32768]


def test_final_stage_rechecks_headroom_after_external_allocation(simulated_cuda, monkeypatch):
    calls, validate = simulated_cuda
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda gpu: (0 if calls else 14 << 30, 16 << 30)
    )
    with pytest.raises(MemoryError, match="4096"):
        list(lc.measure_text_stages(validate, through=4096, headroom_bytes=1 << 30))
    assert calls == [4096]


def test_worker_cannot_switch_devices_between_stages(simulated_cuda, monkeypatch):
    calls, validate = simulated_cuda
    stages = lc.measure_text_stages(validate, through=32768, headroom_bytes=1 << 30)
    next(stages)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    with pytest.raises(RuntimeError, match="device"):
        next(stages)
    assert calls == [4096]


def test_device_switch_inside_callback_invalidates_peak(simulated_cuda, monkeypatch):
    calls, validate = simulated_cuda
    monkeypatch.setattr(torch.cuda, "current_device", lambda: int(bool(calls)))
    with pytest.raises(RuntimeError, match="device"):
        list(lc.measure_text_stages(validate, through=4096, headroom_bytes=1 << 30))
    assert calls == [4096]


def test_allocated_projection_reuses_cached_blocks(simulated_cuda, monkeypatch):
    calls, validate = simulated_cuda
    allocated = iter([2 << 30, 4 << 30, 5 << 30])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda gpu: 9 << 30)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda gpu: next(allocated))
    rows = list(lc.measure_text_stages(validate, through=131072, headroom_bytes=1 << 30))
    assert calls == [4096, 32768, 131072]
    assert rows[-1]["estimated_bytes"] == (4 << 30) + 74899 * (131072 - 32768)
    assert rows[-1]["end_limit_bytes"] == 15 << 30


@pytest.mark.parametrize("peak,valid", [(8, True), (7, False)])
def test_cache_release_preserves_reset_peak(simulated_cuda, monkeypatch, peak, valid):
    calls, validate = simulated_cuda
    # Releasing six cached GiB returns them to free memory, preserving the budget.
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda gpu: (2 if calls else 8) << 30)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda gpu: ((14 if calls else 8) << 30, 16 << 30)
    )
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda gpu: peak << 30)
    stages = lc.measure_text_stages(validate, through=4096, headroom_bytes=1 << 30)
    if valid:
        row = next(stages)
        assert row["peak_reserved_bytes"] == 8 << 30
        assert row["limit_bytes"] == row["end_limit_bytes"] == 15 << 30
    else:
        with pytest.raises(MemoryError, match="invalid or excessive"):
            next(stages)
    assert calls == [4096]
