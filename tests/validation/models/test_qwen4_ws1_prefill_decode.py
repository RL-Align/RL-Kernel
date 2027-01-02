# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-30 mixed-cache schedule tests. No checkpoint or GPU required for the CPU cases."""

from dataclasses import fields, replace

import pytest
import torch

from rl_engine.validation.models.qwen4_ws1_prefill_decode import (
    HybridCache,
    assert_qwen4_prefill_decode,
)
from tests.validation.models._qwen4_mixed_cache import MixedCacheFixture, _batch


def test_packed_prefill_decode_and_idle_rows():
    calls = []

    class RecordingSession(MixedCacheFixture):
        def _run(self, batch, *, prefill):
            if len(self.lengths) > 1:
                assert (batch.token_ids >= 0).all()
                offsets = batch.cu_seqlens.tolist()
                for j, row in enumerate(batch.rows):
                    start = self.lengths[row]
                    positions = batch.positions[offsets[j] : offsets[j + 1]]
                    assert positions.tolist() == list(range(start, start + len(positions)))
                calls.append((prefill, batch.rows, offsets))
            return super()._run(batch, prefill=prefill)

    assert_qwen4_prefill_decode(
        RecordingSession, *_batch(), chunk_ends=(1, 3, 4, 5, 8, 9, 10, 12), decode_tokens=3
    )
    # Each direct/chunked handoff decodes 3, 3 and 2 live requests. Inactive rows
    # remain in the cache but leave the packed batch.
    assert [c[1:] for c in calls if not c[0]] == [
        ((3, 2, 0), [0, 1, 2, 3]),
        ((3, 2, 0), [0, 1, 2, 3]),
        ((3, 0), [0, 1, 2]),
    ] * 2
    assert (True, (0, 1, 2, 3, 4), [0, 18, 18, 21, 32, 33]) in calls


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA PyTorch")
def test_eager_cuda_mixed_cache():
    assert_qwen4_prefill_decode(
        MixedCacheFixture, *_batch("cuda"), chunk_ends=(3, 4, 5, 9), include_mixed=True
    )


def test_mixed_step_decodes_first_and_resumes_paused_request():
    calls = []

    class Recording(MixedCacheFixture):
        def mixed(self, batch, *, num_decodes):
            assert num_decodes == 1 and self.lengths == [0, 0, 1, 9, 1]
            assert batch.rows == (2, 0)
            assert batch.cu_seqlens.tolist() == [0, 1, 17]
            assert batch.positions.tolist() == [1, *range(16)]
            calls.append(batch.rows)
            return super().mixed(batch, num_decodes=num_decodes)

        def decode(self, batch):
            if calls:
                calls.append(batch.rows)
            return super().decode(batch)

    assert_qwen4_prefill_decode(Recording, *_batch(), chunk_ends=(4,), include_mixed=True)
    assert calls == [(2, 0), (3, 2, 0), (3, 0)]


@pytest.mark.parametrize("row", [0, 2, 3])
def test_mixed_step_cannot_corrupt_fresh_cached_or_paused_request(row):
    class Leak(MixedCacheFixture):
        def mixed(self, batch, *, num_decodes):
            result = super().mixed(batch, num_decodes=num_decodes)
            self.read_cache(row).gdn_conv.view(torch.uint8)[0, 0] ^= 1
            return result

    with pytest.raises(AssertionError, match=f"interleaved mixed row={row} .*gdn_conv"):
        assert_qwen4_prefill_decode(Leak, *_batch(), chunk_ends=(4,), include_mixed=True)


def test_mixed_mode_requires_a_real_mixed_call():
    class SeparateOnly(MixedCacheFixture):
        mixed = None

    with pytest.raises(TypeError, match="session.mixed"):
        assert_qwen4_prefill_decode(SeparateOnly, *_batch(), chunk_ends=(4,), include_mixed=True)


def test_mixed_mode_requires_a_second_decodable_request():
    ids, mask = _batch()
    mask[2:4] = False
    with pytest.raises(ValueError, match="two requests"):
        assert_qwen4_prefill_decode(
            MixedCacheFixture, ids, mask, chunk_ends=(4,), include_mixed=True
        )


def _short_run(factory):
    tokens = torch.arange(12).reshape(2, 6)
    assert_qwen4_prefill_decode(factory, tokens, torch.ones_like(tokens), chunk_ends=(3,))


@pytest.mark.parametrize("field", [f.name for f in fields(HybridCache)])
def test_cache_drift_is_detected_before_next_token(field):
    class CorruptAfterDecode(MixedCacheFixture):
        def decode(self, batch):
            output = super().decode(batch)
            # Damage one byte *after* a correct output. Reading only the last state
            # could miss it if the next append overwrites this history entry.
            state = getattr(self.read_cache(1), field)
            state.view(torch.uint8).flatten()[0] ^= 1
            return output

    with pytest.raises(AssertionError, match=f"cached decode row=1 end=5 {field}: bitwise"):
        _short_run(CorruptAfterDecode)


def test_wrong_selected_order_fails_even_with_matching_output_and_cache():
    class ReorderedBlocks(MixedCacheFixture):
        def decode(self, batch):
            result = super().decode(batch)
            ids = result.selected_blocks.clone()
            ids[:, :2] = ids[:, :2].flip(-1)
            return replace(result, selected_blocks=ids)

    tokens = torch.arange(20).reshape(2, 10)
    with pytest.raises(AssertionError, match="row=1 end=9 selected_blocks token=8"):
        assert_qwen4_prefill_decode(
            ReorderedBlocks, tokens, torch.ones_like(tokens), chunk_ends=(3,)
        )


@pytest.mark.parametrize("bad_ids", [(-1, -1), (0, 2), (1, 1)])
def test_invalid_selection_cannot_pass_by_matching_itself(bad_ids):
    class BrokenSelection(MixedCacheFixture):
        def prefill(self, batch):
            result = super().prefill(batch)
            result.selected_blocks[batch.positions == 7, :2] = torch.tensor(
                bad_ids, dtype=torch.int32
            )
            return result

    with pytest.raises(AssertionError, match="singleton selected_blocks"):
        assert_qwen4_prefill_decode(BrokenSelection, *_batch(), chunk_ends=(3,))


def test_chunk_local_positions_cannot_restart_at_zero():
    class RestartPosition(MixedCacheFixture):
        def prefill(self, batch):
            if self.lengths[0]:
                batch = replace(batch, positions=batch.positions - self.lengths[0])
            return super().prefill(batch)

    with pytest.raises(AssertionError, match="chunked prefill row=0 end=6 output token=3"):
        _short_run(RestartPosition)


def test_unrelated_request_cannot_write_into_an_idle_slot():
    class Leak(MixedCacheFixture):
        def decode(self, batch):
            result = super().decode(batch)
            self.ple_tokens[1].copy_(self.ple_tokens[0])
            return result

    with pytest.raises(AssertionError, match="cached decode row=1 end=0 ple_tokens"):
        assert_qwen4_prefill_decode(Leak, *_batch(), chunk_ends=(4,))


def test_packed_request_cannot_read_the_previous_requests_history():
    class CrossRowRead(MixedCacheFixture):
        def _ple(self, row, ids, x):
            if row:
                self.ple_tokens[row].copy_(self.ple_tokens[row - 1])
            return super()._ple(row, ids, x)

    with pytest.raises(AssertionError, match="packed prefill row=1 end=6 output token=0"):
        _short_run(CrossRowRead)


@pytest.mark.parametrize("fault", ["signed zero", "non-finite", "dtype", "shape", "truncated"])
def test_bitwise_and_coverage_checks(fault):
    class Faulty(MixedCacheFixture):
        def prefill(self, batch):
            result = super().prefill(batch)
            x = result.output
            if fault == "signed zero":
                x[:, 0] = -0.0 if len(batch.rows) > 1 else 0.0
            elif fault == "non-finite":
                x[:, 0] = torch.nan  # identical NaN payloads must also fail
            elif len(batch.rows) > 1:
                if fault == "dtype":
                    x = x.double()
                if fault == "shape":
                    x = x[:, :2]
                if fault == "truncated":
                    x = x[:-1]
            return replace(result, output=x)

    with pytest.raises(AssertionError, match="packed prefill .*output"):
        _short_run(Faulty)


@pytest.mark.parametrize(
    "lengths,cuts,suffix,match",
    [
        ((0, 0), (1,), 2, "live requests"),
        ((1, 6), (), 2, "chunk_ends"),
        ((5, 6), (0,), 2, "chunk_ends"),
        ((5, 6), (2, 2), 2, "chunk_ends"),
        ((5, 6), (4,), 2, "chunk_ends"),
        ((5, 6), (1,), 0, "decode_tokens"),
    ],
)
def test_reject_incomplete_schedule_coverage(lengths, cuts, suffix, match):
    tokens = torch.arange(12).reshape(2, 6)
    mask = torch.arange(6) < torch.tensor(lengths)[:, None]
    with pytest.raises(ValueError, match=match):
        assert_qwen4_prefill_decode(
            MixedCacheFixture, tokens, mask, chunk_ends=cuts, decode_tokens=suffix
        )


def test_fresh_prefix_cannot_disagree_with_full_prefill():
    class BadPrefix(MixedCacheFixture):
        def prefill(self, batch):
            result = super().prefill(batch)
            if len(batch.rows) == 1 and len(batch.token_ids) == 3:
                result.output[0, 0] = torch.nan
            return result

    with pytest.raises(AssertionError, match="end=3 singleton replay output: non-finite"):
        _short_run(BadPrefix)


def test_reused_readback_scratch_cannot_hide_corruption():
    scratch = torch.empty(2, dtype=torch.long)

    class SharedReadback(MixedCacheFixture):
        def read_cache(self, row):
            cache = super().read_cache(row)
            scratch.copy_(cache.ple_tokens)
            if len(self.lengths) > 1:
                scratch[0] += 1
            return replace(cache, ple_tokens=scratch)

    with pytest.raises(AssertionError, match="packed prefill row=0 end=6 ple_tokens"):
        _short_run(SharedReadback)


@pytest.mark.parametrize("field", ["qsa_indexer", "qsa_kv", "qsa_scales", "ple_tokens", "ple_conv"])
def test_both_sides_missing_history_is_an_error(field):
    class Truncated(MixedCacheFixture):
        def read_cache(self, row):
            state = super().read_cache(row)
            return replace(state, **{field: getattr(state, field)[:-1]})

    with pytest.raises(AssertionError, match=field):
        _short_run(Truncated)


def test_both_sides_truncating_selection_is_an_error():
    class NarrowBudget(MixedCacheFixture):
        selection_width = 1

    with pytest.raises(AssertionError, match="512 block slots"):
        _short_run(NarrowBudget)


@pytest.mark.parametrize("name", ["positions", "token_ids", "cu_seqlens"])
def test_provider_cannot_rewrite_input(name):
    class Overwrite(MixedCacheFixture):
        def decode(self, batch):
            result = super().decode(batch)
            getattr(batch, name).zero_()
            return result

    with pytest.raises(AssertionError, match=f"modified {name}"):
        _short_run(Overwrite)


@pytest.mark.parametrize("invalid", ["negative", "vocab", "dtype", "mask_shape", "mask_value"])
def test_reject_invalid_inputs_before_running_provider(invalid):
    tokens, mask = _batch()
    if invalid == "negative":
        tokens[0, 2] = -1
    elif invalid == "vocab":
        tokens[0, 2] = 248320
    elif invalid == "dtype":
        tokens = tokens.float()
    elif invalid == "mask_shape":
        mask = mask[:, 1:]
    else:
        mask = mask.float()
        mask[0, 2] = torch.nan
    with pytest.raises(ValueError, match="token_ids|attention_mask"):
        assert_qwen4_prefill_decode(MixedCacheFixture, tokens, mask, chunk_ends=(3,))


def test_identical_replay_and_changed_neighbor_on_strided_inputs():
    # Record the same request across every batched call, including its cache after decode.
    def trace(ids, mask):
        observed = []

        class Capture(MixedCacheFixture):
            def _run(self, batch, *, prefill):
                result = super()._run(batch, prefill=prefill)
                if len(self.lengths) > 1:
                    i = batch.rows.index(0)
                    begin, end = batch.cu_seqlens[i : i + 2].tolist()
                    state = self.read_cache(0)
                    for x in (
                        result.output[begin:end],
                        result.selected_blocks[begin:end],
                        *(getattr(state, f.name) for f in fields(state)),
                    ):
                        observed.append(x.contiguous().view(torch.uint8).clone())
                return result

        assert_qwen4_prefill_decode(Capture, ids, mask, chunk_ends=(3,), decode_tokens=1)
        return observed

    tokens = torch.arange(28).reshape(2, 14)[:, ::2]
    mask = torch.ones(2, 14, dtype=torch.bool)[:, ::2]
    mask[1, 3] = False
    tokens[0, -1] = 248319
    assert not tokens.is_contiguous() and not mask.is_contiguous()
    first = trace(tokens, mask)
    repeat = trace(tokens, mask)
    tokens[1] += 97
    changed = trace(tokens, mask)
    assert first
    for a, b, c in zip(first, repeat, changed, strict=True):
        assert torch.equal(a, b)
        assert torch.equal(a, c)


@pytest.mark.parametrize("name", ["output", "selected_blocks"])
def test_singleton_readback_can_reuse_output_storage(name):
    class Reuse(MixedCacheFixture):
        def prefill(self, batch):
            result = super().prefill(batch)
            if len(self.lengths) == 1:
                self.scratch = getattr(result, name)
            return result

        def read_cache(self, row):
            if hasattr(self, "scratch"):
                self.scratch.zero_()
            return super().read_cache(row)

    _short_run(Reuse)
