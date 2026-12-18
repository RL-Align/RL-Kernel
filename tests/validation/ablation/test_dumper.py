# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU coverage for rl_engine.validation.ablation.dumper."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import rl_engine.validation.ablation.dumper as dumper_module
from rl_engine.validation.ablation.dumper import (
    CAUSAL_ALIGNMENT_CONVENTION,
    CheckpointInputDumper,
    DumpSpec,
    FixedInputDumpResult,
    FixedInputSample,
    load_samples_jsonl,
    verify_checkpoint_weights,
)
from rl_engine.validation.ablation.fixed_input import (
    FixedInputError,
    FixedInputParallelLayout,
    fixed_input_fingerprint,
    fixed_input_manifest_from_dict,
    load_fixed_input,
)
from rl_engine.validation.cross_config.artifacts import ArtifactStore


class _FakeTokenizer:
    name_or_path = "fake/tokenizer"

    def __init__(
        self,
        mapping: dict[str, list[int]],
        *,
        pad_token_id: int | None = 99,
        eos_token_id: int | None = 98,
    ) -> None:
        self._mapping = mapping
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(self._mapping[text])


def _make_checkpoint(
    root: Path,
    *,
    vocab_size: int = 128,
    weight_bytes: bytes = b"fake-weights-payload",
    create_weight: bool = True,
) -> Path:
    ckpt = root / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "vocab_size": vocab_size}),
        encoding="utf-8",
    )
    (ckpt / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|endoftext|>"}),
        encoding="utf-8",
    )
    if create_weight:
        (ckpt / "model.safetensors").write_bytes(weight_bytes)
    return ckpt


def test_dumper_has_no_cli_entrypoint() -> None:
    assert not hasattr(dumper_module, "main")
    assert "main" not in dumper_module.__all__


def test_dump_spec_validation() -> None:
    default_spec = DumpSpec()
    assert default_spec.digest_mode == "full_sha256"
    assert default_spec.vocab_divisible_by == 128
    assert default_spec.require_strict_vocab_padding is True
    assert default_spec.score_dtype == "float32"

    with pytest.raises(FixedInputError, match="max_seq_len"):
        DumpSpec(max_seq_len=1)
    with pytest.raises(FixedInputError, match="digest_mode"):
        DumpSpec(digest_mode="unknown")
    with pytest.raises(FixedInputError, match="score_dtype"):
        DumpSpec(score_dtype="float64")
    with pytest.raises(FixedInputError, match="definition"):
        DumpSpec(definition="bad_def")
    with pytest.raises(FixedInputError, match="pad_multiple"):
        DumpSpec(pad_multiple=0)


def test_fixed_input_sample_validation() -> None:
    text_sample = FixedInputSample(sample_id="s1", prompt="hi", response="there")
    assert not text_sample.is_token_mode

    tok_sample = FixedInputSample(
        sample_id="s2",
        prompt_token_ids=(1, 2),
        response_token_ids=(3, 4),
    )
    assert tok_sample.is_token_mode

    with pytest.raises(FixedInputError, match="sample_id"):
        FixedInputSample(sample_id="  ", prompt="hi", response="there")

    with pytest.raises(FixedInputError, match="mix text and token_ids"):
        FixedInputSample(
            sample_id="bad-mix",
            prompt="hi",
            response="there",
            prompt_token_ids=(1,),
            response_token_ids=(2,),
        )

    with pytest.raises(FixedInputError, match="text-mode"):
        FixedInputSample(sample_id="bad-text", prompt="hi", response="")

    with pytest.raises(FixedInputError, match="token-mode"):
        FixedInputSample(sample_id="bad-tok", prompt_token_ids=(1,), response_token_ids=())

    with pytest.raises(FixedInputError, match="integer"):
        FixedInputSample(
            sample_id="bad-bool",
            prompt_token_ids=(True,),  # type: ignore[arg-type]
            response_token_ids=(2,),
        )

    with pytest.raises(FixedInputError, match=">= 0"):
        FixedInputSample(
            sample_id="bad-neg",
            prompt_token_ids=(-1,),
            response_token_ids=(2,),
        )


def test_load_samples_jsonl_variants_and_limit(tmp_path: Path) -> None:
    jsonl = tmp_path / "samples.jsonl"
    lines = [
        json.dumps({"prompt": "p0", "response": "r0"}),
        "",
        json.dumps({"id": "custom-1", "prompt": "p1", "answer": "r1"}),
        json.dumps({"sample_id": "custom-2", "prompt": "p2", "completion": "r2"}),
        json.dumps({"prompt_token_ids": [10, 11], "response_token_ids": [12]}),
    ]
    jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    all_samples = load_samples_jsonl(jsonl)
    assert [s.sample_id for s in all_samples] == [
        "sample-0000",
        "custom-1",
        "custom-2",
        "sample-0003",
    ]
    assert all_samples[1].response == "r1"
    assert all_samples[2].response == "r2"
    assert all_samples[3].is_token_mode
    assert all_samples[3].prompt_token_ids == (10, 11)
    assert all_samples[3].response_token_ids == (12,)

    limited = load_samples_jsonl(jsonl, limit=2)
    assert len(limited) == 2
    assert limited[1].sample_id == "custom-1"


def test_causal_next_token_shift_and_padding_math(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path, vocab_size=128)
    dumper = CheckpointInputDumper()
    tokenizer = _FakeTokenizer(
        {
            "p0": [10, 11, 12],
            "r0": [20, 21],
            "p1": [30, 31],
            "r1": [40],
        },
        pad_token_id=None,
        eos_token_id=98,
    )
    samples = [
        FixedInputSample(sample_id="s0", prompt="p0", response="r0"),
        FixedInputSample(sample_id="s1", prompt="p1", response="r1"),
    ]
    manifest, batch = dumper.build(
        experiment_id="causal-math",
        checkpoint_dir=ckpt,
        samples=samples,
        tokenizer=tokenizer,
    )

    assert manifest.notes["alignment_convention"] == CAUSAL_ALIGNMENT_CONVENTION
    assert manifest.notes["sample_ids"] == ("s0", "s1")
    # s0: full=[10,11,12,20,21] -> in=[10,11,12,20], target=[11,12,20,21], active=[F,F,T,T]
    # s1: full=[30,31,40] -> in=[30,31], target=[31,40], active=[F,T] + eos=98 padding
    assert torch.equal(
        batch.input_ids,
        torch.tensor([[10, 11, 12, 20], [30, 31, 98, 98]], dtype=torch.long),
    )
    assert torch.equal(
        batch.selected_token_ids,
        torch.tensor([[11, 12, 20, 21], [31, 40, 0, 0]], dtype=torch.long),
    )
    assert torch.equal(
        batch.active_mask,
        torch.tensor([[False, False, True, True], [False, True, False, False]], dtype=torch.bool),
    )
    assert torch.equal(
        batch.attention_mask,
        torch.tensor([[True, True, True, True], [True, True, False, False]], dtype=torch.bool),
    )
    assert torch.equal(
        batch.position_ids,
        torch.tensor([[0, 1, 2, 3], [0, 1, 0, 0]], dtype=torch.long),
    )


def test_pad_multiple_pads_sequence_length(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path, vocab_size=128)
    dumper = CheckpointInputDumper(DumpSpec(pad_multiple=8))
    sample = FixedInputSample(
        sample_id="pad8",
        prompt_token_ids=(1, 2, 3),
        response_token_ids=(4, 5),
    )
    _, batch = dumper.build(
        experiment_id="pad-multiple-8",
        checkpoint_dir=ckpt,
        samples=[sample],
    )
    assert batch.input_ids.shape == (1, 8)
    assert torch.equal(
        batch.attention_mask,
        torch.tensor([[True, True, True, True, False, False, False, False]], dtype=torch.bool),
    )


def test_truncation_preserves_prompt_and_requires_one_response_token(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path, vocab_size=128)

    sample = FixedInputSample(
        sample_id="trunc",
        prompt_token_ids=(1, 2, 3, 4),
        response_token_ids=(5, 6, 7),
    )
    dumper_ok = CheckpointInputDumper(DumpSpec(max_seq_len=6))
    _, batch = dumper_ok.build(
        experiment_id="trunc-ok",
        checkpoint_dir=ckpt,
        samples=[sample],
    )
    assert torch.equal(batch.input_ids, torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long))
    assert torch.equal(batch.selected_token_ids, torch.tensor([[2, 3, 4, 5, 6]], dtype=torch.long))
    assert torch.equal(
        batch.active_mask,
        torch.tensor([[False, False, False, True, True]], dtype=torch.bool),
    )

    dumper_fail = CheckpointInputDumper(DumpSpec(max_seq_len=4))
    with pytest.raises(FixedInputError, match=">= 1 response token"):
        dumper_fail.build(
            experiment_id="trunc-fail",
            checkpoint_dir=ckpt,
            samples=[sample],
        )


def test_checkpoint_digest_and_verify_weights_detects_midfile_tamper(tmp_path: Path) -> None:
    large_payload = bytearray(b"A" * (200 * 1024))
    ckpt = _make_checkpoint(tmp_path, weight_bytes=bytes(large_payload))
    dumper = CheckpointInputDumper()

    samples = [FixedInputSample(sample_id="s0", prompt_token_ids=(1, 2), response_token_ids=(3,))]
    result = dumper.dump(
        root=tmp_path / "store",
        experiment_id="full-sha-check",
        checkpoint_dir=ckpt,
        samples=samples,
    )
    assert isinstance(result, FixedInputDumpResult)
    assert result.manifest.model.checkpoint_digest.startswith("full_sha256:sha256:")
    verification = result.manifest.extra["checkpoint_verification"]
    assert verification["digest_mode"] == "full_sha256"
    weight_entries = [f for f in verification["files"] if f["relpath"] == "model.safetensors"]
    assert len(weight_entries) == 1
    assert len(weight_entries[0]["sha256"]) == 64

    verified = verify_checkpoint_weights(result.manifest)
    assert verified["verified"] is True

    # Mutate 1 byte in the middle (outside 64KiB edges): full_sha256 catches it.
    mid_payload = bytearray(large_payload)
    mid_payload[100 * 1024] ^= 0x01
    (ckpt / "model.safetensors").write_bytes(bytes(mid_payload))

    with pytest.raises(FixedInputError, match="sha256 mismatch"):
        verify_checkpoint_weights(result.manifest)

    # fast_manifest ignores mid-file edits by design when explicitly requested.
    fast_dumper = CheckpointInputDumper(DumpSpec(digest_mode="fast_manifest"))
    fast_manifest, _ = fast_dumper.build(
        experiment_id="fast-check",
        checkpoint_dir=ckpt,
        samples=samples,
    )
    assert fast_manifest.model.checkpoint_digest.startswith("fast_manifest:sha256:")
    assert verify_checkpoint_weights(fast_manifest)["verified"] is True

    # Missing or extra weight files fail verify_checkpoint_weights.
    (ckpt / "extra.safetensors").write_bytes(b"unexpected")
    with pytest.raises(FixedInputError, match="drifted"):
        verify_checkpoint_weights(result.manifest)
    (ckpt / "extra.safetensors").unlink()
    (ckpt / "model.safetensors").unlink()
    with pytest.raises(FixedInputError, match="missing"):
        verify_checkpoint_weights(result.manifest)

    no_weight_ckpt = _make_checkpoint(tmp_path / "noweight", create_weight=False)
    with pytest.raises(FixedInputError, match="no weight files"):
        dumper.compute_checkpoint_digest(no_weight_ckpt)
    assert dumper.compute_checkpoint_digest(no_weight_ckpt, allow_missing_weights=True).startswith(
        "full_sha256:sha256:"
    )


def _symlinked_checkpoint(tmp_path: Path) -> Path:
    """HF Hub style layout: a snapshot dir of symlinked weights over blobs."""

    blobs = tmp_path / "hub" / "blobs"
    blobs.mkdir(parents=True)
    weight_payload = b"symlinked-weights-payload"
    (blobs / "weights-blob").write_bytes(weight_payload)
    ckpt = tmp_path / "hub" / "snapshots" / "abc123"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "vocab_size": 128}),
        encoding="utf-8",
    )
    (ckpt / "model.safetensors").symlink_to("../../blobs/weights-blob")
    return ckpt


def test_verify_weights_accepts_hf_hub_symlinked_checkpoint(tmp_path: Path) -> None:
    ckpt = _symlinked_checkpoint(tmp_path)
    dumper = CheckpointInputDumper()
    samples = [FixedInputSample(sample_id="s0", prompt_token_ids=(1, 2), response_token_ids=(3,))]

    manifest, _ = dumper.build(
        experiment_id="symlinked-ckpt",
        checkpoint_dir=ckpt,
        samples=samples,
    )
    assert manifest.model.checkpoint_path == str(ckpt.resolve())
    verification = manifest.extra["checkpoint_verification"]
    weight_entries = [f for f in verification["files"] if f["relpath"] == "model.safetensors"]
    assert len(weight_entries) == 1
    assert weight_entries[0]["size"] == len(b"symlinked-weights-payload")
    assert len(weight_entries[0]["sha256"]) == 64

    # The weight symlink resolves outside the snapshot dir into blobs/, yet the
    # relpath itself stays inside the checkpoint, so verification must accept it.
    assert verify_checkpoint_weights(manifest)["verified"] is True

    # Tampering with the underlying blob (same length) is still detected.
    (tmp_path / "hub" / "blobs" / "weights-blob").write_bytes(b"tymlinked-weights-payload")
    with pytest.raises(FixedInputError, match="sha256 mismatch"):
        verify_checkpoint_weights(manifest)


def test_verify_weights_rejects_relpath_traversal(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path, vocab_size=128)
    dumper = CheckpointInputDumper()
    samples = [FixedInputSample(sample_id="s0", prompt_token_ids=(1, 2), response_token_ids=(3,))]
    manifest, _ = dumper.build(
        experiment_id="traversal-guard",
        checkpoint_dir=ckpt,
        samples=samples,
    )
    base = manifest.to_dict()

    for bad_relpath in (
        "../escaped.safetensors",
        "..\\..\\escaped.safetensors",
        "/abs/escaped.safetensors",
    ):
        payload = json.loads(json.dumps(base))
        payload["extra"]["checkpoint_verification"]["files"][0]["relpath"] = bad_relpath
        tampered = fixed_input_manifest_from_dict(payload)
        with pytest.raises(FixedInputError, match="escapes the checkpoint directory"):
            verify_checkpoint_weights(tampered)


def test_relative_checkpoint_dir_resolves_to_absolute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _make_checkpoint(tmp_path, vocab_size=128)
    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    monkeypatch.chdir(tmp_path)

    dumper = CheckpointInputDumper()
    samples = [FixedInputSample(sample_id="s0", prompt_token_ids=(1, 2), response_token_ids=(3,))]
    manifest, _ = dumper.build(
        experiment_id="rel-path",
        checkpoint_dir=Path("ckpt"),
        samples=samples,
    )

    assert Path(manifest.model.checkpoint_path).is_absolute()
    assert manifest.model.checkpoint_path == str(ckpt.resolve())
    assert manifest.extra["checkpoint_verification"]["resolved_checkpoint_path"] == str(
        ckpt.resolve()
    )

    monkeypatch.chdir(other_dir)
    assert verify_checkpoint_weights(manifest)["verified"] is True


def test_qwen3_vocab_contract_alignment(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path, vocab_size=151936)
    samples = [FixedInputSample(sample_id="s0", prompt_token_ids=(1, 2), response_token_ids=(3,))]

    dumper = CheckpointInputDumper()
    for tp in (1, 2, 4):
        manifest, _ = dumper.build(
            experiment_id=f"qwen3-tp{tp}",
            checkpoint_dir=ckpt,
            samples=samples,
            parallel=FixedInputParallelLayout(tp=tp, cp=1),
        )
        assert manifest.model.real_vocab_size == 151936
        assert manifest.model.padded_vocab_size == 152064
        assert manifest.model.vocab_contract is not None
        assert manifest.model.vocab_contract.is_strict_rollout_compatible(tp)

    with pytest.raises(FixedInputError, match="padded_vocab_size"):
        CheckpointInputDumper(DumpSpec(padded_vocab_size=151900)).build(
            experiment_id="bad-small",
            checkpoint_dir=ckpt,
            samples=samples,
        )

    with pytest.raises(FixedInputError, match="strict rollout compatible"):
        CheckpointInputDumper(DumpSpec(padded_vocab_size=151936)).build(
            experiment_id="bad-not-strict",
            checkpoint_dir=ckpt,
            samples=samples,
        )

    with pytest.raises(FixedInputError, match="divisible by tp_size"):
        CheckpointInputDumper(DumpSpec(padded_vocab_size=152002)).build(
            experiment_id="bad-tp-div",
            checkpoint_dir=ckpt,
            samples=samples,
            parallel=FixedInputParallelLayout(tp=4, cp=1),
        )


def test_dump_load_redump_and_tamper_rejection(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path, vocab_size=151936)
    store_root = tmp_path / "artifacts"
    store = ArtifactStore(store_root)
    dumper = CheckpointInputDumper()
    samples = [
        FixedInputSample(sample_id="a", prompt_token_ids=(10, 20), response_token_ids=(30, 40)),
        FixedInputSample(sample_id="b", prompt_token_ids=(50,), response_token_ids=(60,)),
    ]

    first = dumper.dump(
        root=store_root,
        experiment_id="round-trip",
        checkpoint_dir=ckpt,
        samples=samples,
        parallel=FixedInputParallelLayout(tp=4, cp=1),
    )
    second = dumper.dump(
        root=store_root,
        experiment_id="round-trip",
        checkpoint_dir=ckpt,
        samples=samples,
        parallel=FixedInputParallelLayout(tp=4, cp=1),
    )
    assert first.attempt_id == "attempt-0001"
    assert second.attempt_id == "attempt-0002"

    rec = load_fixed_input(store, "round-trip")
    assert rec.attempt_dir == second.attempt_dir
    assert rec.manifest.model.real_vocab_size == 151936
    assert rec.manifest.model.padded_vocab_size == 152064
    fp = fixed_input_fingerprint(rec.manifest)
    assert fp == second.fixed_input_fingerprint
    assert len(fp) == 64

    batch_file = second.attempt_dir / "batch.pt"
    raw = bytearray(batch_file.read_bytes())
    raw[0] ^= 0xFF
    batch_file.write_bytes(bytes(raw))
    # Tampering attempt-0002 causes load_fixed_input to reject it and fall back to attempt-0001.
    fallback = load_fixed_input(store, "round-trip")
    assert fallback.attempt_dir == first.attempt_dir

    tamper_root = tmp_path / "tamper-only"
    tamper_store = ArtifactStore(tamper_root)
    only = dumper.dump(
        root=tamper_root,
        experiment_id="tamper-check",
        checkpoint_dir=ckpt,
        samples=samples,
        parallel=FixedInputParallelLayout(tp=4, cp=1),
    )
    only_batch = only.attempt_dir / "batch.pt"
    only_raw = bytearray(only_batch.read_bytes())
    only_raw[0] ^= 0xFF
    only_batch.write_bytes(bytes(only_raw))
    with pytest.raises(FixedInputError, match="failed validation"):
        load_fixed_input(tamper_store, "tamper-check")
