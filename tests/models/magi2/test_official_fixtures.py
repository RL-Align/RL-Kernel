# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for MAGI-2 Preview row 03 official fixtures logic."""

from __future__ import annotations

import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from rl_engine.models.magi2.official_fixtures import (
    CALIBRATION_SEEDS,
    CFG_BRANCHES,
    CONSTANT_OUTPUT_GRADIENT_TENSORS,
    EXPECTED_WEIGHT_SLICE_KEYS,
    HELD_OUT_SEED,
    PRECISIONS,
    REQUIRED_FORWARD_TENSORS,
    REQUIRED_GRADIENT_TENSORS,
    STRUCTURAL_FORWARD_TENSORS,
    FixtureRequest,
    FixtureSample,
    FixtureValidationError,
    OfficialFixtureManifest,
    RouteAgreementRecord,
    TensorLimit,
    TensorRef,
    build_reduced_arch_config,
    build_reduced_engine_config,
    build_weight_slice_records,
    compute_drift,
    compute_limit_stats_from_samples,
    compute_limits_from_samples,
    compute_tensor_limit,
    expected_parameter_gradient_names,
    role_for_seed,
    sample_id,
    select_preview_weight_keys,
    write_weight_slices,
)


def _make_pairs(
    scale: float = 1.0, *, count: int = 6
) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    pairs = []
    for i in range(count):
        ref = torch.full((4,), float(i + 1) * scale, dtype=torch.float32)
        got = ref + torch.tensor([0.01, -0.02, 0.03, -0.01], dtype=torch.float32)
        pairs.append((f"input_{i}", got, ref))
    return pairs


def _write_artifact(root: Path, rel: str, tensors: dict[str, torch.Tensor]) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tensors": tensors}, path)


def _ref(root: Path, rel: str, name: str, tensor: torch.Tensor) -> TensorRef:
    _write_artifact(root, rel, {name: tensor})
    return TensorRef.from_tensor(name=name, artifact=rel, subtensor=name, tensor=tensor)


def _make_manifest_fixture(tmp_path: Path):
    root = tmp_path
    requests = []
    for seed in (*CALIBRATION_SEEDS, HELD_OUT_SEED):
        rel = f"requests/seed{seed}.pt"
        tensors = {
            "positive_text": torch.ones(2, 5120, dtype=torch.bfloat16),
            "negative_text": torch.zeros(2, 5120, dtype=torch.bfloat16),
            "video_noise": torch.randn(1, 48, 2, 4, 4),
            "audio_noise": torch.randn(1, 5, 64),
            "token_sequence": torch.randn(4, 128, dtype=torch.bfloat16),
            "coords_mapping": torch.zeros(4, 8, dtype=torch.float32),
            "modality_mapping": torch.tensor([0, 1, 2, 2], dtype=torch.int32),
            "time_token_sequence": torch.zeros(4, 0, dtype=torch.float32),
            "cu_seqlens": torch.tensor([0, 2, 4], dtype=torch.int32),
        }
        _write_artifact(root, rel, tensors)
        requests.append(
            FixtureRequest(
                seed=seed,
                role=role_for_seed(seed),
                prompt=f"prompt {seed}",
                negative_prompt="negative",
                timestep=999.0,
                sealed_tensors={
                    name: TensorRef.from_tensor(
                        name=name, artifact=rel, subtensor=name, tensor=tensor
                    )
                    for name, tensor in tensors.items()
                },
            )
        )

    samples: list[FixtureSample] = []
    gradient_samples: list[FixtureSample] = []
    for seed in (*CALIBRATION_SEEDS, HELD_OUT_SEED):
        role = role_for_seed(seed)
        for branch in CFG_BRANCHES:
            for precision in PRECISIONS:
                rel = f"captures/seed{seed}/{branch}/{precision}.pt"
                tensors: dict[str, torch.Tensor] = {}
                for name in REQUIRED_FORWARD_TENSORS:
                    base = torch.full((3, 4), 2.0, dtype=torch.float32)
                    if precision == "released_bf16":
                        base = base.to(torch.bfloat16)
                    else:
                        base = base + 0.001
                    tensors[name] = base
                _write_artifact(root, rel, tensors)
                samples.append(
                    FixtureSample(
                        sample_id=sample_id(seed, branch, precision),
                        seed=seed,
                        role=role,
                        branch=branch,
                        precision=precision,
                        capture_index=(
                            f"captures/seed{seed}/{branch}/{precision}/capture_index.json"
                        ),
                        tensors={
                            name: TensorRef.from_tensor(
                                name=name, artifact=rel, subtensor=name, tensor=tensor
                            )
                            for name, tensor in tensors.items()
                        },
                    )
                )

                grad_rel = f"grads/seed{seed}/{branch}/{precision}.pt"
                grad_tensors: dict[str, torch.Tensor] = {}
                for name in REQUIRED_GRADIENT_TENSORS:
                    base = torch.full((2, 2), 1.5, dtype=torch.float32)
                    if precision == "released_bf16":
                        base = base.to(torch.bfloat16)
                    else:
                        base = base + 0.0005
                    grad_tensors[name] = base
                for gname in sorted(expected_parameter_gradient_names(EXPECTED_WEIGHT_SLICE_KEYS)):
                    base = torch.full((2, 2), 0.5, dtype=torch.float32)
                    if precision == "released_bf16":
                        base = base.to(torch.bfloat16)
                    else:
                        base = base + 0.0001
                    grad_tensors[gname] = base
                _write_artifact(root, grad_rel, grad_tensors)
                gradient_samples.append(
                    FixtureSample(
                        sample_id=sample_id(seed, branch, precision) + ":grad",
                        seed=seed,
                        role=role,
                        branch=branch,
                        precision=precision,
                        capture_index=f"grads/seed{seed}/{branch}/{precision}/capture_index.json",
                        tensors={
                            name: TensorRef.from_tensor(
                                name=name, artifact=grad_rel, subtensor=name, tensor=tensor
                            )
                            for name, tensor in grad_tensors.items()
                        },
                    )
                )

    limits = {
        name: limit
        for name, limit in compute_limits_from_samples(samples, artifact_root=root).items()
        if name not in STRUCTURAL_FORWARD_TENSORS
    }
    grad_limits = {
        name: limit
        for name, limit in compute_limits_from_samples(gradient_samples, artifact_root=root).items()
        if name not in CONSTANT_OUTPUT_GRADIENT_TENSORS
    }

    weights = {key: torch.zeros(2, dtype=torch.float32) for key in EXPECTED_WEIGHT_SLICE_KEYS}
    weights["block.layers.2.mlp.moe_mlp.router.expert_bias"] = torch.ones(2)
    weights["block.layers.2.mlp.moe_mlp.router.expert_bias_ema"] = torch.ones(2)
    stored = {
        "block.layers.2.mlp.moe_mlp.router.expert_bias": torch.zeros(2),
    }
    rel_slice = write_weight_slices(weights, output_dir=root)
    records = build_weight_slice_records(
        weights,
        shards={key: "preview/model-00018-of-00056.safetensors" for key in weights},
        stored_tensors=stored,
    )
    records = {key: replace(record, artifact=rel_slice) for key, record in records.items()}
    drift = {}
    published_seeds = {sorted(CALIBRATION_SEEDS)[0], HELD_OUT_SEED}
    for precision in PRECISIONS:
        drift_records = {}
        for sample in samples:
            if sample.seed not in published_seeds or sample.precision != precision:
                continue
            for name in sample.tensors:
                key = f"seed{sample.seed}/{sample.branch}/{name}"
                drift_records[key] = compute_drift({key: torch.zeros(1)}, {key: torch.zeros(1)})[
                    key
                ]
        for sample in gradient_samples:
            if sample.seed not in published_seeds or sample.precision != precision:
                continue
            for name in sample.tensors:
                if name in CONSTANT_OUTPUT_GRADIENT_TENSORS:
                    continue
                key = f"grad/seed{sample.seed}/{sample.branch}/{name}"
                drift_records[key] = compute_drift({key: torch.zeros(1)}, {key: torch.zeros(1)})[
                    key
                ]
        drift[precision] = drift_records
    route_agreement = {
        f"seed{seed}/{branch}": RouteAgreementRecord(
            input_id=f"seed{seed}/{branch}",
            exact_match_count=3,
            total_count=4,
            agreement_fraction=0.75,
        )
        for seed in CALIBRATION_SEEDS
        for branch in CFG_BRANCHES
    }

    architecture = build_reduced_arch_config(
        {
            "num_layers": 40,
            "mm_layers": [0, 1, 38, 39],
            "moe_config": {"moe_layers": list(range(2, 38))},
        }
    )
    manifest = OfficialFixtureManifest.create(
        architecture=architecture,
        runtime={
            "device": "CPU",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cp_size": 1,
            "ep_size": 1,
            "topology": "CP1/EP1",
            "env": {},
            "kernels": {"fp32_reference_attention": "CPU test"},
            "versions": {"torch": torch.__version__},
            "tf32": {"cuda_matmul_allow_tf32": False},
        },
        requests=requests,
        samples=samples,
        gradient_samples=gradient_samples,
        limits=limits,
        gradient_limits=grad_limits,
        weight_slices=records,
        drift=drift,
        route_agreement=route_agreement,
    )
    return root, manifest, samples, gradient_samples, records


def test_reduced_config_and_key_selection():
    arch = build_reduced_arch_config(
        {
            "num_layers": 40,
            "mm_layers": [0, 1, 38, 39],
            "hidden_size": 3072,
            "moe_config": {"moe_layers": [2, 3, 38]},
        }
    )
    assert arch["num_layers"] == 3
    assert arch["mm_layers"] == [0, 1]
    assert arch["moe_config"]["moe_layers"] == [2]
    assert arch["hidden_size"] == 3072

    engine = build_reduced_engine_config({"cp_size": 8, "ep_size": 8, "seed": 42})
    assert engine == {"cp_size": 1, "ep_size": 1, "dp_size": 1, "cp_strategy": "none", "seed": 42}

    keys = select_preview_weight_keys(
        [
            "pre_adapter.text_embedder.weight",
            "post_adapter.final_norm_video.weight",
            "block.layers.0.mlp.down_proj.weight",
            "block.layers.2.mlp.moe_mlp.W_gate",
            "block.layers.3.mlp.moe_mlp.W_gate",
            "block.layers.38.mlp.down_proj.weight",
        ]
    )
    assert keys == (
        "block.layers.0.mlp.down_proj.weight",
        "block.layers.2.mlp.moe_mlp.W_gate",
        "post_adapter.final_norm_video.weight",
        "pre_adapter.text_embedder.weight",
    )


def test_limit_computation_six_inputs_per_tensor():
    pairs = _make_pairs()
    limit = compute_tensor_limit("layers.0.output", pairs)
    assert limit.valid is True
    assert limit.reason is None
    assert len(limit.calibration_inputs) == 6
    # rel_L2 is 2 * max(||diff|| / ||ref||); the smallest ref has the largest ratio.
    expected_rel_l2 = 2.0 * (0.0015**0.5) / 2.0
    assert limit.rel_l2_limit == pytest.approx(expected_rel_l2)
    assert limit.max_abs_over_ref_rms_limit == pytest.approx(2.0 * 0.03)

    with pytest.raises(FixtureValidationError):
        compute_tensor_limit("layers.0.output", pairs[:5])


def test_limit_zero_reference_and_nonfinite_rejected():
    pairs = [(f"i{i}", torch.zeros(3, dtype=torch.bfloat16), torch.zeros(3)) for i in range(6)]
    limit = compute_tensor_limit("zero", pairs)
    assert limit.rel_l2_limit == 0.0
    assert limit.valid is True

    bad_pairs = list(pairs)
    bad_pairs[0] = ("i0", torch.ones(1, dtype=torch.bfloat16), torch.zeros(1))
    with pytest.raises(FixtureValidationError):
        compute_tensor_limit("zero", bad_pairs)

    nan_pairs = [(f"n{i}", torch.full((2,), float("nan")), torch.ones(2)) for i in range(6)]
    with pytest.raises(FixtureValidationError):
        compute_tensor_limit("nan", nan_pairs)


def test_invalid_limit_due_to_rel_l2_ge_one_requires_reason():
    pairs = [(f"i{i}", torch.zeros(4, dtype=torch.bfloat16), torch.ones(4)) for i in range(6)]
    limit = compute_tensor_limit("all_zero", pairs)
    assert limit.rel_l2_limit == 2.0
    assert limit.valid is False
    assert limit.reason is not None
    with pytest.raises(FixtureValidationError):
        TensorLimit(
            tensor_key="x",
            calibration_inputs=tuple(f"i{i}" for i in range(6)),
            rel_l2_limit=2.0,
            max_abs_over_ref_rms_limit=2.0,
            valid=True,
        )


def test_drift_record_equal_and_different():
    equal = compute_drift({"a": torch.ones(2)}, {"a": torch.ones(2)})
    assert equal["a"].bitwise_equal is True
    assert equal["a"].max_abs_diff == 0.0

    diff = compute_drift({"a": torch.ones(2)}, {"a": torch.zeros(2)})
    assert diff["a"].bitwise_equal is False
    assert diff["a"].max_abs_diff == 1.0
    assert diff["a"].rel_l2 == 1.0

    with pytest.raises(FixtureValidationError):
        compute_drift({"a": torch.ones(2)}, {"b": torch.ones(2)})


def test_weight_slice_ema_provenance_and_digest_verification(tmp_path: Path):
    weights = {key: torch.zeros(2) for key in EXPECTED_WEIGHT_SLICE_KEYS}
    bias_key = "block.layers.2.mlp.moe_mlp.router.expert_bias"
    ema_key = "block.layers.2.mlp.moe_mlp.router.expert_bias_ema"
    weights[bias_key] = torch.ones(2)
    weights[ema_key] = torch.ones(2)
    stored = {bias_key: torch.zeros(2)}
    records = build_weight_slice_records(
        weights,
        shards={key: "model-00018-of-00056.safetensors" for key in weights},
        stored_tensors=stored,
    )
    bias_record = records[bias_key]
    assert bias_record.transform == "copy_expert_bias_ema"
    assert bias_record.source_key == ema_key
    assert bias_record.stored_sha256 is not None
    assert bias_record.stored_sha256 != bias_record.effective_sha256

    rel = write_weight_slices(weights, output_dir=tmp_path)
    artifact_records = {key: replace(record, artifact=rel) for key, record in records.items()}

    # Tamper the exported tensor and confirm verification rejects it.
    payload = torch.load(tmp_path / rel, map_location="cpu", weights_only=False)
    payload["tensors"][bias_key] = torch.full((2,), 3.0)
    torch.save(payload, tmp_path / rel)
    with pytest.raises(FixtureValidationError):
        artifact_records[bias_key].to_tensor_record(tmp_path)


def test_manifest_rejects_missing_drift_record(tmp_path: Path):
    root, manifest, _samples, _gradient_samples, _records = _make_manifest_fixture(tmp_path)
    precision = PRECISIONS[0]
    for prefix in ("seed", "grad/"):
        key = next(name for name in manifest.drift[precision] if name.startswith(prefix))
        records = {
            name: record for name, record in manifest.drift[precision].items() if name != key
        }
        bad = replace(
            manifest,
            drift={**manifest.drift, precision: records},
        )
        bad = replace(bad, manifest_digest=bad.compute_digest())
        with pytest.raises(FixtureValidationError):
            bad.validate(artifact_root=root, verify_artifacts=False)


def test_manifest_roundtrip_validation_and_rejection(tmp_path: Path):
    root, manifest, samples, gradient_samples, records = _make_manifest_fixture(tmp_path)
    manifest.validate(artifact_root=root, verify_artifacts=True)

    cal_stats = compute_limit_stats_from_samples(
        [s for s in samples if s.seed == 17 and s.role == "calibration"],
        artifact_root=root,
    )
    assert "layers.0.input" in cal_stats
    assert len(cal_stats["layers.0.input"][0]) == 2

    roundtrip = OfficialFixtureManifest.from_json(manifest.to_json())
    assert roundtrip.manifest_digest == manifest.manifest_digest
    roundtrip.validate(artifact_root=root, verify_artifacts=True)

    # Missing a required layer tensor is rejected.
    bad_sample = replace(
        samples[0],
        tensors={k: v for k, v in samples[0].tensors.items() if k != "layers.1.output"},
    )
    bad_manifest = replace(
        manifest,
        samples=(bad_sample, *samples[1:]),
    )
    bad_manifest = replace(bad_manifest, manifest_digest=bad_manifest.compute_digest())
    with pytest.raises(FixtureValidationError):
        bad_manifest.validate(artifact_root=root, verify_artifacts=False)

    # Tampering with an artifact digest is rejected.
    target = samples[0].tensors["layers.0.input"]
    path = root / target.artifact
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["tensors"][target.subtensor] = payload["tensors"][target.subtensor] + 1
    torch.save(payload, path)
    with pytest.raises(FixtureValidationError):
        manifest.verify_artifacts(root)


def test_tensor_ref_slice_and_gather_verification(tmp_path: Path):
    tensor = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    artifact = tmp_path / "raw.pt"
    torch.save({"tensors": {"x": tensor}}, artifact)

    slice_ref = TensorRef.from_tensor(
        name="sliced",
        artifact="raw.pt",
        subtensor="x",
        tensor=tensor[1:3],
        slice_axis=0,
        slice_start=1,
        slice_end=3,
    )
    slice_ref.verify(tmp_path)

    indices = torch.tensor([3, 1], dtype=torch.int64)
    torch.save({"tensors": {"indices": indices}}, tmp_path / "indices.pt")
    gathered = tensor.index_select(0, indices)
    gather_ref = TensorRef.from_tensor(
        name="gathered",
        artifact="raw.pt",
        subtensor="x",
        tensor=gathered,
        gather_axis=0,
        gather_indices_artifact="indices.pt",
    )
    gather_ref.verify(tmp_path)

    # Tampering with the raw tensor is rejected by both refs.
    bad = torch.load(artifact, map_location="cpu", weights_only=False)
    bad["tensors"]["x"] = bad["tensors"]["x"] + 1
    torch.save(bad, artifact)
    with pytest.raises(FixtureValidationError):
        slice_ref.verify(tmp_path)
    with pytest.raises(FixtureValidationError):
        gather_ref.verify(tmp_path)


def test_fp32_sink_attention_matches_reference(monkeypatch):
    import rl_engine.models.magi2.official_fixtures_runner as runner

    pkg = types.ModuleType("inference")
    pkg.__path__ = []
    infra = types.ModuleType("inference.infra")
    infra.__path__ = []
    dist = types.ModuleType("inference.infra.distributed")
    dist.__path__ = []
    psm_mod = types.ModuleType("inference.infra.distributed.psm")

    class _PSM:
        @staticmethod
        def get_world_size(dim=""):
            return 1

    psm_mod.psm = _PSM()
    for name, mod in (
        ("inference", pkg),
        ("inference.infra", infra),
        ("inference.infra.distributed", dist),
        ("inference.infra.distributed.psm", psm_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    torch.manual_seed(0)
    # Exercise chunk boundaries in both forward (256) and backward (128).
    T, H, D = 300, 2, 8
    q = torch.randn(1, T, H, D, requires_grad=True)
    k = torch.randn(1, T, H, D, requires_grad=True)
    v = torch.randn(1, T, H, D, requires_grad=True)
    sink = torch.randn(1, H, requires_grad=True)
    varlen = types.SimpleNamespace(cu_seqlens_q=torch.tensor([0, 120, 300], dtype=torch.int32))
    out = runner._torch_attention_with_sink(q, k, v, varlen, torch.tensor([300]), -1.0, sink)
    qs, ks, vs = q.squeeze(0), k.squeeze(0), v.squeeze(0)
    ref = torch.empty_like(out)
    for s, e in ((0, 120), (120, 300)):
        for h in range(H):
            scores = qs[s:e, h] @ ks[s:e, h].T / (D**0.5)
            logits = torch.cat([scores, sink[0, h].expand(e - s, 1)], dim=1)
            probs = torch.softmax(logits, dim=-1)
            values = torch.cat([vs[s:e, h], torch.zeros(1, D)], dim=0)
            ref[s:e, h] = probs @ values
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    grad_out = torch.randn_like(out)
    got = torch.autograd.grad(out, (q, k, v, sink), grad_out)
    expected = torch.autograd.grad(ref, (q, k, v, sink), grad_out)
    for g, e in zip(got, expected):
        assert torch.allclose(g, e, atol=1e-4, rtol=1e-4)


def test_build_forward_sample_refs_verify_and_extract(tmp_path: Path, monkeypatch):
    import enum

    import rl_engine.models.magi2.official_fixtures_runner as runner

    class _Modality(enum.IntEnum):
        VIDEO = 0
        AUDIO = 1
        TEXT = 2
        TIME = 3

    class _Dispatcher:
        def __init__(self, modality_mapping, num_modalities):
            self.permute_mapping = torch.argsort(modality_mapping, stable=True)
            self.inv_permute_mapping = torch.argsort(self.permute_mapping)

        def _permute(self, x):
            return x.index_select(0, self.permute_mapping)

        def _inv_permute(self, x):
            return x.index_select(0, self.inv_permute_mapping)

    pkg = types.ModuleType("inference")
    pkg.__path__ = []
    model_pkg = types.ModuleType("inference.model")
    model_pkg.__path__ = []
    preview_mod = types.ModuleType("inference.model.magi2_preview")
    preview_mod.Modality = _Modality
    preview_mod.ModalityDispatcher = _Dispatcher
    for name, mod in (
        ("inference", pkg),
        ("inference.model", model_pkg),
        ("inference.model.magi2_preview", preview_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    T = 6
    modality_mapping = torch.tensor([0, 2, 0, 1, 2, 1], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)
    raw_rank_dir = tmp_path / "raw/released_bf16/run1/seed17/rank_0000"
    taps: dict[str, dict[str, torch.Tensor]] = {}
    for canonical, (tap, subkey, order) in runner._TAP_MAP.items():
        if order == "perm_axis1":
            tensor = torch.arange(2 * T * 2, dtype=torch.float32).reshape(2, T, 2)
        else:
            tensor = torch.arange(T * 4, dtype=torch.float32).reshape(T, 4)
        taps.setdefault(tap, {})[subkey] = tensor
    for tap, tensors in taps.items():
        path = raw_rank_dir / "taps" / runner._safe_tap_name(tap) / "call_0000.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"tensors": tensors}, path)

    inputs = {
        "modality_mapping": modality_mapping,
        "cu_seqlens": cu_seqlens,
    }
    runner._compact_raw_rank(raw_rank_dir)
    samples = runner._build_forward_sample(tmp_path, "released_bf16", 17, raw_rank_dir, inputs)
    assert [s.branch for s in samples] == ["positive", "negative"]
    for sample in samples:
        assert set(sample.tensors) == set(REQUIRED_FORWARD_TENSORS)
        for name, ref in sample.tensors.items():
            ref.verify(tmp_path)
            extracted = ref.extract(tmp_path)
            tap, subkey, order = runner._TAP_MAP[name]
            raw = taps[tap][subkey]
            if order == "orig":
                start = 0 if sample.branch == "positive" else 3
                expected = raw[start : start + 3]
            else:
                start, end, positions = runner._branch_positions(
                    modality_mapping, cu_seqlens, 0 if sample.branch == "positive" else 1
                )
                axis = 0 if order == "perm" else 1
                expected = raw.index_select(axis, positions)
            assert torch.equal(extracted, expected), name


def test_limits_from_stats_merges_measurements(tmp_path: Path):
    import rl_engine.models.magi2.official_fixtures_runner as runner

    inputs = (
        "seed17/positive",
        "seed17/negative",
        "seed18/positive",
        "seed18/negative",
        "seed19/positive",
        "seed19/negative",
    )
    forward = {
        "t": {"inputs": set(inputs), "max_rel_l2": 0.02, "max_abs": 0.03},
    }
    limits = runner._limits_from_stats(forward, inputs, expected_tensor_names=["t"])
    assert limits["t"].rel_l2_limit == pytest.approx(0.04)
    assert limits["t"].max_abs_over_ref_rms_limit == pytest.approx(0.06)

    with pytest.raises(runner.RunnerError):
        runner._limits_from_stats(forward, inputs, expected_tensor_names=["t", "missing"])
    partial = {
        "t": {"inputs": {"seed17/positive"}, "max_rel_l2": 0.02, "max_abs": 0.03},
    }
    with pytest.raises(runner.RunnerError):
        runner._limits_from_stats(partial, inputs, expected_tensor_names=["t"])
    invalid_stats = {
        "t": {"inputs": set(inputs), "max_rel_l2": 0.6, "max_abs": 0.5},
    }
    invalid = runner._limits_from_stats(invalid_stats, inputs, expected_tensor_names=["t"])
    assert invalid["t"].valid is False
    assert invalid["t"].reason is not None


def test_output_grad_cache_reuses_shared_artifact(tmp_path: Path):
    import rl_engine.models.magi2.official_fixtures_runner as runner

    cache = runner._OutputGradCache(tmp_path)
    spec = (2, 4)
    g1, ref1 = cache.get(
        "layers.0", "layers.0.output_grad", spec, torch.float32, torch.device("cpu")
    )
    g2, ref2 = cache.get(
        "layers.0", "layers.0.output_grad", spec, torch.float32, torch.device("cpu")
    )
    assert ref1.artifact == ref2.artifact
    assert ref1.record.sha256 == ref2.record.sha256
    assert torch.equal(g1, g2)
    assert torch.isclose(torch.sqrt(torch.mean(g1 * g1)), torch.tensor(1.0), atol=1e-5)
    ref1.verify(tmp_path)
    ref2.verify(tmp_path)


def test_manifest_requires_complete_evidence(tmp_path: Path):
    root, manifest, samples, gradient_samples, _ = _make_manifest_fixture(tmp_path)

    variants = [
        replace(manifest, gradient_samples=()),
        replace(manifest, gradient_limits={}),
        replace(manifest, runtime={}),
        replace(manifest, route_agreement={}),
        replace(manifest, samples=tuple(s for s in samples if s.precision == "released_bf16")),
        replace(manifest, samples=tuple(s for s in samples if s.seed != HELD_OUT_SEED)),
    ]
    for variant in variants:
        resealed = replace(variant, manifest_digest=variant.compute_digest())
        with pytest.raises(FixtureValidationError):
            resealed.validate(artifact_root=root, verify_artifacts=False)

    expert_ids = "layers.2.mlp.moe_mlp._route.expert_ids"
    with pytest.raises(FixtureValidationError):
        TensorLimit(
            tensor_key=expert_ids,
            calibration_inputs=tuple(
                f"seed{seed}/{branch}" for seed in CALIBRATION_SEEDS for branch in CFG_BRANCHES
            ),
            rel_l2_limit=0.1,
            max_abs_over_ref_rms_limit=0.1,
            valid=True,
        )


def test_route_agreement_and_masked_weights():
    import rl_engine.models.magi2.official_fixtures_runner as runner

    released_ids = torch.tensor(
        [[[0, 1], [2, 3], [0, 2]]],
        dtype=torch.int64,
    )
    fp32_ids = torch.tensor(
        [[[0, 1], [3, 2], [0, 2]]],
        dtype=torch.int64,
    )
    mask = runner._route_match_mask(released_ids, fp32_ids)
    assert mask.tolist() == [[True, False, True]]

    weights_a = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    weights_b = torch.tensor([[[1.0, 2.0], [30.0, 40.0], [5.0, 6.0]]])
    selected_a = runner._route_selected_weights(weights_a, mask)
    selected_b = runner._route_selected_weights(weights_b, mask)
    assert selected_a.tolist() == [1.0, 2.0, 5.0, 6.0]
    assert selected_b.tolist() == selected_a.tolist()


def test_recorded_replay_inputs_widen_to_fp32(tmp_path: Path):
    import rl_engine.models.magi2.official_fixtures_runner as runner

    replay = runner._ReplayCapture()
    replay.pre_args = (
        torch.ones(4, 8, dtype=torch.bfloat16),
        torch.arange(4, dtype=torch.int64),
    )
    replay.post_args = (torch.ones(4, 8, dtype=torch.bfloat16),)
    replay.layer_args = {
        0: (torch.ones(4, 8, dtype=torch.bfloat16), torch.ones(4, 2), None, None, None),
        1: (torch.ones(4, 8, dtype=torch.bfloat16), torch.ones(4, 2), None, None, None),
    }
    path = tmp_path / "released_inputs.pt"
    runner._save_recorded_replay_inputs(replay, path)
    loaded = runner._load_recorded_replay_inputs(path)
    assert loaded.pre_args[0].dtype == torch.float32
    assert loaded.pre_args[1].dtype == torch.int64
    assert loaded.post_args[0].dtype == torch.float32
    assert loaded.layer_args[0][0].dtype == torch.float32
    assert loaded.layer_args[1][1].dtype == torch.float32


def test_manifest_rejects_missing_weight_gradient(tmp_path: Path):
    root, manifest, _samples, _gradient_samples, _records = _make_manifest_fixture(tmp_path)
    missing = "layers.0.attention.sinks.grad"
    gradient_samples = tuple(
        replace(
            sample,
            tensors={name: ref for name, ref in sample.tensors.items() if name != missing},
        )
        for sample in manifest.gradient_samples
    )
    gradient_limits = {
        name: limit for name, limit in manifest.gradient_limits.items() if name != missing
    }
    drift = {
        precision: {
            key: record for key, record in records.items() if not key.endswith(f"/{missing}")
        }
        for precision, records in manifest.drift.items()
    }
    bad = replace(
        manifest,
        gradient_samples=gradient_samples,
        gradient_limits=gradient_limits,
        drift=drift,
    )
    bad = replace(bad, manifest_digest=bad.compute_digest())
    with pytest.raises(FixtureValidationError, match="expected adapter/dense parameter gradients"):
        bad.validate(artifact_root=root, verify_artifacts=False)


def test_run_collects_runtime_before_deleting_model(tmp_path: Path, monkeypatch):
    import contextlib

    import rl_engine.models.magi2.official_fixtures_runner as runner

    output_dir = tmp_path / "out"
    root, fixture_manifest, samples, gradient_samples, records = _make_manifest_fixture(output_dir)
    assert root == output_dir

    class _Model:
        def to(self, _device):
            return self

        def eval(self):
            return self

        def float(self):
            return self

    runtime_models = []

    def fake_collect_runtime(device, model=None):
        runtime_models.append(model)
        assert model is not None
        return dict(fixture_manifest.runtime)

    def fake_limits_from_stats(stats, calibration_inputs, expected_tensor_names):
        names = set(expected_tensor_names)
        if names == set(fixture_manifest.limits):
            return dict(fixture_manifest.limits)
        if names == set(fixture_manifest.gradient_limits):
            return dict(fixture_manifest.gradient_limits)
        raise AssertionError(f"unexpected expected_tensor_names: {sorted(names)}")

    def fake_capture_precision(**kwargs):
        precision = kwargs["precision"]
        route_agreement = kwargs.get("route_agreement")
        if route_agreement is not None:
            route_agreement.update(fixture_manifest.route_agreement)
        return (
            tuple(sample for sample in samples if sample.precision == precision),
            tuple(sample for sample in gradient_samples if sample.precision == precision),
            fixture_manifest.drift[precision],
        )

    requests = {request.seed: request for request in fixture_manifest.requests}

    def fake_build_request(seed, *args, **kwargs):
        request = requests[seed]
        return {"timestep": request.timestep}, request

    monkeypatch.setattr(runner, "_add_checkout", lambda checkout: None)
    monkeypatch.setattr(runner, "_install_pinned_fa3_compat", lambda: None)
    monkeypatch.setattr(runner, "_init_distributed", lambda device: None)
    monkeypatch.setattr(
        runner,
        "_load_config",
        lambda checkout, weights_root: types.SimpleNamespace(
            arch_config=types.SimpleNamespace(
                hidden_size=3072,
                head_dim=128,
                num_query_groups=8,
                params_dtype="torch.bfloat16",
            )
        ),
    )
    monkeypatch.setattr(runner, "_encode_text_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "_build_request", fake_build_request)
    monkeypatch.setattr(
        runner,
        "_build_reduced_model",
        lambda weights_root, config: (_Model(), {}, {}),
    )
    monkeypatch.setattr(runner, "_export_weight_slices", lambda *args, **kwargs: records)
    monkeypatch.setattr(runner, "_fp32_shims", lambda model: contextlib.nullcontext())
    monkeypatch.setattr(runner, "_capture_precision", fake_capture_precision)
    monkeypatch.setattr(runner, "_collect_runtime", fake_collect_runtime)
    monkeypatch.setattr(runner, "_limits_from_stats", fake_limits_from_stats)
    monkeypatch.setattr(runner, "_limits_summary", lambda *args, **kwargs: {})

    args = types.SimpleNamespace(
        sandai_checkout=tmp_path / "sandai",
        weights_root=tmp_path / "weights",
        output_dir=output_dir,
        tmp_dir=tmp_path / "tmp",
        device=None,
        seeds=(*CALIBRATION_SEEDS, HELD_OUT_SEED),
        published_seeds="17,42",
        width=896,
        height=512,
        seconds=10.0,
        steps=100,
        stage="all",
    )
    runner.run(args)

    assert len(runtime_models) == len(PRECISIONS)
    assert (output_dir / "manifest.json").is_file()
    assert (output_dir / "limits.json").is_file()


def test_held_out_seed_cannot_contribute_to_limits(tmp_path: Path):
    root, manifest, samples, _, _ = _make_manifest_fixture(tmp_path)
    held = [s for s in samples if s.seed == HELD_OUT_SEED and s.role == "held_out"]
    assert held
    # A held-out seed in a limit's calibration inputs is rejected.
    first_key = next(iter(manifest.limits))
    held_limit = replace(
        manifest.limits[first_key],
        calibration_inputs=(
            "seed17/positive",
            "seed17/negative",
            "seed18/positive",
            "seed18/negative",
            "seed19/positive",
            "seed42/positive",
        ),
    )
    bad_limits = dict(manifest.limits)
    bad_limits[first_key] = held_limit
    bad = replace(manifest, limits=bad_limits)
    bad = replace(bad, manifest_digest=bad.compute_digest())
    with pytest.raises(FixtureValidationError):
        bad.validate(artifact_root=root, verify_artifacts=False)

    # Fewer than six calibration inputs is rejected at construction as well.
    with pytest.raises(FixtureValidationError):
        replace(
            manifest.limits[first_key],
            calibration_inputs=("seed17/positive", "seed17/negative"),
        )

    # Only the calibration/held-out fixture samples may be published.
    published = [s for s in samples if s.seed in (17, HELD_OUT_SEED)]
    ok_manifest = replace(manifest, samples=tuple(published))
    ok_manifest = replace(ok_manifest, manifest_digest=ok_manifest.compute_digest())
    ok_manifest.validate(artifact_root=root, verify_artifacts=False)
