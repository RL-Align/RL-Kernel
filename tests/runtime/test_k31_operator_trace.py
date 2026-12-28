# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Unit, invariance, and negative-control tests for RFC #924 item 06 (k31_operator_trace)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.validation.k31_row_fingerprint import (
    k31_row_fingerprint,
    k31_row_fingerprint_diff,
    k31_row_fingerprint_diff_reference,
    k31_row_fingerprint_reference,
    tensor_digest_64,
)
from rl_engine.runtime.k31_trace import (
    K31_NUM_DSA_LAYERS,
    K31_NUM_KDA_LAYERS,
    K31_NUM_LAYERS,
    CacheProvenance,
    K31OperatorTracer,
    K31TraceEnvelope,
    K31TraceError,
    QuantProvenance,
    StaleArchitectureError,
    StrictFallbackViolationError,
    compare_k31_traces,
    default_k31_layer_schedule,
    validate_k31_layer_schedule,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device required")


def _make_93_layer_trace(
    *,
    role: str,
    device: torch.device,
    seed: int = 0,
    tokens: int = 16,
    hidden: int = 128,
    strict_mode: bool = True,
    inject: str | None = None,
) -> K31OperatorTracer:
    g = torch.Generator(device="cpu").manual_seed(seed)
    sched = default_k31_layer_schedule()
    tracer = K31OperatorTracer(
        role=role,  # type: ignore[arg-type]
        policy_version="policy-step-7",
        strict_mode=strict_mode,
        per_token=True,
        require_cuda_fingerprint=device.type == "cuda",
        layer_schedule=sched,
    )

    emb = torch.randn((tokens, hidden), generator=g, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    tracer.record(
        layer_idx=-1,
        op_group="embedding",
        op_name="token_embedding",
        tensor=emb,
        impl_id="rlk.cuda.embedding_sm90",
        numeric_profile="k31-embed-v1",
    )

    mxfp4_quant = QuantProvenance(
        weight_dtype="mxfp4",
        activation_dtype="mxfp8",
        accum_dtype="fp32",
        epilogue_dtype="bf16",
        scale_format="ue8m0",
        group_size=32,
        dequant_order="block32_e4m3_fp32",
    )

    for layer_idx, kind in enumerate(sched):
        # 1. Attention path (KDA vs Gated DSA)
        attn_out = torch.randn((tokens, hidden), generator=g, dtype=torch.float32).to(
            device=device, dtype=torch.bfloat16
        )
        attn_impl = "rlk.cuda.kda_strict_scan" if kind == "kda" else "rlk.cuda.gated_dsa_sparse_mla"
        attn_split = "token_serial_fp32" if kind == "kda" else "fixed_kv_order_fp32"
        cache_prov = CacheProvenance(
            cache_kind="kda_recurrent" if kind == "kda" else "dsa_fp8_index_latent_kv",
            layout="slot_major_fp32" if kind == "kda" else "paged_block64_fp8",
            hit_status="hit" if layer_idx % 2 == 0 else "miss",
            prefix_hit_tokens=8 if layer_idx % 2 == 0 else 0,
            total_seq_tokens=tokens,
            num_slots=tokens,
            state_digest=f"{layer_idx:016x}",
        )

        if inject == "impl_id" and layer_idx == 11:
            attn_impl = "native.fla.chunk_kda"
        if inject == "split_order" and layer_idx == 15:
            attn_split = "native_tiled_non_deterministic"
        if inject == "cache_state" and layer_idx == 19:
            cache_prov = CacheProvenance(
                cache_kind=cache_prov.cache_kind,
                layout=cache_prov.layout,
                hit_status="miss",
                prefix_hit_tokens=0,
                total_seq_tokens=tokens,
                num_slots=tokens,
                state_digest="deadbeef00000001",
            )
        if inject == "bit_drift" and layer_idx == 23:
            # Flip 1 ULP on token 9, column 3.
            bits = attn_out.view(torch.int16).clone()
            bits[9, 3] ^= 1
            attn_out = bits.view(torch.bfloat16)

        req_impl = attn_impl
        fb_reason = ""
        if inject == "fallback" and layer_idx == 5:
            req_impl = attn_impl
            attn_impl = "torch.eager.fallback"
            fb_reason = "unsupported_shape"

        tracer.record(
            layer_idx=layer_idx,
            op_group="attention",
            op_name=f"{kind}_attention",
            tensor=attn_out,
            impl_id=attn_impl,
            requested_impl=req_impl,
            fallback_reason=fb_reason,
            numeric_profile=f"k31-{kind}-v1",
            split_order=attn_split,
            cache=cache_prov,
        )

        # 2. DSA top-2048 indexer on DSA layers
        if kind == "dsa":
            dsa_ids = torch.randint(0, 4096, (tokens, 64), generator=g, dtype=torch.int32).to(
                device
            )
            if inject == "dsa_keys" and layer_idx == 7:
                dsa_ids = dsa_ids.clone()
                dsa_ids[4, 10] = (dsa_ids[4, 10] + 1) % 4096
            tracer.record_dsa_topk(
                layer_idx=layer_idx,
                selected_indices=dsa_ids,
                impl_id="rlk.cuda.stable_topk_2048",
                cache=cache_prov,
                universe_size=4096,
                top_k=64,
            )

        # 3. Layer 0 dense MLP vs layers 1..92 MoE + LoRA
        if layer_idx == 0:
            mlp_out = torch.randn((tokens, hidden), generator=g, dtype=torch.float32).to(
                device=device, dtype=torch.bfloat16
            )
            tracer.record(
                layer_idx=layer_idx,
                op_group="dense_mlp",
                op_name="layer0_dense_mlp",
                tensor=mlp_out,
                impl_id="rlk.cuda.det_gemm_bf16",
                numeric_profile="k31-dense-mlp-v1",
            )
        else:
            exp_ids = torch.randint(0, 896, (tokens, 16), generator=g, dtype=torch.int32).to(device)
            exp_w = torch.rand((tokens, 16), generator=g, dtype=torch.float32).to(device)
            if inject == "moe_routing" and layer_idx == 31:
                exp_ids = exp_ids.clone()
                exp_ids[6, 0] = (exp_ids[6, 0] + 1) % 896
            tracer.record_moe_routing(
                layer_idx=layer_idx,
                expert_ids=exp_ids,
                expert_weights=exp_w,
                impl_id="rlk.cuda.k31_router_top16",
            )
            moe_out = torch.randn((tokens, hidden), generator=g, dtype=torch.float32).to(
                device=device, dtype=torch.bfloat16
            )
            q_prov = mxfp4_quant
            if inject == "quant" and layer_idx == 12:
                q_prov = QuantProvenance(
                    weight_dtype="bf16",
                    activation_dtype="bf16",
                    accum_dtype="fp32",
                    epilogue_dtype="bf16",
                )
            tracer.record(
                layer_idx=layer_idx,
                op_group="moe_mlp",
                op_name="mxfp4_routed_moe_combine",
                tensor=moe_out,
                impl_id="rlk.cuda.mxfp4_grouped_moe",
                numeric_profile="k31-mxfp4-moe-v1",
                split_order="fixed_slot_0_to_15",
                quant=q_prov,
            )

        # 4. AttnRes block boundary every 12 layers
        if (layer_idx + 1) % 12 == 0:
            res_out = torch.randn((tokens, hidden), generator=g, dtype=torch.float32).to(
                device=device, dtype=torch.bfloat16
            )
            tracer.record(
                layer_idx=layer_idx,
                op_group="attnres",
                op_name="attnres_block12_mix",
                tensor=res_out,
                impl_id="rlk.cuda.attnres_strict",
                numeric_profile="k31-attnres-v1",
            )

    logp = torch.randn((tokens,), generator=g, dtype=torch.float32).to(device)
    tracer.record(
        layer_idx=-1,
        op_group="lm_head_logp",
        op_name="selected_token_logp",
        tensor=logp,
        impl_id="rlk.cuda.fused_linear_logp_sm90",
        numeric_profile="k31-logp-v1",
    )
    return tracer


class TestScheduleValidation:
    def test_default_schedule_matches_k31_pro(self) -> None:
        sched = default_k31_layer_schedule()
        assert len(sched) == K31_NUM_LAYERS == 93
        assert sched.count("kda") == K31_NUM_KDA_LAYERS == 69
        assert sched.count("dsa") == K31_NUM_DSA_LAYERS == 24
        assert validate_k31_layer_schedule(sched) == sched

    def test_rejects_stale_k3_schedules(self) -> None:
        with pytest.raises(StaleArchitectureError):
            validate_k31_layer_schedule(["mla"] * 61)
        with pytest.raises(StaleArchitectureError):
            validate_k31_layer_schedule(["kda"] * 93)
        with pytest.raises(StaleArchitectureError):
            validate_k31_layer_schedule(["kda", "kda", "kda"], allow_reduced_fixture=True)

    def test_allows_reduced_k31_fixture(self) -> None:
        fixture = ["kda", "kda", "kda", "dsa"]
        assert validate_k31_layer_schedule(fixture, allow_reduced_fixture=True) == tuple(fixture)


class TestRowFingerprintReferenceAndCuda:
    @pytest.mark.parametrize(
        "dtype",
        [
            torch.bfloat16,
            torch.float16,
            torch.float32,
            torch.float64,
            torch.int32,
            torch.int64,
            torch.uint8,
            torch.bool,
        ],
    )
    @pytest.mark.parametrize("cols", [1, 3, 7, 8, 13, 64, 257, 7168])
    @requires_cuda
    def test_cuda_matches_reference_bit_for_bit(self, dtype: torch.dtype, cols: int) -> None:
        g = torch.Generator(device="cpu").manual_seed(123 + cols)
        rows = 11
        if dtype == torch.bool:
            x = (torch.randint(0, 2, (rows, cols), generator=g) == 1).cuda()
        elif dtype in (torch.int32, torch.int64, torch.uint8):
            hi = 255 if dtype == torch.uint8 else 100000
            x = torch.randint(0, hi, (rows, cols), generator=g, dtype=dtype).cuda()
        else:
            x = torch.randn((rows, cols), generator=g, dtype=torch.float32).to(
                device="cuda", dtype=dtype
            )
        ref = k31_row_fingerprint_reference(x)
        got = k31_row_fingerprint(x, allow_fallback=False)
        assert torch.equal(got, ref)

    @requires_cuda
    def test_empty_tensor_and_zero_sign_bit_sensitivity(self) -> None:
        empty = torch.empty((0, 64), dtype=torch.bfloat16, device="cuda")
        assert k31_row_fingerprint(empty, allow_fallback=False).shape == (0,)

        pos_zero = torch.zeros((2, 16), dtype=torch.float32, device="cuda")
        neg_zero = pos_zero.clone()
        neg_zero[1, 5] = -0.0
        hp = k31_row_fingerprint(pos_zero, allow_fallback=False)
        hn = k31_row_fingerprint(neg_zero, allow_fallback=False)
        assert hp[0].item() == hn[0].item()
        assert hp[1].item() != hn[1].item()

    @requires_cuda
    def test_single_bit_flip_detected_across_all_positions(self) -> None:
        g = torch.Generator(device="cpu").manual_seed(99)
        x = torch.randn((16, 259), generator=g, dtype=torch.float32).to(
            device="cuda", dtype=torch.bfloat16
        )
        base = k31_row_fingerprint(x, allow_fallback=False)
        for row, col in [(0, 0), (5, 127), (15, 258)]:
            mut = x.view(torch.int16).clone()
            mut[row, col] ^= 1
            got = k31_row_fingerprint(mut.view(torch.bfloat16), allow_fallback=False)
            cnt, first = k31_row_fingerprint_diff(base, got, allow_fallback=False)
            assert cnt == 1
            assert first == row

    @requires_cuda
    def test_batch_size_and_row_permutation_invariance(self) -> None:
        g = torch.Generator(device="cpu").manual_seed(7)
        x = torch.randn((32, 7168), generator=g, dtype=torch.float32).to(
            device="cuda", dtype=torch.bfloat16
        )
        full = k31_row_fingerprint(x, allow_fallback=False)

        perm = torch.randperm(32, generator=g, device="cpu").cuda()
        perm_h = k31_row_fingerprint(x[perm], allow_fallback=False)
        assert torch.equal(perm_h, full[perm])

        for i in (0, 7, 31):
            single = k31_row_fingerprint(x[i : i + 1], allow_fallback=False)
            assert single[0].item() == full[i].item()

    @requires_cuda
    def test_dtype_tag_prevents_cross_dtype_collision(self) -> None:
        a = torch.zeros((4, 32), dtype=torch.bfloat16, device="cuda")
        b = torch.zeros((4, 32), dtype=torch.float16, device="cuda")
        ha = k31_row_fingerprint(a, allow_fallback=False)
        hb = k31_row_fingerprint(b, allow_fallback=False)
        assert not torch.equal(ha, hb)

    @requires_cuda
    def test_diff_cuda_matches_reference(self) -> None:
        a = torch.arange(1024, dtype=torch.int64, device="cuda")
        b = a.clone()
        assert k31_row_fingerprint_diff(a, b, allow_fallback=False) == (0, -1)
        b[317] = -999
        b[800] = -888
        ref = k31_row_fingerprint_diff_reference(a, b)
        got = k31_row_fingerprint_diff(a, b, allow_fallback=False)
        assert got == (int(ref[0].item()), int(ref[1].item())) == (2, 317)

    def test_tensor_digest_empty_cpu(self) -> None:
        empty = torch.empty((0, 8), dtype=torch.bfloat16)
        d = tensor_digest_64(empty)
        assert len(d) == 16


class TestK31OperatorTraceParityAndControls:
    def _device(self) -> torch.device:
        return torch.device("cuda" if CUDA_AVAILABLE else "cpu")

    def test_full_93_layer_train_vs_rollout_exact_parity(self, tmp_path) -> None:
        dev = self._device()
        train_t = _make_93_layer_trace(role="train", device=dev, seed=42)
        rollout_t = _make_93_layer_trace(role="rollout", device=dev, seed=42)

        report = compare_k31_traces(train_t, rollout_t)
        assert report.identical
        assert report.policy_version_match
        assert report.schedule_match
        assert report.first_divergence is None
        assert report.total_events_compared == len(train_t.envelope.events)
        assert report.matched_events == report.total_events_compared
        # Check #872 operator groups covered.
        assert set(report.group_summaries.keys()) >= {
            "embedding",
            "attention",
            "indexer_topk",
            "dense_mlp",
            "router",
            "moe_mlp",
            "attnres",
            "lm_head_logp",
        }

        # JSON round-trip preserves bit-exact parity.
        p_train = train_t.save_json(tmp_path / "train_trace.json")
        p_roll = rollout_t.save_json(tmp_path / "rollout_trace.json")
        reloaded = compare_k31_traces(
            K31OperatorTracer.load_json(p_train),
            K31OperatorTracer.load_json(p_roll),
        )
        assert reloaded.identical

        # Bridge to P5 ExpertTrace works cleanly.
        et = train_t.to_expert_trace()
        assert len(et.records) == len(train_t.envelope.events)

    def test_strict_mode_fails_closed_on_silent_fallback(self) -> None:
        dev = self._device()
        with pytest.raises(StrictFallbackViolationError):
            _make_93_layer_trace(
                role="rollout", device=dev, seed=42, strict_mode=True, inject="fallback"
            )

    @pytest.mark.parametrize(
        "inject,expected_category,expected_layer,expected_token",
        [
            ("impl_id", "impl_id_mismatch", 11, -1),
            ("quant", "quant_contract_mismatch", 12, -1),
            ("split_order", "split_order_mismatch", 15, -1),
            ("cache_state", "cache_state_mismatch", 19, -1),
            ("dsa_keys", "dsa_key_divergence", 7, 4),
            ("moe_routing", "routing_expert_divergence", 31, 6),
            ("bit_drift", "numerical_bit_drift", 23, 9),
        ],
    )
    def test_negative_controls_localized_to_exact_layer_and_token(
        self,
        inject: str,
        expected_category: str,
        expected_layer: int,
        expected_token: int,
    ) -> None:
        dev = self._device()
        train_t = _make_93_layer_trace(role="train", device=dev, seed=42)
        rollout_t = _make_93_layer_trace(role="rollout", device=dev, seed=42, inject=inject)
        report = compare_k31_traces(train_t, rollout_t)
        assert not report.identical
        assert report.first_divergence is not None
        assert report.first_divergence.category == expected_category
        assert report.first_divergence.layer_idx == expected_layer
        assert report.first_divergence.first_divergent_token == expected_token

    def test_audit_mode_records_fallback_and_comparator_flags_it(self) -> None:
        dev = self._device()
        train_t = _make_93_layer_trace(role="train", device=dev, seed=42, strict_mode=True)
        rollout_t = _make_93_layer_trace(
            role="rollout", device=dev, seed=42, strict_mode=False, inject="fallback"
        )
        report = compare_k31_traces(train_t, rollout_t)
        assert not report.identical
        assert report.first_divergence is not None
        assert report.first_divergence.category == "fallback_violation"
        assert report.first_divergence.layer_idx == 5


@requires_cuda
def test_strict_trace_requires_native_fingerprint(monkeypatch):
    monkeypatch.setattr("rl_engine.ops.validation.k31_row_fingerprint._get_cuda_ext", lambda: None)
    tracer = K31OperatorTracer(role="train", strict_mode=True)
    with pytest.raises(RuntimeError, match="refusing silent fallback"):
        k31_row_fingerprint(torch.ones(1, device="cuda"), allow_fallback=tracer.allow_fp_fallback)
    with pytest.raises(ValueError, match="same device"):
        k31_row_fingerprint_diff(torch.zeros(1, device="cuda"), torch.zeros(1))


@pytest.mark.parametrize("rows", [0, 3])
def test_unsupported_dtype_rejected_consistently(rows):
    x = torch.empty((rows, 2), dtype=torch.complex64)
    for fn in (k31_row_fingerprint, k31_row_fingerprint_reference, tensor_digest_64):
        with pytest.raises(TypeError, match="Unsupported dtype"):
            fn(x)


@pytest.mark.parametrize("field", ["schema_version", "model_id", "role", "layer_schedule"])
def test_invalid_trace_identity_rejected(field):
    data = K31OperatorTracer(role="train").envelope.to_dict()
    data[field] = "stale"
    with pytest.raises(K31TraceError):
        K31TraceEnvelope.from_dict(data)


def test_load_reduced_fixture_requires_opt_in(tmp_path):
    tracer = K31OperatorTracer(
        role="train", layer_schedule=["kda", "dsa"], allow_reduced_fixture=True
    )
    path = tracer.save_json(tmp_path / "trace.json")
    with pytest.raises(StaleArchitectureError):
        tracer.load_json(path)
    assert tracer.load_json(path, allow_reduced_fixture=True).layer_schedule == ("kda", "dsa")


@pytest.mark.parametrize("field", ["weights_digest", "top_k", "universe_size", "tie_break_order"])
def test_dsa_matching_indices_do_not_hide_routing_drift(field):
    train = K31OperatorTracer(role="train")
    rollout = K31OperatorTracer(role="rollout")
    for tracer in (train, rollout):
        change = field if tracer is rollout else ""
        tracer.record_dsa_topk(
            layer_idx=3, selected_indices=torch.ones(2, 1, dtype=torch.int32), impl_id="test",
            selected_scores=torch.full((2, 1), float(change == "weights_digest")),
            top_k=2 if change == "top_k" else 1,
            universe_size=4 if change == "universe_size" else 3,
            tie_break_order="reverse" if change == "tie_break_order" else "canonical",
        )
    diff = compare_k31_traces(train, rollout).first_divergence
    assert diff is not None and field in diff.detail
    assert (diff.mismatched_tokens, diff.total_tokens) == (-1, 2)


def test_moe_replay_mode_checked():
    train = K31OperatorTracer(role="train")
    rollout = K31OperatorTracer(role="rollout")
    for tracer in (train, rollout):
        tracer.record_moe_routing(
            layer_idx=1, expert_ids=torch.zeros(2, 1, dtype=torch.int64),
            expert_weights=torch.ones(2, 1), impl_id="test",
            replay_mode="none" if tracer is train else "r3_replay",
        )
    diff = compare_k31_traces(train, rollout).first_divergence
    assert diff is not None and "replay_mode" in diff.detail


def test_digest_only_drift_reports_unknown_count():
    train = K31OperatorTracer(role="train", per_token=False)
    rollout = K31OperatorTracer(role="rollout", per_token=False)
    for tracer in (train, rollout):
        tracer.record(
            layer_idx=1, op_group="router", op_name="test", impl_id="test",
            numeric_profile="test", tensor=torch.full((3, 2), int(tracer is train)),
        )
    diff = compare_k31_traces(train, rollout).first_divergence
    assert diff is not None and (diff.mismatched_tokens, diff.total_tokens) == (-1, 3)


@requires_cuda
def test_device_hash_release_preserves_export():
    from rl_engine import _C

    unsupported = torch.ones(2, device="cuda", dtype=torch.complex64)
    with pytest.raises(TypeError, match="Unsupported dtype"):
        k31_row_fingerprint(unsupported)
    # Raw pybind builds can translate c10::TypeError into RuntimeError.
    with pytest.raises((TypeError, RuntimeError), match="Unsupported dtype"):
        _C.k31_row_fingerprint(unsupported)
    tracer = K31OperatorTracer(role="train")
    ids = torch.arange(8, device="cuda").reshape(2, 4)
    tracer.record_dsa_topk(layer_idx=3, selected_indices=ids, impl_id="test")
    assert tracer.device_row_hashes(0) is not None
    tracer.release_device_hashes()
    assert tracer.device_row_hashes(0) is None
    data = tracer.envelope.to_dict()["events"][0]
    assert data["row_fingerprints"] == k31_row_fingerprint_reference(ids.cpu()).tolist()
    assert data["routing"]["per_token_indices_hash"] == data["row_fingerprints"]


def test_deferred_hashes_materialize_once_on_export():
    from rl_engine.runtime.k31_trace.recorder import _DeferredRows
    from rl_engine.runtime.k31_trace.schema import RoutingProvenance

    tensor = torch.tensor([123, -1])
    rows = _DeferredRows(tensor)
    routing = RoutingProvenance(per_token_indices_hash=rows)
    assert len(rows) == 2 and rows.device_rows is tensor
    assert routing.to_dict()["per_token_indices_hash"] == [123, -1]
    assert rows.device_rows is None
    tensor.zero_()
    assert tuple(rows) == (123, -1)
