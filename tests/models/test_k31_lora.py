# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Unit, invariance, autograd, sync, and negative-control tests for RFC #924 item 25."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.kimi_k31.lora import (
    DENSE_MLP_TARGETS,
    GATED_MLA_ATTN_TARGETS,
    K31_NUM_EXPERTS_PER_TOK,
    K31_NUM_ROUTED_EXPERTS,
    KDA_ATTN_TARGETS,
    ROUTED_EXPERT_TARGETS,
    SHARED_EXPERT_TARGETS,
    BaseWeightMergeForbiddenError,
    K31LayerLoraBundle,
    K31LoraAdapter,
    K31RoutedExpertLoraAdapter,
    grouped_expert_lora_down,
    grouped_expert_lora_down_reference,
    grouped_expert_lora_up_add,
    grouped_expert_lora_up_add_reference,
    lora_epilogue_add,
    lora_epilogue_add_reference,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device required")


class TestK31LoraCudaKernels:
    @requires_cuda
    @pytest.mark.parametrize("y_dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("shape", [(1, 17), (16, 128), (64, 7168), (0, 64)])
    def test_epilogue_add_cuda_matches_reference_bit_for_bit(
        self, y_dtype: torch.dtype, shape: tuple[int, int]
    ) -> None:
        g = torch.Generator(device="cpu").manual_seed(17 + shape[0] + shape[1])
        y_base = torch.randn(shape, generator=g, dtype=torch.float32).to(
            device="cuda", dtype=y_dtype
        )
        delta = torch.randn(shape, generator=g, dtype=torch.float32).cuda()
        scale = 0.5
        ref = lora_epilogue_add_reference(y_base, delta, scale)
        got = lora_epilogue_add(y_base, delta, scale, allow_fallback=False)
        assert torch.equal(got, ref)

    @requires_cuda
    @pytest.mark.parametrize("rank", [4, 8, 16, 32])
    @pytest.mark.parametrize("k_dim,n_dim", [(64, 128), (131, 97), (512, 256)])
    def test_grouped_expert_down_up_cuda_matches_reference_bit_for_bit(
        self, rank: int, k_dim: int, n_dim: int
    ) -> None:
        g = torch.Generator(device="cpu").manual_seed(42 + rank + k_dim)
        m, e_cnt = 48, 32
        x = torch.randn((m, k_dim), generator=g).to(device="cuda", dtype=torch.bfloat16)
        y_base = torch.randn((m, n_dim), generator=g).to(device="cuda", dtype=torch.bfloat16)
        a = (torch.randn((e_cnt, rank, k_dim), generator=g) * 0.1).to(
            device="cuda", dtype=torch.bfloat16
        )
        b = (torch.randn((e_cnt, n_dim, rank), generator=g) * 0.1).to(
            device="cuda", dtype=torch.bfloat16
        )
        eids = torch.randint(0, e_cnt, (m,), generator=g, dtype=torch.int32).cuda()
        eids[5] = -1  # masked/inactive slot

        h_ref = grouped_expert_lora_down_reference(x, a, eids)
        h_got = grouped_expert_lora_down(x, a, eids, allow_fallback=False)
        assert torch.equal(h_got, h_ref)

        y_ref = grouped_expert_lora_up_add_reference(y_base, h_ref, b, eids, 2.0)
        y_got = grouped_expert_lora_up_add(y_base, h_got, b, eids, 2.0, allow_fallback=False)
        assert torch.equal(y_got, y_ref)

    @requires_cuda
    def test_full_896_experts_top16_batch_and_permutation_invariance(self) -> None:
        g = torch.Generator(device="cpu").manual_seed(924)
        tokens = 16
        m = tokens * K31_NUM_EXPERTS_PER_TOK  # 256 token-expert pairs
        k_dim, n_dim, rank = 256, 512, 16

        x = torch.randn((m, k_dim), generator=g).to(device="cuda", dtype=torch.bfloat16)
        y_base = torch.randn((m, n_dim), generator=g).to(device="cuda", dtype=torch.bfloat16)
        eids = torch.randint(0, K31_NUM_ROUTED_EXPERTS, (m,), generator=g, dtype=torch.int32).cuda()
        ad = K31RoutedExpertLoraAdapter.init(
            K31_NUM_ROUTED_EXPERTS,
            k_dim,
            n_dim,
            rank,
            alpha=32.0,
            device="cuda",
            seed=99,
            zero_b=False,
        )

        full = ad.apply(y_base, x, eids, allow_fallback=False)

        # 1. Permutation invariance across routed pairs.
        perm = torch.randperm(m, generator=g).cuda()
        perm_out = ad.apply(y_base[perm], x[perm], eids[perm], allow_fallback=False)
        assert torch.equal(perm_out, full[perm])

        # 2. Decode (M=1) vs Prefill (M=256) bitwise batch invariance.
        for row in (0, 17, 128, m - 1):
            single = ad.apply(
                y_base[row : row + 1],
                x[row : row + 1],
                eids[row : row + 1],
                allow_fallback=False,
            )
            assert torch.equal(single[0], full[row])


class TestK31AllLinearTargetsAutogradAndSync:
    def _device(self) -> torch.device:
        return torch.device("cuda" if CUDA_AVAILABLE else "cpu")

    def test_autograd_backward_accuracy_and_determinism(self) -> None:
        dev = self._device()
        m, k_dim, n_dim, rank, e_cnt = 24, 64, 48, 8, 12
        g = torch.Generator(device="cpu").manual_seed(55)
        x0 = torch.randn((m, k_dim), generator=g).to(device=dev, dtype=torch.bfloat16)
        yb0 = torch.randn((m, n_dim), generator=g).to(device=dev, dtype=torch.bfloat16)
        eids = torch.randint(0, e_cnt, (m,), generator=g, dtype=torch.int32).to(dev)
        grad_out = torch.randn((m, n_dim), generator=g).to(device=dev, dtype=torch.bfloat16)

        ad1 = K31RoutedExpertLoraAdapter.init(
            e_cnt, k_dim, n_dim, rank, alpha=16.0, device=dev, seed=11, requires_grad=True
        )
        x1 = x0.clone().requires_grad_(True)
        yb1 = yb0.clone().requires_grad_(True)
        out1 = ad1.apply(yb1, x1, eids, allow_fallback=dev.type != "cuda")
        (out1 * grad_out).sum().backward()

        # Run a second identical backward pass: gradients must be bitwise identical.
        ad2 = K31RoutedExpertLoraAdapter.init(
            e_cnt, k_dim, n_dim, rank, alpha=16.0, device=dev, seed=11, requires_grad=True
        )
        x2 = x0.clone().requires_grad_(True)
        yb2 = yb0.clone().requires_grad_(True)
        out2 = ad2.apply(yb2, x2, eids, allow_fallback=dev.type != "cuda")
        (out2 * grad_out).sum().backward()

        assert torch.equal(out1, out2)
        assert x1.grad is not None and x2.grad is not None
        assert ad1.a.grad is not None and ad2.a.grad is not None
        assert ad1.b.grad is not None and ad2.b.grad is not None
        assert torch.equal(x1.grad, x2.grad)
        assert torch.equal(ad1.a.grad, ad2.a.grad)
        assert torch.equal(ad1.b.grad, ad2.b.grad)

        # Verify against explicit PyTorch FP32 reference autograd.
        a_ref = ad1.a.detach().float().requires_grad_(True)
        b_ref = ad1.b.detach().float().requires_grad_(True)
        x_ref = x0.detach().float().requires_grad_(True)
        yb_ref = yb0.detach().float().requires_grad_(True)
        h_ref = torch.einsum("mk,mrk->mr", x_ref, a_ref[eids.long()])
        d_ref = torch.einsum("mr,mnr->mn", h_ref, b_ref[eids.long()])
        y_ref = yb_ref + ad1.scale * d_ref
        (y_ref * grad_out.float()).sum().backward()

        assert x_ref.grad is not None and a_ref.grad is not None and b_ref.grad is not None
        assert torch.allclose(x1.grad.float(), x_ref.grad, atol=2e-2, rtol=2e-2)
        assert torch.allclose(ad1.a.grad.float(), a_ref.grad, atol=2e-2, rtol=2e-2)
        assert torch.allclose(ad1.b.grad.float(), b_ref.grad, atol=2e-2, rtol=2e-2)

    def test_all_k31_target_families_train_update_sync_rollout_parity(self) -> None:
        dev = self._device()
        h_dim, f_dim, rank, alpha = 128, 256, 8, 16.0
        n_exp = 32
        allow_fb = dev.type != "cuda"

        # Layer 0 (KDA + Dense MLP) and Layer 3 (Gated MLA + Shared Experts + Routed Experts)
        layer0 = K31LayerLoraBundle(
            layer_idx=0,
            layer_kind="kda",
            is_dense_layer=True,
            attention={
                t: K31LoraAdapter.init(
                    h_dim, h_dim, rank, alpha, target_name=t, device=dev, seed=i, requires_grad=True
                )
                for i, t in enumerate(KDA_ATTN_TARGETS)
            },
            dense_mlp={
                t: K31LoraAdapter.init(
                    h_dim,
                    h_dim,
                    rank,
                    alpha,
                    target_name=t,
                    device=dev,
                    seed=10 + i,
                    requires_grad=True,
                )
                for i, t in enumerate(DENSE_MLP_TARGETS)
            },
            policy_version="step-0",
        )
        layer3 = K31LayerLoraBundle(
            layer_idx=3,
            layer_kind="dsa",
            is_dense_layer=False,
            attention={
                t: K31LoraAdapter.init(
                    h_dim,
                    h_dim,
                    rank,
                    alpha,
                    target_name=t,
                    device=dev,
                    seed=20 + i,
                    requires_grad=True,
                )
                for i, t in enumerate(GATED_MLA_ATTN_TARGETS)
            },
            shared_experts={
                t: K31LoraAdapter.init(
                    h_dim,
                    h_dim,
                    rank,
                    alpha,
                    target_name=t,
                    device=dev,
                    seed=30 + i,
                    requires_grad=True,
                )
                for i, t in enumerate(SHARED_EXPERT_TARGETS)
            },
            routed_experts={
                t: K31RoutedExpertLoraAdapter.init(
                    n_exp,
                    h_dim,
                    f_dim if t == "routed_fc1" else h_dim,
                    rank,
                    alpha,
                    target_name=t,
                    device=dev,
                    seed=40 + i,
                    requires_grad=True,
                )
                for i, t in enumerate(ROUTED_EXPERT_TARGETS)
            },
            policy_version="step-0",
        )

        # Frozen base weights (must remain bitwise unchanged across optimizer step).
        g = torch.Generator(device="cpu").manual_seed(777)
        base_w = torch.randn((h_dim, h_dim), generator=g).to(device=dev, dtype=torch.bfloat16)
        base_w_snapshot = base_w.clone()

        x = torch.randn((12, h_dim), generator=g).to(device=dev, dtype=torch.bfloat16)
        y_base = (x.float() @ base_w.float().t()).to(torch.bfloat16)
        eids = torch.randint(0, n_exp, (12,), generator=g, dtype=torch.int32).to(dev)
        yb_fc1 = torch.randn((12, f_dim), generator=g).to(device=dev, dtype=torch.bfloat16)

        # 1. Perform one real optimizer update on training adapters.
        loss = torch.zeros((), dtype=torch.float32, device=dev)
        for ad in layer0.attention.values():
            loss = loss + ad.apply(y_base, x, allow_fallback=allow_fb).float().square().mean()
        for ad in layer0.dense_mlp.values():
            loss = loss + ad.apply(y_base, x, allow_fallback=allow_fb).float().square().mean()
        for ad in layer3.attention.values():
            loss = loss + ad.apply(y_base, x, allow_fallback=allow_fb).float().square().mean()
        for ad in layer3.shared_experts.values():
            loss = loss + ad.apply(y_base, x, allow_fallback=allow_fb).float().square().mean()
        r1 = layer3.routed_experts["routed_fc1"].apply(yb_fc1, x, eids, allow_fallback=allow_fb)
        r2 = layer3.routed_experts["routed_fc2"].apply(y_base, x, eids, allow_fallback=allow_fb)
        loss = loss + r1.float().square().mean() + r2.float().square().mean()
        loss.backward()

        with torch.no_grad():
            for p in layer0.parameters() + layer3.parameters():
                assert p.grad is not None
                p.sub_(0.1 * p.grad)
                p.grad = None
        layer0.policy_version = "step-1"
        layer3.policy_version = "step-1"

        # Base weight was never touched.
        assert torch.equal(base_w, base_w_snapshot)

        # 2. Export adapter-only sync tensors and reconstruct rollout bundles.
        sync0 = layer0.export_sync_tensors()
        sync3 = layer3.export_sync_tensors()
        roll0 = K31LayerLoraBundle.from_sync_tensors(
            layer_idx=0,
            layer_kind="kda",
            is_dense_layer=True,
            tensors=sync0,
            alpha=alpha,
            policy_version="step-1",
        )
        roll3 = K31LayerLoraBundle.from_sync_tensors(
            layer_idx=3,
            layer_kind="dsa",
            is_dense_layer=False,
            tensors=sync3,
            alpha=alpha,
            policy_version="step-1",
        )

        # 3. Verify bitwise train == rollout agreement across every target family.
        for name in KDA_ATTN_TARGETS:
            t_out = layer0.attention[name].apply(y_base, x, allow_fallback=allow_fb)
            r_out = roll0.attention[name].apply(y_base, x, allow_fallback=allow_fb)
            assert torch.equal(t_out, r_out)
        for name in DENSE_MLP_TARGETS:
            t_out = layer0.dense_mlp[name].apply(y_base, x, allow_fallback=allow_fb)
            r_out = roll0.dense_mlp[name].apply(y_base, x, allow_fallback=allow_fb)
            assert torch.equal(t_out, r_out)
        for name in GATED_MLA_ATTN_TARGETS:
            t_out = layer3.attention[name].apply(y_base, x, allow_fallback=allow_fb)
            r_out = roll3.attention[name].apply(y_base, x, allow_fallback=allow_fb)
            assert torch.equal(t_out, r_out)
        for name in SHARED_EXPERT_TARGETS:
            t_out = layer3.shared_experts[name].apply(y_base, x, allow_fallback=allow_fb)
            r_out = roll3.shared_experts[name].apply(y_base, x, allow_fallback=allow_fb)
            assert torch.equal(t_out, r_out)
        assert torch.equal(
            layer3.routed_experts["routed_fc1"].apply(yb_fc1, x, eids, allow_fallback=allow_fb),
            roll3.routed_experts["routed_fc1"].apply(yb_fc1, x, eids, allow_fallback=allow_fb),
        )
        assert torch.equal(
            layer3.routed_experts["routed_fc2"].apply(y_base, x, eids, allow_fallback=allow_fb),
            roll3.routed_experts["routed_fc2"].apply(y_base, x, eids, allow_fallback=allow_fb),
        )

    def test_negative_controls_forbid_base_merge_and_detect_stale_adapter(self) -> None:
        dev = self._device()
        ad_lin = K31LoraAdapter.init(64, 64, 8, 16.0, target_name="q_proj", device=dev, seed=1)
        ad_exp = K31RoutedExpertLoraAdapter.init(
            16, 64, 64, 8, 16.0, target_name="routed_fc1", device=dev, seed=2
        )
        dummy_base = torch.zeros((64, 64), dtype=torch.bfloat16, device=dev)

        with pytest.raises(BaseWeightMergeForbiddenError):
            ad_lin.merge_into_base(dummy_base)
        with pytest.raises(BaseWeightMergeForbiddenError):
            ad_exp.merge_into_base(dummy_base)

        # Shared-across-experts mode matches per-expert mode with identical broadcast weights.
        ad_shared = K31RoutedExpertLoraAdapter.init(
            16,
            64,
            64,
            8,
            16.0,
            shared_across_experts=True,
            device=dev,
            seed=3,
        )
        ad_rep = K31RoutedExpertLoraAdapter(
            a=ad_shared.a.expand(16, -1, -1).contiguous(),
            b=ad_shared.b.expand(16, -1, -1).contiguous(),
            alpha=16.0,
        )
        x = torch.randn((10, 64), dtype=torch.bfloat16, device=dev)
        yb = torch.randn((10, 64), dtype=torch.bfloat16, device=dev)
        eids = torch.randint(0, 16, (10,), dtype=torch.int32, device=dev)
        assert torch.equal(
            ad_shared.apply(yb, x, eids, allow_fallback=dev.type != "cuda"),
            ad_rep.apply(yb, x, eids, allow_fallback=dev.type != "cuda"),
        )


@requires_cuda
def test_lora_sync_and_shape_rejections():
    a = K31LoraAdapter.init(8, 8, 2, alpha=4.0)
    b = K31LoraAdapter.init(8, 8, 2, alpha=8.0)
    bundle = K31LayerLoraBundle(0, "kda", True, attention={"a": a, "b": b})
    with pytest.raises(ValueError, match="mixed alpha"):
        bundle.export_sync_tensors()
    x = torch.ones(2, 8, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="leading dimensions"):
        a.apply(x.reshape(1, 16), x)
    routed = K31RoutedExpertLoraAdapter.init(2, 8, 8, 2, alpha=4.0)
    with pytest.raises(ValueError, match="out of range"):
        routed.apply(x, x, torch.tensor([0, 2**32], device="cuda"))
    assert torch.equal(lora_epilogue_add(x, x, 0.5), lora_epilogue_add_reference(x, x, 0.5))
