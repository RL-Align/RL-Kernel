# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 38: full-checkpoint cell plan, checkpoint bank and ledger gates."""

from __future__ import annotations

import os

import pytest
import torch

from rl_engine.validation.distributed import k31_checkpoint_bank as cb
from rl_engine.validation.distributed import k31_full_model_cells as fmc
from rl_engine.validation.distributed import k31_multinode_matrix as mm

REV8 = fmc.CHECKPOINT_REVISION[:8]


# --------------------------------------------------------------------------- inventory


def test_inventory_bytes_match_release() -> None:
    inv = fmc.inventory()
    total = sum(t.nbytes for t in inv)
    experts = sum(t.nbytes for t in inv if t.rule == "expert")
    assert total == 1_560_322_630_656  # text decoder of the pinned release (~1.56 TB)
    assert experts == 1_446_456_066_048
    names = [t.name for t in inv]
    assert len(names) == len(set(names))
    kinds = [fmc.K31TextConfig().kind(i) for i in range(93)]
    assert kinds.count("dsa") == 24 and kinds.count("kda") == 69


def test_header_check_detects_mismatch_and_extras() -> None:
    inv = [t for t in fmc.inventory() if t.layer in (-1, 0)]
    headers = {t.name: {"dtype": t.dtype, "shape": list(t.shape), "file": "x"} for t in inv}
    assert fmc.compare_with_headers(headers, inv, complete=True)["ok"]
    bad = dict(headers)
    key = f"{fmc.PREFIX}layers.0.self_attn.g_proj.weight"
    bad[key] = {"dtype": "BF16", "shape": [128, 7168], "file": "x"}
    rep = fmc.compare_with_headers(bad, inv, complete=True)
    assert not rep["ok"] and rep["mismatched"][0]["name"] == key
    bad = dict(headers)
    bad[f"{fmc.PREFIX}layers.0.self_attn.g_a_proj.weight"] = {
        "dtype": "BF16",
        "shape": [1],
        "file": "x",
    }
    assert fmc.compare_with_headers(bad, inv, complete=True)["unexpected_text_tensors"]
    partial = {k: v for k, v in headers.items() if ".layers.0." in k}
    rep = fmc.compare_with_headers(partial, inv, complete=False)
    assert rep["ok"] and rep["checked_layers"] == [0] and rep["pending_layers"] == [-1]


# --------------------------------------------------------------------------- plan


def _modes(nodes: int) -> dict[str, str]:
    p = fmc.plan((nodes,))
    return {f"{c['layout_name']}@{c['placement']}": (c["mode"], c["code"]) for c in p["cells"]}


def test_plan_two_nodes() -> None:
    m = _modes(2)
    assert m["tp1_pp1_cp1_ep1@contiguous"] == ("streamed_reference", "")
    for name in ("tp8_pp2_cp1_ep8@contiguous", "tp1_pp2_cp1_ep8@contiguous",
                 "tp2_pp1_cp1_ep16@contiguous", "tp4_pp1_cp2_ep16@contiguous",
                 "tp2_pp2_cp2_ep8@shuffled"):  # fmt: skip
        assert m[name][0] == "resident", name
    # Routed experts shard only over EP: EP1 layouts cannot hold 1.45 TB of experts.
    for name in ("tp8_pp1_cp1_ep1@contiguous", "tp2_pp1_cp8_ep1@contiguous",
                 "tp1_pp1_cp1_ep16@contiguous"):  # fmt: skip
        assert m[name] == ("rejected", "exceeds_hbm"), name
    assert m["tp8_pp2_cp1_ep1_sp8@contiguous"] == (
        "rejected", "sp_with_routed_experts_not_composed")  # fmt: skip


def test_plan_four_nodes_and_per_rank_budget() -> None:
    p = fmc.plan((4,))
    resident = [c for c in p["cells"] if c["mode"] == "resident"]
    assert {c["layout_name"] for c in resident} >= {
        "tp1_pp1_cp1_ep32",
        "tp2_pp1_cp4_ep32",
        "tp8_pp4_cp1_ep8",
        "tp4_pp2_cp2_ep16",
        "tp8_pp2_cp2_ep16",
    }
    for c in resident:
        assert max(c["per_rank_gib"]) <= fmc.HBM_GIB["b200"]


def test_stage_bytes_sum_to_checkpoint() -> None:
    # TP1/EP1/PP4: the four stages hold every byte exactly once.
    ranks = fmc.stage_rank_bytes(mm.K31Layout(pp=4), 4)
    assert sum(r.weights for r in ranks) == sum(t.nbytes for t in fmc.inventory())
    assert [r.layers for r in ranks] == [(0, 24), (24, 48), (48, 72), (72, 93)]


def test_runner_cells() -> None:
    ref = fmc.runner_cells(1, 1)
    assert len(ref) == 1 and ref[0][1] == "streamed_reference" and ref[0][0].repeats == 2
    for world in (16, 32):
        cells = fmc.runner_cells(world, 8)
        assert all(m == "resident" for _, m in cells)
        ctl = [c for c, _ in cells if not c.strict]
        assert len(ctl) == 1 and ctl[0].case.fault is not None
    with pytest.raises(mm.MeshError):
        fmc.runner_cells(8, 4)


# --------------------------------------------------------------------------- ledger


def _ranks(layout: mm.K31Layout, world: int, stages, repeats=1, fallback=False):
    out = []
    for lr in range(world):
        c = mm.logical_coords(layout, world, lr)
        lo, hi = stages[c.pp]
        trace = [{"layer_id": i, "fallback_used": fallback and i == lo} for i in range(lo, hi)]
        out.append({
            "coords": c.to_dict(),
            "runs": [{"repeat": r, "trace": trace} for r in range(repeats)],
            "ckpt_ledger": {"checkpoint_revision": fmc.CHECKPOINT_REVISION,
                            "token_digest": "abc", "experts_kernel": cb.EXPERT_KERNEL_ID},
        })  # fmt: skip
    return out


def test_ledger_checks_pass_and_fail() -> None:
    lay = mm.K31Layout(tp=2, pp=2, ep=4)
    stages = [[0, 48], [48, 93]]
    info = {"dp": lay.dp(16), "stages": stages}
    good = fmc.ledger_checks(lay, info, _ranks(lay, 16, stages), 16, 1)
    assert good["no_silent_layout_change"] and good["complete"] and good["fallback_free"]
    assert good["checkpoint_revision_ok"] and good["token_digest_agree"]
    # A rank that silently ran another TP size.
    silent = _ranks(lay, 16, stages)
    silent[3]["coords"]["tp"] = 2
    assert not fmc.ledger_checks(lay, info, silent, 16, 1)["no_silent_layout_change"]
    assert not fmc.ledger_checks(lay, info, _ranks(lay, 16, stages, fallback=True), 16, 1)[
        "fallback_free"
    ]
    missing = _ranks(lay, 16, [[0, 47], [48, 93]])
    assert not fmc.ledger_checks(lay, info, missing, 16, 1)["complete"]
    assert not fmc.ledger_checks(lay, info, _ranks(lay, 16, stages)[:-1], 16, 1)["complete"]


# --------------------------------------------------------------------------- bank


def test_every_chain_name_maps_into_the_inventory() -> None:
    names = {t.name for t in fmc.inventory()}
    chain = ["lm_head", "norm", "embed_tokens"]
    for i in (0, 1, 3):
        chain += [f"layers.{i}.input_layernorm", f"layers.{i}.post_attention_layernorm"]
        chain += [
            f"layers.{i}.{s}.attn_res_{k}" for s in ("attn", "mlp") for k in ("norm", "query")
        ]
    chain += [f"layers.0.self_attn.{n}" for n in (
        "q_proj", "k_proj", "v_proj", "g_proj", "o_proj", "f_a_proj", "f_b_proj", "b_proj",
        "q_conv1d", "k_conv1d", "v_conv1d", "A_log", "dt_bias", "o_norm")]  # fmt: skip
    chain += [f"layers.3.self_attn.{n}" for n in (
        "q_a_proj", "q_a_norm", "q_b_proj", "kv_a_proj", "kv_a_norm", "kv_b_proj", "g_proj",
        "o_proj", "indexer.wq_b", "indexer.wk", "indexer.k_norm", "indexer.k_norm_bias",
        "indexer.weights_proj")]  # fmt: skip
    chain += ["layers.0.mlp.gate_proj", "layers.0.mlp.up_proj", "layers.0.mlp.down_proj"]
    chain += [f"layers.1.block_sparse_moe.{n}" for n in (
        "gate", "e_score_correction_bias", "routed_latent_down", "routed_latent_up",
        "routed_expert_norm", "shared_experts.gate_proj", "shared_experts.up_proj",
        "shared_experts.down_proj")]  # fmt: skip
    for n in chain:
        assert cb.checkpoint_key(n) in names, n
    for bad in ("layers.0.self_attn.g_a_proj", "output.attn_res_norm", "layers.1.foo"):
        with pytest.raises(cb.CheckpointBankError):
            cb.checkpoint_key(bad)


class _Ctx:
    def __init__(self, rank: int, size: int) -> None:
        self.rank, self.size = rank, size

    def shard(self, total: int):
        per = total // self.size
        return self.rank * per, per


@pytest.fixture()
def fake_ckpt(tmp_path):
    from safetensors.torch import save_file

    d = tmp_path / f"Kimi-K3.1-Pro-{REV8}"
    d.mkdir()
    g = torch.Generator().manual_seed(0)
    p = fmc.PREFIX + "layers.0.self_attn."
    a_log = torch.zeros(128)
    a_log[:96] = torch.randn(96, generator=g)
    t = {
        p + "q_proj.weight": torch.randn(64, 32, generator=g).to(torch.bfloat16),
        p + "o_proj.weight": torch.randn(32, 64, generator=g).to(torch.bfloat16),
        p + "q_conv1d.weight": torch.randn(64, 1, 4, generator=g),
        p + "A_log": a_log,
    }
    save_file(t, str(d / "model-00001-of-000001.safetensors"))
    return d, t


def test_bank_slices(fake_ckpt) -> None:
    d, t = fake_ckpt
    bank = cb.CheckpointWeightBank(cb.CheckpointReader(str(d)), torch.device("cpu"))
    p = fmc.PREFIX + "layers.0.self_attn."
    q = bank.rows("layers.0.self_attn.q_proj", 64, 32, _Ctx(1, 4), unit=8)
    assert torch.equal(q, t[p + "q_proj.weight"][16:32])
    o = bank.cols("layers.0.self_attn.o_proj", 32, 64, _Ctx(3, 4))
    assert torch.equal(o, t[p + "o_proj.weight"][:, 48:64])
    conv = bank.rows("layers.0.self_attn.q_conv1d", 64, 4, _Ctx(0, 2), unit=8)
    assert conv.shape == (32, 4) and torch.equal(conv, t[p + "q_conv1d.weight"][:32, 0])
    assert torch.equal(bank.vector("layers.0.self_attn.A_log", 96), t[p + "A_log"][:96])
    with pytest.raises(cb.CheckpointBankError, match="shape_mismatch"):
        bank.full("layers.0.self_attn.q_proj", 64, 31)
    assert bank.ledger()["slices"] == 4 and not bank.ledger()["streamed"]


def test_bank_refuses_bad_a_log_and_unpinned_dir(fake_ckpt, tmp_path) -> None:
    from safetensors.torch import save_file

    d, t = fake_ckpt
    key = fmc.PREFIX + "layers.0.self_attn.A_log"
    bad = dict(t)
    bad[key] = torch.ones(128)
    save_file(bad, str(d / "model-00001-of-000001.safetensors"))
    bank = cb.CheckpointWeightBank(cb.CheckpointReader(str(d)), torch.device("cpu"))
    with pytest.raises(cb.CheckpointBankError, match="a_log_padding"):
        bank.vector("layers.0.self_attn.A_log", 96)
    other = tmp_path / "Kimi-K3.1-Pro-other"
    other.mkdir()
    with pytest.raises(cb.CheckpointBankError, match="revision_unknown"):
        cb.CheckpointReader(str(other))
    (other / ".revision").write_text("0" * 40)
    with pytest.raises(cb.CheckpointBankError, match="wrong_revision"):
        cb.CheckpointReader(str(other))


def test_bank_budget_streams_past_budget(fake_ckpt) -> None:
    d, _ = fake_ckpt
    bank = cb.CheckpointWeightBank(cb.CheckpointReader(str(d)), torch.device("cpu"),
                                   budget_bytes=64 * 32 * 2)  # fmt: skip
    bank.full("layers.0.self_attn.q_proj", 64, 32)
    bank.full("layers.0.self_attn.o_proj", 32, 64)
    bank.full("layers.0.self_attn.o_proj", 32, 64)  # not cached: read again
    led = bank.ledger()
    assert led["slices"] == 3 and led["cached_bytes"] == 64 * 32 * 2 and led["streamed"]


# --------------------------------------------------------------------------- GPU


def _cuda_ext() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from rl_engine.backends.extension import _C

        return hasattr(_C, "k31_grouped_expert_lora_down")
    except Exception:
        return False


@pytest.mark.skipif(not _cuda_ext(), reason="needs CUDA and the rl_engine extension")
def test_chunked_checkpoint_experts_bitwise_equal_reference(tmp_path) -> None:
    from safetensors.torch import save_file

    from rl_engine.models.kimi_k31.moe_ep import K31ReferenceExperts
    from rl_engine.moe.mx_format import mx_quantize

    cfg = fmc.K31TextConfig()
    d = tmp_path / f"Kimi-K3.1-Pro-{REV8}"
    d.mkdir()
    g = torch.Generator().manual_seed(1)
    tensors, n_exp, layer = {}, 5, 1
    for e in range(n_exp):
        for w, (rows, cols) in (("w1", (cfg.moe_inter, cfg.latent)),
                                ("w3", (cfg.moe_inter, cfg.latent)),
                                ("w2", (cfg.latent, cfg.moe_inter))):  # fmt: skip
            mx = mx_quantize(torch.randn(rows, cols, generator=g) * 0.02, "e2m1")
            keys = cb.expert_keys(layer, e)
            tensors[keys[f"{w}.packed"]] = mx.codes.contiguous()
            tensors[keys[f"{w}.scale"]] = mx.scales.contiguous()
    save_file(tensors, str(d / "model-00001-of-000001.safetensors"))
    reader = cb.CheckpointReader(str(d))
    dev = torch.device("cuda")
    chunked = cb.CheckpointExperts(reader, layer, 0, n_exp, dev, resident=False, chunk=2)
    w1, w2 = chunked._chunk_weights(0, n_exp)
    ref = K31ReferenceExperts(range(n_exp), latent=cfg.latent, ffn=cfg.moe_inter, seed=0,
                              device=dev, backward=False, weights=(w1, w2))  # fmt: skip
    m = 37
    ids = torch.sort(torch.randint(0, n_exp, (m,), generator=g)).values.to(torch.int32).to(dev)
    x = (torch.randn(m, cfg.latent, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    p_s = torch.rand(m, generator=g).to(dev)
    want, _ = ref.forward(x, ids, p_s)
    got, _ = chunked.forward(x, ids, p_s)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert chunked.dequantized_chunks >= 2


@pytest.mark.skipif(
    not os.environ.get("K31_CHECKPOINT_DIR"), reason="set K31_CHECKPOINT_DIR to the release"
)
def test_released_headers_match_inventory() -> None:
    headers = fmc.read_headers(os.environ["K31_CHECKPOINT_DIR"])
    rep = fmc.compare_with_headers(
        headers, complete=bool(os.environ.get("K31_CHECKPOINT_COMPLETE"))
    )
    assert rep["ok"], rep["mismatched"][:3] or rep["unexpected_text_tensors"][:3]
