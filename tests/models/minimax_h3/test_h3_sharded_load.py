# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``h3_sharded_load``: a rank holds only its projection shards, the bytes the harness cuts."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.validation.models import h3_parallel_model as pm
from rl_engine.validation.models import h3_sharded_load as sl

TINY = dict(
    num_attention_heads=4,
    attention_head_dim=128,  # inner width 512: 8 units of 64 (the GEMM K tile) for row-parallel
    hidden_size=256,
    num_layers=2,
    num_refiner_layers=2,
    ffn_dim=512,
    in_channels=24,
    audio_in_channels=32,
    patch_size=[1, 2, 2],
    text_dim=64,
    freq_dim=256,
    time_embed_hidden_dim=256,
    time_embed_dim=128,
    rope_freq_dim=16,
)


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_cut_shard_is_the_parallel_slicing(tp):
    gen = torch.Generator().manual_seed(tp)
    rows = torch.randn(1024, 96, generator=gen).bfloat16()
    cols = torch.randn(40, 512, generator=gen).bfloat16()
    for r in range(tp):
        assert torch.equal(
            sl.cut_shard(rows, rows.shape, "rows", tp, r), par.shard_rows(rows, tp, r)
        )
        assert torch.equal(
            sl.cut_shard(cols, cols.shape, "cols", tp, r), par.shard_cols(cols, tp, r)
        )
        first = sl.cut_shard(rows, rows.shape, "rows_first_half", tp, r)
        second = sl.cut_shard(rows, rows.shape, "rows_second_half", tp, r)
        assert torch.equal(first, par.shard_rows(rows[:512], tp, r))
        assert torch.equal(second, par.shard_rows(rows[512:], tp, r))


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_the_adaln_cut_is_the_tp_adaln_shard(tp):
    """``adaln_rows`` cuts the rows ``tp_adaln_3mod`` runs on (weight rows, bias entries)."""

    from rl_engine.backends.cuda.model_specific.minimax_h3.tp_adaln_projection import (
        shard_adaln_projection,
    )

    gen = torch.Generator().manual_seed(tp)
    weight = torch.randn(18 * 256, 32, generator=gen).bfloat16()  # 3 x 6 x H, H = 256
    bias = torch.randn(18 * 256, generator=gen).bfloat16()
    pieces = []
    for r in range(tp):
        w_shard, b_shard = shard_adaln_projection(weight, bias, tp, r)
        assert torch.equal(sl.cut_shard(weight, tuple(weight.shape), "adaln_rows", tp, r), w_shard)
        assert torch.equal(sl.cut_shard(bias, tuple(bias.shape), "adaln_rows", tp, r), b_shard)
        pieces.append(w_shard)
    assert torch.equal(torch.cat(pieces), weight)  # every row once, in rank order
    with pytest.raises(ValueError, match="chunk boundaries"):  # 18 x 8 rows: not 64 per rank
        sl.cut_shard(torch.zeros(144, 4), (144, 4), "adaln_rows", 2, 0)


def test_cut_shard_refuses_what_the_harness_refuses():
    with pytest.raises(ValueError):
        sl.cut_shard(torch.zeros(12, 4), (12, 4), "rows", 2, 0)  # 12 rows are not 8 units
    with pytest.raises(ValueError):
        sl.cut_shard(torch.zeros(4, 96), (4, 96), "cols", 2, 0)  # K unit 12 is not a K tile
    for how in ("rows_first_half", "rows_second_half"):  # an odd fused weight has no halves
        with pytest.raises(ValueError, match="no equal halves"):
            sl.cut_shard(torch.zeros(1025, 96), (1025, 96), how, 1, 0)
    with pytest.raises(ValueError):
        sl.cut_shard(torch.zeros(8, 8), (8, 8), "sideways", 1, 0)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    diffusers = pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")  # the loader and from_pretrained both use it
    model_cls = diffusers.MiniMaxH3Transformer3DModel
    torch.manual_seed(0)
    model = model_cls(**TINY).to(torch.bfloat16)
    for name in model_cls._keep_in_fp32_modules:  # stored as the release stores them
        module = getattr(model, name, None)
        if module is not None:
            module.float()
    root = tmp_path_factory.mktemp("tiny_h3")
    model.save_pretrained(root, safe_serialization=True, max_shard_size="400KB")
    assert (root / sl.INDEX).exists(), "the tiny checkpoint must be sharded like the release"
    reference = model_cls.from_pretrained(root, torch_dtype=torch.bfloat16)
    return root, reference


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_loader_matches_from_pretrained(tiny_checkpoint, tp):
    from rl_engine.backends.cuda.model_specific.minimax_h3.tp_adaln_projection import (
        shard_adaln_projection,
    )

    root, reference = tiny_checkpoint
    ref = dict(reference.named_parameters())
    for r in range(tp):
        model = sl.load_sharded_model(root, tp, r, "cpu")
        for name, p in model.named_parameters():
            local = ".".join(name.split(".")[2:])
            if name.startswith(sl.BLOCKS + ".") and local in sl.UNLOADED:
                assert p.is_meta, name
                continue
            assert p.dtype == ref[name].dtype and torch.equal(p, ref[name]), name
        bufs, ref_bufs = dict(model.named_buffers()), dict(reference.named_buffers())
        assert bufs.keys() == ref_bufs.keys()
        for name, buf in bufs.items():
            assert not buf.is_meta, name
            assert buf.dtype == ref_bufs[name].dtype and torch.equal(buf, ref_bufs[name]), name
        for i, block in enumerate(model.transformer_blocks):
            stored = getattr(block, pm.SHARDS_ATTR)
            assert (stored["tp"], stored["tp_rank"]) == (tp, r)
            full = {
                n[len(f"{sl.BLOCKS}.{i}.") :]: p
                for n, p in ref.items()
                if n.startswith(f"{sl.BLOCKS}.{i}.")
            }
            fused = full["ff.net.0.proj.weight"]
            half = fused.shape[0] // 2
            expected = {
                **{
                    f"attn.to_{n}.weight": par.shard_rows(full[f"attn.to_{n}.weight"], tp, r)
                    for n in "qkv"
                },
                "attn.to_out.0.weight": par.shard_cols(full["attn.to_out.0.weight"], tp, r),
                "ff.hidden": par.shard_rows(fused[:half], tp, r),
                "ff.gate": par.shard_rows(fused[half:], tp, r),
                "ff.net.2.weight": par.shard_cols(full["ff.net.2.weight"], tp, r),
                **dict(
                    zip(
                        ("adaln_proj.linear.weight", "adaln_proj.linear.bias"),
                        shard_adaln_projection(
                            full["adaln_proj.linear.weight"], full["adaln_proj.linear.bias"], tp, r
                        ),
                    )
                ),
            }
            assert set(stored["tensors"]) == set(expected)
            for name, shard in stored["tensors"].items():
                assert shard.dtype == expected[name].dtype and torch.equal(shard, expected[name]), (
                    i,
                    name,
                )


def test_a_sharded_model_does_not_run_outside_the_grid(tiny_checkpoint):
    """Its projection weights are on ``meta``, where ``F.linear`` returns a tensor of no values."""

    root, _ = tiny_checkpoint
    model = sl.load_sharded_model(root, 2, 0, "cpu")
    block = model.transformer_blocks[0]
    x = torch.zeros(1, 4, TINY["hidden_size"], dtype=torch.bfloat16)
    for module in (block.attn.to_q, block.attn.to_out[0], block.ff.net[0].proj, block.ff.net[2]):
        with pytest.raises(RuntimeError, match="parallel_model_execution"):
            module(x)  # refused before any shape check
    temb = torch.zeros(1, TINY["time_embed_dim"], dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="parallel_model_execution"):
        block.adaln_proj.linear(temb)  # the AdaLN projection is stored as rows too
    assert len(block.adaln_proj.linear._forward_pre_hooks) == 1  # weight and bias: one hook


def test_the_adaln_projection_is_not_held_in_full(tiny_checkpoint):
    """Every block's ``adaln_proj.linear`` stays on ``meta``; a rank holds 1/tp of its rows."""

    root, reference = tiny_checkpoint
    full = reference.transformer_blocks[0].adaln_proj.linear.weight
    for tp in (1, 2, 4):
        model = sl.load_sharded_model(root, tp, tp - 1, "cpu")
        for block in model.transformer_blocks:
            assert block.adaln_proj.linear.weight.is_meta and block.adaln_proj.linear.bias.is_meta
            stored = getattr(block, pm.SHARDS_ATTR)["tensors"]["adaln_proj.linear.weight"]
            assert stored.shape == (full.shape[0] // tp, full.shape[1])


def test_a_projection_of_the_wrong_shape_is_refused(tiny_checkpoint, tmp_path):
    """The shards are cut from the stored tensor, so its shape must be the model's."""

    import json
    import shutil

    from safetensors.torch import load_file, save_file

    root, _ = tiny_checkpoint
    bad = tmp_path / "bad"
    shutil.copytree(root, bad)
    name = "transformer_blocks.0.attn.to_q.weight"
    file = json.loads((bad / sl.INDEX).read_text())["weight_map"][name]
    tensors = load_file(str(bad / file))
    tensors[name] = tensors[name][:-2].clone()  # two rows short, still divisible by tp=2
    save_file(tensors, str(bad / file), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="to_q.weight: checkpoint shape"):
        sl.load_sharded_model(bad, 2, 0, "cpu")


@pytest.mark.parametrize("pp", [1, 2])
def test_the_stages_of_a_pipeline_load_the_whole_model_once(tiny_checkpoint, pp):
    """Each stage holds its own parameters and shards only; together they are the unsplit load."""
    from rl_engine.validation.models import h3_pipeline as pipe

    root, reference = tiny_checkpoint
    ref, seen = dict(reference.named_parameters()), set()
    whole = sl.load_sharded_model(root, 2, 1, "cpu")
    for s in range(pp):
        stage = pipe.StageSpec.make(TINY["num_layers"], pp, s)
        model = sl.load_sharded_model(root, 2, 1, "cpu", stage=stage)
        for name, p in model.named_parameters():
            local = ".".join(name.split(".")[2:])
            if name.startswith(sl.BLOCKS + ".") and local in sl.UNLOADED:
                assert p.is_meta, name
            elif stage.owns_parameter(name):
                assert torch.equal(p, ref[name]), name
                assert name not in seen, name
                seen.add(name)
            else:
                assert p.is_meta, name
        for i, block in enumerate(model.transformer_blocks):
            if not stage.owns_block(i):
                assert pm.SHARDS_ATTR not in block.__dict__
                continue
            mine = getattr(block, pm.SHARDS_ATTR)["tensors"]
            for name, t in getattr(whole.transformer_blocks[i], pm.SHARDS_ATTR)["tensors"].items():
                assert torch.equal(mine[name], t)
        assert torch.equal(model.rope.inv_freq, reference.rope.inv_freq)  # on every stage
    expected = {
        n
        for n in ref
        if not (n.startswith(sl.BLOCKS + ".") and ".".join(n.split(".")[2:]) in sl.UNLOADED)
    }
    assert seen == expected


def test_a_module_of_another_stage_raises_when_called(tiny_checkpoint):
    """Its parameters are on ``meta``: running it would return a tensor without values."""
    from rl_engine.validation.models import h3_pipeline as pipe

    root, _ = tiny_checkpoint
    first, last = (
        sl.load_sharded_model(root, 1, 0, "cpu", stage=pipe.StageSpec.make(2, 2, s)) for s in (0, 1)
    )
    x = torch.zeros(1, 4, TINY["hidden_size"])
    calls = [
        lambda: first.proj_out(x),
        lambda: first.norm_out(x, torch.zeros(1, 128), torch.zeros(4, dtype=torch.long)),
        lambda: first.transformer_blocks[1](x, None, None, None),
        lambda: first.transformer_blocks[1].norm1(x),
        lambda: last.time_embedder(torch.zeros(1, 256)),
        lambda: last.time_embedder.linear_1(torch.zeros(1, 256)),
        lambda: last.token_refiner(x),
        lambda: last.proj_in(torch.zeros(1, 4, 96)),
    ]
    for call in calls:
        with pytest.raises(RuntimeError, match="another pipeline stage"):
            call()
    # owned modules, and the parameter-free ones every stage runs, are untouched
    assert first.proj_in(torch.zeros(1, 4, 96)).shape == (1, 4, TINY["hidden_size"])
    assert last.rope(torch.zeros(4, 3))[0].shape[0] == 4
