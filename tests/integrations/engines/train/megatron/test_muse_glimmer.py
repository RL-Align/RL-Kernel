# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from rl_engine.integrations.engines.train.megatron.muse_glimmer import packed_rows
from rl_engine.integrations.engines.train.megatron.muse_weights import (
    PADDED,
    PREFIX,
    partition,
    split_fc1,
    split_qkvg,
)
from rl_engine.models.muse_glimmer.workload import text_weight_schema


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_shards(tp):
    schema = text_weight_schema()
    assert len(schema) == 627
    for name, shape in schema.items():
        slices = [partition(name, shape, r, tp) for r in range(tp)]
        if len(shape) == 1:
            assert all(s == shape for _, s in slices)
            continue
        axis = int(name.endswith(("o_proj.weight", "down_proj.weight")))
        widths = [s[axis] for _, s in slices]
        if name in (PREFIX + "embed_tokens.weight", "lm_head.weight"):
            assert sum(widths) == PADDED
            assert slices[-1][0][0].stop == 202048
        elif name.endswith(("k_proj.weight", "v_proj.weight")):
            assert widths[0] == 256 // min(tp, 2)
            assert [sel[0].start for sel, _ in slices] == [128 * (r * 2 // tp) for r in range(tp)]
        else:
            assert sum(widths) == shape[axis]
            assert [sel[axis].start for sel, _ in slices] == [r * widths[0] for r in range(tp)]


@pytest.mark.parametrize("groups", [1, 2])
def test_bridge_projection_order_and_gradient(groups):
    # Each complete MCore attention group splits as [Q, gate, K, V].
    packed = torch.arange(groups * 34 * 2 * 3).reshape(-1, 3).float().requires_grad_()
    reference = packed.detach().view(groups, -1, 3).split((32, 32, 2, 2), dim=1)
    q, g, k, v = (w.reshape(-1, 3) for w in reference)
    outputs = split_qkvg(packed, groups=groups, head_dim=2)
    assert all(torch.equal(a, b) for a, b in zip(outputs, (q, k, v, g), strict=True))
    sum((i + 1) * x.sum() for i, x in enumerate(outputs)).backward()
    assert packed.grad[::2, 0].tolist() == ([1] * 16 + [4] * 16 + [2, 3]) * groups
    gate, up = split_fc1(torch.cat((q, g)))
    assert torch.equal(gate, q) and torch.equal(up, g)
    with pytest.raises(ValueError):
        split_qkvg(packed[:11], groups=1, head_dim=2)
    with pytest.raises(ValueError):
        split_fc1(packed[:11])


def test_upstream_bridge_round_trip():
    from types import SimpleNamespace

    bridge = pytest.importorskip("megatron.bridge.models.muse_glimmer.muse_glimmer_bridge")
    from megatron.bridge.models.conversion.param_mapping import merge_qkv_weights

    config = SimpleNamespace(
        hidden_size=3,
        num_attention_heads=32,
        num_query_groups=2,
        kv_channels=128,
        attention_output_gate=True,
    )
    q, k, v, gate = [
        torch.arange(n * 128 * 3).view(-1, 3) + i * 20000 for i, n in enumerate((32, 2, 2, 32))
    ]
    combined = bridge.MuseGlimmerQKVGMapping._combine_query_and_gate(config, q, gate)
    packed = merge_qkv_weights(config, combined, k, v)
    for tp in (1, 2):
        for rank, shard in enumerate(packed.chunk(tp)):
            parts = split_qkvg(shard, groups=2 // tp)
            for actual, expected in zip(parts, (q, k, v, gate), strict=True):
                assert torch.equal(actual, expected.chunk(tp)[rank])


@pytest.mark.parametrize("length", [2047, 2048, 2049])
def test_pack_never_predicts_across_samples(length):
    from types import SimpleNamespace

    ids = torch.arange(length + 3)[None]
    offsets = torch.tensor([0, length, length + 3], dtype=torch.int32)
    meta = SimpleNamespace(cu_seqlens_q=offsets, cu_seqlens_kv=offsets)
    _, longest, pos, targets = packed_rows(ids, meta)
    assert longest == length
    assert pos[-4:].tolist() == [length - 1, 0, 1, 2]
    assert targets[-4:].tolist() == [0, length + 1, length + 2, 0]
    with pytest.raises(ValueError, match="absolute"):
        packed_rows(ids, meta, ids)
    meta.cu_seqlens_kv = offsets + 1
    with pytest.raises(ValueError, match="asymmetric"):
        packed_rows(ids, meta)


@pytest.mark.parametrize("token", [-1, 200091, 200092, 202048])
def test_reject_non_text_tokens(token):
    with pytest.raises(ValueError, match="text tokens"):
        packed_rows(torch.tensor([[1, token]]), None)


def test_split_before_optimizer():
    from torch import nn

    from rl_engine.integrations.engines.train.megatron.muse_weights import separate_projections

    model = nn.Module()
    model.decoder = nn.Module()
    layer = nn.Module()
    model.decoder.layers = nn.ModuleList([layer])
    layer.self_attention, layer.mlp = nn.Module(), nn.Module()
    layer.self_attention.linear_qkv = nn.Linear(6656, 4352, device="meta", bias=False)
    layer.mlp.linear_fc1 = nn.Linear(6656, 19968, device="meta", bias=False)
    with pytest.raises(ValueError, match="cut GQA"):
        separate_projections(model, 0, 4, preserve=True)
    separate_projections(model, 0, 2, preserve=True)
    assert not hasattr(layer.self_attention, "linear_qkv")
    assert not hasattr(layer.mlp, "linear_fc1")
    assert layer.self_attention.q_proj.weight.shape == (2048, 6656)
    assert layer.self_attention.k_proj.weight.shape == (128, 6656)
    assert layer.mlp.up_proj.weight.shape == (9984, 6656)
    assert len(set(model.parameters())) == 6
    assert all(p.tensor_model_parallel and p.partition_dim == 0 for p in model.parameters())


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("limit", [1.0, 10000.0])
def test_kv_replica_clipping(monkeypatch, tp, limit):
    """Model Megatron's norm filter and compare every SGD update with unsharded PyTorch."""
    from torch import nn

    from rl_engine.integrations.engines.train.megatron import muse_weights as mw
    from rl_engine.models.muse_glimmer.workload import OFFICIAL_FINGERPRINT

    cfg = dict(OFFICIAL_FINGERPRINT, num_hidden_layers=1, hidden_size=2, intermediate_size=16)
    schema = text_weight_schema(cfg)
    monkeypatch.setattr(mw, "text_weight_schema", lambda: schema)
    reference, shards = {}, []
    for rank in range(tp):
        model = nn.Module()
        model.decoder = nn.Module()
        layer = nn.Module()
        model.decoder.layers = nn.ModuleList([layer])
        layer.self_attention, layer.mlp = nn.Module(), nn.Module()
        layer.self_attention.linear_qkv = nn.Linear(2, 1, bias=False)
        layer.mlp.linear_fc1 = nn.Linear(2, 1, bias=False)
        mw.separate_projections(model, rank, tp)
        for name, p in layer.named_parameters():
            key = PREFIX + "layers.0." + name.replace("self_attention.", "self_attn.")
            if rank == 0:
                full = reference[key] = nn.Parameter(torch.zeros(schema[key]))
                # Different gradients for the two KV heads make a missing head observable.
                full.grad = torch.arange(full.numel()).view_as(full).float() % 7 + 1
            full = reference[key]
            is_kv = name in ("self_attention.k_proj.weight", "self_attention.v_proj.weight")
            parts = min(tp, 2) if is_kv else tp
            owner = rank * parts // tp
            assert p.tensor_model_parallel and p.partition_dim == 0
            assert p.requires_grad and getattr(p, "allreduce", True)
            assert not getattr(p, "shared_embedding", False)
            p.detach().zero_()
            p.grad = full.grad.chunk(parts)[owner].clone()
            shards.append((p, full, parts, owner, rank))

    # Dense TP shards all participate in the update. Only unique shards enter the norm.
    norm_sq = sum(p.grad.square().sum() for p, *_ in shards if not getattr(p, "shared", False))
    expected = torch.nn.utils.clip_grad_norm_(list(reference.values()), limit)
    torch.testing.assert_close(norm_sq.sqrt(), expected)
    scale = min(1.0, limit / (norm_sq.sqrt().item() + 1e-6))
    assert (scale < 1.0) == (limit == 1.0)
    for p, *_ in shards:
        p.grad.mul_(scale)
    torch.optim.SGD([p for p, *_ in shards], lr=0.25).step()
    torch.optim.SGD(reference.values(), lr=0.25).step()
    for p, full, parts, owner, rank in shards:
        assert getattr(p, "shared", False) == (rank % (tp // parts) != 0)
        torch.testing.assert_close(p.grad, full.grad.chunk(parts)[owner])
        torch.testing.assert_close(p, full.chunk(parts)[owner])


def test_load_preserves_parameters_and_norm_bits(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace as NS

    from rl_engine.integrations.engines.train.megatron import muse_weights as mw

    st = pytest.importorskip("safetensors.torch")
    model = torch.nn.Module()
    model.decoder = NS(layers=[])
    model._muse_runtime = NS(rank=1, tp=2, checkpoint=None)
    model.norm = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    model.head = torch.nn.Parameter(torch.ones(101376, 2, dtype=torch.bfloat16))
    weights = {PREFIX + "norm.weight": model.norm, "lm_head.weight": model.head}
    pinned = torch.tensor([0.02, 0.1], dtype=torch.bfloat16)
    assert not torch.equal(pinned, (pinned - 1) + 1)
    data = {
        PREFIX + "norm.weight": pinned,
        "lm_head.weight": torch.arange(202048 * 2, dtype=torch.float32).reshape(-1, 2).bfloat16(),
    }
    st.save_file(data, str(tmp_path / "part.safetensors"))
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["MuseGlimmerForConditionalGeneration"]})
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(data, "part.safetensors")})
    )
    monkeypatch.setattr(mw, "logical_weights", lambda m: weights)
    monkeypatch.setattr(
        mw, "text_weight_schema", lambda: {k: tuple(v.shape) for k, v in data.items()}
    )

    def verify(path, *, verify_shard_sha256):
        assert verify_shard_sha256 and path == tmp_path
        return NS(revision="fixture")

    monkeypatch.setattr(mw, "verify_checkpoint", verify)
    before = list(model.parameters())
    mw.load_text_weights(model, tmp_path)
    assert all(a is b for a, b in zip(before, model.parameters(), strict=True))
    assert torch.equal(model.norm, pinned)
    assert torch.equal(model.head[:-704], data["lm_head.weight"][101376:])
    assert not model.head[-704:].count_nonzero()
    assert model._muse_runtime.checkpoint == "fixture"
    model.decoder.layers = [NS(self_attention=NS(linear_qkv=object()))]
    with pytest.raises(ValueError, match="fused projection"):
        mw.load_text_weights(model, tmp_path)
    assert model._muse_runtime.checkpoint is None


def test_embedding_and_final_norm_are_not_centered():
    from rl_engine.integrations.engines.train.megatron.muse_glimmer import MuseRuntime, _norm

    # Exact row RMS makes an added sqrt(hidden) or a spurious +1 easy to detect.
    weight = torch.tensor([1.0, -1.0] * 3328, dtype=torch.bfloat16).repeat(3, 1).requires_grad_()
    runtime = MuseRuntime.__new__(MuseRuntime)
    runtime.rank, runtime.comm = 0, None
    x = runtime.embedding(torch.tensor([[1, 2, 1]]), weight)
    assert torch.equal(x, weight[[1, 2, 1]])
    scale = torch.full((6656,), 0.5, dtype=torch.bfloat16, requires_grad=True)
    final = _norm(x, scale, final=True)
    assert torch.equal(final, x * 0.5)
    assert torch.equal(_norm(x, scale), x * 1.5)
    final.sum().backward()
    assert not weight.grad[0].count_nonzero()
    assert torch.equal(weight.grad[1], weight.grad[2] * 2)
    assert torch.equal(scale.grad, x.float().sum(0).bfloat16())


def test_packed_collective_capacity(monkeypatch):
    from dataclasses import dataclass
    from types import SimpleNamespace

    from rl_engine.distributed.algorithms import collectives
    from rl_engine.integrations.engines.train.megatron.muse_glimmer import MuseRuntime

    @dataclass(frozen=True)
    class Layout:
        collective: object

    requests = []

    def reserve(group, *, device, min_size_bytes):
        assert group is rt.group and device == "cuda"
        requests.append(min_size_bytes)
        return SimpleNamespace(max_size_bytes=min_size_bytes, device=device)

    monkeypatch.setattr(collectives, "collective_for_group", reserve)
    rt = MuseRuntime.__new__(MuseRuntime)
    rt.group = object()
    rt.comm = SimpleNamespace(max_size_bytes=64 << 20, device="cuda")
    old = rt.layout = Layout(rt.comm)
    rt._reserve_rows(2520)
    assert not requests
    rt._reserve_rows(2521)
    assert requests == [2521 * 6656 * 4]
    rt._reserve_rows(4096)
    rt._reserve_rows(2560)
    assert requests == [2521 * 6656 * 4, 104 << 20]
    assert rt.layout.collective is rt.comm
    assert old.collective.max_size_bytes == 64 << 20
