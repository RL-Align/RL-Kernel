import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA required",
)


# Per-rank FFN shapes at TP4: (hidden, intermediate shard). Qwen3-8B and Qwen3-32B.
_TP4_FFN_SHAPES = [(4096, 3072), (5120, 6400)]


@pytest.mark.parametrize("batch", [1, 4, 64, 257])
@pytest.mark.parametrize("chunks", [2, 4, 8])
@pytest.mark.parametrize(("hidden", "inter"), _TP4_FFN_SHAPES)
def test_fused_columns_preserve_canonical_ffn_bits(batch, chunks, hidden, inter, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "cublaslt_nosplitk")
    from rl_engine.backends.cuda.ffn.ffn import (
        _qwen3_ffn_canonical_columns,
        _qwen3_ffn_packed_inference,
    )

    torch.manual_seed(batch + chunks)
    x = torch.randn(batch, hidden, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(2 * inter, hidden, dtype=torch.bfloat16, device="cuda")
    down = torch.randn(hidden, inter, dtype=torch.bfloat16, device="cuda")
    width = inter // chunks
    parts = [
        _qwen3_ffn_packed_inference(
            x,
            torch.cat(
                (
                    weight[i * width : (i + 1) * width],
                    weight[inter + i * width : inter + (i + 1) * width],
                )
            ),
            down[:, i * width : (i + 1) * width].contiguous(),
        )
        for i in range(chunks)
    ]
    while len(parts) > 1:
        parts = [parts[i] + parts[i + 1] for i in range(0, len(parts), 2)]
    result = _qwen3_ffn_canonical_columns(x, weight, down, chunks)
    assert torch.equal(result.view(torch.int16), parts[0].view(torch.int16))
