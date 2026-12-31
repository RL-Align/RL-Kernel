# rl_engine/_C_npu.pyi
# Type stub for the compiled Ascend C (CANN) extension module.
# Built only when KERNEL_ALIGN_FORCE_ASCEND=1 on a machine with CANN + torch_npu.
import torch

def swiglu_forward(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor: ...
def swiglu_backward(
    grad_out: torch.Tensor, gate: torch.Tensor, up: torch.Tensor
) -> list[torch.Tensor]: ...
def silu_forward(x: torch.Tensor) -> torch.Tensor: ...
def silu_backward(grad_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor: ...
def grpo_grad_ascend(
    logits: torch.Tensor, target: torch.Tensor, metadata: torch.Tensor, chunk_rows: int
) -> torch.Tensor: ...
def grpo_stats_ascend(
    logits: torch.Tensor, target: torch.Tensor, chunk_rows: int = 48
) -> torch.Tensor: ...
def batch_invariant_logp_ascend(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
) -> list[torch.Tensor]: ...
def logprob_backward_ascend(
    logits: torch.Tensor,
    target: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    ignore_index: int,
    require_target_range: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor: ...
def rope_apply_ascend(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    sin_sign: float,
) -> torch.Tensor: ...
def deterministic_paged_decode_ascend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    schedule: torch.Tensor,
    scale: float,
    bnsd: bool,
) -> torch.Tensor: ...
def deterministic_attention_ascend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    scale: float,
    key_padding_mask: torch.Tensor | None = None,
    outFp32: bool = False,
) -> list[torch.Tensor]: ...
def deterministic_attention_backward_ascend(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    scale: float,
    key_padding_mask: torch.Tensor | None = None,
) -> list[torch.Tensor]: ...
def prefix_shared_attention_ascend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor: ...
def deterministic_collective_create(
    staging: torch.Tensor,
    world_size: int,
    rank: int,
) -> int: ...
def deterministic_collective_destroy(handle: int) -> None: ...
def deterministic_collective_stage(handle: int, input: torch.Tensor) -> None: ...
def deterministic_collective_reduce(
    handle: int,
    gathered: torch.Tensor,
    output: torch.Tensor,
    slice_offset: int,
) -> None: ...
def rmsnorm_ascend(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
) -> torch.Tensor: ...
def rmsnorm_ascend_forward_fused(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> list[torch.Tensor]: ...
def rmsnorm_ascend_backward_fused(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
) -> list[torch.Tensor]: ...
def rmsnorm_ascend_backward(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
) -> list[torch.Tensor]: ...
def embedding_ascend(
    token_ids: torch.Tensor,
    weight: torch.Tensor,
    output_fp32: bool,
) -> torch.Tensor: ...
def fused_logp_ascend(
    logits: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor: ...
def fused_logp_ascend_with_lse(
    logits: torch.Tensor,
    target: torch.Tensor,
) -> list[torch.Tensor]: ...
def lm_head_ascend(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    output_fp32: bool,
) -> torch.Tensor: ...
def fused_linear_logp_ascend_tiles(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    target: torch.Tensor,
    inverse_temperature: torch.Tensor | None,
    ranges: torch.Tensor,
) -> torch.Tensor: ...
def fused_linear_logp_ascend_stats(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    target: torch.Tensor,
    inverse_temperature: torch.Tensor | None,
) -> torch.Tensor: ...
def fused_linear_logp_ascend(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    target: torch.Tensor,
) -> torch.Tensor: ...
def det_gemm_ascend_fwd(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor: ...
def det_gemm_ascend_fwd_rhs_transposed(
    a: torch.Tensor,
    bt: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor: ...
def det_gemm_ascend_fwd_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor: ...
def det_gemm_ascend_da(
    dc: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor: ...
def det_gemm_ascend_db(
    a: torch.Tensor,
    dc: torch.Tensor,
) -> torch.Tensor: ...
def det_gemm_ascend_db_transposed(
    a: torch.Tensor,
    dc: torch.Tensor,
) -> torch.Tensor: ...
def det_gemm_rowwise_ascend_fwd_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    rhs_transposed: bool = False,
) -> torch.Tensor: ...
def reduce_rows_fp32_left_fold(rows: torch.Tensor) -> torch.Tensor: ...
