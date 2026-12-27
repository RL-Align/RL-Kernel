# rl_engine/_C.pyi
# This file is a type stub for the compiled C++ extension module.
import torch

def deterministic_collective_ipc_meta(
    tensor: torch.Tensor,
) -> tuple[list[int], int]: ...
def deterministic_collective_create(
    staging: torch.Tensor,
    handles: list[list[int]],
    offsets: list[int],
    rank: int,
) -> int: ...
def deterministic_collective_destroy(handle: int) -> None: ...
def deterministic_collective_stage(handle: int, input: torch.Tensor) -> None: ...
def deterministic_collective_all_reduce(handle: int, output: torch.Tensor) -> None: ...
def deterministic_collective_prepare_staged(handle: int, input: torch.Tensor) -> None: ...
def deterministic_collective_all_reduce_staged(
    handle: int, input: torch.Tensor, output: torch.Tensor
) -> None: ...
def deterministic_collective_all_reduce_fused(
    handle: int, input: torch.Tensor, output: torch.Tensor
) -> None: ...
def deterministic_collective_reduce_scatter(handle: int, output: torch.Tensor) -> None: ...
def deterministic_collective_all_gather(handle: int, output: torch.Tensor) -> None: ...
def deterministic_collective_all_gather_fused(
    handle: int, input: torch.Tensor, output: torch.Tensor
) -> None: ...
def deterministic_collective_all_gather_many(
    handle: int, inputs: list[torch.Tensor], outputs: list[torch.Tensor]
) -> None: ...
def deterministic_collective_rocm_all_reduce(
    rank_inputs: torch.Tensor,
    output: torch.Tensor,
) -> None: ...
def deterministic_collective_rocm_reduce_scatter(
    rank_inputs: torch.Tensor,
    output: torch.Tensor,
) -> None: ...
def fused_logp(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor: ...
def fused_logp_sm90(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor: ...
def batch_invariant_logp_sm90(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
) -> list[torch.Tensor]: ...
def fused_linear_logp_sm90(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    bias: torch.Tensor | None,
) -> list[torch.Tensor]: ...
def fused_linear_logp_sm90_global_target(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    bias: torch.Tensor | None,
    vocab_start_index: int,
) -> list[torch.Tensor]: ...
def fused_linear_logp_sm90_backward(
    grad_logp: torch.Tensor,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    lse: torch.Tensor,
    bias: torch.Tensor | None,
    vocab_start_index: int,
    compute_grad_hidden: bool,
    compute_grad_weight: bool,
    compute_grad_bias: bool,
    use_global_lse: bool,
) -> list[torch.Tensor]: ...
def linear_logp_probs_bf16_forward(
    logits: torch.Tensor,
    target: torch.Tensor,
    vocab_start_index: int,
) -> list[torch.Tensor]: ...
def linear_logp_bf16_forward(
    logits: torch.Tensor,
    target: torch.Tensor,
    vocab_start_index: int,
) -> list[torch.Tensor]: ...
def linear_logp_local_probs_bf16_forward(
    logits: torch.Tensor,
    target: torch.Tensor,
    vocab_start_index: int,
) -> list[torch.Tensor]: ...
def linear_logp_local_bf16_forward(
    logits: torch.Tensor,
    target: torch.Tensor,
    vocab_start_index: int,
) -> list[torch.Tensor]: ...
def linear_logp_probs_bf16_to_dlogits_(
    probs: torch.Tensor,
    target: torch.Tensor,
    grad_logp: torch.Tensor,
    vocab_start_index: int,
) -> torch.Tensor: ...
def linear_logp_local_probs_bf16_to_dlogits_(
    probs: torch.Tensor,
    target: torch.Tensor,
    grad_logp: torch.Tensor,
    local_lse: torch.Tensor,
    global_lse: torch.Tensor,
    vocab_start_index: int,
) -> torch.Tensor: ...
def linear_logp_logits_bf16_to_dlogits(
    logits: torch.Tensor,
    dlogits: torch.Tensor,
    target: torch.Tensor,
    grad_logp: torch.Tensor,
    lse: torch.Tensor,
    vocab_start_index: int,
) -> torch.Tensor: ...
def embedding_sm90_forward(token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor: ...
def embedding_sm90_forward_fp32(token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor: ...
def lm_head_sm90_forward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor: ...
def lm_head_sm90_forward_fp32(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor: ...
def fused_logp_forward_out(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor: ...
def fused_logp_forward_fp32(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor: ...
def fused_logp_forward_indexed_out(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    row_indices: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor: ...
def fused_logp_forward_indexed_fp32(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    row_indices: torch.Tensor,
) -> torch.Tensor: ...
def fused_logp_forward_online_out(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor: ...
def fused_logp_forward_online_fp32(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor: ...
def fused_logp_forward_online_indexed_out(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    row_indices: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor: ...
def fused_logp_forward_online_indexed_fp32(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    row_indices: torch.Tensor,
) -> torch.Tensor: ...
def deterministic_logp(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor: ...
def deterministic_logp_forward_out(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor: ...
def deterministic_logp_forward_fp32(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor: ...
def deterministic_logp_forward_indexed_out(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    row_indices: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor: ...
def deterministic_logp_forward_indexed_fp32(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    row_indices: torch.Tensor,
) -> torch.Tensor: ...
def deterministic_logp_tile_stats(
    logits: torch.Tensor,
    vocab_start: int,
    real_vocab: int,
    num_tiles: int,
) -> list[torch.Tensor]: ...
def hip_deterministic_logp_tile_stats(
    logits: torch.Tensor,
    vocab_start: int,
    real_vocab: int,
    num_tiles: int,
) -> list[torch.Tensor]: ...
def hip_deterministic_logp_backward(
    logits: torch.Tensor,
    lse: torch.Tensor,
    coef_logp: torch.Tensor,
    coef_lse: torch.Tensor,
    target_local: torch.Tensor,
    vocab_start: int,
    real_vocab: int,
    has_lse_grad: bool,
) -> torch.Tensor: ...
def deterministic_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    scale: float,
    key_padding_mask: torch.Tensor | None,
) -> list[torch.Tensor]:
    """Returns [out, lse, P]."""
    ...

def deterministic_attention_backward(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    P: torch.Tensor,
    causal: bool,
    scale: float,
    key_padding_mask: torch.Tensor | None,
) -> list[torch.Tensor]: ...
def joint_attn_softmax_build_key_mapping(
    key_padding_mask: torch.Tensor,
) -> list[torch.Tensor]: ...
def joint_attn_softmax_forward(
    scores: torch.Tensor,
    logical_to_physical: torch.Tensor | None = None,
    valid_key_counts: torch.Tensor | None = None,
    rows_per_batch: int = 1,
) -> torch.Tensor: ...
def joint_attn_softmax_forward_fp32(
    scores: torch.Tensor,
    logical_to_physical: torch.Tensor | None = None,
    valid_key_counts: torch.Tensor | None = None,
    rows_per_batch: int = 1,
) -> torch.Tensor: ...
def joint_attn_softmax_forward_with_state(
    scores: torch.Tensor,
    logical_to_physical: torch.Tensor | None = None,
    valid_key_counts: torch.Tensor | None = None,
    rows_per_batch: int = 1,
) -> list[torch.Tensor]: ...
def joint_attn_softmax_backward(
    probabilities: torch.Tensor,
    grad_probabilities: torch.Tensor,
    output_bf16: bool,
    logical_to_physical: torch.Tensor | None = None,
    valid_key_counts: torch.Tensor | None = None,
    rows_per_batch: int = 1,
) -> torch.Tensor: ...
def _joint_attn_softmax_forward_trusted(
    scores: torch.Tensor,
    logical_to_physical: torch.Tensor,
    valid_key_counts: torch.Tensor,
    rows_per_batch: int,
) -> torch.Tensor: ...
def _joint_attn_softmax_forward_fp32_trusted(
    scores: torch.Tensor,
    logical_to_physical: torch.Tensor,
    valid_key_counts: torch.Tensor,
    rows_per_batch: int,
) -> torch.Tensor: ...
def _joint_attn_softmax_forward_with_state_trusted(
    scores: torch.Tensor,
    logical_to_physical: torch.Tensor,
    valid_key_counts: torch.Tensor,
    rows_per_batch: int,
) -> list[torch.Tensor]: ...
def _joint_attn_softmax_backward_trusted(
    probabilities: torch.Tensor,
    grad_probabilities: torch.Tensor,
    output_bf16: bool,
    logical_to_physical: torch.Tensor,
    valid_key_counts: torch.Tensor,
    rows_per_batch: int,
) -> torch.Tensor: ...
def deterministic_rope_apply_rocm(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    sin_sign: float,
) -> torch.Tensor: ...
def deterministic_rope_apply_token_major_rocm(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
    sin_sign: float,
) -> torch.Tensor: ...
def det_gemm_sm90_compiled() -> bool: ...
def mlp_down_gemm_cuda_forward(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor: ...
def mlp_down_gemm_cuda_dx(g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor: ...
def mlp_down_gemm_cuda_dw(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor: ...
def mlp_down_gemm_cuda_db(grad: torch.Tensor) -> torch.Tensor: ...

# Hopper (SM90) entry points exist only in a KERNEL_ALIGN_FORCE_SM90=1 build;
# the wrapper probes them with sm90_backend_compiled() before calling.
def mlp_down_gemm_cuda_forward_sm90(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor: ...
def mlp_down_gemm_cuda_dx_sm90(g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor: ...
def mlp_down_gemm_cuda_dw_sm90(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor: ...
def det_gemm_fwd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor: ...
def attn_out_bias_gemm_cuda_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    bf16_out: bool,
) -> torch.Tensor: ...
def attn_out_tree_gemm_cuda(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor: ...
def attn_out_dw_left_fold_cuda(grad: torch.Tensor, x: torch.Tensor) -> torch.Tensor: ...
def txt_in_row_tree_reduce_cuda(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor: ...
def txt_in_norm_stats_cuda(x: torch.Tensor, gamma: torch.Tensor) -> list[torch.Tensor]: ...
def txt_in_dx_cuda(
    dz: torch.Tensor,
    gamma: torch.Tensor,
    xhat: torch.Tensor,
    rstd: torch.Tensor,
) -> torch.Tensor: ...
def txt_in_dgamma_fold_cuda(du: torch.Tensor, xhat: torch.Tensor) -> torch.Tensor: ...
def det_gemm_fwd_rhs_transposed(
    a: torch.Tensor,
    bt: torch.Tensor,
) -> torch.Tensor: ...
def det_gemm_da(dc: torch.Tensor, b: torch.Tensor) -> torch.Tensor: ...
def det_gemm_db(a: torch.Tensor, dc: torch.Tensor) -> torch.Tensor: ...
def det_gemm_db_transposed(a: torch.Tensor, dc: torch.Tensor) -> torch.Tensor: ...
def silu_forward(x: torch.Tensor) -> torch.Tensor: ...
def silu_backward(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor: ...
def swiglu_forward(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor: ...
def swiglu_backward(
    dy: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
) -> list[torch.Tensor]: ...
def adaln_modulation_forward(
    x: torch.Tensor, modulation: torch.Tensor, eps: float, threads: int = 256
) -> list[torch.Tensor]: ...
def adaln_modulation_backward(
    dy: torch.Tensor,
    dg: torch.Tensor,
    x: torch.Tensor,
    modulation: torch.Tensor,
    eps: float,
    threads: int = 256,
) -> list[torch.Tensor]: ...
def adaln_indexed_forward(
    x: torch.Tensor,
    modulation: torch.Tensor,
    index: torch.Tensor,
    eps: float,
    threads: int = 256,
) -> list[torch.Tensor]: ...
def adaln_indexed_backward(
    dy: torch.Tensor | None,
    dg: torch.Tensor | None,
    x: torch.Tensor,
    modulation: torch.Tensor,
    index: torch.Tensor,
    eps: float,
    threads: int = 256,
) -> list[torch.Tensor | None]: ...
def rmsnorm_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> list[torch.Tensor]: ...
def rmsnorm_backward_dx(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
) -> torch.Tensor: ...
def rmsnorm_backward_dw(
    dy: torch.Tensor,
    x: torch.Tensor,
    rstd: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor: ...
def deterministic_collective_rocm_ipc_allocate(size_bytes: int) -> torch.Tensor: ...
def deterministic_collective_rocm_ipc_meta(tensor: torch.Tensor) -> tuple[list[int], int]: ...
def deterministic_collective_rocm_ipc_create(
    staging: torch.Tensor,
    handles: list[list[int]],
    offsets: list[int],
    rank: int,
) -> int: ...
def deterministic_collective_rocm_ipc_synchronize(handle: int) -> None: ...
def deterministic_collective_rocm_ipc_destroy(handle: int) -> None: ...
def deterministic_collective_rocm_ipc_stage(handle: int, input: torch.Tensor) -> None: ...
def deterministic_collective_rocm_ipc_prepare_staged(
    handle: int,
    input: torch.Tensor,
) -> None: ...
def deterministic_collective_rocm_ipc_all_reduce_staged(
    handle: int,
    input: torch.Tensor,
    output: torch.Tensor,
) -> None: ...
def deterministic_collective_rocm_ipc_all_reduce(
    handle: int,
    output: torch.Tensor,
) -> None: ...
def deterministic_collective_rocm_ipc_all_reduce_input(
    handle: int,
    input: torch.Tensor,
    output: torch.Tensor,
) -> None: ...
def deterministic_collective_rocm_ipc_reduce_scatter(
    handle: int,
    output: torch.Tensor,
) -> None: ...
def deterministic_collective_rocm_ipc_reduce_scatter_input(
    handle: int,
    input: torch.Tensor,
    output: torch.Tensor,
) -> None: ...
def deterministic_collective_rocm_ipc_reduce_scatter_many(
    handle: int,
    inputs: tuple[torch.Tensor, ...],
    outputs: tuple[torch.Tensor, ...],
) -> None: ...
def deterministic_collective_rocm_ipc_all_gather(
    handle: int,
    output: torch.Tensor,
) -> None: ...
def deterministic_collective_rocm_ipc_all_gather_input(
    handle: int,
    input: torch.Tensor,
    output: torch.Tensor,
) -> None: ...

# Qwen-Image conditioning; NVIDIA CUDA only, strict math build.
def qwenimage_attn_out_tree_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor: ...
def qwenimage_attn_out_weight_grad(grad: torch.Tensor, x: torch.Tensor) -> torch.Tensor: ...
def mlp_up_gemm_gelu_cuda_forward(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, emit_pre: bool
) -> list[torch.Tensor]: ...
def mlp_up_gemm_gelu_cuda_tree_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor: ...
def mlp_up_gemm_gelu_cuda_gate(grad: torch.Tensor, pre: torch.Tensor) -> torch.Tensor: ...
def mlp_up_gemm_gelu_cuda_dx(grad: torch.Tensor, weight: torch.Tensor) -> torch.Tensor: ...
def mlp_up_gemm_gelu_cuda_dw(grad: torch.Tensor, x: torch.Tensor) -> torch.Tensor: ...
def mlp_up_gemm_gelu_cuda_db(grad: torch.Tensor) -> torch.Tensor: ...
def mlp_up_gemm_gelu_cuda_forward_sm90(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    emit_pre: bool,
) -> list[torch.Tensor]: ...
def mlp_up_gemm_gelu_cuda_dx_sm90(g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor: ...
def mlp_up_gemm_gelu_cuda_dw_sm90(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor: ...
def qwenimage_det_linear_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: int,
    save_pre_activation: bool,
) -> list[torch.Tensor]: ...
def qwenimage_det_linear_backward_input(
    grad: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor: ...
def qwenimage_det_linear_input_partials(
    grad: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor: ...
def qwenimage_det_linear_fold_input_partials(
    partials: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor: ...
def qwenimage_det_linear_backward_weight(
    grad: torch.Tensor,
    x: torch.Tensor,
    out_dtype: torch.dtype,
    with_bias: bool,
) -> list[torch.Tensor]: ...
def qwenimage_token_sum(x: torch.Tensor) -> torch.Tensor: ...
def qwenimage_strict_math_compiled() -> bool: ...
def qwenimage_det_linear_backward_bias(grad: torch.Tensor, dtype: torch.dtype) -> torch.Tensor: ...
def latent_pack_unpack(
    x: torch.Tensor, B: int, C: int, H: int, W: int, unpack: bool
) -> torch.Tensor: ...
