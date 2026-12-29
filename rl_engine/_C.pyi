# rl_engine/_C.pyi
# This file is a type stub for the compiled C++ extension module.
import torch

k31_mxfp4_grouped_gemm_kernel_id: str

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
def fused_logp_backward(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    grad_output: torch.Tensor,
) -> torch.Tensor: ...
def bitwise_row_diff(
    a: torch.Tensor, b: torch.Tensor, float_inf_abs: int
) -> list[torch.Tensor]: ...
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
def fused_linear_logp_sm90_split_partials(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    vocab_start_index: int,
    n_split: int,
    temperature: torch.Tensor | None = None,
    real_vocab_size: int = -1,
    return_logits: bool = False,
) -> list[torch.Tensor]: ...
def fused_linear_logp_sm90_combine(
    part_max: torch.Tensor,
    part_sum: torch.Tensor,
    part_zt: torch.Tensor,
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
def k31_vision_merge_forward(
    text_rows: torch.Tensor, vision_feats: torch.Tensor, src_map: torch.Tensor
) -> torch.Tensor: ...
def k31_vision_merge_backward(
    grad_out: torch.Tensor, inv_text: torch.Tensor, inv_feat: torch.Tensor
) -> list[torch.Tensor]: ...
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
def deterministic_logp_forward_fp64(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    row_indices: torch.Tensor | None = None,
    save_lse: bool = False,
) -> list[torch.Tensor]: ...
def deterministic_logp_backward_fp64(
    logits: torch.Tensor,
    lse: torch.Tensor,
    g: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor: ...
def deterministic_logp_probability(
    logits: torch.Tensor,
    lse: torch.Tensor,
    active: torch.Tensor,
) -> torch.Tensor: ...
def deterministic_logp_row_sum(values: torch.Tensor) -> torch.Tensor: ...
def deterministic_logp_selection(indices: torch.Tensor, rows: int) -> torch.Tensor: ...
def deterministic_logp_triple_backward(
    logits: torch.Tensor,
    lse: torch.Tensor,
    g: torch.Tensor,
    labels: torch.Tensor,
    h: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> list[torch.Tensor]: ...
def deterministic_logp_double_backward(
    logits: torch.Tensor,
    lse: torch.Tensor,
    g: torch.Tensor,
    labels: torch.Tensor,
    h: torch.Tensor,
) -> list[torch.Tensor]: ...
def deterministic_logp_forward_with_lse(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    row_indices: torch.Tensor | None = None,
) -> list[torch.Tensor]: ...
def deterministic_logp_backward(
    logits: torch.Tensor,
    lse: torch.Tensor,
    coef_logp: torch.Tensor,
    coef_lse: torch.Tensor,
    target_local: torch.Tensor,
    vocab_start: int,
    real_vocab: int,
    has_lse_grad: bool,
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
def det_gemm_fwd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor: ...
def det_gemm_fwd_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor: ...
def det_gemm_accum_fwd_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor: ...
def det_gemm_fwd_rhs_transposed(
    a: torch.Tensor,
    bt: torch.Tensor,
) -> torch.Tensor: ...
def det_gemm_grouped_rhs_transposed(
    a: torch.Tensor,
    bt: torch.Tensor,
    row_group: torch.Tensor,
) -> torch.Tensor: ...
def det_gemm_group_row_tile() -> int: ...
def det_gemm_naive_rhs_transposed(a: torch.Tensor, bt: torch.Tensor) -> torch.Tensor: ...
def k31_sparse_attn_tree_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    idx: torch.Tensor,
    scale: float,
    k_extra: torch.Tensor | None = None,
) -> torch.Tensor: ...
def k31_fixed_tree(
    parts: list[torch.Tensor], live: torch.Tensor | None = None
) -> torch.Tensor: ...
def k31_expert_plan(
    ids: torch.Tensor, experts: int, mask: torch.Tensor | None = None
) -> list[torch.Tensor]: ...
def k31_gather_rows(
    src: torch.Tensor, perm: torch.Tensor, k: int, live: torch.Tensor | None = None
) -> torch.Tensor: ...
def k31_scatter_rows(
    parts: list[torch.Tensor], inv: torch.Tensor, has: torch.Tensor, positive: bool = False
) -> torch.Tensor: ...
def k31_lora_add_rows(
    base: torch.Tensor, deltas: list[torch.Tensor], scale: torch.Tensor, mask: torch.Tensor
) -> None: ...
def k31_combine_slots(
    slots: torch.Tensor,
    w: torch.Tensor,
    delta: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> torch.Tensor: ...
def k31_indexer_scores(
    q8: torch.Tensor,
    w: torch.Tensor,
    k8: torch.Tensor,
    k_scale: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
) -> torch.Tensor: ...
def fused_shared_expert_fc1_swiglu(x: torch.Tensor, w_fc1: torch.Tensor) -> torch.Tensor: ...
def sm90_moe_prepare_weight_ref(w_scales: torch.Tensor) -> list[torch.Tensor]: ...
def sm90_moe_fc1_forward(
    a_codes: torch.Tensor,
    a_scales: torch.Tensor,
    w1_codes: torch.Tensor,
    w1_scales: torch.Tensor,
    w_ref: torch.Tensor,
    w_res: torch.Tensor,
    expert_offsets: torch.Tensor,
    w8: torch.Tensor | None = None,
) -> torch.Tensor: ...
def sm90_moe_fc1_swiglu_quant_forward(
    a_codes: torch.Tensor,
    a_scales: torch.Tensor,
    w1_codes: torch.Tensor,
    w1_scales: torch.Tensor,
    w_ref: torch.Tensor,
    w_res: torch.Tensor,
    expert_offsets: torch.Tensor,
    p_s: torch.Tensor,
    w8: torch.Tensor | None = None,
) -> list[torch.Tensor]: ...
def sm90_moe_fc3_forward(
    h_codes: torch.Tensor,
    h_scales: torch.Tensor,
    w2_codes: torch.Tensor,
    w2_scales: torch.Tensor,
    w_ref: torch.Tensor,
    w_res: torch.Tensor,
    expert_offsets: torch.Tensor,
    w8: torch.Tensor | None = None,
) -> torch.Tensor: ...
def sm90_moe_expand_w8(
    w_codes: torch.Tensor, w_res: torch.Tensor, expert_offsets: torch.Tensor
) -> torch.Tensor: ...
def sm90_moe_bwd_dx(
    a: torch.Tensor,
    w_codes: torch.Tensor,
    w_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    w_t: torch.Tensor | None = None,
) -> torch.Tensor: ...
def sm90_moe_bwd_dh_swiglu(
    dy: torch.Tensor,
    w2_codes: torch.Tensor,
    w2_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    z: torch.Tensor,
    p_s: torch.Tensor,
    w2_t: torch.Tensor | None = None,
    dh_add: torch.Tensor | None = None,
) -> list[torch.Tensor]: ...
def sm90_moe_dequant_t(
    w_codes: torch.Tensor, w_scales: torch.Tensor, expert_offsets: torch.Tensor
) -> torch.Tensor: ...
def det_gemm_da(dc: torch.Tensor, b: torch.Tensor) -> torch.Tensor: ...
def det_gemm_db(a: torch.Tensor, dc: torch.Tensor) -> torch.Tensor: ...
def det_gemm_db_transposed(a: torch.Tensor, dc: torch.Tensor) -> torch.Tensor: ...
def det_gemm_validate_launch(
    m: int,
    n: int,
    k: int,
    max_grid_x: int,
) -> int: ...
def silu_forward(x: torch.Tensor) -> torch.Tensor: ...
def silu_backward(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor: ...
def swiglu_forward(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor: ...
def swiglu_backward(
    dy: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
) -> list[torch.Tensor]: ...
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
def rmsnorm_gated_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    eps: float,
    weight_offset: float = ...,
    activation: int = ...,
) -> list[torch.Tensor]: ...
def rmsnorm_gated_backward_dx(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    rstd: torch.Tensor,
    weight_offset: float = ...,
    activation: int = ...,
) -> torch.Tensor: ...
def rmsnorm_backward_dw(
    dy: torch.Tensor,
    x: torch.Tensor,
    rstd: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor: ...
def reduce_rows_fp32_tile_tree(rows: torch.Tensor, tile_rows: int) -> torch.Tensor: ...
def attn_res_fwd(
    prefix: torch.Tensor,
    block: torch.Tensor,
    sw: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    stats: torch.Tensor,
) -> None: ...
def attn_res_bwd(
    prefix: torch.Tensor,
    block: torch.Tensor,
    sw: torch.Tensor,
    dout: torch.Tensor,
    stats: torch.Tensor,
    d_prefix: torch.Tensor,
    d_block: torch.Tensor,
    dsw_rows: torch.Tensor | None,
) -> None: ...
def attn_res_reduce_rows(rows: torch.Tensor, /) -> torch.Tensor: ...
def kda_recurrent_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    o: torch.Tensor,
    h0: torch.Tensor | None,
    h0_idx: torch.Tensor | None,
    ht: torch.Tensor | None,
    ht_idx: torch.Tensor | None,
    ckpt: torch.Tensor | None,
    ckpt_offsets: torch.Tensor | None,
    gate_mode: int,
    lower_bound: float,
    scale: float,
    eps: float,
    l2norm: bool,
    ckpt_interval: int,
    /,
) -> None: ...
def kda_recurrent_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    dout: torch.Tensor,
    ckpt: torch.Tensor,
    ckpt_offsets: torch.Tensor,
    dht: torch.Tensor | None,
    scratch: torch.Tensor,
    dqs: torch.Tensor,
    dkn: torch.Tensor,
    dgk: torch.Tensor,
    dbeta: torch.Tensor,
    dv: torch.Tensor,
    dh0: torch.Tensor | None,
    gate_mode: int,
    lower_bound: float,
    scale: float,
    eps: float,
    l2norm: bool,
    ckpt_interval: int,
    /,
) -> None: ...
def dsa_indexer_layer_norm(
    raw: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, /
) -> torch.Tensor: ...
def dsa_indexer_quantize_q(q: torch.Tensor, gate: torch.Tensor, /) -> list[torch.Tensor]: ...
def dsa_indexer_quantize_k(k: torch.Tensor, /) -> list[torch.Tensor]: ...
def dsa_indexer_store_k(
    k: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor, page_size: int, /
) -> None: ...
def dsa_indexer_scores(
    q: torch.Tensor,
    keys: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor | None,
    starts: torch.Tensor,
    ends: torch.Tensor,
    width: int,
    table: torch.Tensor | None,
    page_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor: ...
def k31_rmsnorm_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    round_then_weight: bool,
) -> list[torch.Tensor]: ...
def k31_rmsnorm_backward_dx(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    round_then_weight: bool,
) -> torch.Tensor: ...
def k31_embedding_dw_fold(
    grad: torch.Tensor,
    order: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
) -> None: ...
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
def fp8_group_quant_forward(x: torch.Tensor, scale_ue8m0: bool) -> list[torch.Tensor]: ...
def fp8_group_quant_tokens_forward(x: torch.Tensor, scale_ue8m0: bool) -> list[torch.Tensor]: ...
def indexer_q_rope_fp8_forward(
    q: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    head_scale: float,
) -> list[torch.Tensor]: ...
def compress_indexer_fp8(
    state_cache: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    rms_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    k_cache: torch.Tensor,
    k_block_size: int,
    k_slots: torch.Tensor,
    ratio: int,
    overlap: bool,
) -> None: ...
def k31_mx_epilogue(
    acc: torch.Tensor,
    delta: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    row_scale: torch.Tensor | None = None,
    col_scale: torch.Tensor | None = None,
    out_scale: float = 1.0,
    requant: bool = True,
) -> list[torch.Tensor]: ...
def compress_main_ds_mla(
    state_cache: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    rms_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    k_cache: torch.Tensor,
    k_block_size: int,
    k_slots: torch.Tensor,
    ratio: int,
) -> None: ...
def dsv41_compress_main(
    state_cache: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    rms_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    k_cache: torch.Tensor,
    k_block_size: int,
    k_slots: torch.Tensor,
    ratio: int,
    latent: torch.Tensor | None,
) -> None: ...
def dsv41_store_rows(
    rows: torch.Tensor,
    positions: torch.Tensor,
    rms_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    k_cache: torch.Tensor,
    k_block_size: int,
    k_slots: torch.Tensor,
    ratio: int,
    latent: torch.Tensor | None,
) -> None: ...
def dsv41_q_rope_kv_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    cache: torch.Tensor,
    cache_block_size: int,
    slots: torch.Tensor,
    padded_heads: int,
) -> torch.Tensor: ...
def dsv4_q_norm_rope_kv_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    cache: torch.Tensor,
    cache_block_size: int,
    slots: torch.Tensor,
    padded_heads: int,
    eps: float,
) -> torch.Tensor: ...
def dsv4_inv_rope_fp8(
    o: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor, groups: int
) -> list[torch.Tensor]: ...
def k31_attn_res_history_commit(
    hist: torch.Tensor | None, prefix: torch.Tensor, out: torch.Tensor
) -> None: ...
def dsv4_ds_mla_gather(
    cache: torch.Tensor, block_size: int, slots: torch.Tensor, out: torch.Tensor
) -> None: ...
def dsv4_save_states(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    positions: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor,
) -> None: ...
def dsv4_logprob_tile_stats(
    z: torch.Tensor, tile_len: int, temperature: float
) -> list[torch.Tensor]: ...
def dsv4_logprob_merge(
    m: torch.Tensor, s: torch.Tensor, zt: torch.Tensor, temperature: float
) -> list[torch.Tensor]: ...
def dsv4_logprob_backward(
    z: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    grad: torch.Tensor,
    temperature: float,
    col_offset: int,
) -> torch.Tensor: ...
def k31_kda_short_conv_fwd(
    x: torch.Tensor,
    w: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None,
    y: torch.Tensor,
    final_state: torch.Tensor | None,
) -> None: ...
def k31_kda_short_conv_decode(
    x: torch.Tensor,
    w: torch.Tensor,
    state_pool: torch.Tensor,
    slots: torch.Tensor,
    y: torch.Tensor,
) -> None: ...
def k31_kda_short_conv_bwd(
    x: torch.Tensor,
    w: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None,
    dy: torch.Tensor,
    need_dx: bool,
    need_dw: bool,
) -> list[torch.Tensor]: ...
def dsv4_mhc_pre(
    res: torch.Tensor,
    pmix: torch.Tensor,
    pss: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    eps: float,
    iters: int,
    post_mult: float,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
) -> list[torch.Tensor]: ...
def dsv4_mhc_head(
    res: torch.Tensor,
    pmix: torch.Tensor,
    pss: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    eps: float,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
) -> list[torch.Tensor]: ...
def dsv4_mhc_post(
    x: torch.Tensor, res: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
) -> torch.Tensor: ...
def dsv4_mhc_post_backward(
    dnew: torch.Tensor,
    x: torch.Tensor,
    res: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    bf16_out: bool,
) -> list[torch.Tensor]: ...
def dsv4_mhc_pre_backward(
    dy: torch.Tensor,
    dpost: torch.Tensor,
    dcomb: torch.Tensor,
    res: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    raw: torch.Tensor,
    ss: torch.Tensor,
    rms_eps: float,
    eps: float,
    iters: int,
    post_mult: float,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    bf16_out: bool,
) -> torch.Tensor: ...
def dsv4_mhc_head_backward(
    dy: torch.Tensor,
    res: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    raw: torch.Tensor,
    ss: torch.Tensor,
    rms_eps: float,
    eps: float,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    bf16_out: bool,
) -> torch.Tensor: ...
def k31_moonvit_patchify(
    pix: torch.Tensor, lut: torch.Tensor, meta: torch.Tensor, total_rows: int
) -> torch.Tensor: ...
def k31_moonvit_pos_add(
    x: torch.Tensor,
    table: torch.Tensor,
    time_w: torch.Tensor,
    meta: torch.Tensor,
    align_corners: bool,
) -> torch.Tensor: ...
def k31_moonvit_rope2d(
    qkv: torch.Tensor,
    cos_x: torch.Tensor,
    sin_x: torch.Tensor,
    cos_y: torch.Tensor,
    sin_y: torch.Tensor,
    meta: torch.Tensor,
    heads: int,
    head_dim: int,
) -> torch.Tensor: ...
def k31_moonvit_merge_pool(h: torch.Tensor, meta: torch.Tensor, total_out: int) -> torch.Tensor: ...
def dsv41_mhc_pre(
    res: torch.Tensor,
    pmix: torch.Tensor,
    pss: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    eps: float,
    iters: int,
    post_mult: float,
    pre_in: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
) -> list[torch.Tensor]: ...
def dsv41_mhc_collapse(
    res: torch.Tensor, pre: torch.Tensor, norm_weight: torch.Tensor | None, norm_eps: float
) -> torch.Tensor: ...
def dsv41_mhc_pre_backward(
    dy: torch.Tensor,
    dpost: torch.Tensor,
    dcomb: torch.Tensor,
    dpre_out: torch.Tensor,
    res: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    raw: torch.Tensor,
    ss: torch.Tensor,
    pre_in: torch.Tensor | None,
    rms_eps: float,
    eps: float,
    iters: int,
    post_mult: float,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    bf16_out: bool,
) -> list[torch.Tensor]: ...
def dsv41_mhc_collapse_backward(
    dy: torch.Tensor,
    res: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    bf16_out: bool,
) -> list[torch.Tensor]: ...
def dsv41_engram_gate(
    x: torch.Tensor,
    kv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    mask: torch.Tensor | None,
    eps: float,
    clamp: float,
) -> list[torch.Tensor]: ...
def dsv41_engram_gate_backward(
    dout: torch.Tensor,
    x: torch.Tensor,
    kv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    mask: torch.Tensor | None,
    eps: float,
    clamp: float,
    bf16_out: bool,
) -> torch.Tensor: ...
def k31_mm_rl_grpo_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    labels: torch.Tensor,
    cu: torch.Tensor,
    adv: torch.Tensor,
    clip_lo: float,
    clip_hi: float,
) -> list[torch.Tensor]: ...
def dsv4_router_topk(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    tid2eid: torch.Tensor | None,
    routed_scaling_factor: float,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> None: ...
def dsv4_router_backward_dx(
    logits: torch.Tensor,
    ids: torch.Tensor,
    d_weights: torch.Tensor,
    gate_weight: torch.Tensor,
    routed_scaling_factor: float,
    dx: torch.Tensor,
) -> None: ...
def mxfp8_act_quant_forward(x: torch.Tensor, check_finite: bool = True) -> list[torch.Tensor]: ...
def mxfp8_act_quant_ste_backward(dy: torch.Tensor) -> torch.Tensor: ...
def dsv4_norm_rope_backward(
    dy: torch.Tensor,
    src_rows: torch.Tensor | None,
    x: torch.Tensor | None,
    w: torch.Tensor | None,
    positions: torch.Tensor | None,
    heads: int,
    cos_sin: torch.Tensor | None,
    rope_sign: int,
    norm: bool,
    eps: float,
    rows: int,
    out: torch.Tensor,
    out_heads: int,
) -> None: ...
def dsv4_compressor_backward(
    score: torch.Tensor,
    ape: torch.Tensor,
    d_src: torch.Tensor,
    meta: torch.Tensor,
    norm_w: torch.Tensor,
    cos_sin: torch.Tensor,
    ratio: int,
    eps: float,
    d_score: torch.Tensor,
) -> None: ...
def moe_swiglu_quant(
    z: torch.Tensor,
    p_s: torch.Tensor,
    z_add: torch.Tensor | None = None,
    token: torch.Tensor | None = None,
) -> list[torch.Tensor]: ...
def moe_route_plan(ids: torch.Tensor, num_experts: int) -> list[torch.Tensor]: ...
def moe_slot_sum(
    rows: torch.Tensor,
    inv: torch.Tensor,
    shared: torch.Tensor | None,
    residual: torch.Tensor | None,
    out: torch.Tensor,
) -> None: ...
def stable_topk_per_row_out(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    top_k: int,
    threads: int = 0,
) -> None: ...
def k31_dsa_sparse_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    idx: torch.Tensor,
    scale: float,
    block_table: torch.Tensor | None = None,
    token_req: torch.Tensor | None = None,
    block_size: int = 1,
    workspace: torch.Tensor | None = None,
    out_o: torch.Tensor | None = None,
    out_lse: torch.Tensor | None = None,
) -> list[torch.Tensor]: ...
def k31_dsa_sparse_fwd_workspace_bytes(T: int, H: int, Hkv: int, K: int, Dv: int) -> int: ...
def topk_divergence_out(
    a: torch.Tensor,
    b: torch.Tensor,
    first_rank: torch.Tensor,
    a_only: torch.Tensor,
    b_only: torch.Tensor,
    summary: torch.Tensor,
    key_bits: int = 32,
) -> None: ...
def stable_topk_merge_out(
    cand_scores: torch.Tensor, cand_idx: torch.Tensor, out: torch.Tensor, top_k: int
) -> None: ...
def stable_topk_merge_step_out(
    tile: torch.Tensor,
    local: torch.Tensor,
    lo: torch.Tensor,
    shift: torch.Tensor,
    acc: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
    first: bool,
    finalize: bool,
) -> None: ...
def silu_and_mul_clamp_quant_forward(
    z: torch.Tensor, limit: float, scale_ue8m0: bool, write_h: bool
) -> list[torch.Tensor]: ...
def silu_and_mul_clamp_backward(
    dh: torch.Tensor, z: torch.Tensor, limit: float
) -> torch.Tensor: ...
def k31_mxfp4_dequant_selected(
    codes: torch.Tensor, scales: torch.Tensor, selected: torch.Tensor, scratch: torch.Tensor
) -> None: ...
def k31_mxfp4_lora_vjp(d: torch.Tensor, w: torch.Tensor, ids: torch.Tensor) -> torch.Tensor: ...
def k31_mxfp4_lora_grad(
    x: torch.Tensor, d: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor: ...
def k31_mxfp4_dequant_bf16(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor: ...
def k31_mxfp4_dequant_fp32(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor: ...
def k31_mxfp4_dequant_indexed(
    packed: torch.Tensor,
    scales: torch.Tensor,
    index: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor: ...
def k31_mxfp4_epilogue(
    acc: torch.Tensor,
    row_scale: torch.Tensor | None = None,
    col_scale: torch.Tensor | None = None,
    delta: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    out_scale_vec: torch.Tensor | None = None,
    out_scale: float = 1.0,
    requant: bool = False,
    out_nonfinite_flag: torch.Tensor | None = None,
) -> torch.Tensor | list[torch.Tensor]: ...
def k31_miles_independent_selected_logp(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
) -> list[torch.Tensor]: ...
def k31_miles_logp_audit_compare(
    trainer_logp: torch.Tensor,
    rollout_logp: torch.Tensor,
    active_mask: torch.Tensor | None = None,
) -> torch.Tensor: ...
def k31_miles_adapter_shard_audit(
    cur_shard: torch.Tensor,
    prev_shard: torch.Tensor | None = None,
    salt: int = 0,
) -> torch.Tensor: ...
def k31_miles_base_weight_freeze_guard(
    base_weight: torch.Tensor,
    salt: int = 0,
) -> torch.Tensor: ...
def k31_row_fingerprint(x: torch.Tensor) -> torch.Tensor: ...
def k31_row_fingerprint_diff(hash_a: torch.Tensor, hash_b: torch.Tensor) -> torch.Tensor: ...
def k31_kda_state_scatter(
    src_recurrent: torch.Tensor,
    src_conv: torch.Tensor,
    pool_recurrent: torch.Tensor,
    pool_conv: torch.Tensor,
    slots: torch.Tensor,
) -> None: ...
def k31_kda_state_gather(
    pool_recurrent: torch.Tensor,
    pool_conv: torch.Tensor,
    slots: torch.Tensor,
    out_recurrent: torch.Tensor,
    out_conv: torch.Tensor,
) -> None: ...
def k31_dsa_cache_scatter(
    src_kv: torch.Tensor,
    src_idx_k: torch.Tensor,
    src_idx_s: torch.Tensor,
    paged_kv: torch.Tensor,
    paged_idx_k: torch.Tensor,
    paged_idx_s: torch.Tensor,
    slots: torch.Tensor,
) -> None: ...
def k31_dsa_cache_gather(
    paged_kv: torch.Tensor,
    paged_idx_k: torch.Tensor,
    paged_idx_s: torch.Tensor,
    slots: torch.Tensor,
    out_kv: torch.Tensor,
    out_idx_k: torch.Tensor,
    out_idx_s: torch.Tensor,
) -> None: ...
def k31_lora_epilogue_add(
    y_base: torch.Tensor, delta: torch.Tensor, scale: float
) -> torch.Tensor: ...
def k31_grouped_expert_lora_down(
    x: torch.Tensor, lora_a: torch.Tensor, expert_ids: torch.Tensor
) -> torch.Tensor: ...
def k31_grouped_expert_lora_up_add(
    y_base: torch.Tensor,
    h: torch.Tensor,
    lora_b: torch.Tensor,
    expert_ids: torch.Tensor,
    scale: float,
) -> torch.Tensor: ...
def k31_fixture_synth_bf16(
    num_rows: int,
    cols: int,
    seed: int,
    row_offset: int,
    col_offset: int,
    scale: float,
) -> torch.Tensor: ...
def k31_fixture_synth_mxfp4(
    num_rows: int,
    cols: int,
    seed: int,
    row_offset: int,
    col_offset: int,
) -> list[torch.Tensor]: ...
def k31_fixture_checksum_u64(input: torch.Tensor, seed: int) -> torch.Tensor: ...
def k31_det_fixed_order_reduce(
    partials: torch.Tensor,
    rank_order: torch.Tensor | None = None,
    schedule_mode: int = 0,
) -> torch.Tensor: ...
def k31_pack_unpack_reorder(src: torch.Tensor, row_map: torch.Tensor) -> torch.Tensor: ...
def k31_parallel_schedule_diff(a: torch.Tensor, b: torch.Tensor) -> list[torch.Tensor]: ...
def k31_rank_slice_provenance_hash(
    tensor: torch.Tensor,
    salt: int = 0,
) -> list[torch.Tensor]: ...
def k31_ep_token_ownership_map(
    topk_ids: torch.Tensor,
    num_experts: int,
    ep_world: int,
) -> list[torch.Tensor]: ...
def k31_dsa_sparse_fwd_recompute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_idx: torch.Tensor,
    scale: float,
    gate: torch.Tensor | None = None,
) -> list[torch.Tensor]: ...
def k31_dsa_sparse_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_idx: torch.Tensor,
    pre_gate_o: torch.Tensor,
    lse: torch.Tensor,
    dy: torch.Tensor,
    scale: float,
    gate: torch.Tensor | None = None,
) -> list[torch.Tensor]: ...
def k31_lora_pack_expert_slice(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    expert_ids: torch.Tensor,
    seed: int,
) -> list[torch.Tensor]: ...
def k31_lora_unpack_verify_expert_slice(
    packed_in: torch.Tensor,
    expected_digests: torch.Tensor,
    expert_ids: torch.Tensor,
    dst_a: torch.Tensor,
    dst_b: torch.Tensor,
    seed: int,
) -> list[torch.Tensor]: ...
def k31_lora_delta_diff_stats(
    train_out: torch.Tensor,
    rollout_out: torch.Tensor,
) -> list[torch.Tensor]: ...
def k31_cp_zigzag_index_map(
    cu_seqlens: torch.Tensor,
    cp_world: int,
    cp_rank: int,
) -> list[torch.Tensor]: ...
def k31_cp_exact_topk_merge(
    cand_scores: torch.Tensor,
    cand_global_ids: torch.Tensor,
    top_k: int,
    valid_min_id: torch.Tensor | None = None,
    valid_max_id: torch.Tensor | None = None,
) -> list[torch.Tensor]: ...
def k31_cp_kda_state_handoff(
    chunk_decay: torch.Tensor,
    chunk_state: torch.Tensor,
    init_state: torch.Tensor | None = None,
) -> list[torch.Tensor]: ...
