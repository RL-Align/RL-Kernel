// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Blackwell (SM100) kernels of the Muse soft-capped LM head: forward, BF16 projection, dHidden and
// dW. Reduction contract lm-head-softcap-logprob-bf16-target-excluded-v3 with the SM100 k16 step
// (docs/contracts/seg8-fp32-sm100.md); same interfaces as the SM90 kernels.
//   * every product is one FP32 chain per element, k ascending in tcgen05 k16 steps from +0. The
//     hardware chain starts from its first step, which differs from "+0 + first step" only by the
//     sign of a zero: each epilogue adds +0 (or the FP32 carry) to the finished chain.
//   * forward epilogue: five BF16 stores (projection, * multiplier, / cap, tanh, * cap), then per
//     canonical 128-column tile the max, the target-excluded exponential sum with the half-pairing
//     tree (32, 16, 8, 4, 2, 1) of each 64-column subtile, the subtiles folded in ascending order,
//     and the target score.
//   * dW folds one chain per 256 token rows, blocks added in ascending order.
// The mainloop is seg8_sm100.cuh with one segment. A lane of its epilogue owns 128 consecutive
// vocabulary columns of one token row, i.e. one canonical tile: every tree is inside a thread.

#include <climits>
#include <cmath>
#include <vector>

#include "../gemm/seg8_sm100_host.cuh"
#include "softcap_target_ids.cuh"

#include <math_constants.h>

#include <atomic>

std::vector<torch::Tensor> merge_softcap_linear_logp_sm90(  // plain CUDA, every architecture
    torch::Tensor part_max, torch::Tensor part_sum, torch::Tensor part_zt);

namespace {

using namespace seg8s;

constexpr int kCanon = 128, kSub = 64;  // canonical vocabulary tile and its subtiles (contract)
static_assert(kLaneN == kCanon);
constexpr int kDwRows = 256;            // token rows of one dW chain (contract)

// Fast chain, equal to softcap_chain for finite projections (softcap_sm100_epilogue_selftest):
// / 20 -> * rn32(1/20) before a BF16 store; bf16(tanhf(x)) is x below 2^-4, 1 from 4 on, and a
// table of the 768 BF16 magnitudes in between, filled by the expression it replaces.
constexpr float kInvCap = 0x1.99999ap-5f;
constexpr uint32_t kTanhLo = 0x3D80u, kTanhSpan = 0x4080u - kTanhLo;
constexpr int kTanhBytes = (kTanhSpan + 1) * 2;
constexpr float kFastAccBound = 0x1p127f;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float softcap_chain(float acc, float multiplier, float cap) {
  float v = bf(acc);
  v = bf(__fmul_rn(v, multiplier));
  v = bf(__fdiv_rn(v, cap));
  v = bf(tanhf(v));
  return bf(__fmul_rn(v, cap));
}

__device__ __forceinline__ void fill_tanh_table(uint32_t table, int first, int step) {
  for (int i = first; i <= static_cast<int>(kTanhSpan); i += step) {
    const float x = __uint_as_float((kTanhLo + static_cast<uint32_t>(i)) << 16);
    const uint32_t y = __bfloat16_as_ushort(__float2bfloat16_rn(tanhf(x)));
    asm volatile("st.shared.u16 [%0], %1;" ::"r"(table + 2 * i), "r"(y) : "memory");
  }
}

// bf16(tanhf(n)) of a BF16-valued, non-NaN n: below the table the index wraps to the entry 1 and
// min() keeps |n|; bf16(tanhf(x)) <= x inside it, so min() keeps the entry.
__device__ __forceinline__ float tanh_bf16_fast(float n, uint32_t table) {
  const uint32_t bits = __float_as_uint(n), mag = bits & 0x7fffffffu;
  const uint32_t i = min((mag >> 16) - kTanhLo, kTanhSpan);
  uint32_t e;
  asm volatile("ld.shared.u16 %0, [%1];" : "=r"(e) : "r"(table + 2 * i));
  return __uint_as_float(min(mag, e << 16) | (bits & 0x80000000u));
}

__device__ __forceinline__ float lo_f(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi_f(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// The five stores of two columns from the packed BF16 projections.
__device__ __forceinline__ float2 softcap_pair_fast(uint32_t proj, float multiplier, float cap,
                                                    uint32_t table) {
  using seg8s::pack_bf16x2;
  uint32_t r = pack_bf16x2(__fmul_rn(lo_f(proj), multiplier), __fmul_rn(hi_f(proj), multiplier));
  r = pack_bf16x2(__fmul_rn(lo_f(r), kInvCap), __fmul_rn(hi_f(r), kInvCap));
  const float t0 = tanh_bf16_fast(lo_f(r), table), t1 = tanh_bf16_fast(hi_f(r), table);
  r = pack_bf16x2(__fmul_rn(t0, cap), __fmul_rn(t1, cap));
  return make_float2(lo_f(r), hi_f(r));
}

struct Partials {
  float max, sum, target;
};

// The softcap of one 64-column subtile starting at vocabulary column col0, -inf past the vocabulary.
// kFast: 64 real columns and finite projections (the warp agreed).
template <bool kFast>
__device__ __forceinline__ void softcap_sub(float *z, int col0, int V, float multiplier, float cap,
                                            uint32_t table) {
#pragma unroll
  for (int i = 0; i < kSub; i += 2) {
    if constexpr (kFast) {
      const float2 y =
          softcap_pair_fast(seg8s::pack_bf16x2(z[i], z[i + 1]), multiplier, cap, table);
      z[i] = y.x;
      z[i + 1] = y.y;
    } else {
#pragma unroll
      for (int j = i; j < i + 2; ++j)
        z[j] = col0 + j < V ? softcap_chain(z[j], multiplier, cap) : -CUDART_INF_F;
    }
  }
}

// z = softcap_sub -> max, target score, target-excluded shifted exponentials, half-pairing tree,
// fold into the canonical tile.
template <bool kFast>
__device__ __forceinline__ void fold_sub(float *z, int col0, int tgt, int V, Partials &t) {
  float m = z[0];
#pragma unroll
  for (int i = 1; i < kSub; ++i) m = fmaxf(m, z[i]);
  const float new_max = fmaxf(t.max, m);
#pragma unroll
  for (int i = 0; i < kSub; ++i) {
    const bool hit = col0 + i == tgt;
    t.target = hit ? z[i] : t.target;
    const bool live = !hit && (kFast || col0 + i < V);
    z[i] = live ? expf(__fsub_rn(z[i], new_max)) : 0.0f;
  }
#pragma unroll
  for (int s = kSub / 2; s > 0; s /= 2)
#pragma unroll
    for (int i = 0; i < s; ++i) z[i] = __fadd_rn(z[i], z[i + s]);
  const float tile_sum = new_max != -CUDART_INF_F ? z[0] : 0.0f;
  t.sum = __fadd_rn(__fmul_rn(t.sum, expf(__fsub_rn(t.max, new_max))), tile_sum);
  t.max = new_max;
}

// What the forward stores besides the partials: nothing, the BF16 projection, or (kSample) its
// softcap twice, BF16 and FP32.
enum class Save { kNone, kProjection, kSample };

template <Save kSave> struct SoftcapEpi {
  static constexpr int kSmem = (kTanhBytes + 15) / 16 * 16;
  static constexpr bool kLane = true;
  OutMap saved;        // BF16 projection, or BF16 softcap
  OutMap logits;       // FP32 softcap
  const int *target;   // null (kSample): no target, nothing is excluded
  float *part_max, *part_sum, *part_zt;  // [canonical tiles, tokens], row pitch part_ld
  int64_t part_ld;
  float multiplier, cap;

  __device__ __forceinline__ void setup(uint32_t smem, int i, int n) const {
    fill_tanh_table(smem, i, n);
  }
  __device__ __forceinline__ void run(const Item &it) const {
    float(&v)[kLaneN] = it.v;
    const int V = it.p.N, base = it.col(0), row = it.m0 + it.row;
    bool special = false;
#pragma unroll
    for (int i = 0; i < kLaneN; ++i) {
      v[i] = __fadd_rn(v[i], 0.0f);  // the chain starts from +0
      special |= !(fabsf(v[i]) < kFastAccBound);
    }
    if constexpr (kSave == Save::kProjection) it.template put_all<false>(&saved);
    if (kSave != Save::kSample && !it.warp_ok()) return;
    // Rows past M are products of leftover shared memory: they must not pick the exact chain.
    const bool ok = it.row_ok(), exact = __any_sync(0xffffffffu, ok && special);
    auto softcap = [&](int s) {
      if (!exact && base + s + kSub <= V)
        softcap_sub<true>(v + s, base + s, V, multiplier, cap, it.extra);
      else
        softcap_sub<false>(v + s, base + s, V, multiplier, cap, it.extra);
    };
    if constexpr (kSave == Save::kSample) {
#pragma unroll
      for (int s = 0; s < kCanon; s += kSub) softcap(s);
      it.template put_all<true>(&logits);
      it.template put_all<false>(&saved);
      if (!it.warp_ok()) return;
    }
    const int tgt = kSave != Save::kSample && ok ? target[row] : -1;
    Partials t{-CUDART_INF_F, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < kCanon; s += kSub) {
      if (base + s >= V) continue;
      if constexpr (kSave != Save::kSample) softcap(s);
      if (!exact && base + s + kSub <= V) fold_sub<true>(v + s, base + s, tgt, V, t);
      else fold_sub<false>(v + s, base + s, tgt, V, t);
    }
    if (ok) {
      const int64_t at = static_cast<int64_t>(base / kCanon) * part_ld + row;
      part_max[at] = t.max;
      part_sum[at] = t.sum;
      part_zt[at] = t.target;
    }
  }
};

// (logp, lse) of a sampled step for its targets, one CTA per row. A target changes its own canonical
// tile only (the max includes the target): that tile is folded again from the saved softcap z in the
// order of the forward, then all tiles merge like softcap_packed_merge_kernel (max, target-excluded
// sum in ascending tile order). A row whose id is outside [0, V) gets a value of no meaning and the
// error bit in `status`.
constexpr int64_t kMaxStepSmem = 200 * 1024;
constexpr int kStepWarps = 8;  // the last one folds the target's tile, the others stage the rest
__global__ void __launch_bounds__(32 * kStepWarps)
    sampled_logp_kernel(const uint16_t *z, int64_t ld_z, const float *in, int64_t in_tile,
                        int64_t in_part, const void *target, bool wide, int V, int tiles,
                        float *logp, float *lse, const int *flag, int bit, int *status) {
  extern __shared__ __align__(8) float smem[];
  float *const tile_max = smem, *const term = smem + tiles;
  __shared__ float target_s;
  const int tid = threadIdx.x, lane = tid % 32, row = blockIdx.x;
  constexpr int kCopy = 32 * (kStepWarps - 1);
  const int64_t id = wide ? static_cast<const int64_t *>(target)[row]
                          : static_cast<int64_t>(static_cast<const int *>(target)[row]);
  const bool known = id >= 0 && id < V;
  const int tgt = known ? static_cast<int>(id) : -1, own = known ? tgt / kCanon : -1;
  if (tid < kCopy) {
#pragma unroll 4
    for (int t = tid; t < tiles; t += kCopy) {
      const float m = in[t * in_tile + row], s = in[t * in_tile + in_part + row];
      if (t == own) continue;
      tile_max[t] = m;
      term[t] = s;
    }
  } else if (known) {
    // fold_sub with one column pair per lane: its tree adds column i + s to i for s = 32, 16, .., 1.
    const int base = own * kCanon;
    float t_max = -CUDART_INF_F, t_sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kCanon; s += kSub) {
      if (base + s >= V) continue;
      float v[2], m = -CUDART_INF_F;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int col = base + s + 32 * i + lane;
        v[i] = col < V ? lo_f(z[row * ld_z + col]) : -CUDART_INF_F;
        m = fmaxf(m, v[i]);
      }
#pragma unroll
      for (int off = 16; off > 0; off /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
      const float new_max = fmaxf(t_max, m);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int col = base + s + 32 * i + lane;
        if (col == tgt) target_s = v[i];
        v[i] = col != tgt && col < V ? expf(__fsub_rn(v[i], new_max)) : 0.0f;
      }
      float sum = __fadd_rn(v[0], v[1]);
#pragma unroll
      for (int off = 16; off > 0; off /= 2)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, off));
      sum = new_max != -CUDART_INF_F ? sum : 0.0f;
      t_sum = __fadd_rn(__fmul_rn(t_sum, expf(__fsub_rn(t_max, new_max))), sum);
      t_max = new_max;
    }
    if (lane == 0) {
      tile_max[own] = t_max;
      term[own] = t_sum;
    }
  }
  __syncthreads();
  float row_max = -CUDART_INF_F;
#pragma unroll 8
  for (int t = lane; t < tiles; t += 32) row_max = fmaxf(row_max, tile_max[t]);
#pragma unroll
  for (int off = 16; off > 0; off /= 2)
    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off));
  const bool live = row_max != -CUDART_INF_F;
  if (live)
    for (int t = tid; t < tiles; t += 32 * kStepWarps)
      term[t] = __fmul_rn(term[t], expf(__fsub_rn(tile_max[t], row_max)));
  __syncthreads();
  if (tid != 0) return;
  if (status != nullptr) status[row] = *flag | (known ? 0 : bit);
  if (!live) {
    logp[row] = lse[row] = row_max;
    return;
  }
  float other = 0.0f;
#pragma unroll 16
  for (int t = 0; t < tiles; ++t) other = __fadd_rn(other, term[t]);
  const float score = known ? __fadd_rn(0.0f, target_s) : 0.0f;
  logp[row] = other == 0.0f ? 0.0f : -log1pf(__fmul_rn(other, expf(__fsub_rn(row_max, score))));
  lse[row] = __fadd_rn(row_max, logf(__fadd_rn(other, expf(__fsub_rn(score, row_max)))));
}

// Counts (all must be 0) over every non-NaN BF16 x: [0] / cap, [1] tanh, [2] the chain of finite x
// paired with -x for each multiplier, fast versus the contract expressions.
__global__ void selftest_kernel(const float *multipliers, int n_mult, float cap,
                                unsigned long long *counts) {
  __shared__ __align__(16) uint16_t table_s[kTanhSpan + 1];
  const uint32_t table = seg8::smem_u32(table_s);
  fill_tanh_table(table, threadIdx.x, blockDim.x);
  __syncthreads();
  unsigned long long bad[3] = {0, 0, 0};
  for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < 65536; b += gridDim.x * blockDim.x) {
    const float x = __uint_as_float(static_cast<uint32_t>(b) << 16);
    if (isnan(x)) continue;
    bad[0] += __float_as_uint(bf(__fdiv_rn(x, cap))) != __float_as_uint(bf(__fmul_rn(x, kInvCap)));
    bad[1] += __float_as_uint(bf(tanhf(x))) != __float_as_uint(tanh_bf16_fast(x, table));
    if (!isfinite(x)) continue;
    for (int m = 0; m < n_mult; ++m) {
      const float2 y = softcap_pair_fast(seg8s::pack_bf16x2(x, -x), multipliers[m], cap, table);
      bad[2] += (__float_as_uint(y.x) != __float_as_uint(softcap_chain(x, multipliers[m], cap))) +
                (__float_as_uint(y.y) != __float_as_uint(softcap_chain(-x, multipliers[m], cap)));
    }
  }
  for (int i = 0; i < 3; ++i)
    if (bad[i]) atomicAdd(&counts[i], bad[i]);
}

void check_softcap(double multiplier, double cap) {
#if defined(RL_KERNEL_USE_FAST_MATH)
  TORCH_CHECK(false,
              "softcap LM-head was built with fast math; rebuild with KERNEL_ALIGN_USE_FAST_MATH=0");
#endif
  TORCH_CHECK(std::isfinite(multiplier) && std::abs(multiplier) <= 0x1.fffffep+127,
              "output multiplier must be finite and in float32 range");
  TORCH_CHECK(cap == 20.0, "Muse LM-head requires softcap=20.0, got ", cap);
}

int64_t pad64(int64_t k) { return (k + 63) / 64 * 64; }

// 2-D output [rows, cols], unit column stride. The kernels store 16-byte aligned rows; other
// layouts go through `scratch` (test shapes only).
struct Out {
  torch::Tensor dst, tmp;
  bool f32;
  OutMap map;
  Out(const torch::Tensor &t, int64_t rows, int64_t cols, at::ScalarType dtype, const char *name)
      : dst(t), f32(dtype == at::kFloat) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == dtype && t.dim() == 2 && t.size(0) == rows &&
                    t.size(1) == cols && (cols <= 1 || t.stride(1) == 1) &&
                    (rows <= 1 || t.stride(0) >= cols),
                name, " must be a row-major CUDA tensor of the expected shape and dtype");
    if (rows == 0 || cols == 0) return;
    const int64_t esz = f32 ? 4 : 2, pitch = rows > 1 ? t.stride(0) : (cols + 7) / 8 * 8;
    const bool direct =
        pitch * esz % 16 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
    if (!direct) tmp = torch::empty({rows, (cols + 7) / 8 * 8}, t.options());
    map = out_map(direct ? t.data_ptr() : tmp.data_ptr(), rows, cols, f32,
                  direct ? pitch : tmp.size(1));
  }
  void finish() {
    if (tmp.defined()) dst.copy_(tmp.narrow(1, 0, dst.size(1)));
  }
};

std::atomic<bool> g_device_targets{false};

// Range check of target [N] in [min_id, V). Eager calls read it back and throw; under CUDA-graph
// capture, softcap_sm100_set_device_targets or `on_device` it returns false: the kernels check.
bool check_targets(const torch::Tensor &target, int64_t N, int64_t min_id, int64_t V,
                   const torch::Device &device, bool on_device = false) {
  TORCH_CHECK(target.dim() == 1 && target.numel() == N && target.device() == device &&
                  (target.scalar_type() == at::kInt || target.scalar_type() == at::kLong),
              "target must hold one int32 / int64 id per token on the hidden device");
  if (N == 0 || on_device || softcap_stream_is_capturing() || g_device_targets.load())
    return false;
  const int64_t lo = N == 1 ? target.item<int64_t>() : target.min().item<int64_t>();
  const int64_t hi = N == 1 ? lo : target.max().item<int64_t>();
  TORCH_CHECK(lo >= min_id && hi < V, "target_ids out of range: expected [", min_id, ", ", V - 1,
              "], got [", lo, ", ", hi, "]");
  return true;
}

// target [N] as contiguous int32; unchecked ids outside [min_id, V) become -2
// (softcap_target_ids.cuh).
torch::Tensor narrow_targets(const torch::Tensor &target, int64_t N, int64_t min_id, int64_t V,
                             const torch::Device &device) {
  if (!check_targets(target, N, min_id, V, device))
    return softcap_narrow_target_ids_on_device(target, min_id, V);
  return target.to(at::kInt).contiguous();
}

void check_forward_operands(const torch::Tensor &hidden, const torch::Tensor &weight) {
  TORCH_CHECK(hidden.is_cuda() && hidden.dim() == 2 && weight.dim() == 2,
              "hidden and weight must be 2-D CUDA tensors");
  const int64_t D = hidden.size(1);
  TORCH_CHECK(D > 0 && weight.size(0) > 0 && D % 8 == 0,
              "D must be a positive multiple of 8 and V positive");
}

// The single-segment GEMM hidden @ weight^T with a SoftcapEpi whose outputs the caller set.
template <Save kSave>
void run_forward(const torch::Tensor &hidden, const torch::Tensor &weight, SoftcapEpi<kSave> epi,
                 double output_multiplier, double softcap) {
  Launch l("softcap_linear_logp_sm100", hidden, weight, 1, false, false, pad64(hidden.size(1)));
  l.schedule(0, 0, /*lane_epilogue=*/true);
  epi.multiplier = static_cast<float>(output_multiplier);
  epi.cap = static_cast<float>(softcap);
  run(l, epi);
}

}  // namespace

// See softcap_wgmma_set_device_targets (SM90): the caller range-checks replayed ids itself.
void softcap_sm100_set_device_targets(bool on) {
  g_device_targets.store(on);
}

// hidden [N, D], weight [V, D] BF16, target [N]. Returns (logp, lse) or, with partials_only, the
// per-canonical-tile (max, sum, target score) [tiles, N] and, with save_projection, the BF16
// projection [N, V].
std::vector<torch::Tensor> softcap_linear_logp_sm100_forward(
    torch::Tensor hidden, torch::Tensor weight, torch::Tensor target,
    torch::optional<torch::Tensor> bias, double output_multiplier, double softcap,
    bool partials_only, bool save_projection) {
  check_softcap(output_multiplier, softcap);
  TORCH_CHECK(!bias.has_value(), "the SM100 softcap LM-head kernel is bias-free");
  TORCH_CHECK(!save_projection || partials_only, "projection cache requires shard partials");
  check_forward_operands(hidden, weight);
  const c10::cuda::CUDAGuard guard(hidden.device());
  const int64_t N = hidden.size(0), V = weight.size(0);
  const auto ids = narrow_targets(target, N, partials_only ? -1 : 0, V, hidden.device());
  const auto f32 = hidden.options().dtype(at::kFloat);
  const int64_t tiles = (V + kCanon - 1) / kCanon;
  torch::Tensor part_max, part_sum, part_zt;
  if (partials_only) {
    part_max = torch::empty({tiles, N}, f32);
    part_sum = torch::empty({tiles, N}, f32);
    part_zt = torch::empty({tiles, N}, f32);
  } else {  // interleaved: the layout of the merge kernel's fast path
    const auto packed = torch::empty({tiles, 3, N}, f32);
    part_max = packed.select(1, 0);
    part_sum = packed.select(1, 1);
    part_zt = packed.select(1, 2);
  }
  torch::Tensor projection;
  if (save_projection) projection = torch::empty({N, V}, hidden.options());
  if (N > 0) {
    auto forward = [&](auto epi) {
      epi.target = ids.data_ptr<int>();
      epi.part_max = part_max.data_ptr<float>();
      epi.part_sum = part_sum.data_ptr<float>();
      epi.part_zt = part_zt.data_ptr<float>();
      epi.part_ld = partials_only ? N : 3 * N;
      run_forward(hidden, weight, epi, output_multiplier, softcap);
    };
    if (save_projection) {
      Out out(projection, N, V, at::kBFloat16, "projection");
      SoftcapEpi<Save::kProjection> epi{};
      epi.saved = out.map;
      forward(epi);
      out.finish();
    } else {
      forward(SoftcapEpi<Save::kNone>{});
    }
  }
  if (save_projection) return {part_max, part_sum, part_zt, projection};
  if (partials_only) return {part_max, part_sum, part_zt};
  return merge_softcap_linear_logp_sm90(part_max, part_sum, part_zt);
}

// First half of a sampled step: the forward before its targets are known. Returns
//   logits   FP32 [N, V], the softcapped projection, for the sampler (which may overwrite it);
//   z        BF16 [N, V], the same values;
//   partials FP32 [tiles, 3, N], (max, sum, 0) of every canonical tile with no target.
// softcap_sampled_logp_sm100(z, partials, ids) then gives the bits of
// softcap_linear_logp_sm100(hidden, weight, ids) without another product. z and partials are written
// to `z_out` / `partials_out` when given (static buffers of a CUDA graph).
std::vector<torch::Tensor> softcap_sample_sm100(torch::Tensor hidden, torch::Tensor weight,
                                                double output_multiplier, double softcap,
                                                torch::optional<torch::Tensor> z_out,
                                                torch::optional<torch::Tensor> partials_out) {
  check_softcap(output_multiplier, softcap);
  check_forward_operands(hidden, weight);
  const c10::cuda::CUDAGuard guard(hidden.device());
  const int64_t N = hidden.size(0), V = weight.size(0), tiles = (V + kCanon - 1) / kCanon;
  const auto f32 = hidden.options().dtype(at::kFloat);
  const auto logits = torch::empty({N, V}, f32);
  const auto z = z_out.has_value() ? *z_out : torch::empty({N, V}, hidden.options());
  const auto partials = partials_out.has_value() ? *partials_out : torch::empty({tiles, 3, N}, f32);
  TORCH_CHECK(partials.device() == hidden.device() && partials.scalar_type() == at::kFloat &&
                  partials.sizes() == at::IntArrayRef({tiles, 3, N}) && partials.is_contiguous(),
              "partials_out must be a contiguous FP32 [tiles, 3, N] tensor on the hidden device");
  Out out(z, N, V, at::kBFloat16, "z_out"), out32(logits, N, V, at::kFloat, "logits");
  if (N == 0) return {logits, z, partials};
  SoftcapEpi<Save::kSample> epi{};
  epi.saved = out.map;
  epi.logits = out32.map;
  epi.part_max = partials.data_ptr<float>();
  epi.part_sum = epi.part_max + N;
  epi.part_zt = epi.part_sum + N;
  epi.part_ld = 3 * N;
  run_forward(hidden, weight, epi, output_multiplier, softcap);
  out.finish();
  out32.finish();
  return {logits, z, partials};
}

// Second half: (logp, lse) of target [N] from the first N rows of softcap_sample_sm100's z and
// partials, which it leaves unchanged. With flag (int32 [1]) the ids are not read back: the third
// result, status int32 [N], is flag, plus flag_bit where the id is outside [0, V).
std::vector<torch::Tensor> softcap_sampled_logp_sm100(torch::Tensor z, torch::Tensor partials,
                                                      torch::Tensor target,
                                                      torch::optional<torch::Tensor> flag,
                                                      int64_t flag_bit) {
  TORCH_CHECK(z.is_cuda() && z.dim() == 2 && z.scalar_type() == at::kBFloat16 && z.size(1) > 0 &&
                  z.stride(1) == 1,
              "z must be a row-major BF16 [N, V] CUDA tensor");
  const c10::cuda::CUDAGuard guard(z.device());
  const int64_t N = z.size(0), V = z.size(1), tiles = (V + kCanon - 1) / kCanon;
  TORCH_CHECK(partials.device() == z.device() && partials.scalar_type() == at::kFloat &&
                  partials.sizes() == at::IntArrayRef({tiles, 3, N}) &&
                  (N == 0 || partials.stride(2) == 1),
              "partials must be the FP32 [tiles, 3, N] tensor of softcap_sample_sm100");
  TORCH_CHECK(!flag.has_value() || (flag->device() == z.device() && flag->numel() == 1 &&
                                    flag->scalar_type() == at::kInt),
              "flag must be one int32 on the device of z");
  const int64_t smem = 2 * tiles * static_cast<int64_t>(sizeof(float));
  TORCH_CHECK(N <= INT_MAX - 256 && smem <= kMaxStepSmem, "too many rows or vocabulary tiles");
  check_targets(target, N, 0, V, z.device(), /*on_device=*/flag.has_value());
  const auto ids = target.contiguous();
  const auto logp = torch::empty({N}, partials.options()), lse = torch::empty_like(logp);
  torch::Tensor status;
  if (flag.has_value()) status = torch::empty({N}, flag->options());
  if (N > 0) {
    static std::atomic<uint64_t> configured{0};
    const int dev = z.get_device();
    if (dev >= 64 || !(configured.load() >> dev & 1)) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(sampled_logp_kernel,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(kMaxStepSmem)));
      if (dev < 64) configured.fetch_or(uint64_t(1) << dev);
    }
    sampled_logp_kernel<<<static_cast<unsigned>(N), 32 * kStepWarps, static_cast<size_t>(smem),
                          at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const uint16_t *>(z.data_ptr()), z.stride(0), partials.data_ptr<float>(),
        partials.stride(0), partials.stride(1), ids.data_ptr(), ids.scalar_type() == at::kLong,
        static_cast<int>(V), static_cast<int>(tiles), logp.data_ptr<float>(),
        lse.data_ptr<float>(), flag.has_value() ? flag->data_ptr<int>() : nullptr,
        static_cast<int>(flag_bit), status.defined() ? status.data_ptr<int>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (status.defined()) return {logp, lse, status};
  return {logp, lse};
}

// out [N, Vt] = the BF16 projection hidden @ w_tile^T, the words save_projection caches.
torch::Tensor softcap_projection_sm100(torch::Tensor hidden, torch::Tensor w_tile,
                                       torch::Tensor out) {
  TORCH_CHECK(hidden.is_cuda() && hidden.dim() == 2 && w_tile.dim() == 2,
              "softcap projection operands must be 2-D CUDA tensors");
  const c10::cuda::CUDAGuard guard(hidden.device());
  const int64_t N = hidden.size(0), V = w_tile.size(0);
  Out o(out, N, V, at::kBFloat16, "projection output");
  if (N == 0 || V == 0) return out;
  Launch l("softcap_projection_sm100", hidden, w_tile, 1, false, false, pad64(hidden.size(1)));
  l.schedule(0, 0);
  run(l, StoreEpi<false>{{}, o.map, 1.0f, true, nullptr, 0});
  o.finish();
  return out;
}

// One vocabulary tile of the dHidden fold: g = (first ? +0 : gh_f32) + dx[:, :Vt] @ w_tile, stored
// to gh_f32 [N, D] (FP32) or, on the last tile, rounded once to out_bf16.
torch::Tensor softcap_dh_sm100(torch::Tensor dx, torch::Tensor w_tile, torch::Tensor gh_f32,
                               torch::Tensor out_bf16, bool first, bool last) {
  TORCH_CHECK(dx.is_cuda() && dx.dim() == 2 && w_tile.dim() == 2,
              "softcap dH operands must be 2-D CUDA tensors");
  const c10::cuda::CUDAGuard guard(dx.device());
  const int64_t N = dx.size(0), Vt = w_tile.size(0), D = w_tile.size(1);
  TORCH_CHECK(Vt >= 1 && Vt <= dx.size(1), "dx must hold at least Vt >= 1 columns");
  const float *carry = nullptr;
  int64_t ld = 0;
  if (!first) {
    TORCH_CHECK(gh_f32.is_cuda() && gh_f32.device() == dx.device() &&
                    gh_f32.scalar_type() == at::kFloat && gh_f32.dim() == 2 &&
                    gh_f32.size(0) == N && gh_f32.size(1) == D && gh_f32.stride(1) == 1 &&
                    gh_f32.stride(0) % 4 == 0 &&
                    reinterpret_cast<uintptr_t>(gh_f32.data_ptr()) % 16 == 0,
                "gh_f32 must be a row-major FP32 [N, D] tensor with 16-byte aligned rows");
    carry = gh_f32.data_ptr<float>();
    ld = gh_f32.stride(0);
  }
  torch::Tensor result = last ? out_bf16 : gh_f32;
  Out o(result, N, D, last ? at::kBFloat16 : at::kFloat, last ? "out_bf16" : "gh_f32");
  if (N == 0) return result;
  Launch l("softcap_dh_sm100", dx.narrow(1, 0, Vt), w_tile, 1, false, true, pad64(Vt));
  l.schedule(0, 0);
  if (last) run(l, StoreEpi<false>{{}, o.map, 1.0f, true, carry, ld});
  else run(l, StoreEpi<true>{{}, o.map, 1.0f, true, carry, ld});
  o.finish();
  return result;
}

// out [Vt, D] = bf16(dW) with dW = sum over 256-row blocks of dx[block, :Vt]^T @ x[block], one
// FP32 chain per block, blocks added in ascending order. Row-chunked calls keep the FP32 fold in
// `carry` [>= Vt, D]: carry_in continues from it, !final_store writes it instead of out.
torch::Tensor softcap_dw_sm100(torch::Tensor dx, torch::Tensor x, torch::Tensor out, int64_t n_rows,
                               torch::optional<torch::Tensor> carry, bool carry_in,
                               bool final_store) {
  TORCH_CHECK(dx.is_cuda() && dx.dim() == 2 && x.dim() == 2 && out.dim() == 2,
              "softcap dW operands must be 2-D CUDA tensors");
  const c10::cuda::CUDAGuard guard(dx.device());
  const int64_t Vt = out.size(0), D = out.size(1);
  TORCH_CHECK(n_rows >= 0 && n_rows <= dx.size(0) && n_rows <= x.size(0) && Vt <= dx.size(1) &&
                  x.size(1) == D,
              "softcap dW: operand shapes do not match");
  if (Vt == 0 || D == 0) return out;
  torch::Tensor fold;
  if (carry_in || !final_store) {
    TORCH_CHECK(carry.has_value() && carry->defined() && carry->is_cuda() &&
                    carry->device() == dx.device() && carry->scalar_type() == at::kFloat &&
                    carry->dim() == 2 && carry->size(0) >= Vt && carry->size(1) == D &&
                    carry->stride(1) == 1 && carry->stride(0) % 4 == 0 &&
                    reinterpret_cast<uintptr_t>(carry->data_ptr()) % 16 == 0,
                "carry must be a row-major FP32 [>= Vt, D] tensor with 16-byte aligned rows");
    TORCH_CHECK(n_rows > 0 && (final_store || n_rows % kDwRows == 0),
                "a non-final row chunk must hold whole 256-row blocks");
    fold = carry->narrow(0, 0, Vt);
  }
  if (n_rows == 0) return out.zero_();
  Out o(final_store ? out : fold, Vt, D, final_store ? at::kBFloat16 : at::kFloat, "dW output");
  const int64_t blocks = (n_rows + kDwRows - 1) / kDwRows;
  Launch l("softcap_dw_sm100", dx.narrow(0, 0, n_rows).narrow(1, 0, Vt), x.narrow(0, 0, n_rows),
           blocks, true, true, blocks * kDwRows, Fold::kChain);
  if (carry_in) {
    l.p.carry = fold.data_ptr<float>();
    l.p.ld_carry = fold.stride(0);
  }
  l.schedule(0, 0);
  if (final_store) run(l, StoreEpi<false>{{}, o.map, 1.0f, true, nullptr, 0});
  else run(l, StoreEpi<true>{{}, o.map, 1.0f, true, nullptr, 0});
  o.finish();
  return out;
}

// Exhaustive gate of the fast epilogue on the current device; see selftest_kernel.
torch::Tensor softcap_sm100_epilogue_selftest(std::vector<double> multipliers, double softcap) {
  std::vector<float> m;
  for (double x : multipliers) {
    check_softcap(x, softcap);
    m.push_back(static_cast<float>(x));
  }
  const auto opts = torch::TensorOptions().device(torch::kCUDA, at::cuda::current_device());
  auto mult = torch::from_blob(m.data(), {static_cast<int64_t>(m.size())}, at::kFloat).to(opts);
  auto counts = torch::zeros({3}, opts.dtype(at::kLong));
  selftest_kernel<<<64, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      mult.data_ptr<float>(), static_cast<int>(m.size()), static_cast<float>(softcap),
      reinterpret_cast<unsigned long long *>(counts.data_ptr<int64_t>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return counts.cpu();
}
