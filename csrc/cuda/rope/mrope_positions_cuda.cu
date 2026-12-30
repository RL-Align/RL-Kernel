// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Qwen4 mRoPE vision position ids for a packed batch (QW4-59).
//
// Byte-equal to rl_engine.reference.rope.mrope_positions.mrope_vision_positions
// on packed input_ids [T] split by cu_seqlens [B + 1]. A text token takes the
// next position on all three axes. A run of image or video pad tokens that
// starts at position c with merged grid (gh, gw) gives its k-th token
// (c, c + k / gw, c + k % gw) and moves the next position to c + max(gh, gw).
// Image rows and video frames are consumed in reading order across the batch.
//
// Two launches, one CTA per sequence:
//   1. count the image and video pad runs of each sequence and check
//      cu_seqlens and the grid rows into a stage-1 error word;
//   2. if stage 1 recorded any error (bad cu_seqlens or bad grids), forward
//      those bits to the returned error word and return immediately so
//      overlapping cu_seqlens ranges never execute concurrent writes; otherwise
//      walk each sequence in tiles of kTile tokens. Block scans give each token
//      its run number (and so its grid), the start of its run and the position
//      before it; a run adds max(gh, gw) at its last token.
// Between the launches the host turns the counts into each sequence's first
// image and first frame with an exclusive cumsum. All arithmetic is on
// integers, so the output does not depend on the tile size, the launch shape
// or the other sequences in the batch. Invalid input sets bits in an error word
// instead of trapping; the Python wrapper raises on them.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include <cstdint>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kItems = 4;
constexpr int64_t kTile = kThreads * kItems;

constexpr int kText = 0;
constexpr int kImage = 1;
constexpr int kVideo = 2;

// Error bits; rl_engine/backends/cuda/rope/mrope_positions.py decodes them.
constexpr int kBadCuSeqlens = 1 << 0;
constexpr int kBadGrid = 1 << 1;
constexpr int kRunLengthMismatch = 1 << 2;
constexpr int kExtraImageRun = 1 << 3;
constexpr int kExtraVideoRun = 1 << 4;
constexpr int kUnusedImageGrid = 1 << 5;
constexpr int kUnusedVideoGrid = 1 << 6;

struct MaxOp {
  __device__ __forceinline__ int64_t operator()(int64_t a, int64_t b) const {
    return a > b ? a : b;
  }
};

__device__ __forceinline__ int token_type(int64_t id, int64_t image_id, int64_t video_id) {
  if (id == image_id) {
    return kImage;
  }
  if (id == video_id) {
    return kVideo;
  }
  return kText;
}

// Sequence b's token range, clamped so that a bad cu_seqlens never reads out of
// bounds. Kernel 1 flags the bad cu_seqlens itself.
__device__ __forceinline__ void sequence_range(
    const int64_t* cu, int64_t b, int64_t num_tokens, int64_t& lo, int64_t& hi) {
  lo = min(max(cu[b], int64_t{0}), num_tokens);
  hi = min(max(cu[b + 1], lo), num_tokens);
}

__device__ __forceinline__ bool grid_row_ok(const int64_t* row, int64_t merge, bool image) {
  const int64_t t = row[0];
  const int64_t h = row[1];
  const int64_t w = row[2];
  const bool t_ok = image ? t == 1 : t >= 1;
  return t_ok && h >= merge && w >= merge && h % merge == 0 && w % merge == 0;
}

__global__ void __launch_bounds__(kThreads) count_runs_kernel(
    const int64_t* __restrict__ ids,
    const int64_t* __restrict__ cu,
    const int64_t num_tokens,
    const int64_t* __restrict__ image_grid,  // [num_images, 3]
    const int64_t num_images,
    const int64_t* __restrict__ video_grid,  // [num_videos, 3]
    const int64_t num_videos,
    const int64_t merge,
    const int64_t image_id,
    const int64_t video_id,
    int64_t* __restrict__ counts,  // [num_seqs, 2]: image runs, video runs
    int* __restrict__ stage1_error) {
  using Reduce = cub::BlockReduce<int64_t, kThreads>;
  __shared__ typename Reduce::TempStorage reduce_storage;

  const int64_t b = blockIdx.x;
  const int64_t num_seqs = gridDim.x;
  if (threadIdx.x == 0) {
    const int64_t start = cu[b];
    const int64_t end = cu[b + 1];
    const bool bad = end <= start || start < 0 || end > num_tokens || (b == 0 && start != 0) ||
                     (b == num_seqs - 1 && end != num_tokens);
    if (bad) {
      atomicOr(stage1_error, kBadCuSeqlens);
    }
  }
  if (b == 0) {
    for (int64_t g = threadIdx.x; g < num_images; g += kThreads) {
      if (!grid_row_ok(image_grid + 3 * g, merge, true)) {
        atomicOr(stage1_error, kBadGrid);
      }
    }
    for (int64_t g = threadIdx.x; g < num_videos; g += kThreads) {
      if (!grid_row_ok(video_grid + 3 * g, merge, false)) {
        atomicOr(stage1_error, kBadGrid);
      }
    }
  }

  int64_t lo = 0;
  int64_t hi = 0;
  sequence_range(cu, b, num_tokens, lo, hi);
  int64_t image_runs = 0;
  int64_t video_runs = 0;
  for (int64_t i = lo + threadIdx.x; i < hi; i += kThreads) {
    const int type = token_type(ids[i], image_id, video_id);
    if (type == kText || (i > lo && token_type(ids[i - 1], image_id, video_id) == type)) {
      continue;
    }
    if (type == kImage) {
      ++image_runs;
    } else {
      ++video_runs;
    }
  }
  const int64_t image_total = Reduce(reduce_storage).Sum(image_runs);
  __syncthreads();
  const int64_t video_total = Reduce(reduce_storage).Sum(video_runs);
  if (threadIdx.x == 0) {
    counts[2 * b] = image_total;
    counts[2 * b + 1] = video_total;
  }
}

// Index of the video that holds frame f: the first v with frame_end[v] > f.
__device__ __forceinline__ int64_t video_of_frame(
    const int64_t* frame_end, int64_t num_videos, int64_t f) {
  int64_t lo = 0;
  int64_t hi = num_videos - 1;
  while (lo < hi) {
    const int64_t mid = (lo + hi) / 2;
    if (frame_end[mid] > f) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo;
}

__global__ void __launch_bounds__(kThreads) positions_kernel(
    const int64_t* __restrict__ ids,
    const int64_t* __restrict__ cu,
    const int64_t num_tokens,
    const int64_t* __restrict__ image_grid,
    const int64_t num_images,
    const int64_t* __restrict__ video_grid,
    const int64_t* __restrict__ frame_end,  // [num_videos], inclusive cumsum of t
    const int64_t num_videos,
    const int64_t merge,
    const int64_t image_id,
    const int64_t video_id,
    const int64_t* __restrict__ counts,     // [num_seqs, 2]
    const int64_t* __restrict__ first_run,  // [num_seqs, 2], exclusive cumsum of counts
    int64_t* __restrict__ positions,        // [3, num_tokens]
    int64_t* __restrict__ deltas,           // [num_seqs]
    const int* __restrict__ stage1_error,
    int* __restrict__ error) {
  using Scan = cub::BlockScan<int64_t, kThreads>;
  __shared__ typename Scan::TempStorage scan_storage;

  // Stage 1 is stream-ordered before this kernel and stage1_error is read-only
  // here, so all threads observe the same value without racing on *error.
  const int pre_err = *stage1_error;
  if (pre_err != 0) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      *error = pre_err;
    }
    return;
  }

  const int64_t b = blockIdx.x;
  int64_t lo = 0;
  int64_t hi = 0;
  sequence_range(cu, b, num_tokens, lo, hi);
  const int64_t first_image = first_run[2 * b];
  const int64_t first_frame = first_run[2 * b + 1];
  const int64_t num_frames = num_videos > 0 ? frame_end[num_videos - 1] : 0;

  // Identical in every thread: block aggregates of the tiles already done.
  int64_t pos_before_tile = 0;
  int64_t image_runs_before_tile = 0;
  int64_t video_runs_before_tile = 0;
  int64_t last_run_start_before_tile = -1;

  for (int64_t tile = lo; tile < hi; tile += kTile) {
    int type[kItems];
    int64_t image_run[kItems];
    int64_t video_run[kItems];
    int64_t run_start[kItems];
    for (int j = 0; j < kItems; ++j) {
      const int64_t i = tile + threadIdx.x * kItems + j;
      type[j] = i < hi ? token_type(ids[i], image_id, video_id) : kText;
      const bool starts = type[j] != kText &&
                          (i == lo || token_type(ids[i - 1], image_id, video_id) != type[j]);
      image_run[j] = starts && type[j] == kImage;
      video_run[j] = starts && type[j] == kVideo;
      run_start[j] = starts ? i : -1;
    }
    // Inclusive counts of run starts give each pad token its run number; the
    // inclusive max of start indices gives the start of its run.
    int64_t image_runs_in_tile = 0;
    int64_t video_runs_in_tile = 0;
    int64_t last_run_start_in_tile = -1;
    Scan(scan_storage).InclusiveSum(image_run, image_run, image_runs_in_tile);
    __syncthreads();
    Scan(scan_storage).InclusiveSum(video_run, video_run, video_runs_in_tile);
    __syncthreads();
    Scan(scan_storage).InclusiveScan(run_start, run_start, MaxOp(), last_run_start_in_tile);
    __syncthreads();

    int64_t gh[kItems];
    int64_t gw[kItems];
    int64_t step[kItems];
    for (int j = 0; j < kItems; ++j) {
      const int64_t i = tile + threadIdx.x * kItems + j;
      gh[j] = 1;
      gw[j] = 1;
      step[j] = 0;
      if (i >= hi) {
        continue;
      }
      if (type[j] == kText) {
        step[j] = 1;
        continue;
      }
      run_start[j] = max(run_start[j], last_run_start_before_tile);
      const int64_t* row = nullptr;
      if (type[j] == kImage) {
        const int64_t g = first_image + image_runs_before_tile + image_run[j] - 1;
        if (g < num_images) {
          row = image_grid + 3 * g;
        } else {
          atomicOr(error, kExtraImageRun);
        }
      } else {
        const int64_t f = first_frame + video_runs_before_tile + video_run[j] - 1;
        if (f < num_frames) {
          row = video_grid + 3 * video_of_frame(frame_end, num_videos, f);
        } else {
          atomicOr(error, kExtraVideoRun);
        }
      }
      // Kernel 1 flags rows below the merge size; keep the divisions defined.
      if (row != nullptr && row[1] >= merge && row[2] >= merge) {
        gh[j] = row[1] / merge;
        gw[j] = row[2] / merge;
      }
      const bool run_ends = i + 1 == hi || token_type(ids[i + 1], image_id, video_id) != type[j];
      if (run_ends) {
        step[j] = max(gh[j], gw[j]);
        if (i - run_start[j] + 1 != gh[j] * gw[j]) {
          atomicOr(error, kRunLengthMismatch);
        }
      }
    }

    int64_t pos[kItems];
    int64_t steps_in_tile = 0;
    Scan(scan_storage).ExclusiveSum(step, pos, steps_in_tile);
    __syncthreads();
    for (int j = 0; j < kItems; ++j) {
      const int64_t i = tile + threadIdx.x * kItems + j;
      if (i >= hi) {
        continue;
      }
      const int64_t c = pos_before_tile + pos[j];
      int64_t ph = c;
      int64_t pw = c;
      if (type[j] != kText) {
        const int64_t k = i - run_start[j];
        ph = c + k / gw[j];
        pw = c + k % gw[j];
      }
      positions[i] = c;
      positions[num_tokens + i] = ph;
      positions[2 * num_tokens + i] = pw;
    }

    pos_before_tile += steps_in_tile;
    image_runs_before_tile += image_runs_in_tile;
    video_runs_before_tile += video_runs_in_tile;
    last_run_start_before_tile = max(last_run_start_before_tile, last_run_start_in_tile);
  }

  if (threadIdx.x == 0) {
    deltas[b] = pos_before_tile - (hi - lo);
    // The last sequence ends the reading order: every grid must have a run by now.
    if (b == static_cast<int64_t>(gridDim.x) - 1) {
      if (first_image + counts[2 * b] < num_images) {
        atomicOr(error, kUnusedImageGrid);
      }
      if (first_frame + counts[2 * b + 1] < num_frames) {
        atomicOr(error, kUnusedVideoGrid);
      }
    }
  }
}

void check_index_tensor(const torch::Tensor& t, const torch::Tensor& like, const char* name,
                        int64_t dim) {
  TORCH_CHECK(t.is_cuda() && t.device() == like.device(), "mrope_vision_positions_cuda: ", name,
              " must be on ", like.device());
  TORCH_CHECK(t.scalar_type() == torch::kInt64 && t.is_contiguous() && t.dim() == dim,
              "mrope_vision_positions_cuda: ", name, " must be a contiguous ", dim,
              "-D int64 tensor");
}

}  // namespace

std::vector<torch::Tensor> mrope_vision_positions_cuda(
    torch::Tensor input_ids,
    torch::Tensor cu_seqlens,
    torch::Tensor image_grid_thw,
    torch::Tensor video_grid_thw,
    int64_t image_token_id,
    int64_t video_token_id,
    int64_t spatial_merge_size) {
  check_index_tensor(input_ids, input_ids, "input_ids", 1);
  check_index_tensor(cu_seqlens, input_ids, "cu_seqlens", 1);
  check_index_tensor(image_grid_thw, input_ids, "image_grid_thw", 2);
  check_index_tensor(video_grid_thw, input_ids, "video_grid_thw", 2);
  TORCH_CHECK(image_grid_thw.size(1) == 3 && video_grid_thw.size(1) == 3,
              "mrope_vision_positions_cuda: grids must have shape [N, 3]");
  TORCH_CHECK(cu_seqlens.size(0) >= 2,
              "mrope_vision_positions_cuda: cu_seqlens must hold at least one sequence");
  TORCH_CHECK(image_token_id != video_token_id,
              "mrope_vision_positions_cuda: image and video token ids must differ");
  TORCH_CHECK(spatial_merge_size >= 1,
              "mrope_vision_positions_cuda: spatial_merge_size must be positive");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input_ids));
  const int64_t num_tokens = input_ids.size(0);
  const int64_t num_seqs = cu_seqlens.size(0) - 1;
  const int64_t num_images = image_grid_thw.size(0);
  const int64_t num_videos = video_grid_thw.size(0);
  TORCH_CHECK(num_seqs <= INT32_MAX, "mrope_vision_positions_cuda: too many sequences");

  auto positions = torch::empty({3, num_tokens}, input_ids.options());
  auto deltas = torch::empty({num_seqs}, input_ids.options());
  auto counts = torch::empty({num_seqs, 2}, input_ids.options());
  auto error_buf = torch::zeros({2}, input_ids.options().dtype(torch::kInt32));
  auto error = error_buf.narrow(0, 0, 1);
  int* const error_ptr = error_buf.data_ptr<int>();
  int* const stage1_error_ptr = error_ptr + 1;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto grid = static_cast<unsigned int>(num_seqs);

  count_runs_kernel<<<grid, kThreads, 0, stream>>>(
      input_ids.data_ptr<int64_t>(),
      cu_seqlens.data_ptr<int64_t>(),
      num_tokens,
      image_grid_thw.data_ptr<int64_t>(),
      num_images,
      video_grid_thw.data_ptr<int64_t>(),
      num_videos,
      spatial_merge_size,
      image_token_id,
      video_token_id,
      counts.data_ptr<int64_t>(),
      stage1_error_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Integer cumsums are exact, so these stream-ordered ATen ops are deterministic.
  const auto first_run = counts.cumsum(0) - counts;
  const auto frame_end = video_grid_thw.select(1, 0).cumsum(0).contiguous();

  positions_kernel<<<grid, kThreads, 0, stream>>>(
      input_ids.data_ptr<int64_t>(),
      cu_seqlens.data_ptr<int64_t>(),
      num_tokens,
      image_grid_thw.data_ptr<int64_t>(),
      num_images,
      video_grid_thw.data_ptr<int64_t>(),
      frame_end.data_ptr<int64_t>(),
      num_videos,
      spatial_merge_size,
      image_token_id,
      video_token_id,
      counts.data_ptr<int64_t>(),
      first_run.data_ptr<int64_t>(),
      positions.data_ptr<int64_t>(),
      deltas.data_ptr<int64_t>(),
      stage1_error_ptr,
      error_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {positions, deltas, error};
}
