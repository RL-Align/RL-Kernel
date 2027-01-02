// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
#pragma once

#include "kernel_operator.h"

namespace det_attn {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
// D=128 on dav-3510: match the two-repeat FP32 ReduceSum tree exactly.
// Keep each product separate from the add. Pack one scalar per key without
// returning to the scalar pipe after every dot product.
__simd_vf__ inline void DotTile128(__ubuf__ float* out, __ubuf__ float* q,
                                  __ubuf__ float* k, uint16_t count)
{
    using namespace AscendC;
    Reg::MaskReg all = Reg::CreateMask<float>();
    Reg::RegTensor<float> q0, q1, lo, hi;
    Reg::UnalignReg packed;
    Reg::LoadAlign(q0, q);
    Reg::LoadAlign(q1, q + 64);
    for (uint16_t i = 0; i < count; ++i) {
        Reg::LoadAlign(lo, k + i * 128);
        Reg::LoadAlign(hi, k + i * 128 + 64);
        Reg::Mul(lo, q0, lo, all);
        Reg::Mul(hi, q1, hi, all);
        Reg::Add(lo, lo, hi, all);
        Reg::Reduce<ReduceType::SUM>(lo, lo, all);
        Reg::StoreUnAlign(out, lo, packed, 1);
    }
    Reg::StoreUnAlignPost(out, packed, 0);
}

// Each lane holds one output channel across the entire ordered key loop.
// Masked or underflowed probabilities must leave the accumulator untouched.
template <bool Grad = false>
__simd_vf__ inline void Accumulate128(__ubuf__ float* out, __ubuf__ float* p,
                                      __ubuf__ float* v, uint16_t count,
                                      __ubuf__ float* raw)
{
    using namespace AscendC;
    Reg::MaskReg all = Reg::CreateMask<float>();
    Reg::MaskReg live;
    Reg::RegTensor<float> a, b, weight, x, y;
    Reg::LoadAlign(a, out);
    Reg::LoadAlign(b, out + 64);
    for (uint16_t i = 0; i < count; ++i) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight, p + i);
        if constexpr (Grad) {
            // Keep the backward mask tied to exp(score - max), even when dS rounds to zero.
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(x, raw + i);
            Reg::CompareScalar<float, CMPMODE::NE>(live, x, 0.0f, all);
        } else {
            Reg::CompareScalar<float, CMPMODE::NE>(live, weight, 0.0f, all);
        }
        Reg::LoadAlign(x, v + i * 128);
        Reg::LoadAlign(y, v + i * 128 + 64);
        Reg::Mul(x, x, weight, live);
        Reg::Mul(y, y, weight, live);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a, a, x, live);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(b, b, y, live);
    }
    Reg::StoreAlign(out, a, all);
    Reg::StoreAlign(out + 64, b, all);
}

// One query contributes to all keys in one tile. No reduction across queries:
// each accumulator is still updated in (query, group) order, without FMAs.
__simd_vf__ inline void Outer128(__ubuf__ float* out, __ubuf__ float* weights,
                                 __ubuf__ float* row, uint16_t count)
{
    using namespace AscendC;
    Reg::MaskReg all = Reg::CreateMask<float>();
    Reg::MaskReg live;
    Reg::RegTensor<float> lo, hi, a, b, weight, x, y;
    Reg::LoadAlign(lo, row);
    Reg::LoadAlign(hi, row + 64);
    for (uint16_t i = 0; i < count; ++i) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight, weights + i);
        Reg::CompareScalar<float, CMPMODE::NE>(live, weight, 0.0f, all);
        Reg::LoadAlign(a, out + i * 128);
        Reg::LoadAlign(b, out + i * 128 + 64);
        Reg::Mul(x, lo, weight, live);
        Reg::Mul(y, hi, weight, live);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a, a, x, live);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(b, b, y, live);
        Reg::StoreAlign(out + i * 128, a, all);
        Reg::StoreAlign(out + i * 128 + 64, b, all);
    }
}
#endif

__aicore__ inline bool TryDotTile(AscendC::LocalTensor<float> out,
                                 AscendC::LocalTensor<float> q,
                                 AscendC::LocalTensor<float> k,
                                 uint32_t dim, uint32_t count)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (dim == 128 && count != 0) {
        DotTile128((__ubuf__ float*)out.GetPhyAddr(), (__ubuf__ float*)q.GetPhyAddr(),
                   (__ubuf__ float*)k.GetPhyAddr(), static_cast<uint16_t>(count));
        AscendC::PipeBarrier<PIPE_V>();
        return true;
    }
#endif
    return false;
}
}  // namespace det_attn
