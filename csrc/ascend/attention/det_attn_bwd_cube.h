// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
#pragma once

// Cube-Vector accelerated deterministic attention backward for BF16 on dav-2201.
// Preserves strict determinism, batch-invariance, and padding-invariance:
//   - Q @ K^T: exact 1-term BF16xBF16 -> FP32 Cube Mmad (BK=64 ascending).
//   - dO @ V^T: 2-term BF16 (dO_hi + dO_lo) x V^T -> FP32 Cube Mmad (~16-bit mantissa).
//   - Softmax + rowSum + dS: keyBegin-anchored TILE_N=64 Vector FP32 pass emitting
//     2-term BF16 (P_hi, P_lo) and (dS_hi, dS_lo) in shifted [0..SkvPad) layout.
//   - dQ = (dS_hi, dS_lo) @ K_sh: 2-term Cube Mmad (BK=64 ascending) -> Fixpipe F322BF16.
//   - dK = (dS_hi^T, dS_lo^T) @ Q and dV = (P_hi^T, P_lo^T) @ (dO_hi, dO_lo):
//     batched Cube Mmad over ascending (g, q0) without cross-block atomics -> Fixpipe F322BF16.

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include "kernel_operator.h"

namespace det_attn_bwd_cube {

constexpr uint32_t FRAC = 16;
constexpr uint32_t FRAC_ELEMS = 256;
constexpr uint32_t BM = 64;
constexpr uint32_t BN = 128;
constexpr uint32_t BK = 64;
constexpr uint32_t CUBE_BLOCKS = 24;
constexpr uint32_t SOFTMAX_TILE = 64;
constexpr uint32_t UB_CACHE_MAX_KEYS = 4096;
constexpr float NEG_INF_F = -3.402823466e+38f;
constexpr uint32_t NF_FLAG_STRIDE = 16;  // 16 int32 = 64B cacheline per (b, hkv)
constexpr uint32_t NF_SCAN_CHUNK = 4096;
constexpr int32_t FP32_BF16_OVF_THRESH = 0x7F7F8000;  // RNE tie to BF16 Inf

__aicore__ inline bool HasNonFiniteGroupAIC(GM_ADDR nfFlags, int64_t groupIdx)
{
    if (nfFlags == nullptr) {
        return false;
    }
    AscendC::GlobalTensor<int32_t> fg;
    fg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(nfFlags));
    const int64_t off = groupIdx * NF_FLAG_STRIDE;
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                      AscendC::DcciDst::CACHELINE_OUT>(fg[off]);
    return fg.GetValue(off) != 0;
}

__aicore__ inline void CopyNdToL1Nz(const AscendC::LocalTensor<bfloat16_t>& dstL1,
                                    const AscendC::GlobalTensor<bfloat16_t>& srcGm,
                                    int64_t baseOffset,
                                    uint32_t rows,
                                    uint32_t cols,
                                    int64_t srcRowStride)
{
    if (srcRowStride <= 65535) {
        AscendC::Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = static_cast<uint16_t>(rows);
        params.dValue = static_cast<uint16_t>(cols);
        params.srcNdMatrixStride = 0;
        params.srcDValue = static_cast<uint16_t>(srcRowStride);
        params.dstNzC0Stride = static_cast<uint16_t>(rows);
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 0;
        AscendC::DataCopy(dstL1, srcGm[baseOffset], params);
    } else {
        AscendC::Nd2NzParams rowParams;
        rowParams.ndNum = 1;
        rowParams.nValue = 1;
        rowParams.dValue = static_cast<uint16_t>(cols);
        rowParams.srcNdMatrixStride = 0;
        rowParams.srcDValue = static_cast<uint16_t>(cols);
        rowParams.dstNzC0Stride = static_cast<uint16_t>(rows);
        rowParams.dstNzNStride = 1;
        rowParams.dstNzMatrixStride = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::DataCopy(
                dstL1[r * FRAC], srcGm[baseOffset + r * srcRowStride], rowParams);
        }
    }
}

__aicore__ inline void LoadL1ToL0A_NoTrans(const AscendC::LocalTensor<bfloat16_t>& a2,
                                           const AscendC::LocalTensor<bfloat16_t>& a1,
                                           uint32_t mBlocks, uint32_t kBlocks)
{
    for (uint32_t mb = 0; mb < mBlocks; ++mb) {
        AscendC::LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = static_cast<uint8_t>(kBlocks);
        p.srcStride = static_cast<uint16_t>(mBlocks);
        p.dstGap = 0;
        p.ifTranspose = false;
        AscendC::LoadData(a2[mb * kBlocks * FRAC_ELEMS], a1[mb * FRAC_ELEMS], p);
    }
}

__aicore__ inline void LoadL1ToL0A_Trans(const AscendC::LocalTensor<bfloat16_t>& a2,
                                         const AscendC::LocalTensor<bfloat16_t>& a1,
                                         uint32_t mBlocks, uint32_t kBlocks)
{
    AscendC::LoadData2DParams p;
    p.startIndex = 0;
    p.repeatTimes = static_cast<uint8_t>(mBlocks * kBlocks);
    p.srcStride = 1;
    p.dstGap = 0;
    p.ifTranspose = true;
    AscendC::LoadData(a2, a1, p);
}

__aicore__ inline void LoadL1ToL0B_RhsTrans(const AscendC::LocalTensor<bfloat16_t>& b2,
                                            const AscendC::LocalTensor<bfloat16_t>& b1,
                                            uint32_t kBlocks, uint32_t nBlocks)
{
    AscendC::LoadData2DParams p;
    p.startIndex = 0;
    p.repeatTimes = static_cast<uint8_t>(kBlocks * nBlocks);
    p.srcStride = 1;
    p.dstGap = 0;
    p.ifTranspose = false;
    AscendC::LoadData(b2, b1, p);
}

__aicore__ inline void LoadL1ToL0B_RhsNoTrans(const AscendC::LocalTensor<bfloat16_t>& b2,
                                              const AscendC::LocalTensor<bfloat16_t>& b1,
                                              uint32_t kBlocks, uint32_t nBlocks)
{
    for (uint32_t kb = 0; kb < kBlocks; ++kb) {
        AscendC::LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = static_cast<uint8_t>(nBlocks);
        p.srcStride = static_cast<uint16_t>(kBlocks);
        p.dstGap = 0;
        p.ifTranspose = true;
        AscendC::LoadData(b2[kb * nBlocks * FRAC_ELEMS], b1[kb * FRAC_ELEMS], p);
    }
}

// ---------------------------------------------------------------------------
// Vector helper 1: Split FP32 dO [B*Hq, Sq, D] -> BF16 dO_hi, dO_lo [B*Hq, SqPad, D]
// ---------------------------------------------------------------------------
class KernelSplitDoBf16 {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe, GM_ADDR dO, GM_ADDR dOHi, GM_ADDR dOLo,
                               int64_t B, int64_t Hq, int64_t Hkv,
                               int64_t Sq, int64_t SqPad, uint32_t D, GM_ADDR nfFlags)
    {
        dOGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dO));
        hiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dOHi));
        loGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dOLo));
        AscendC::GlobalTensor<int32_t> nfGm;
        if (nfFlags != nullptr) {
            nfGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(nfFlags));
        }

        constexpr uint32_t CHUNK_ROWS = 16;
        const uint32_t maxElems = CHUNK_ROWS * D;
        pipe.InitBuffer(inQ_, 2, maxElems * sizeof(float));
        pipe.InitBuffer(hiQ_, 2, maxElems * sizeof(bfloat16_t));
        pipe.InitBuffer(loQ_, 2, maxElems * sizeof(bfloat16_t));
        pipe.InitBuffer(tmpF_, maxElems * sizeof(float));
        pipe.InitBuffer(remF_, maxElems * sizeof(float));
        pipe.InitBuffer(nfBuf_, NF_FLAG_STRIDE * sizeof(int32_t));

        const auto evSMTE2 = pipe.AllocEventID<AscendC::HardEvent::S_MTE2>();
        const auto evMTE2S = pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();

        const int64_t gSize = Hq / Hkv;
        const int64_t totalHeads = B * Hq;
        const int64_t rowChunks = (SqPad + CHUNK_ROWS - 1) / CHUNK_ROWS;
        const int64_t items = totalHeads * rowChunks;
        int64_t lastGroup = -1;
        bool lastNf = false;

        for (int64_t item = AscendC::GetBlockIdx(); item < items; item += AscendC::GetBlockNum()) {
            const int64_t h = item / rowChunks;
            if (nfFlags != nullptr) {
                const int64_t b = h / Hq;
                const int64_t qh = h - b * Hq;
                const int64_t group = b * Hkv + qh / gSize;
                if (group != lastGroup) {
                    auto nfL = nfBuf_.Get<int32_t>();
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
                    AscendC::DataCopy(nfL, nfGm[group * NF_FLAG_STRIDE], NF_FLAG_STRIDE);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S);
                    lastNf = (nfL.GetValue(0) != 0);
                    lastGroup = group;
                }
                if (lastNf) continue;
            }
            const int64_t r0 = (item - h * rowChunks) * CHUNK_ROWS;
            const uint32_t rows = static_cast<uint32_t>(
                r0 + CHUNK_ROWS <= SqPad ? CHUNK_ROWS : SqPad - r0);
            const uint32_t validRows =
                (r0 < Sq) ? static_cast<uint32_t>((Sq - r0 < rows) ? (Sq - r0) : rows) : 0;
            const uint32_t elems = rows * D;
            const uint32_t validElems = validRows * D;

            auto hi = hiQ_.AllocTensor<bfloat16_t>();
            auto lo = loQ_.AllocTensor<bfloat16_t>();
            if (validRows > 0) {
                auto x = inQ_.AllocTensor<float>();
                AscendC::DataCopy(x, dOGm_[(h * Sq + r0) * D], validElems);
                inQ_.EnQue(x);
                x = inQ_.DeQue<float>();
                auto tmp = tmpF_.Get<float>();
                auto rem = remF_.Get<float>();
                AscendC::Cast(hi, x, AscendC::RoundMode::CAST_RINT, validElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(tmp, hi, AscendC::RoundMode::CAST_NONE, validElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(rem, x, tmp, validElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(lo, rem, AscendC::RoundMode::CAST_RINT, validElems);
                inQ_.FreeTensor(x);
            }
            if (validRows < rows) {
                auto tmp = tmpF_.Get<float>();
                const uint32_t tailElems = elems - validElems;
                AscendC::Duplicate(tmp, 0.0f, tailElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(hi[validElems], tmp, AscendC::RoundMode::CAST_RINT, tailElems);
                AscendC::Cast(lo[validElems], tmp, AscendC::RoundMode::CAST_RINT, tailElems);
            }
            AscendC::PipeBarrier<PIPE_V>();
            hiQ_.EnQue(hi);
            loQ_.EnQue(lo);
            hi = hiQ_.DeQue<bfloat16_t>();
            lo = loQ_.DeQue<bfloat16_t>();
            const int64_t dstOff = (h * SqPad + r0) * D;
            AscendC::DataCopy(hiGm_[dstOff], hi, elems);
            AscendC::DataCopy(loGm_[dstOff], lo, elems);
            hiQ_.FreeTensor(hi);
            loQ_.FreeTensor(lo);
        }
        pipe.ReleaseEventID<AscendC::HardEvent::S_MTE2>(evSMTE2);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(evMTE2S);
    }

private:
    AscendC::GlobalTensor<float> dOGm_;
    AscendC::GlobalTensor<bfloat16_t> hiGm_, loGm_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> inQ_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> hiQ_, loQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpF_, remF_, nfBuf_;
};

// ---------------------------------------------------------------------------
// Vector helper 2: Compute keyBegin[B] from mask[B, Skv] and shift K,V -> K_sh,V_sh
// ---------------------------------------------------------------------------
class KernelFindKeyBeginAndShiftKV {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe, GM_ADDR mask, GM_ADDR k, GM_ADDR v,
                               GM_ADDR keyBeginOut, GM_ADDR kSh, GM_ADDR vSh,
                               int64_t B, int64_t Hkv, int64_t Skv, int64_t SkvPad, uint32_t D)
    {
        maskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
        kbGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(keyBeginOut));
        kShGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kSh));
        vShGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vSh));

        pipe.InitBuffer(maskBuf_, 128);
        pipe.InitBuffer(rowInQ_, 2, D * sizeof(bfloat16_t));
        pipe.InitBuffer(rowOutQ_, 2, D * sizeof(bfloat16_t));
        pipe.InitBuffer(zeroBufF_, D * sizeof(float));
        pipe.InitBuffer(kbBuf_, 32);

        const auto evMTE2S = pipe.FetchEventID(AscendC::HardEvent::MTE2_S);
        const auto evSMTE2 = pipe.FetchEventID(AscendC::HardEvent::S_MTE2);
        const auto evSMTE3 = pipe.FetchEventID(AscendC::HardEvent::S_MTE3);
        const auto evMTE3S = pipe.FetchEventID(AscendC::HardEvent::MTE3_S);

        // Stride over (b, kvh); compute keyBegin[b] locally for each b.
        const int64_t items = B * Hkv;
        for (int64_t item = AscendC::GetBlockIdx(); item < items; item += AscendC::GetBlockNum()) {
            const int64_t b = item / Hkv;
            const int64_t kvh = item - b * Hkv;

            int64_t kb = Skv;
            auto mLocal = maskBuf_.Get<uint8_t>();
            for (int64_t base = 0; base < Skv; base += SOFTMAX_TILE) {
                const uint32_t cnt = static_cast<uint32_t>(
                    base + SOFTMAX_TILE <= Skv ? SOFTMAX_TILE : Skv - base);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
                AscendC::DataCopyExtParams cp{1, cnt, 0, 0, 0};
                AscendC::DataCopyPadExtParams<uint8_t> pp{false, 0, 0, 0};
                AscendC::DataCopyPad(mLocal, maskGm_[b * Skv + base], cp, pp);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S);
                for (uint32_t j = 0; j < cnt; ++j) {
                    if (mLocal.GetValue(j) != 0) {
                        kb = base + j;
                        break;
                    }
                }
                if (kb < Skv) break;
            }
            if (kvh == 0) {
                auto kbT = kbBuf_.Get<int64_t>();
                kbT.SetValue(0, kb);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evSMTE3);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evSMTE3);
                AscendC::DataCopyExtParams cp8{1, 8, 0, 0, 0};
                AscendC::DataCopyPad(kbGm_[b], kbT, cp8);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evMTE3S);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evMTE3S);
            }

            const int64_t validKeys = Skv - kb;
            const int64_t srcBase = (b * Hkv + kvh) * Skv;
            const int64_t dstBase = (b * Hkv + kvh) * SkvPad;
            auto zf = zeroBufF_.Get<float>();
            AscendC::Duplicate(zf, 0.0f, D);
            AscendC::PipeBarrier<PIPE_V>();

            for (int64_t j = 0; j < SkvPad; ++j) {
                bool keyValid = false;
                if (j < validKeys) {
                    const uint32_t lane = static_cast<uint32_t>(j & (SOFTMAX_TILE - 1));
                    if (lane == 0) {
                        const int64_t physBase = kb + j;
                        const uint32_t cnt = static_cast<uint32_t>(
                            physBase + SOFTMAX_TILE <= Skv ? SOFTMAX_TILE : Skv - physBase);
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
                        AscendC::DataCopyExtParams cp{1, cnt, 0, 0, 0};
                        AscendC::DataCopyPadExtParams<uint8_t> pp{false, 0, 0, 0};
                        AscendC::DataCopyPad(mLocal, maskGm_[b * Skv + physBase], cp, pp);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S);
                    }
                    keyValid = (mLocal.GetValue(lane) != 0);
                }
                if (keyValid) {
                    auto rk = rowInQ_.AllocTensor<bfloat16_t>();
                    AscendC::DataCopy(rk, kGm_[(srcBase + kb + j) * D], D);
                    rowInQ_.EnQue(rk);
                    rk = rowInQ_.DeQue<bfloat16_t>();
                    auto ok = rowOutQ_.AllocTensor<bfloat16_t>();
                    AscendC::DataCopy(ok, rk, D);
                    rowOutQ_.EnQue(ok);
                    rowInQ_.FreeTensor(rk);
                    ok = rowOutQ_.DeQue<bfloat16_t>();
                    AscendC::DataCopy(kShGm_[(dstBase + j) * D], ok, D);
                    rowOutQ_.FreeTensor(ok);

                    auto rv = rowInQ_.AllocTensor<bfloat16_t>();
                    AscendC::DataCopy(rv, vGm_[(srcBase + kb + j) * D], D);
                    rowInQ_.EnQue(rv);
                    rv = rowInQ_.DeQue<bfloat16_t>();
                    auto ov = rowOutQ_.AllocTensor<bfloat16_t>();
                    AscendC::DataCopy(ov, rv, D);
                    rowOutQ_.EnQue(ov);
                    rowInQ_.FreeTensor(rv);
                    ov = rowOutQ_.DeQue<bfloat16_t>();
                    AscendC::DataCopy(vShGm_[(dstBase + j) * D], ov, D);
                    rowOutQ_.FreeTensor(ov);
                } else {
                    auto ok = rowOutQ_.AllocTensor<bfloat16_t>();
                    AscendC::Cast(ok, zf, AscendC::RoundMode::CAST_RINT, D);
                    AscendC::PipeBarrier<PIPE_V>();
                    rowOutQ_.EnQue(ok);
                    ok = rowOutQ_.DeQue<bfloat16_t>();
                    AscendC::DataCopy(kShGm_[(dstBase + j) * D], ok, D);
                    AscendC::DataCopy(vShGm_[(dstBase + j) * D], ok, D);
                    rowOutQ_.FreeTensor(ok);
                }
            }
        }
    }

private:
    AscendC::GlobalTensor<uint8_t> maskGm_;
    AscendC::GlobalTensor<bfloat16_t> kGm_, vGm_, kShGm_, vShGm_;
    AscendC::GlobalTensor<int64_t> kbGm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuf_, zeroBufF_, kbBuf_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> rowInQ_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> rowOutQ_;
};

// ---------------------------------------------------------------------------
// Vector helper 3: Unshift dK_sh, dV_sh [B, Hkv, SkvPad, D] -> dK, dV [B, Hkv, Skv, D]
// ---------------------------------------------------------------------------
class KernelUnshiftDKDV {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe, GM_ADDR keyBegin,
                               GM_ADDR dkSh, GM_ADDR dvSh, GM_ADDR dkOut, GM_ADDR dvOut,
                               int64_t B, int64_t Hkv, int64_t Skv, int64_t SkvPad, uint32_t D,
                               GM_ADDR nfFlags)
    {
        kbGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(keyBegin));
        dkShGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dkSh));
        dvShGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dvSh));
        dkOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dkOut));
        dvOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dvOut));
        AscendC::GlobalTensor<int32_t> nfGm;
        if (nfFlags != nullptr) {
            nfGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(nfFlags));
        }

        pipe.InitBuffer(kbBuf_, 32);
        pipe.InitBuffer(nfBuf_, NF_FLAG_STRIDE * sizeof(int32_t));
        pipe.InitBuffer(inQ_, 2, D * sizeof(bfloat16_t));
        pipe.InitBuffer(outQ_, 2, D * sizeof(bfloat16_t));
        pipe.InitBuffer(zeroF_, D * sizeof(float));

        const auto evMTE2S = pipe.FetchEventID(AscendC::HardEvent::MTE2_S);
        const auto evSMTE2 = pipe.FetchEventID(AscendC::HardEvent::S_MTE2);

        const int64_t items = B * Hkv;
        for (int64_t item = AscendC::GetBlockIdx(); item < items; item += AscendC::GetBlockNum()) {
            if (nfFlags != nullptr) {
                auto nfL = nfBuf_.Get<int32_t>();
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
                AscendC::DataCopy(nfL, nfGm[item * NF_FLAG_STRIDE], NF_FLAG_STRIDE);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S);
                if (nfL.GetValue(0) != 0) continue;
            }
            const int64_t b = item / Hkv;
            const int64_t kvh = item - b * Hkv;

            auto kbT = kbBuf_.Get<int64_t>();
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
            AscendC::DataCopyExtParams cp8{1, 8, 0, 0, 0};
            AscendC::DataCopyPadExtParams<int64_t> pp8{false, 0, 0, 0};
            AscendC::DataCopyPad(kbT, kbGm_[b], cp8, pp8);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S);
            const int64_t kb = kbT.GetValue(0);

            const int64_t srcBase = (b * Hkv + kvh) * SkvPad;
            const int64_t dstBase = (b * Hkv + kvh) * Skv;
            auto zf = zeroF_.Get<float>();
            AscendC::Duplicate(zf, 0.0f, D);
            AscendC::PipeBarrier<PIPE_V>();

            for (int64_t j = 0; j < Skv; ++j) {
                if (j < kb) {
                    auto oz = outQ_.AllocTensor<bfloat16_t>();
                    AscendC::Cast(oz, zf, AscendC::RoundMode::CAST_RINT, D);
                    AscendC::PipeBarrier<PIPE_V>();
                    outQ_.EnQue(oz);
                    oz = outQ_.DeQue<bfloat16_t>();
                    AscendC::DataCopy(dkOutGm_[(dstBase + j) * D], oz, D);
                    AscendC::DataCopy(dvOutGm_[(dstBase + j) * D], oz, D);
                    outQ_.FreeTensor(oz);
                } else {
                    const int64_t sj = j - kb;
                    auto rk = inQ_.AllocTensor<bfloat16_t>();
                    AscendC::DataCopy(rk, dkShGm_[(srcBase + sj) * D], D);
                    inQ_.EnQue(rk);
                    rk = inQ_.DeQue<bfloat16_t>();
                    auto ok = outQ_.AllocTensor<bfloat16_t>();
                    AscendC::DataCopy(ok, rk, D);
                    outQ_.EnQue(ok);
                    inQ_.FreeTensor(rk);
                    ok = outQ_.DeQue<bfloat16_t>();
                    AscendC::DataCopy(dkOutGm_[(dstBase + j) * D], ok, D);
                    outQ_.FreeTensor(ok);

                    auto rv = inQ_.AllocTensor<bfloat16_t>();
                    AscendC::DataCopy(rv, dvShGm_[(srcBase + sj) * D], D);
                    inQ_.EnQue(rv);
                    rv = inQ_.DeQue<bfloat16_t>();
                    auto ov = outQ_.AllocTensor<bfloat16_t>();
                    AscendC::DataCopy(ov, rv, D);
                    outQ_.EnQue(ov);
                    inQ_.FreeTensor(rv);
                    ov = outQ_.DeQue<bfloat16_t>();
                    AscendC::DataCopy(dvOutGm_[(dstBase + j) * D], ov, D);
                    outQ_.FreeTensor(ov);
                }
            }
        }
    }

private:
    AscendC::GlobalTensor<int64_t> kbGm_;
    AscendC::GlobalTensor<bfloat16_t> dkShGm_, dvShGm_, dkOutGm_, dvOutGm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kbBuf_, nfBuf_, zeroF_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> inQ_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outQ_;
};

// ---------------------------------------------------------------------------
// Cube Kernel 1: Batched S = Q @ K^T (1-term) OR dOV = (dO_hi, dO_lo) @ V^T (2-term)
// Output: [B, Hq, SqPad, SkvPad] FP32
// ---------------------------------------------------------------------------
template <bool TwoTerm>
class KernelBwdScoreCube {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe,
                               GM_ADDR aHi, GM_ADDR aLo, GM_ADDR bMat, GM_ADDR outF32,
                               int64_t B, int64_t Hq, int64_t Hkv,
                               int64_t Sq, int64_t SqPad, int64_t Skv, int64_t SkvPad,
                               uint32_t D, int32_t causal, int32_t hasMask, GM_ADDR nfFlags)
    {
        aHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(aHi));
        if constexpr (TwoTerm) {
            aLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(aLo));
        }
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bMat));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outF32));

        pipe.InitBuffer(inA1_, 2, BM * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inB1_, 2, BN * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inA2_, 2, BM * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inB2_, 2, BN * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(outCO1_, 1, BM * BN * sizeof(float));

        const int64_t gSize = Hq / Hkv;
        const int64_t mTiles = SqPad / BM;
        const int64_t nTiles = (SkvPad + BN - 1) / BN;
        const int64_t totalItems = B * Hq * mTiles * nTiles;
        const bool skipCausal = (causal != 0) && (hasMask == 0);
        int64_t lastGroup = -1;
        bool lastNf = false;

        for (int64_t item = AscendC::GetBlockIdx(); item < totalItems; item += AscendC::GetBlockNum()) {
            const int64_t nt = item % nTiles;
            const int64_t tmp1 = item / nTiles;
            const int64_t mt = tmp1 % mTiles;
            const int64_t bh = tmp1 / mTiles;
            const int64_t b = bh / Hq;
            const int64_t qh = bh - b * Hq;
            const int64_t kvh = qh / gSize;
            if (nfFlags != nullptr) {
                const int64_t group = b * Hkv + kvh;
                if (group != lastGroup) {
                    lastNf = HasNonFiniteGroupAIC(nfFlags, group);
                    lastGroup = group;
                }
                if (lastNf) continue;
            }

            const int64_t m0 = mt * BM;
            const int64_t n0 = nt * BN;
            if (m0 >= Sq) continue;

            if (skipCausal) {
                const int64_t lastRow = (m0 + BM - 1 < Sq) ? (m0 + BM - 1) : (Sq - 1);
                const int64_t causalKeep = lastRow + Skv - Sq;
                if (n0 > causalKeep) continue;
            }

            const uint32_t nTile = static_cast<uint32_t>(
                (SkvPad - n0 < BN) ? (SkvPad - n0) : BN);
            const uint32_t mBlocks = BM / FRAC;
            const uint32_t nBlocks = nTile / FRAC;
            const uint32_t kBlocks = BK / FRAC;

            const int64_t aBase = bh * SqPad * D;
            const int64_t bBase = (b * Hkv + kvh) * SkvPad * D;
            const int64_t oBase = bh * SqPad * SkvPad;

            auto c1 = outCO1_.AllocTensor<float>();
            bool isFirst = true;

            for (uint32_t k0 = 0; k0 < D; k0 += BK) {
                // Load B tile [nTile, BK] (rhs transposed: physical [SkvPad, D])
                auto b1 = inB1_.AllocTensor<bfloat16_t>();
                CopyNdToL1Nz(b1, bGm_, bBase + n0 * D + k0, nTile, BK, D);
                inB1_.EnQue(b1);

                // Load A_hi tile [BM, BK]
                auto a1 = inA1_.AllocTensor<bfloat16_t>();
                CopyNdToL1Nz(a1, aHiGm_, aBase + m0 * D + k0, BM, BK, D);
                inA1_.EnQue(a1);

                b1 = inB1_.DeQue<bfloat16_t>();
                auto b2 = inB2_.AllocTensor<bfloat16_t>();
                LoadL1ToL0B_RhsTrans(b2, b1, kBlocks, nBlocks);
                inB2_.EnQue(b2);
                inB1_.FreeTensor(b1);

                a1 = inA1_.DeQue<bfloat16_t>();
                auto a2 = inA2_.AllocTensor<bfloat16_t>();
                LoadL1ToL0A_NoTrans(a2, a1, mBlocks, kBlocks);
                inA2_.EnQue(a2);
                inA1_.FreeTensor(a1);

                b2 = inB2_.DeQue<bfloat16_t>();
                a2 = inA2_.DeQue<bfloat16_t>();

                AscendC::MmadParams mp;
                mp.m = BM;
                mp.n = static_cast<uint16_t>(nTile);
                mp.k = BK;
                mp.unitFlag = 0;
                mp.cmatrixSource = false;
                mp.cmatrixInitVal = isFirst;
                AscendC::Mmad(c1, a2, b2, mp);
                isFirst = false;
                inA2_.FreeTensor(a2);

                if constexpr (TwoTerm) {
                    auto a1Lo = inA1_.AllocTensor<bfloat16_t>();
                    CopyNdToL1Nz(a1Lo, aLoGm_, aBase + m0 * D + k0, BM, BK, D);
                    inA1_.EnQue(a1Lo);
                    a1Lo = inA1_.DeQue<bfloat16_t>();
                    auto a2Lo = inA2_.AllocTensor<bfloat16_t>();
                    LoadL1ToL0A_NoTrans(a2Lo, a1Lo, mBlocks, kBlocks);
                    inA2_.EnQue(a2Lo);
                    inA1_.FreeTensor(a1Lo);
                    a2Lo = inA2_.DeQue<bfloat16_t>();
                    mp.cmatrixInitVal = false;
                    AscendC::Mmad(c1, a2Lo, b2, mp);
                    inA2_.FreeTensor(a2Lo);
                }

                inB2_.FreeTensor(b2);
            }

            outCO1_.EnQue(c1);
            c1 = outCO1_.DeQue<float>();
            const uint32_t mOut = static_cast<uint32_t>((Sq - m0 < BM) ? (Sq - m0) : BM);
            AscendC::FixpipeParamsV220 fp;
            fp.nSize = static_cast<uint16_t>(nTile);
            fp.mSize = static_cast<uint16_t>(mOut);
            fp.srcStride = BM;
            fp.dstStride = static_cast<uint32_t>(SkvPad);
            fp.ndNum = 1;
            fp.srcNdStride = 0;
            fp.dstNdStride = 0;
            fp.quantPre = QuantMode_t::NoQuant;
            fp.reluEn = false;
            fp.isChannelSplit = false;
            AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(
                outGm_[oBase + m0 * SkvPad + n0], c1, fp);
            outCO1_.FreeTensor(c1);
        }
    }

private:
    AscendC::GlobalTensor<bfloat16_t> aHiGm_, aLoGm_, bGm_;
    AscendC::GlobalTensor<float> outGm_;
    AscendC::TQue<AscendC::TPosition::A1, 2> inA1_;
    AscendC::TQue<AscendC::TPosition::B1, 2> inB1_;
    AscendC::TQue<AscendC::TPosition::A2, 2> inA2_;
    AscendC::TQue<AscendC::TPosition::B2, 2> inB2_;
    AscendC::TQue<AscendC::TPosition::CO1, 1> outCO1_;
};

// ---------------------------------------------------------------------------
// Vector Kernel 2: Softmax + rowSum + dS -> (P_hi, P_lo, dS_hi, dS_lo) in [B, Hq, SqPad, SkvPad]
// ---------------------------------------------------------------------------
class KernelBwdSoftmaxVec {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe,
                               GM_ADDR sIn, GM_ADDR dovIn, GM_ADDR mask, GM_ADDR keyBegin,
                               GM_ADDR pHiOut, GM_ADDR pLoOut, GM_ADDR dsHiOut, GM_ADDR dsLoOut,
                               int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad,
                               int64_t Skv, int64_t SkvPad, float scale,
                               int32_t causal, int32_t hasMask, GM_ADDR nfFlags)
    {
        sGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sIn));
        dovGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dovIn));
        maskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask));
        kbGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(keyBegin));
        pHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pHiOut));
        pLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pLoOut));
        dsHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dsHiOut));
        dsLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dsLoOut));
        AscendC::GlobalTensor<int32_t> nfGm;
        if (nfFlags != nullptr) {
            nfGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(nfFlags));
        }

        const bool useCache = (SkvPad <= UB_CACHE_MAX_KEYS);
        const uint32_t cacheLen = useCache ? static_cast<uint32_t>(SkvPad) : SOFTMAX_TILE;
        pipe.InitBuffer(sBuf_, cacheLen * sizeof(float));
        pipe.InitBuffer(dovBuf_, cacheLen * sizeof(float));
        pipe.InitBuffer(workBuf_, SOFTMAX_TILE * sizeof(float));
        pipe.InitBuffer(tmpBuf_, SOFTMAX_TILE * sizeof(float));
        pipe.InitBuffer(remBuf_, SOFTMAX_TILE * sizeof(float));
        pipe.InitBuffer(outBf16_, 4 * SOFTMAX_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(zeroBf16_, SOFTMAX_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(maskBuf_, 128);
        pipe.InitBuffer(scalarBuf_, 64);
        pipe.InitBuffer(kbBuf_, 32);
        pipe.InitBuffer(nfBuf_, NF_FLAG_STRIDE * sizeof(int32_t));

        evVS_ = pipe.FetchEventID(AscendC::HardEvent::V_S);
        evSV_ = pipe.FetchEventID(AscendC::HardEvent::S_V);
        evMTE2S_ = pipe.FetchEventID(AscendC::HardEvent::MTE2_S);
        evSMTE2_ = pipe.FetchEventID(AscendC::HardEvent::S_MTE2);
        evMTE2V_ = pipe.FetchEventID(AscendC::HardEvent::MTE2_V);
        evVMTE2_ = pipe.FetchEventID(AscendC::HardEvent::V_MTE2);
        evVMTE3_ = pipe.FetchEventID(AscendC::HardEvent::V_MTE3);
        evMTE3V_ = pipe.FetchEventID(AscendC::HardEvent::MTE3_V);

        auto zf = workBuf_.Get<float>();
        auto zbf = zeroBf16_.Get<bfloat16_t>();
        AscendC::Duplicate(zf, 0.0f, SOFTMAX_TILE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(zbf, zf, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);

        const int64_t gSize = Hq / Hkv;
        const int64_t totalRows = B * Hq * SqPad;
        int64_t lastGroup = -1;
        bool lastNf = false;
        for (int64_t item = AscendC::GetBlockIdx(); item < totalRows; item += AscendC::GetBlockNum()) {
            const int64_t row = item % SqPad;
            const int64_t bh = item / SqPad;
            const int64_t b = bh / Hq;
            const int64_t qh = bh - b * Hq;
            if (nfFlags != nullptr) {
                const int64_t group = b * Hkv + qh / gSize;
                if (group != lastGroup) {
                    auto nfL = nfBuf_.Get<int32_t>();
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
                    AscendC::DataCopy(nfL, nfGm[group * NF_FLAG_STRIDE], NF_FLAG_STRIDE);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
                    lastNf = (nfL.GetValue(0) != 0);
                    lastGroup = group;
                }
                if (lastNf) continue;
            }
            const int64_t rowOff = item * SkvPad;

            if (row >= Sq) {
                ZeroTailTiles(rowOff, 0, SkvPad / SOFTMAX_TILE);
                continue;
            }

            int64_t kb = 0;
            if (hasMask) {
                auto kbT = kbBuf_.Get<int64_t>();
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
                AscendC::DataCopyExtParams cp8{1, 8, 0, 0, 0};
                AscendC::DataCopyPadExtParams<int64_t> pp8{false, 0, 0, 0};
                AscendC::DataCopyPad(kbT, kbGm_[b], cp8, pp8);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
                kb = kbT.GetValue(0);
            }

            const int64_t keyEnd = causal ? (row + Skv - Sq + 1) : Skv;
            const int64_t live = (keyEnd > kb) ? (keyEnd - kb) : 0;
            const int64_t liveTiles = (live + SOFTMAX_TILE - 1) / SOFTMAX_TILE;
            const int64_t totalTiles = SkvPad / SOFTMAX_TILE;
            const int64_t causalKeep = row + Skv - Sq;

            if (liveTiles == 0) {
                ZeroTailTiles(rowOff, 0, totalTiles);
                continue;
            }

            auto sAll = sBuf_.Get<float>();
            auto dovAll = dovBuf_.Get<float>();
            auto work = workBuf_.Get<float>();
            auto scalar = scalarBuf_.Get<float>();

            // Pass 1: scale, mask, and rowMax (caching scaled masked S in UB when SkvPad <= 4096)
            float rowMax = NEG_INF_F;
            bool anyValid = false;
            for (int64_t t = 0; t < liveTiles; ++t) {
                const int64_t shStart = t * SOFTMAX_TILE;
                const int64_t physStart = kb + shStart;
                const uint32_t count = static_cast<uint32_t>(
                    (Skv - physStart < SOFTMAX_TILE) ? (Skv - physStart) : SOFTMAX_TILE);
                auto sTile = useCache ? sAll[shStart] : sAll;

                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                AscendC::DataCopy(sTile, sGm_[rowOff + shStart], SOFTMAX_TILE);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);

                AscendC::Muls(sTile, sTile, scale, SOFTMAX_TILE);
                const bool needMask = hasMask || (causal && physStart + count > causalKeep + 1) || (count < SOFTMAX_TILE);
                if (needMask) {
                    WaitVec();
                    if (hasMask) {
                        LoadMask(b, physStart, count);
                    }
                    auto mLocal = maskBuf_.Get<uint8_t>();
                    for (uint32_t j = 0; j < count; ++j) {
                        const int64_t jGlobal = physStart + j;
                        if ((causal && jGlobal > causalKeep) || (hasMask && mLocal.GetValue(j) == 0)) {
                            sTile.SetValue(j, NEG_INF_F);
                        }
                    }
                    for (uint32_t j = count; j < SOFTMAX_TILE; ++j) {
                        sTile.SetValue(j, NEG_INF_F);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV_);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV_);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(scalar, sTile, work, SOFTMAX_TILE, false);
                WaitVec();
                const float tm = scalar.GetValue(0);
                if (tm > NEG_INF_F) anyValid = true;
                if (tm > rowMax) rowMax = tm;
            }

            if (!anyValid) {
                ZeroTailTiles(rowOff, 0, totalTiles);
                continue;
            }

            // Pass 2: exp(s - rowMax) and sumExp
            float sumExp = 0.0f;
            for (int64_t t = 0; t < liveTiles; ++t) {
                const int64_t shStart = t * SOFTMAX_TILE;
                const int64_t physStart = kb + shStart;
                const uint32_t count = static_cast<uint32_t>(
                    (Skv - physStart < SOFTMAX_TILE) ? (Skv - physStart) : SOFTMAX_TILE);
                auto sTile = useCache ? sAll[shStart] : sAll;

                if (!useCache) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                    AscendC::DataCopy(sTile, sGm_[rowOff + shStart], SOFTMAX_TILE);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                    AscendC::Muls(sTile, sTile, scale, SOFTMAX_TILE);
                    if (hasMask || (causal && physStart + count > causalKeep + 1) || (count < SOFTMAX_TILE)) {
                        WaitVec();
                        if (hasMask) LoadMask(b, physStart, count);
                        auto mLocal = maskBuf_.Get<uint8_t>();
                        for (uint32_t j = 0; j < count; ++j) {
                            const int64_t jGlobal = physStart + j;
                            if ((causal && jGlobal > causalKeep) || (hasMask && mLocal.GetValue(j) == 0)) {
                                sTile.SetValue(j, NEG_INF_F);
                            }
                        }
                        for (uint32_t j = count; j < SOFTMAX_TILE; ++j) {
                            sTile.SetValue(j, NEG_INF_F);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV_);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV_);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::Adds(sTile, sTile, -rowMax, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(sTile, sTile, SOFTMAX_TILE);
                const bool trim = hasMask || (causal && physStart + count > causalKeep + 1) || (count < SOFTMAX_TILE);
                if (trim) {
                    WaitVec();
                    if (hasMask) LoadMask(b, physStart, count);
                    auto mLocal = maskBuf_.Get<uint8_t>();
                    for (uint32_t j = 0; j < count; ++j) {
                        const int64_t jGlobal = physStart + j;
                        if ((causal && jGlobal > causalKeep) || (hasMask && mLocal.GetValue(j) == 0)) {
                            sTile.SetValue(j, 0.0f);
                        }
                    }
                    for (uint32_t j = count; j < SOFTMAX_TILE; ++j) {
                        sTile.SetValue(j, 0.0f);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV_);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV_);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float, true>(scalar, sTile, work, SOFTMAX_TILE);
                WaitVec();
                sumExp += scalar.GetValue(0);

                if (!useCache) {
                    // Save unnormalized exp back into sGm_ for Pass 2b and Pass 3
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                    AscendC::DataCopy(sGm_[rowOff + shStart], sTile, SOFTMAX_TILE);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3V_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3V_);
                }
            }

            // Pass 2b: normalize P = exp * invDenom and accumulate rowSumNorm = sum(P * dOV).
            // Accumulating with normalized P avoids intermediate raw-sum overflow when multiple
            // live keys have large dOV and catches normalization-only underflow (P == 0.0f)
            // before multiplying by dOV.
            const float invDenom = (sumExp > 0.0f) ? (1.0f / sumExp) : 0.0f;
            float rowSumNorm = 0.0f;
            auto prod = tmpBuf_.Get<float>();
            for (int64_t t = 0; t < liveTiles; ++t) {
                const int64_t shStart = t * SOFTMAX_TILE;
                auto sTile = useCache ? sAll[shStart] : sAll;
                auto dovTile = useCache ? dovAll[shStart] : dovAll;

                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                if (!useCache) {
                    AscendC::DataCopy(sTile, sGm_[rowOff + shStart], SOFTMAX_TILE);
                }
                AscendC::DataCopy(dovTile, dovGm_[rowOff + shStart], SOFTMAX_TILE);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);

                // Normalize P = exp * invDenom (cached in sAll for Pass 3 when useCache)
                AscendC::Muls(sTile, sTile, invDenom, SOFTMAX_TILE);
                WaitVec();
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
                // Zero dOV wherever P == 0.0f (masked, tail, exp underflow, or
                // normalization-only underflow) so 0 * Inf cannot produce NaN;
                // exact == 0.0f preserves genuine NaN in sTile.
                for (uint32_t j = 0; j < SOFTMAX_TILE; ++j) {
                    if (sTile.GetValue(j) == 0.0f) {
                        dovTile.SetValue(j, 0.0f);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV_);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV_);

                AscendC::Mul(prod, sTile, dovTile, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float, true>(scalar, prod, work, SOFTMAX_TILE);
                WaitVec();
                rowSumNorm += scalar.GetValue(0);
            }

            // Pass 3: emit split BF16 (P_hi, P_lo) and dS = P * (dOV - rowSumNorm) * scale
            auto tmp = tmpBuf_.Get<float>();
            auto rem = remBuf_.Get<float>();
            auto bf = outBf16_.Get<bfloat16_t>();
            auto pHiL = bf[0];
            auto pLoL = bf[SOFTMAX_TILE];
            auto dsHiL = bf[2 * SOFTMAX_TILE];
            auto dsLoL = bf[3 * SOFTMAX_TILE];

            for (int64_t t = 0; t < liveTiles; ++t) {
                const int64_t shStart = t * SOFTMAX_TILE;
                auto sTile = useCache ? sAll[shStart] : sAll;
                auto dovTile = useCache ? dovAll[shStart] : dovAll;

                if (!useCache) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                    AscendC::DataCopy(sTile, sGm_[rowOff + shStart], SOFTMAX_TILE);
                    AscendC::DataCopy(dovTile, dovGm_[rowOff + shStart], SOFTMAX_TILE);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);

                    // Recompute normalized P = exp * invDenom (bit-identical to Pass 2b)
                    AscendC::Muls(sTile, sTile, invDenom, SOFTMAX_TILE);
                    WaitVec();
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
                    for (uint32_t j = 0; j < SOFTMAX_TILE; ++j) {
                        if (sTile.GetValue(j) == 0.0f) {
                            dovTile.SetValue(j, 0.0f);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV_);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV_);
                }

                // Wait previous MTE3 before overwriting bf staging
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3V_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3V_);

                AscendC::Cast(pHiL, sTile, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(tmp, pHiL, AscendC::RoundMode::CAST_NONE, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(rem, sTile, tmp, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(pLoL, rem, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);

                // dS = P * (dOV - rowSumNorm) * scale
                AscendC::Adds(dovTile, dovTile, -rowSumNorm, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(dovTile, dovTile, sTile, SOFTMAX_TILE);
                // Force exact 0.0f on every P == 0.0f lane AFTER Mul so even if
                // rowSumNorm is genuinely +-Inf, 0 * (-Inf) = NaN cannot leak into dS;
                // exact == 0.0f preserves genuine NaN in sTile.
                WaitVec();
                for (uint32_t j = 0; j < SOFTMAX_TILE; ++j) {
                    if (sTile.GetValue(j) == 0.0f) {
                        dovTile.SetValue(j, 0.0f);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV_);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV_);
                AscendC::Muls(dovTile, dovTile, scale, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(dsHiL, dovTile, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(tmp, dsHiL, AscendC::RoundMode::CAST_NONE, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(rem, dovTile, tmp, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(dsLoL, rem, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                AscendC::DataCopy(pHiGm_[rowOff + shStart], pHiL, SOFTMAX_TILE);
                AscendC::DataCopy(pLoGm_[rowOff + shStart], pLoL, SOFTMAX_TILE);
                AscendC::DataCopy(dsHiGm_[rowOff + shStart], dsHiL, SOFTMAX_TILE);
                AscendC::DataCopy(dsLoGm_[rowOff + shStart], dsLoL, SOFTMAX_TILE);
            }

            ZeroTailTiles(rowOff, liveTiles, totalTiles);
        }
    }

private:
    __aicore__ inline void WaitVec()
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(evVS_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVS_);
    }

    __aicore__ inline void LoadMask(int64_t b, int64_t physStart, uint32_t count)
    {
        auto mLocal = maskBuf_.Get<uint8_t>();
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
        AscendC::DataCopyExtParams cp{1, count, 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint8_t> pp{false, 0, 0, 0};
        AscendC::DataCopyPad(mLocal, maskGm_[b * Skv_ + physStart], cp, pp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
    }

    __aicore__ inline void ZeroTailTiles(int64_t rowOff, int64_t startTile, int64_t totalTiles)
    {
        auto zbf = zeroBf16_.Get<bfloat16_t>();
        for (int64_t t = startTile; t < totalTiles; ++t) {
            const int64_t off = rowOff + t * SOFTMAX_TILE;
            AscendC::DataCopy(pHiGm_[off], zbf, SOFTMAX_TILE);
            AscendC::DataCopy(pLoGm_[off], zbf, SOFTMAX_TILE);
            AscendC::DataCopy(dsHiGm_[off], zbf, SOFTMAX_TILE);
            AscendC::DataCopy(dsLoGm_[off], zbf, SOFTMAX_TILE);
        }
    }

public:
    int64_t Skv_;

private:
    AscendC::GlobalTensor<float> sGm_, dovGm_;
    AscendC::GlobalTensor<uint8_t> maskGm_;
    AscendC::GlobalTensor<int64_t> kbGm_;
    AscendC::GlobalTensor<bfloat16_t> pHiGm_, pLoGm_, dsHiGm_, dsLoGm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sBuf_, dovBuf_, workBuf_, tmpBuf_, remBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBf16_, zeroBf16_, maskBuf_, scalarBuf_, kbBuf_, nfBuf_;
    AscendC::TEventID evVS_, evSV_, evMTE2S_, evSMTE2_, evMTE2V_, evVMTE2_, evVMTE3_, evMTE3V_;
};

// ---------------------------------------------------------------------------
// Cube Kernel 3: dQ = (dS_hi, dS_lo) @ K_sh -> dQ [B, Hq, Sq, D] BF16
// ---------------------------------------------------------------------------
class KernelBwdDqCube {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe,
                               GM_ADDR dsHi, GM_ADDR dsLo, GM_ADDR kSh, GM_ADDR dqOut,
                               int64_t B, int64_t Hq, int64_t Hkv,
                               int64_t Sq, int64_t SqPad, int64_t Skv, int64_t SkvPad,
                               uint32_t D, int32_t causal, int32_t hasMask, GM_ADDR nfFlags)
    {
        dsHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dsHi));
        dsLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dsLo));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kSh));
        dqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dqOut));

        pipe.InitBuffer(inA1_, 2, BM * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inB1_, 2, BK * BN * sizeof(bfloat16_t));
        pipe.InitBuffer(inA2_, 2, BM * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inB2_, 2, BK * BN * sizeof(bfloat16_t));
        pipe.InitBuffer(outCO1_, 1, BM * BN * sizeof(float));

        const int64_t gSize = Hq / Hkv;
        const int64_t mTiles = SqPad / BM;
        const int64_t nTiles = D / BN;  // D=128 -> 1, D=256 -> 2
        const int64_t totalItems = B * Hq * mTiles * nTiles;
        const bool skipCausal = (causal != 0) && (hasMask == 0);
        int64_t lastGroup = -1;
        bool lastNf = false;

        for (int64_t item = AscendC::GetBlockIdx(); item < totalItems; item += AscendC::GetBlockNum()) {
            const int64_t nt = item % nTiles;
            const int64_t tmp1 = item / nTiles;
            const int64_t mt = tmp1 % mTiles;
            const int64_t bh = tmp1 / mTiles;
            const int64_t b = bh / Hq;
            const int64_t qh = bh - b * Hq;
            const int64_t kvh = qh / gSize;
            if (nfFlags != nullptr) {
                const int64_t group = b * Hkv + kvh;
                if (group != lastGroup) {
                    lastNf = HasNonFiniteGroupAIC(nfFlags, group);
                    lastGroup = group;
                }
                if (lastNf) continue;
            }

            const int64_t m0 = mt * BM;
            const int64_t n0 = nt * BN;
            if (m0 >= Sq) continue;

            int64_t kLimit = SkvPad;
            if (skipCausal) {
                const int64_t lastRow = (m0 + BM - 1 < Sq) ? (m0 + BM - 1) : (Sq - 1);
                const int64_t maxLive = lastRow + Skv - Sq + 1;
                if (maxLive <= 0) {
                    kLimit = 0;
                } else {
                    const int64_t rounded = ((maxLive + BK - 1) / BK) * BK;
                    kLimit = (rounded < SkvPad) ? rounded : SkvPad;
                }
            }
            if (kLimit == 0) {
                // Zero-filled via 1 dummy Mmad on zeroed dsHi[0] (guaranteed 0 by softmax kernel)
                kLimit = BK;
            }

            const uint32_t mBlocks = BM / FRAC;
            const uint32_t nBlocks = BN / FRAC;
            const uint32_t kBlocks = BK / FRAC;
            const int64_t aBase = bh * SqPad * SkvPad;
            const int64_t bBase = (b * Hkv + kvh) * SkvPad * D;
            const int64_t oBase = bh * Sq * D;

            auto c1 = outCO1_.AllocTensor<float>();
            bool isFirst = true;

            for (int64_t k0 = 0; k0 < kLimit; k0 += BK) {
                auto b1 = inB1_.AllocTensor<bfloat16_t>();
                CopyNdToL1Nz(b1, kGm_, bBase + k0 * D + n0, BK, BN, D);
                inB1_.EnQue(b1);

                auto a1 = inA1_.AllocTensor<bfloat16_t>();
                CopyNdToL1Nz(a1, dsHiGm_, aBase + m0 * SkvPad + k0, BM, BK, SkvPad);
                inA1_.EnQue(a1);

                b1 = inB1_.DeQue<bfloat16_t>();
                auto b2 = inB2_.AllocTensor<bfloat16_t>();
                LoadL1ToL0B_RhsNoTrans(b2, b1, kBlocks, nBlocks);
                inB2_.EnQue(b2);
                inB1_.FreeTensor(b1);

                a1 = inA1_.DeQue<bfloat16_t>();
                auto a2 = inA2_.AllocTensor<bfloat16_t>();
                LoadL1ToL0A_NoTrans(a2, a1, mBlocks, kBlocks);
                inA2_.EnQue(a2);
                inA1_.FreeTensor(a1);

                b2 = inB2_.DeQue<bfloat16_t>();
                a2 = inA2_.DeQue<bfloat16_t>();

                AscendC::MmadParams mp;
                mp.m = BM;
                mp.n = BN;
                mp.k = BK;
                mp.unitFlag = 0;
                mp.cmatrixSource = false;
                mp.cmatrixInitVal = isFirst;
                AscendC::Mmad(c1, a2, b2, mp);
                isFirst = false;
                inA2_.FreeTensor(a2);

                auto a1Lo = inA1_.AllocTensor<bfloat16_t>();
                CopyNdToL1Nz(a1Lo, dsLoGm_, aBase + m0 * SkvPad + k0, BM, BK, SkvPad);
                inA1_.EnQue(a1Lo);
                a1Lo = inA1_.DeQue<bfloat16_t>();
                auto a2Lo = inA2_.AllocTensor<bfloat16_t>();
                LoadL1ToL0A_NoTrans(a2Lo, a1Lo, mBlocks, kBlocks);
                inA2_.EnQue(a2Lo);
                inA1_.FreeTensor(a1Lo);
                a2Lo = inA2_.DeQue<bfloat16_t>();
                mp.cmatrixInitVal = false;
                AscendC::Mmad(c1, a2Lo, b2, mp);
                inA2_.FreeTensor(a2Lo);

                inB2_.FreeTensor(b2);
            }

            outCO1_.EnQue(c1);
            c1 = outCO1_.DeQue<float>();
            const uint32_t mOut = static_cast<uint32_t>((Sq - m0 < BM) ? (Sq - m0) : BM);
            AscendC::FixpipeParamsV220 fp;
            fp.nSize = BN;
            fp.mSize = static_cast<uint16_t>(mOut);
            fp.srcStride = BM;
            fp.dstStride = D;
            fp.ndNum = 1;
            fp.srcNdStride = 0;
            fp.dstNdStride = 0;
            fp.quantPre = QuantMode_t::F322BF16;
            fp.reluEn = false;
            fp.isChannelSplit = false;
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                dqGm_[oBase + m0 * D + n0], c1, fp);
            outCO1_.FreeTensor(c1);
        }
    }

private:
    AscendC::GlobalTensor<bfloat16_t> dsHiGm_, dsLoGm_, kGm_, dqGm_;
    AscendC::TQue<AscendC::TPosition::A1, 2> inA1_;
    AscendC::TQue<AscendC::TPosition::B1, 2> inB1_;
    AscendC::TQue<AscendC::TPosition::A2, 2> inA2_;
    AscendC::TQue<AscendC::TPosition::B2, 2> inB2_;
    AscendC::TQue<AscendC::TPosition::CO1, 1> outCO1_;
};

// ---------------------------------------------------------------------------
// Cube Kernel 4: dK = sum_g (dS_hi^T, dS_lo^T) @ Q  OR  dV = sum_g (P_hi^T, P_lo^T) @ (dO_hi, dO_lo)
// ---------------------------------------------------------------------------
template <bool TwoTermB>
class KernelBwdDkDvCube {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe,
                               GM_ADDR aHi, GM_ADDR aLo, GM_ADDR bHi, GM_ADDR bLo, GM_ADDR outMat,
                               int64_t B, int64_t Hq, int64_t Hkv,
                               int64_t Sq, int64_t SqPad, int64_t Skv, int64_t SkvPad,
                               int64_t outSkv, uint32_t D, int32_t causal, int32_t hasMask,
                               GM_ADDR nfFlags)
    {
        aHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(aHi));
        aLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(aLo));
        bHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bHi));
        if constexpr (TwoTermB) {
            bLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bLo));
        }
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outMat));

        pipe.InitBuffer(inA1_, 2, BK * BM * sizeof(bfloat16_t));
        pipe.InitBuffer(inB1_, 2, BK * BN * sizeof(bfloat16_t));
        pipe.InitBuffer(inA2_, 2, BM * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inB2_, 2, BK * BN * sizeof(bfloat16_t));
        pipe.InitBuffer(outCO1_, 1, BM * BN * sizeof(float));

        const int64_t gSize = Hq / Hkv;
        const int64_t mTiles = SkvPad / BM;  // key tiles
        const int64_t nTiles = D / BN;
        const int64_t totalItems = B * Hkv * mTiles * nTiles;
        const bool skipCausal = (causal != 0) && (hasMask == 0);
        int64_t lastGroup = -1;
        bool lastNf = false;

        for (int64_t item = AscendC::GetBlockIdx(); item < totalItems; item += AscendC::GetBlockNum()) {
            const int64_t nt = item % nTiles;
            const int64_t tmp1 = item / nTiles;
            const int64_t mt = tmp1 % mTiles;
            const int64_t bkvh = tmp1 / mTiles;
            if (nfFlags != nullptr) {
                if (bkvh != lastGroup) {
                    lastNf = HasNonFiniteGroupAIC(nfFlags, bkvh);
                    lastGroup = bkvh;
                }
                if (lastNf) continue;
            }
            const int64_t b = bkvh / Hkv;
            const int64_t kvh = bkvh - b * Hkv;

            const int64_t m0 = mt * BM;  // shifted key start
            const int64_t n0 = nt * BN;  // headDim start
            if (m0 >= outSkv) continue;

            int64_t qStart = 0;
            if (skipCausal) {
                const int64_t firstVisibleQ = m0 + Sq - Skv;
                if (firstVisibleQ >= Sq) {
                    // Entire key tile is strictly causal-masked for all queries: all aHi/aLo are 0.
                    qStart = SqPad - BK;  // execute 1 zero Mmad so Fixpipe writes exact 0s
                } else if (firstVisibleQ > 0) {
                    qStart = (firstVisibleQ / BK) * BK;
                }
            }

            const uint32_t mBlocks = BM / FRAC;
            const uint32_t nBlocks = BN / FRAC;
            const uint32_t kBlocks = BK / FRAC;
            const int64_t oBase = bkvh * outSkv * D;

            auto c1 = outCO1_.AllocTensor<float>();
            bool isFirst = true;

            for (int64_t g = 0; g < gSize; ++g) {
                const int64_t bh = b * Hq + kvh * gSize + g;
                const int64_t aBase = bh * SqPad * SkvPad;
                const int64_t bBase = bh * SqPad * D;

                for (int64_t q0 = qStart; q0 < SqPad; q0 += BK) {
                    // Load A_hi^T: physical [BK(q), BM(k)] at aBase + q0 * SkvPad + m0
                    auto a1Hi = inA1_.AllocTensor<bfloat16_t>();
                    CopyNdToL1Nz(a1Hi, aHiGm_, aBase + q0 * SkvPad + m0, BK, BM, SkvPad);
                    inA1_.EnQue(a1Hi);

                    // Load B_hi: physical [BK(q), BN(D)] at bBase + q0 * D + n0
                    auto b1Hi = inB1_.AllocTensor<bfloat16_t>();
                    CopyNdToL1Nz(b1Hi, bHiGm_, bBase + q0 * D + n0, BK, BN, D);
                    inB1_.EnQue(b1Hi);

                    a1Hi = inA1_.DeQue<bfloat16_t>();
                    auto a2Hi = inA2_.AllocTensor<bfloat16_t>();
                    LoadL1ToL0A_Trans(a2Hi, a1Hi, mBlocks, kBlocks);
                    inA2_.EnQue(a2Hi);
                    inA1_.FreeTensor(a1Hi);

                    b1Hi = inB1_.DeQue<bfloat16_t>();
                    auto b2Hi = inB2_.AllocTensor<bfloat16_t>();
                    LoadL1ToL0B_RhsNoTrans(b2Hi, b1Hi, kBlocks, nBlocks);
                    inB2_.EnQue(b2Hi);
                    inB1_.FreeTensor(b1Hi);

                    a2Hi = inA2_.DeQue<bfloat16_t>();
                    b2Hi = inB2_.DeQue<bfloat16_t>();

                    AscendC::MmadParams mp;
                    mp.m = BM;
                    mp.n = BN;
                    mp.k = BK;
                    mp.unitFlag = 0;
                    mp.cmatrixSource = false;
                    mp.cmatrixInitVal = isFirst;
                    AscendC::Mmad(c1, a2Hi, b2Hi, mp);
                    isFirst = false;

                    // Term 2: A_lo^T @ B_hi (reuses b2Hi in L0B!)
                    auto a1Lo = inA1_.AllocTensor<bfloat16_t>();
                    CopyNdToL1Nz(a1Lo, aLoGm_, aBase + q0 * SkvPad + m0, BK, BM, SkvPad);
                    inA1_.EnQue(a1Lo);
                    a1Lo = inA1_.DeQue<bfloat16_t>();
                    auto a2Lo = inA2_.AllocTensor<bfloat16_t>();
                    LoadL1ToL0A_Trans(a2Lo, a1Lo, mBlocks, kBlocks);
                    inA2_.EnQue(a2Lo);
                    inA1_.FreeTensor(a1Lo);
                    a2Lo = inA2_.DeQue<bfloat16_t>();
                    mp.cmatrixInitVal = false;
                    AscendC::Mmad(c1, a2Lo, b2Hi, mp);
                    inA2_.FreeTensor(a2Lo);
                    inB2_.FreeTensor(b2Hi);

                    if constexpr (TwoTermB) {
                        // Term 3: A_hi^T @ B_lo (reuses a2Hi in L0A!)
                        auto b1Lo = inB1_.AllocTensor<bfloat16_t>();
                        CopyNdToL1Nz(b1Lo, bLoGm_, bBase + q0 * D + n0, BK, BN, D);
                        inB1_.EnQue(b1Lo);
                        b1Lo = inB1_.DeQue<bfloat16_t>();
                        auto b2Lo = inB2_.AllocTensor<bfloat16_t>();
                        LoadL1ToL0B_RhsNoTrans(b2Lo, b1Lo, kBlocks, nBlocks);
                        inB2_.EnQue(b2Lo);
                        inB1_.FreeTensor(b1Lo);
                        b2Lo = inB2_.DeQue<bfloat16_t>();
                        mp.cmatrixInitVal = false;
                        AscendC::Mmad(c1, a2Hi, b2Lo, mp);
                        inB2_.FreeTensor(b2Lo);
                    }
                    inA2_.FreeTensor(a2Hi);
                }
            }

            outCO1_.EnQue(c1);
            c1 = outCO1_.DeQue<float>();
            const uint32_t mOut = static_cast<uint32_t>((outSkv - m0 < BM) ? (outSkv - m0) : BM);
            AscendC::FixpipeParamsV220 fp;
            fp.nSize = BN;
            fp.mSize = static_cast<uint16_t>(mOut);
            fp.srcStride = BM;
            fp.dstStride = D;
            fp.ndNum = 1;
            fp.srcNdStride = 0;
            fp.dstNdStride = 0;
            fp.quantPre = QuantMode_t::F322BF16;
            fp.reluEn = false;
            fp.isChannelSplit = false;
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                outGm_[oBase + m0 * D + n0], c1, fp);
            outCO1_.FreeTensor(c1);
        }
    }

private:
    AscendC::GlobalTensor<bfloat16_t> aHiGm_, aLoGm_, bHiGm_, bLoGm_, outGm_;
    AscendC::TQue<AscendC::TPosition::A1, 2> inA1_;
    AscendC::TQue<AscendC::TPosition::B1, 2> inB1_;
    AscendC::TQue<AscendC::TPosition::A2, 2> inA2_;
    AscendC::TQue<AscendC::TPosition::B2, 2> inB2_;
    AscendC::TQue<AscendC::TPosition::CO1, 1> outCO1_;
};

class KernelBwdScanNonFinite {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR dO,
                               int64_t B, int64_t Hq, int64_t Hkv,
                               int64_t Sq, int64_t SqPad, int64_t SkvPad, uint32_t D,
                               GM_ADDR nfFlags)
    {
        const uint32_t bid = AscendC::GetBlockIdx();
        const uint32_t bnum = AscendC::GetBlockNum();
        constexpr uint32_t CHUNK_F32 = NF_SCAN_CHUNK / 2;
        pipe.InitBuffer(inQ_, 2, NF_SCAN_CHUNK * sizeof(int16_t));
        pipe.InitBuffer(tmpBuf_, NF_SCAN_CHUNK * sizeof(int16_t));
        pipe.InitBuffer(accBfBuf_, NF_SCAN_CHUNK * sizeof(int16_t));
        pipe.InitBuffer(accF32Buf_, CHUNK_F32 * sizeof(int32_t));
        pipe.InitBuffer(maskBfBuf_, NF_SCAN_CHUNK * sizeof(int16_t));
        pipe.InitBuffer(maskAbs32Buf_, CHUNK_F32 * sizeof(int32_t));
        pipe.InitBuffer(outBuf_, NF_FLAG_STRIDE * sizeof(int32_t));

        auto accBf = accBfBuf_.Get<int16_t>();
        auto accF32 = accF32Buf_.Get<int32_t>();
        auto maskBf = maskBfBuf_.Get<int16_t>();
        auto maskAbs32 = maskAbs32Buf_.Get<int32_t>();
        auto maskAbs16 = maskAbs32.ReinterpretCast<int16_t>();
        auto tmp = tmpBuf_.Get<int16_t>();
        AscendC::Duplicate(maskBf, static_cast<int16_t>(0x7F80), NF_SCAN_CHUNK);
        AscendC::Duplicate(maskAbs32, static_cast<int32_t>(0x7FFFFFFF), CHUNK_F32);
        AscendC::PipeBarrier<PIPE_V>();

        const auto evVS = pipe.AllocEventID<AscendC::HardEvent::V_S>();
        const auto evSV = pipe.AllocEventID<AscendC::HardEvent::S_V>();
        const auto evSMTE3 = pipe.AllocEventID<AscendC::HardEvent::S_MTE3>();
        const auto evMTE3S = pipe.AllocEventID<AscendC::HardEvent::MTE3_S>();

        AscendC::GlobalTensor<int32_t> fg;
        fg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(nfFlags));
        const int64_t gSize = Hq / Hkv;
        const int64_t numGroups = B * Hkv;
        const int64_t qGroupElems = gSize * SqPad * static_cast<int64_t>(D);
        const int64_t kvGroupElems = SkvPad * static_cast<int64_t>(D);
        const int64_t doGroupElems = gSize * Sq * static_cast<int64_t>(D);

        for (int64_t group = bid; group < numGroups; group += bnum) {
            AscendC::Duplicate(accBf, static_cast<int16_t>(0), NF_SCAN_CHUNK);
            AscendC::Duplicate(accF32, static_cast<int32_t>(0), CHUNK_F32);
            AscendC::PipeBarrier<PIPE_V>();

            ScanBf16Slice(q, group * qGroupElems, qGroupElems, accBf, maskBf, tmp);
            ScanBf16Slice(k, group * kvGroupElems, kvGroupElems, accBf, maskBf, tmp);
            ScanBf16Slice(v, group * kvGroupElems, kvGroupElems, accBf, maskBf, tmp);
            ScanFp32Bf16OvfSlice(dO, group * doGroupElems, doGroupElems, accF32, maskAbs16, tmp);

            for (uint32_t half = NF_SCAN_CHUNK / 2; half >= 64; half >>= 1) {
                AscendC::Max(accBf, accBf, accBf[half], half);
                AscendC::PipeBarrier<PIPE_V>();
            }
            for (uint32_t half = CHUNK_F32 / 2; half >= 32; half >>= 1) {
                AscendC::Max(accF32, accF32, accF32[half], half);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(evVS);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVS);
            int32_t found = 0;
            for (uint32_t i = 0; i < 64; ++i) {
                if (accBf.GetValue(i) == static_cast<int16_t>(0x7F80)) {
                    found = 1;
                    break;
                }
            }
            if (!found) {
                for (uint32_t i = 0; i < 32; ++i) {
                    if (accF32.GetValue(i) >= FP32_BF16_OVF_THRESH) {
                        found = 1;
                        break;
                    }
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV);

            auto outL = outBuf_.Get<int32_t>();
            for (uint32_t i = 0; i < NF_FLAG_STRIDE; ++i) {
                outL.SetValue(i, found);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evSMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evSMTE3);
            AscendC::DataCopy(fg[group * NF_FLAG_STRIDE], outL, NF_FLAG_STRIDE);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evMTE3S);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evMTE3S);
        }

        pipe.ReleaseEventID<AscendC::HardEvent::V_S>(evVS);
        pipe.ReleaseEventID<AscendC::HardEvent::S_V>(evSV);
        pipe.ReleaseEventID<AscendC::HardEvent::S_MTE3>(evSMTE3);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(evMTE3S);
    }

private:
    __aicore__ inline void ScanBf16Slice(GM_ADDR ptr, int64_t baseOff, int64_t numElems,
                                         const AscendC::LocalTensor<int16_t>& acc,
                                         const AscendC::LocalTensor<int16_t>& mask,
                                         const AscendC::LocalTensor<int16_t>& tmp)
    {
        if (ptr == nullptr || numElems <= 0) return;
        AscendC::GlobalTensor<int16_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(ptr));
        for (int64_t off = 0; off < numElems; off += NF_SCAN_CHUNK) {
            const uint32_t cnt = static_cast<uint32_t>(
                (numElems - off < NF_SCAN_CHUNK) ? (numElems - off) : NF_SCAN_CHUNK);
            const uint32_t cntAligned = (cnt + 15u) & ~15u;
            auto in = inQ_.AllocTensor<int16_t>();
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(int16_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int16_t> pp{
                true, 0, static_cast<uint8_t>(cntAligned - cnt), 0};
            AscendC::DataCopyPad(in, gm[baseOff + off], cp, pp);
            inQ_.EnQue(in);
            in = inQ_.DeQue<int16_t>();
            AscendC::And(tmp, in, mask, cntAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max(acc, acc, tmp, cntAligned);
            AscendC::PipeBarrier<PIPE_V>();
            inQ_.FreeTensor(in);
        }
    }

    __aicore__ inline void ScanFp32Bf16OvfSlice(GM_ADDR ptr, int64_t baseF32, int64_t numF32,
                                                const AscendC::LocalTensor<int32_t>& accF32,
                                                const AscendC::LocalTensor<int16_t>& maskAbs16,
                                                const AscendC::LocalTensor<int16_t>& tmp16)
    {
        if (ptr == nullptr || numF32 <= 0) return;
        constexpr uint32_t CHUNK_F32 = NF_SCAN_CHUNK / 2;
        AscendC::GlobalTensor<int16_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(ptr));
        for (int64_t off = 0; off < numF32; off += CHUNK_F32) {
            const uint32_t cntF32 = static_cast<uint32_t>(
                (numF32 - off < CHUNK_F32) ? (numF32 - off) : CHUNK_F32);
            const uint32_t cntI16 = cntF32 * 2;
            const uint32_t cntI16Aligned = (cntI16 + 15u) & ~15u;
            const uint32_t cntF32Aligned = cntI16Aligned / 2;
            auto in = inQ_.AllocTensor<int16_t>();
            AscendC::DataCopyExtParams cp{
                1, static_cast<uint32_t>(cntI16 * sizeof(int16_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int16_t> pp{
                true, 0, static_cast<uint8_t>(cntI16Aligned - cntI16), 0};
            AscendC::DataCopyPad(in, gm[(baseF32 + off) * 2], cp, pp);
            inQ_.EnQue(in);
            in = inQ_.DeQue<int16_t>();
            AscendC::And(tmp16, in, maskAbs16, cntI16Aligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max(accF32, accF32, tmp16.ReinterpretCast<int32_t>(), cntF32Aligned);
            AscendC::PipeBarrier<PIPE_V>();
            inQ_.FreeTensor(in);
        }
    }

    AscendC::TQue<AscendC::TPosition::VECIN, 2> inQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf_, accBfBuf_, accF32Buf_, maskBfBuf_, maskAbs32Buf_, outBuf_;
};

}  // namespace det_attn_bwd_cube

extern "C" __global__ __vector__ void det_attn_bwd_scan_nonfinite_bf16_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR dO,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad, int64_t SkvPad, uint32_t D,
    GM_ADDR nfFlags)
{
    AscendC::TPipe pipe;
    det_attn_bwd_cube::KernelBwdScanNonFinite op;
    op.Run(pipe, q, k, v, dO, B, Hq, Hkv, Sq, SqPad, SkvPad, D, nfFlags);
}

extern "C" __global__ __vector__ void det_attn_bwd_rows_fallback_bf16_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR dO, GM_ADDR mask,
    GM_ADDR p, GM_ADDR ds, GM_ADDR dq,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t Skv, uint32_t headDim,
    float scale, int32_t causal, int32_t hasMask, GM_ADDR nfFlags)
{
    AscendC::TPipe pipe;
    KernelDetAttentionBackward<bfloat16_t, true> op(&pipe);
    op.Init(q, k, v, dO, mask, p, ds, dq, nullptr, nullptr, B, Hq, Hkv, Sq, Skv, headDim,
            scale, causal, hasMask);
    op.ProcessRowsFiltered(nfFlags, det_attn_bwd_cube::NF_FLAG_STRIDE);
}

extern "C" __global__ __vector__ void det_attn_bwd_dkdv_fallback_bf16_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR dO, GM_ADDR mask,
    GM_ADDR p, GM_ADDR ds, GM_ADDR dk, GM_ADDR dv,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t Skv, uint32_t headDim,
    float scale, int32_t causal, int32_t hasMask, GM_ADDR nfFlags)
{
    AscendC::TPipe pipe;
    KernelDetAttentionBackward<bfloat16_t, false> op(&pipe);
    op.Init(q, k, v, dO, mask, p, ds, nullptr, dk, dv, B, Hq, Hkv, Sq, Skv, headDim,
            scale, causal, hasMask);
    op.ProcessDKDVAllFiltered(nfFlags, det_attn_bwd_cube::NF_FLAG_STRIDE);
}

extern "C" __global__ __vector__ void det_attn_bwd_split_do_bf16_kernel(
    GM_ADDR dO, GM_ADDR dOHi, GM_ADDR dOLo,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad, uint32_t D, GM_ADDR nfFlags)
{
    AscendC::TPipe pipe;
    det_attn_bwd_cube::KernelSplitDoBf16 op;
    op.Run(pipe, dO, dOHi, dOLo, B, Hq, Hkv, Sq, SqPad, D, nfFlags);
}

extern "C" __global__ __vector__ void det_attn_bwd_shift_kv_bf16_kernel(
    GM_ADDR mask, GM_ADDR k, GM_ADDR v, GM_ADDR keyBegin, GM_ADDR kSh, GM_ADDR vSh,
    int64_t B, int64_t Hkv, int64_t Skv, int64_t SkvPad, uint32_t D)
{
    AscendC::TPipe pipe;
    det_attn_bwd_cube::KernelFindKeyBeginAndShiftKV op;
    op.Run(pipe, mask, k, v, keyBegin, kSh, vSh, B, Hkv, Skv, SkvPad, D);
}

extern "C" __global__ __vector__ void det_attn_bwd_unshift_dkdv_bf16_kernel(
    GM_ADDR keyBegin, GM_ADDR dkSh, GM_ADDR dvSh, GM_ADDR dkOut, GM_ADDR dvOut,
    int64_t B, int64_t Hkv, int64_t Skv, int64_t SkvPad, uint32_t D, GM_ADDR nfFlags)
{
    AscendC::TPipe pipe;
    det_attn_bwd_cube::KernelUnshiftDKDV op;
    op.Run(pipe, keyBegin, dkSh, dvSh, dkOut, dvOut, B, Hkv, Skv, SkvPad, D, nfFlags);
}

extern "C" __global__ __cube__ void det_attn_bwd_qk_cube_bf16_kernel(
    GM_ADDR qPad, GM_ADDR kSh, GM_ADDR sOut,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad,
    int64_t Skv, int64_t SkvPad, uint32_t D, int32_t causal, int32_t hasMask, GM_ADDR nfFlags)
{
    AscendC::TPipe pipe;
    det_attn_bwd_cube::KernelBwdScoreCube<false> op;
    op.Run(pipe, qPad, nullptr, kSh, sOut, B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, D,
           causal, hasMask, nfFlags);
}

extern "C" __global__ __cube__ void det_attn_bwd_dov_cube_bf16_kernel(
    GM_ADDR dOHi, GM_ADDR dOLo, GM_ADDR vSh, GM_ADDR dovOut,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad,
    int64_t Skv, int64_t SkvPad, uint32_t D, int32_t causal, int32_t hasMask, GM_ADDR nfFlags)
{
    AscendC::TPipe pipe;
    det_attn_bwd_cube::KernelBwdScoreCube<true> op;
    op.Run(pipe, dOHi, dOLo, vSh, dovOut, B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, D,
           causal, hasMask, nfFlags);
}

extern "C" __global__ __vector__ void det_attn_bwd_softmax_vec_bf16_kernel(
    GM_ADDR sIn, GM_ADDR dovIn, GM_ADDR mask, GM_ADDR keyBegin,
    GM_ADDR pHiOut, GM_ADDR pLoOut, GM_ADDR dsHiOut, GM_ADDR dsLoOut,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad,
    int64_t Skv, int64_t SkvPad, float scale, int32_t causal, int32_t hasMask, GM_ADDR nfFlags)
{
    AscendC::TPipe pipe;
    det_attn_bwd_cube::KernelBwdSoftmaxVec op;
    op.Skv_ = Skv;
    op.Run(pipe, sIn, dovIn, mask, keyBegin, pHiOut, pLoOut, dsHiOut, dsLoOut,
           B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, scale, causal, hasMask, nfFlags);
}

extern "C" __global__ __cube__ void det_attn_bwd_dq_cube_bf16_kernel(
    GM_ADDR dsHi, GM_ADDR dsLo, GM_ADDR kSh, GM_ADDR dqOut,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad,
    int64_t Skv, int64_t SkvPad, uint32_t D, int32_t causal, int32_t hasMask, GM_ADDR nfFlags)
{
    AscendC::TPipe pipe;
    det_attn_bwd_cube::KernelBwdDqCube op;
    op.Run(pipe, dsHi, dsLo, kSh, dqOut, B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, D,
           causal, hasMask, nfFlags);
}

extern "C" __global__ __cube__ void det_attn_bwd_dk_cube_bf16_kernel(
    GM_ADDR dsHi, GM_ADDR dsLo, GM_ADDR qPad, GM_ADDR dkOut,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad,
    int64_t Skv, int64_t SkvPad, int64_t outSkv, uint32_t D, int32_t causal, int32_t hasMask,
    GM_ADDR nfFlags)
{
    AscendC::TPipe pipe;
    det_attn_bwd_cube::KernelBwdDkDvCube<false> op;
    op.Run(pipe, dsHi, dsLo, qPad, nullptr, dkOut, B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, outSkv, D,
           causal, hasMask, nfFlags);
}

extern "C" __global__ __cube__ void det_attn_bwd_dv_cube_bf16_kernel(
    GM_ADDR pHi, GM_ADDR pLo, GM_ADDR dOHi, GM_ADDR dOLo, GM_ADDR dvOut,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad,
    int64_t Skv, int64_t SkvPad, int64_t outSkv, uint32_t D, int32_t causal, int32_t hasMask,
    GM_ADDR nfFlags)
{
    AscendC::TPipe pipe;
    det_attn_bwd_cube::KernelBwdDkDvCube<true> op;
    op.Run(pipe, pHi, pLo, dOHi, dOLo, dvOut, B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, outSkv, D,
           causal, hasMask, nfFlags);
}

namespace det_attn_bwd_cube {

inline bool UseCubeBackwardBf16()
{
    const char* env = std::getenv("RL_KERNEL_ASCEND_DETATTN_BWD");
    if (env && std::strcmp(env, "vector") == 0) {
        return false;
    }
    return true;
}

inline std::vector<torch::Tensor> LaunchBackwardCubeBf16(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& grad_out_f32,
    const torch::Tensor& mask,
    bool causal,
    float scale,
    bool hasMask)
{
    const int64_t B = q.size(0);
    const int64_t Hq = q.size(1);
    const int64_t Hkv = k.size(1);
    const int64_t Sq = q.size(2);
    const int64_t Skv = k.size(2);
    const uint32_t D = static_cast<uint32_t>(q.size(3));

    const int64_t SqPad = ((Sq + BM - 1) / BM) * BM;
    const int64_t SkvPad = ((Skv + BK - 1) / BK) * BK;

    auto bfOpts = q.options().dtype(at::kBFloat16);
    auto f32Opts = q.options().dtype(at::kFloat);

    // 1. Pad Q/K/V with ATen ops BEFORE flushing the NPU task queue via stream(true)
    torch::Tensor qPad = (Sq == SqPad) ? q : at::constant_pad_nd(q, {0, 0, 0, SqPad - Sq}, 0);
    torch::Tensor kSh, vSh, keyBegin;
    if (!hasMask) {
        kSh = (Skv == SkvPad) ? k : at::constant_pad_nd(k, {0, 0, 0, SkvPad - Skv}, 0);
        vSh = (Skv == SkvPad) ? v : at::constant_pad_nd(v, {0, 0, 0, SkvPad - Skv}, 0);
    }

    // Flush task queue AFTER all ATen ops and BEFORE any raw <<<>>> kernel launch!
    auto stream = c10_npu::getCurrentNPUStream().stream(true);

    // 2. If masked, compute keyBegin[B] and shift K,V -> K_sh,V_sh
    uint8_t* maskPtr = hasMask ? reinterpret_cast<uint8_t*>(mask.mutable_data_ptr()) : nullptr;
    if (hasMask) {
        keyBegin = torch::empty({B}, q.options().dtype(at::kLong));
        kSh = torch::empty({B, Hkv, SkvPad, D}, bfOpts);
        vSh = torch::empty({B, Hkv, SkvPad, D}, bfOpts);
        const uint32_t shiftBlocks = static_cast<uint32_t>(std::min<int64_t>(B * Hkv, 48));
        det_attn_bwd_shift_kv_bf16_kernel<<<shiftBlocks, nullptr, stream>>>(
            maskPtr,
            reinterpret_cast<uint8_t*>(k.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(v.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(keyBegin.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(kSh.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(vSh.mutable_data_ptr()),
            B, Hkv, Skv, SkvPad, D);
    }
    uint8_t* kbPtr = hasMask ? reinterpret_cast<uint8_t*>(keyBegin.mutable_data_ptr()) : nullptr;

    // Run a zero-host-sync, ACLGraph-safe per-(b, hkv) device scan over BF16
    // Q/K_sh/V_sh (non-finite) and FP32 grad_out (non-finite or BF16 RNE
    // overflow >= 0x7F7F8000) for both causal=True and causal=False. Each
    // (b, hkv) group writes its own 64B cacheline so finite groups stay on the
    // Cube fast path while flagged groups route cleanly to the Vector fallback.
    torch::Tensor nfFlags = torch::empty({B * Hkv * static_cast<int64_t>(NF_FLAG_STRIDE)},
                                         q.options().dtype(at::kInt));
    uint8_t* nfFlagPtr = reinterpret_cast<uint8_t*>(nfFlags.mutable_data_ptr());
    const uint32_t scanBlocks = static_cast<uint32_t>(std::min<int64_t>(B * Hkv, 48));
    det_attn_bwd_scan_nonfinite_bf16_kernel<<<scanBlocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(qPad.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(kSh.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(vSh.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(grad_out_f32.mutable_data_ptr()),
        B, Hq, Hkv, Sq, SqPad, SkvPad, D, nfFlagPtr);

    // 3. Split FP32 dO -> (dO_hi, dO_lo) BF16 [B, Hq, SqPad, D]
    torch::Tensor dOHi = torch::empty({B, Hq, SqPad, D}, bfOpts);
    torch::Tensor dOLo = torch::empty({B, Hq, SqPad, D}, bfOpts);
    const int64_t doItems = B * Hq * ((SqPad + 15) / 16);
    const uint32_t doBlocks = static_cast<uint32_t>(std::min<int64_t>(doItems, 48));
    det_attn_bwd_split_do_bf16_kernel<<<doBlocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(grad_out_f32.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dOHi.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dOLo.mutable_data_ptr()),
        B, Hq, Hkv, Sq, SqPad, D, nfFlagPtr);

    // 4. Cube S = Q @ K^T and dOV = (dO_hi, dO_lo) @ V^T [B, Hq, SqPad, SkvPad] FP32
    torch::Tensor sBuf = torch::empty({B, Hq, SqPad, SkvPad}, f32Opts);
    torch::Tensor dovBuf = torch::empty({B, Hq, SqPad, SkvPad}, f32Opts);
    const int64_t scoreItems = B * Hq * (SqPad / BM) * ((SkvPad + BN - 1) / BN);
    const uint32_t scoreBlocks = static_cast<uint32_t>(std::min<int64_t>(scoreItems, CUBE_BLOCKS));
    det_attn_bwd_qk_cube_bf16_kernel<<<scoreBlocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(qPad.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(kSh.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(sBuf.mutable_data_ptr()),
        B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, D, causal ? 1 : 0, hasMask ? 1 : 0, nfFlagPtr);
    det_attn_bwd_dov_cube_bf16_kernel<<<scoreBlocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(dOHi.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dOLo.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(vSh.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dovBuf.mutable_data_ptr()),
        B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, D, causal ? 1 : 0, hasMask ? 1 : 0, nfFlagPtr);

    // 5. Vector Softmax + rowSum + dS -> (P_hi, P_lo, dS_hi, dS_lo) BF16
    // Note: total size of 4 BF16 buffers == 2 FP32 buffers (same HBM as baseline!)
    torch::Tensor pHi = torch::empty({B, Hq, SqPad, SkvPad}, bfOpts);
    torch::Tensor pLo = torch::empty({B, Hq, SqPad, SkvPad}, bfOpts);
    torch::Tensor dsHi = torch::empty({B, Hq, SqPad, SkvPad}, bfOpts);
    torch::Tensor dsLo = torch::empty({B, Hq, SqPad, SkvPad}, bfOpts);
    const uint32_t smBlocks = static_cast<uint32_t>(std::min<int64_t>(B * Hq * SqPad, 48));
    det_attn_bwd_softmax_vec_bf16_kernel<<<smBlocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(sBuf.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dovBuf.mutable_data_ptr()),
        maskPtr, kbPtr,
        reinterpret_cast<uint8_t*>(pHi.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(pLo.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dsHi.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dsLo.mutable_data_ptr()),
        B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, scale, causal ? 1 : 0, hasMask ? 1 : 0, nfFlagPtr);

    // 6. Cube dQ = (dS_hi, dS_lo) @ K_sh -> dq [B, Hq, Sq, D] BF16
    torch::Tensor dq = torch::empty_like(q);
    const int64_t dqItems = B * Hq * (SqPad / BM) * (D / BN);
    const uint32_t dqBlocks = static_cast<uint32_t>(std::min<int64_t>(dqItems, CUBE_BLOCKS));
    det_attn_bwd_dq_cube_bf16_kernel<<<dqBlocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(dsHi.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dsLo.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(kSh.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dq.mutable_data_ptr()),
        B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, D, causal ? 1 : 0, hasMask ? 1 : 0, nfFlagPtr);

    // 7. Cube dK and dV
    torch::Tensor dk = torch::empty_like(k);
    torch::Tensor dv = torch::empty_like(v);
    torch::Tensor dkDst = hasMask ? torch::empty({B, Hkv, SkvPad, D}, bfOpts) : dk;
    torch::Tensor dvDst = hasMask ? torch::empty({B, Hkv, SkvPad, D}, bfOpts) : dv;
    const int64_t outSkv = hasMask ? SkvPad : Skv;
    const int64_t dkdvItems = B * Hkv * (SkvPad / BM) * (D / BN);
    const uint32_t dkdvBlocks = static_cast<uint32_t>(std::min<int64_t>(dkdvItems, CUBE_BLOCKS));
    det_attn_bwd_dk_cube_bf16_kernel<<<dkdvBlocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(dsHi.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dsLo.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(qPad.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dkDst.mutable_data_ptr()),
        B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, outSkv, D, causal ? 1 : 0, hasMask ? 1 : 0, nfFlagPtr);
    det_attn_bwd_dv_cube_bf16_kernel<<<dkdvBlocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pHi.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(pLo.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dOHi.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dOLo.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dvDst.mutable_data_ptr()),
        B, Hq, Hkv, Sq, SqPad, Skv, SkvPad, outSkv, D, causal ? 1 : 0, hasMask ? 1 : 0, nfFlagPtr);

    if (hasMask) {
        const uint32_t unshiftBlocks = static_cast<uint32_t>(std::min<int64_t>(B * Hkv, 48));
        det_attn_bwd_unshift_dkdv_bf16_kernel<<<unshiftBlocks, nullptr, stream>>>(
            kbPtr,
            reinterpret_cast<uint8_t*>(dkDst.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(dvDst.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(dk.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(dv.mutable_data_ptr()),
            B, Hkv, Skv, SkvPad, D, nfFlagPtr);
    }

    // 8. Per-(b, hkv) Vector fallback for any group flagged by the scan.
    // Reuses padded FP32 sBuf/dovBuf as (p, ds) workspace after releasing split buffers.
    pHi = torch::Tensor();
    pLo = torch::Tensor();
    dsHi = torch::Tensor();
    dsLo = torch::Tensor();
    dOHi = torch::Tensor();
    dOLo = torch::Tensor();
    const int64_t rows = B * Hq * Sq;
    const int64_t keyTiles = (Skv + TILE_K - 1) / TILE_K;
    const int64_t keyItems = B * Hkv * keyTiles;
    const uint32_t rowBlocks = static_cast<uint32_t>(std::min(rows, int64_t(512)));
    const uint32_t keyBlocks = static_cast<uint32_t>(std::min(keyItems, int64_t(512)));
    det_attn_bwd_rows_fallback_bf16_kernel<<<rowBlocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(k.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(v.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(grad_out_f32.mutable_data_ptr()),
        maskPtr,
        reinterpret_cast<uint8_t*>(sBuf.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dovBuf.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dq.mutable_data_ptr()),
        B, Hq, Hkv, Sq, Skv, D, scale, causal ? 1 : 0, hasMask ? 1 : 0, nfFlagPtr);
    det_attn_bwd_dkdv_fallback_bf16_kernel<<<keyBlocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(k.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(v.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(grad_out_f32.mutable_data_ptr()),
        maskPtr,
        reinterpret_cast<uint8_t*>(sBuf.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dovBuf.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dk.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(dv.mutable_data_ptr()),
        B, Hq, Hkv, Sq, Skv, D, scale, causal ? 1 : 0, hasMask ? 1 : 0, nfFlagPtr);

    return {dq, dk, dv};
}

}  // namespace det_attn_bwd_cube
