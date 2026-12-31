// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
#pragma once

// Cube-Vector accelerated deterministic attention forward (Dense + Paged Decode)
// for BF16 on dav-2201.
//
// Both Dense Forward and Paged Decode execute the EXACT same per-row arithmetic:
//   1. Q @ K^T via Cube Mmad (BF16 x BF16 -> FP32, BK=64 ascending).
//   2. keyBegin-anchored TILE_N=64 Vector FP32 softmax -> lse + (P_hi, P_lo) BF16.
//   3. O = (P_hi, P_lo) @ V via Cube Mmad (BK=64 ascending, keyBegin-anchored)
//      -> Fixpipe NoQuant (FP32) or Fixpipe F322BF16 (RNE BF16).
//
// Because Mmad dot products and 2-term BF16 P@V accumulation are independent of
// batch size, row position, and BM/BN tile dimensions, Dense Forward (Sq >= 1)
// and Paged Decode (Sq = 1) are bitwise identical (0 ULP, 0 mismatched tokens).

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include "kernel_operator.h"

namespace det_attn_fwd_cube {

constexpr uint32_t FRAC = 16;
constexpr uint32_t FRAC_ELEMS = 256;
constexpr uint32_t BM = 64;
constexpr uint32_t BN = 128;
constexpr uint32_t BK = 64;
constexpr uint32_t CUBE_BLOCKS = 24;
constexpr uint32_t SOFTMAX_TILE = 64;
constexpr uint32_t UB_CACHE_MAX_KEYS = 4096;
constexpr float NEG_INF_F = -3.402823466e+38f;
constexpr float LSE_INVALID_F = -std::numeric_limits<float>::infinity();
constexpr float INVALID_DECODE_F = std::numeric_limits<float>::quiet_NaN();
constexpr uint32_t KV_NF_STRIDE = 8;  // 8 int64 = 64B cacheline per (b, hkv)
constexpr uint32_t NF_SCAN_ROWS = 16;

__aicore__ inline int64_t ReadFirstNfShAIC(GM_ADDR kvFirstNf, int64_t groupIdx, int64_t defaultVal)
{
    if (kvFirstNf == nullptr) {
        return defaultVal;
    }
    AscendC::GlobalTensor<int64_t> fg;
    fg.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(kvFirstNf));
    const int64_t off = groupIdx * KV_NF_STRIDE;
    AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                      AscendC::DcciDst::CACHELINE_OUT>(fg[off]);
    return fg.GetValue(off);
}

__aicore__ inline void CopyNdToL1Nz(AscendC::LocalTensor<bfloat16_t> dstL1,
                                    const AscendC::GlobalTensor<bfloat16_t>& srcGm,
                                    int64_t baseOffset,
                                    uint32_t rows,
                                    uint32_t cols,
                                    int64_t srcRowStride,
                                    uint32_t validRows = 0xFFFFFFFFu)
{
    if (validRows > rows) {
        validRows = rows;
    }
    if (validRows < rows) {
        AscendC::InitConstValueParams<uint16_t> initParams;
        initParams.repeatTimes = 1;
        initParams.blockNum = static_cast<uint16_t>((rows * cols * sizeof(bfloat16_t)) / 32);
        initParams.dstGap = 0;
        initParams.initValue = 0;
        AscendC::InitConstValue(dstL1.ReinterpretCast<uint16_t>(), initParams);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (validRows == 0) {
            return;
        }
    }
    if (srcRowStride <= 65535) {
        AscendC::Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = static_cast<uint16_t>(validRows);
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
        for (uint32_t r = 0; r < validRows; ++r) {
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
// Dense Forward Helper: Compute keyBegin[B] and shift K,V -> K_sh,V_sh
// ---------------------------------------------------------------------------
class KernelFwdShiftKV {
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
// Dense Forward Cube Kernel 1: S = Q[qStart:qStart+qChunk] @ K_sh^T -> FP32
// ---------------------------------------------------------------------------
class KernelFwdQkCube {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe,
                               GM_ADDR qPad, GM_ADDR kSh, GM_ADDR sOut,
                               int64_t B, int64_t Hq, int64_t Hkv,
                               int64_t Sq, int64_t SqPad, int64_t qStart, int64_t qChunk,
                               int64_t Skv, int64_t SkvPad, uint32_t D,
                               int32_t causal, int32_t hasMask, GM_ADDR kvFirstNf)
    {
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qPad));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kSh));
        sGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sOut));

        pipe.InitBuffer(inA1_, 2, BM * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inB1_, 2, BN * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inA2_, 2, BM * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inB2_, 2, BN * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(outCO1_, 1, BM * BN * sizeof(float));

        const int64_t gSize = Hq / Hkv;
        const int64_t mTiles = qChunk / BM;
        const int64_t nTiles = (SkvPad + BN - 1) / BN;
        const int64_t totalItems = B * Hq * mTiles * nTiles;
        const bool skipCausal = (causal != 0) && (hasMask == 0);
        int64_t lastGroup = -1;
        int64_t lastFirstNfSh = SkvPad;

        for (int64_t item = AscendC::GetBlockIdx(); item < totalItems; item += AscendC::GetBlockNum()) {
            const int64_t nt = item % nTiles;
            const int64_t tmp1 = item / nTiles;
            const int64_t mt = tmp1 % mTiles;
            const int64_t bh = tmp1 / mTiles;
            const int64_t b = bh / Hq;
            const int64_t qh = bh - b * Hq;
            const int64_t kvh = qh / gSize;
            int64_t firstNfSh = SkvPad;
            if (kvFirstNf != nullptr) {
                const int64_t group = b * Hkv + kvh;
                if (group != lastGroup) {
                    lastFirstNfSh = ReadFirstNfShAIC(kvFirstNf, group, SkvPad);
                    lastGroup = group;
                }
                firstNfSh = lastFirstNfSh;
            }

            const int64_t mLocal = mt * BM;
            const int64_t mGlobal = qStart + mLocal;
            const int64_t n0 = nt * BN;
            if (mGlobal >= Sq) continue;
            if (n0 >= firstNfSh) continue;

            if (skipCausal) {
                const int64_t lastRow = (mGlobal + BM - 1 < Sq) ? (mGlobal + BM - 1) : (Sq - 1);
                const int64_t causalKeep = lastRow + Skv - Sq;
                if (n0 > causalKeep) continue;
            }

            const uint32_t nTile = static_cast<uint32_t>(
                (SkvPad - n0 < BN) ? (SkvPad - n0) : BN);
            const uint32_t validRows = static_cast<uint32_t>(
                (firstNfSh - n0 < nTile) ? (firstNfSh - n0) : nTile);
            const uint32_t mBlocks = BM / FRAC;
            const uint32_t nBlocks = nTile / FRAC;
            const uint32_t kBlocks = BK / FRAC;

            const int64_t aBase = bh * SqPad * D;
            const int64_t bBase = (b * Hkv + kvh) * SkvPad * D;
            const int64_t oBase = bh * qChunk * SkvPad;

            auto c1 = outCO1_.AllocTensor<float>();
            for (uint32_t k0 = 0; k0 < D; k0 += BK) {
                auto a1 = inA1_.AllocTensor<bfloat16_t>();
                auto b1 = inB1_.AllocTensor<bfloat16_t>();
                CopyNdToL1Nz(a1, qGm_, aBase + mGlobal * D + k0, BM, BK, D);
                CopyNdToL1Nz(b1, kGm_, bBase + n0 * D + k0, nTile, BK, D, validRows);
                inA1_.EnQue(a1);
                inB1_.EnQue(b1);

                a1 = inA1_.DeQue<bfloat16_t>();
                b1 = inB1_.DeQue<bfloat16_t>();
                auto a2 = inA2_.AllocTensor<bfloat16_t>();
                auto b2 = inB2_.AllocTensor<bfloat16_t>();
                LoadL1ToL0A_NoTrans(a2, a1, mBlocks, kBlocks);
                LoadL1ToL0B_RhsTrans(b2, b1, kBlocks, nBlocks);
                inA2_.EnQue(a2);
                inB2_.EnQue(b2);
                inA1_.FreeTensor(a1);
                inB1_.FreeTensor(b1);

                a2 = inA2_.DeQue<bfloat16_t>();
                b2 = inB2_.DeQue<bfloat16_t>();
                AscendC::MmadParams mp;
                mp.m = BM;
                mp.n = static_cast<uint16_t>(nTile);
                mp.k = BK;
                mp.unitFlag = 0;
                mp.cmatrixSource = false;
                mp.cmatrixInitVal = (k0 == 0);
                AscendC::Mmad(c1, a2, b2, mp);
                inA2_.FreeTensor(a2);
                inB2_.FreeTensor(b2);
            }

            outCO1_.EnQue(c1);
            c1 = outCO1_.DeQue<float>();
            const uint32_t mOut = static_cast<uint32_t>((Sq - mGlobal < BM) ? (Sq - mGlobal) : BM);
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
                sGm_[oBase + mLocal * SkvPad + n0], c1, fp);
            outCO1_.FreeTensor(c1);
        }
    }

private:
    AscendC::GlobalTensor<bfloat16_t> qGm_, kGm_;
    AscendC::GlobalTensor<float> sGm_;
    AscendC::TQue<AscendC::TPosition::A1, 2> inA1_;
    AscendC::TQue<AscendC::TPosition::B1, 2> inB1_;
    AscendC::TQue<AscendC::TPosition::A2, 2> inA2_;
    AscendC::TQue<AscendC::TPosition::B2, 2> inB2_;
    AscendC::TQue<AscendC::TPosition::CO1, 1> outCO1_;
};

// ---------------------------------------------------------------------------
// Dense Forward Vector Kernel 2: Softmax -> lse + (P_hi, P_lo) BF16
// ---------------------------------------------------------------------------
class KernelFwdSoftmaxVec {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe,
                               GM_ADDR sIn, GM_ADDR mask, GM_ADDR keyBegin,
                               GM_ADDR lseOut, GM_ADDR pHiOut, GM_ADDR pLoOut,
                               int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad,
                               int64_t qStart, int64_t qChunk,
                               int64_t Skv, int64_t SkvPad, float scale,
                               int32_t causal, int32_t hasMask,
                               GM_ADDR kvFirstNf, GM_ADDR qRowNf)
    {
        Skv_ = Skv;
        sGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sIn));
        maskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask));
        kbGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(keyBegin));
        lseGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lseOut));
        pHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pHiOut));
        pLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pLoOut));
        AscendC::GlobalTensor<int64_t> kvNfGm;
        AscendC::GlobalTensor<uint8_t> qNfGm;
        if (kvFirstNf != nullptr) {
            kvNfGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(kvFirstNf));
        }
        if (qRowNf != nullptr) {
            qNfGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(qRowNf));
        }

        const bool useCache = (SkvPad <= UB_CACHE_MAX_KEYS);
        const uint32_t cacheLen = useCache ? static_cast<uint32_t>(SkvPad) : SOFTMAX_TILE;
        pipe.InitBuffer(sBuf_, cacheLen * sizeof(float));
        pipe.InitBuffer(workBuf_, SOFTMAX_TILE * sizeof(float));
        pipe.InitBuffer(tmpBuf_, SOFTMAX_TILE * sizeof(float));
        pipe.InitBuffer(remBuf_, SOFTMAX_TILE * sizeof(float));
        pipe.InitBuffer(outBf16_, 2 * SOFTMAX_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(zeroBf16_, SOFTMAX_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(maskBuf_, 128);
        pipe.InitBuffer(scalarBuf_, 64);
        pipe.InitBuffer(kbBuf_, 32);
        pipe.InitBuffer(kvNfBuf_, KV_NF_STRIDE * sizeof(int64_t));
        pipe.InitBuffer(qNfBuf_, 32);

        evVS_ = pipe.FetchEventID(AscendC::HardEvent::V_S);
        evSV_ = pipe.FetchEventID(AscendC::HardEvent::S_V);
        evMTE2S_ = pipe.FetchEventID(AscendC::HardEvent::MTE2_S);
        evSMTE2_ = pipe.FetchEventID(AscendC::HardEvent::S_MTE2);
        evMTE2V_ = pipe.FetchEventID(AscendC::HardEvent::MTE2_V);
        evVMTE2_ = pipe.FetchEventID(AscendC::HardEvent::V_MTE2);
        evVMTE3_ = pipe.FetchEventID(AscendC::HardEvent::V_MTE3);
        evSMTE3_ = pipe.FetchEventID(AscendC::HardEvent::S_MTE3);
        evMTE3V_ = pipe.FetchEventID(AscendC::HardEvent::MTE3_V);
        evMTE3S_ = pipe.FetchEventID(AscendC::HardEvent::MTE3_S);
        evMTE3MTE2_ = pipe.FetchEventID(AscendC::HardEvent::MTE3_MTE2);

        auto zf = workBuf_.Get<float>();
        auto zbf = zeroBf16_.Get<bfloat16_t>();
        AscendC::Duplicate(zf, 0.0f, SOFTMAX_TILE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(zbf, zf, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);

        const int64_t gSize = Hq / Hkv;
        const int64_t totalRows = B * Hq * qChunk;
        int64_t lastGroup = -1;
        int64_t lastFirstNfSh = SkvPad;
        for (int64_t item = AscendC::GetBlockIdx(); item < totalRows; item += AscendC::GetBlockNum()) {
            const int64_t rLocal = item % qChunk;
            const int64_t bh = item / qChunk;
            const int64_t b = bh / Hq;
            const int64_t qh = bh - b * Hq;
            int64_t firstNfSh = SkvPad;
            if (kvFirstNf != nullptr) {
                const int64_t group = b * Hkv + qh / gSize;
                if (group != lastGroup) {
                    auto nfL = kvNfBuf_.Get<int64_t>();
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
                    AscendC::DataCopy(nfL, kvNfGm[group * KV_NF_STRIDE], KV_NF_STRIDE);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
                    lastFirstNfSh = nfL.GetValue(0);
                    lastGroup = group;
                }
                firstNfSh = lastFirstNfSh;
            }
            const int64_t row = qStart + rLocal;
            const int64_t rowOff = item * SkvPad;
            const int64_t kLimitTiles = (firstNfSh + SOFTMAX_TILE - 1) / SOFTMAX_TILE;

            if (row >= Sq) {
                ZeroTailTiles(rowOff, 0, kLimitTiles);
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

            const int64_t causalKeep = row + Skv - Sq;
            if (causal) {
                bool rowAffected = (causalKeep >= kb + firstNfSh);
                if (!rowAffected && qRowNf != nullptr) {
                    auto qNfL = qNfBuf_.Get<uint8_t>();
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
                    AscendC::DataCopyExtParams cp1{1, 1, 0, 0, 0};
                    AscendC::DataCopyPadExtParams<uint8_t> pp1{false, 0, 0, 0};
                    AscendC::DataCopyPad(qNfL, qNfGm[bh * SqPad + row], cp1, pp1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
                    rowAffected = (qNfL.GetValue(0) != 0);
                }
                if (rowAffected) {
                    ZeroTailTiles(rowOff, 0, kLimitTiles);
                    continue;
                }
            }

            const int64_t keyEnd = causal ? (causalKeep + 1) : Skv;
            const int64_t live = (keyEnd > kb) ? (keyEnd - kb) : 0;
            const int64_t liveTiles = (live + SOFTMAX_TILE - 1) / SOFTMAX_TILE;

            if (liveTiles == 0) {
                WriteLse(bh * Sq + row, LSE_INVALID_F);
                ZeroTailTiles(rowOff, 0, kLimitTiles);
                continue;
            }

            auto sAll = sBuf_.Get<float>();
            auto work = workBuf_.Get<float>();
            auto scalar = scalarBuf_.Get<float>();

            // Pass 1: scale, mask, rowMax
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
                AscendC::ReduceMax<float>(scalar, sTile, work, SOFTMAX_TILE, false);
                WaitVec();
                const float tm = scalar.GetValue(0);
                if (tm > NEG_INF_F) anyValid = true;
                if (tm > rowMax) rowMax = tm;
            }

            if (!anyValid) {
                WriteLse(bh * Sq + row, LSE_INVALID_F);
                ZeroTailTiles(rowOff, 0, kLimitTiles);
                continue;
            }

            // Pass 2: exp(s - rowMax) & sumExp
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
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                    AscendC::DataCopy(sGm_[rowOff + shStart], sTile, SOFTMAX_TILE);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3MTE2_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3MTE2_);
                }
            }

            // Compute lse = rowMax + log(sumExp)
            scalar.SetValue(0, sumExp);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV_);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV_);
            AscendC::Log(scalar, scalar, 8);
            WaitVec();
            const float lse = rowMax + scalar.GetValue(0);
            WriteLse(bh * Sq + row, lse);

            // Pass 3: P = exp * invDenom -> split (P_hi, P_lo) BF16
            const float invDenom = (sumExp > 0.0f) ? (1.0f / sumExp) : 0.0f;
            auto tmpF = tmpBuf_.Get<float>();
            auto rem = remBuf_.Get<float>();
            auto bf = outBf16_.Get<bfloat16_t>();
            auto pHiL = bf[0];
            auto pLoL = bf[SOFTMAX_TILE];

            for (int64_t t = 0; t < liveTiles; ++t) {
                const int64_t shStart = t * SOFTMAX_TILE;
                auto sTile = useCache ? sAll[shStart] : sAll;

                if (!useCache) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                    AscendC::DataCopy(sTile, sGm_[rowOff + shStart], SOFTMAX_TILE);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                }

                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3V_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3V_);

                AscendC::Muls(sTile, sTile, invDenom, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(pHiL, sTile, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(tmpF, pHiL, AscendC::RoundMode::CAST_NONE, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(rem, sTile, tmpF, SOFTMAX_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(pLoL, rem, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                AscendC::DataCopy(pHiGm_[rowOff + shStart], pHiL, SOFTMAX_TILE);
                AscendC::DataCopy(pLoGm_[rowOff + shStart], pLoL, SOFTMAX_TILE);
            }

            ZeroTailTiles(rowOff, liveTiles, kLimitTiles);
        }
    }

private:
    __aicore__ inline void WaitVec()
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(evVS_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVS_);
    }

    __aicore__ inline void WriteLse(int64_t idx, float val)
    {
        auto sc = scalarBuf_.Get<float>();
        sc.SetValue(0, val);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evSMTE3_);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evSMTE3_);
        AscendC::DataCopyExtParams p4{1, sizeof(float), 0, 0, 0};
        AscendC::DataCopyPad(lseGm_[idx], sc[0], p4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evMTE3S_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evMTE3S_);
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
        }
    }

    int64_t Skv_;
    AscendC::GlobalTensor<float> sGm_, lseGm_;
    AscendC::GlobalTensor<uint8_t> maskGm_;
    AscendC::GlobalTensor<int64_t> kbGm_;
    AscendC::GlobalTensor<bfloat16_t> pHiGm_, pLoGm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sBuf_, workBuf_, tmpBuf_, remBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBf16_, zeroBf16_, maskBuf_, scalarBuf_, kbBuf_, kvNfBuf_, qNfBuf_;
    AscendC::TEventID evVS_, evSV_, evMTE2S_, evSMTE2_, evMTE2V_, evVMTE2_, evVMTE3_, evSMTE3_, evMTE3V_, evMTE3S_, evMTE3MTE2_;
};

// ---------------------------------------------------------------------------
// Dense Forward Cube Kernel 3: O = (P_hi, P_lo) @ V_sh -> BF16 or FP32
// ---------------------------------------------------------------------------
template <bool OutFp32>
class KernelFwdPvCube {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe,
                               GM_ADDR pHi, GM_ADDR pLo, GM_ADDR vSh, GM_ADDR outBuf,
                               int64_t B, int64_t Hq, int64_t Hkv,
                               int64_t Sq, int64_t qStart, int64_t qChunk,
                               int64_t Skv, int64_t SkvPad, uint32_t D,
                               int32_t causal, int32_t hasMask, GM_ADDR kvFirstNf)
    {
        pHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pHi));
        pLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pLo));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vSh));
        if constexpr (OutFp32) {
            outF32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outBuf));
        } else {
            outBf16Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outBuf));
        }

        pipe.InitBuffer(inA1_, 2, BM * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inB1_, 2, BK * BN * sizeof(bfloat16_t));
        pipe.InitBuffer(inA2_, 2, BM * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inB2_, 2, BK * BN * sizeof(bfloat16_t));
        pipe.InitBuffer(outCO1_, 1, BM * BN * sizeof(float));

        const int64_t gSize = Hq / Hkv;
        const int64_t mTiles = qChunk / BM;
        const int64_t nTiles = D / BN;
        const int64_t totalItems = B * Hq * mTiles * nTiles;
        const bool skipCausal = (causal != 0) && (hasMask == 0);
        int64_t lastGroup = -1;
        int64_t lastFirstNfSh = SkvPad;

        for (int64_t item = AscendC::GetBlockIdx(); item < totalItems; item += AscendC::GetBlockNum()) {
            const int64_t nt = item % nTiles;
            const int64_t tmp1 = item / nTiles;
            const int64_t mt = tmp1 % mTiles;
            const int64_t bh = tmp1 / mTiles;
            const int64_t b = bh / Hq;
            const int64_t qh = bh - b * Hq;
            const int64_t kvh = qh / gSize;
            int64_t firstNfSh = SkvPad;
            if (kvFirstNf != nullptr) {
                const int64_t group = b * Hkv + kvh;
                if (group != lastGroup) {
                    lastFirstNfSh = ReadFirstNfShAIC(kvFirstNf, group, SkvPad);
                    lastGroup = group;
                }
                firstNfSh = lastFirstNfSh;
            }

            const int64_t mLocal = mt * BM;
            const int64_t mGlobal = qStart + mLocal;
            const int64_t n0 = nt * BN;
            if (mGlobal >= Sq) continue;

            if (skipCausal && (mGlobal + Skv - Sq) >= firstNfSh) {
                // Every row in this M-tile is >= firstNfSh and will be overwritten by Vector fallback.
                continue;
            }

            int64_t maxK = SkvPad;
            if (skipCausal) {
                const int64_t lastRow = (mGlobal + BM - 1 < Sq) ? (mGlobal + BM - 1) : (Sq - 1);
                const int64_t maxLive = lastRow + Skv - Sq + 1;
                if (maxLive <= 0) {
                    maxK = 0;
                } else {
                    const int64_t rounded = ((maxLive + BK - 1) / BK) * BK;
                    maxK = (rounded < SkvPad) ? rounded : SkvPad;
                }
            }
            const int64_t kLimit = (firstNfSh < maxK) ? firstNfSh : maxK;

            const uint32_t mBlocks = BM / FRAC;
            const uint32_t nBlocks = BN / FRAC;
            const uint32_t kBlocks = BK / FRAC;
            const int64_t aBase = bh * qChunk * SkvPad;
            const int64_t bBase = (b * Hkv + kvh) * SkvPad * D;
            const int64_t oBase = bh * Sq * D;

            auto c1 = outCO1_.AllocTensor<float>();
            if (kLimit <= 0) {
                // No live finite keys in this M-tile (e.g. masked-out prefix rows with firstNfSh == 0):
                // zero A1 and B1 in L1 so Mmad produces exact 0.0 without touching GM.
                auto b1 = inB1_.AllocTensor<bfloat16_t>();
                CopyNdToL1Nz(b1, vGm_, 0, BK, BN, D, 0);
                inB1_.EnQue(b1);

                auto a1 = inA1_.AllocTensor<bfloat16_t>();
                CopyNdToL1Nz(a1, pHiGm_, 0, BM, BK, SkvPad, 0);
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
                mp.cmatrixInitVal = true;
                AscendC::Mmad(c1, a2, b2, mp);
                inA2_.FreeTensor(a2);
                inB2_.FreeTensor(b2);
            } else {
                bool isFirst = true;

                for (int64_t k0 = 0; k0 < kLimit; k0 += BK) {
                    const uint32_t validRows = static_cast<uint32_t>(
                        (kLimit - k0 < BK) ? (kLimit - k0) : BK);
                    auto b1 = inB1_.AllocTensor<bfloat16_t>();
                    CopyNdToL1Nz(b1, vGm_, bBase + k0 * D + n0, BK, BN, D, validRows);
                    inB1_.EnQue(b1);

                    auto a1 = inA1_.AllocTensor<bfloat16_t>();
                    CopyNdToL1Nz(a1, pHiGm_, aBase + mLocal * SkvPad + k0, BM, BK, SkvPad);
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
                    CopyNdToL1Nz(a1Lo, pLoGm_, aBase + mLocal * SkvPad + k0, BM, BK, SkvPad);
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
            }

            outCO1_.EnQue(c1);
            c1 = outCO1_.DeQue<float>();
            const uint32_t mOut = static_cast<uint32_t>((Sq - mGlobal < BM) ? (Sq - mGlobal) : BM);
            AscendC::FixpipeParamsV220 fp;
            fp.nSize = BN;
            fp.mSize = static_cast<uint16_t>(mOut);
            fp.srcStride = BM;
            fp.dstStride = D;
            fp.ndNum = 1;
            fp.srcNdStride = 0;
            fp.dstNdStride = 0;
            fp.reluEn = false;
            fp.isChannelSplit = false;
            if constexpr (OutFp32) {
                fp.quantPre = QuantMode_t::NoQuant;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(
                    outF32Gm_[oBase + mGlobal * D + n0], c1, fp);
            } else {
                fp.quantPre = QuantMode_t::F322BF16;
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                    outBf16Gm_[oBase + mGlobal * D + n0], c1, fp);
            }
            outCO1_.FreeTensor(c1);
        }
    }

private:
    AscendC::GlobalTensor<bfloat16_t> pHiGm_, pLoGm_, vGm_, outBf16Gm_;
    AscendC::GlobalTensor<float> outF32Gm_;
    AscendC::TQue<AscendC::TPosition::A1, 2> inA1_;
    AscendC::TQue<AscendC::TPosition::B1, 2> inB1_;
    AscendC::TQue<AscendC::TPosition::A2, 2> inA2_;
    AscendC::TQue<AscendC::TPosition::B2, 2> inB2_;
    AscendC::TQue<AscendC::TPosition::CO1, 1> outCO1_;
};

// ---------------------------------------------------------------------------
// Paged Decode __mix__(1, 2) Cube-Vector Kernel (D=128, Sq=1, BF16)
// Bitwise identical to Dense Forward Cube!
// Per-group GM scratch layout (32768 bytes = 16384 bf16):
//   [0 .. 4096B)      : qTile  [16, 128] bf16 (2048 elems)
//   [4096 .. 20480B)  : kvTile [64, 128] bf16 (8192 elems)
//   [20480 .. 24576B) : sTile  [16, 64]  fp32 (1024 floats)
//   [24576 .. 26624B) : pHiTile[16, 64]  bf16 (1024 elems)
//   [26624 .. 28672B) : pLoTile[16, 64]  bf16 (1024 elems)
//   [28672 .. 28736B) : meta   [8]       int64 (meta[0] = tileCount or 0 if invalid)
// ---------------------------------------------------------------------------
constexpr uint32_t PD_SCRATCH_BYTES = 32768;
constexpr uint32_t PD_Q_OFF = 0;
constexpr uint32_t PD_KV_OFF = 4096;
constexpr uint32_t PD_S_OFF = 20480;
constexpr uint32_t PD_PHI_OFF = 24576;
constexpr uint32_t PD_PLO_OFF = 26624;
constexpr uint32_t PD_META_OFF = 28672;
constexpr uint32_t PD_GCHUNK = 4;  // up to 4 Q-heads per group (exact match for Qwen3-8B GQA=4)
constexpr uint32_t PD_D = 128;
constexpr uint32_t PD_TM = 16;

class PagedDecodeAIC {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe, GM_ADDR out, GM_ADDR scratch,
                               int64_t rows, int64_t hq, int64_t hkv, uint32_t groups)
    {
        const uint32_t group = AscendC::GetBlockIdx();
        __gm__ uint8_t* base = reinterpret_cast<__gm__ uint8_t*>(scratch) + static_cast<uint64_t>(group) * PD_SCRATCH_BYTES;
        qTileGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + PD_Q_OFF));
        kvTileGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + PD_KV_OFF));
        sTileGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + PD_S_OFF));
        pHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + PD_PHI_OFF));
        pLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + PD_PLO_OFF));
        metaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(base + PD_META_OFF));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        pipe.InitBuffer(inA1_, 2, PD_TM * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inB1_, 2, BK * PD_D * sizeof(bfloat16_t));
        pipe.InitBuffer(inA2_, 2, PD_TM * BK * sizeof(bfloat16_t));
        pipe.InitBuffer(inB2_, 2, BK * PD_D * sizeof(bfloat16_t));
        pipe.InitBuffer(outCO1_, 2, PD_TM * PD_D * sizeof(float));

        const int64_t gSize = hq / hkv;
        const int64_t gChunks = (gSize + PD_GCHUNK - 1) / PD_GCHUNK;
        const int64_t items = rows * hkv * gChunks;
        const auto evSMTE2 = pipe.AllocEventID<AscendC::HardEvent::S_MTE2>();

        for (int64_t item = group; item < items; item += groups) {
            const int64_t gc = item % gChunks;
            const int64_t tmp = item / gChunks;
            const int64_t kvh = tmp % hkv;
            const int64_t b = tmp / hkv;
            const int64_t gStart = gc * PD_GCHUNK;
            const uint32_t gCount = static_cast<uint32_t>(
                (gSize - gStart < PD_GCHUNK) ? (gSize - gStart) : PD_GCHUNK);
            const int64_t qh0 = kvh * gSize + gStart;

            // Wait for AIV to validate schedule and pack qTile + meta[0]=tileCount
            AscendC::CrossCoreWaitFlag<0x2>(0);
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(metaGm_);
            const int64_t tileCount = metaGm_.GetValue(0);
            // Acknowledge meta/tileCount read so AIV cannot overwrite metaGm_[0]
            // on the next item before AIC reads this item's value.
            // Sync PIPE_S load completion to PIPE_MTE2 (PIPE_S is not a valid
            // CrossCoreSetFlag pipe on dav-2201 AIC).
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(1);
            if (tileCount <= 0) {
                continue;
            }

            // Pass 1: for each 64-key tile, compute S[16, 64] = Q[16, 128] @ K[64, 128]^T
            for (int64_t t = 0; t < tileCount; ++t) {
                AscendC::CrossCoreWaitFlag<0x2>(0);

                auto c1 = outCO1_.AllocTensor<float>();
                for (uint32_t k0 = 0; k0 < PD_D; k0 += BK) {
                    auto a1 = inA1_.AllocTensor<bfloat16_t>();
                    auto b1 = inB1_.AllocTensor<bfloat16_t>();
                    CopyNdToL1Nz(a1, qTileGm_, k0, PD_TM, BK, PD_D);
                    CopyNdToL1Nz(b1, kvTileGm_, k0, SOFTMAX_TILE, BK, PD_D);
                    inA1_.EnQue(a1);
                    inB1_.EnQue(b1);

                    a1 = inA1_.DeQue<bfloat16_t>();
                    b1 = inB1_.DeQue<bfloat16_t>();
                    auto a2 = inA2_.AllocTensor<bfloat16_t>();
                    auto b2 = inB2_.AllocTensor<bfloat16_t>();
                    LoadL1ToL0A_NoTrans(a2, a1, 1, BK / FRAC);
                    LoadL1ToL0B_RhsTrans(b2, b1, BK / FRAC, SOFTMAX_TILE / FRAC);
                    inA2_.EnQue(a2);
                    inB2_.EnQue(b2);
                    inA1_.FreeTensor(a1);
                    inB1_.FreeTensor(b1);

                    a2 = inA2_.DeQue<bfloat16_t>();
                    b2 = inB2_.DeQue<bfloat16_t>();
                    AscendC::MmadParams mp;
                    mp.m = PD_TM;
                    mp.n = SOFTMAX_TILE;
                    mp.k = BK;
                    mp.unitFlag = 0;
                    mp.cmatrixSource = false;
                    mp.cmatrixInitVal = (k0 == 0);
                    AscendC::Mmad(c1, a2, b2, mp);
                    inA2_.FreeTensor(a2);
                    inB2_.FreeTensor(b2);
                }
                outCO1_.EnQue(c1);
                c1 = outCO1_.DeQue<float>();
                AscendC::FixpipeParamsV220 fp;
                fp.nSize = SOFTMAX_TILE;
                fp.mSize = static_cast<uint16_t>(gCount);
                fp.srcStride = PD_TM;
                fp.dstStride = SOFTMAX_TILE;
                fp.ndNum = 1;
                fp.srcNdStride = 0;
                fp.dstNdStride = 0;
                fp.quantPre = QuantMode_t::NoQuant;
                fp.reluEn = false;
                fp.isChannelSplit = false;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(sTileGm_, c1, fp);
                outCO1_.FreeTensor(c1);

                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(1);
            }

            // Pass 2: if tileCount * 64 > UB_CACHE_MAX_KEYS, AIV re-runs Pass 1 for sumExp
            if (tileCount * SOFTMAX_TILE > UB_CACHE_MAX_KEYS) {
                for (int64_t t = 0; t < tileCount; ++t) {
                    AscendC::CrossCoreWaitFlag<0x2>(0);
                    auto c1 = outCO1_.AllocTensor<float>();
                    for (uint32_t k0 = 0; k0 < PD_D; k0 += BK) {
                        auto a1 = inA1_.AllocTensor<bfloat16_t>();
                        auto b1 = inB1_.AllocTensor<bfloat16_t>();
                        CopyNdToL1Nz(a1, qTileGm_, k0, PD_TM, BK, PD_D);
                        CopyNdToL1Nz(b1, kvTileGm_, k0, SOFTMAX_TILE, BK, PD_D);
                        inA1_.EnQue(a1);
                        inB1_.EnQue(b1);
                        a1 = inA1_.DeQue<bfloat16_t>();
                        b1 = inB1_.DeQue<bfloat16_t>();
                        auto a2 = inA2_.AllocTensor<bfloat16_t>();
                        auto b2 = inB2_.AllocTensor<bfloat16_t>();
                        LoadL1ToL0A_NoTrans(a2, a1, 1, BK / FRAC);
                        LoadL1ToL0B_RhsTrans(b2, b1, BK / FRAC, SOFTMAX_TILE / FRAC);
                        inA2_.EnQue(a2);
                        inB2_.EnQue(b2);
                        inA1_.FreeTensor(a1);
                        inB1_.FreeTensor(b1);
                        a2 = inA2_.DeQue<bfloat16_t>();
                        b2 = inB2_.DeQue<bfloat16_t>();
                        AscendC::MmadParams mp;
                        mp.m = PD_TM;
                        mp.n = SOFTMAX_TILE;
                        mp.k = BK;
                        mp.unitFlag = 0;
                        mp.cmatrixSource = false;
                        mp.cmatrixInitVal = (k0 == 0);
                        AscendC::Mmad(c1, a2, b2, mp);
                        inA2_.FreeTensor(a2);
                        inB2_.FreeTensor(b2);
                    }
                    outCO1_.EnQue(c1);
                    c1 = outCO1_.DeQue<float>();
                    AscendC::FixpipeParamsV220 fp;
                    fp.nSize = SOFTMAX_TILE;
                    fp.mSize = static_cast<uint16_t>(gCount);
                    fp.srcStride = PD_TM;
                    fp.dstStride = SOFTMAX_TILE;
                    fp.ndNum = 1;
                    fp.srcNdStride = 0;
                    fp.dstNdStride = 0;
                    fp.quantPre = QuantMode_t::NoQuant;
                    fp.reluEn = false;
                    fp.isChannelSplit = false;
                    AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(sTileGm_, c1, fp);
                    outCO1_.FreeTensor(c1);
                    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(1);
                }
            }

            // Pass 3: O = sum_t (P_hi_t @ V_t + P_lo_t @ V_t) accumulated in L0C FP32!
            const bool uncached = (tileCount * SOFTMAX_TILE > UB_CACHE_MAX_KEYS);
            auto cOut = outCO1_.AllocTensor<float>();
            bool isFirst = true;
            for (int64_t t = 0; t < tileCount; ++t) {
                if (uncached) {
                    // Recompute S_t for uncached long context (>4096) without disturbing cOut!
                    // Note: cOut is NOT allocated/resident yet on t==0; for >4096 we store/accumulate via Fixpipe+reload?
                    // Even simpler: compute S_t BEFORE allocating cOut? No, L0C is 128KB and CO1 is depth-2 or 32KB!
                    // Wait: CO1 has depth 1 (PD_TM*PD_D*4B = 8KB). Re-init CO1 with depth 2 so cOut stays resident while cTmp computes S_t!
                    AscendC::CrossCoreWaitFlag<0x2>(0);
                    auto cTmp = outCO1_.AllocTensor<float>();
                    for (uint32_t k0 = 0; k0 < PD_D; k0 += BK) {
                        auto a1 = inA1_.AllocTensor<bfloat16_t>();
                        auto b1 = inB1_.AllocTensor<bfloat16_t>();
                        CopyNdToL1Nz(a1, qTileGm_, k0, PD_TM, BK, PD_D);
                        CopyNdToL1Nz(b1, kvTileGm_, k0, SOFTMAX_TILE, BK, PD_D);
                        inA1_.EnQue(a1);
                        inB1_.EnQue(b1);
                        a1 = inA1_.DeQue<bfloat16_t>();
                        b1 = inB1_.DeQue<bfloat16_t>();
                        auto a2 = inA2_.AllocTensor<bfloat16_t>();
                        auto b2 = inB2_.AllocTensor<bfloat16_t>();
                        LoadL1ToL0A_NoTrans(a2, a1, 1, BK / FRAC);
                        LoadL1ToL0B_RhsTrans(b2, b1, BK / FRAC, SOFTMAX_TILE / FRAC);
                        inA2_.EnQue(a2);
                        inB2_.EnQue(b2);
                        inA1_.FreeTensor(a1);
                        inB1_.FreeTensor(b1);
                        a2 = inA2_.DeQue<bfloat16_t>();
                        b2 = inB2_.DeQue<bfloat16_t>();
                        AscendC::MmadParams mp;
                        mp.m = PD_TM;
                        mp.n = SOFTMAX_TILE;
                        mp.k = BK;
                        mp.unitFlag = 0;
                        mp.cmatrixSource = false;
                        mp.cmatrixInitVal = (k0 == 0);
                        AscendC::Mmad(cTmp, a2, b2, mp);
                        inA2_.FreeTensor(a2);
                        inB2_.FreeTensor(b2);
                    }
                    outCO1_.EnQue(cTmp);
                    cTmp = outCO1_.DeQue<float>();
                    AscendC::FixpipeParamsV220 fp;
                    fp.nSize = SOFTMAX_TILE;
                    fp.mSize = static_cast<uint16_t>(gCount);
                    fp.srcStride = PD_TM;
                    fp.dstStride = SOFTMAX_TILE;
                    fp.ndNum = 1;
                    fp.srcNdStride = 0;
                    fp.dstNdStride = 0;
                    fp.quantPre = QuantMode_t::NoQuant;
                    fp.reluEn = false;
                    fp.isChannelSplit = false;
                    AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(sTileGm_, cTmp, fp);
                    outCO1_.FreeTensor(cTmp);
                    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(1);
                }
                AscendC::CrossCoreWaitFlag<0x2>(0);

                auto b1 = inB1_.AllocTensor<bfloat16_t>();
                CopyNdToL1Nz(b1, kvTileGm_, 0, BK, PD_D, PD_D);
                inB1_.EnQue(b1);

                auto a1Hi = inA1_.AllocTensor<bfloat16_t>();
                CopyNdToL1Nz(a1Hi, pHiGm_, 0, PD_TM, BK, BK);
                inA1_.EnQue(a1Hi);

                b1 = inB1_.DeQue<bfloat16_t>();
                auto b2 = inB2_.AllocTensor<bfloat16_t>();
                LoadL1ToL0B_RhsNoTrans(b2, b1, BK / FRAC, PD_D / FRAC);
                inB2_.EnQue(b2);
                inB1_.FreeTensor(b1);

                a1Hi = inA1_.DeQue<bfloat16_t>();
                auto a2Hi = inA2_.AllocTensor<bfloat16_t>();
                LoadL1ToL0A_NoTrans(a2Hi, a1Hi, 1, BK / FRAC);
                inA2_.EnQue(a2Hi);
                inA1_.FreeTensor(a1Hi);

                b2 = inB2_.DeQue<bfloat16_t>();
                a2Hi = inA2_.DeQue<bfloat16_t>();
                AscendC::MmadParams mp;
                mp.m = PD_TM;
                mp.n = PD_D;
                mp.k = BK;
                mp.unitFlag = 0;
                mp.cmatrixSource = false;
                mp.cmatrixInitVal = isFirst;
                AscendC::Mmad(cOut, a2Hi, b2, mp);
                isFirst = false;
                inA2_.FreeTensor(a2Hi);

                auto a1Lo = inA1_.AllocTensor<bfloat16_t>();
                CopyNdToL1Nz(a1Lo, pLoGm_, 0, PD_TM, BK, BK);
                inA1_.EnQue(a1Lo);
                a1Lo = inA1_.DeQue<bfloat16_t>();
                auto a2Lo = inA2_.AllocTensor<bfloat16_t>();
                LoadL1ToL0A_NoTrans(a2Lo, a1Lo, 1, BK / FRAC);
                inA2_.EnQue(a2Lo);
                inA1_.FreeTensor(a1Lo);
                a2Lo = inA2_.DeQue<bfloat16_t>();
                mp.cmatrixInitVal = false;
                AscendC::Mmad(cOut, a2Lo, b2, mp);
                inA2_.FreeTensor(a2Lo);
                inB2_.FreeTensor(b2);

                // Signal AIV that GM scratch (kvTile, pHi, pLo) is safe to overwrite
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(1);
            }

            outCO1_.EnQue(cOut);
            cOut = outCO1_.DeQue<float>();
            AscendC::FixpipeParamsV220 fp;
            fp.nSize = PD_D;
            fp.mSize = static_cast<uint16_t>(gCount);
            fp.srcStride = PD_TM;
            fp.dstStride = PD_D;
            fp.ndNum = 1;
            fp.srcNdStride = 0;
            fp.dstNdStride = 0;
            fp.quantPre = QuantMode_t::F322BF16;
            fp.reluEn = false;
            fp.isChannelSplit = false;
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                outGm_[(b * hq + qh0) * PD_D], cOut, fp);
            outCO1_.FreeTensor(cOut);
        }
        pipe.ReleaseEventID<AscendC::HardEvent::S_MTE2>(evSMTE2);
    }

private:
    AscendC::GlobalTensor<bfloat16_t> qTileGm_, kvTileGm_, pHiGm_, pLoGm_, outGm_;
    AscendC::GlobalTensor<float> sTileGm_;
    AscendC::GlobalTensor<int64_t> metaGm_;
    AscendC::TQue<AscendC::TPosition::A1, 2> inA1_;
    AscendC::TQue<AscendC::TPosition::B1, 2> inB1_;
    AscendC::TQue<AscendC::TPosition::A2, 2> inA2_;
    AscendC::TQue<AscendC::TPosition::B2, 2> inB2_;
    AscendC::TQue<AscendC::TPosition::CO1, 2> outCO1_;
};

class PagedDecodeAIV {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe,
                               GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR schedule,
                               GM_ADDR out, GM_ADDR scratch,
                               int64_t rows, int64_t hq, int64_t hkv,
                               int64_t width, int64_t blocks, int64_t pageSize,
                               int32_t bnsd, float scale,
                               int64_t kPageStride, int64_t vPageStride, uint32_t groups)
    {
        const uint32_t id = AscendC::GetBlockIdx();
        const uint32_t group = id / 2;
        const uint32_t sub = id & 1;

        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
        schedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(schedule));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        __gm__ uint8_t* base = reinterpret_cast<__gm__ uint8_t*>(scratch) + static_cast<uint64_t>(group) * PD_SCRATCH_BYTES;
        qTileGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + PD_Q_OFF));
        kvTileGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + PD_KV_OFF));
        sTileGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + PD_S_OFF));
        pHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + PD_PHI_OFF));
        pLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + PD_PLO_OFF));
        metaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(base + PD_META_OFF));

        width_ = width;
        blocks_ = blocks;
        pageSize_ = pageSize;
        tokenStride_ = bnsd ? PD_D : hkv * PD_D;
        headStride_ = bnsd ? pageSize * PD_D : PD_D;
        kPageStride_ = kPageStride;
        vPageStride_ = vPageStride;

        // UB allocation (~56 KB total, well below 192 KB)
        // Each sub-block handles up to 2 Q-heads (2 * 4096 * 4B = 32 KB score cache)
        pipe.InitBuffer(schedBuf_, 1026 * sizeof(int64_t));  // 8.2 KB
        pipe.InitBuffer(kvHalfBuf_, 32 * PD_D * sizeof(bfloat16_t));  // 8 KB
        pipe.InitBuffer(scoresCacheBuf_, 2 * UB_CACHE_MAX_KEYS * sizeof(float));  // 32 KB
        pipe.InitBuffer(workBuf_, SOFTMAX_TILE * sizeof(float));
        pipe.InitBuffer(tmpBuf_, SOFTMAX_TILE * sizeof(float));
        pipe.InitBuffer(remBuf_, SOFTMAX_TILE * sizeof(float));
        pipe.InitBuffer(pBfBuf_, 2 * SOFTMAX_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(zeroRowBuf_, PD_D * sizeof(bfloat16_t));
        pipe.InitBuffer(scalarBuf_, 64);
        pipe.InitBuffer(metaBuf_, 64);

        evVS_ = pipe.FetchEventID(AscendC::HardEvent::V_S);
        evSV_ = pipe.FetchEventID(AscendC::HardEvent::S_V);
        evMTE2S_ = pipe.FetchEventID(AscendC::HardEvent::MTE2_S);
        evSMTE2_ = pipe.FetchEventID(AscendC::HardEvent::S_MTE2);
        evMTE2V_ = pipe.FetchEventID(AscendC::HardEvent::MTE2_V);
        evVMTE2_ = pipe.FetchEventID(AscendC::HardEvent::V_MTE2);
        evVMTE3_ = pipe.FetchEventID(AscendC::HardEvent::V_MTE3);
        evSMTE3_ = pipe.FetchEventID(AscendC::HardEvent::S_MTE3);
        evMTE3V_ = pipe.FetchEventID(AscendC::HardEvent::MTE3_V);
        evMTE3S_ = pipe.FetchEventID(AscendC::HardEvent::MTE3_S);
        evMTE2MTE3_ = pipe.FetchEventID(AscendC::HardEvent::MTE2_MTE3);
        evMTE3MTE2_ = pipe.FetchEventID(AscendC::HardEvent::MTE3_MTE2);

        // Pre-fill zeroRowBuf_ (128 bf16 zeros)
        auto wf = workBuf_.Get<float>();
        auto zrow = zeroRowBuf_.Get<bfloat16_t>();
        AscendC::Duplicate(wf, 0.0f, SOFTMAX_TILE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(zrow[0], wf, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);
        AscendC::Cast(zrow[SOFTMAX_TILE], wf, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);

        const int64_t gSize = hq / hkv;
        const int64_t gChunks = (gSize + PD_GCHUNK - 1) / PD_GCHUNK;
        const int64_t items = rows * hkv * gChunks;

        for (int64_t item = group; item < items; item += groups) {
            const int64_t gc = item % gChunks;
            const int64_t tmp = item / gChunks;
            const int64_t kvh = tmp % hkv;
            const int64_t b = tmp / hkv;
            const int64_t gStart = gc * PD_GCHUNK;
            const uint32_t gCount = static_cast<uint32_t>(
                (gSize - gStart < PD_GCHUNK) ? (gSize - gStart) : PD_GCHUNK);
            const int64_t qh0 = kvh * gSize + gStart;

            // Split gCount Q-heads between sub 0 and sub 1
            const uint32_t sub0Count = (gCount + 1) / 2;
            const uint32_t myG0 = (sub == 0) ? 0 : sub0Count;
            const uint32_t myGCount = (sub == 0) ? sub0Count : (gCount - sub0Count);

            // 1. Read & validate schedule[b] via MTE2 (ACLGraph replay-safe!)
            int64_t seqLen = 0;
            bool active = false;
            const bool valid = LoadAndValidateSchedule(b, seqLen, active);
            const int64_t tileCount = valid ? ((seqLen + SOFTMAX_TILE - 1) / SOFTMAX_TILE) : 0;

            if (sub == 0) {
                auto mb = metaBuf_.Get<int64_t>();
                mb.SetValue(0, tileCount);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evSMTE3_);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evSMTE3_);
                AscendC::DataCopyExtParams cp8{1, 8, 0, 0, 0};
                AscendC::DataCopyPad(metaGm_[0], mb, cp8);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evMTE3S_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evMTE3S_);
            }

            if (!valid) {
                // Write 0.0 (inactive) or NaN (bad active page) for my Q-heads
                if (myGCount > 0) {
                    auto wfLocal = workBuf_.Get<float>();
                    auto outTmp = kvHalfBuf_.Get<bfloat16_t>();
                    AscendC::Duplicate(wfLocal, active ? INVALID_DECODE_F : 0.0f, SOFTMAX_TILE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(outTmp[0], wfLocal, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);
                    AscendC::Cast(outTmp[SOFTMAX_TILE], wfLocal, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                    for (uint32_t lg = 0; lg < myGCount; ++lg) {
                        AscendC::DataCopy(outGm_[(b * hq + qh0 + myG0 + lg) * PD_D], outTmp, PD_D);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3V_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3V_);
                }
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
                AscendC::CrossCoreWaitFlag<0x2>(1);
                continue;
            }

            // Pack qTile[0..15]: sub 0 packs rows [0..7], sub 1 packs rows [8..15]
            {
                auto qStage = kvHalfBuf_.Get<bfloat16_t>();
                const uint32_t rBeg = sub * 8;
                const uint32_t rEnd = rBeg + 8;
                for (uint32_t r = rBeg; r < rEnd; ++r) {
                    if (r < gCount) {
                        AscendC::DataCopy(qStage[0], qGm_[(b * hq + qh0 + r) * PD_D], PD_D);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(evMTE2MTE3_);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(evMTE2MTE3_);
                        AscendC::DataCopy(qTileGm_[r * PD_D], qStage[0], PD_D);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3MTE2_);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3MTE2_);
                    } else {
                        AscendC::DataCopy(qTileGm_[r * PD_D], zrow, PD_D);
                    }
                }
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
            AscendC::CrossCoreWaitFlag<0x2>(1);

            const bool useCache = (tileCount * SOFTMAX_TILE <= UB_CACHE_MAX_KEYS);
            auto sCache = scoresCacheBuf_.Get<float>();
            auto work = workBuf_.Get<float>();
            auto scalar = scalarBuf_.Get<float>();

            float rowMax[2] = {NEG_INF_F, NEG_INF_F};

            // Pass 1: gather K_tile (sub 0 -> [0..31], sub 1 -> [32..63]), let AIC compute S, update rowMax
            for (int64_t t = 0; t < tileCount; ++t) {
                const int64_t start = t * SOFTMAX_TILE;
                const uint32_t count = static_cast<uint32_t>(
                    (seqLen - start < SOFTMAX_TILE) ? (seqLen - start) : SOFTMAX_TILE);
                GatherKVHalf(kGm_, kPageStride_, kvh, start, count, sub);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
                AscendC::CrossCoreWaitFlag<0x2>(1);

                for (uint32_t lg = 0; lg < myGCount; ++lg) {
                    const uint32_t gIdx = myG0 + lg;
                    auto sTile = useCache ? sCache[lg * UB_CACHE_MAX_KEYS + start] : sCache[lg * SOFTMAX_TILE];
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                    AscendC::DataCopy(sTile, sTileGm_[gIdx * SOFTMAX_TILE], SOFTMAX_TILE);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                    AscendC::Muls(sTile, sTile, scale, SOFTMAX_TILE);
                    if (count < SOFTMAX_TILE) {
                        WaitVec();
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
                    if (tm > rowMax[lg]) rowMax[lg] = tm;
                }
            }

            // Pass 2: compute exp(s - rowMax) & sumExp
            float sumExp[2] = {0.0f, 0.0f};
            if (useCache) {
                for (int64_t t = 0; t < tileCount; ++t) {
                    const int64_t start = t * SOFTMAX_TILE;
                    const uint32_t count = static_cast<uint32_t>(
                        (seqLen - start < SOFTMAX_TILE) ? (seqLen - start) : SOFTMAX_TILE);
                    for (uint32_t lg = 0; lg < myGCount; ++lg) {
                        auto sTile = sCache[lg * UB_CACHE_MAX_KEYS + start];
                        AscendC::Adds(sTile, sTile, -rowMax[lg], SOFTMAX_TILE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Exp(sTile, sTile, SOFTMAX_TILE);
                        if (count < SOFTMAX_TILE) {
                            WaitVec();
                            for (uint32_t j = count; j < SOFTMAX_TILE; ++j) {
                                sTile.SetValue(j, 0.0f);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV_);
                            AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV_);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::ReduceSum<float, true>(scalar, sTile, work, SOFTMAX_TILE);
                        WaitVec();
                        sumExp[lg] += scalar.GetValue(0);
                    }
                }
            } else {
                // Uncached long-context (>4096): re-gather K, let AIC recompute S
                for (int64_t t = 0; t < tileCount; ++t) {
                    const int64_t start = t * SOFTMAX_TILE;
                    const uint32_t count = static_cast<uint32_t>(
                        (seqLen - start < SOFTMAX_TILE) ? (seqLen - start) : SOFTMAX_TILE);
                    GatherKVHalf(kGm_, kPageStride_, kvh, start, count, sub);
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
                    AscendC::CrossCoreWaitFlag<0x2>(1);
                    for (uint32_t lg = 0; lg < myGCount; ++lg) {
                        const uint32_t gIdx = myG0 + lg;
                        auto sTile = sCache[lg * SOFTMAX_TILE];
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                        AscendC::DataCopy(sTile, sTileGm_[gIdx * SOFTMAX_TILE], SOFTMAX_TILE);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                        AscendC::Muls(sTile, sTile, scale, SOFTMAX_TILE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(sTile, sTile, -rowMax[lg], SOFTMAX_TILE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Exp(sTile, sTile, SOFTMAX_TILE);
                        if (count < SOFTMAX_TILE) {
                            WaitVec();
                            for (uint32_t j = count; j < SOFTMAX_TILE; ++j) {
                                sTile.SetValue(j, 0.0f);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV_);
                            AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV_);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::ReduceSum<float, true>(scalar, sTile, work, SOFTMAX_TILE);
                        WaitVec();
                        sumExp[lg] += scalar.GetValue(0);
                    }
                }
            }

            float invDenom[2] = {
                (sumExp[0] > 0.0f) ? (1.0f / sumExp[0]) : 0.0f,
                (sumExp[1] > 0.0f) ? (1.0f / sumExp[1]) : 0.0f,
            };

            // Zero unused rows [gCount..15] of pHiGm_ / pLoGm_ once before Pass 3
            {
                const uint32_t rBeg = sub * 8;
                const uint32_t rEnd = rBeg + 8;
                for (uint32_t r = rBeg; r < rEnd; ++r) {
                    if (r >= gCount) {
                        AscendC::DataCopy(pHiGm_[r * SOFTMAX_TILE], zrow, SOFTMAX_TILE);
                        AscendC::DataCopy(pLoGm_[r * SOFTMAX_TILE], zrow, SOFTMAX_TILE);
                    }
                }
            }

            // Pass 3: compute (P_hi, P_lo) + gather V_tile, let AIC accumulate O in L0C FP32!
            auto tmpF = tmpBuf_.Get<float>();
            auto rem = remBuf_.Get<float>();
            auto pbf = pBfBuf_.Get<bfloat16_t>();
            auto pHiL = pbf[0];
            auto pLoL = pbf[SOFTMAX_TILE];

            for (int64_t t = 0; t < tileCount; ++t) {
                const int64_t start = t * SOFTMAX_TILE;
                const uint32_t count = static_cast<uint32_t>(
                    (seqLen - start < SOFTMAX_TILE) ? (seqLen - start) : SOFTMAX_TILE);

                if (!useCache) {
                    GatherKVHalf(kGm_, kPageStride_, kvh, start, count, sub);
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
                    AscendC::CrossCoreWaitFlag<0x2>(1);
                    for (uint32_t lg = 0; lg < myGCount; ++lg) {
                        const uint32_t gIdx = myG0 + lg;
                        auto sTile = sCache[lg * SOFTMAX_TILE];
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMTE2_);
                        AscendC::DataCopy(sTile, sTileGm_[gIdx * SOFTMAX_TILE], SOFTMAX_TILE);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2V_);
                        AscendC::Muls(sTile, sTile, scale, SOFTMAX_TILE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(sTile, sTile, -rowMax[lg], SOFTMAX_TILE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Exp(sTile, sTile, SOFTMAX_TILE);
                        if (count < SOFTMAX_TILE) {
                            WaitVec();
                            for (uint32_t j = count; j < SOFTMAX_TILE; ++j) {
                                sTile.SetValue(j, 0.0f);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV_);
                            AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV_);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
                for (uint32_t lg = 0; lg < myGCount; ++lg) {
                    const uint32_t gIdx = myG0 + lg;
                    auto sTile = useCache ? sCache[lg * UB_CACHE_MAX_KEYS + start] : sCache[lg * SOFTMAX_TILE];
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3V_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3V_);
                    AscendC::Muls(sTile, sTile, invDenom[lg], SOFTMAX_TILE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(pHiL, sTile, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(tmpF, pHiL, AscendC::RoundMode::CAST_NONE, SOFTMAX_TILE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Sub(rem, sTile, tmpF, SOFTMAX_TILE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(pLoL, rem, AscendC::RoundMode::CAST_RINT, SOFTMAX_TILE);

                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMTE3_);
                    AscendC::DataCopy(pHiGm_[gIdx * SOFTMAX_TILE], pHiL, SOFTMAX_TILE);
                    AscendC::DataCopy(pLoGm_[gIdx * SOFTMAX_TILE], pLoL, SOFTMAX_TILE);
                }

                GatherKVHalf(vGm_, vPageStride_, kvh, start, count, sub);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
                AscendC::CrossCoreWaitFlag<0x2>(1);
            }
        }
    }

private:
    __aicore__ inline void WaitVec()
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(evVS_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVS_);
    }

    __aicore__ inline bool LoadAndValidateSchedule(int64_t b, int64_t& seqLen, bool& active)
    {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMTE2_);
        auto meta = schedBuf_.Get<int64_t>();
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(width_ * sizeof(int64_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int64_t> pp{false, 0, 0, 0};
        AscendC::DataCopyPad(meta, schedGm_[b * width_], cp, pp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMTE2S_);
        seqLen = meta.GetValue(0);
        active = meta.GetValue(1) >= 0;
        if (active && seqLen > 0 && seqLen <= (width_ - 2) * pageSize_) {
            const int64_t pages = 1 + (seqLen - 1) / pageSize_;
            for (int64_t i = 0; i < pages; ++i) {
                const int64_t pid = meta.GetValue(2 + i);
                if (pid < 0 || pid >= blocks_) return false;
            }
            return true;
        }
        return false;
    }

    // Sub 0 gathers keys [0..31], Sub 1 gathers keys [32..63] into kvTileGm_[sub*32*128]
    __aicore__ inline void GatherKVHalf(AscendC::GlobalTensor<bfloat16_t>& src,
                                        int64_t pageStride, int64_t kvh,
                                        int64_t tileStart, uint32_t count, uint32_t sub)
    {
        const uint32_t halfBeg = sub * 32;
        const uint32_t halfValid = (count > halfBeg) ? ((count - halfBeg < 32) ? (count - halfBeg) : 32) : 0;
        auto buf = kvHalfBuf_.Get<bfloat16_t>();
        auto zrow = zeroRowBuf_.Get<bfloat16_t>();
        auto meta = schedBuf_.Get<int64_t>();

        if (halfValid > 0) {
            uint32_t done = 0;
            while (done < halfValid) {
                const int64_t pos = tileStart + halfBeg + done;
                const int64_t page = meta.GetValue(2 + pos / pageSize_);
                const int64_t local = pos % pageSize_;
                const int64_t offset = page * pageStride + kvh * headStride_ + local * tokenStride_;
                const int64_t left = pageSize_ - local;
                const uint32_t n = (left < halfValid - done) ? static_cast<uint32_t>(left) : (halfValid - done);
                const uint16_t rowBlocks = static_cast<uint16_t>(PD_D * sizeof(bfloat16_t) / 32);
                const uint16_t gap = static_cast<uint16_t>((tokenStride_ - PD_D) * sizeof(bfloat16_t) / 32);
                AscendC::DataCopyParams cp{static_cast<uint16_t>(n), rowBlocks, gap, 0};
                AscendC::DataCopy(buf[done * PD_D], src[offset], cp);
                done += n;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(evMTE2MTE3_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(evMTE2MTE3_);
            AscendC::DataCopy(kvTileGm_[halfBeg * PD_D], buf, halfValid * PD_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3MTE2_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3MTE2_);
        }
        for (uint32_t j = halfValid; j < 32; ++j) {
            AscendC::DataCopy(kvTileGm_[(halfBeg + j) * PD_D], zrow, PD_D);
        }
    }

    int64_t width_, blocks_, pageSize_, tokenStride_, headStride_, kPageStride_, vPageStride_;
    AscendC::GlobalTensor<bfloat16_t> qGm_, kGm_, vGm_, outGm_, qTileGm_, kvTileGm_, pHiGm_, pLoGm_;
    AscendC::GlobalTensor<float> sTileGm_;
    AscendC::GlobalTensor<int64_t> schedGm_, metaGm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> schedBuf_, kvHalfBuf_, scoresCacheBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf_, tmpBuf_, remBuf_, pBfBuf_, zeroRowBuf_, scalarBuf_, metaBuf_;
    AscendC::TEventID evVS_, evSV_, evMTE2S_, evSMTE2_, evMTE2V_, evVMTE2_, evVMTE3_, evSMTE3_, evMTE3V_, evMTE3S_, evMTE2MTE3_, evMTE3MTE2_;
};

class KernelFwdScanNonFinite {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe, GM_ADDR qPad, GM_ADDR kSh, GM_ADDR vSh,
                               int64_t B, int64_t Hq, int64_t Hkv,
                               int64_t SqPad, int64_t SkvPad, uint32_t D,
                               GM_ADDR kvFirstNf, GM_ADDR qRowNf)
    {
        const uint32_t bid = AscendC::GetBlockIdx();
        const uint32_t bnum = AscendC::GetBlockNum();
        const uint32_t chunkElems = NF_SCAN_ROWS * D;
        pipe.InitBuffer(inQ_, 2, chunkElems * sizeof(int16_t));
        pipe.InitBuffer(tmpBuf_, chunkElems * sizeof(int16_t));
        pipe.InitBuffer(accBuf_, chunkElems * sizeof(int16_t));
        pipe.InitBuffer(maskBuf_, chunkElems * sizeof(int16_t));
        pipe.InitBuffer(kvOutBuf_, KV_NF_STRIDE * sizeof(int64_t));
        pipe.InitBuffer(qFlagBuf_, BM * sizeof(uint8_t));

        auto acc = accBuf_.Get<int16_t>();
        auto mask = maskBuf_.Get<int16_t>();
        auto tmp = tmpBuf_.Get<int16_t>();
        AscendC::Duplicate(mask, static_cast<int16_t>(0x7F80), chunkElems);
        AscendC::PipeBarrier<PIPE_V>();

        const auto evVS = pipe.AllocEventID<AscendC::HardEvent::V_S>();
        const auto evSV = pipe.AllocEventID<AscendC::HardEvent::S_V>();
        const auto evSMTE3 = pipe.AllocEventID<AscendC::HardEvent::S_MTE3>();
        const auto evMTE3S = pipe.AllocEventID<AscendC::HardEvent::MTE3_S>();

        AscendC::GlobalTensor<int16_t> qGm, kGm, vGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(qPad));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(kSh));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(vSh));
        AscendC::GlobalTensor<int64_t> kvNfGm;
        kvNfGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(kvFirstNf));
        AscendC::GlobalTensor<uint8_t> qNfGm;
        qNfGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(qRowNf));

        const int64_t gSize = Hq / Hkv;
        const int64_t numGroups = B * Hkv;
        const int64_t kvGroupElems = SkvPad * static_cast<int64_t>(D);
        const int64_t qHeadElems = SqPad * static_cast<int64_t>(D);

        for (int64_t group = bid; group < numGroups; group += bnum) {
            const int64_t b = group / Hkv;
            const int64_t kvh = group - b * Hkv;
            const int64_t kvBase = group * kvGroupElems;

            // 1. Find smallest shifted key index firstNfSh in [0, SkvPad) with non-finite K_sh or V_sh.
            int64_t firstNfSh = SkvPad;
            for (int64_t rowStart = 0; rowStart < SkvPad; rowStart += NF_SCAN_ROWS) {
                auto inK = inQ_.AllocTensor<int16_t>();
                AscendC::DataCopy(inK, kGm[kvBase + rowStart * D], chunkElems);
                inQ_.EnQue(inK);
                inK = inQ_.DeQue<int16_t>();
                AscendC::And(tmp, inK, mask, chunkElems);
                AscendC::PipeBarrier<PIPE_V>();
                inQ_.FreeTensor(inK);

                auto inV = inQ_.AllocTensor<int16_t>();
                AscendC::DataCopy(inV, vGm[kvBase + rowStart * D], chunkElems);
                inQ_.EnQue(inV);
                inV = inQ_.DeQue<int16_t>();
                AscendC::And(acc, inV, mask, chunkElems);
                AscendC::PipeBarrier<PIPE_V>();
                inQ_.FreeTensor(inV);

                AscendC::Max(tmp, tmp, acc, chunkElems);
                AscendC::PipeBarrier<PIPE_V>();

                uint32_t half = chunkElems / 2;
                AscendC::Max(acc, tmp, tmp[half], half);
                AscendC::PipeBarrier<PIPE_V>();
                for (half >>= 1; half >= 64; half >>= 1) {
                    AscendC::Max(acc, acc, acc[half], half);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::SetFlag<AscendC::HardEvent::V_S>(evVS);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVS);
                bool chunkNf = false;
                for (uint32_t i = 0; i < 64; ++i) {
                    if (acc.GetValue(i) == static_cast<int16_t>(0x7F80)) {
                        chunkNf = true;
                        break;
                    }
                }
                if (chunkNf) {
                    for (uint32_t r = 0; r < NF_SCAN_ROWS; ++r) {
                        const uint32_t rOff = r * D;
                        bool rowNf = false;
                        for (uint32_t d = 0; d < D; ++d) {
                            if (tmp.GetValue(rOff + d) == static_cast<int16_t>(0x7F80)) {
                                rowNf = true;
                                break;
                            }
                        }
                        if (rowNf) {
                            firstNfSh = rowStart + r;
                            break;
                        }
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV);
                if (firstNfSh < SkvPad) {
                    break;
                }
            }

            auto kvOut = kvOutBuf_.Get<int64_t>();
            for (uint32_t i = 0; i < KV_NF_STRIDE; ++i) {
                kvOut.SetValue(i, firstNfSh);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evSMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evSMTE3);
            AscendC::DataCopy(kvNfGm[group * KV_NF_STRIDE], kvOut, KV_NF_STRIDE);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evMTE3S);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evMTE3S);

            // 2. Scan Q rows per (b, qh, row) so non-finite Q only falls back that row.
            auto qFlagL = qFlagBuf_.Get<uint8_t>();
            for (int64_t g = 0; g < gSize; ++g) {
                const int64_t qh = kvh * gSize + g;
                const int64_t bh = b * Hq + qh;
                const int64_t qBase = bh * qHeadElems;
                for (int64_t rBlock = 0; rBlock < SqPad; rBlock += BM) {
                    for (uint32_t i = 0; i < BM; ++i) {
                        qFlagL.SetValue(i, static_cast<uint8_t>(0));
                    }
                    for (uint32_t sub = 0; sub < BM / NF_SCAN_ROWS; ++sub) {
                        const int64_t rowStart = rBlock + static_cast<int64_t>(sub) * NF_SCAN_ROWS;
                        auto inQ = inQ_.AllocTensor<int16_t>();
                        AscendC::DataCopy(inQ, qGm[qBase + rowStart * D], chunkElems);
                        inQ_.EnQue(inQ);
                        inQ = inQ_.DeQue<int16_t>();
                        AscendC::And(tmp, inQ, mask, chunkElems);
                        AscendC::PipeBarrier<PIPE_V>();
                        inQ_.FreeTensor(inQ);

                        uint32_t half = chunkElems / 2;
                        AscendC::Max(acc, tmp, tmp[half], half);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (half >>= 1; half >= 64; half >>= 1) {
                            AscendC::Max(acc, acc, acc[half], half);
                            AscendC::PipeBarrier<PIPE_V>();
                        }

                        AscendC::SetFlag<AscendC::HardEvent::V_S>(evVS);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVS);
                        bool chunkNf = false;
                        for (uint32_t i = 0; i < 64; ++i) {
                            if (acc.GetValue(i) == static_cast<int16_t>(0x7F80)) {
                                chunkNf = true;
                                break;
                            }
                        }
                        if (chunkNf) {
                            for (uint32_t r = 0; r < NF_SCAN_ROWS; ++r) {
                                const uint32_t rOff = r * D;
                                uint8_t rowNf = 0;
                                for (uint32_t d = 0; d < D; ++d) {
                                    if (tmp.GetValue(rOff + d) == static_cast<int16_t>(0x7F80)) {
                                        rowNf = 1;
                                        break;
                                    }
                                }
                                qFlagL.SetValue(sub * NF_SCAN_ROWS + r, rowNf);
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evSMTE3);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evSMTE3);
                    AscendC::DataCopy(qNfGm[bh * SqPad + rBlock], qFlagL, BM);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evMTE3S);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evMTE3S);
                }
            }
        }

        pipe.ReleaseEventID<AscendC::HardEvent::V_S>(evVS);
        pipe.ReleaseEventID<AscendC::HardEvent::S_V>(evSV);
        pipe.ReleaseEventID<AscendC::HardEvent::S_MTE3>(evSMTE3);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(evMTE3S);
    }

private:
    AscendC::TQue<AscendC::TPosition::VECIN, 2> inQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf_, accBuf_, maskBuf_, kvOutBuf_, qFlagBuf_;
};

}  // namespace det_attn_fwd_cube

extern "C" __global__ __vector__ void det_attn_fwd_scan_nonfinite_bf16_kernel(
    GM_ADDR qPad, GM_ADDR kSh, GM_ADDR vSh,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t SqPad, int64_t SkvPad, uint32_t D,
    GM_ADDR kvFirstNf, GM_ADDR qRowNf)
{
    AscendC::TPipe pipe;
    det_attn_fwd_cube::KernelFwdScanNonFinite op;
    op.Run(pipe, qPad, kSh, vSh, B, Hq, Hkv, SqPad, SkvPad, D, kvFirstNf, qRowNf);
}

extern "C" __global__ __vector__ void det_attn_fwd_fallback_bf16_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR keyBegin, GM_ADDR out, GM_ADDR lse,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad, int64_t Skv, uint32_t headDim,
    float scale, int32_t causal, int32_t hasMask, int32_t outFp32,
    GM_ADDR kvFirstNf, GM_ADDR qRowNf)
{
    AscendC::TPipe pipe;
    KernelDeterministicAttention<bfloat16_t> op(&pipe);
    op.Init(q, k, v, mask, out, lse, B, Hq, Hkv, Sq, Skv, headDim, scale, causal, hasMask, outFp32);
    op.ProcessFiltered(keyBegin, kvFirstNf, qRowNf, SqPad, det_attn_fwd_cube::KV_NF_STRIDE);
}

extern "C" __global__ __vector__ void det_attn_fwd_shift_kv_bf16_kernel(
    GM_ADDR mask, GM_ADDR k, GM_ADDR v, GM_ADDR keyBegin, GM_ADDR kSh, GM_ADDR vSh,
    int64_t B, int64_t Hkv, int64_t Skv, int64_t SkvPad, uint32_t D)
{
    AscendC::TPipe pipe;
    det_attn_fwd_cube::KernelFwdShiftKV op;
    op.Run(pipe, mask, k, v, keyBegin, kSh, vSh, B, Hkv, Skv, SkvPad, D);
}

extern "C" __global__ __cube__ void det_attn_fwd_qk_cube_bf16_kernel(
    GM_ADDR qPad, GM_ADDR kSh, GM_ADDR sOut,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad,
    int64_t qStart, int64_t qChunk, int64_t Skv, int64_t SkvPad,
    uint32_t D, int32_t causal, int32_t hasMask, GM_ADDR kvFirstNf)
{
    AscendC::TPipe pipe;
    det_attn_fwd_cube::KernelFwdQkCube op;
    op.Run(pipe, qPad, kSh, sOut, B, Hq, Hkv, Sq, SqPad, qStart, qChunk, Skv, SkvPad, D,
           causal, hasMask, kvFirstNf);
}

extern "C" __global__ __vector__ void det_attn_fwd_softmax_vec_bf16_kernel(
    GM_ADDR sIn, GM_ADDR mask, GM_ADDR keyBegin, GM_ADDR lseOut, GM_ADDR pHiOut, GM_ADDR pLoOut,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t SqPad, int64_t qStart, int64_t qChunk,
    int64_t Skv, int64_t SkvPad, float scale, int32_t causal, int32_t hasMask,
    GM_ADDR kvFirstNf, GM_ADDR qRowNf)
{
    AscendC::TPipe pipe;
    det_attn_fwd_cube::KernelFwdSoftmaxVec op;
    op.Run(pipe, sIn, mask, keyBegin, lseOut, pHiOut, pLoOut,
           B, Hq, Hkv, Sq, SqPad, qStart, qChunk, Skv, SkvPad, scale, causal, hasMask,
           kvFirstNf, qRowNf);
}

extern "C" __global__ __cube__ void det_attn_fwd_pv_cube_bf16_kernel(
    GM_ADDR pHi, GM_ADDR pLo, GM_ADDR vSh, GM_ADDR outBuf,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t qStart, int64_t qChunk,
    int64_t Skv, int64_t SkvPad, uint32_t D, int32_t causal, int32_t hasMask, GM_ADDR kvFirstNf)
{
    AscendC::TPipe pipe;
    det_attn_fwd_cube::KernelFwdPvCube<false> op;
    op.Run(pipe, pHi, pLo, vSh, outBuf, B, Hq, Hkv, Sq, qStart, qChunk, Skv, SkvPad, D,
           causal, hasMask, kvFirstNf);
}

extern "C" __global__ __cube__ void det_attn_fwd_pv_cube_fp32_kernel(
    GM_ADDR pHi, GM_ADDR pLo, GM_ADDR vSh, GM_ADDR outBuf,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Sq, int64_t qStart, int64_t qChunk,
    int64_t Skv, int64_t SkvPad, uint32_t D, int32_t causal, int32_t hasMask, GM_ADDR kvFirstNf)
{
    AscendC::TPipe pipe;
    det_attn_fwd_cube::KernelFwdPvCube<true> op;
    op.Run(pipe, pHi, pLo, vSh, outBuf, B, Hq, Hkv, Sq, qStart, qChunk, Skv, SkvPad, D,
           causal, hasMask, kvFirstNf);
}

extern "C" __global__ __mix__(1, 2) void deterministic_paged_decode_cv_kernel_bf16(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR schedule, GM_ADDR out, GM_ADDR scratch,
    int64_t rows, int64_t hq, int64_t hkv, int64_t width, int64_t blocks,
    int64_t pageSize, int32_t bnsd, float scale,
    int64_t kPageStride, int64_t vPageStride, uint32_t groups)
{
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        det_attn_fwd_cube::PagedDecodeAIC aic;
        aic.Run(pipe, out, scratch, rows, hq, hkv, groups);
    }
    if ASCEND_IS_AIV {
        det_attn_fwd_cube::PagedDecodeAIV aiv;
        aiv.Run(pipe, q, k, v, schedule, out, scratch, rows, hq, hkv,
                width, blocks, pageSize, bnsd, scale, kPageStride, vPageStride, groups);
    }
}

namespace det_attn_fwd_cube {

inline bool UseCubeForwardBf16()
{
    const char* env = std::getenv("RL_KERNEL_ASCEND_DETATTN_FWD");
    if (env && std::strcmp(env, "vector") == 0) {
        return false;
    }
    return true;
}

inline std::vector<torch::Tensor> LaunchForwardCubeBf16(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& mask,
    bool causal,
    float scale,
    bool hasMask,
    bool outFp32)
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

    // ATen padding BEFORE flushing task queue via stream(true)
    torch::Tensor qPad = (Sq == SqPad) ? q : at::constant_pad_nd(q, {0, 0, 0, SqPad - Sq}, 0);
    torch::Tensor kSh, vSh, keyBegin;
    if (!hasMask) {
        kSh = (Skv == SkvPad) ? k : at::constant_pad_nd(k, {0, 0, 0, SkvPad - Skv}, 0);
        vSh = (Skv == SkvPad) ? v : at::constant_pad_nd(v, {0, 0, 0, SkvPad - Skv}, 0);
    }

    torch::Tensor out = at::empty({B, Hq, Sq, D}, q.options().dtype(outFp32 ? at::kFloat : at::kBFloat16));
    torch::Tensor lse = at::empty({B, Hq, Sq}, f32Opts);

    // Bound FP32 score workspace target (~64 MiB) by chunking along Sq in multiples of BM=64
    constexpr int64_t MAX_ELEMS = 16LL * 1024LL * 1024LL;
    int64_t maxRows = MAX_ELEMS / std::max<int64_t>(1, B * Hq * SkvPad);
    int64_t qChunkMax = std::max<int64_t>(BM, (maxRows / BM) * BM);
    qChunkMax = std::min<int64_t>(SqPad, qChunkMax);

    torch::Tensor sBuf = torch::empty({B, Hq, qChunkMax, SkvPad}, f32Opts);
    torch::Tensor pHi = torch::empty({B, Hq, qChunkMax, SkvPad}, bfOpts);
    torch::Tensor pLo = torch::empty({B, Hq, qChunkMax, SkvPad}, bfOpts);

    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    uint8_t* maskPtr = hasMask ? reinterpret_cast<uint8_t*>(mask.mutable_data_ptr()) : nullptr;

    if (hasMask) {
        keyBegin = torch::empty({B}, q.options().dtype(at::kLong));
        kSh = torch::empty({B, Hkv, SkvPad, D}, bfOpts);
        vSh = torch::empty({B, Hkv, SkvPad, D}, bfOpts);
        const uint32_t shiftBlocks = static_cast<uint32_t>(std::min<int64_t>(B * Hkv, 48));
        det_attn_fwd_shift_kv_bf16_kernel<<<shiftBlocks, nullptr, stream>>>(
            maskPtr,
            reinterpret_cast<uint8_t*>(k.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(v.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(keyBegin.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(kSh.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(vSh.mutable_data_ptr()),
            B, Hkv, Skv, SkvPad, D);
    }
    uint8_t* kbPtr = hasMask ? reinterpret_cast<uint8_t*>(keyBegin.mutable_data_ptr()) : nullptr;

    // For causal attention, run a zero-host-sync, ACLGraph-safe non-finite scan
    // over Q_pad and K_sh/V_sh:
    //  - kvFirstNf[b, hkv] stores the smallest shifted key index with non-finite
    //    K_sh/V_sh (or SkvPad if all live keys are finite), each in its own 64B
    //    cacheline for AIC DCCI isolation.
    //  - qRowNf[b, qh, row] flags non-finite Q per row.
    // Cube clamps shifted key loads to [0, firstNfSh) so causal prefix rows
    // (causalKeep < kb + firstNfSh with finite Q) remain bitwise on Cube while
    // only affected rows fall back to Vector.
    torch::Tensor kvFirstNf, qRowNf;
    uint8_t* kvNfPtr = nullptr;
    uint8_t* qNfPtr = nullptr;
    if (causal) {
        kvFirstNf = torch::empty({B * Hkv * static_cast<int64_t>(KV_NF_STRIDE)},
                                 q.options().dtype(at::kLong));
        qRowNf = torch::empty({B, Hq, SqPad}, q.options().dtype(at::kByte));
        kvNfPtr = reinterpret_cast<uint8_t*>(kvFirstNf.mutable_data_ptr());
        qNfPtr = reinterpret_cast<uint8_t*>(qRowNf.mutable_data_ptr());
        const uint32_t scanBlocks = static_cast<uint32_t>(std::min<int64_t>(B * Hkv, 48));
        det_attn_fwd_scan_nonfinite_bf16_kernel<<<scanBlocks, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(qPad.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(kSh.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(vSh.mutable_data_ptr()),
            B, Hq, Hkv, SqPad, SkvPad, D, kvNfPtr, qNfPtr);
    }

    for (int64_t qStart = 0; qStart < SqPad; qStart += qChunkMax) {
        const int64_t qChunk = std::min<int64_t>(qChunkMax, SqPad - qStart);

        const int64_t qkItems = B * Hq * (qChunk / BM) * ((SkvPad + BN - 1) / BN);
        const uint32_t qkBlocks = static_cast<uint32_t>(std::min<int64_t>(qkItems, CUBE_BLOCKS));
        det_attn_fwd_qk_cube_bf16_kernel<<<qkBlocks, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(qPad.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(kSh.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(sBuf.mutable_data_ptr()),
            B, Hq, Hkv, Sq, SqPad, qStart, qChunk, Skv, SkvPad, D,
            causal ? 1 : 0, hasMask ? 1 : 0, kvNfPtr);

        const uint32_t smBlocks = static_cast<uint32_t>(std::min<int64_t>(B * Hq * qChunk, 48));
        det_attn_fwd_softmax_vec_bf16_kernel<<<smBlocks, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(sBuf.mutable_data_ptr()),
            maskPtr, kbPtr,
            reinterpret_cast<uint8_t*>(lse.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(pHi.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(pLo.mutable_data_ptr()),
            B, Hq, Hkv, Sq, SqPad, qStart, qChunk, Skv, SkvPad, scale,
            causal ? 1 : 0, hasMask ? 1 : 0, kvNfPtr, qNfPtr);

        const int64_t pvItems = B * Hq * (qChunk / BM) * (D / BN);
        const uint32_t pvBlocks = static_cast<uint32_t>(std::min<int64_t>(pvItems, CUBE_BLOCKS));
        if (outFp32) {
            det_attn_fwd_pv_cube_fp32_kernel<<<pvBlocks, nullptr, stream>>>(
                reinterpret_cast<uint8_t*>(pHi.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(pLo.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(vSh.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
                B, Hq, Hkv, Sq, qStart, qChunk, Skv, SkvPad, D,
                causal ? 1 : 0, hasMask ? 1 : 0, kvNfPtr);
        } else {
            det_attn_fwd_pv_cube_bf16_kernel<<<pvBlocks, nullptr, stream>>>(
                reinterpret_cast<uint8_t*>(pHi.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(pLo.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(vSh.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
                B, Hq, Hkv, Sq, qStart, qChunk, Skv, SkvPad, D,
                causal ? 1 : 0, hasMask ? 1 : 0, kvNfPtr);
        }
    }

    if (causal) {
        const uint32_t vecBlocks = static_cast<uint32_t>(std::min<int64_t>(B * Hq * Sq, 512));
        det_attn_fwd_fallback_bf16_kernel<<<vecBlocks, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(q.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(k.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(v.mutable_data_ptr()),
            maskPtr, kbPtr,
            reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(lse.mutable_data_ptr()),
            B, Hq, Hkv, Sq, SqPad, Skv, D, scale, 1, hasMask ? 1 : 0, outFp32 ? 1 : 0,
            kvNfPtr, qNfPtr);
    }

    return {out, lse};
}

inline torch::Tensor LaunchPagedDecodeCubeBf16(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& schedule,
    int64_t rows, int64_t hq, int64_t hkv,
    int64_t width, int64_t blocks, int64_t pageSize,
    bool bnsd, float scale,
    int64_t kPageStride, int64_t vPageStride)
{
    torch::Tensor out = at::empty_like(q);
    if (rows == 0) return out;
    const int64_t gSize = hq / hkv;
    const int64_t gChunks = (gSize + PD_GCHUNK - 1) / PD_GCHUNK;
    const uint32_t groups = static_cast<uint32_t>(std::min<int64_t>(rows * hkv * gChunks, CUBE_BLOCKS));
    torch::Tensor scratch = at::empty({static_cast<int64_t>(groups), static_cast<int64_t>(PD_SCRATCH_BYTES)},
                                      q.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    deterministic_paged_decode_cv_kernel_bf16<<<groups, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(k.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(v.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(schedule.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(scratch.mutable_data_ptr()),
        rows, hq, hkv, width, blocks, pageSize, bnsd ? 1 : 0, scale,
        kPageStride, vPageStride, groups);
    return out;
}

}  // namespace det_attn_fwd_cube
