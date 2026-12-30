// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
#pragma once

// Included by det_gemm_ascend.asc only on dav-2201 and dav-3510.
namespace det_cv {
constexpr uint32_t TM = 16;
constexpr uint32_t TN = 128;
constexpr uint32_t TK = TREE_LEAF;
constexpr uint32_t HALF_N = TN / 2;
constexpr uint32_t LANES = TM * HALF_N;
constexpr uint32_t SLOT = TM * TN;
constexpr uint32_t SLOTS = 2;
// The 950DT used by this experiment has 32 AIC / 64 AIV cores.
#ifdef RLK_DETGEMM_950DT
constexpr uint32_t GROUPS = 32;
#else
constexpr uint32_t GROUPS = 24;
#endif
static_assert(TK == 32 && TM == 16 && TN == 128, "L0 layouts assume 16x128x32");

// One Cube and both of its Vectors walk the same cyclic output-tile list.
// Ready flags 0,1 are posted by FIX. Free flags 2,3 are posted by BOTH
// MTE2 readers after the GM->UB transfer. Sequence numbers span tile
// boundaries, including one-leaf tiles. There is no device-wide barrier.
template <uint32_t TN>
class Producer {
    static constexpr uint32_t SLOT = TM * TN;

public:
    __aicore__ inline void Run(AscendC::TPipe& pipe, GM_ADDR lhs, GM_ADDR rhs,
                               GM_ADDR scratch, int64_t m, int64_t nPitch,
                               int64_t kPitch, bool nk, uint32_t groups)
    {
        const uint32_t group = AscendC::GetBlockIdx();
        a_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(lhs));
        b_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rhs));
        ring_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch) + group * SLOTS * SLOT);
        // NK forms consecutive strips of K in NZ. Keep the MMAD leaf width fixed.
        const uint32_t stripe = nk && m < TM && TN <= 192 && kPitch % (16 * TK) == 0
                              && GROUPS == 32 ? 16 * TK
                              : nk && kPitch % (8 * TK) == 0 && GROUPS == 32 ? 8 * TK
                              : nk && kPitch % (4 * TK) == 0 && GROUPS == 32 ? 4 * TK
                              : nk && kPitch % (2 * TK) == 0 && GROUPS == 32 ? 2 * TK : TK;
        pipe.InitBuffer(a1_, 2, TM * stripe * sizeof(bfloat16_t));
        pipe.InitBuffer(b1_, 2, TN * stripe * sizeof(bfloat16_t));
        pipe.InitBuffer(a2_, 2, TM * TK * sizeof(bfloat16_t));
        pipe.InitBuffer(b2_, 2, TN * TK * sizeof(bfloat16_t));
        pipe.InitBuffer(c1_, 2, SLOT * sizeof(float));

        const int64_t cols = nPitch / TN;
        const int64_t tiles = ((m + TM - 1) / TM) * cols;
        uint64_t seq = 0;
        for (int64_t tile = group; tile < tiles; tile += groups) {
            const int64_t row = tile / cols * TM;
            const int64_t col = tile % cols * TN;
            const uint32_t rows = m - row < TM ? m - row : TM;
            for (int64_t k = 0; k < kPitch; k += stripe) {
                auto a = a1_.AllocTensor<bfloat16_t>();
                auto b = b1_.AllocTensor<bfloat16_t>();
                // Only real M rows are fetched. No inactive output row is consumed.
                LoadNZ(a, a_[row * kPitch + k], rows, stripe, kPitch, TM);
                a1_.EnQue(a);
                if (nk) {
                    LoadNZ(b, b_[col * kPitch + k], TN, stripe, kPitch, TN);
                } else {
                    LoadNZ(b, b_[k * nPitch + col], TK, TN, nPitch, TK);
                }
                b1_.EnQue(b);
                if (k == 0) { continue; }
                ConsumeStripe(nk, stripe, rows, seq);
            }
            if (kPitch > 0) {
                ConsumeStripe(nk, stripe, rows, seq);
            }
        }
        // Every issued slot has exactly one paired acknowledgement.
        const uint64_t first = seq > SLOTS ? seq - SLOTS : 0;
        for (uint64_t i = first; i < seq; ++i) {
            AscendC::CrossCoreWaitFlag<0x2>(SLOTS + (i & 1));
        }
    }

private:
    __aicore__ inline void LoadNZ(AscendC::LocalTensor<bfloat16_t> dst,
                                  AscendC::GlobalTensor<bfloat16_t> src,
                                  uint32_t rows, uint32_t width, int64_t pitch,
                                  uint32_t nzRows)
    {
        AscendC::Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = rows;
        p.dValue = width;
        p.dstNzC0Stride = nzRows;
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 1;
        if (pitch <= 65535) {
            p.srcDValue = pitch;
            AscendC::DataCopy(dst, src, p);
        } else {
            // A2 srcDValue is 16-bit. LM-head gradients can stride by 151936.
            p.nValue = 1;
            p.srcDValue = width;
            for (uint32_t i = 0; i < rows; ++i) {
                AscendC::DataCopy(dst[i * 16], src[i * pitch], p);
            }
        }
    }

    __aicore__ inline void ConsumeStripe(bool nk, uint32_t stripe, uint32_t rows, uint64_t& seq)
    {
        auto a1 = a1_.DeQue<bfloat16_t>();
        auto b1 = b1_.DeQue<bfloat16_t>();
        for (uint32_t offset = 0; offset < stripe; offset += TK) {
            PrepareL0(nk, a1[offset * TM], b1[offset * TN]);
            Multiply();
            Publish(seq++, rows);
        }
        a1_.FreeTensor(a1);
        b1_.FreeTensor(b1);
    }

    __aicore__ inline void PrepareL0(bool nk,
                                     AscendC::LocalTensor<bfloat16_t> a1,
                                     AscendC::LocalTensor<bfloat16_t> b1)
    {
        auto a2 = a2_.AllocTensor<bfloat16_t>();
        AscendC::LoadData2DParams p{};
        p.srcStride = 1;
        p.repeatTimes = TK / 16;
        // A has just one M fractal, so its NZ order is already ZZ.
        AscendC::LoadData(a2, a1, p);
        a2_.EnQue(a2);

        auto b2 = b2_.AllocTensor<bfloat16_t>();
        // L0B ZN is [k1,n1,n0,k0]. Physical [N,K] is already in
        // this order after ND->NZ. For [K,N], transpose every fractal
        // and read every second fractal to group a complete k1 stripe.
        if (nk) {
            p.repeatTimes = TN * TK / 256;
            AscendC::LoadData(b2, b1, p);
        } else {
            p.repeatTimes = TN / 16;
            p.srcStride = TK / 16;
            p.ifTranspose = true;
            for (uint32_t i = 0; i < TK / 16; ++i) {
                AscendC::LoadData(b2[i * 16 * TN], b1[i * 256], p);
            }
        }
        b2_.EnQue(b2);
    }

    __aicore__ inline void Multiply()
    {
        auto a = a2_.DeQue<bfloat16_t>();
        auto b = b2_.DeQue<bfloat16_t>();
        auto c = c1_.AllocTensor<float>();
        AscendC::MmadParams p{};
        // Keep the same instruction shape even for single-token decode.
        p.m = TM;
        p.n = TN;
        p.k = TK;
        p.cmatrixInitVal = true;
        AscendC::Mmad(c, a, b, p);
        c1_.EnQue(c);
        a2_.FreeTensor(a);
        b2_.FreeTensor(b);
    }

    __aicore__ inline void Publish(uint64_t seq, uint32_t rows)
    {
        auto c = c1_.DeQue<float>();
        const uint16_t slot = seq & 1;
        AscendC::FixpipeParamsV220 p{};
        p.mSize = rows;
        p.nSize = TN;
        p.srcStride = TM;
        p.dstStride = TN;
        p.ndNum = 1;
        p.srcNdStride = SLOT / 256;
        p.dstNdStride = SLOT;
        if (seq >= SLOTS) {
            AscendC::CrossCoreWaitFlag<0x2>(SLOTS + slot);
        }
        AscendC::Fixpipe(ring_[slot * SLOT], c, p);
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(slot);
        c1_.FreeTensor(c);
    }

    AscendC::GlobalTensor<bfloat16_t> a_, b_;
    AscendC::GlobalTensor<float> ring_;
    AscendC::TQue<AscendC::TPosition::A1, 2> a1_;
    AscendC::TQue<AscendC::TPosition::B1, 2> b1_;
    AscendC::TQue<AscendC::TPosition::A2, 1> a2_;
    AscendC::TQue<AscendC::TPosition::B2, 1> b2_;
    AscendC::TQue<AscendC::TPosition::CO1, 1> c1_;
};

template <uint32_t TN>
class Consumer {
    static constexpr uint32_t SLOT = TM * TN;
    static constexpr uint32_t HALF_N = TN / 2;
    static constexpr uint32_t LANES = TM * HALF_N;

public:
    __aicore__ inline void Run(AscendC::TPipe& pipe, GM_ADDR out, GM_ADDR scratch,
                               int64_t m, int64_t n, int64_t nPitch, int64_t kPitch,
                               bool transpose, bool fp32, uint32_t groups)
    {
        const uint32_t id = AscendC::GetBlockIdx();
        const uint32_t group = id / 2;
        const uint32_t halfCol = (id % 2) * HALF_N;
        ring_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch) + group * SLOTS * SLOT);
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(out));
        pipe.InitBuffer(in_, 2, LANES * sizeof(float));
        pipe.InitBuffer(result_, 1, LANES * sizeof(float));
        pipe.InitBuffer(bf_, LANES * sizeof(bfloat16_t));
        // One extra slot for the current right leaf at maximum depth.
        // The wide path is limited to 8192 leaves, including padding.
        // A 384-column tile is used only for at most 128 leaves.
        constexpr uint32_t depth = TN == 384 ? 7 : (TN > 128 ? 13 : TREE_DEPTH);
        pipe.InitBuffer(stack_, (depth + 1) * LANES * sizeof(float));
        if (transpose) {
            pipe.InitBuffer(offsets_, LANES * sizeof(uint32_t));
            auto offsets = offsets_.Get<uint32_t>();
            for (uint32_t i = 0; i < LANES; ++i) {
                offsets.SetValue(i, ((i % TM) * HALF_N + i / TM) * sizeof(bfloat16_t));
            }
            const auto ev = pipe.FetchEventID(AscendC::HardEvent::S_V);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(ev);
        }

        const int64_t cols = nPitch / TN;
        const int64_t tiles = ((m + TM - 1) / TM) * cols;
        const uint32_t leaves = kPitch / TK;
        uint64_t seq = 0;
        for (int64_t tile = group; tile < tiles; tile += groups) {
            const int64_t row = tile / cols * TM;
            const int64_t col = tile % cols * TN + halfCol;
            const uint32_t rows = m - row < TM ? m - row : TM;
            const uint32_t count = rows * HALF_N;
            uint32_t sp = 0;
            for (uint32_t leaf = 0; leaf < leaves; ++leaf, ++seq) {
                // Even an entirely padded column half participates in the handshake.
                const uint16_t slot = seq & 1;
                auto local = in_.AllocTensor<float>();
                AscendC::DataCopyParams cp{static_cast<uint16_t>(rows),
                    HALF_N * sizeof(float) / 32, (TN - HALF_N) * sizeof(float) / 32, 0};
                AscendC::CrossCoreWaitFlag<0x2>(slot);
                AscendC::DataCopy(local, ring_[slot * SLOT + halfCol], cp);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(SLOTS + slot);
                in_.EnQue(local);

                auto input = in_.DeQue<float>();
                auto stack = stack_.Get<float>();
                Round(stack[sp * LANES], input, count);
                in_.FreeTensor(input);
                const uint32_t merges = MidTreeMergeCount(leaf, leaves);
                for (uint32_t j = 0; j < merges; ++j) {
                    auto left = stack[(sp - 1) * LANES];
                    AscendC::Add(left, stack[sp * LANES], left, count);
                    AscendC::PipeBarrier<PIPE_V>();
                    Round(left, left, count);
                    --sp;
                }
                ++sp;
            }
            if (col < n) {
                const uint32_t width = n - col < HALF_N ? n - col : HALF_N;
                Store(row, col, rows, width, m, n, transpose, fp32);
            }
        }
    }

private:
    // Store the exact FP32 expansion of each rounded BF16 node. The last
    // call also leaves the BF16 root in bf_, ready for either output layout.
    __aicore__ inline void Round(const AscendC::LocalTensor<float>& dst,
                                 const AscendC::LocalTensor<float>& src, uint32_t count)
    {
        auto tmp = bf_.Get<bfloat16_t>();
        AscendC::Cast(tmp, src, AscendC::RoundMode::CAST_RINT, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dst, tmp, AscendC::RoundMode::CAST_NONE, count);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Store(int64_t row, int64_t col, uint32_t rows,
                                 uint32_t width, int64_t m, int64_t n,
                                 bool transpose, bool fp32)
    {
        auto buf = result_.AllocTensor<uint8_t>();
        if (transpose) {
            // dW writes [N,M] directly. Each 16-element BF16 source row
            // occupies one DMA block. MTE3 discards the invalid tail bytes.
            AscendC::Gather(buf.ReinterpretCast<uint16_t>(), bf_.Get<uint16_t>(),
                            offsets_.Get<uint32_t>(), 0, LANES);
        } else if (fp32) {
            AscendC::Cast(buf.ReinterpretCast<float>(), bf_.Get<bfloat16_t>(),
                          AscendC::RoundMode::CAST_NONE, rows * HALF_N);
        } else {
            AscendC::Cast(buf.ReinterpretCast<bfloat16_t>(), stack_.Get<float>(),
                          AscendC::RoundMode::CAST_RINT, rows * HALF_N);
        }
        AscendC::PipeBarrier<PIPE_V>();
        result_.EnQue(buf);
        auto data = result_.DeQue<uint8_t>();
        const uint32_t bytes = fp32 ? 4 : 2;
        const uint32_t blocks = transpose ? width : rows;
        const uint32_t length = (transpose ? rows : width) * bytes;
        const uint32_t srcPitch = (transpose ? TM : HALF_N) * bytes;
        const int64_t dstPitch = (transpose ? m : n) * bytes;
        const int64_t start = (transpose ? col * m + row : row * n + col) * bytes;
        const uint32_t gap = srcPitch / 32 - (length + 31) / 32;
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(blocks), length, gap,
                                      static_cast<uint32_t>(dstPitch - length), 0};
        AscendC::DataCopyPad(out_[start], data, cp);
        result_.FreeTensor(data);
    }

    AscendC::GlobalTensor<float> ring_;
    AscendC::GlobalTensor<uint8_t> out_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> in_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> result_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bf_, stack_, offsets_;
};
}  // namespace det_cv

extern "C" __global__ __mix__(1, 2) void det_gemm_ascend_cv_bf16(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR out, GM_ADDR scratch, int64_t m, int64_t n,
    int64_t nPitch, int64_t kPitch, int32_t nk, int32_t transpose, int32_t fp32,
    uint32_t groups)
{
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        if (m < 16 && nPitch == 24576 && kPitch <= 4096 && det_cv::GROUPS == 32) {
            det_cv::Producer<384> producer;
            producer.Run(pipe, lhs, rhs, scratch, m, nPitch, kPitch, nk != 0, groups);
        } else if (nPitch % 256 == 0 && (nPitch >= 8192 || m >= 32) && kPitch <= 262144
            && det_cv::GROUPS == 32) {
            det_cv::Producer<256> producer;
            producer.Run(pipe, lhs, rhs, scratch, m, nPitch, kPitch, nk != 0, groups);
        } else if (nPitch == 6144 && kPitch <= 262144 && det_cv::GROUPS == 32) {
            det_cv::Producer<192> producer;
            producer.Run(pipe, lhs, rhs, scratch, m, nPitch, kPitch, nk != 0, groups);
        } else {
            det_cv::Producer<128> producer;
            producer.Run(pipe, lhs, rhs, scratch, m, nPitch, kPitch, nk != 0, groups);
        }

    }
    if ASCEND_IS_AIV {
        if (m < 16 && nPitch == 24576 && kPitch <= 4096 && det_cv::GROUPS == 32) {
            det_cv::Consumer<384> consumer;
            consumer.Run(pipe, out, scratch, m, n, nPitch, kPitch, transpose != 0, fp32 != 0, groups);
        } else if (nPitch % 256 == 0 && (nPitch >= 8192 || m >= 32) && kPitch <= 262144
            && det_cv::GROUPS == 32) {
            det_cv::Consumer<256> consumer;
            consumer.Run(pipe, out, scratch, m, n, nPitch, kPitch, transpose != 0, fp32 != 0, groups);
        } else if (nPitch == 6144 && kPitch <= 262144 && det_cv::GROUPS == 32) {
            det_cv::Consumer<192> consumer;
            consumer.Run(pipe, out, scratch, m, n, nPitch, kPitch, transpose != 0, fp32 != 0, groups);
        } else {
            det_cv::Consumer<128> consumer;
            consumer.Run(pipe, out, scratch, m, n, nPitch, kPitch, transpose != 0, fp32 != 0, groups);
        }
    }
}
