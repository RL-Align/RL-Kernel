// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
#pragma once

// Included by det_gemm_ascend.asc only on dav-2201 and dav-3510.
#ifdef RLK_DETGEMM_950DT
namespace det_cv {
constexpr uint32_t TM = 16;
constexpr uint32_t TN = 128;
constexpr uint32_t TK = TREE_LEAF;
constexpr uint32_t HALF_N = TN / 2;
constexpr uint32_t LANES = TM * HALF_N;
constexpr uint32_t SLOT = TM * TN;
// Keep more leaves in flight on the 950DT. Host scratch allocation
// and both device roles must select the same ring size.
constexpr uint32_t SLOTS = 4;
static_assert((SLOTS & (SLOTS - 1)) == 0, "ring size must be a power of two");
// The 950DT used by this experiment has 32 AIC / 64 AIV cores.
constexpr uint32_t GROUPS = 32;
static_assert(TK == 32 && TM == 16 && TN == 128, "L0 layouts assume 16x128x32");

// One Cube and both of its Vectors walk the same cyclic output-tile list.
// FIX posts the lower SLOTS flags. Both Vectors post the upper SLOTS
// flags after the GM->UB transfer. Sequence numbers span tile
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
        // Group complete leaves into one L1 transfer. Wide KN pitches use
        // the existing per-row fallback, with one leaf per transfer.
        const bool stripeK = GROUPS == 32 && (nk || nPitch <= 65535);
        const uint32_t stripe = nk && m < TM && TN <= 192 && kPitch % (16 * TK) == 0
                              && GROUPS == 32 ? 16 * TK
                              : stripeK && kPitch % (8 * TK) == 0 ? 8 * TK
                              : stripeK && kPitch % (4 * TK) == 0 ? 4 * TK
                              : stripeK && kPitch % (2 * TK) == 0 ? 2 * TK : TK;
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
                    LoadNZ(b, b_[k * nPitch + col], stripe, TN, nPitch, stripe);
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
            AscendC::CrossCoreWaitFlag<0x2>(SLOTS + (i & (SLOTS - 1)));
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
            // In NZ, NK advances in full N-wide fractals. KN advances
            // along the rows of the first 16-column fractal instead.
            PrepareL0(nk, a1[offset * TM], b1[offset * (nk ? TN : 16)], stripe);
            Multiply();
            Publish(seq++, rows);
        }
        a1_.FreeTensor(a1);
        b1_.FreeTensor(b1);
    }

    __aicore__ inline void PrepareL0(bool nk,
                                     AscendC::LocalTensor<bfloat16_t> a1,
                                     AscendC::LocalTensor<bfloat16_t> b1, uint32_t stripe)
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
        // and step by the full NZ row pitch to span all column blocks.
        if (nk) {
            p.repeatTimes = TN * TK / 256;
            AscendC::LoadData(b2, b1, p);
        } else {
            p.repeatTimes = TN / 16;
            p.srcStride = stripe / 16;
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
        const uint16_t slot = seq & (SLOTS - 1);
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
                const uint16_t slot = seq & (SLOTS - 1);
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
#else
// Optimized Cube-Vector deterministic GEMM for dav-2201 preserving exact
// 32-wide FP32 MMAD leaves and BF16 mid-split binary tree reduction:
//   - Batches K_BATCH=8 leaves (256 K-elements) per GM->L1 Nd2Nz load and per
//     CrossCore handshake (8x fewer syncs and 8x larger DMA bursts).
//   - Uses explicit double-buffered TBuf A1/B1 software pipelining with
//     HardEvent::MTE2_MTE1 / MTE1_MTE2 to overlap next K-batch GM->L1 loads
//     with current K-batch L1->L0 / MMAD / Fixpipe execution.
//   - Uses hardware Fixpipe F322BF16 on L0C->GM ring (2x less ring bandwidth,
//     eliminates per-leaf FP32->BF16 Vector cast).
//   - Supports Deterministic Split-K (splitK in {1, 2, 4}) on exact top-level
//     mid-split binary-tree subtrees for small-M narrow-N decode shapes
//     (e.g. N=4096 o_proj / down_proj on m16n256), followed by a bitwise-exact
//     BF16 binary-tree combine kernel.
namespace det_cv {
constexpr uint32_t TK = TREE_LEAF;
constexpr uint32_t GROUPS = 24;
constexpr uint32_t SLOTS = 4;
constexpr uint32_t K_BATCH = 8;
static_assert(TK == 32, "det_cv requires 32-wide K-leaves");

template <uint32_t TM, uint32_t TN>
class Producer {
public:
    static constexpr uint32_t SLOT = TM * TN;
    static constexpr uint32_t BATCH_SLOT = K_BATCH * SLOT;
    static constexpr uint32_t M_FRAC = TM / 16;
    static constexpr uint32_t N_FRAC = TN / 16;

    __aicore__ inline void Run(AscendC::TPipe& pipe, GM_ADDR lhs, GM_ADDR rhs,
                               GM_ADDR scratch, int64_t m, int64_t nPitch,
                               int64_t kPitch, bool nk, uint32_t groups,
                               uint32_t splitK)
    {
        const uint32_t group = AscendC::GetBlockIdx();
        a_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(lhs));
        b_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rhs));
        ring_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(scratch) +
            static_cast<uint64_t>(group) * SLOTS * BATCH_SLOT);

        pipe.InitBuffer(a1Buf_[0], TM * (K_BATCH * TK) * sizeof(bfloat16_t));
        pipe.InitBuffer(a1Buf_[1], TM * (K_BATCH * TK) * sizeof(bfloat16_t));
        pipe.InitBuffer(b1Buf_[0], TN * (K_BATCH * TK) * sizeof(bfloat16_t));
        pipe.InitBuffer(b1Buf_[1], TN * (K_BATCH * TK) * sizeof(bfloat16_t));
        pipe.InitBuffer(a2_, 2, TM * TK * sizeof(bfloat16_t));
        pipe.InitBuffer(b2_, 2, TN * TK * sizeof(bfloat16_t));
        pipe.InitBuffer(c1_, 2, SLOT * sizeof(float));

        const event_t evMte2Mte1[2] = {
            static_cast<event_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>()),
            static_cast<event_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>()),
        };
        const event_t evMte1Mte2[2] = {
            static_cast<event_t>(pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>()),
            static_cast<event_t>(pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>()),
        };
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[0]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[1]);

        const int64_t cols = nPitch / TN;
        const int64_t tiles = ((m + TM - 1) / TM) * cols;
        const int64_t totalWork = tiles * static_cast<int64_t>(splitK);
        const uint32_t totalLeaves = static_cast<uint32_t>(kPitch / TK);
        const uint32_t subLeaves = totalLeaves / splitK;
        uint64_t batchSeq = 0;
        uint32_t cur = 0;

        for (int64_t work = group; work < totalWork; work += groups) {
            // kSplit outer, tile inner so cores in a wave share A-slice in L2.
            const uint32_t kSplit = static_cast<uint32_t>(work / tiles);
            const int64_t tile = work % tiles;
            const int64_t row = (tile / cols) * TM;
            const int64_t col = (tile % cols) * TN;
            const uint32_t rows = (m - row < TM) ? static_cast<uint32_t>(m - row) : TM;
            const uint32_t leafStart = kSplit * subLeaves;
            const uint32_t leafEnd = leafStart + subLeaves;

            // Pre-issue first K-batch of this work item into cur buffer.
            {
                const uint32_t b0Leaves = (subLeaves < K_BATCH) ? subLeaves : K_BATCH;
                const uint32_t b0K = b0Leaves * TK;
                const int64_t k0 = static_cast<int64_t>(leafStart) * TK;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[cur]);
                auto a1 = a1Buf_[cur].Get<bfloat16_t>();
                auto b1 = b1Buf_[cur].Get<bfloat16_t>();
                LoadNZ(a1, a_[row * kPitch + k0], rows, b0K, kPitch, TM);
                if (nk) {
                    LoadNZ(b1, b_[col * kPitch + k0], TN, b0K, kPitch, TN);
                } else {
                    LoadNZ(b1, b_[k0 * nPitch + col], b0K, TN, nPitch, b0K);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evMte2Mte1[cur]);
            }

            for (uint32_t leafBase = leafStart; leafBase < leafEnd; leafBase += K_BATCH, ++batchSeq) {
                const uint32_t batchLeaves =
                    (leafEnd - leafBase < K_BATCH) ? (leafEnd - leafBase) : K_BATCH;
                const uint32_t batchK = batchLeaves * TK;
                const uint32_t nextBase = leafBase + K_BATCH;
                const uint32_t next = 1u - cur;

                // Prefetch next K-batch into alternate L1 buffer BEFORE consuming current.
                if (nextBase < leafEnd) {
                    const uint32_t nLeaves =
                        (leafEnd - nextBase < K_BATCH) ? (leafEnd - nextBase) : K_BATCH;
                    const uint32_t nK = nLeaves * TK;
                    const int64_t kn = static_cast<int64_t>(nextBase) * TK;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[next]);
                    auto a1n = a1Buf_[next].Get<bfloat16_t>();
                    auto b1n = b1Buf_[next].Get<bfloat16_t>();
                    LoadNZ(a1n, a_[row * kPitch + kn], rows, nK, kPitch, TM);
                    if (nk) {
                        LoadNZ(b1n, b_[col * kPitch + kn], TN, nK, kPitch, TN);
                    } else {
                        LoadNZ(b1n, b_[kn * nPitch + col], nK, TN, nPitch, nK);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evMte2Mte1[next]);
                }

                const uint16_t slot = static_cast<uint16_t>(batchSeq & (SLOTS - 1));
                if (batchSeq >= SLOTS) {
                    AscendC::CrossCoreWaitFlag<0x2>(SLOTS + slot);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evMte2Mte1[cur]);
                auto a1In = a1Buf_[cur].Get<bfloat16_t>();
                auto b1In = b1Buf_[cur].Get<bfloat16_t>();

                const uint64_t slotBase = static_cast<uint64_t>(slot) * BATCH_SLOT;
                const uint32_t batchKFrac = batchK / 16;

                for (uint32_t b = 0; b < batchLeaves; ++b) {
                    PrepareL0(a1In, b1In, b, batchKFrac, nk);
                    Multiply();
                    PublishLeaf(slotBase + static_cast<uint64_t>(b) * SLOT, rows);
                }

                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[cur]);
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(slot);
                cur = next;
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[1]);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(evMte2Mte1[0]);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(evMte2Mte1[1]);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[0]);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[1]);

        const uint64_t first = batchSeq > SLOTS ? batchSeq - SLOTS : 0;
        for (uint64_t i = first; i < batchSeq; ++i) {
            AscendC::CrossCoreWaitFlag<0x2>(SLOTS + static_cast<uint16_t>(i & (SLOTS - 1)));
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
            p.srcDValue = static_cast<uint16_t>(pitch);
            AscendC::DataCopy(dst, src, p);
        } else {
            p.nValue = 1;
            p.srcDValue = static_cast<uint16_t>(width);
            for (uint32_t i = 0; i < rows; ++i) {
                AscendC::DataCopy(dst[i * 16], src[i * pitch], p);
            }
        }
    }

    __aicore__ inline void PrepareL0(const AscendC::LocalTensor<bfloat16_t>& a1,
                                     const AscendC::LocalTensor<bfloat16_t>& b1,
                                     uint32_t leafInBatch, uint32_t batchKFrac, bool nk)
    {
        auto a2 = a2_.AllocTensor<bfloat16_t>();
        AscendC::LoadData2DParams pa{};
        pa.srcStride = M_FRAC;
        pa.repeatTimes = 2;  // TK / 16 == 2
        const uint32_t kFrac0 = leafInBatch * 2;
        if constexpr (M_FRAC == 1) {
            AscendC::LoadData(a2, a1[kFrac0 * 256], pa);
        } else {
            for (uint32_t m1 = 0; m1 < M_FRAC; ++m1) {
                AscendC::LoadData(a2[m1 * 512], a1[(kFrac0 * M_FRAC + m1) * 256], pa);
            }
        }
        a2_.EnQue(a2);

        auto b2 = b2_.AllocTensor<bfloat16_t>();
        AscendC::LoadData2DParams pb{};
        if (nk) {
            pb.srcStride = 1;
            pb.repeatTimes = static_cast<uint8_t>(2 * N_FRAC);
            AscendC::LoadData(b2, b1[kFrac0 * N_FRAC * 256], pb);
        } else {
            pb.repeatTimes = static_cast<uint8_t>(N_FRAC);
            pb.srcStride = static_cast<uint16_t>(batchKFrac);
            pb.ifTranspose = true;
            AscendC::LoadData(b2[0], b1[kFrac0 * 256], pb);
            AscendC::LoadData(b2[16 * TN], b1[(kFrac0 + 1) * 256], pb);
        }
        b2_.EnQue(b2);
    }

    __aicore__ inline void Multiply()
    {
        auto a = a2_.DeQue<bfloat16_t>();
        auto b = b2_.DeQue<bfloat16_t>();
        auto c = c1_.AllocTensor<float>();
        AscendC::MmadParams p{};
        p.m = TM;
        p.n = TN;
        p.k = TK;
        p.cmatrixInitVal = true;
        AscendC::Mmad(c, a, b, p);
        c1_.EnQue(c);
        a2_.FreeTensor(a);
        b2_.FreeTensor(b);
    }

    __aicore__ inline void PublishLeaf(uint64_t dstOffset, uint32_t rows)
    {
        auto c = c1_.DeQue<float>();
        AscendC::FixpipeParamsV220 p{};
        p.mSize = static_cast<uint16_t>(rows);
        p.nSize = TN;
        p.srcStride = TM;
        p.dstStride = TN;
        p.ndNum = 1;
        p.srcNdStride = SLOT / 256;
        p.dstNdStride = SLOT;
        p.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe(ring_[dstOffset], c, p);
        c1_.FreeTensor(c);
    }

    AscendC::GlobalTensor<bfloat16_t> a_, b_;
    AscendC::GlobalTensor<bfloat16_t> ring_;
    AscendC::TBuf<AscendC::TPosition::A1> a1Buf_[2];
    AscendC::TBuf<AscendC::TPosition::B1> b1Buf_[2];
    AscendC::TQue<AscendC::TPosition::A2, 2> a2_;
    AscendC::TQue<AscendC::TPosition::B2, 2> b2_;
    AscendC::TQue<AscendC::TPosition::CO1, 2> c1_;
};

template <uint32_t TM, uint32_t TN, uint32_t MAX_DEPTH, bool SPLIT_M>
class Consumer {
public:
    static constexpr uint32_t SLOT = TM * TN;
    static constexpr uint32_t BATCH_SLOT = K_BATCH * SLOT;
    static constexpr uint32_t MY_M = SPLIT_M ? (TM / 2) : TM;
    static constexpr uint32_t MY_N = SPLIT_M ? TN : (TN / 2);
    static constexpr uint32_t LANES = MY_M * MY_N;

    __aicore__ inline void Run(AscendC::TPipe& pipe, GM_ADDR out, GM_ADDR scratch,
                               int64_t m, int64_t n, int64_t nPitch, int64_t kPitch,
                               bool transpose, bool fp32, uint32_t groups,
                               uint32_t splitK)
    {
        const uint32_t id = AscendC::GetBlockIdx();
        const uint32_t group = id / 2;
        const uint32_t sub = id & 1;
        const uint32_t halfRow = SPLIT_M ? (sub * MY_M) : 0;
        const uint32_t halfCol = SPLIT_M ? 0 : (sub * MY_N);

        ring_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(scratch) +
            static_cast<uint64_t>(group) * SLOTS * BATCH_SLOT);
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(out));

        pipe.InitBuffer(in_, 2, LANES * sizeof(bfloat16_t));
        pipe.InitBuffer(result_, 1, LANES * sizeof(float));
        pipe.InitBuffer(stack_, MAX_DEPTH * LANES * sizeof(bfloat16_t));
        pipe.InitBuffer(accA_, LANES * sizeof(float));
        pipe.InitBuffer(accB_, LANES * sizeof(float));

        if (transpose) {
            pipe.InitBuffer(offsets_, LANES * sizeof(uint32_t));
            auto offsets = offsets_.Get<uint32_t>();
            for (uint32_t i = 0; i < LANES; ++i) {
                offsets.SetValue(i, ((i % MY_M) * MY_N + i / MY_M) * sizeof(bfloat16_t));
            }
            const auto ev = pipe.FetchEventID(AscendC::HardEvent::S_V);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(ev);
        }

        const int64_t cols = nPitch / TN;
        const int64_t tiles = ((m + TM - 1) / TM) * cols;
        const int64_t totalWork = tiles * static_cast<int64_t>(splitK);
        const uint32_t totalLeaves = static_cast<uint32_t>(kPitch / TK);
        const uint32_t subLeaves = totalLeaves / splitK;
        const int64_t splitOutStrideBytes = m * n * (fp32 ? 4 : 2);
        uint64_t batchSeq = 0;

        auto stack = stack_.Get<bfloat16_t>();
        auto accA = accA_.Get<float>();
        auto accB = accB_.Get<float>();

        for (int64_t work = group; work < totalWork; work += groups) {
            const uint32_t kSplit = static_cast<uint32_t>(work / tiles);
            const int64_t tile = work % tiles;
            const int64_t tileRow = (tile / cols) * TM;
            const int64_t tileCol = (tile % cols) * TN;
            const uint32_t tileRows =
                (m - tileRow < TM) ? static_cast<uint32_t>(m - tileRow) : TM;

            const int64_t myRow = tileRow + halfRow;
            const int64_t myCol = tileCol + halfCol;
            uint32_t myRows = 0;
            if constexpr (SPLIT_M) {
                if (tileRows > halfRow) {
                    const uint32_t rem = tileRows - halfRow;
                    myRows = rem < MY_M ? rem : MY_M;
                }
            } else {
                myRows = tileRows;
            }
            const uint32_t count = myRows * MY_N;
            uint32_t sp = 0;

            for (uint32_t leafBase = 0; leafBase < subLeaves; leafBase += K_BATCH, ++batchSeq) {
                const uint32_t batchLeaves =
                    (subLeaves - leafBase < K_BATCH) ? (subLeaves - leafBase) : K_BATCH;
                const uint16_t slot = static_cast<uint16_t>(batchSeq & (SLOTS - 1));
                const uint64_t slotBase = static_cast<uint64_t>(slot) * BATCH_SLOT;

                AscendC::CrossCoreWaitFlag<0x2>(slot);

                if (myRows == 0) {
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(SLOTS + slot);
                    continue;
                }

                FetchLeaf(slotBase, halfRow, halfCol, myRows);
                for (uint32_t b = 0; b < batchLeaves; ++b) {
                    if (b + 1 < batchLeaves) {
                        FetchLeaf(slotBase + static_cast<uint64_t>(b + 1) * SLOT,
                                  halfRow, halfCol, myRows);
                    } else {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(SLOTS + slot);
                    }

                    auto input = in_.DeQue<bfloat16_t>();
                    const uint32_t leaf = leafBase + b;
                    const uint32_t merges = MidTreeMergeCount(leaf, subLeaves);
                    if (merges == 0) {
                        AscendC::DataCopy(stack[sp * LANES], input, count);
                        AscendC::PipeBarrier<PIPE_V>();
                        in_.FreeTensor(input);
                    } else {
                        AscendC::Cast(accA, input, AscendC::RoundMode::CAST_NONE, count);
                        AscendC::PipeBarrier<PIPE_V>();
                        in_.FreeTensor(input);
                        for (uint32_t j = 0; j < merges; ++j) {
                            --sp;
                            AscendC::Cast(accB, stack[sp * LANES],
                                          AscendC::RoundMode::CAST_NONE, count);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(accA, accA, accB, count);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(stack[sp * LANES], accA,
                                          AscendC::RoundMode::CAST_RINT, count);
                            AscendC::PipeBarrier<PIPE_V>();
                            if (j + 1 < merges) {
                                AscendC::Cast(accA, stack[sp * LANES],
                                              AscendC::RoundMode::CAST_NONE, count);
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                        }
                    }
                    ++sp;
                }
            }

            if (myRows > 0 && myCol < n) {
                const uint32_t width =
                    (n - myCol < MY_N) ? static_cast<uint32_t>(n - myCol) : MY_N;
                const int64_t outByteBase = static_cast<int64_t>(kSplit) * splitOutStrideBytes;
                Store(outByteBase, myRow, myCol, myRows, width, m, n, transpose, fp32);
            }
        }
    }

private:
    __aicore__ inline void FetchLeaf(uint64_t leafBase, uint32_t halfRow,
                                     uint32_t halfCol, uint32_t myRows)
    {
        auto local = in_.AllocTensor<bfloat16_t>();
        if constexpr (SPLIT_M) {
            AscendC::DataCopy(local, ring_[leafBase + halfRow * TN], myRows * TN);
        } else {
            AscendC::DataCopyParams cp{
                static_cast<uint16_t>(myRows),
                static_cast<uint16_t>(MY_N * sizeof(bfloat16_t) / 32),
                static_cast<uint16_t>((TN - MY_N) * sizeof(bfloat16_t) / 32),
                0};
            AscendC::DataCopy(local, ring_[leafBase + halfCol], cp);
        }
        in_.EnQue(local);
    }

    __aicore__ inline void Store(int64_t outByteBase, int64_t row, int64_t col,
                                 uint32_t rows, uint32_t width, int64_t m, int64_t n,
                                 bool transpose, bool fp32)
    {
        auto rootBf = stack_.Get<bfloat16_t>();
        auto buf = result_.AllocTensor<uint8_t>();
        if (transpose) {
            AscendC::Gather(buf.ReinterpretCast<uint16_t>(),
                            rootBf.ReinterpretCast<uint16_t>(),
                            offsets_.Get<uint32_t>(), 0, LANES);
        } else if (fp32) {
            AscendC::Cast(buf.ReinterpretCast<float>(), rootBf,
                          AscendC::RoundMode::CAST_NONE, rows * MY_N);
        } else {
            AscendC::DataCopy(buf.ReinterpretCast<bfloat16_t>(), rootBf, rows * MY_N);
        }
        AscendC::PipeBarrier<PIPE_V>();
        result_.EnQue(buf);
        auto data = result_.DeQue<uint8_t>();
        const uint32_t bytes = fp32 ? 4 : 2;
        const uint32_t blocks = transpose ? width : rows;
        const uint32_t length = (transpose ? rows : width) * bytes;
        const uint32_t srcPitch = (transpose ? MY_M : MY_N) * bytes;
        const int64_t dstPitch = (transpose ? m : n) * bytes;
        const int64_t start = outByteBase + (transpose ? col * m + row : row * n + col) * bytes;
        const uint32_t gap = srcPitch / 32 - (length + 31) / 32;
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(blocks), length, gap,
                                      static_cast<uint32_t>(dstPitch - length), 0};
        AscendC::DataCopyPad(out_[start], data, cp);
        result_.FreeTensor(data);
    }

    AscendC::GlobalTensor<bfloat16_t> ring_;
    AscendC::GlobalTensor<uint8_t> out_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> in_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> result_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stack_, accA_, accB_, offsets_;
};

template <uint32_t TM, uint32_t TN, uint32_t MAX_DEPTH, bool SPLIT_M>
__aicore__ inline void RunKernel(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR out, GM_ADDR scratch,
                                 int64_t m, int64_t n, int64_t nPitch, int64_t kPitch,
                                 int32_t nk, int32_t transpose, int32_t fp32,
                                 uint32_t groups, uint32_t splitK)
{
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        Producer<TM, TN> producer;
        producer.Run(pipe, lhs, rhs, scratch, m, nPitch, kPitch, nk != 0, groups, splitK);
    }
    if ASCEND_IS_AIV {
        Consumer<TM, TN, MAX_DEPTH, SPLIT_M> consumer;
        consumer.Run(pipe, out, scratch, m, n, nPitch, kPitch, transpose != 0, fp32 != 0,
                     groups, splitK);
    }
}
}  // namespace det_cv

// Bitwise-exact BF16 binary-tree combine for Deterministic Split-K (splitK in {2, 4}).
// Matches the top log2(splitK) levels of MidTreeMergeCount exactly.
extern "C" __global__ __aicore__ void det_gemm_splitk_combine_bf16(
    GM_ADDR partials, GM_ADDR out, int64_t numel, int32_t splitK, int32_t fp32)
{
    constexpr uint32_t CHUNK = 4096;  // 8 KB BF16 / 16 KB FP32
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> in0Buf, in1Buf, in2Buf, in3Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f0Buf, f1Buf, f2Buf, f3Buf, outBuf;
    pipe.InitBuffer(in0Buf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(in1Buf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(f0Buf, CHUNK * sizeof(float));
    pipe.InitBuffer(f1Buf, CHUNK * sizeof(float));
    pipe.InitBuffer(outBuf, CHUNK * sizeof(float));
    if (splitK == 4) {
        pipe.InitBuffer(in2Buf, CHUNK * sizeof(bfloat16_t));
        pipe.InitBuffer(in3Buf, CHUNK * sizeof(bfloat16_t));
        pipe.InitBuffer(f2Buf, CHUNK * sizeof(float));
        pipe.InitBuffer(f3Buf, CHUNK * sizeof(float));
    }

    AscendC::GlobalTensor<bfloat16_t> pGm;
    pGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(partials));
    AscendC::GlobalTensor<uint8_t> outGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(out));

    const uint32_t bid = AscendC::GetBlockIdx();
    const uint32_t bnum = AscendC::GetBlockNum();
    const int64_t totalChunks = (numel + CHUNK - 1) / CHUNK;

    auto in0 = in0Buf.Get<bfloat16_t>();
    auto in1 = in1Buf.Get<bfloat16_t>();
    auto f0 = f0Buf.Get<float>();
    auto f1 = f1Buf.Get<float>();
    auto outBf = outBuf.Get<bfloat16_t>();
    auto outF = outBuf.Get<float>();

    const auto evMte2V = pipe.FetchEventID(AscendC::HardEvent::MTE2_V);
    const auto evVMte3 = pipe.FetchEventID(AscendC::HardEvent::V_MTE3);
    const auto evMte3Mte2 = pipe.FetchEventID(AscendC::HardEvent::MTE3_MTE2);

    for (int64_t c = bid; c < totalChunks; c += bnum) {
        const int64_t off = c * CHUNK;
        const uint32_t cnt = (numel - off < CHUNK) ? static_cast<uint32_t>(numel - off) : CHUNK;
        const uint32_t cntAligned = (cnt + 15u) & ~15u;
        AscendC::DataCopyExtParams cpIn{1, static_cast<uint32_t>(cnt * sizeof(bfloat16_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> padIn{false, 0, 0, 0};

        AscendC::DataCopyPad(in0, pGm[off], cpIn, padIn);
        AscendC::DataCopyPad(in1, pGm[numel + off], cpIn, padIn);
        if (splitK == 4) {
            auto in2 = in2Buf.Get<bfloat16_t>();
            auto in3 = in3Buf.Get<bfloat16_t>();
            AscendC::DataCopyPad(in2, pGm[2 * numel + off], cpIn, padIn);
            AscendC::DataCopyPad(in3, pGm[3 * numel + off], cpIn, padIn);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMte2V);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMte2V);

        AscendC::Cast(f0, in0, AscendC::RoundMode::CAST_NONE, cntAligned);
        AscendC::Cast(f1, in1, AscendC::RoundMode::CAST_NONE, cntAligned);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(f0, f0, f1, cntAligned);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf, f0, AscendC::RoundMode::CAST_RINT, cntAligned);
        AscendC::PipeBarrier<PIPE_V>();

        if (splitK == 4) {
            auto in2 = in2Buf.Get<bfloat16_t>();
            auto in3 = in3Buf.Get<bfloat16_t>();
            auto f2 = f2Buf.Get<float>();
            auto f3 = f3Buf.Get<float>();
            AscendC::Cast(f2, in2, AscendC::RoundMode::CAST_NONE, cntAligned);
            AscendC::Cast(f3, in3, AscendC::RoundMode::CAST_NONE, cntAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(f2, f2, f3, cntAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(in2, f2, AscendC::RoundMode::CAST_RINT, cntAligned);
            AscendC::PipeBarrier<PIPE_V>();
            // Final BF16 merge: BF16(FP32(outBf) + FP32(in2))
            AscendC::Cast(f0, outBf, AscendC::RoundMode::CAST_NONE, cntAligned);
            AscendC::Cast(f1, in2, AscendC::RoundMode::CAST_NONE, cntAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(f0, f0, f1, cntAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outBf, f0, AscendC::RoundMode::CAST_RINT, cntAligned);
            AscendC::PipeBarrier<PIPE_V>();
        }

        if (fp32) {
            AscendC::Cast(f0, outBf, AscendC::RoundMode::CAST_NONE, cntAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::DataCopy(outF, f0, cntAligned);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMte3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMte3);

        const uint32_t elemBytes = fp32 ? 4u : 2u;
        AscendC::DataCopyExtParams cpOut{1, cnt * elemBytes, 0, 0, 0};
        AscendC::DataCopyPad(outGm[off * elemBytes], outBuf.Get<uint8_t>(), cpOut);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMte3Mte2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMte3Mte2);
    }
}

// Large/medium-M kernel: TM=64, TN=128, contiguous M-split (32x128 per AIV), K <= 262144.
extern "C" __global__ __mix__(1, 2) void det_gemm_ascend_cv_bf16_m64n128(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR out, GM_ADDR scratch, int64_t m, int64_t n,
    int64_t nPitch, int64_t kPitch, int32_t nk, int32_t transpose, int32_t fp32,
    uint32_t groups, uint32_t splitK)
{
    det_cv::RunKernel<64, 128, 14, true>(
        lhs, rhs, out, scratch, m, n, nPitch, kPitch, nk, transpose, fp32, groups, splitK);
}

// Small-M wide-N decode kernel: TM=16, TN=256, N-split (16x128 per AIV), K <= 262144.
extern "C" __global__ __mix__(1, 2) void det_gemm_ascend_cv_bf16_m16n256(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR out, GM_ADDR scratch, int64_t m, int64_t n,
    int64_t nPitch, int64_t kPitch, int32_t nk, int32_t transpose, int32_t fp32,
    uint32_t groups, uint32_t splitK)
{
    det_cv::RunKernel<16, 256, 14, false>(
        lhs, rhs, out, scratch, m, n, nPitch, kPitch, nk, transpose, fp32, groups, splitK);
}

// General / deep-K / transpose kernel: TM=16, TN=128, N-split (16x64 per AIV), full TREE_DEPTH=20.
extern "C" __global__ __mix__(1, 2) void det_gemm_ascend_cv_bf16(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR out, GM_ADDR scratch, int64_t m, int64_t n,
    int64_t nPitch, int64_t kPitch, int32_t nk, int32_t transpose, int32_t fp32,
    uint32_t groups, uint32_t splitK)
{
    det_cv::RunKernel<16, 128, TREE_DEPTH + 1, false>(
        lhs, rhs, out, scratch, m, n, nPitch, kPitch, nk, transpose, fp32, groups, splitK);
}
#endif
