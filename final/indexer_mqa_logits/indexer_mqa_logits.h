// Fused BF16 dot, per-head ReLU and FP32 weighted reduction.
// 512-bit SVE/SME; 128-key ownership with private K arenas.
#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <memory>

#include <arm_neon.h>
#include <arm_bf16.h>
#include <arm_sve.h>
#include <arm_sme.h>
#include <omp.h>

#include "Tensor.h"
#include "utils.h"
#include "ref_mqa_logits.h"

namespace indexer_mqa_detail {

inline void output_sve_fill(float *first,float *last,float value) {
    const int64_t n=last-first;const svfloat32_t v=svdup_f32(value);const svbool_t pg=svptrue_b32();
    int64_t i=0;
    for(;i+64<=n;i+=64){svst1_f32(pg,first+i,v);svst1_f32(pg,first+i+16,v);svst1_f32(pg,first+i+32,v);svst1_f32(pg,first+i+48,v);}
    for(;i<n;i+=16)svst1_f32(svwhilelt_b32(i,n),first+i,v);
}
inline void output_sve_copy(const float *src,int64_t n,float *dst) {
    const svbool_t pg=svptrue_b32();int64_t i=0;
    for(;i+64<=n;i+=64) {
        const svfloat32_t a=svld1_f32(pg,src+i),b=svld1_f32(pg,src+i+16),c=svld1_f32(pg,src+i+32),d=svld1_f32(pg,src+i+48);
        svst1_f32(pg,dst+i,a);svst1_f32(pg,dst+i+16,b);svst1_f32(pg,dst+i+32,c);svst1_f32(pg,dst+i+48,d);
    }
    for(;i<n;i+=16){const svbool_t tail=svwhilelt_b32(i,n);svst1_f32(tail,dst+i,svld1_f32(tail,src+i));}
}
constexpr int64_t kDim = 128;
constexpr int64_t kDimPairs = kDim / 2;
constexpr int64_t kTileTokens = 16;

// Rotate allocation capacity, never input values. Consumers read the full
// packed-Q panel on every call; letting prior panels age out of private L2
// avoids immediately rewriting cache lines still shared by the whole team.
template<int Heads>
inline bfloat16_t *fresh_packed_q(int64_t queries)
{
    struct Workspace {
        std::unique_ptr<bfloat16_t[]> slots[3];
        size_t capacities[3] = {};
        unsigned next = 0;
    };
    static thread_local Workspace workspace;
    const unsigned slot = workspace.next;
    workspace.next = (slot + 1) % 3;
    const size_t required = static_cast<size_t>(queries) * Heads * kDim + 31;
    if (required > workspace.capacities[slot]) {
        workspace.slots[slot].reset(new bfloat16_t[required]);
        workspace.capacities[slot] = required;
    }
    return reinterpret_cast<bfloat16_t *>(
        (reinterpret_cast<uintptr_t>(workspace.slots[slot].get()) + 63) & ~uintptr_t{63});
}

// Transpose Tiles16*16 tokens through four ZA banks, keeping each source row's
// four cache lines adjacent. Destination remains tile/pair/token-major.
template <bool Prefetch = false, int Tiles16 = 4>
__arm_locally_streaming __arm_new("za")
__attribute__((noinline)) inline void pack_k_block_sme(
    const bfloat16_t *__restrict src, uint32_t *__restrict dst)
{
    const svbool_t pg=svptrue_b32();
    const uint32_t *s=reinterpret_cast<const uint32_t *>(src);
    #pragma clang loop unroll(disable)
    for(int t=0;t<Tiles16;++t) {
        if constexpr (Prefetch) {
            if (t + 1 < Tiles16)
                __builtin_prefetch(s + (t + 1) * 16 * 64, 0, 3);
        }
        #pragma clang loop unroll(disable)
        for(int r=0;r<16;++r) {
            const uint32_t *row=s+(t*16+r)*64;
            svld1_hor_za32(0,r,pg,row);
            svld1_hor_za32(1,r,pg,row+16);
            svld1_hor_za32(2,r,pg,row+32);
            svld1_hor_za32(3,r,pg,row+48);
        }
        #pragma clang loop unroll(disable)
        for(int c=0;c<16;++c) {
            uint32_t *d=dst+t*1024+c*16;
            svst1_ver_za32(0,c,pg,d);
            svst1_ver_za32(1,c,pg,d+256);
            svst1_ver_za32(2,c,pg,d+512);
            svst1_ver_za32(3,c,pg,d+768);
        }
    }
}

__attribute__((always_inline)) inline void pack_k_tile_full_contiguous(
    const bfloat16_t *__restrict src, uint32_t *__restrict dst)
{
    const svbool_t pg = svptrue_b32();
    const uint32_t *s = reinterpret_cast<const uint32_t *>(src);
    uint32_t *d = reinterpret_cast<uint32_t *>(dst);
    #pragma clang loop unroll(disable)
    for (int h = 0; h < 16; h += 16) {
        #pragma clang loop unroll(disable)
        for (int p = 0; p < kDimPairs; p += 16) {
            const uint32_t *in = s + h * kDimPairs + p;
            uint32_t *out = d + p * 16 + h;
            #define Q_LOAD(I) const svuint32_t a##I = svld1_u32(pg, in + (I) * kDimPairs);
            Q_LOAD(0) Q_LOAD(1) Q_LOAD(2) Q_LOAD(3)
            Q_LOAD(4) Q_LOAD(5) Q_LOAD(6) Q_LOAD(7)
            Q_LOAD(8) Q_LOAD(9) Q_LOAD(10) Q_LOAD(11)
            Q_LOAD(12) Q_LOAD(13) Q_LOAD(14) Q_LOAD(15)
            #undef Q_LOAD
            #define Q_ZIP(D,S,I,J,L,H)                                      \
                const svuint32_t D##L = svzip1_u32(S##I, S##J);             \
                const svuint32_t D##H = svzip2_u32(S##I, S##J);
            #define Q_STAGE(D,S)                                            \
                Q_ZIP(D,S,0,8,0,1) Q_ZIP(D,S,1,9,2,3)                     \
                Q_ZIP(D,S,2,10,4,5) Q_ZIP(D,S,3,11,6,7)                   \
                Q_ZIP(D,S,4,12,8,9) Q_ZIP(D,S,5,13,10,11)                 \
                Q_ZIP(D,S,6,14,12,13) Q_ZIP(D,S,7,15,14,15)
            Q_STAGE(b,a)
            Q_STAGE(c,b)
            Q_STAGE(e,c)
            Q_STAGE(f,e)
            #undef Q_STAGE
            #undef Q_ZIP
            #define Q_STORE(I) svst1_u32(pg, out + (I) * 16, f##I);
            Q_STORE(0) Q_STORE(1) Q_STORE(2) Q_STORE(3)
            Q_STORE(4) Q_STORE(5) Q_STORE(6) Q_STORE(7)
            Q_STORE(8) Q_STORE(9) Q_STORE(10) Q_STORE(11)
            Q_STORE(12) Q_STORE(13) Q_STORE(14) Q_STORE(15)
            #undef Q_STORE
        }
    }
}


// Both tiles use contiguous source cache lines rather than lane gathers.
__attribute__((always_inline)) inline void pack_k_tiles_full2_contiguous(
    const bfloat16_t *__restrict kv0,
    const bfloat16_t *__restrict kv1,
    uint32_t *__restrict k_pair)
{
    pack_k_tile_full_contiguous(kv0, k_pair);
    pack_k_tile_full_contiguous(kv1, k_pair + kDimPairs * kTileTokens);
}

__attribute__((always_inline)) inline void pack_k_tile_full(
    const bfloat16_t *__restrict kv,
    uint32_t *__restrict k_pair)
{
    // The full path is only selected for exactly 16 tokens.  On the target
    // 512-bit SVE machine this is the complete b32 vector, so use a fixed
    // predicate and avoid rebuilding a whilelt predicate for every tile.
    const svbool_t pg = svptrue_b32();
    // K rows are 128 BF16 values (256 bytes) apart.  Gather 16 uint32
    // pair-words at once, avoiding the scalar 16-way strided loop.
    const svint32_t offsets = svindex_s32(
        0, static_cast<int32_t>(kDim * sizeof(bfloat16_t)));
    for (int64_t p = 0; p < kDimPairs; ++p) {
        const uint32_t *__restrict src = reinterpret_cast<const uint32_t *>(
            kv + 2 * p);
        const svuint32_t pairs = svld1_gather_s32offset_u32(
            pg, src, offsets);
        svst1_u32(pg, k_pair + p * kTileTokens, pairs);
    }
}

__attribute__((always_inline)) inline void pack_k_tile_tail(
    const bfloat16_t *__restrict kv,
    int64_t token_count,
    uint32_t *__restrict k_pair)
{
    const svbool_t pg = svwhilelt_b32_u64(
        0, static_cast<uint64_t>(token_count));
    const svint32_t offsets = svindex_s32(
        0, static_cast<int32_t>(kDim * sizeof(bfloat16_t)));
    for (int64_t p = 0; p < kDimPairs; ++p) {
        const uint32_t *__restrict src = reinterpret_cast<const uint32_t *>(
            kv + 2 * p);
        const svuint32_t pairs = svld1_gather_s32offset_u32(
            pg, src, offsets);
        svst1_u32(pg, k_pair + p * kTileTokens, pairs);
    }
}

// Pack two adjacent full tiles in one pair loop.  The gather offsets are
// identical for both tiles; issuing the two gathers back-to-back lets the
// hardware overlap their long-latency loads while keeping the pair-major
// scratch layout consumed by the SME kernel unchanged.
__attribute__((always_inline)) inline void pack_k_tiles_full2(
    const bfloat16_t *__restrict kv0,
    const bfloat16_t *__restrict kv1,
    uint32_t *__restrict k_pair)
{
    const svbool_t pg = svptrue_b32();
    const svint32_t offsets = svindex_s32(
        0, static_cast<int32_t>(kDim * sizeof(bfloat16_t)));
    uint32_t *__restrict k_pair1 = k_pair + kDimPairs * kTileTokens;
    for (int64_t p = 0; p < kDimPairs; ++p) {
        const uint32_t *__restrict src0 = reinterpret_cast<const uint32_t *>(
            kv0 + 2 * p);
        const uint32_t *__restrict src1 = reinterpret_cast<const uint32_t *>(
            kv1 + 2 * p);
        const svuint32_t pairs0 = svld1_gather_s32offset_u32(
            pg, src0, offsets);
        const svuint32_t pairs1 = svld1_gather_s32offset_u32(
            pg, src1, offsets);
        svst1_u32(pg, k_pair + p * kTileTokens, pairs0);
        svst1_u32(pg, k_pair1 + p * kTileTokens, pairs1);
    }
}

// A 16x16 word transpose using four perfect-shuffle stages. All loads and
// stores are contiguous vectors; no gather and no streaming/ZA transition.
// The entry point checks for exactly 16 b32 lanes before reaching this code.
__attribute__((noinline)) inline void pack_q_pairs32_sve16(
    const bfloat16_t *__restrict src, bfloat16_t *__restrict dst)
{
    const svbool_t pg = svptrue_b32();
    const uint32_t *s = reinterpret_cast<const uint32_t *>(src);
    uint32_t *d = reinterpret_cast<uint32_t *>(dst);
    #pragma clang loop unroll(disable)
    for (int h = 0; h < 32; h += 16) {
        #pragma clang loop unroll(disable)
        for (int p = 0; p < kDimPairs; p += 16) {
            const uint32_t *in = s + h * kDimPairs + p;
            uint32_t *out = d + p * 32 + h;
            #define Q_LOAD(I) const svuint32_t a##I = svld1_u32(pg, in + (I) * kDimPairs);
            Q_LOAD(0) Q_LOAD(1) Q_LOAD(2) Q_LOAD(3)
            Q_LOAD(4) Q_LOAD(5) Q_LOAD(6) Q_LOAD(7)
            Q_LOAD(8) Q_LOAD(9) Q_LOAD(10) Q_LOAD(11)
            Q_LOAD(12) Q_LOAD(13) Q_LOAD(14) Q_LOAD(15)
            #undef Q_LOAD
            #define Q_ZIP(D,S,I,J,L,H)                                      \
                const svuint32_t D##L = svzip1_u32(S##I, S##J);             \
                const svuint32_t D##H = svzip2_u32(S##I, S##J);
            #define Q_STAGE(D,S)                                            \
                Q_ZIP(D,S,0,8,0,1) Q_ZIP(D,S,1,9,2,3)                     \
                Q_ZIP(D,S,2,10,4,5) Q_ZIP(D,S,3,11,6,7)                   \
                Q_ZIP(D,S,4,12,8,9) Q_ZIP(D,S,5,13,10,11)                 \
                Q_ZIP(D,S,6,14,12,13) Q_ZIP(D,S,7,15,14,15)
            Q_STAGE(b,a)
            Q_STAGE(c,b)
            Q_STAGE(e,c)
            Q_STAGE(f,e)
            #undef Q_STAGE
            #undef Q_ZIP
            #define Q_STORE(I) svst1_u32(pg, out + (I) * 32, f##I);
            Q_STORE(0) Q_STORE(1) Q_STORE(2) Q_STORE(3)
            Q_STORE(4) Q_STORE(5) Q_STORE(6) Q_STORE(7)
            Q_STORE(8) Q_STORE(9) Q_STORE(10) Q_STORE(11)
            Q_STORE(12) Q_STORE(13) Q_STORE(14) Q_STORE(15)
            #undef Q_STORE
        }
    }
}

template <int NumHeads>
inline void pack_q_pairs(const bfloat16_t *__restrict src,
                         bfloat16_t *__restrict dst)
{
    static_assert(NumHeads == 32);
    pack_q_pairs32_sve16(src, dst);
}

// Delay only the last four rows of the SVE epilogue. Their 16 vectors,
// four partial sums and two weights fit in Z registers. All old ZA rows
// are extracted before ZERO; the next 32x32 MMA keeps v21's load count.
template <bool ScratchOutput = false>
__arm_locally_streaming __arm_new("za")
__attribute__((noinline, aligned(256))) inline void
sme_logits_tiles_queries32_wide(
    const bfloat16_t *__restrict packed_q,
    const uint32_t *__restrict k_pair,
    const float *__restrict weights,
    float *__restrict output,
    int64_t seq_len,
    int64_t seq_len_kv,
    const int64_t *__restrict begin_data,
    const int64_t *__restrict end_data,
    int64_t block_begin,
    int64_t block_token_count,
    int64_t output_row_stride = 0,
    int64_t output_token_origin = 0
    )
{
    struct Task {
        const bfloat16_t *q;
        const uint32_t *k;
        const float *w;
        float *out;
        int64_t lo,hi;
    };
    static_assert(sizeof(Task)==48);
    // The real caller supplies at most 32 queries. Retain a bounded path
    // for direct diagnostic calls with larger query counts as well.
    for(int64_t qb=0;qb<seq_len;qb+=32) {
        Task tasks[128]; int64_t count=0;
        for(int64_t query=qb;query<std::min(qb+32,seq_len);++query) {
            const int64_t begin=std::max(begin_data[query],int64_t{0});
            const int64_t end=std::min(end_data[query],seq_len_kv);
            for(int part=0;part<4;++part) {
                const int64_t first=block_begin+part*32;
                const int64_t last=std::min(first+32,block_begin+block_token_count);
                const int64_t lo=std::max(begin,first), hi=std::min(end,last);
                if(lo>=hi) continue;
                tasks[count++]={packed_q+query*32*kDim,k_pair+part*2048,
                    weights+query*32,
                    output + query * (ScratchOutput ? output_row_stride : seq_len_kv)
                        + (first - (ScratchOutput ? output_token_origin : 0)),
                    lo-first,hi-first};
            }
        }
        if(!count) continue;
        const Task *ptr=tasks;
        asm volatile(
            "ptrue p0.b\n"
            "mov x23, #0\n"
            "dup z4.s, #0\n"
            "dup z5.s, #0\n"
            "dup z8.s, #0\n"
            "dup z9.s, #0\n"
            "dup z10.s, #0\n"
            "dup z11.s, #0\n"
            "dup z16.s, #0\n"
            "dup z17.s, #0\n"
            "dup z18.s, #0\n"
            "dup z19.s, #0\n"
            "dup z20.s, #0\n"
            "dup z21.s, #0\n"
            "dup z22.s, #0\n"
            "dup z23.s, #0\n"
            "dup z24.s, #0\n"
            "dup z25.s, #0\n"
            "dup z26.s, #0\n"
            "dup z27.s, #0\n"
            "dup z28.s, #0\n"
            "dup z29.s, #0\n"
            "dup z30.s, #0\n"
            "dup z31.s, #0\n"
            "1:\n"
            "ldp x0, x1, [%[tasks]]\n"
            "ldr x2, [%[tasks], #16]\n"
            "zero {za}\n"
            "ldr z0, [x0, #0, mul vl]\n"
            "ldr z1, [x0, #1, mul vl]\n"
            "ldr z2, [x1, #0, mul vl]\n"
            "ldr z3, [x1, #64, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "fmla z8.s, z16.s, z4.s[0]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "fmla z9.s, z17.s, z5.s[0]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "fmla z10.s, z18.s, z4.s[0]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z11.s, z19.s, z5.s[0]\n"
            "ldr z0, [x0, #2, mul vl]\n"
            "ldr z1, [x0, #3, mul vl]\n"
            "ldr z2, [x1, #1, mul vl]\n"
            "ldr z3, [x1, #65, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmla z8.s, z20.s, z4.s[1]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmla z9.s, z21.s, z5.s[1]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmla z10.s, z22.s, z4.s[1]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z11.s, z23.s, z5.s[1]\n"
            "ldr z0, [x0, #4, mul vl]\n"
            "ldr z1, [x0, #5, mul vl]\n"
            "ldr z2, [x1, #2, mul vl]\n"
            "ldr z3, [x1, #66, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z24.s, p0/m, z24.s, #0.0\n"
            "fmla z8.s, z24.s, z4.s[2]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z25.s, p0/m, z25.s, #0.0\n"
            "fmla z9.s, z25.s, z5.s[2]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z26.s, p0/m, z26.s, #0.0\n"
            "fmla z10.s, z26.s, z4.s[2]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z27.s, p0/m, z27.s, #0.0\n"
            "fmla z11.s, z27.s, z5.s[2]\n"
            "ldr z0, [x0, #6, mul vl]\n"
            "ldr z1, [x0, #7, mul vl]\n"
            "ldr z2, [x1, #3, mul vl]\n"
            "ldr z3, [x1, #67, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z28.s, p0/m, z28.s, #0.0\n"
            "fmla z8.s, z28.s, z4.s[3]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z29.s, p0/m, z29.s, #0.0\n"
            "fmla z9.s, z29.s, z5.s[3]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z30.s, p0/m, z30.s, #0.0\n"
            "fmla z10.s, z30.s, z4.s[3]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z31.s, p0/m, z31.s, #0.0\n"
            "fmla z11.s, z31.s, z5.s[3]\n"
            "addvl x0, x0, #8\n"
            "addvl x1, x1, #4\n"
            "cbz x23, 2f\n"
            "fadd z14.s, z8.s, z9.s\n"
            "fadd z15.s, z10.s, z11.s\n"
            "whilelt p2.s, xzr, x22\n"
            "whilelt p3.s, xzr, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z14.s}, p2, [x20]\n"
            "mov x10, #16\n"
            "whilelt p2.s, x10, x22\n"
            "whilelt p3.s, x10, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z15.s}, p2, [x20, #1, mul vl]\n"
            "2:\n"
            // Four independent load banks span the full remaining reduction.
            "ldr z0, [x0, #0, mul vl]\n"
            "ldr z1, [x0, #1, mul vl]\n"
            "ldr z2, [x1, #0, mul vl]\n"
            "ldr z3, [x1, #64, mul vl]\n"
            "ldr z4, [x0, #2, mul vl]\n"
            "ldr z5, [x0, #3, mul vl]\n"
            "ldr z6, [x1, #1, mul vl]\n"
            "ldr z7, [x1, #65, mul vl]\n"
            "ldr z16, [x0, #4, mul vl]\n"
            "ldr z17, [x0, #5, mul vl]\n"
            "ldr z18, [x1, #2, mul vl]\n"
            "ldr z19, [x1, #66, mul vl]\n"
            "ldr z20, [x0, #6, mul vl]\n"
            "ldr z21, [x0, #7, mul vl]\n"
            "ldr z22, [x1, #3, mul vl]\n"
            "ldr z23, [x1, #67, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #8, mul vl]\n"
            "ldr z1, [x0, #9, mul vl]\n"
            "ldr z2, [x1, #4, mul vl]\n"
            "ldr z3, [x1, #68, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #10, mul vl]\n"
            "ldr z5, [x0, #11, mul vl]\n"
            "ldr z6, [x1, #5, mul vl]\n"
            "ldr z7, [x1, #69, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #12, mul vl]\n"
            "ldr z17, [x0, #13, mul vl]\n"
            "ldr z18, [x1, #6, mul vl]\n"
            "ldr z19, [x1, #70, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #14, mul vl]\n"
            "ldr z21, [x0, #15, mul vl]\n"
            "ldr z22, [x1, #7, mul vl]\n"
            "ldr z23, [x1, #71, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #16, mul vl]\n"
            "ldr z1, [x0, #17, mul vl]\n"
            "ldr z2, [x1, #8, mul vl]\n"
            "ldr z3, [x1, #72, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #18, mul vl]\n"
            "ldr z5, [x0, #19, mul vl]\n"
            "ldr z6, [x1, #9, mul vl]\n"
            "ldr z7, [x1, #73, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #20, mul vl]\n"
            "ldr z17, [x0, #21, mul vl]\n"
            "ldr z18, [x1, #10, mul vl]\n"
            "ldr z19, [x1, #74, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #22, mul vl]\n"
            "ldr z21, [x0, #23, mul vl]\n"
            "ldr z22, [x1, #11, mul vl]\n"
            "ldr z23, [x1, #75, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #24, mul vl]\n"
            "ldr z1, [x0, #25, mul vl]\n"
            "ldr z2, [x1, #12, mul vl]\n"
            "ldr z3, [x1, #76, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #26, mul vl]\n"
            "ldr z5, [x0, #27, mul vl]\n"
            "ldr z6, [x1, #13, mul vl]\n"
            "ldr z7, [x1, #77, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #28, mul vl]\n"
            "ldr z17, [x0, #29, mul vl]\n"
            "ldr z18, [x1, #14, mul vl]\n"
            "ldr z19, [x1, #78, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #30, mul vl]\n"
            "ldr z21, [x0, #31, mul vl]\n"
            "ldr z22, [x1, #15, mul vl]\n"
            "ldr z23, [x1, #79, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #32, mul vl]\n"
            "ldr z1, [x0, #33, mul vl]\n"
            "ldr z2, [x1, #16, mul vl]\n"
            "ldr z3, [x1, #80, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #34, mul vl]\n"
            "ldr z5, [x0, #35, mul vl]\n"
            "ldr z6, [x1, #17, mul vl]\n"
            "ldr z7, [x1, #81, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #36, mul vl]\n"
            "ldr z17, [x0, #37, mul vl]\n"
            "ldr z18, [x1, #18, mul vl]\n"
            "ldr z19, [x1, #82, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #38, mul vl]\n"
            "ldr z21, [x0, #39, mul vl]\n"
            "ldr z22, [x1, #19, mul vl]\n"
            "ldr z23, [x1, #83, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #40, mul vl]\n"
            "ldr z1, [x0, #41, mul vl]\n"
            "ldr z2, [x1, #20, mul vl]\n"
            "ldr z3, [x1, #84, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #42, mul vl]\n"
            "ldr z5, [x0, #43, mul vl]\n"
            "ldr z6, [x1, #21, mul vl]\n"
            "ldr z7, [x1, #85, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #44, mul vl]\n"
            "ldr z17, [x0, #45, mul vl]\n"
            "ldr z18, [x1, #22, mul vl]\n"
            "ldr z19, [x1, #86, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #46, mul vl]\n"
            "ldr z21, [x0, #47, mul vl]\n"
            "ldr z22, [x1, #23, mul vl]\n"
            "ldr z23, [x1, #87, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #48, mul vl]\n"
            "ldr z1, [x0, #49, mul vl]\n"
            "ldr z2, [x1, #24, mul vl]\n"
            "ldr z3, [x1, #88, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #50, mul vl]\n"
            "ldr z5, [x0, #51, mul vl]\n"
            "ldr z6, [x1, #25, mul vl]\n"
            "ldr z7, [x1, #89, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #52, mul vl]\n"
            "ldr z17, [x0, #53, mul vl]\n"
            "ldr z18, [x1, #26, mul vl]\n"
            "ldr z19, [x1, #90, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #54, mul vl]\n"
            "ldr z21, [x0, #55, mul vl]\n"
            "ldr z22, [x1, #27, mul vl]\n"
            "ldr z23, [x1, #91, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #56, mul vl]\n"
            "ldr z1, [x0, #57, mul vl]\n"
            "ldr z2, [x1, #28, mul vl]\n"
            "ldr z3, [x1, #92, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #58, mul vl]\n"
            "ldr z5, [x0, #59, mul vl]\n"
            "ldr z6, [x1, #29, mul vl]\n"
            "ldr z7, [x1, #93, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #60, mul vl]\n"
            "ldr z17, [x0, #61, mul vl]\n"
            "ldr z18, [x1, #30, mul vl]\n"
            "ldr z19, [x1, #94, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #62, mul vl]\n"
            "ldr z21, [x0, #63, mul vl]\n"
            "ldr z22, [x1, #31, mul vl]\n"
            "ldr z23, [x1, #95, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #64, mul vl]\n"
            "ldr z1, [x0, #65, mul vl]\n"
            "ldr z2, [x1, #32, mul vl]\n"
            "ldr z3, [x1, #96, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #66, mul vl]\n"
            "ldr z5, [x0, #67, mul vl]\n"
            "ldr z6, [x1, #33, mul vl]\n"
            "ldr z7, [x1, #97, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #68, mul vl]\n"
            "ldr z17, [x0, #69, mul vl]\n"
            "ldr z18, [x1, #34, mul vl]\n"
            "ldr z19, [x1, #98, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #70, mul vl]\n"
            "ldr z21, [x0, #71, mul vl]\n"
            "ldr z22, [x1, #35, mul vl]\n"
            "ldr z23, [x1, #99, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #72, mul vl]\n"
            "ldr z1, [x0, #73, mul vl]\n"
            "ldr z2, [x1, #36, mul vl]\n"
            "ldr z3, [x1, #100, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #74, mul vl]\n"
            "ldr z5, [x0, #75, mul vl]\n"
            "ldr z6, [x1, #37, mul vl]\n"
            "ldr z7, [x1, #101, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #76, mul vl]\n"
            "ldr z17, [x0, #77, mul vl]\n"
            "ldr z18, [x1, #38, mul vl]\n"
            "ldr z19, [x1, #102, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #78, mul vl]\n"
            "ldr z21, [x0, #79, mul vl]\n"
            "ldr z22, [x1, #39, mul vl]\n"
            "ldr z23, [x1, #103, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #80, mul vl]\n"
            "ldr z1, [x0, #81, mul vl]\n"
            "ldr z2, [x1, #40, mul vl]\n"
            "ldr z3, [x1, #104, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #82, mul vl]\n"
            "ldr z5, [x0, #83, mul vl]\n"
            "ldr z6, [x1, #41, mul vl]\n"
            "ldr z7, [x1, #105, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #84, mul vl]\n"
            "ldr z17, [x0, #85, mul vl]\n"
            "ldr z18, [x1, #42, mul vl]\n"
            "ldr z19, [x1, #106, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #86, mul vl]\n"
            "ldr z21, [x0, #87, mul vl]\n"
            "ldr z22, [x1, #43, mul vl]\n"
            "ldr z23, [x1, #107, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #88, mul vl]\n"
            "ldr z1, [x0, #89, mul vl]\n"
            "ldr z2, [x1, #44, mul vl]\n"
            "ldr z3, [x1, #108, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #90, mul vl]\n"
            "ldr z5, [x0, #91, mul vl]\n"
            "ldr z6, [x1, #45, mul vl]\n"
            "ldr z7, [x1, #109, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #92, mul vl]\n"
            "ldr z17, [x0, #93, mul vl]\n"
            "ldr z18, [x1, #46, mul vl]\n"
            "ldr z19, [x1, #110, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #94, mul vl]\n"
            "ldr z21, [x0, #95, mul vl]\n"
            "ldr z22, [x1, #47, mul vl]\n"
            "ldr z23, [x1, #111, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #96, mul vl]\n"
            "ldr z1, [x0, #97, mul vl]\n"
            "ldr z2, [x1, #48, mul vl]\n"
            "ldr z3, [x1, #112, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #98, mul vl]\n"
            "ldr z5, [x0, #99, mul vl]\n"
            "ldr z6, [x1, #49, mul vl]\n"
            "ldr z7, [x1, #113, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #100, mul vl]\n"
            "ldr z17, [x0, #101, mul vl]\n"
            "ldr z18, [x1, #50, mul vl]\n"
            "ldr z19, [x1, #114, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #102, mul vl]\n"
            "ldr z21, [x0, #103, mul vl]\n"
            "ldr z22, [x1, #51, mul vl]\n"
            "ldr z23, [x1, #115, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #104, mul vl]\n"
            "ldr z1, [x0, #105, mul vl]\n"
            "ldr z2, [x1, #52, mul vl]\n"
            "ldr z3, [x1, #116, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #106, mul vl]\n"
            "ldr z5, [x0, #107, mul vl]\n"
            "ldr z6, [x1, #53, mul vl]\n"
            "ldr z7, [x1, #117, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #108, mul vl]\n"
            "ldr z17, [x0, #109, mul vl]\n"
            "ldr z18, [x1, #54, mul vl]\n"
            "ldr z19, [x1, #118, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #110, mul vl]\n"
            "ldr z21, [x0, #111, mul vl]\n"
            "ldr z22, [x1, #55, mul vl]\n"
            "ldr z23, [x1, #119, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #112, mul vl]\n"
            "ldr z1, [x0, #113, mul vl]\n"
            "ldr z2, [x1, #56, mul vl]\n"
            "ldr z3, [x1, #120, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #114, mul vl]\n"
            "ldr z5, [x0, #115, mul vl]\n"
            "ldr z6, [x1, #57, mul vl]\n"
            "ldr z7, [x1, #121, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #116, mul vl]\n"
            "ldr z17, [x0, #117, mul vl]\n"
            "ldr z18, [x1, #58, mul vl]\n"
            "ldr z19, [x1, #122, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #118, mul vl]\n"
            "ldr z21, [x0, #119, mul vl]\n"
            "ldr z22, [x1, #59, mul vl]\n"
            "ldr z23, [x1, #123, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "mov x3, x2\n"
            "mov w12, #0\n"
            "dup z8.s, #0\n"
            "dup z9.s, #0\n"
            "dup z10.s, #0\n"
            "dup z11.s, #0\n"
            "4:\n"
            // Read the next row into the alternate Z bank while applying
            // ReLU to this row; preserve every accumulator's row order.
            "ld1rqw {z0.s}, p0/z, [x3]\n"
            "ld1rqw {z1.s}, p0/z, [x3, #64]\n"
            "mova z16.s, p0/m, za0h.s[w12, 0]\n"
            "mova z17.s, p0/m, za1h.s[w12, 0]\n"
            "mova z18.s, p0/m, za2h.s[w12, 0]\n"
            "mova z19.s, p0/m, za3h.s[w12, 0]\n"
            "mova z20.s, p0/m, za0h.s[w12, 1]\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "mova z21.s, p0/m, za1h.s[w12, 1]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "mova z22.s, p0/m, za2h.s[w12, 1]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "mova z23.s, p0/m, za3h.s[w12, 1]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z8.s, z16.s, z0.s[0]\n"
            "fmla z9.s, z17.s, z1.s[0]\n"
            "fmla z10.s, z18.s, z0.s[0]\n"
            "fmla z11.s, z19.s, z1.s[0]\n"
            "mova z16.s, p0/m, za0h.s[w12, 2]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "mova z17.s, p0/m, za1h.s[w12, 2]\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "mova z18.s, p0/m, za2h.s[w12, 2]\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "mova z19.s, p0/m, za3h.s[w12, 2]\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z8.s, z20.s, z0.s[1]\n"
            "fmla z9.s, z21.s, z1.s[1]\n"
            "fmla z10.s, z22.s, z0.s[1]\n"
            "fmla z11.s, z23.s, z1.s[1]\n"
            "mova z20.s, p0/m, za0h.s[w12, 3]\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "mova z21.s, p0/m, za1h.s[w12, 3]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "mova z22.s, p0/m, za2h.s[w12, 3]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "mova z23.s, p0/m, za3h.s[w12, 3]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z8.s, z16.s, z0.s[2]\n"
            "fmla z9.s, z17.s, z1.s[2]\n"
            "fmla z10.s, z18.s, z0.s[2]\n"
            "fmla z11.s, z19.s, z1.s[2]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z8.s, z20.s, z0.s[3]\n"
            "fmla z9.s, z21.s, z1.s[3]\n"
            "fmla z10.s, z22.s, z0.s[3]\n"
            "fmla z11.s, z23.s, z1.s[3]\n"
            "add w12, w12, #4\n"
            "add x3, x3, #16\n"
            "cmp w12, #12\n"
            "b.ne 4b\n"
            "ld1rqw {z4.s}, p0/z, [x3]\n"
            "ld1rqw {z5.s}, p0/z, [x3, #64]\n"
            "mova z16.s, p0/m, za0h.s[w12, 0]\n"
            "mova z17.s, p0/m, za1h.s[w12, 0]\n"
            "mova z18.s, p0/m, za2h.s[w12, 0]\n"
            "mova z19.s, p0/m, za3h.s[w12, 0]\n"
            "mova z20.s, p0/m, za0h.s[w12, 1]\n"
            "mova z21.s, p0/m, za1h.s[w12, 1]\n"
            "mova z22.s, p0/m, za2h.s[w12, 1]\n"
            "mova z23.s, p0/m, za3h.s[w12, 1]\n"
            "mova z24.s, p0/m, za0h.s[w12, 2]\n"
            "mova z25.s, p0/m, za1h.s[w12, 2]\n"
            "mova z26.s, p0/m, za2h.s[w12, 2]\n"
            "mova z27.s, p0/m, za3h.s[w12, 2]\n"
            "mova z28.s, p0/m, za0h.s[w12, 3]\n"
            "mova z29.s, p0/m, za1h.s[w12, 3]\n"
            "mova z30.s, p0/m, za2h.s[w12, 3]\n"
            "mova z31.s, p0/m, za3h.s[w12, 3]\n"
            "ldr x20, [%[tasks], #24]\n"
            "ldp x21, x22, [%[tasks], #32]\n"
            "mov x23, #1\n"
            "add %[tasks], %[tasks], #48\n"
            "subs %[count], %[count], #1\n"
            "b.ne 1b\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "fmla z8.s, z16.s, z4.s[0]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "fmla z9.s, z17.s, z5.s[0]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "fmla z10.s, z18.s, z4.s[0]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z11.s, z19.s, z5.s[0]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmla z8.s, z20.s, z4.s[1]\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmla z9.s, z21.s, z5.s[1]\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmla z10.s, z22.s, z4.s[1]\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z11.s, z23.s, z5.s[1]\n"
            "fmax z24.s, p0/m, z24.s, #0.0\n"
            "fmla z8.s, z24.s, z4.s[2]\n"
            "fmax z25.s, p0/m, z25.s, #0.0\n"
            "fmla z9.s, z25.s, z5.s[2]\n"
            "fmax z26.s, p0/m, z26.s, #0.0\n"
            "fmla z10.s, z26.s, z4.s[2]\n"
            "fmax z27.s, p0/m, z27.s, #0.0\n"
            "fmla z11.s, z27.s, z5.s[2]\n"
            "fmax z28.s, p0/m, z28.s, #0.0\n"
            "fmla z8.s, z28.s, z4.s[3]\n"
            "fmax z29.s, p0/m, z29.s, #0.0\n"
            "fmla z9.s, z29.s, z5.s[3]\n"
            "fmax z30.s, p0/m, z30.s, #0.0\n"
            "fmla z10.s, z30.s, z4.s[3]\n"
            "fmax z31.s, p0/m, z31.s, #0.0\n"
            "fmla z11.s, z31.s, z5.s[3]\n"
            "fadd z14.s, z8.s, z9.s\n"
            "fadd z15.s, z10.s, z11.s\n"
            "whilelt p2.s, xzr, x22\n"
            "whilelt p3.s, xzr, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z14.s}, p2, [x20]\n"
            "mov x10, #16\n"
            "whilelt p2.s, x10, x22\n"
            "whilelt p3.s, x10, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z15.s}, p2, [x20, #1, mul vl]\n"
            : [tasks] "+&r"(ptr), [count] "+&r"(count)
            :
            : "x0", "x1", "x2", "x3", "x9", "x10", "x12", "x20", "x21", "x22", "x23",
              "p0", "p2", "p3", "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31", "za", "cc", "memory");
    }
}

// Shared-ZA copy of the original H32 leaf; its complete body and inline
// assembly are deliberately identical to the frozen v30 implementation.
template <bool ScratchOutput = false>
__attribute__((noinline, aligned(256))) inline void
sme_logits_tiles_queries32_wide_shared(
    const bfloat16_t *__restrict packed_q,
    const uint32_t *__restrict k_pair,
    const float *__restrict weights,
    float *__restrict output,
    int64_t seq_len,
    int64_t seq_len_kv,
    const int64_t *__restrict begin_data,
    const int64_t *__restrict end_data,
    int64_t block_begin,
    int64_t block_token_count,
    int64_t output_row_stride = 0,
    int64_t output_token_origin = 0
    ) __arm_streaming __arm_inout("za")
{
    struct Task {
        const bfloat16_t *q;
        const uint32_t *k;
        const float *w;
        float *out;
        int64_t lo,hi;
    };
    static_assert(sizeof(Task)==48);
    // The real caller supplies at most 32 queries. Retain a bounded path
    // for direct diagnostic calls with larger query counts as well.
    for(int64_t qb=0;qb<seq_len;qb+=32) {
        Task tasks[128]; int64_t count=0;
        for(int64_t query=qb;query<std::min(qb+32,seq_len);++query) {
            const int64_t begin=std::max(begin_data[query],int64_t{0});
            const int64_t end=std::min(end_data[query],seq_len_kv);
            for(int part=0;part<4;++part) {
                const int64_t first=block_begin+part*32;
                const int64_t last=std::min(first+32,block_begin+block_token_count);
                const int64_t lo=std::max(begin,first), hi=std::min(end,last);
                if(lo>=hi) continue;
                tasks[count++]={packed_q+query*32*kDim,k_pair+part*2048,
                    weights+query*32,
                    output + query * (ScratchOutput ? output_row_stride : seq_len_kv)
                        + (first - (ScratchOutput ? output_token_origin : 0)),
                    lo-first,hi-first};
            }
        }
        if(!count) continue;
        const Task *ptr=tasks;
        asm volatile(
            "ptrue p0.b\n"
            "mov x23, #0\n"
            "dup z4.s, #0\n"
            "dup z5.s, #0\n"
            "dup z8.s, #0\n"
            "dup z9.s, #0\n"
            "dup z10.s, #0\n"
            "dup z11.s, #0\n"
            "dup z16.s, #0\n"
            "dup z17.s, #0\n"
            "dup z18.s, #0\n"
            "dup z19.s, #0\n"
            "dup z20.s, #0\n"
            "dup z21.s, #0\n"
            "dup z22.s, #0\n"
            "dup z23.s, #0\n"
            "dup z24.s, #0\n"
            "dup z25.s, #0\n"
            "dup z26.s, #0\n"
            "dup z27.s, #0\n"
            "dup z28.s, #0\n"
            "dup z29.s, #0\n"
            "dup z30.s, #0\n"
            "dup z31.s, #0\n"
            "1:\n"
            "ldp x0, x1, [%[tasks]]\n"
            "ldr x2, [%[tasks], #16]\n"
            "zero {za}\n"
            "ldr z0, [x0, #0, mul vl]\n"
            "ldr z1, [x0, #1, mul vl]\n"
            "ldr z2, [x1, #0, mul vl]\n"
            "ldr z3, [x1, #64, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "fmla z8.s, z16.s, z4.s[0]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "fmla z9.s, z17.s, z5.s[0]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "fmla z10.s, z18.s, z4.s[0]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z11.s, z19.s, z5.s[0]\n"
            "ldr z0, [x0, #2, mul vl]\n"
            "ldr z1, [x0, #3, mul vl]\n"
            "ldr z2, [x1, #1, mul vl]\n"
            "ldr z3, [x1, #65, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmla z8.s, z20.s, z4.s[1]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmla z9.s, z21.s, z5.s[1]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmla z10.s, z22.s, z4.s[1]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z11.s, z23.s, z5.s[1]\n"
            "ldr z0, [x0, #4, mul vl]\n"
            "ldr z1, [x0, #5, mul vl]\n"
            "ldr z2, [x1, #2, mul vl]\n"
            "ldr z3, [x1, #66, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z24.s, p0/m, z24.s, #0.0\n"
            "fmla z8.s, z24.s, z4.s[2]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z25.s, p0/m, z25.s, #0.0\n"
            "fmla z9.s, z25.s, z5.s[2]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z26.s, p0/m, z26.s, #0.0\n"
            "fmla z10.s, z26.s, z4.s[2]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z27.s, p0/m, z27.s, #0.0\n"
            "fmla z11.s, z27.s, z5.s[2]\n"
            "ldr z0, [x0, #6, mul vl]\n"
            "ldr z1, [x0, #7, mul vl]\n"
            "ldr z2, [x1, #3, mul vl]\n"
            "ldr z3, [x1, #67, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z28.s, p0/m, z28.s, #0.0\n"
            "fmla z8.s, z28.s, z4.s[3]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z29.s, p0/m, z29.s, #0.0\n"
            "fmla z9.s, z29.s, z5.s[3]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z30.s, p0/m, z30.s, #0.0\n"
            "fmla z10.s, z30.s, z4.s[3]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z31.s, p0/m, z31.s, #0.0\n"
            "fmla z11.s, z31.s, z5.s[3]\n"
            "addvl x0, x0, #8\n"
            "addvl x1, x1, #4\n"
            "cbz x23, 2f\n"
            "fadd z14.s, z8.s, z9.s\n"
            "fadd z15.s, z10.s, z11.s\n"
            "whilelt p2.s, xzr, x22\n"
            "whilelt p3.s, xzr, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z14.s}, p2, [x20]\n"
            "mov x10, #16\n"
            "whilelt p2.s, x10, x22\n"
            "whilelt p3.s, x10, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z15.s}, p2, [x20, #1, mul vl]\n"
            "2:\n"
            // Four independent load banks span the full remaining reduction.
            "ldr z0, [x0, #0, mul vl]\n"
            "ldr z1, [x0, #1, mul vl]\n"
            "ldr z2, [x1, #0, mul vl]\n"
            "ldr z3, [x1, #64, mul vl]\n"
            "ldr z4, [x0, #2, mul vl]\n"
            "ldr z5, [x0, #3, mul vl]\n"
            "ldr z6, [x1, #1, mul vl]\n"
            "ldr z7, [x1, #65, mul vl]\n"
            "ldr z16, [x0, #4, mul vl]\n"
            "ldr z17, [x0, #5, mul vl]\n"
            "ldr z18, [x1, #2, mul vl]\n"
            "ldr z19, [x1, #66, mul vl]\n"
            "ldr z20, [x0, #6, mul vl]\n"
            "ldr z21, [x0, #7, mul vl]\n"
            "ldr z22, [x1, #3, mul vl]\n"
            "ldr z23, [x1, #67, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #8, mul vl]\n"
            "ldr z1, [x0, #9, mul vl]\n"
            "ldr z2, [x1, #4, mul vl]\n"
            "ldr z3, [x1, #68, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #10, mul vl]\n"
            "ldr z5, [x0, #11, mul vl]\n"
            "ldr z6, [x1, #5, mul vl]\n"
            "ldr z7, [x1, #69, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #12, mul vl]\n"
            "ldr z17, [x0, #13, mul vl]\n"
            "ldr z18, [x1, #6, mul vl]\n"
            "ldr z19, [x1, #70, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #14, mul vl]\n"
            "ldr z21, [x0, #15, mul vl]\n"
            "ldr z22, [x1, #7, mul vl]\n"
            "ldr z23, [x1, #71, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #16, mul vl]\n"
            "ldr z1, [x0, #17, mul vl]\n"
            "ldr z2, [x1, #8, mul vl]\n"
            "ldr z3, [x1, #72, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #18, mul vl]\n"
            "ldr z5, [x0, #19, mul vl]\n"
            "ldr z6, [x1, #9, mul vl]\n"
            "ldr z7, [x1, #73, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #20, mul vl]\n"
            "ldr z17, [x0, #21, mul vl]\n"
            "ldr z18, [x1, #10, mul vl]\n"
            "ldr z19, [x1, #74, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #22, mul vl]\n"
            "ldr z21, [x0, #23, mul vl]\n"
            "ldr z22, [x1, #11, mul vl]\n"
            "ldr z23, [x1, #75, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #24, mul vl]\n"
            "ldr z1, [x0, #25, mul vl]\n"
            "ldr z2, [x1, #12, mul vl]\n"
            "ldr z3, [x1, #76, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #26, mul vl]\n"
            "ldr z5, [x0, #27, mul vl]\n"
            "ldr z6, [x1, #13, mul vl]\n"
            "ldr z7, [x1, #77, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #28, mul vl]\n"
            "ldr z17, [x0, #29, mul vl]\n"
            "ldr z18, [x1, #14, mul vl]\n"
            "ldr z19, [x1, #78, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #30, mul vl]\n"
            "ldr z21, [x0, #31, mul vl]\n"
            "ldr z22, [x1, #15, mul vl]\n"
            "ldr z23, [x1, #79, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #32, mul vl]\n"
            "ldr z1, [x0, #33, mul vl]\n"
            "ldr z2, [x1, #16, mul vl]\n"
            "ldr z3, [x1, #80, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #34, mul vl]\n"
            "ldr z5, [x0, #35, mul vl]\n"
            "ldr z6, [x1, #17, mul vl]\n"
            "ldr z7, [x1, #81, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #36, mul vl]\n"
            "ldr z17, [x0, #37, mul vl]\n"
            "ldr z18, [x1, #18, mul vl]\n"
            "ldr z19, [x1, #82, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #38, mul vl]\n"
            "ldr z21, [x0, #39, mul vl]\n"
            "ldr z22, [x1, #19, mul vl]\n"
            "ldr z23, [x1, #83, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #40, mul vl]\n"
            "ldr z1, [x0, #41, mul vl]\n"
            "ldr z2, [x1, #20, mul vl]\n"
            "ldr z3, [x1, #84, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #42, mul vl]\n"
            "ldr z5, [x0, #43, mul vl]\n"
            "ldr z6, [x1, #21, mul vl]\n"
            "ldr z7, [x1, #85, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #44, mul vl]\n"
            "ldr z17, [x0, #45, mul vl]\n"
            "ldr z18, [x1, #22, mul vl]\n"
            "ldr z19, [x1, #86, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #46, mul vl]\n"
            "ldr z21, [x0, #47, mul vl]\n"
            "ldr z22, [x1, #23, mul vl]\n"
            "ldr z23, [x1, #87, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #48, mul vl]\n"
            "ldr z1, [x0, #49, mul vl]\n"
            "ldr z2, [x1, #24, mul vl]\n"
            "ldr z3, [x1, #88, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #50, mul vl]\n"
            "ldr z5, [x0, #51, mul vl]\n"
            "ldr z6, [x1, #25, mul vl]\n"
            "ldr z7, [x1, #89, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #52, mul vl]\n"
            "ldr z17, [x0, #53, mul vl]\n"
            "ldr z18, [x1, #26, mul vl]\n"
            "ldr z19, [x1, #90, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #54, mul vl]\n"
            "ldr z21, [x0, #55, mul vl]\n"
            "ldr z22, [x1, #27, mul vl]\n"
            "ldr z23, [x1, #91, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #56, mul vl]\n"
            "ldr z1, [x0, #57, mul vl]\n"
            "ldr z2, [x1, #28, mul vl]\n"
            "ldr z3, [x1, #92, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #58, mul vl]\n"
            "ldr z5, [x0, #59, mul vl]\n"
            "ldr z6, [x1, #29, mul vl]\n"
            "ldr z7, [x1, #93, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #60, mul vl]\n"
            "ldr z17, [x0, #61, mul vl]\n"
            "ldr z18, [x1, #30, mul vl]\n"
            "ldr z19, [x1, #94, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #62, mul vl]\n"
            "ldr z21, [x0, #63, mul vl]\n"
            "ldr z22, [x1, #31, mul vl]\n"
            "ldr z23, [x1, #95, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #64, mul vl]\n"
            "ldr z1, [x0, #65, mul vl]\n"
            "ldr z2, [x1, #32, mul vl]\n"
            "ldr z3, [x1, #96, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #66, mul vl]\n"
            "ldr z5, [x0, #67, mul vl]\n"
            "ldr z6, [x1, #33, mul vl]\n"
            "ldr z7, [x1, #97, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #68, mul vl]\n"
            "ldr z17, [x0, #69, mul vl]\n"
            "ldr z18, [x1, #34, mul vl]\n"
            "ldr z19, [x1, #98, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #70, mul vl]\n"
            "ldr z21, [x0, #71, mul vl]\n"
            "ldr z22, [x1, #35, mul vl]\n"
            "ldr z23, [x1, #99, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #72, mul vl]\n"
            "ldr z1, [x0, #73, mul vl]\n"
            "ldr z2, [x1, #36, mul vl]\n"
            "ldr z3, [x1, #100, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #74, mul vl]\n"
            "ldr z5, [x0, #75, mul vl]\n"
            "ldr z6, [x1, #37, mul vl]\n"
            "ldr z7, [x1, #101, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #76, mul vl]\n"
            "ldr z17, [x0, #77, mul vl]\n"
            "ldr z18, [x1, #38, mul vl]\n"
            "ldr z19, [x1, #102, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #78, mul vl]\n"
            "ldr z21, [x0, #79, mul vl]\n"
            "ldr z22, [x1, #39, mul vl]\n"
            "ldr z23, [x1, #103, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #80, mul vl]\n"
            "ldr z1, [x0, #81, mul vl]\n"
            "ldr z2, [x1, #40, mul vl]\n"
            "ldr z3, [x1, #104, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #82, mul vl]\n"
            "ldr z5, [x0, #83, mul vl]\n"
            "ldr z6, [x1, #41, mul vl]\n"
            "ldr z7, [x1, #105, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #84, mul vl]\n"
            "ldr z17, [x0, #85, mul vl]\n"
            "ldr z18, [x1, #42, mul vl]\n"
            "ldr z19, [x1, #106, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #86, mul vl]\n"
            "ldr z21, [x0, #87, mul vl]\n"
            "ldr z22, [x1, #43, mul vl]\n"
            "ldr z23, [x1, #107, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #88, mul vl]\n"
            "ldr z1, [x0, #89, mul vl]\n"
            "ldr z2, [x1, #44, mul vl]\n"
            "ldr z3, [x1, #108, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #90, mul vl]\n"
            "ldr z5, [x0, #91, mul vl]\n"
            "ldr z6, [x1, #45, mul vl]\n"
            "ldr z7, [x1, #109, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #92, mul vl]\n"
            "ldr z17, [x0, #93, mul vl]\n"
            "ldr z18, [x1, #46, mul vl]\n"
            "ldr z19, [x1, #110, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #94, mul vl]\n"
            "ldr z21, [x0, #95, mul vl]\n"
            "ldr z22, [x1, #47, mul vl]\n"
            "ldr z23, [x1, #111, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #96, mul vl]\n"
            "ldr z1, [x0, #97, mul vl]\n"
            "ldr z2, [x1, #48, mul vl]\n"
            "ldr z3, [x1, #112, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #98, mul vl]\n"
            "ldr z5, [x0, #99, mul vl]\n"
            "ldr z6, [x1, #49, mul vl]\n"
            "ldr z7, [x1, #113, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #100, mul vl]\n"
            "ldr z17, [x0, #101, mul vl]\n"
            "ldr z18, [x1, #50, mul vl]\n"
            "ldr z19, [x1, #114, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #102, mul vl]\n"
            "ldr z21, [x0, #103, mul vl]\n"
            "ldr z22, [x1, #51, mul vl]\n"
            "ldr z23, [x1, #115, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #104, mul vl]\n"
            "ldr z1, [x0, #105, mul vl]\n"
            "ldr z2, [x1, #52, mul vl]\n"
            "ldr z3, [x1, #116, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #106, mul vl]\n"
            "ldr z5, [x0, #107, mul vl]\n"
            "ldr z6, [x1, #53, mul vl]\n"
            "ldr z7, [x1, #117, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #108, mul vl]\n"
            "ldr z17, [x0, #109, mul vl]\n"
            "ldr z18, [x1, #54, mul vl]\n"
            "ldr z19, [x1, #118, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #110, mul vl]\n"
            "ldr z21, [x0, #111, mul vl]\n"
            "ldr z22, [x1, #55, mul vl]\n"
            "ldr z23, [x1, #119, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #112, mul vl]\n"
            "ldr z1, [x0, #113, mul vl]\n"
            "ldr z2, [x1, #56, mul vl]\n"
            "ldr z3, [x1, #120, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #114, mul vl]\n"
            "ldr z5, [x0, #115, mul vl]\n"
            "ldr z6, [x1, #57, mul vl]\n"
            "ldr z7, [x1, #121, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #116, mul vl]\n"
            "ldr z17, [x0, #117, mul vl]\n"
            "ldr z18, [x1, #58, mul vl]\n"
            "ldr z19, [x1, #122, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #118, mul vl]\n"
            "ldr z21, [x0, #119, mul vl]\n"
            "ldr z22, [x1, #59, mul vl]\n"
            "ldr z23, [x1, #123, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "mov x3, x2\n"
            "mov w12, #0\n"
            "dup z8.s, #0\n"
            "dup z9.s, #0\n"
            "dup z10.s, #0\n"
            "dup z11.s, #0\n"
            "4:\n"
            // Read the next row into the alternate Z bank while applying
            // ReLU to this row; preserve every accumulator's row order.
            "ld1rqw {z0.s}, p0/z, [x3]\n"
            "ld1rqw {z1.s}, p0/z, [x3, #64]\n"
            "mova z16.s, p0/m, za0h.s[w12, 0]\n"
            "mova z17.s, p0/m, za1h.s[w12, 0]\n"
            "mova z18.s, p0/m, za2h.s[w12, 0]\n"
            "mova z19.s, p0/m, za3h.s[w12, 0]\n"
            "mova z20.s, p0/m, za0h.s[w12, 1]\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "mova z21.s, p0/m, za1h.s[w12, 1]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "mova z22.s, p0/m, za2h.s[w12, 1]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "mova z23.s, p0/m, za3h.s[w12, 1]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z8.s, z16.s, z0.s[0]\n"
            "fmla z9.s, z17.s, z1.s[0]\n"
            "fmla z10.s, z18.s, z0.s[0]\n"
            "fmla z11.s, z19.s, z1.s[0]\n"
            "mova z16.s, p0/m, za0h.s[w12, 2]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "mova z17.s, p0/m, za1h.s[w12, 2]\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "mova z18.s, p0/m, za2h.s[w12, 2]\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "mova z19.s, p0/m, za3h.s[w12, 2]\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z8.s, z20.s, z0.s[1]\n"
            "fmla z9.s, z21.s, z1.s[1]\n"
            "fmla z10.s, z22.s, z0.s[1]\n"
            "fmla z11.s, z23.s, z1.s[1]\n"
            "mova z20.s, p0/m, za0h.s[w12, 3]\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "mova z21.s, p0/m, za1h.s[w12, 3]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "mova z22.s, p0/m, za2h.s[w12, 3]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "mova z23.s, p0/m, za3h.s[w12, 3]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z8.s, z16.s, z0.s[2]\n"
            "fmla z9.s, z17.s, z1.s[2]\n"
            "fmla z10.s, z18.s, z0.s[2]\n"
            "fmla z11.s, z19.s, z1.s[2]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z8.s, z20.s, z0.s[3]\n"
            "fmla z9.s, z21.s, z1.s[3]\n"
            "fmla z10.s, z22.s, z0.s[3]\n"
            "fmla z11.s, z23.s, z1.s[3]\n"
            "add w12, w12, #4\n"
            "add x3, x3, #16\n"
            "cmp w12, #12\n"
            "b.ne 4b\n"
            "ld1rqw {z4.s}, p0/z, [x3]\n"
            "ld1rqw {z5.s}, p0/z, [x3, #64]\n"
            "mova z16.s, p0/m, za0h.s[w12, 0]\n"
            "mova z17.s, p0/m, za1h.s[w12, 0]\n"
            "mova z18.s, p0/m, za2h.s[w12, 0]\n"
            "mova z19.s, p0/m, za3h.s[w12, 0]\n"
            "mova z20.s, p0/m, za0h.s[w12, 1]\n"
            "mova z21.s, p0/m, za1h.s[w12, 1]\n"
            "mova z22.s, p0/m, za2h.s[w12, 1]\n"
            "mova z23.s, p0/m, za3h.s[w12, 1]\n"
            "mova z24.s, p0/m, za0h.s[w12, 2]\n"
            "mova z25.s, p0/m, za1h.s[w12, 2]\n"
            "mova z26.s, p0/m, za2h.s[w12, 2]\n"
            "mova z27.s, p0/m, za3h.s[w12, 2]\n"
            "mova z28.s, p0/m, za0h.s[w12, 3]\n"
            "mova z29.s, p0/m, za1h.s[w12, 3]\n"
            "mova z30.s, p0/m, za2h.s[w12, 3]\n"
            "mova z31.s, p0/m, za3h.s[w12, 3]\n"
            "ldr x20, [%[tasks], #24]\n"
            "ldp x21, x22, [%[tasks], #32]\n"
            "mov x23, #1\n"
            "add %[tasks], %[tasks], #48\n"
            "subs %[count], %[count], #1\n"
            "b.ne 1b\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "fmla z8.s, z16.s, z4.s[0]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "fmla z9.s, z17.s, z5.s[0]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "fmla z10.s, z18.s, z4.s[0]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z11.s, z19.s, z5.s[0]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmla z8.s, z20.s, z4.s[1]\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmla z9.s, z21.s, z5.s[1]\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmla z10.s, z22.s, z4.s[1]\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z11.s, z23.s, z5.s[1]\n"
            "fmax z24.s, p0/m, z24.s, #0.0\n"
            "fmla z8.s, z24.s, z4.s[2]\n"
            "fmax z25.s, p0/m, z25.s, #0.0\n"
            "fmla z9.s, z25.s, z5.s[2]\n"
            "fmax z26.s, p0/m, z26.s, #0.0\n"
            "fmla z10.s, z26.s, z4.s[2]\n"
            "fmax z27.s, p0/m, z27.s, #0.0\n"
            "fmla z11.s, z27.s, z5.s[2]\n"
            "fmax z28.s, p0/m, z28.s, #0.0\n"
            "fmla z8.s, z28.s, z4.s[3]\n"
            "fmax z29.s, p0/m, z29.s, #0.0\n"
            "fmla z9.s, z29.s, z5.s[3]\n"
            "fmax z30.s, p0/m, z30.s, #0.0\n"
            "fmla z10.s, z30.s, z4.s[3]\n"
            "fmax z31.s, p0/m, z31.s, #0.0\n"
            "fmla z11.s, z31.s, z5.s[3]\n"
            "fadd z14.s, z8.s, z9.s\n"
            "fadd z15.s, z10.s, z11.s\n"
            "whilelt p2.s, xzr, x22\n"
            "whilelt p3.s, xzr, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z14.s}, p2, [x20]\n"
            "mov x10, #16\n"
            "whilelt p2.s, x10, x22\n"
            "whilelt p3.s, x10, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z15.s}, p2, [x20, #1, mul vl]\n"
            : [tasks] "+&r"(ptr), [count] "+&r"(count)
            :
            : "x0", "x1", "x2", "x3", "x9", "x10", "x12", "x20", "x21", "x22", "x23",
              "p0", "p2", "p3", "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31", "za", "cc", "memory");
    }
}

// Prefer the original owner/helper traversal, then steal ready unclaimed tasks.
// Only the streaming/ZA lifetime spans the remaining query panels. Each
// shared leaf clears ZA before use and drains its delayed output on return.
template <bool Helper>
__arm_locally_streaming __arm_new("za")
__attribute__((noinline)) inline void batch_h32(
    const bfloat16_t *packed_q,
    const uint32_t *local_k,
    const uint32_t *const *shared_k,
    const float *weight_data,
    float *out_data,
    int64_t seq_len,
    int64_t seq_len_kv,
    const int64_t *begin_data,
    const int64_t *end_data,
    int64_t tid,
    int64_t compute_threads,
    int64_t touch_threads,
    int64_t block_count,
    std::atomic<uint8_t> *k_ready,
    std::atomic<uint8_t> *claimed)
{
    constexpr int64_t q_stride = 32 * kDim;
    constexpr int64_t block_tokens = 8 * kTileTokens;
    constexpr int64_t words_per_block = 8 * kDimPairs * kTileTokens;
    if constexpr (!Helper) {
            // Resume the original traversal at the next query panel.
            for (int64_t qb = 32; qb < seq_len; qb += 32) {
                for (int64_t block = tid; block < block_count; block += compute_threads) {
                    uint8_t expected=0;
                    const int64_t task=(qb/32-1)*block_count+block;
                    if(!claimed[task].compare_exchange_strong(expected,1,std::memory_order_relaxed))continue;
                    const int64_t token_begin = block * block_tokens;
                    const int64_t token_count = std::min(block_tokens, seq_len_kv - token_begin);
                    const uint32_t *k_tile = local_k + ((block - tid) / compute_threads) * words_per_block;
                    sme_logits_tiles_queries32_wide_shared(
                        packed_q + qb * q_stride, k_tile, weight_data + qb * 32,
                        out_data + qb * seq_len_kv, std::min(int64_t{32}, seq_len - qb),
                        seq_len_kv, begin_data + qb, end_data + qb, token_begin, token_count);
                }
            }
    } else {
            for(int64_t qb=32;qb<seq_len;qb+=32) {
                for(int64_t block=block_count-1-(tid-compute_threads);block>=0;block-=touch_threads) {
                    if(!k_ready[block].load(std::memory_order_acquire))continue;
                    uint8_t expected=0;
                    const int64_t task=(qb/32-1)*block_count+block;
                    if(!claimed[task].compare_exchange_strong(expected,1,std::memory_order_relaxed))continue;
                    const int64_t token_begin=block*block_tokens;
                    const int64_t token_count=std::min(block_tokens,seq_len_kv-token_begin);
                    sme_logits_tiles_queries32_wide_shared(
                        packed_q+qb*q_stride,shared_k[block],weight_data+qb*32,
                        out_data+qb*seq_len_kv,std::min(int64_t{32},seq_len-qb),
                        seq_len_kv,begin_data+qb,end_data+qb,token_begin,token_count);
                }
            }
    }
    // Preferred work keeps the packed-K locality of the original traversal.
    // Idle participants also cover every ready block instead of only their
    // fixed residue class. Owners still guarantee work for unpublished K.
    for (int64_t qb = 32; qb < seq_len; qb += 32) {
        for (int64_t offset = 0; offset < block_count; ++offset) {
            const int64_t block = (tid + offset) % block_count;
            const int64_t task = (qb / 32 - 1) * block_count + block;
            if (claimed[task].load(std::memory_order_relaxed) ||
                !k_ready[block].load(std::memory_order_acquire)) continue;
            uint8_t expected = 0;
            if (!claimed[task].compare_exchange_strong(
                    expected, 1, std::memory_order_relaxed)) continue;
            const int64_t token_begin = block * block_tokens;
            const int64_t token_count = std::min(block_tokens, seq_len_kv - token_begin);
            sme_logits_tiles_queries32_wide_shared(
                packed_q + qb * q_stride, shared_k[block], weight_data + qb * 32,
                out_data + qb * seq_len_kv, std::min(int64_t{32}, seq_len - qb),
                seq_len_kv, begin_data + qb, end_data + qb, token_begin, token_count);
        }
    }
}

// H64: pipeline the last four reduction rows across both head groups.
// Delay only the last four rows of the SVE epilogue. Their 16 vectors,
// four partial sums and two weights fit in Z registers. All old ZA rows
// are extracted before ZERO; the next 32x32 MMA keeps v21's load count.
template <bool ScratchOutput = false>
__arm_locally_streaming __arm_new("za")
__attribute__((noinline, aligned(256))) inline void
sme_logits_tiles_queries64_pipeline(
    const bfloat16_t *__restrict packed_q,
    const uint32_t *__restrict k_pair,
    const float *__restrict weights,
    float *__restrict output,
    int64_t seq_len,
    int64_t seq_len_kv,
    const int64_t *__restrict begin_data,
    const int64_t *__restrict end_data,
    int64_t block_begin,
    int64_t block_token_count,
    int64_t output_row_stride = 0,
    int64_t output_token_origin = 0
    )
{
    struct Task {
        const bfloat16_t *q;
        const uint32_t *k;
        const float *w;
        float *out;
        int64_t lo,hi;
    };
    static_assert(sizeof(Task)==48);
    // At most 8 queries x 4 token tiles x 2 head groups per task panel.
    // Adjacent tasks are an inseparable group-0/group-1 pair.
    for(int64_t qb=0;qb<seq_len;qb+=8) {
        Task tasks[64]; int64_t count=0;
        for(int64_t query=qb;query<std::min(qb+8,seq_len);++query) {
            const int64_t begin=std::max(begin_data[query],int64_t{0});
            const int64_t end=std::min(end_data[query],seq_len_kv);
            for(int part=0;part<4;++part) {
                const int64_t first=block_begin+part*32;
                const int64_t last=std::min(first+32,block_begin+block_token_count);
                const int64_t lo=std::max(begin,first), hi=std::min(end,last);
                if(lo>=hi) continue;
                for (int group=0;group<2;++group)
                tasks[count++]={packed_q+query*64*kDim+group*32*kDim,k_pair+part*2048,
                    weights+query*64+group*32,
                    output + query * (ScratchOutput ? output_row_stride : seq_len_kv)
                        + (first - (ScratchOutput ? output_token_origin : 0)),
                    lo-first,hi-first};
            }
        }
        if(!count) continue;
        const Task *ptr=tasks;
        asm volatile(
            "ptrue p0.b\n"
            "mov x23, #0\n"
            "dup z4.s, #0\n"
            "dup z5.s, #0\n"
            "dup z8.s, #0\n"
            "dup z9.s, #0\n"
            "dup z10.s, #0\n"
            "dup z11.s, #0\n"
            "dup z16.s, #0\n"
            "dup z17.s, #0\n"
            "dup z18.s, #0\n"
            "dup z19.s, #0\n"
            "dup z20.s, #0\n"
            "dup z21.s, #0\n"
            "dup z22.s, #0\n"
            "dup z23.s, #0\n"
            "dup z24.s, #0\n"
            "dup z25.s, #0\n"
            "dup z26.s, #0\n"
            "dup z27.s, #0\n"
            "dup z28.s, #0\n"
            "dup z29.s, #0\n"
            "dup z30.s, #0\n"
            "dup z31.s, #0\n"
            "1:\n"
            "ldp x0, x1, [%[tasks]]\n"
            "ldr x2, [%[tasks], #16]\n"
            "zero {za}\n"
            "ldr z0, [x0, #0, mul vl]\n"
            "ldr z1, [x0, #1, mul vl]\n"
            "ldr z2, [x1, #0, mul vl]\n"
            "ldr z3, [x1, #64, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "fmla z8.s, z16.s, z4.s[0]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "fmla z9.s, z17.s, z5.s[0]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "fmla z10.s, z18.s, z4.s[0]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z11.s, z19.s, z5.s[0]\n"
            "ldr z0, [x0, #2, mul vl]\n"
            "ldr z1, [x0, #3, mul vl]\n"
            "ldr z2, [x1, #1, mul vl]\n"
            "ldr z3, [x1, #65, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmla z8.s, z20.s, z4.s[1]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmla z9.s, z21.s, z5.s[1]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmla z10.s, z22.s, z4.s[1]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z11.s, z23.s, z5.s[1]\n"
            "ldr z0, [x0, #4, mul vl]\n"
            "ldr z1, [x0, #5, mul vl]\n"
            "ldr z2, [x1, #2, mul vl]\n"
            "ldr z3, [x1, #66, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z24.s, p0/m, z24.s, #0.0\n"
            "fmla z8.s, z24.s, z4.s[2]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z25.s, p0/m, z25.s, #0.0\n"
            "fmla z9.s, z25.s, z5.s[2]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z26.s, p0/m, z26.s, #0.0\n"
            "fmla z10.s, z26.s, z4.s[2]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z27.s, p0/m, z27.s, #0.0\n"
            "fmla z11.s, z27.s, z5.s[2]\n"
            "ldr z0, [x0, #6, mul vl]\n"
            "ldr z1, [x0, #7, mul vl]\n"
            "ldr z2, [x1, #3, mul vl]\n"
            "ldr z3, [x1, #67, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z28.s, p0/m, z28.s, #0.0\n"
            "fmla z8.s, z28.s, z4.s[3]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z29.s, p0/m, z29.s, #0.0\n"
            "fmla z9.s, z29.s, z5.s[3]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z30.s, p0/m, z30.s, #0.0\n"
            "fmla z10.s, z30.s, z4.s[3]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z31.s, p0/m, z31.s, #0.0\n"
            "fmla z11.s, z31.s, z5.s[3]\n"
            "addvl x0, x0, #8\n"
            "addvl x1, x1, #4\n"
            "cbz x23, 2f\n"
            "fadd z14.s, z8.s, z9.s\n"
            "fadd z15.s, z10.s, z11.s\n"
            // The previous task is group 0 for odd x23, group 1 for even.
            // Keep group 0 in otherwise unused Z12/Z13 across the next MMA.
            "tbz x23, #0, 6f\n"
            "mov z12.d, z14.d\n"
            "mov z13.d, z15.d\n"
            "b 2f\n"
            "6:\n"
            "fadd z14.s, z12.s, z14.s\n"
            "fadd z15.s, z13.s, z15.s\n"
            "whilelt p2.s, xzr, x22\n"
            "whilelt p3.s, xzr, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z14.s}, p2, [x20]\n"
            "mov x10, #16\n"
            "whilelt p2.s, x10, x22\n"
            "whilelt p3.s, x10, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z15.s}, p2, [x20, #1, mul vl]\n"
            "2:\n"
            // Four independent load banks span the full remaining reduction.
            "ldr z0, [x0, #0, mul vl]\n"
            "ldr z1, [x0, #1, mul vl]\n"
            "ldr z2, [x1, #0, mul vl]\n"
            "ldr z3, [x1, #64, mul vl]\n"
            "ldr z4, [x0, #2, mul vl]\n"
            "ldr z5, [x0, #3, mul vl]\n"
            "ldr z6, [x1, #1, mul vl]\n"
            "ldr z7, [x1, #65, mul vl]\n"
            "ldr z16, [x0, #4, mul vl]\n"
            "ldr z17, [x0, #5, mul vl]\n"
            "ldr z18, [x1, #2, mul vl]\n"
            "ldr z19, [x1, #66, mul vl]\n"
            "ldr z20, [x0, #6, mul vl]\n"
            "ldr z21, [x0, #7, mul vl]\n"
            "ldr z22, [x1, #3, mul vl]\n"
            "ldr z23, [x1, #67, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #8, mul vl]\n"
            "ldr z1, [x0, #9, mul vl]\n"
            "ldr z2, [x1, #4, mul vl]\n"
            "ldr z3, [x1, #68, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #10, mul vl]\n"
            "ldr z5, [x0, #11, mul vl]\n"
            "ldr z6, [x1, #5, mul vl]\n"
            "ldr z7, [x1, #69, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #12, mul vl]\n"
            "ldr z17, [x0, #13, mul vl]\n"
            "ldr z18, [x1, #6, mul vl]\n"
            "ldr z19, [x1, #70, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #14, mul vl]\n"
            "ldr z21, [x0, #15, mul vl]\n"
            "ldr z22, [x1, #7, mul vl]\n"
            "ldr z23, [x1, #71, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #16, mul vl]\n"
            "ldr z1, [x0, #17, mul vl]\n"
            "ldr z2, [x1, #8, mul vl]\n"
            "ldr z3, [x1, #72, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #18, mul vl]\n"
            "ldr z5, [x0, #19, mul vl]\n"
            "ldr z6, [x1, #9, mul vl]\n"
            "ldr z7, [x1, #73, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #20, mul vl]\n"
            "ldr z17, [x0, #21, mul vl]\n"
            "ldr z18, [x1, #10, mul vl]\n"
            "ldr z19, [x1, #74, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #22, mul vl]\n"
            "ldr z21, [x0, #23, mul vl]\n"
            "ldr z22, [x1, #11, mul vl]\n"
            "ldr z23, [x1, #75, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #24, mul vl]\n"
            "ldr z1, [x0, #25, mul vl]\n"
            "ldr z2, [x1, #12, mul vl]\n"
            "ldr z3, [x1, #76, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #26, mul vl]\n"
            "ldr z5, [x0, #27, mul vl]\n"
            "ldr z6, [x1, #13, mul vl]\n"
            "ldr z7, [x1, #77, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #28, mul vl]\n"
            "ldr z17, [x0, #29, mul vl]\n"
            "ldr z18, [x1, #14, mul vl]\n"
            "ldr z19, [x1, #78, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #30, mul vl]\n"
            "ldr z21, [x0, #31, mul vl]\n"
            "ldr z22, [x1, #15, mul vl]\n"
            "ldr z23, [x1, #79, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #32, mul vl]\n"
            "ldr z1, [x0, #33, mul vl]\n"
            "ldr z2, [x1, #16, mul vl]\n"
            "ldr z3, [x1, #80, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #34, mul vl]\n"
            "ldr z5, [x0, #35, mul vl]\n"
            "ldr z6, [x1, #17, mul vl]\n"
            "ldr z7, [x1, #81, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #36, mul vl]\n"
            "ldr z17, [x0, #37, mul vl]\n"
            "ldr z18, [x1, #18, mul vl]\n"
            "ldr z19, [x1, #82, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #38, mul vl]\n"
            "ldr z21, [x0, #39, mul vl]\n"
            "ldr z22, [x1, #19, mul vl]\n"
            "ldr z23, [x1, #83, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #40, mul vl]\n"
            "ldr z1, [x0, #41, mul vl]\n"
            "ldr z2, [x1, #20, mul vl]\n"
            "ldr z3, [x1, #84, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #42, mul vl]\n"
            "ldr z5, [x0, #43, mul vl]\n"
            "ldr z6, [x1, #21, mul vl]\n"
            "ldr z7, [x1, #85, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #44, mul vl]\n"
            "ldr z17, [x0, #45, mul vl]\n"
            "ldr z18, [x1, #22, mul vl]\n"
            "ldr z19, [x1, #86, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #46, mul vl]\n"
            "ldr z21, [x0, #47, mul vl]\n"
            "ldr z22, [x1, #23, mul vl]\n"
            "ldr z23, [x1, #87, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #48, mul vl]\n"
            "ldr z1, [x0, #49, mul vl]\n"
            "ldr z2, [x1, #24, mul vl]\n"
            "ldr z3, [x1, #88, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #50, mul vl]\n"
            "ldr z5, [x0, #51, mul vl]\n"
            "ldr z6, [x1, #25, mul vl]\n"
            "ldr z7, [x1, #89, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #52, mul vl]\n"
            "ldr z17, [x0, #53, mul vl]\n"
            "ldr z18, [x1, #26, mul vl]\n"
            "ldr z19, [x1, #90, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #54, mul vl]\n"
            "ldr z21, [x0, #55, mul vl]\n"
            "ldr z22, [x1, #27, mul vl]\n"
            "ldr z23, [x1, #91, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #56, mul vl]\n"
            "ldr z1, [x0, #57, mul vl]\n"
            "ldr z2, [x1, #28, mul vl]\n"
            "ldr z3, [x1, #92, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #58, mul vl]\n"
            "ldr z5, [x0, #59, mul vl]\n"
            "ldr z6, [x1, #29, mul vl]\n"
            "ldr z7, [x1, #93, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #60, mul vl]\n"
            "ldr z17, [x0, #61, mul vl]\n"
            "ldr z18, [x1, #30, mul vl]\n"
            "ldr z19, [x1, #94, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #62, mul vl]\n"
            "ldr z21, [x0, #63, mul vl]\n"
            "ldr z22, [x1, #31, mul vl]\n"
            "ldr z23, [x1, #95, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #64, mul vl]\n"
            "ldr z1, [x0, #65, mul vl]\n"
            "ldr z2, [x1, #32, mul vl]\n"
            "ldr z3, [x1, #96, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #66, mul vl]\n"
            "ldr z5, [x0, #67, mul vl]\n"
            "ldr z6, [x1, #33, mul vl]\n"
            "ldr z7, [x1, #97, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #68, mul vl]\n"
            "ldr z17, [x0, #69, mul vl]\n"
            "ldr z18, [x1, #34, mul vl]\n"
            "ldr z19, [x1, #98, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #70, mul vl]\n"
            "ldr z21, [x0, #71, mul vl]\n"
            "ldr z22, [x1, #35, mul vl]\n"
            "ldr z23, [x1, #99, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #72, mul vl]\n"
            "ldr z1, [x0, #73, mul vl]\n"
            "ldr z2, [x1, #36, mul vl]\n"
            "ldr z3, [x1, #100, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #74, mul vl]\n"
            "ldr z5, [x0, #75, mul vl]\n"
            "ldr z6, [x1, #37, mul vl]\n"
            "ldr z7, [x1, #101, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #76, mul vl]\n"
            "ldr z17, [x0, #77, mul vl]\n"
            "ldr z18, [x1, #38, mul vl]\n"
            "ldr z19, [x1, #102, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #78, mul vl]\n"
            "ldr z21, [x0, #79, mul vl]\n"
            "ldr z22, [x1, #39, mul vl]\n"
            "ldr z23, [x1, #103, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #80, mul vl]\n"
            "ldr z1, [x0, #81, mul vl]\n"
            "ldr z2, [x1, #40, mul vl]\n"
            "ldr z3, [x1, #104, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #82, mul vl]\n"
            "ldr z5, [x0, #83, mul vl]\n"
            "ldr z6, [x1, #41, mul vl]\n"
            "ldr z7, [x1, #105, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #84, mul vl]\n"
            "ldr z17, [x0, #85, mul vl]\n"
            "ldr z18, [x1, #42, mul vl]\n"
            "ldr z19, [x1, #106, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #86, mul vl]\n"
            "ldr z21, [x0, #87, mul vl]\n"
            "ldr z22, [x1, #43, mul vl]\n"
            "ldr z23, [x1, #107, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #88, mul vl]\n"
            "ldr z1, [x0, #89, mul vl]\n"
            "ldr z2, [x1, #44, mul vl]\n"
            "ldr z3, [x1, #108, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #90, mul vl]\n"
            "ldr z5, [x0, #91, mul vl]\n"
            "ldr z6, [x1, #45, mul vl]\n"
            "ldr z7, [x1, #109, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #92, mul vl]\n"
            "ldr z17, [x0, #93, mul vl]\n"
            "ldr z18, [x1, #46, mul vl]\n"
            "ldr z19, [x1, #110, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #94, mul vl]\n"
            "ldr z21, [x0, #95, mul vl]\n"
            "ldr z22, [x1, #47, mul vl]\n"
            "ldr z23, [x1, #111, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #96, mul vl]\n"
            "ldr z1, [x0, #97, mul vl]\n"
            "ldr z2, [x1, #48, mul vl]\n"
            "ldr z3, [x1, #112, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #98, mul vl]\n"
            "ldr z5, [x0, #99, mul vl]\n"
            "ldr z6, [x1, #49, mul vl]\n"
            "ldr z7, [x1, #113, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #100, mul vl]\n"
            "ldr z17, [x0, #101, mul vl]\n"
            "ldr z18, [x1, #50, mul vl]\n"
            "ldr z19, [x1, #114, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #102, mul vl]\n"
            "ldr z21, [x0, #103, mul vl]\n"
            "ldr z22, [x1, #51, mul vl]\n"
            "ldr z23, [x1, #115, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #104, mul vl]\n"
            "ldr z1, [x0, #105, mul vl]\n"
            "ldr z2, [x1, #52, mul vl]\n"
            "ldr z3, [x1, #116, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #106, mul vl]\n"
            "ldr z5, [x0, #107, mul vl]\n"
            "ldr z6, [x1, #53, mul vl]\n"
            "ldr z7, [x1, #117, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #108, mul vl]\n"
            "ldr z17, [x0, #109, mul vl]\n"
            "ldr z18, [x1, #54, mul vl]\n"
            "ldr z19, [x1, #118, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #110, mul vl]\n"
            "ldr z21, [x0, #111, mul vl]\n"
            "ldr z22, [x1, #55, mul vl]\n"
            "ldr z23, [x1, #119, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #112, mul vl]\n"
            "ldr z1, [x0, #113, mul vl]\n"
            "ldr z2, [x1, #56, mul vl]\n"
            "ldr z3, [x1, #120, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #114, mul vl]\n"
            "ldr z5, [x0, #115, mul vl]\n"
            "ldr z6, [x1, #57, mul vl]\n"
            "ldr z7, [x1, #121, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #116, mul vl]\n"
            "ldr z17, [x0, #117, mul vl]\n"
            "ldr z18, [x1, #58, mul vl]\n"
            "ldr z19, [x1, #122, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #118, mul vl]\n"
            "ldr z21, [x0, #119, mul vl]\n"
            "ldr z22, [x1, #59, mul vl]\n"
            "ldr z23, [x1, #123, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "mov x3, x2\n"
            "mov w12, #0\n"
            "dup z8.s, #0\n"
            "dup z9.s, #0\n"
            "dup z10.s, #0\n"
            "dup z11.s, #0\n"
            "4:\n"
            // Read the next row into the alternate Z bank while applying
            // ReLU to this row; preserve every accumulator's row order.
            "ld1rqw {z0.s}, p0/z, [x3]\n"
            "ld1rqw {z1.s}, p0/z, [x3, #64]\n"
            "mova z16.s, p0/m, za0h.s[w12, 0]\n"
            "mova z17.s, p0/m, za1h.s[w12, 0]\n"
            "mova z18.s, p0/m, za2h.s[w12, 0]\n"
            "mova z19.s, p0/m, za3h.s[w12, 0]\n"
            "mova z20.s, p0/m, za0h.s[w12, 1]\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "mova z21.s, p0/m, za1h.s[w12, 1]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "mova z22.s, p0/m, za2h.s[w12, 1]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "mova z23.s, p0/m, za3h.s[w12, 1]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z8.s, z16.s, z0.s[0]\n"
            "fmla z9.s, z17.s, z1.s[0]\n"
            "fmla z10.s, z18.s, z0.s[0]\n"
            "fmla z11.s, z19.s, z1.s[0]\n"
            "mova z16.s, p0/m, za0h.s[w12, 2]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "mova z17.s, p0/m, za1h.s[w12, 2]\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "mova z18.s, p0/m, za2h.s[w12, 2]\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "mova z19.s, p0/m, za3h.s[w12, 2]\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z8.s, z20.s, z0.s[1]\n"
            "fmla z9.s, z21.s, z1.s[1]\n"
            "fmla z10.s, z22.s, z0.s[1]\n"
            "fmla z11.s, z23.s, z1.s[1]\n"
            "mova z20.s, p0/m, za0h.s[w12, 3]\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "mova z21.s, p0/m, za1h.s[w12, 3]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "mova z22.s, p0/m, za2h.s[w12, 3]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "mova z23.s, p0/m, za3h.s[w12, 3]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z8.s, z16.s, z0.s[2]\n"
            "fmla z9.s, z17.s, z1.s[2]\n"
            "fmla z10.s, z18.s, z0.s[2]\n"
            "fmla z11.s, z19.s, z1.s[2]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z8.s, z20.s, z0.s[3]\n"
            "fmla z9.s, z21.s, z1.s[3]\n"
            "fmla z10.s, z22.s, z0.s[3]\n"
            "fmla z11.s, z23.s, z1.s[3]\n"
            "add w12, w12, #4\n"
            "add x3, x3, #16\n"
            "cmp w12, #12\n"
            "b.ne 4b\n"
            "ld1rqw {z4.s}, p0/z, [x3]\n"
            "ld1rqw {z5.s}, p0/z, [x3, #64]\n"
            "mova z16.s, p0/m, za0h.s[w12, 0]\n"
            "mova z17.s, p0/m, za1h.s[w12, 0]\n"
            "mova z18.s, p0/m, za2h.s[w12, 0]\n"
            "mova z19.s, p0/m, za3h.s[w12, 0]\n"
            "mova z20.s, p0/m, za0h.s[w12, 1]\n"
            "mova z21.s, p0/m, za1h.s[w12, 1]\n"
            "mova z22.s, p0/m, za2h.s[w12, 1]\n"
            "mova z23.s, p0/m, za3h.s[w12, 1]\n"
            "mova z24.s, p0/m, za0h.s[w12, 2]\n"
            "mova z25.s, p0/m, za1h.s[w12, 2]\n"
            "mova z26.s, p0/m, za2h.s[w12, 2]\n"
            "mova z27.s, p0/m, za3h.s[w12, 2]\n"
            "mova z28.s, p0/m, za0h.s[w12, 3]\n"
            "mova z29.s, p0/m, za1h.s[w12, 3]\n"
            "mova z30.s, p0/m, za2h.s[w12, 3]\n"
            "mova z31.s, p0/m, za3h.s[w12, 3]\n"
            "ldr x20, [%[tasks], #24]\n"
            "ldp x21, x22, [%[tasks], #32]\n"
            "add x23, x23, #1\n"
            "add %[tasks], %[tasks], #48\n"
            "subs %[count], %[count], #1\n"
            "b.ne 1b\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "fmla z8.s, z16.s, z4.s[0]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "fmla z9.s, z17.s, z5.s[0]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "fmla z10.s, z18.s, z4.s[0]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z11.s, z19.s, z5.s[0]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmla z8.s, z20.s, z4.s[1]\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmla z9.s, z21.s, z5.s[1]\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmla z10.s, z22.s, z4.s[1]\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z11.s, z23.s, z5.s[1]\n"
            "fmax z24.s, p0/m, z24.s, #0.0\n"
            "fmla z8.s, z24.s, z4.s[2]\n"
            "fmax z25.s, p0/m, z25.s, #0.0\n"
            "fmla z9.s, z25.s, z5.s[2]\n"
            "fmax z26.s, p0/m, z26.s, #0.0\n"
            "fmla z10.s, z26.s, z4.s[2]\n"
            "fmax z27.s, p0/m, z27.s, #0.0\n"
            "fmla z11.s, z27.s, z5.s[2]\n"
            "fmax z28.s, p0/m, z28.s, #0.0\n"
            "fmla z8.s, z28.s, z4.s[3]\n"
            "fmax z29.s, p0/m, z29.s, #0.0\n"
            "fmla z9.s, z29.s, z5.s[3]\n"
            "fmax z30.s, p0/m, z30.s, #0.0\n"
            "fmla z10.s, z30.s, z4.s[3]\n"
            "fmax z31.s, p0/m, z31.s, #0.0\n"
            "fmla z11.s, z31.s, z5.s[3]\n"
            "fadd z14.s, z8.s, z9.s\n"
            "fadd z15.s, z10.s, z11.s\n"
            "fadd z14.s, z12.s, z14.s\n"
            "fadd z15.s, z13.s, z15.s\n"
            "whilelt p2.s, xzr, x22\n"
            "whilelt p3.s, xzr, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z14.s}, p2, [x20]\n"
            "mov x10, #16\n"
            "whilelt p2.s, x10, x22\n"
            "whilelt p3.s, x10, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z15.s}, p2, [x20, #1, mul vl]\n"
            : [tasks] "+&r"(ptr), [count] "+&r"(count)
            :
            : "x0", "x1", "x2", "x3", "x9", "x10", "x12", "x20", "x21", "x22", "x23",
              "p0", "p2", "p3", "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31", "za", "cc", "memory");
    }
}

template <bool ScratchOutput = false>
__attribute__((noinline, aligned(256))) inline void
sme_logits_tiles_queries64_pipeline_shared(
    const bfloat16_t *__restrict packed_q,
    const uint32_t *__restrict k_pair,
    const float *__restrict weights,
    float *__restrict output,
    int64_t seq_len,
    int64_t seq_len_kv,
    const int64_t *__restrict begin_data,
    const int64_t *__restrict end_data,
    int64_t block_begin,
    int64_t block_token_count,
    int64_t output_row_stride = 0,
    int64_t output_token_origin = 0
    ) __arm_streaming __arm_inout("za")
{
    struct Task {
        const bfloat16_t *q;
        const uint32_t *k;
        const float *w;
        float *out;
        int64_t lo,hi;
    };
    static_assert(sizeof(Task)==48);
    // At most 8 queries x 4 token tiles x 2 head groups per task panel.
    // Adjacent tasks are an inseparable group-0/group-1 pair.
    for(int64_t qb=0;qb<seq_len;qb+=8) {
        Task tasks[64]; int64_t count=0;
        for(int64_t query=qb;query<std::min(qb+8,seq_len);++query) {
            const int64_t begin=std::max(begin_data[query],int64_t{0});
            const int64_t end=std::min(end_data[query],seq_len_kv);
            for(int part=0;part<4;++part) {
                const int64_t first=block_begin+part*32;
                const int64_t last=std::min(first+32,block_begin+block_token_count);
                const int64_t lo=std::max(begin,first), hi=std::min(end,last);
                if(lo>=hi) continue;
                for (int group=0;group<2;++group)
                tasks[count++]={packed_q+query*64*kDim+group*32*kDim,k_pair+part*2048,
                    weights+query*64+group*32,
                    output + query * (ScratchOutput ? output_row_stride : seq_len_kv)
                        + (first - (ScratchOutput ? output_token_origin : 0)),
                    lo-first,hi-first};
            }
        }
        if(!count) continue;
        const Task *ptr=tasks;
        asm volatile(
            "ptrue p0.b\n"
            "mov x23, #0\n"
            "dup z4.s, #0\n"
            "dup z5.s, #0\n"
            "dup z8.s, #0\n"
            "dup z9.s, #0\n"
            "dup z10.s, #0\n"
            "dup z11.s, #0\n"
            "dup z16.s, #0\n"
            "dup z17.s, #0\n"
            "dup z18.s, #0\n"
            "dup z19.s, #0\n"
            "dup z20.s, #0\n"
            "dup z21.s, #0\n"
            "dup z22.s, #0\n"
            "dup z23.s, #0\n"
            "dup z24.s, #0\n"
            "dup z25.s, #0\n"
            "dup z26.s, #0\n"
            "dup z27.s, #0\n"
            "dup z28.s, #0\n"
            "dup z29.s, #0\n"
            "dup z30.s, #0\n"
            "dup z31.s, #0\n"
            "1:\n"
            "ldp x0, x1, [%[tasks]]\n"
            "ldr x2, [%[tasks], #16]\n"
            "zero {za}\n"
            "ldr z0, [x0, #0, mul vl]\n"
            "ldr z1, [x0, #1, mul vl]\n"
            "ldr z2, [x1, #0, mul vl]\n"
            "ldr z3, [x1, #64, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "fmla z8.s, z16.s, z4.s[0]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "fmla z9.s, z17.s, z5.s[0]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "fmla z10.s, z18.s, z4.s[0]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z11.s, z19.s, z5.s[0]\n"
            "ldr z0, [x0, #2, mul vl]\n"
            "ldr z1, [x0, #3, mul vl]\n"
            "ldr z2, [x1, #1, mul vl]\n"
            "ldr z3, [x1, #65, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmla z8.s, z20.s, z4.s[1]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmla z9.s, z21.s, z5.s[1]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmla z10.s, z22.s, z4.s[1]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z11.s, z23.s, z5.s[1]\n"
            "ldr z0, [x0, #4, mul vl]\n"
            "ldr z1, [x0, #5, mul vl]\n"
            "ldr z2, [x1, #2, mul vl]\n"
            "ldr z3, [x1, #66, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z24.s, p0/m, z24.s, #0.0\n"
            "fmla z8.s, z24.s, z4.s[2]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z25.s, p0/m, z25.s, #0.0\n"
            "fmla z9.s, z25.s, z5.s[2]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z26.s, p0/m, z26.s, #0.0\n"
            "fmla z10.s, z26.s, z4.s[2]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z27.s, p0/m, z27.s, #0.0\n"
            "fmla z11.s, z27.s, z5.s[2]\n"
            "ldr z0, [x0, #6, mul vl]\n"
            "ldr z1, [x0, #7, mul vl]\n"
            "ldr z2, [x1, #3, mul vl]\n"
            "ldr z3, [x1, #67, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "fmax z28.s, p0/m, z28.s, #0.0\n"
            "fmla z8.s, z28.s, z4.s[3]\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "fmax z29.s, p0/m, z29.s, #0.0\n"
            "fmla z9.s, z29.s, z5.s[3]\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "fmax z30.s, p0/m, z30.s, #0.0\n"
            "fmla z10.s, z30.s, z4.s[3]\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "fmax z31.s, p0/m, z31.s, #0.0\n"
            "fmla z11.s, z31.s, z5.s[3]\n"
            "addvl x0, x0, #8\n"
            "addvl x1, x1, #4\n"
            "cbz x23, 2f\n"
            "fadd z14.s, z8.s, z9.s\n"
            "fadd z15.s, z10.s, z11.s\n"
            // The previous task is group 0 for odd x23, group 1 for even.
            // Keep group 0 in otherwise unused Z12/Z13 across the next MMA.
            "tbz x23, #0, 6f\n"
            "mov z12.d, z14.d\n"
            "mov z13.d, z15.d\n"
            "b 2f\n"
            "6:\n"
            "fadd z14.s, z12.s, z14.s\n"
            "fadd z15.s, z13.s, z15.s\n"
            "whilelt p2.s, xzr, x22\n"
            "whilelt p3.s, xzr, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z14.s}, p2, [x20]\n"
            "mov x10, #16\n"
            "whilelt p2.s, x10, x22\n"
            "whilelt p3.s, x10, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z15.s}, p2, [x20, #1, mul vl]\n"
            "2:\n"
            // Four independent load banks span the full remaining reduction.
            "ldr z0, [x0, #0, mul vl]\n"
            "ldr z1, [x0, #1, mul vl]\n"
            "ldr z2, [x1, #0, mul vl]\n"
            "ldr z3, [x1, #64, mul vl]\n"
            "ldr z4, [x0, #2, mul vl]\n"
            "ldr z5, [x0, #3, mul vl]\n"
            "ldr z6, [x1, #1, mul vl]\n"
            "ldr z7, [x1, #65, mul vl]\n"
            "ldr z16, [x0, #4, mul vl]\n"
            "ldr z17, [x0, #5, mul vl]\n"
            "ldr z18, [x1, #2, mul vl]\n"
            "ldr z19, [x1, #66, mul vl]\n"
            "ldr z20, [x0, #6, mul vl]\n"
            "ldr z21, [x0, #7, mul vl]\n"
            "ldr z22, [x1, #3, mul vl]\n"
            "ldr z23, [x1, #67, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #8, mul vl]\n"
            "ldr z1, [x0, #9, mul vl]\n"
            "ldr z2, [x1, #4, mul vl]\n"
            "ldr z3, [x1, #68, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #10, mul vl]\n"
            "ldr z5, [x0, #11, mul vl]\n"
            "ldr z6, [x1, #5, mul vl]\n"
            "ldr z7, [x1, #69, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #12, mul vl]\n"
            "ldr z17, [x0, #13, mul vl]\n"
            "ldr z18, [x1, #6, mul vl]\n"
            "ldr z19, [x1, #70, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #14, mul vl]\n"
            "ldr z21, [x0, #15, mul vl]\n"
            "ldr z22, [x1, #7, mul vl]\n"
            "ldr z23, [x1, #71, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #16, mul vl]\n"
            "ldr z1, [x0, #17, mul vl]\n"
            "ldr z2, [x1, #8, mul vl]\n"
            "ldr z3, [x1, #72, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #18, mul vl]\n"
            "ldr z5, [x0, #19, mul vl]\n"
            "ldr z6, [x1, #9, mul vl]\n"
            "ldr z7, [x1, #73, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #20, mul vl]\n"
            "ldr z17, [x0, #21, mul vl]\n"
            "ldr z18, [x1, #10, mul vl]\n"
            "ldr z19, [x1, #74, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #22, mul vl]\n"
            "ldr z21, [x0, #23, mul vl]\n"
            "ldr z22, [x1, #11, mul vl]\n"
            "ldr z23, [x1, #75, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #24, mul vl]\n"
            "ldr z1, [x0, #25, mul vl]\n"
            "ldr z2, [x1, #12, mul vl]\n"
            "ldr z3, [x1, #76, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #26, mul vl]\n"
            "ldr z5, [x0, #27, mul vl]\n"
            "ldr z6, [x1, #13, mul vl]\n"
            "ldr z7, [x1, #77, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #28, mul vl]\n"
            "ldr z17, [x0, #29, mul vl]\n"
            "ldr z18, [x1, #14, mul vl]\n"
            "ldr z19, [x1, #78, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #30, mul vl]\n"
            "ldr z21, [x0, #31, mul vl]\n"
            "ldr z22, [x1, #15, mul vl]\n"
            "ldr z23, [x1, #79, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #32, mul vl]\n"
            "ldr z1, [x0, #33, mul vl]\n"
            "ldr z2, [x1, #16, mul vl]\n"
            "ldr z3, [x1, #80, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #34, mul vl]\n"
            "ldr z5, [x0, #35, mul vl]\n"
            "ldr z6, [x1, #17, mul vl]\n"
            "ldr z7, [x1, #81, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #36, mul vl]\n"
            "ldr z17, [x0, #37, mul vl]\n"
            "ldr z18, [x1, #18, mul vl]\n"
            "ldr z19, [x1, #82, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #38, mul vl]\n"
            "ldr z21, [x0, #39, mul vl]\n"
            "ldr z22, [x1, #19, mul vl]\n"
            "ldr z23, [x1, #83, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #40, mul vl]\n"
            "ldr z1, [x0, #41, mul vl]\n"
            "ldr z2, [x1, #20, mul vl]\n"
            "ldr z3, [x1, #84, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #42, mul vl]\n"
            "ldr z5, [x0, #43, mul vl]\n"
            "ldr z6, [x1, #21, mul vl]\n"
            "ldr z7, [x1, #85, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #44, mul vl]\n"
            "ldr z17, [x0, #45, mul vl]\n"
            "ldr z18, [x1, #22, mul vl]\n"
            "ldr z19, [x1, #86, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #46, mul vl]\n"
            "ldr z21, [x0, #47, mul vl]\n"
            "ldr z22, [x1, #23, mul vl]\n"
            "ldr z23, [x1, #87, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #48, mul vl]\n"
            "ldr z1, [x0, #49, mul vl]\n"
            "ldr z2, [x1, #24, mul vl]\n"
            "ldr z3, [x1, #88, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #50, mul vl]\n"
            "ldr z5, [x0, #51, mul vl]\n"
            "ldr z6, [x1, #25, mul vl]\n"
            "ldr z7, [x1, #89, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #52, mul vl]\n"
            "ldr z17, [x0, #53, mul vl]\n"
            "ldr z18, [x1, #26, mul vl]\n"
            "ldr z19, [x1, #90, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #54, mul vl]\n"
            "ldr z21, [x0, #55, mul vl]\n"
            "ldr z22, [x1, #27, mul vl]\n"
            "ldr z23, [x1, #91, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #56, mul vl]\n"
            "ldr z1, [x0, #57, mul vl]\n"
            "ldr z2, [x1, #28, mul vl]\n"
            "ldr z3, [x1, #92, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #58, mul vl]\n"
            "ldr z5, [x0, #59, mul vl]\n"
            "ldr z6, [x1, #29, mul vl]\n"
            "ldr z7, [x1, #93, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #60, mul vl]\n"
            "ldr z17, [x0, #61, mul vl]\n"
            "ldr z18, [x1, #30, mul vl]\n"
            "ldr z19, [x1, #94, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #62, mul vl]\n"
            "ldr z21, [x0, #63, mul vl]\n"
            "ldr z22, [x1, #31, mul vl]\n"
            "ldr z23, [x1, #95, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #64, mul vl]\n"
            "ldr z1, [x0, #65, mul vl]\n"
            "ldr z2, [x1, #32, mul vl]\n"
            "ldr z3, [x1, #96, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #66, mul vl]\n"
            "ldr z5, [x0, #67, mul vl]\n"
            "ldr z6, [x1, #33, mul vl]\n"
            "ldr z7, [x1, #97, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #68, mul vl]\n"
            "ldr z17, [x0, #69, mul vl]\n"
            "ldr z18, [x1, #34, mul vl]\n"
            "ldr z19, [x1, #98, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #70, mul vl]\n"
            "ldr z21, [x0, #71, mul vl]\n"
            "ldr z22, [x1, #35, mul vl]\n"
            "ldr z23, [x1, #99, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #72, mul vl]\n"
            "ldr z1, [x0, #73, mul vl]\n"
            "ldr z2, [x1, #36, mul vl]\n"
            "ldr z3, [x1, #100, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #74, mul vl]\n"
            "ldr z5, [x0, #75, mul vl]\n"
            "ldr z6, [x1, #37, mul vl]\n"
            "ldr z7, [x1, #101, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #76, mul vl]\n"
            "ldr z17, [x0, #77, mul vl]\n"
            "ldr z18, [x1, #38, mul vl]\n"
            "ldr z19, [x1, #102, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #78, mul vl]\n"
            "ldr z21, [x0, #79, mul vl]\n"
            "ldr z22, [x1, #39, mul vl]\n"
            "ldr z23, [x1, #103, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #80, mul vl]\n"
            "ldr z1, [x0, #81, mul vl]\n"
            "ldr z2, [x1, #40, mul vl]\n"
            "ldr z3, [x1, #104, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #82, mul vl]\n"
            "ldr z5, [x0, #83, mul vl]\n"
            "ldr z6, [x1, #41, mul vl]\n"
            "ldr z7, [x1, #105, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #84, mul vl]\n"
            "ldr z17, [x0, #85, mul vl]\n"
            "ldr z18, [x1, #42, mul vl]\n"
            "ldr z19, [x1, #106, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #86, mul vl]\n"
            "ldr z21, [x0, #87, mul vl]\n"
            "ldr z22, [x1, #43, mul vl]\n"
            "ldr z23, [x1, #107, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #88, mul vl]\n"
            "ldr z1, [x0, #89, mul vl]\n"
            "ldr z2, [x1, #44, mul vl]\n"
            "ldr z3, [x1, #108, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #90, mul vl]\n"
            "ldr z5, [x0, #91, mul vl]\n"
            "ldr z6, [x1, #45, mul vl]\n"
            "ldr z7, [x1, #109, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #92, mul vl]\n"
            "ldr z17, [x0, #93, mul vl]\n"
            "ldr z18, [x1, #46, mul vl]\n"
            "ldr z19, [x1, #110, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #94, mul vl]\n"
            "ldr z21, [x0, #95, mul vl]\n"
            "ldr z22, [x1, #47, mul vl]\n"
            "ldr z23, [x1, #111, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #96, mul vl]\n"
            "ldr z1, [x0, #97, mul vl]\n"
            "ldr z2, [x1, #48, mul vl]\n"
            "ldr z3, [x1, #112, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #98, mul vl]\n"
            "ldr z5, [x0, #99, mul vl]\n"
            "ldr z6, [x1, #49, mul vl]\n"
            "ldr z7, [x1, #113, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #100, mul vl]\n"
            "ldr z17, [x0, #101, mul vl]\n"
            "ldr z18, [x1, #50, mul vl]\n"
            "ldr z19, [x1, #114, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #102, mul vl]\n"
            "ldr z21, [x0, #103, mul vl]\n"
            "ldr z22, [x1, #51, mul vl]\n"
            "ldr z23, [x1, #115, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #104, mul vl]\n"
            "ldr z1, [x0, #105, mul vl]\n"
            "ldr z2, [x1, #52, mul vl]\n"
            "ldr z3, [x1, #116, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #106, mul vl]\n"
            "ldr z5, [x0, #107, mul vl]\n"
            "ldr z6, [x1, #53, mul vl]\n"
            "ldr z7, [x1, #117, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #108, mul vl]\n"
            "ldr z17, [x0, #109, mul vl]\n"
            "ldr z18, [x1, #54, mul vl]\n"
            "ldr z19, [x1, #118, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #110, mul vl]\n"
            "ldr z21, [x0, #111, mul vl]\n"
            "ldr z22, [x1, #55, mul vl]\n"
            "ldr z23, [x1, #119, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "ldr z0, [x0, #112, mul vl]\n"
            "ldr z1, [x0, #113, mul vl]\n"
            "ldr z2, [x1, #56, mul vl]\n"
            "ldr z3, [x1, #120, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "ldr z4, [x0, #114, mul vl]\n"
            "ldr z5, [x0, #115, mul vl]\n"
            "ldr z6, [x1, #57, mul vl]\n"
            "ldr z7, [x1, #121, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "ldr z16, [x0, #116, mul vl]\n"
            "ldr z17, [x0, #117, mul vl]\n"
            "ldr z18, [x1, #58, mul vl]\n"
            "ldr z19, [x1, #122, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "ldr z20, [x0, #118, mul vl]\n"
            "ldr z21, [x0, #119, mul vl]\n"
            "ldr z22, [x1, #59, mul vl]\n"
            "ldr z23, [x1, #123, mul vl]\n"
            "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
            "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h\n"
            "bfmopa za2.s, p0/m, p0/m, z0.h, z3.h\n"
            "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
            "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
            "bfmopa za1.s, p0/m, p0/m, z5.h, z6.h\n"
            "bfmopa za2.s, p0/m, p0/m, z4.h, z7.h\n"
            "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
            "bfmopa za0.s, p0/m, p0/m, z16.h, z18.h\n"
            "bfmopa za1.s, p0/m, p0/m, z17.h, z18.h\n"
            "bfmopa za2.s, p0/m, p0/m, z16.h, z19.h\n"
            "bfmopa za3.s, p0/m, p0/m, z17.h, z19.h\n"
            "bfmopa za0.s, p0/m, p0/m, z20.h, z22.h\n"
            "bfmopa za1.s, p0/m, p0/m, z21.h, z22.h\n"
            "bfmopa za2.s, p0/m, p0/m, z20.h, z23.h\n"
            "bfmopa za3.s, p0/m, p0/m, z21.h, z23.h\n"
            "mov x3, x2\n"
            "mov w12, #0\n"
            "dup z8.s, #0\n"
            "dup z9.s, #0\n"
            "dup z10.s, #0\n"
            "dup z11.s, #0\n"
            "4:\n"
            // Read the next row into the alternate Z bank while applying
            // ReLU to this row; preserve every accumulator's row order.
            "ld1rqw {z0.s}, p0/z, [x3]\n"
            "ld1rqw {z1.s}, p0/z, [x3, #64]\n"
            "mova z16.s, p0/m, za0h.s[w12, 0]\n"
            "mova z17.s, p0/m, za1h.s[w12, 0]\n"
            "mova z18.s, p0/m, za2h.s[w12, 0]\n"
            "mova z19.s, p0/m, za3h.s[w12, 0]\n"
            "mova z20.s, p0/m, za0h.s[w12, 1]\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "mova z21.s, p0/m, za1h.s[w12, 1]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "mova z22.s, p0/m, za2h.s[w12, 1]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "mova z23.s, p0/m, za3h.s[w12, 1]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z8.s, z16.s, z0.s[0]\n"
            "fmla z9.s, z17.s, z1.s[0]\n"
            "fmla z10.s, z18.s, z0.s[0]\n"
            "fmla z11.s, z19.s, z1.s[0]\n"
            "mova z16.s, p0/m, za0h.s[w12, 2]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "mova z17.s, p0/m, za1h.s[w12, 2]\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "mova z18.s, p0/m, za2h.s[w12, 2]\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "mova z19.s, p0/m, za3h.s[w12, 2]\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z8.s, z20.s, z0.s[1]\n"
            "fmla z9.s, z21.s, z1.s[1]\n"
            "fmla z10.s, z22.s, z0.s[1]\n"
            "fmla z11.s, z23.s, z1.s[1]\n"
            "mova z20.s, p0/m, za0h.s[w12, 3]\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "mova z21.s, p0/m, za1h.s[w12, 3]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "mova z22.s, p0/m, za2h.s[w12, 3]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "mova z23.s, p0/m, za3h.s[w12, 3]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z8.s, z16.s, z0.s[2]\n"
            "fmla z9.s, z17.s, z1.s[2]\n"
            "fmla z10.s, z18.s, z0.s[2]\n"
            "fmla z11.s, z19.s, z1.s[2]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z8.s, z20.s, z0.s[3]\n"
            "fmla z9.s, z21.s, z1.s[3]\n"
            "fmla z10.s, z22.s, z0.s[3]\n"
            "fmla z11.s, z23.s, z1.s[3]\n"
            "add w12, w12, #4\n"
            "add x3, x3, #16\n"
            "cmp w12, #12\n"
            "b.ne 4b\n"
            "ld1rqw {z4.s}, p0/z, [x3]\n"
            "ld1rqw {z5.s}, p0/z, [x3, #64]\n"
            "mova z16.s, p0/m, za0h.s[w12, 0]\n"
            "mova z17.s, p0/m, za1h.s[w12, 0]\n"
            "mova z18.s, p0/m, za2h.s[w12, 0]\n"
            "mova z19.s, p0/m, za3h.s[w12, 0]\n"
            "mova z20.s, p0/m, za0h.s[w12, 1]\n"
            "mova z21.s, p0/m, za1h.s[w12, 1]\n"
            "mova z22.s, p0/m, za2h.s[w12, 1]\n"
            "mova z23.s, p0/m, za3h.s[w12, 1]\n"
            "mova z24.s, p0/m, za0h.s[w12, 2]\n"
            "mova z25.s, p0/m, za1h.s[w12, 2]\n"
            "mova z26.s, p0/m, za2h.s[w12, 2]\n"
            "mova z27.s, p0/m, za3h.s[w12, 2]\n"
            "mova z28.s, p0/m, za0h.s[w12, 3]\n"
            "mova z29.s, p0/m, za1h.s[w12, 3]\n"
            "mova z30.s, p0/m, za2h.s[w12, 3]\n"
            "mova z31.s, p0/m, za3h.s[w12, 3]\n"
            "ldr x20, [%[tasks], #24]\n"
            "ldp x21, x22, [%[tasks], #32]\n"
            "add x23, x23, #1\n"
            "add %[tasks], %[tasks], #48\n"
            "subs %[count], %[count], #1\n"
            "b.ne 1b\n"
            "fmax z16.s, p0/m, z16.s, #0.0\n"
            "fmla z8.s, z16.s, z4.s[0]\n"
            "fmax z17.s, p0/m, z17.s, #0.0\n"
            "fmla z9.s, z17.s, z5.s[0]\n"
            "fmax z18.s, p0/m, z18.s, #0.0\n"
            "fmla z10.s, z18.s, z4.s[0]\n"
            "fmax z19.s, p0/m, z19.s, #0.0\n"
            "fmla z11.s, z19.s, z5.s[0]\n"
            "fmax z20.s, p0/m, z20.s, #0.0\n"
            "fmla z8.s, z20.s, z4.s[1]\n"
            "fmax z21.s, p0/m, z21.s, #0.0\n"
            "fmla z9.s, z21.s, z5.s[1]\n"
            "fmax z22.s, p0/m, z22.s, #0.0\n"
            "fmla z10.s, z22.s, z4.s[1]\n"
            "fmax z23.s, p0/m, z23.s, #0.0\n"
            "fmla z11.s, z23.s, z5.s[1]\n"
            "fmax z24.s, p0/m, z24.s, #0.0\n"
            "fmla z8.s, z24.s, z4.s[2]\n"
            "fmax z25.s, p0/m, z25.s, #0.0\n"
            "fmla z9.s, z25.s, z5.s[2]\n"
            "fmax z26.s, p0/m, z26.s, #0.0\n"
            "fmla z10.s, z26.s, z4.s[2]\n"
            "fmax z27.s, p0/m, z27.s, #0.0\n"
            "fmla z11.s, z27.s, z5.s[2]\n"
            "fmax z28.s, p0/m, z28.s, #0.0\n"
            "fmla z8.s, z28.s, z4.s[3]\n"
            "fmax z29.s, p0/m, z29.s, #0.0\n"
            "fmla z9.s, z29.s, z5.s[3]\n"
            "fmax z30.s, p0/m, z30.s, #0.0\n"
            "fmla z10.s, z30.s, z4.s[3]\n"
            "fmax z31.s, p0/m, z31.s, #0.0\n"
            "fmla z11.s, z31.s, z5.s[3]\n"
            "fadd z14.s, z8.s, z9.s\n"
            "fadd z15.s, z10.s, z11.s\n"
            "fadd z14.s, z12.s, z14.s\n"
            "fadd z15.s, z13.s, z15.s\n"
            "whilelt p2.s, xzr, x22\n"
            "whilelt p3.s, xzr, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z14.s}, p2, [x20]\n"
            "mov x10, #16\n"
            "whilelt p2.s, x10, x22\n"
            "whilelt p3.s, x10, x21\n"
            "bic p2.b, p0/z, p2.b, p3.b\n"
            "st1w {z15.s}, p2, [x20, #1, mul vl]\n"
            : [tasks] "+&r"(ptr), [count] "+&r"(count)
            :
            : "x0", "x1", "x2", "x3", "x9", "x10", "x12", "x20", "x21", "x22", "x23",
              "p0", "p2", "p3", "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31", "za", "cc", "memory");
    }
}

// One streaming/ZA lifetime spans the worker's remaining query panels
// and cyclic blocks. Leaves share ZA, clear it before use, and drain their
// delayed epilogue before returning. No computed Q/K values are retained.
__arm_locally_streaming __arm_new("za")
__attribute__((noinline)) inline void batch_h64(
    const bfloat16_t *packed_q,const uint32_t *local_k,const float *weights,float *output,
    int64_t seq,int64_t kv,const int64_t *begin,const int64_t *end,
    int64_t tid,int64_t threads,int64_t block_count)
{
    for(int64_t qb=8;qb<seq;qb+=8) {
        for(int64_t block=tid;block<block_count;block+=threads) {
            const int64_t token_begin=block*128;
            sme_logits_tiles_queries64_pipeline_shared(
                packed_q+qb*64*kDim,local_k+((block-tid)/threads)*8192,
                weights+qb*64,output+qb*kv,std::min(int64_t{8},seq-qb),kv,
                begin+qb,end+qb,token_begin,std::min(int64_t{128},kv-token_begin));
        }
    }
}

inline void run_tiled32_wide_direct(
    const bfloat16_t *__restrict q_data,
    const bfloat16_t *__restrict kv_data,
    const float *__restrict weight_data,
    float *__restrict out_data,
    int64_t seq_len,
    int64_t seq_len_kv,
    const int64_t *__restrict begin_data,
    const int64_t *__restrict end_data)
{
    constexpr int64_t q_stride = 32 * kDim;
    constexpr int64_t block_tokens = 8 * kTileTokens;
    const int64_t block_count = (seq_len_kv + block_tokens - 1) / block_tokens;
    // Ordinary new[] only guarantees fundamental alignment. A misaligned
    // packed-Q base makes every 64-byte vector straddle cache lines. Keep
    // ownership of the original allocation while aligning the usable base.
    // Reuse allocation capacity, never Q values: every invocation packs its input.
    static thread_local std::unique_ptr<bfloat16_t[]> packed_q_storage;
    static thread_local size_t packed_q_capacity = 0;
    const size_t packed_q_required = static_cast<size_t>(seq_len) * q_stride + 31;
    if (packed_q_required > packed_q_capacity) {
        packed_q_storage.reset(new bfloat16_t[packed_q_required]);
        packed_q_capacity = packed_q_required;
    }
    bfloat16_t *const packed_q = reinterpret_cast<bfloat16_t *>(
        (reinterpret_cast<uintptr_t>(packed_q_storage.get()) + 63) & ~uintptr_t{63});

    // Target: Linux 4 KiB base pages, 2 MiB transparent huge pages.
    // Only one worker initiates a write in each huge-page-sized interval.
    // Distinct intervals fault concurrently; no output value is reused.
    constexpr uintptr_t first_touch_bytes=2*1024*1024;
    const uintptr_t output_begin=reinterpret_cast<uintptr_t>(out_data);
    const uintptr_t output_end=output_begin+static_cast<size_t>(seq_len)*seq_len_kv*sizeof(float);
    const uintptr_t page_base=output_begin/first_touch_bytes*first_touch_bytes;
    const int64_t touch_count=output_end>output_begin
        ? (output_end-page_base+first_touch_bytes-1)/first_touch_bytes : 0;
    #pragma omp parallel
    {
        // Assign first writes to workers with fewer static Q/K tasks.
        // Each huge-page interval still has exactly one writer.
        const int64_t touch_threads = omp_get_num_threads();
        const int64_t touch_tid = omp_get_thread_num();
        for(int64_t page=touch_threads-1-touch_tid;page<touch_count;page+=touch_threads) {
            const uintptr_t address=std::max(output_begin,page_base+page*first_touch_bytes);
            *reinterpret_cast<volatile float*>(address)=-INFINITY;
        }
        // Pack Q while independent output huge pages are being established.
        #pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < seq_len; ++i) {
            pack_q_pairs<32>(q_data + i * q_stride,
                             packed_q + i * q_stride);
        }

        const int64_t tid = omp_get_thread_num();
        const int64_t threads = omp_get_num_threads();
        // Retain only this worker's cyclic K blocks. A 32-query panel plus
        // these local blocks fits the private 768 KiB L2 on the target CPU.
        constexpr int64_t words_per_block = 8 * kDimPairs * kTileTokens;
        const int64_t local_blocks = block_count > tid
            ? (block_count - 1 - tid) / threads + 1 : 0;
        static thread_local std::unique_ptr<uint32_t[]> local_storage;
        static thread_local int64_t local_capacity = 0;
        const int64_t required_words = local_blocks * words_per_block + 15;
        if (required_words > local_capacity) {
            local_storage.reset(new uint32_t[required_words]);
            local_capacity = required_words;
        }
        uint32_t *local_k = reinterpret_cast<uint32_t *>(
            (reinterpret_cast<uintptr_t>(local_storage.get()) + 63) & ~uintptr_t{63});
        for (int64_t block = tid; block < block_count; block += threads) {
            uint32_t *k_tile = local_k + ((block - tid) / threads) * words_per_block;
            const int64_t token_begin = block * block_tokens;
            const int64_t token_count = std::min(block_tokens, seq_len_kv - token_begin);
            const bfloat16_t *kv = kv_data + token_begin * kDim;
            if (token_count < block_tokens) {
                // The compute loop may read inactive lanes of this final
                // block, so initialize them rather than reading indeterminate
                // BF16 data. Only one block per invocation needs padding.
                std::fill_n(k_tile, 8 * kDimPairs * kTileTokens, uint32_t{0});
            }
            for (int64_t chunk = 0; chunk < token_count; chunk += 4 * kTileTokens) {
                const int64_t chunk_count = std::min<int64_t>(4 * kTileTokens,
                    token_count - chunk);
                const bfloat16_t *chunk_src = kv + chunk * kDim;
                uint32_t *chunk_dst = k_tile + chunk * kDimPairs;
                if (chunk_count == 4 * kTileTokens) {
                    pack_k_block_sme(chunk_src, chunk_dst);
                } else {
                    int64_t tile = 0;
                    for (; (tile + 2) * kTileTokens <= chunk_count; tile += 2) {
                        pack_k_tiles_full2(chunk_src + tile * kTileTokens * kDim,
                            chunk_src + (tile + 1) * kTileTokens * kDim,
                            chunk_dst + tile * kDimPairs * kTileTokens);
                    }
                    for (; tile * kTileTokens < chunk_count; ++tile) {
                        const int64_t count = std::min(kTileTokens,
                            chunk_count - tile * kTileTokens);
                        uint32_t *dst = chunk_dst + tile * kDimPairs * kTileTokens;
                        const bfloat16_t *src = chunk_src + tile * kTileTokens * kDim;
                        if (count == kTileTokens) pack_k_tile_full(src, dst);
                        else pack_k_tile_tail(src, count, dst);
                    }
                }
            }

        }

        // Output first writes, Q, and private K are disjoint. Publish them
        // before output stores. Invalid and valid output ranges never overlap,
        // so mask filling needs no second barrier.
        #pragma omp barrier
        #pragma omp for schedule(static) nowait
        for(int64_t i=0;i<seq_len;++i) {
            const int64_t begin = std::clamp(begin_data[i], int64_t{0}, seq_len_kv);
            const int64_t end = std::clamp(end_data[i], int64_t{0}, seq_len_kv);
            float *row = out_data + i * seq_len_kv;
            if (begin >= end) {
                output_sve_fill(row, row + seq_len_kv, -INFINITY);
            } else {
                output_sve_fill(row, row + begin, -INFINITY);
                output_sve_fill(row + end, row + seq_len_kv, -INFINITY);
            }
        }

        // Query panel ownership is identical for every worker; output token
        // ownership stays cyclic and disjoint. No extra barrier is needed.
        for (int64_t qb = 0; qb < seq_len; qb += 32) {
            const int64_t nq = std::min(int64_t{32}, seq_len - qb);
            for (int64_t block = tid; block < block_count; block += threads) {
                const int64_t token_begin = block * block_tokens;
                const int64_t token_count = std::min(block_tokens, seq_len_kv - token_begin);
                const uint32_t *k_tile = local_k + ((block - tid) / threads) * words_per_block;
                sme_logits_tiles_queries32_wide(
                    packed_q + qb * q_stride, k_tile, weight_data + qb * 32,
                    out_data + qb * seq_len_kv, nq, seq_len_kv,
                    begin_data + qb, end_data + qb, token_begin, token_count);

            }
        }
    }
}

// Split 64 heads into two square ZA panels, each sharing Q across 32 tokens.
// Compute the first query panel into private output while high tids
// establish real-output pages. Two per-call counters publish disjoint data.
inline void run_tiled32_wide(
    const bfloat16_t *__restrict q_data,
    const bfloat16_t *__restrict kv_data,
    const float *__restrict weight_data,
    float *__restrict out_data,
    int64_t seq_len,
    int64_t seq_len_kv,
    const int64_t *__restrict begin_data,
    const int64_t *__restrict end_data)
{
    // Use 32 queries of private output; avoid overhead for small inputs.
    // The original driver remains the fallback, including empty shapes.
    if (seq_len < 64 || seq_len > 128 || seq_len_kv < 4096 || seq_len_kv > 16384 ||
        omp_get_max_threads() < 2 || omp_in_parallel()) {
        run_tiled32_wide_direct(q_data, kv_data, weight_data, out_data,
            seq_len, seq_len_kv, begin_data, end_data);
        return;
    }
    constexpr int64_t q_stride = 32 * kDim;
    constexpr int64_t block_tokens = 8 * kTileTokens;
    constexpr int64_t words_per_block = 8 * kDimPairs * kTileTokens;
    const int64_t block_count = (seq_len_kv + block_tokens - 1) / block_tokens;
    bfloat16_t *const packed_q = fresh_packed_q<32>(seq_len);
    constexpr uintptr_t page_bytes = 2 * 1024 * 1024;
    const uintptr_t output_begin = reinterpret_cast<uintptr_t>(out_data);
    const uintptr_t output_end = output_begin + static_cast<size_t>(seq_len) * seq_len_kv * sizeof(float);
    const uintptr_t page_base = output_begin / page_bytes * page_bytes;
    const int64_t page_count = (output_end - page_base + page_bytes - 1) / page_bytes;
    // Workers keep the same K arenas and initial scratch ownership. Publish
    // each completed K block; former page workers borrow immutable K only
    // for later query panels, using an exclusive per-task claim.
    const int64_t later_panels=(seq_len+32-1)/32-1;
    std::unique_ptr<const uint32_t *[]> shared_k(new const uint32_t *[block_count]);
    std::unique_ptr<std::atomic<uint8_t>[]> k_ready(new std::atomic<uint8_t>[block_count]);
    std::unique_ptr<std::atomic<uint8_t>[]> claimed(new std::atomic<uint8_t>[later_panels*block_count]);
    for(int64_t i=0;i<block_count;++i) k_ready[i].store(0,std::memory_order_relaxed);
    for(int64_t i=0;i<later_panels*block_count;++i) claimed[i].store(0,std::memory_order_relaxed);
    alignas(64) std::atomic<int64_t> q_ready{0};
    alignas(64) std::atomic<int64_t> touch_ready{0};
    #pragma omp parallel
    {
        const int64_t tid = omp_get_thread_num();
        const int64_t team = omp_get_num_threads();
        // Always retain one compute participant if the runtime shrinks the
        // team. Touch workers cover extra pages cyclically in that case.
        const int64_t touch_threads = std::min(page_count, team - 1);
        const int64_t compute_threads = team - touch_threads;
        const bool compute = tid < compute_threads;
        if (!compute) {
            for (int64_t page = team - 1 - tid; page < page_count; page += touch_threads) {
                const uintptr_t address = std::max(output_begin, page_base + page * page_bytes);
                *reinterpret_cast<volatile float *>(address) = -INFINITY;
            }
            touch_ready.fetch_add(1, std::memory_order_acq_rel);
        } else if (touch_threads == 0) {
            // A runtime-reduced single-thread team has nobody to wait for.
            for (int64_t page = 0; page < page_count; ++page) {
                const uintptr_t address = std::max(output_begin, page_base + page * page_bytes);
                *reinterpret_cast<volatile float *>(address) = -INFINITY;
            }
        }
        uint32_t *local_k = nullptr;
        float *scratch = nullptr;
        const bool has_block = compute && tid < block_count;
        if (compute) {
            const int64_t nq = seq_len / compute_threads;
            const int64_t extra = seq_len % compute_threads;
            const int64_t q_begin = tid * nq + std::min(tid, extra);
            const int64_t q_end = q_begin + nq + (tid < extra);
            for (int64_t i = q_begin; i < q_end; ++i)
                pack_q_pairs<32>(q_data + i * q_stride, packed_q + i * q_stride);
            q_ready.fetch_add(1, std::memory_order_acq_rel);
            const int64_t local_blocks = has_block ? (block_count - 1 - tid) / compute_threads + 1 : 0;
            static thread_local std::unique_ptr<uint32_t[]> local_storage;
            static thread_local int64_t local_capacity = 0;
            static thread_local std::unique_ptr<float[]> scratch_storage;
            static thread_local int64_t scratch_capacity = 0;
            const int64_t required_words = local_blocks * words_per_block + 15;
            if (required_words > local_capacity) {
                local_storage.reset(new uint32_t[required_words]);
                local_capacity = required_words;
            }
            local_k = reinterpret_cast<uint32_t *>(
                (reinterpret_cast<uintptr_t>(local_storage.get()) + 63) & ~uintptr_t{63});
            if (has_block) {
                const int64_t needed = local_blocks * 32 * block_tokens + 15;
                if (needed > scratch_capacity) {
                    scratch_storage.reset(new float[needed]);
                    scratch_capacity = needed;
                }
                scratch = reinterpret_cast<float *>(
                    (reinterpret_cast<uintptr_t>(scratch_storage.get()) + 63) & ~uintptr_t{63});
            }
            for (int64_t block = tid; block < block_count; block += compute_threads) {
                uint32_t *k_tile = local_k + ((block - tid) / compute_threads) * words_per_block;
                const int64_t token_begin = block * block_tokens;
                const int64_t token_count = std::min(block_tokens, seq_len_kv - token_begin);
            const bfloat16_t *kv = kv_data + token_begin * kDim;
            if (token_count < block_tokens) {
                // The compute loop may read inactive lanes of this final
                // block, so initialize them rather than reading indeterminate
                // BF16 data. Only one block per invocation needs padding.
                std::fill_n(k_tile, 8 * kDimPairs * kTileTokens, uint32_t{0});
            }
            for (int64_t chunk = 0; chunk < token_count; chunk += 4 * kTileTokens) {
                const int64_t chunk_count = std::min<int64_t>(4 * kTileTokens,
                    token_count - chunk);
                const bfloat16_t *chunk_src = kv + chunk * kDim;
                uint32_t *chunk_dst = k_tile + chunk * kDimPairs;
                if (chunk_count == 4 * kTileTokens) {
                    pack_k_block_sme(chunk_src, chunk_dst);
                } else {
                    int64_t tile = 0;
                    for (; (tile + 2) * kTileTokens <= chunk_count; tile += 2) {
                        pack_k_tiles_full2(chunk_src + tile * kTileTokens * kDim,
                            chunk_src + (tile + 1) * kTileTokens * kDim,
                            chunk_dst + tile * kDimPairs * kTileTokens);
                    }
                    for (; tile * kTileTokens < chunk_count; ++tile) {
                        const int64_t count = std::min(kTileTokens,
                            chunk_count - tile * kTileTokens);
                        uint32_t *dst = chunk_dst + tile * kDimPairs * kTileTokens;
                        const bfloat16_t *src = chunk_src + tile * kTileTokens * kDim;
                        if (count == kTileTokens) pack_k_tile_full(src, dst);
                        else pack_k_tile_tail(src, count, dst);
                    }
                }
            }

                shared_k[block]=k_tile;
                k_ready[block].store(1,std::memory_order_release);
            }
            while (q_ready.load(std::memory_order_acquire) != compute_threads)
                asm volatile("yield" ::: "memory");
            // Same qb=0, block-cyclic order as the original kernel traversal.
            for (int64_t block = tid; block < block_count; block += compute_threads) {
                const int64_t token_begin = block * block_tokens;
                const int64_t token_count = std::min(block_tokens, seq_len_kv - token_begin);
                const int64_t slot = (block - tid) / compute_threads;
                const uint32_t *k_tile = local_k + slot * words_per_block;
                sme_logits_tiles_queries32_wide<true>(
                    packed_q, k_tile, weight_data, scratch + slot * 32 * block_tokens,
                    32, seq_len_kv, begin_data, end_data, token_begin, token_count,
                    block_tokens, token_begin);
            }
        }
        while (touch_ready.load(std::memory_order_acquire) != touch_threads)
            asm volatile("yield" ::: "memory");
        // All T participants fill disjoint row ranges, after every first write.
        const int64_t rows = seq_len / team, remainder = seq_len % team;
        const int64_t row_begin = tid * rows + std::min(tid, remainder);
        const int64_t row_end = row_begin + rows + (tid < remainder);
        for (int64_t i = row_begin; i < row_end; ++i) {
            const int64_t begin = std::clamp(begin_data[i], int64_t{0}, seq_len_kv);
            const int64_t end = std::clamp(end_data[i], int64_t{0}, seq_len_kv);
            float *row = out_data + i * seq_len_kv;
            if (begin >= end) output_sve_fill(row, row + seq_len_kv, -INFINITY);
            else {
                output_sve_fill(row, row + begin, -INFINITY);
                output_sve_fill(row + end, row + seq_len_kv, -INFINITY);
            }
        }
        if (compute) {
            for (int64_t block = tid; block < block_count; block += compute_threads) {
                const int64_t slot = (block - tid) / compute_threads;
                const int64_t first = block * block_tokens;
                const int64_t last = std::min(first + block_tokens, seq_len_kv);
                const float *panel = scratch + slot * 32 * block_tokens;
                for (int64_t i = 0; i < 32; ++i) {
                    const int64_t lo = std::max(first, std::max(begin_data[i], int64_t{0}));
                    const int64_t hi = std::min(last, std::min(end_data[i], seq_len_kv));
                    if (lo < hi) output_sve_copy(panel + i * block_tokens + (lo - first),
                                            hi - lo, out_data + i * seq_len_kv + lo);
                }
            }
        }
        if (compute) {
            batch_h32<false>(
                packed_q, local_k, shared_k.get(), weight_data, out_data,
                seq_len, seq_len_kv, begin_data, end_data, tid,
                compute_threads, touch_threads, block_count,
                k_ready.get(), claimed.get());
        } else {
            while(q_ready.load(std::memory_order_acquire)!=compute_threads)
                asm volatile("yield" ::: "memory");
            batch_h32<true>(
                packed_q, local_k, shared_k.get(), weight_data, out_data,
                seq_len, seq_len_kv, begin_data, end_data, tid,
                compute_threads, touch_threads, block_count,
                k_ready.get(), claimed.get());
        }
    }
}




inline void run_tiled64_square_direct(
    const bfloat16_t *__restrict q_data,
    const bfloat16_t *__restrict kv_data,
    const float *__restrict weight_data,
    float *__restrict out_data,
    int64_t seq_len,
    int64_t seq_len_kv,
    const int64_t *__restrict begin_data,
    const int64_t *__restrict end_data)
{
    constexpr int64_t q_stride = 64 * kDim;
    constexpr int64_t block_tokens = 8 * kTileTokens;
    const int64_t block_count = (seq_len_kv + block_tokens - 1) / block_tokens;
    // Ordinary new[] only guarantees fundamental alignment. A misaligned
    // packed-Q base makes every 64-byte vector straddle cache lines. Keep
    // ownership of the original allocation while aligning the usable base.
    std::unique_ptr<bfloat16_t[]> packed_q_storage(new bfloat16_t[
        static_cast<size_t>(seq_len) * q_stride + 31]);
    bfloat16_t *const packed_q = reinterpret_cast<bfloat16_t *>(
        (reinterpret_cast<uintptr_t>(packed_q_storage.get()) + 63) & ~uintptr_t{63});

    // Target: Linux 4 KiB base pages, 2 MiB transparent huge pages.
    // Only one worker initiates a write in each huge-page-sized interval.
    // Distinct intervals fault concurrently; no output value is reused.
    constexpr uintptr_t first_touch_bytes=2*1024*1024;
    const uintptr_t output_begin=reinterpret_cast<uintptr_t>(out_data);
    const uintptr_t output_end=output_begin+static_cast<size_t>(seq_len)*seq_len_kv*sizeof(float);
    const uintptr_t page_base=output_begin/first_touch_bytes*first_touch_bytes;
    const int64_t touch_count=output_end>output_begin
        ? (output_end-page_base+first_touch_bytes-1)/first_touch_bytes : 0;
    #pragma omp parallel
    {
        // Assign first writes to workers with fewer static Q/K tasks.
        // Each huge-page interval still has exactly one writer.
        const int64_t touch_threads = omp_get_num_threads();
        const int64_t touch_tid = omp_get_thread_num();
        for(int64_t page=touch_threads-1-touch_tid;page<touch_count;page+=touch_threads) {
            const uintptr_t address=std::max(output_begin,page_base+page*first_touch_bytes);
            *reinterpret_cast<volatile float*>(address)=-INFINITY;
        }
        // Pack the two head panels, then publish them at the shared barrier.
        #pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < seq_len; ++i) {
            // Group-major Q lets each 32x32 kernel stream a contiguous 8 KiB panel.
            for (int group = 0; group < 2; ++group)
                pack_q_pairs<32>(q_data + i * q_stride + group * 32 * kDim,
                                 packed_q + i * q_stride + group * 32 * kDim);
        }

        #pragma omp barrier
        // Invalid and valid output ranges are disjoint. Q and first writes
        // were published above; final parallel join waits for all masks.
        #pragma omp for schedule(static) nowait
        for(int64_t i=0;i<seq_len;++i) {
            const int64_t begin = std::clamp(begin_data[i], int64_t{0}, seq_len_kv);
            const int64_t end = std::clamp(end_data[i], int64_t{0}, seq_len_kv);
            float *row = out_data + i * seq_len_kv;
            if (begin >= end) {
                output_sve_fill(row, row + seq_len_kv, -INFINITY);
            } else {
                output_sve_fill(row, row + begin, -INFINITY);
                output_sve_fill(row + end, row + seq_len_kv, -INFINITY);
            }
        }

        const int64_t tid = omp_get_thread_num();
        const int64_t threads = omp_get_num_threads();
        alignas(64) uint32_t k_tile[8 * kDimPairs * kTileTokens];
        for (int64_t block = tid; block < block_count; block += threads) {

            const int64_t token_begin = block * block_tokens;
            const int64_t token_count = std::min(block_tokens, seq_len_kv - token_begin);
            const bfloat16_t *kv = kv_data + token_begin * kDim;
            if (token_count == block_tokens) {
                // H64 only: one streaming entry for the complete ownership block.
                pack_k_block_sme<true, 8>(kv, k_tile);
            } else {
                if (token_count < block_tokens) {
                    // The compute loop may read inactive lanes of this final
                    // block, so initialize them rather than reading indeterminate
                    // BF16 data. Only one block per invocation needs padding.
                    std::fill_n(k_tile, 8 * kDimPairs * kTileTokens, uint32_t{0});
                }
                for (int64_t chunk = 0; chunk < token_count; chunk += 4 * kTileTokens) {
                    const int64_t chunk_count = std::min<int64_t>(4 * kTileTokens,
                        token_count - chunk);
                    const bfloat16_t *chunk_src = kv + chunk * kDim;
                    uint32_t *chunk_dst = k_tile + chunk * kDimPairs;
                    if (chunk_count == 4 * kTileTokens) {
                        pack_k_block_sme<true>(chunk_src, chunk_dst);
                    } else {
                        int64_t tile = 0;
                        for (; (tile + 2) * kTileTokens <= chunk_count; tile += 2) {
                            pack_k_tiles_full2_contiguous(chunk_src + tile * kTileTokens * kDim,
                                chunk_src + (tile + 1) * kTileTokens * kDim,
                                chunk_dst + tile * kDimPairs * kTileTokens);
                        }
                        for (; tile * kTileTokens < chunk_count; ++tile) {
                            const int64_t count = std::min(kTileTokens,
                                chunk_count - tile * kTileTokens);
                            uint32_t *dst = chunk_dst + tile * kDimPairs * kTileTokens;
                            const bfloat16_t *src = chunk_src + tile * kTileTokens * kDim;
                            if (count == kTileTokens) pack_k_tile_full_contiguous(src, dst);
                            else pack_k_tile_tail(src, count, dst);
                        }
                    }
                }
            }

            sme_logits_tiles_queries64_pipeline(
                packed_q, k_tile, weight_data, out_data,
                seq_len, seq_len_kv, begin_data, end_data, token_begin, token_count);

        }
    }
}

inline void run_tiled64_square(
    const bfloat16_t *__restrict q_data,
    const bfloat16_t *__restrict kv_data,
    const float *__restrict weight_data,
    float *__restrict out_data,
    int64_t seq_len,
    int64_t seq_len_kv,
    const int64_t *__restrict begin_data,
    const int64_t *__restrict end_data)
{
    // Use 8 queries of private output; avoid overhead for small inputs.
    // The original driver remains the fallback, including empty shapes.
    if (seq_len < 8 || seq_len > 128 || seq_len_kv < 4096 || seq_len_kv > 16384 ||
        omp_get_max_threads() < 2 || omp_in_parallel()) {
        run_tiled64_square_direct(q_data, kv_data, weight_data, out_data,
            seq_len, seq_len_kv, begin_data, end_data);
        return;
    }
    constexpr int64_t q_stride = 64 * kDim;
    constexpr int64_t block_tokens = 8 * kTileTokens;
    constexpr int64_t words_per_block = 8 * kDimPairs * kTileTokens;
    const int64_t block_count = (seq_len_kv + block_tokens - 1) / block_tokens;
    bfloat16_t *const packed_q = fresh_packed_q<64>(seq_len);
    constexpr uintptr_t page_bytes = 2 * 1024 * 1024;
    const uintptr_t output_begin = reinterpret_cast<uintptr_t>(out_data);
    const uintptr_t output_end = output_begin + static_cast<size_t>(seq_len) * seq_len_kv * sizeof(float);
    const uintptr_t page_base = output_begin / page_bytes * page_bytes;
    const int64_t page_count = (output_end - page_base + page_bytes - 1) / page_bytes;
    alignas(64) std::atomic<int64_t> q_ready{0};
    alignas(64) std::atomic<int64_t> touch_ready{0};
    #pragma omp parallel
    {
        const int64_t tid = omp_get_thread_num();
        const int64_t team = omp_get_num_threads();
        // Always retain one compute participant if the runtime shrinks the
        // team. Touch workers cover extra pages cyclically in that case.
        // H64: serialize the few output-page faults on one helper while
        // retaining the other workers for K packing and SME computation.
        // H32 keeps its separate, page-parallel first-touch policy.
        const int64_t touch_threads = std::min<int64_t>({page_count, team - 1, 1});
        const int64_t compute_threads = team - touch_threads;
        const bool compute = tid < compute_threads;
        if (!compute) {
            for (int64_t page = team - 1 - tid; page < page_count; page += touch_threads) {
                const uintptr_t address = std::max(output_begin, page_base + page * page_bytes);
                *reinterpret_cast<volatile float *>(address) = -INFINITY;
            }
            touch_ready.fetch_add(1, std::memory_order_acq_rel);
        } else if (touch_threads == 0) {
            // A runtime-reduced single-thread team has nobody to wait for.
            for (int64_t page = 0; page < page_count; ++page) {
                const uintptr_t address = std::max(output_begin, page_base + page * page_bytes);
                *reinterpret_cast<volatile float *>(address) = -INFINITY;
            }
        }
        uint32_t *local_k = nullptr;
        float *scratch = nullptr;
        const bool has_block = compute && tid < block_count;
        if (compute) {
            const int64_t nq = seq_len / compute_threads;
            const int64_t extra = seq_len % compute_threads;
            const int64_t q_begin = tid * nq + std::min(tid, extra);
            const int64_t q_end = q_begin + nq + (tid < extra);
            for (int64_t i = q_begin; i < q_end; ++i) {
                for (int group = 0; group < 2; ++group)
                    pack_q_pairs<32>(q_data + i * q_stride + group * 32 * kDim,
                                     packed_q + i * q_stride + group * 32 * kDim);
            }
            q_ready.fetch_add(1, std::memory_order_acq_rel);
            const int64_t local_blocks = has_block ? (block_count - 1 - tid) / compute_threads + 1 : 0;
            static thread_local std::unique_ptr<uint32_t[]> local_storage;
            static thread_local int64_t local_capacity = 0;
            static thread_local std::unique_ptr<float[]> scratch_storage;
            static thread_local int64_t scratch_capacity = 0;
            const int64_t required_words = local_blocks * words_per_block + 15;
            if (required_words > local_capacity) {
                local_storage.reset(new uint32_t[required_words]);
                local_capacity = required_words;
            }
            local_k = reinterpret_cast<uint32_t *>(
                (reinterpret_cast<uintptr_t>(local_storage.get()) + 63) & ~uintptr_t{63});
            if (has_block) {
                const int64_t needed = local_blocks * 8 * block_tokens + 15;
                if (needed > scratch_capacity) {
                    scratch_storage.reset(new float[needed]);
                    scratch_capacity = needed;
                }
                scratch = reinterpret_cast<float *>(
                    (reinterpret_cast<uintptr_t>(scratch_storage.get()) + 63) & ~uintptr_t{63});
            }
            for (int64_t block = tid; block < block_count; block += compute_threads) {
                uint32_t *k_tile = local_k + ((block - tid) / compute_threads) * words_per_block;
                const int64_t token_begin = block * block_tokens;
                const int64_t token_count = std::min(block_tokens, seq_len_kv - token_begin);
            const bfloat16_t *kv = kv_data + token_begin * kDim;
            if (token_count < block_tokens) {
                // The compute loop may read inactive lanes of this final
                // block, so initialize them rather than reading indeterminate
                // BF16 data. Only one block per invocation needs padding.
                std::fill_n(k_tile, 8 * kDimPairs * kTileTokens, uint32_t{0});
            }
            for (int64_t chunk = 0; chunk < token_count; chunk += 4 * kTileTokens) {
                const int64_t chunk_count = std::min<int64_t>(4 * kTileTokens,
                    token_count - chunk);
                const bfloat16_t *chunk_src = kv + chunk * kDim;
                uint32_t *chunk_dst = k_tile + chunk * kDimPairs;
                if (chunk_count == 4 * kTileTokens) {
                    pack_k_block_sme(chunk_src, chunk_dst);
                } else {
                    int64_t tile = 0;
                    for (; (tile + 2) * kTileTokens <= chunk_count; tile += 2) {
                        pack_k_tiles_full2(chunk_src + tile * kTileTokens * kDim,
                            chunk_src + (tile + 1) * kTileTokens * kDim,
                            chunk_dst + tile * kDimPairs * kTileTokens);
                    }
                    for (; tile * kTileTokens < chunk_count; ++tile) {
                        const int64_t count = std::min(kTileTokens,
                            chunk_count - tile * kTileTokens);
                        uint32_t *dst = chunk_dst + tile * kDimPairs * kTileTokens;
                        const bfloat16_t *src = chunk_src + tile * kTileTokens * kDim;
                        if (count == kTileTokens) pack_k_tile_full(src, dst);
                        else pack_k_tile_tail(src, count, dst);
                    }
                }
            }

            }
            while (q_ready.load(std::memory_order_acquire) != compute_threads)
                asm volatile("yield" ::: "memory");
            // Same qb=0, block-cyclic order as the original kernel traversal.
            for (int64_t block = tid; block < block_count; block += compute_threads) {
                const int64_t token_begin = block * block_tokens;
                const int64_t token_count = std::min(block_tokens, seq_len_kv - token_begin);
                const int64_t slot = (block - tid) / compute_threads;
                const uint32_t *k_tile = local_k + slot * words_per_block;
                sme_logits_tiles_queries64_pipeline<true>(
                    packed_q, k_tile, weight_data, scratch + slot * 8 * block_tokens,
                    8, seq_len_kv, begin_data, end_data, token_begin, token_count,
                    block_tokens, token_begin);
            }
        }
        while (touch_ready.load(std::memory_order_acquire) != touch_threads)
            asm volatile("yield" ::: "memory");
        // All T participants fill disjoint row ranges, after every first write.
        const int64_t rows = seq_len / team, remainder = seq_len % team;
        const int64_t row_begin = tid * rows + std::min(tid, remainder);
        const int64_t row_end = row_begin + rows + (tid < remainder);
        for (int64_t i = row_begin; i < row_end; ++i) {
            const int64_t begin = std::clamp(begin_data[i], int64_t{0}, seq_len_kv);
            const int64_t end = std::clamp(end_data[i], int64_t{0}, seq_len_kv);
            float *row = out_data + i * seq_len_kv;
            if (begin >= end) output_sve_fill(row, row + seq_len_kv, -INFINITY);
            else {
                output_sve_fill(row, row + begin, -INFINITY);
                output_sve_fill(row + end, row + seq_len_kv, -INFINITY);
            }
        }
        if (compute) {
            for (int64_t block = tid; block < block_count; block += compute_threads) {
                const int64_t slot = (block - tid) / compute_threads;
                const int64_t first = block * block_tokens;
                const int64_t last = std::min(first + block_tokens, seq_len_kv);
                const float *panel = scratch + slot * 8 * block_tokens;
                for (int64_t i = 0; i < 8; ++i) {
                    const int64_t lo = std::max(first, std::max(begin_data[i], int64_t{0}));
                    const int64_t hi = std::min(last, std::min(end_data[i], seq_len_kv));
                    if (lo < hi) output_sve_copy(panel + i * block_tokens + (lo - first),
                                            hi - lo, out_data + i * seq_len_kv + lo);
                }
            }
        }
        if (compute) {
            batch_h64(packed_q,local_k,weight_data,out_data,
                seq_len,seq_len_kv,begin_data,end_data,tid,compute_threads,block_count);

        }
    }
}


template <bool Prefetch = false, int Tiles16 = 4>
__attribute__((noinline)) inline void fused_pack_k(
    const bfloat16_t *__restrict src, uint32_t *__restrict dst) __arm_streaming __arm_inout("za")
{
    const svbool_t pg=svptrue_b32();
    const uint32_t *s=reinterpret_cast<const uint32_t *>(src);
    #pragma clang loop unroll(disable)
    for(int t=0;t<Tiles16;++t) {
        if constexpr (Prefetch) {
            if (t + 1 < Tiles16)
                __builtin_prefetch(s + (t + 1) * 16 * 64, 0, 3);
        }
        #pragma clang loop unroll(disable)
        for(int r=0;r<16;++r) {
            const uint32_t *row=s+(t*16+r)*64;
            svld1_hor_za32(0,r,pg,row);
            svld1_hor_za32(1,r,pg,row+16);
            svld1_hor_za32(2,r,pg,row+32);
            svld1_hor_za32(3,r,pg,row+48);
        }
        #pragma clang loop unroll(disable)
        for(int c=0;c<16;++c) {
            uint32_t *d=dst+t*1024+c*16;
            svst1_ver_za32(0,c,pg,d);
            svst1_ver_za32(1,c,pg,d+256);
            svst1_ver_za32(2,c,pg,d+512);
            svst1_ver_za32(3,c,pg,d+768);
        }
    }
}

__attribute__((always_inline)) inline void fused_fill(float *dst,int64_t n) __arm_streaming __arm_inout("za") {
    const svfloat32_t value=svdup_f32(-INFINITY);
    for(int64_t i=0;i<n;i+=16)svst1_f32(svwhilelt_b32(i,n),dst+i,value);
}
__attribute__((always_inline)) inline void fused_copy(const float *src,float *dst,int64_t n) __arm_streaming __arm_inout("za") {
    for(int64_t i=0;i<n;i+=16){const svbool_t pg=svwhilelt_b32(i,n);svst1_f32(pg,dst+i,svld1_f32(pg,src+i));}
}

struct alignas(64) AdaptiveFlag { uint8_t value; };

template<int Panel> __attribute__((always_inline)) inline void adaptive_flush(
    const float *scratch,float *out,const uint8_t *computed,int64_t seq,int64_t kv,
    const int64_t *begin,const int64_t *end,int64_t tid,int64_t team,int64_t workers,int64_t blocks)
    __arm_streaming __arm_inout("za")
{
    const int64_t rows=seq/team,extra=seq%team;
    const int64_t first_row=tid*rows+std::min(tid,extra),last_row=first_row+rows+(tid<extra);
    for(int64_t i=first_row;i<last_row;++i) {
        const int64_t lo=std::clamp(begin[i],int64_t{0},kv),hi=std::clamp(end[i],int64_t{0},kv);
        float *row=out+i*kv;
        if(lo>=hi)fused_fill(row,kv);else {fused_fill(row,lo);fused_fill(row+hi,kv-hi);}
    }
    const int64_t panels=(seq+Panel-1)/Panel;
    for(int64_t slot=0;slot<blocks;++slot) {
        const int64_t first=(tid+slot*workers)*128,last=first+128;
        for(int64_t p=0;p<panels;++p)if(computed[slot*panels+p])
            for(int64_t i=p*Panel;i<std::min((p+1)*Panel,seq);++i) {
                const int64_t lo=std::max(first,std::max(begin[i],int64_t{0}));
                const int64_t hi=std::min(last,std::min(end[i],kv));
                if(lo<hi)fused_copy(scratch+(slot*seq+i)*128+lo-first,out+i*kv+lo,hi-lo);
            }
    }
}

template<int Heads,int Panel>
__attribute__((noinline)) inline void adaptive_steal_shared(
    const bfloat16_t *q,const uint32_t *const *shared_k,const float *w,float *out,
    int64_t seq,int64_t kv,const int64_t *begin,const int64_t *end,int64_t tid,int64_t blocks,
    AdaptiveFlag *ready,AdaptiveFlag *claimed) __arm_streaming __arm_inout("za")
{
    for(int64_t qb=Panel;qb<seq;qb+=Panel)for(int64_t offset=0;offset<blocks;++offset) {
        const int64_t block=(tid+offset)%blocks,task=(qb/Panel)*blocks+block;
        if(__atomic_load_n(&claimed[task].value,__ATOMIC_RELAXED) ||
           !__atomic_load_n(&ready[block].value,__ATOMIC_ACQUIRE))continue;
        uint8_t expected=0;
        if(!__atomic_compare_exchange_n(&claimed[task].value,&expected,uint8_t{1},false,__ATOMIC_RELAXED,__ATOMIC_RELAXED))continue;
        const int64_t first=block*128,nq=std::min(int64_t{Panel},seq-qb);
        if constexpr(Heads==32)sme_logits_tiles_queries32_wide_shared(
            q+qb*Heads*kDim,shared_k[block],w+qb*Heads,out+qb*kv,nq,kv,begin+qb,end+qb,first,128);
        else sme_logits_tiles_queries64_pipeline_shared(
            q+qb*Heads*kDim,shared_k[block],w+qb*Heads,out+qb*kv,nq,kv,begin+qb,end+qb,first,128);
    }
}

template<int Heads,int Panel>
__arm_locally_streaming __arm_new("za")
__attribute__((noinline)) inline void adaptive_helper(
    const bfloat16_t *q,const uint32_t *const *shared_k,const float *w,float *out,
    int64_t seq,int64_t kv,const int64_t *begin,const int64_t *end,int64_t tid,int64_t blocks,
    AdaptiveFlag *ready,AdaptiveFlag *claimed)
{ adaptive_steal_shared<Heads,Panel>(q,shared_k,w,out,seq,kv,begin,end,tid,blocks,ready,claimed); }

template<int Heads,int Panel>
__arm_locally_streaming __arm_new("za")
__attribute__((noinline)) inline void adaptive_worker(
    const bfloat16_t *q,const bfloat16_t *kv_data,const float *w,float *out,
    const int64_t *begin,const int64_t *end,int64_t seq,int64_t kv,
    int64_t tid,int64_t team,int64_t workers,int64_t blocks,int64_t all_blocks,
    uint32_t *local_k,float *scratch,uint8_t *computed,
    const uint32_t **shared_k,AdaptiveFlag *ready,AdaptiveFlag *claimed,
    const int64_t *q_ready,const int64_t *touch_ready,int64_t touch_threads)
{
    for(int64_t slot=0;slot<blocks;++slot) {
        const int64_t block=tid+slot*workers;
        fused_pack_k<false,8>(kv_data+block*128*kDim,local_k+slot*8192);
        shared_k[block]=local_k+slot*8192;
        __atomic_store_n(&ready[block].value,uint8_t{1},__ATOMIC_RELEASE);
    }
    while(__atomic_load_n(q_ready,__ATOMIC_ACQUIRE)!=workers)asm volatile("yield" ::: "memory");
    const int64_t panels=(seq+Panel-1)/Panel;bool flushed=false;
    for(int64_t qb=0;qb<seq;qb+=Panel) {
        const int64_t nq=std::min(int64_t{Panel},seq-qb);
        const bool direct=__atomic_load_n(touch_ready,__ATOMIC_ACQUIRE)==touch_threads;
        if(direct&&!flushed) {
            adaptive_flush<Panel>(scratch,out,computed,seq,kv,begin,end,tid,team,workers,blocks);flushed=true;
        }
        for(int64_t slot=0;slot<blocks;++slot) {
            const int64_t block=tid+slot*workers,first=block*128;
            if(qb) {
                uint8_t expected=0;const int64_t task=(qb/Panel)*all_blocks+block;
                if(!__atomic_compare_exchange_n(&claimed[task].value,&expected,uint8_t{1},false,__ATOMIC_RELAXED,__ATOMIC_RELAXED))continue;
            }
            if(direct) {
                if constexpr(Heads==32)sme_logits_tiles_queries32_wide_shared(
                    q+qb*Heads*kDim,local_k+slot*8192,w+qb*Heads,out+qb*kv,nq,kv,begin+qb,end+qb,first,128);
                else sme_logits_tiles_queries64_pipeline_shared(
                    q+qb*Heads*kDim,local_k+slot*8192,w+qb*Heads,out+qb*kv,nq,kv,begin+qb,end+qb,first,128);
            } else {
                float *dest=scratch+(slot*seq+qb)*128;
                if constexpr(Heads==32)sme_logits_tiles_queries32_wide_shared<true>(
                    q+qb*Heads*kDim,local_k+slot*8192,w+qb*Heads,dest,nq,kv,begin+qb,end+qb,first,128,128,first);
                else sme_logits_tiles_queries64_pipeline_shared<true>(
                    q+qb*Heads*kDim,local_k+slot*8192,w+qb*Heads,dest,nq,kv,begin+qb,end+qb,first,128,128,first);
                computed[slot*panels+qb/Panel]=1;
            }
        }
    }
    if(!flushed) {
        while(__atomic_load_n(touch_ready,__ATOMIC_ACQUIRE)!=touch_threads)asm volatile("yield" ::: "memory");
        adaptive_flush<Panel>(scratch,out,computed,seq,kv,begin,end,tid,team,workers,blocks);
    }
    adaptive_steal_shared<Heads,Panel>(q,shared_k,w,out,seq,kv,begin,end,tid,all_blocks,ready,claimed);
}

template<int Heads,int Panel> inline void run_adaptive_sharedq(
    const bfloat16_t *q,const bfloat16_t *kv_data,const float *w,float *out,
    const int64_t *begin,const int64_t *end,int64_t seq,int64_t kv)
{
    bfloat16_t *const packed_q=fresh_packed_q<Heads>(seq);
    constexpr uintptr_t page_bytes=2*1024*1024;
    const uintptr_t output_begin=reinterpret_cast<uintptr_t>(out),output_end=output_begin+seq*kv*sizeof(float);
    const uintptr_t page_base=output_begin/page_bytes*page_bytes;
    const int64_t pages=(output_end-page_base+page_bytes-1)/page_bytes,all_blocks=kv/128,panels=(seq+Panel-1)/Panel;
    std::unique_ptr<const uint32_t*[]> shared_k(new const uint32_t*[all_blocks]);
    std::unique_ptr<AdaptiveFlag[]> ready(new AdaptiveFlag[all_blocks]);
    std::unique_ptr<AdaptiveFlag[]> claimed(new AdaptiveFlag[panels*all_blocks]);
    for(int64_t i=0;i<all_blocks;++i)ready[i].value=0;
    for(int64_t i=0;i<panels*all_blocks;++i)claimed[i].value=0;
    alignas(64) int64_t q_ready=0;
    alignas(64) int64_t touch_ready=0;
    #pragma omp parallel
    {
        const int64_t tid=omp_get_thread_num(),team=omp_get_num_threads();
        const int64_t touch_threads=Heads==64?std::min<int64_t>({pages,team-1,1}):std::min(pages,team-1);
        const int64_t workers=team-touch_threads;
        if(tid>=workers) {
            for(int64_t p=team-1-tid;p<pages;p+=touch_threads)
                *reinterpret_cast<volatile float*>(std::max(output_begin,page_base+p*page_bytes))=-INFINITY;
            __atomic_fetch_add(&touch_ready,int64_t{1},__ATOMIC_RELEASE);
            while(__atomic_load_n(&touch_ready,__ATOMIC_ACQUIRE)!=touch_threads)asm volatile("yield" ::: "memory");
            const int64_t rows=seq/team,extra=seq%team;
            const int64_t first=tid*rows+std::min(tid,extra),last=first+rows+(tid<extra);
            for(int64_t i=first;i<last;++i) {
                const int64_t lo=std::clamp(begin[i],int64_t{0},kv),hi=std::clamp(end[i],int64_t{0},kv);
                float *row=out+i*kv;
                if(lo>=hi)std::fill_n(row,kv,-INFINITY);else {std::fill_n(row,lo,-INFINITY);std::fill_n(row+hi,kv-hi,-INFINITY);}
            }
            while(__atomic_load_n(&q_ready,__ATOMIC_ACQUIRE)!=workers)asm volatile("yield" ::: "memory");
            adaptive_helper<Heads,Panel>(packed_q,shared_k.get(),w,out,seq,kv,begin,end,tid,all_blocks,ready.get(),claimed.get());
        } else {
            if(!touch_threads)for(int64_t p=0;p<pages;++p)
                *reinterpret_cast<volatile float*>(std::max(output_begin,page_base+p*page_bytes))=-INFINITY;
            const int64_t rows=seq/workers,extra=seq%workers;
            const int64_t first=tid*rows+std::min(tid,extra),last=first+rows+(tid<extra);
            for(int64_t i=first;i<last;++i)for(int g=0;g<Heads/32;++g)
                pack_q_pairs<32>(q+i*Heads*kDim+g*32*kDim,packed_q+i*Heads*kDim+g*32*kDim);
            __atomic_fetch_add(&q_ready,int64_t{1},__ATOMIC_RELEASE);
            const int64_t blocks=all_blocks>tid?(all_blocks-1-tid)/workers+1:0;
            static thread_local std::unique_ptr<uint32_t[]> k_store;
            static thread_local std::unique_ptr<float[]> s_store;
            static thread_local std::unique_ptr<uint8_t[]> f_store;
            static thread_local int64_t kc=0,sc=0,fc=0;
            const int64_t kn=blocks*8192+15,sn=blocks*seq*128+15,fn=blocks*panels;
            if(kn>kc){k_store.reset(new uint32_t[kn]);kc=kn;}
            if(sn>sc){s_store.reset(new float[sn]);sc=sn;}
            if(fn>fc){f_store.reset(new uint8_t[fn]);fc=fn;}
            std::fill_n(f_store.get(),fn,uint8_t{0});
            auto *kptr=reinterpret_cast<uint32_t*>((reinterpret_cast<uintptr_t>(k_store.get())+63)&~uintptr_t{63});
            auto *sptr=reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(s_store.get())+63)&~uintptr_t{63});
            adaptive_worker<Heads,Panel>(packed_q,kv_data,w,out,begin,end,seq,kv,tid,team,workers,blocks,all_blocks,
                kptr,sptr,f_store.get(),shared_k.get(),ready.get(),claimed.get(),&q_ready,&touch_ready,touch_threads);
        }
    }
}
} // namespace indexer_mqa_detail

inline void indexer_bf16_mqa_logits(
    const Tensor<bfloat16_t, 3> &q,
    const Tensor<bfloat16_t, 2> &kv,
    const Tensor<float, 2> &weights,
    const Tensor<int64_t, 1> &cu_seqlen_ks,
    const Tensor<int64_t, 1> &cu_seqlen_ke,
    const Tensor<float, 2> &logits)
{
    const int64_t seq_len = q.size(0);
    const int64_t num_heads = q.size(1);
    const int64_t dim = q.size(2);
    const int64_t seq_len_kv = kv.size(0);
    FLASH_ASSERT(dim == indexer_mqa_detail::kDim);

    float *__restrict out = logits.data_ptr();
    // Normal SVE VL and streaming SME VL are independent. Both pack and
    // matrix layouts require 512 bits; use the reference if either differs.
    if (svcntw() != 16 || svcntsb() != 64) {
        ref_bf16_mqa_logits<float>(
            q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, logits);
        return;
    }
    if(seq_len<=128 && seq_len_kv>=4096 && seq_len_kv<=16384 && seq_len_kv%128==0 &&
       omp_get_max_threads()>=2 && !omp_in_parallel()) {
        if(num_heads==32 && seq_len>=64) {
            indexer_mqa_detail::run_adaptive_sharedq<32,32>(q.data_ptr(),kv.data_ptr(),weights.data_ptr(),out,
                cu_seqlen_ks.data_ptr(),cu_seqlen_ke.data_ptr(),seq_len,seq_len_kv);return;
        }

    }
    if (num_heads == 32) {
        indexer_mqa_detail::run_tiled32_wide(
            q.data_ptr(), kv.data_ptr(), weights.data_ptr(), out,
            seq_len, seq_len_kv, cu_seqlen_ks.data_ptr(),
            cu_seqlen_ke.data_ptr());
    } else if (num_heads == 64) {
        indexer_mqa_detail::run_tiled64_square(
            q.data_ptr(), kv.data_ptr(), weights.data_ptr(), out,
            seq_len, seq_len_kv, cu_seqlen_ks.data_ptr(),
            cu_seqlen_ke.data_ptr());
    } else {
        ref_bf16_mqa_logits<float>(
            q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, logits);
    }
}
