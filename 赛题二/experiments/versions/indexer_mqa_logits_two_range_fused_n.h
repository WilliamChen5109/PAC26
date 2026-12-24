#pragma once
// INDEXER_SME_BF16_VERSION 2026-07-20 two_range_fused_n

#include <cstdlib>
#include <cstdint>
#include <cassert>
#include <algorithm>
#include <cmath>
#include <arm_bf16.h>
#include <arm_sve.h>
#include <arm_sme.h>
#include <omp.h>

#include "ref_mqa_logits.h"
#include "allocator.h"
#include "Tensor.h"
#include "utils.h"

namespace indexer_mqa_detail {

constexpr int64_t kMaxNextN = 2;
constexpr int64_t kHeads = 64;
constexpr int64_t kDim = 128;
constexpr int64_t kBlockSize = 64;
constexpr int64_t kDimPairs = kDim / 2;
__arm_locally_streaming
__arm_new("za")
__attribute__((noinline))
void sme_bf16_block_reduce(const bfloat16_t *__restrict q_pair,
                           const uint32_t *__restrict k_pairs,
                           const float *__restrict weights,
                           float *__restrict output,
                           int64_t tokens_this_n)
{
    const uint64_t vlw = svcntsw();

    for (uint64_t token_base = 0; token_base < static_cast<uint64_t>(tokens_this_n);
         token_base += vlw) {
        const svbool_t pg_tokens_f32 =
            svwhilelt_b32(token_base, static_cast<uint64_t>(tokens_this_n));
        svfloat32_t acc = svdup_n_f32(0.0f);

        for (uint64_t head_base = 0; head_base < kHeads;
             head_base += vlw * 4) {
            const uint64_t h0 = head_base;
            const uint64_t h1 = std::min<uint64_t>(head_base + vlw, kHeads);
            const uint64_t h2 = std::min<uint64_t>(head_base + vlw * 2, kHeads);
            const uint64_t h3 = std::min<uint64_t>(head_base + vlw * 3, kHeads);
            const uint64_t hn0 = std::min<uint64_t>(vlw, kHeads - h0);
            const uint64_t hn1 = std::min<uint64_t>(vlw, kHeads - h1);
            const uint64_t hn2 = std::min<uint64_t>(vlw, kHeads - h2);
            const uint64_t hn3 = std::min<uint64_t>(vlw, kHeads - h3);
            const uint64_t toks_now = std::min<uint64_t>(vlw,
                static_cast<uint64_t>(tokens_this_n) - token_base);

            const svbool_t pg_h0 = svwhilelt_b16(uint64_t{0}, hn0 * 2);
            const svbool_t pg_h1 = svwhilelt_b16(uint64_t{0}, hn1 * 2);
            const svbool_t pg_h2 = svwhilelt_b16(uint64_t{0}, hn2 * 2);
            const svbool_t pg_h3 = svwhilelt_b16(uint64_t{0}, hn3 * 2);
            const svbool_t pg_tokens_bf16 =
                svwhilelt_b16(uint64_t{0}, toks_now * 2);
            const uint64_t token_tile = token_base / vlw;

            svzero_za();

            for (int64_t p = 0; p < kDimPairs; ++p) {
                const bfloat16_t *__restrict q_base =
                    q_pair + p * kHeads * 2;
                const uint32_t *__restrict kv_ptr =
                    k_pairs + p * kBlockSize + token_tile * vlw;
                const svuint32_t kv_u32 =
                    svld1_u32(pg_tokens_f32, kv_ptr);
                const svbfloat16_t kv = svreinterpret_bf16_u32(kv_u32);
                const svbfloat16_t q0 = svld1_bf16(pg_h0, q_base + h0 * 2);
                const svbfloat16_t q1 = svld1_bf16(pg_h1, q_base + h1 * 2);
                const svbfloat16_t q2 = svld1_bf16(pg_h2, q_base + h2 * 2);
                const svbfloat16_t q3 = svld1_bf16(pg_h3, q_base + h3 * 2);

                svmopa_za32_bf16_m(0, pg_h0, pg_tokens_bf16, q0, kv);
                svmopa_za32_bf16_m(1, pg_h1, pg_tokens_bf16, q1, kv);
                svmopa_za32_bf16_m(2, pg_h2, pg_tokens_bf16, q2, kv);
                svmopa_za32_bf16_m(3, pg_h3, pg_tokens_bf16, q3, kv);
            }

            if (vlw == 16) {
                const svfloat32_t zero = svdup_n_f32(0.0f);
                svfloat32_t acc0 = acc;
                svfloat32_t acc1 = zero;
                svfloat32_t acc2 = zero;
                svfloat32_t acc3 = zero;

                for (uint32_t r = 0; r < 16; ++r) {
                    svfloat32_t score0 = svread_hor_za32_f32_m(
                        zero, pg_tokens_f32, 0, r);
                    score0 = svmax_n_f32_m(pg_tokens_f32, score0, 0.0f);
                    acc0 = svmla_n_f32_m(
                        pg_tokens_f32, acc0, score0, weights[h0 + r]);

                    svfloat32_t score1 = svread_hor_za32_f32_m(
                        zero, pg_tokens_f32, 1, r);
                    score1 = svmax_n_f32_m(pg_tokens_f32, score1, 0.0f);
                    acc1 = svmla_n_f32_m(
                        pg_tokens_f32, acc1, score1, weights[h1 + r]);

                    svfloat32_t score2 = svread_hor_za32_f32_m(
                        zero, pg_tokens_f32, 2, r);
                    score2 = svmax_n_f32_m(pg_tokens_f32, score2, 0.0f);
                    acc2 = svmla_n_f32_m(
                        pg_tokens_f32, acc2, score2, weights[h2 + r]);

                    svfloat32_t score3 = svread_hor_za32_f32_m(
                        zero, pg_tokens_f32, 3, r);
                    score3 = svmax_n_f32_m(pg_tokens_f32, score3, 0.0f);
                    acc3 = svmla_n_f32_m(
                        pg_tokens_f32, acc3, score3, weights[h3 + r]);
                }

                acc0 = svadd_f32_m(pg_tokens_f32, acc0, acc1);
                acc2 = svadd_f32_m(pg_tokens_f32, acc2, acc3);
                acc = svadd_f32_m(pg_tokens_f32, acc0, acc2);
            } else {
#define INDEXER_REDUCE_ZA_TILE(tile, head, count) do { \
    for (uint32_t r = 0; r < static_cast<uint32_t>(count); ++r) { \
        svfloat32_t score = svread_hor_za32_f32_m( \
            svdup_n_f32(0.0f), pg_tokens_f32, (tile), r); \
        score = svmax_n_f32_m(pg_tokens_f32, score, 0.0f); \
        acc = svmla_n_f32_m(pg_tokens_f32, acc, score, weights[(head) + r]); \
    } \
} while (0)

                INDEXER_REDUCE_ZA_TILE(0, h0, hn0);
                INDEXER_REDUCE_ZA_TILE(1, h1, hn1);
                INDEXER_REDUCE_ZA_TILE(2, h2, hn2);
                INDEXER_REDUCE_ZA_TILE(3, h3, hn3);

#undef INDEXER_REDUCE_ZA_TILE
            }
        }

        svst1_f32(pg_tokens_f32, output + token_base, acc);
    }
}

__arm_locally_streaming
__arm_new("za")
__attribute__((noinline))
void sme_bf16_block_reduce_two(const bfloat16_t *__restrict q_pairs,
                               const uint32_t *__restrict k_pairs,
                               const float *__restrict all_weights,
                               float *__restrict output_base,
                               int64_t output_stride,
                               int64_t tokens_first,
                               int64_t tokens_second)
{
    const uint64_t vlw = svcntsw();

    for (int64_t n = 0; n < 2; ++n) {
        const bfloat16_t *__restrict q_pair =
            q_pairs + n * kDimPairs * kHeads * 2;
        const float *__restrict weights = all_weights + n * kHeads;
        float *__restrict output = output_base + n * output_stride;
        const int64_t tokens_this_n = n == 0 ? tokens_first : tokens_second;

        for (uint64_t token_base = 0;
             token_base < static_cast<uint64_t>(tokens_this_n);
             token_base += vlw) {
            const svbool_t pg_tokens_f32 =
                svwhilelt_b32(token_base,
                              static_cast<uint64_t>(tokens_this_n));
            svfloat32_t acc = svdup_n_f32(0.0f);

            for (uint64_t head_base = 0; head_base < kHeads;
                 head_base += vlw * 4) {
                const uint64_t h0 = head_base;
                const uint64_t h1 =
                    std::min<uint64_t>(head_base + vlw, kHeads);
                const uint64_t h2 =
                    std::min<uint64_t>(head_base + vlw * 2, kHeads);
                const uint64_t h3 =
                    std::min<uint64_t>(head_base + vlw * 3, kHeads);
                const uint64_t hn0 =
                    std::min<uint64_t>(vlw, kHeads - h0);
                const uint64_t hn1 =
                    std::min<uint64_t>(vlw, kHeads - h1);
                const uint64_t hn2 =
                    std::min<uint64_t>(vlw, kHeads - h2);
                const uint64_t hn3 =
                    std::min<uint64_t>(vlw, kHeads - h3);
                const uint64_t toks_now = std::min<uint64_t>(
                    vlw, static_cast<uint64_t>(tokens_this_n) - token_base);

                const svbool_t pg_h0 =
                    svwhilelt_b16(uint64_t{0}, hn0 * 2);
                const svbool_t pg_h1 =
                    svwhilelt_b16(uint64_t{0}, hn1 * 2);
                const svbool_t pg_h2 =
                    svwhilelt_b16(uint64_t{0}, hn2 * 2);
                const svbool_t pg_h3 =
                    svwhilelt_b16(uint64_t{0}, hn3 * 2);
                const svbool_t pg_tokens_bf16 =
                    svwhilelt_b16(uint64_t{0}, toks_now * 2);
                const uint64_t token_tile = token_base / vlw;

                svzero_za();

                for (int64_t p = 0; p < kDimPairs; ++p) {
                    const bfloat16_t *__restrict q_base =
                        q_pair + p * kHeads * 2;
                    const uint32_t *__restrict kv_ptr =
                        k_pairs + p * kBlockSize + token_tile * vlw;
                    const svuint32_t kv_u32 =
                        svld1_u32(pg_tokens_f32, kv_ptr);
                    const svbfloat16_t kv =
                        svreinterpret_bf16_u32(kv_u32);
                    const svbfloat16_t q0 =
                        svld1_bf16(pg_h0, q_base + h0 * 2);
                    const svbfloat16_t q1 =
                        svld1_bf16(pg_h1, q_base + h1 * 2);
                    const svbfloat16_t q2 =
                        svld1_bf16(pg_h2, q_base + h2 * 2);
                    const svbfloat16_t q3 =
                        svld1_bf16(pg_h3, q_base + h3 * 2);

                    svmopa_za32_bf16_m(
                        0, pg_h0, pg_tokens_bf16, q0, kv);
                    svmopa_za32_bf16_m(
                        1, pg_h1, pg_tokens_bf16, q1, kv);
                    svmopa_za32_bf16_m(
                        2, pg_h2, pg_tokens_bf16, q2, kv);
                    svmopa_za32_bf16_m(
                        3, pg_h3, pg_tokens_bf16, q3, kv);
                }

                if (vlw == 16) {
                    const svfloat32_t zero = svdup_n_f32(0.0f);
                    svfloat32_t acc0 = acc;
                    svfloat32_t acc1 = zero;
                    svfloat32_t acc2 = zero;
                    svfloat32_t acc3 = zero;

                    for (uint32_t r = 0; r < 16; ++r) {
                        svfloat32_t score0 = svread_hor_za32_f32_m(
                            zero, pg_tokens_f32, 0, r);
                        score0 = svmax_n_f32_m(
                            pg_tokens_f32, score0, 0.0f);
                        acc0 = svmla_n_f32_m(
                            pg_tokens_f32, acc0, score0, weights[h0 + r]);

                        svfloat32_t score1 = svread_hor_za32_f32_m(
                            zero, pg_tokens_f32, 1, r);
                        score1 = svmax_n_f32_m(
                            pg_tokens_f32, score1, 0.0f);
                        acc1 = svmla_n_f32_m(
                            pg_tokens_f32, acc1, score1, weights[h1 + r]);

                        svfloat32_t score2 = svread_hor_za32_f32_m(
                            zero, pg_tokens_f32, 2, r);
                        score2 = svmax_n_f32_m(
                            pg_tokens_f32, score2, 0.0f);
                        acc2 = svmla_n_f32_m(
                            pg_tokens_f32, acc2, score2, weights[h2 + r]);

                        svfloat32_t score3 = svread_hor_za32_f32_m(
                            zero, pg_tokens_f32, 3, r);
                        score3 = svmax_n_f32_m(
                            pg_tokens_f32, score3, 0.0f);
                        acc3 = svmla_n_f32_m(
                            pg_tokens_f32, acc3, score3, weights[h3 + r]);
                    }

                    acc0 = svadd_f32_m(pg_tokens_f32, acc0, acc1);
                    acc2 = svadd_f32_m(pg_tokens_f32, acc2, acc3);
                    acc = svadd_f32_m(pg_tokens_f32, acc0, acc2);
                } else {
#define INDEXER_REDUCE_TWO_ZA_TILE(tile, head, count) do { \
    for (uint32_t r = 0; r < static_cast<uint32_t>(count); ++r) { \
        svfloat32_t score = svread_hor_za32_f32_m( \
            svdup_n_f32(0.0f), pg_tokens_f32, (tile), r); \
        score = svmax_n_f32_m(pg_tokens_f32, score, 0.0f); \
        acc = svmla_n_f32_m( \
            pg_tokens_f32, acc, score, weights[(head) + r]); \
    } \
} while (0)

                    INDEXER_REDUCE_TWO_ZA_TILE(0, h0, hn0);
                    INDEXER_REDUCE_TWO_ZA_TILE(1, h1, hn1);
                    INDEXER_REDUCE_TWO_ZA_TILE(2, h2, hn2);
                    INDEXER_REDUCE_TWO_ZA_TILE(3, h3, hn3);

#undef INDEXER_REDUCE_TWO_ZA_TILE
                }
            }

            svst1_f32(pg_tokens_f32, output + token_base, acc);
        }
    }
}

} // namespace indexer_mqa_detail

inline void indexer_bf16_paged_mqa_logits(
    const Tensor<bfloat16_t, 4>& q,
    const Tensor<bfloat16_t, 4>& kv_cache,
    const Tensor<int64_t, 2>& block_tables,
    const Tensor<int64_t, 1>& context_lens,
    const Tensor<float, 2>& weights,
    const Tensor<float, 2>& output,
    int64_t batch_size,
    int64_t next_n,
    int64_t num_heads,
    int64_t dim,
    int64_t block_size,
    int64_t max_model_len)
{
    using namespace indexer_mqa_detail;

    (void)num_heads;
    (void)dim;
    (void)block_size;

    const bfloat16_t *__restrict q_data = q.data_ptr();
    const bfloat16_t *__restrict kv_data = kv_cache.data_ptr();
    const int64_t *__restrict block_table_data = block_tables.data_ptr();
    const int64_t *__restrict context_len_data = context_lens.data_ptr();
    const float *__restrict weight_data = weights.data_ptr();
    float *__restrict out_data = output.data_ptr();
    const int64_t max_num_blocks = block_tables.sizes()[1];
    const int64_t parts_per_batch = next_n == 2 ? 2 : 1;
    const int64_t task_count = batch_size * parts_per_batch;

    #pragma omp parallel for schedule(static, 1)
    for (int64_t task = 0; task < task_count; ++task) {
        const int64_t part = task / batch_size;
        const int64_t batch_slot = task - part * batch_size;
        const int64_t batch_rotation = part * (batch_size / 2);
        const int64_t batch_idx =
            (batch_slot + batch_rotation) % batch_size;

        alignas(64) bfloat16_t q_pair[kMaxNextN][kDimPairs][kHeads * 2];
        alignas(64) uint32_t k_pairs[kDimPairs][kBlockSize];
        alignas(64) float w_tile[kMaxNextN][kHeads];
        int64_t valid_lens[kMaxNextN];

        const int64_t context_len = context_len_data[batch_idx];
        const int64_t num_blocks =
            (context_len + kBlockSize - 1) / kBlockSize;
        const int64_t block_begin = num_blocks * part / parts_per_batch;
        const int64_t block_end =
            num_blocks * (part + 1) / parts_per_batch;

        const uint64_t q_gather_vlw = svcntw();
        const svbool_t q_pg_all_f32 = svptrue_b32();
        const svint32_t q_gather_offsets = svlsl_n_s32_x(
            q_pg_all_f32, svindex_s32(0, 1), 8);

        for (int64_t n = 0; n < next_n; ++n) {
            valid_lens[n] = context_len - next_n + n + 1;

            const int64_t q_base =
                ((batch_idx * next_n + n) * kHeads) * kDim;
            const int64_t w_base = (batch_idx * next_n + n) * kHeads;

            for (int64_t p = 0; p < kDimPairs; ++p) {
                for (uint64_t h = 0; h < static_cast<uint64_t>(kHeads);
                     h += q_gather_vlw) {
                    const svbool_t pg_h = svwhilelt_b32(
                        h, static_cast<uint64_t>(kHeads));
                    const uint32_t *__restrict q_pair_base =
                        reinterpret_cast<const uint32_t *>(
                            q_data + q_base + h * kDim + p * 2);
                    const svuint32_t pairs = svld1_gather_s32offset_u32(
                        pg_h, q_pair_base, q_gather_offsets);
                    svst1_u32(pg_h,
                        reinterpret_cast<uint32_t *>(&q_pair[n][p][h * 2]),
                        pairs);
                }
            }

            for (int64_t h = 0; h < kHeads; ++h) {
                w_tile[n][h] = weight_data[w_base + h];
            }

            if (part + 1 == parts_per_batch) {
                float *__restrict out_row =
                    out_data + (batch_idx * next_n + n) * max_model_len;
                std::fill(out_row + valid_lens[n],
                          out_row + max_model_len, -INFINITY);
            }
        }

        for (int64_t b = block_begin; b < block_end; ++b) {
            const int64_t token_base = b * kBlockSize;
            const int64_t context_tokens =
                std::min<int64_t>(kBlockSize, context_len - token_base);
            const int64_t block_idx =
                block_table_data[batch_idx * max_num_blocks + b];

            if (block_idx < 0) {
                for (int64_t n = 0; n < next_n; ++n) {
                    if (token_base >= valid_lens[n]) {
                        continue;
                    }
                    const int64_t tokens_this_n = std::min<int64_t>(
                        context_tokens, valid_lens[n] - token_base);
                    float *__restrict out_row =
                        out_data + (batch_idx * next_n + n) * max_model_len + token_base;
                    std::fill(out_row, out_row + tokens_this_n, 0.0f);
                }
                continue;
            }

            const bfloat16_t *__restrict kv_block =
                kv_data + block_idx * kBlockSize * kDim;

            const uint64_t gather_vlw = svcntw();
            const svbool_t pg_all_f32 = svptrue_b32();
            const svint32_t gather_offsets = svlsl_n_s32_x(
                pg_all_f32, svindex_s32(0, 1), 8);

            if (context_tokens == kBlockSize && gather_vlw == 16) {
                for (int64_t p = 0; p < kDimPairs; ++p) {
#define INDEXER_GATHER_FULL_K_TILE(t) do { \
    const uint32_t *__restrict kv_pair_base = \
        reinterpret_cast<const uint32_t *>(kv_block + (t) * kDim + p * 2); \
    const svuint32_t pairs = svld1_gather_s32offset_u32( \
        pg_all_f32, kv_pair_base, gather_offsets); \
    svst1_u32(pg_all_f32, &k_pairs[p][t], pairs); \
} while (0)

                    INDEXER_GATHER_FULL_K_TILE(0);
                    INDEXER_GATHER_FULL_K_TILE(16);
                    INDEXER_GATHER_FULL_K_TILE(32);
                    INDEXER_GATHER_FULL_K_TILE(48);

#undef INDEXER_GATHER_FULL_K_TILE
                }
            } else {
                for (int64_t p = 0; p < kDimPairs; ++p) {
                    for (uint64_t t = 0;
                         t < static_cast<uint64_t>(context_tokens);
                         t += gather_vlw) {
                        const svbool_t pg = svwhilelt_b32(
                            t, static_cast<uint64_t>(context_tokens));
                        const uint32_t *__restrict kv_pair_base =
                            reinterpret_cast<const uint32_t *>(
                                kv_block + t * kDim + p * 2);
                        const svuint32_t pairs =
                            svld1_gather_s32offset_u32(
                                pg, kv_pair_base, gather_offsets);
                        svst1_u32(pg, &k_pairs[p][t], pairs);
                    }
                }
            }

            if (next_n == 2) {
                const int64_t tokens_first = std::min<int64_t>(
                    context_tokens, valid_lens[0] - token_base);
                const int64_t tokens_second = std::min<int64_t>(
                    context_tokens, valid_lens[1] - token_base);
                float *__restrict out_row =
                    out_data + batch_idx * next_n * max_model_len + token_base;
                sme_bf16_block_reduce_two(
                    &q_pair[0][0][0], &k_pairs[0][0], &w_tile[0][0],
                    out_row, max_model_len, tokens_first, tokens_second);
            } else {
                float *__restrict out_row =
                    out_data + batch_idx * max_model_len + token_base;
                sme_bf16_block_reduce(
                    &q_pair[0][0][0], &k_pairs[0][0],
                    &w_tile[0][0], out_row, context_tokens);
            }
        }
    }
}
