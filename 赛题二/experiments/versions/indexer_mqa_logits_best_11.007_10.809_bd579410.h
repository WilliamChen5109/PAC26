#pragma once
// INDEXER_SME_BF16_VERSION 2026-07-29 best_plus_persistent_za_merge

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
                // Inactive token lanes are never consumed or stored.  Reuse
                // their previous values so ZA reads do not need a fresh zero
                // merge vector for every head row.
                svfloat32_t score0 = zero;
                svfloat32_t score1 = zero;
                svfloat32_t score2 = zero;
                svfloat32_t score3 = zero;

                for (uint32_t r = 0; r < 16; ++r) {
                    score0 = svread_hor_za32_f32_m(
                        score0, pg_tokens_f32, 0, r);
                    const svfloat32_t relu0 =
                        svmax_n_f32_m(pg_tokens_f32, score0, 0.0f);
                    acc0 = svmla_n_f32_m(
                        pg_tokens_f32, acc0, relu0, weights[h0 + r]);

                    score1 = svread_hor_za32_f32_m(
                        score1, pg_tokens_f32, 1, r);
                    const svfloat32_t relu1 =
                        svmax_n_f32_m(pg_tokens_f32, score1, 0.0f);
                    acc1 = svmla_n_f32_m(
                        pg_tokens_f32, acc1, relu1, weights[h1 + r]);

                    score2 = svread_hor_za32_f32_m(
                        score2, pg_tokens_f32, 2, r);
                    const svfloat32_t relu2 =
                        svmax_n_f32_m(pg_tokens_f32, score2, 0.0f);
                    acc2 = svmla_n_f32_m(
                        pg_tokens_f32, acc2, relu2, weights[h2 + r]);

                    score3 = svread_hor_za32_f32_m(
                        score3, pg_tokens_f32, 3, r);
                    const svfloat32_t relu3 =
                        svmax_n_f32_m(pg_tokens_f32, score3, 0.0f);
                    acc3 = svmla_n_f32_m(
                        pg_tokens_f32, acc3, relu3, weights[h3 + r]);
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

    constexpr int64_t kMaxBatchSize = 128;
    FLASH_ASSERT(batch_size > 0 && batch_size <= kMaxBatchSize);

    // Flatten every batch's logical KV blocks into one work space.  Partitioning
    // this space by the actual OpenMP team size avoids the 64/128-task waves
    // that were tuned specifically for 32 threads.
    alignas(64) int64_t block_prefix[kMaxBatchSize + 1];
    block_prefix[0] = 0;
    for (int64_t batch = 0; batch < batch_size; ++batch) {
        const int64_t context_len = context_len_data[batch];
        const int64_t num_blocks =
            (context_len + kBlockSize - 1) / kBlockSize;
        block_prefix[batch + 1] = block_prefix[batch] + num_blocks;
    }

    const int64_t total_blocks = block_prefix[batch_size];
    FLASH_ASSERT(total_blocks > 0);
    const int requested_threads = static_cast<int>(std::min<int64_t>(
        total_blocks, omp_get_max_threads()));
    const bool sort_physical_blocks = next_n == 1 && batch_size == 128;

    #pragma omp parallel num_threads(requested_threads)
    {
        const int thread_id = omp_get_thread_num();
        const int team_size = omp_get_num_threads();
        const int64_t global_begin =
            total_blocks * thread_id / team_size;
        const int64_t global_end =
            total_blocks * (thread_id + 1) / team_size;

        alignas(64) bfloat16_t q_pair[kMaxNextN][kDimPairs][kHeads * 2];
        alignas(64) uint32_t k_pairs[kDimPairs][kBlockSize];
        alignas(64) float w_tile[kMaxNextN][kHeads];
        int64_t valid_lens[kMaxNextN];

        int64_t global_block = global_begin;
        int64_t batch_idx = static_cast<int64_t>(
            std::upper_bound(block_prefix, block_prefix + batch_size + 1,
                             global_block) - block_prefix - 1);

        while (global_block < global_end) {
            while (batch_idx < batch_size &&
                   global_block >= block_prefix[batch_idx + 1]) {
                ++batch_idx;
            }
            FLASH_ASSERT(batch_idx < batch_size);

            const int64_t context_len = context_len_data[batch_idx];
            const int64_t num_blocks =
                block_prefix[batch_idx + 1] - block_prefix[batch_idx];
            const int64_t block_begin =
                global_block - block_prefix[batch_idx];
            const int64_t block_end = std::min<int64_t>(
                num_blocks, global_end - block_prefix[batch_idx]);

            const svbool_t q_pg_all_f32 = svptrue_b32();
            const svbool_t q_pg_all_u64 = svptrue_b64();
            const svint64_t q_gather_offsets_u64 = svlsl_n_s64_x(
                q_pg_all_u64, svindex_s64(0, 1), 8);

            for (int64_t n = 0; n < next_n; ++n) {
                valid_lens[n] = context_len - next_n + n + 1;

                const int64_t q_base =
                    ((batch_idx * next_n + n) * kHeads) * kDim;
                const int64_t w_base = (batch_idx * next_n + n) * kHeads;

                for (int64_t p = 0; p < kDimPairs; p += 2) {
                    for (int64_t h = 0; h < kHeads; h += 16) {
                        const uint64_t *__restrict q_heads_lo =
                            reinterpret_cast<const uint64_t *>(
                                q_data + q_base + h * kDim + p * 2);
                        const uint64_t *__restrict q_heads_hi =
                            reinterpret_cast<const uint64_t *>(
                                q_data + q_base + (h + 8) * kDim + p * 2);
                        const svuint32_t packed_lo =
                            svreinterpret_u32_u64(
                                svld1_gather_s64offset_u64(
                                    q_pg_all_u64, q_heads_lo,
                                    q_gather_offsets_u64));
                        const svuint32_t packed_hi =
                            svreinterpret_u32_u64(
                                svld1_gather_s64offset_u64(
                                    q_pg_all_u64, q_heads_hi,
                                    q_gather_offsets_u64));
                        svst1_u32(q_pg_all_f32,
                            reinterpret_cast<uint32_t *>(
                                &q_pair[n][p][h * 2]),
                            svuzp1_u32(packed_lo, packed_hi));
                        svst1_u32(q_pg_all_f32,
                            reinterpret_cast<uint32_t *>(
                                &q_pair[n][p + 1][h * 2]),
                            svuzp2_u32(packed_lo, packed_hi));
                    }
                }

                for (int64_t h = 0; h < kHeads; ++h) {
                    w_tile[n][h] = weight_data[w_base + h];
                }

                // Exactly one partition owns the final block of each batch, so it
                // also owns that batch's mask tail.  No extra OpenMP pass/barrier
                // is needed and the mask cannot race with another partition.
                if (block_end == num_blocks) {
                    float *__restrict out_row =
                        out_data + (batch_idx * next_n + n) * max_model_len;
                    std::fill(out_row + valid_lens[n],
                              out_row + max_model_len, -INFINITY);
                }
            }

            int64_t *__restrict case2_block_order =
                reinterpret_cast<int64_t *>(&q_pair[1][0][0]);
            if (sort_physical_blocks) {
                for (int64_t b = 0; b < num_blocks; ++b) {
                    case2_block_order[b] = b;
                }
                const int64_t block_table_base = batch_idx * max_num_blocks;
                std::sort(case2_block_order, case2_block_order + num_blocks,
                          [block_table_data, block_table_base](
                              int64_t lhs, int64_t rhs) {
                              const int64_t lhs_block =
                                  block_table_data[block_table_base + lhs];
                              const int64_t rhs_block =
                                  block_table_data[block_table_base + rhs];
                              return lhs_block != rhs_block
                                  ? lhs_block < rhs_block
                                  : lhs < rhs;
                          });
            }

            for (int64_t block_pos = block_begin; block_pos < block_end; ++block_pos) {
                const int64_t b = sort_physical_blocks
                    ? case2_block_order[block_pos]
                    : block_pos;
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

                if (context_tokens == kBlockSize && gather_vlw == 16) {
                    // Fetch two adjacent BF16 pairs per token with one 64-bit
                    // gather element.  Two 8-lane gathers cover 16 tokens;
                    // UZP splits the low/high uint32 pair streams.
                    const svbool_t pg_all_f32 = svptrue_b32();
                    const svbool_t pg_all_u64 = svptrue_b64();
                    const svint64_t gather_offsets_u64 = svlsl_n_s64_x(
                        pg_all_u64, svindex_s64(0, 1), 8);
                    for (int64_t p = 0; p < kDimPairs; p += 2) {
                        for (int64_t t = 0; t < kBlockSize; t += 16) {
                            const uint64_t *__restrict kv_pair_lo =
                                reinterpret_cast<const uint64_t *>(
                                    kv_block + t * kDim + p * 2);
                            const uint64_t *__restrict kv_pair_hi =
                                reinterpret_cast<const uint64_t *>(
                                    kv_block + (t + 8) * kDim + p * 2);
                            const svuint32_t packed_lo =
                                svreinterpret_u32_u64(
                                    svld1_gather_s64offset_u64(
                                        pg_all_u64, kv_pair_lo,
                                        gather_offsets_u64));
                            const svuint32_t packed_hi =
                                svreinterpret_u32_u64(
                                    svld1_gather_s64offset_u64(
                                        pg_all_u64, kv_pair_hi,
                                        gather_offsets_u64));
                            svst1_u32(pg_all_f32, &k_pairs[p][t],
                                      svuzp1_u32(packed_lo, packed_hi));
                            svst1_u32(pg_all_f32, &k_pairs[p + 1][t],
                                      svuzp2_u32(packed_lo, packed_hi));
                        }
                    }
                } else {
                    const svbool_t pg_all_f32 = svptrue_b32();
                    const svint32_t gather_offsets = svlsl_n_s32_x(
                        pg_all_f32, svindex_s32(0, 1), 8);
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

                for (int64_t n = 0; n < next_n; ++n) {
                    if (token_base >= valid_lens[n]) {
                        continue;
                    }
                    const int64_t tokens_this_n = std::min<int64_t>(
                        context_tokens, valid_lens[n] - token_base);
                    float *__restrict out_row =
                        out_data + (batch_idx * next_n + n) * max_model_len + token_base;
                    sme_bf16_block_reduce(
                        &q_pair[n][0][0], &k_pairs[0][0],
                        &w_tile[n][0], out_row, tokens_this_n);
                }
            }

            global_block = block_prefix[batch_idx] + block_end;
            ++batch_idx;
        }
    }
}
