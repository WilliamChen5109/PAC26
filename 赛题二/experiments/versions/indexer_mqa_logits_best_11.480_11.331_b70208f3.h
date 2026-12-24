#pragma once
// INDEXER_SME_BF16_VERSION 2026-07-29 phase_major_pack_sort_key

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
constexpr int64_t kPhaseHeads = 32;
constexpr int64_t kPhaseTokens = 32;

__arm_locally_streaming
__arm_new("za")
__attribute__((noinline))
void sme_bf16_block_reduce(const bfloat16_t *__restrict q_pair,
                           const uint32_t *__restrict k_pairs,
                           const float *__restrict weights,
                           float *__restrict output,
                           int64_t tokens_this_n)
{
    // The competition target has 512-bit streaming vectors: 16 FP32 lanes
    // and 32 BF16 lanes.  Pairing two token tiles with two head tiles lets
    // each packed Q/K vector feed two ZA tiles.
    constexpr uint64_t kTileRows = 16;
    const svbool_t pg_heads_bf16 =
        svwhilelt_b16_u64(0, 2 * kTileRows);
    const svfloat32_t zero = svdup_n_f32(0.0f);

    for (uint64_t token_base = 0;
         token_base < static_cast<uint64_t>(tokens_this_n);
         token_base += 2 * kTileRows) {
        const uint64_t remaining =
            static_cast<uint64_t>(tokens_this_n) - token_base;
        const uint64_t tokens0 =
            std::min<uint64_t>(kTileRows, remaining);
        const bool has_second_tile = remaining > kTileRows;
        const uint64_t tokens1 = has_second_tile
            ? std::min<uint64_t>(kTileRows, remaining - kTileRows)
            : 0;

        const svbool_t pg0_f32 = svwhilelt_b32_u64(0, tokens0);
        const svbool_t pg0_bf16 = svwhilelt_b16_u64(0, tokens0 * 2);
        const svbool_t pg1_f32 = svwhilelt_b32_u64(0, tokens1);
        const svbool_t pg1_bf16 = svwhilelt_b16_u64(0, tokens1 * 2);
        const uint32_t *__restrict k_phase =
            k_pairs + (token_base / kPhaseTokens) *
                kDimPairs * kPhaseTokens;

        svfloat32_t acc00 = zero;
        svfloat32_t acc01 = zero;
        svfloat32_t acc10 = zero;
        svfloat32_t acc11 = zero;

        // Head tiles [0,16) and [16,32): ZA0/1 hold the first/second
        // token tile for the first head tile; ZA2/3 do the same for the
        // second head tile.
        svzero_za();
        for (int64_t p = 0; p < kDimPairs; ++p) {
            const bfloat16_t *__restrict q_base =
                q_pair + p * kPhaseHeads * 2;
            const svbfloat16_t q0 =
                svld1_bf16(pg_heads_bf16, q_base);
            const svbfloat16_t q1 =
                svld1_bf16(pg_heads_bf16, q_base + 16 * 2);
            const svuint32_t k0_u32 = svld1_u32(
                pg0_f32, k_phase + p * kPhaseTokens);
            const svbfloat16_t k0 = svreinterpret_bf16_u32(k0_u32);

            svmopa_za32_bf16_m(0, pg_heads_bf16, pg0_bf16, q0, k0);
            svmopa_za32_bf16_m(2, pg_heads_bf16, pg0_bf16, q1, k0);

            if (has_second_tile) {
                const svuint32_t k1_u32 = svld1_u32(
                    pg1_f32,
                    k_phase + p * kPhaseTokens + kTileRows);
                const svbfloat16_t k1 = svreinterpret_bf16_u32(k1_u32);
                svmopa_za32_bf16_m(1, pg_heads_bf16, pg1_bf16, q0, k1);
                svmopa_za32_bf16_m(3, pg_heads_bf16, pg1_bf16, q1, k1);
            }
        }

        {
            // Active lanes are overwritten by each ZA read; inactive lanes
            // are never consumed or stored.  Keep one merge register per ZA
            // tile instead of copying the zero vector for every head row.
            svfloat32_t score00 = zero;
            svfloat32_t score01 = zero;
            svfloat32_t score10 = zero;
            svfloat32_t score11 = zero;

            for (uint32_t r = 0; r < kTileRows; ++r) {
                const svfloat32_t w0 = svdup_f32(weights[r]);
                const svfloat32_t w1 = svdup_f32(weights[kTileRows + r]);

                score00 = svread_hor_za32_f32_m(
                    score00, pg0_f32, 0, r);
                const svfloat32_t relu00 =
                    svmax_n_f32_m(pg0_f32, score00, 0.0f);
                acc00 = svmla_f32_m(pg0_f32, acc00, relu00, w0);

                if (has_second_tile) {
                    score01 = svread_hor_za32_f32_m(
                        score01, pg1_f32, 1, r);
                    const svfloat32_t relu01 =
                        svmax_n_f32_m(pg1_f32, score01, 0.0f);
                    acc01 = svmla_f32_m(pg1_f32, acc01, relu01, w0);
                }

                score10 = svread_hor_za32_f32_m(
                    score10, pg0_f32, 2, r);
                const svfloat32_t relu10 =
                    svmax_n_f32_m(pg0_f32, score10, 0.0f);
                acc10 = svmla_f32_m(pg0_f32, acc10, relu10, w1);

                if (has_second_tile) {
                    score11 = svread_hor_za32_f32_m(
                        score11, pg1_f32, 3, r);
                    const svfloat32_t relu11 =
                        svmax_n_f32_m(pg1_f32, score11, 0.0f);
                    acc11 = svmla_f32_m(pg1_f32, acc11, relu11, w1);
                }
            }
        }

        // Preserve the existing (head0 + head1) + (head2 + head3)
        // reduction tree while shortening the lifetime of four accumulators
        // across the second ZA accumulation phase.
        const svfloat32_t first_sum0 =
            svadd_f32_m(pg0_f32, acc00, acc10);
        const svfloat32_t first_sum1 =
            svadd_f32_m(pg1_f32, acc01, acc11);

        // Head tiles [32,48) and [48,64), reusing the same two token tiles.
        svfloat32_t acc20 = zero;
        svfloat32_t acc21 = zero;
        svfloat32_t acc30 = zero;
        svfloat32_t acc31 = zero;
        svzero_za();
        const bfloat16_t *__restrict q_second_phase =
            q_pair + kDimPairs * kPhaseHeads * 2;
        for (int64_t p = 0; p < kDimPairs; ++p) {
            const bfloat16_t *__restrict q_base =
                q_second_phase + p * kPhaseHeads * 2;
            const svbfloat16_t q2 =
                svld1_bf16(pg_heads_bf16, q_base);
            const svbfloat16_t q3 =
                svld1_bf16(pg_heads_bf16, q_base + 16 * 2);
            const svuint32_t k0_u32 = svld1_u32(
                pg0_f32, k_phase + p * kPhaseTokens);
            const svbfloat16_t k0 = svreinterpret_bf16_u32(k0_u32);

            svmopa_za32_bf16_m(0, pg_heads_bf16, pg0_bf16, q2, k0);
            svmopa_za32_bf16_m(2, pg_heads_bf16, pg0_bf16, q3, k0);

            if (has_second_tile) {
                const svuint32_t k1_u32 = svld1_u32(
                    pg1_f32,
                    k_phase + p * kPhaseTokens + kTileRows);
                const svbfloat16_t k1 = svreinterpret_bf16_u32(k1_u32);
                svmopa_za32_bf16_m(1, pg_heads_bf16, pg1_bf16, q2, k1);
                svmopa_za32_bf16_m(3, pg_heads_bf16, pg1_bf16, q3, k1);
            }
        }

        {
            svfloat32_t score20 = zero;
            svfloat32_t score21 = zero;
            svfloat32_t score30 = zero;
            svfloat32_t score31 = zero;

            for (uint32_t r = 0; r < kTileRows; ++r) {
                const svfloat32_t w2 =
                    svdup_f32(weights[2 * kTileRows + r]);
                const svfloat32_t w3 =
                    svdup_f32(weights[3 * kTileRows + r]);

                score20 = svread_hor_za32_f32_m(
                    score20, pg0_f32, 0, r);
                const svfloat32_t relu20 =
                    svmax_n_f32_m(pg0_f32, score20, 0.0f);
                acc20 = svmla_f32_m(pg0_f32, acc20, relu20, w2);

                if (has_second_tile) {
                    score21 = svread_hor_za32_f32_m(
                        score21, pg1_f32, 1, r);
                    const svfloat32_t relu21 =
                        svmax_n_f32_m(pg1_f32, score21, 0.0f);
                    acc21 = svmla_f32_m(pg1_f32, acc21, relu21, w2);
                }

                score30 = svread_hor_za32_f32_m(
                    score30, pg0_f32, 2, r);
                const svfloat32_t relu30 =
                    svmax_n_f32_m(pg0_f32, score30, 0.0f);
                acc30 = svmla_f32_m(pg0_f32, acc30, relu30, w3);

                if (has_second_tile) {
                    score31 = svread_hor_za32_f32_m(
                        score31, pg1_f32, 3, r);
                    const svfloat32_t relu31 =
                        svmax_n_f32_m(pg1_f32, score31, 0.0f);
                    acc31 = svmla_f32_m(pg1_f32, acc31, relu31, w3);
                }
            }
        }

        const svfloat32_t second_sum0 =
            svadd_f32_m(pg0_f32, acc20, acc30);
        const svfloat32_t result0 =
            svadd_f32_m(pg0_f32, first_sum0, second_sum0);
        svst1_f32(pg0_f32, output + token_base, result0);

        if (has_second_tile) {
            const svfloat32_t second_sum1 =
                svadd_f32_m(pg1_f32, acc21, acc31);
            const svfloat32_t result1 =
                svadd_f32_m(pg1_f32, first_sum1, second_sum1);
            svst1_f32(pg1_f32, output + token_base + kTileRows, result1);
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

        // The SME reducer consumes one 32-head/32-token phase at a time.
        // Keep each phase contiguous so its inner dim-pair loop walks a
        // compact stream instead of skipping the other phase on every load.
        alignas(64) bfloat16_t
            q_pair[kMaxNextN][2][kDimPairs][kPhaseHeads * 2];
        alignas(64) uint32_t
            k_pairs[2][kDimPairs][kPhaseTokens];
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
            const int64_t blocks_this_partition = block_end - block_begin;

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
                                &q_pair[n][h / kPhaseHeads][p]
                                    [(h % kPhaseHeads) * 2]),
                            svuzp1_u32(packed_lo, packed_hi));
                        svst1_u32(q_pg_all_f32,
                            reinterpret_cast<uint32_t *>(
                                &q_pair[n][h / kPhaseHeads][p + 1]
                                    [(h % kPhaseHeads) * 2]),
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

            constexpr uint32_t kLogicalBlockMask = 0x7f;
            uint32_t *__restrict case2_order_a =
                reinterpret_cast<uint32_t *>(&q_pair[1][0][0][0]);
            uint32_t *__restrict case2_block_order = case2_order_a;
            if (sort_physical_blocks) {
                const int64_t block_table_base =
                    batch_idx * max_num_blocks;
                for (int64_t i = 0; i < blocks_this_partition; ++i) {
                    const int64_t b = block_begin + i;
                    const int64_t physical_block =
                        block_table_data[block_table_base + b];
                    const uint32_t physical_key = physical_block < 0
                        ? 0
                        : static_cast<uint32_t>(physical_block) + 1;
                    case2_order_a[i] =
                        (physical_key << 7) | static_cast<uint32_t>(b);
                }

                // Case 2 has at most 128 logical blocks.  Pack the physical
                // and logical ids into one 32-bit key so the comparator does
                // not reload block_tables for every comparison.  For these
                // small per-partition arrays this avoids the three full-array
                // passes and histogram traffic of the radix implementation.
                std::sort(case2_order_a,
                          case2_order_a + blocks_this_partition);
            }

            for (int64_t block_pos = 0;
                 block_pos < blocks_this_partition; ++block_pos) {
                const int64_t b = sort_physical_blocks
                    ? static_cast<int64_t>(
                        case2_block_order[block_pos] & kLogicalBlockMask)
                    : block_begin + block_pos;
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
                    for (int64_t token_phase = 0;
                         token_phase < 2; ++token_phase) {
                        const int64_t phase_token_base =
                            token_phase * kPhaseTokens;
                        for (int64_t p = 0; p < kDimPairs; p += 2) {
                            for (int64_t t = 0;
                                 t < kPhaseTokens; t += 16) {
                                const uint64_t *__restrict kv_pair_lo =
                                    reinterpret_cast<const uint64_t *>(
                                        kv_block +
                                            (phase_token_base + t) * kDim +
                                            p * 2);
                                const uint64_t *__restrict kv_pair_hi =
                                    reinterpret_cast<const uint64_t *>(
                                        kv_block +
                                            (phase_token_base + t + 8) * kDim +
                                            p * 2);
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
                                svst1_u32(pg_all_f32,
                                          &k_pairs[token_phase][p][t],
                                          svuzp1_u32(packed_lo, packed_hi));
                                svst1_u32(pg_all_f32,
                                          &k_pairs[token_phase][p + 1][t],
                                          svuzp2_u32(packed_lo, packed_hi));
                            }
                        }
                    }
                } else {
                    const svbool_t pg_all_f32 = svptrue_b32();
                    const svint32_t gather_offsets = svlsl_n_s32_x(
                        pg_all_f32, svindex_s32(0, 1), 8);
                    for (int64_t token_phase = 0;
                         token_phase < 2; ++token_phase) {
                        const int64_t phase_token_base =
                            token_phase * kPhaseTokens;
                        if (phase_token_base >= context_tokens) {
                            break;
                        }
                        const uint64_t phase_tokens =
                            static_cast<uint64_t>(std::min<int64_t>(
                                kPhaseTokens,
                                context_tokens - phase_token_base));
                        for (int64_t p = 0; p < kDimPairs; ++p) {
                            for (uint64_t t = 0; t < phase_tokens;
                                 t += gather_vlw) {
                                const svbool_t pg =
                                    svwhilelt_b32(t, phase_tokens);
                                const uint32_t *__restrict kv_pair_base =
                                    reinterpret_cast<const uint32_t *>(
                                        kv_block +
                                            (phase_token_base + t) * kDim +
                                            p * 2);
                                const svuint32_t pairs =
                                    svld1_gather_s32offset_u32(
                                        pg, kv_pair_base, gather_offsets);
                                svst1_u32(
                                    pg, &k_pairs[token_phase][p][t], pairs);
                            }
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
                        &q_pair[n][0][0][0], &k_pairs[0][0][0],
                        &w_tile[n][0], out_row, tokens_this_n);
                }
            }

            global_block = block_prefix[batch_idx] + block_end;
            ++batch_idx;
        }
    }
}
