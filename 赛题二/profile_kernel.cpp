#include <algorithm>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include "Tensor.h"
#include "utils.h"
#include "allocator.h"
#include "testcase.h"
#include "indexer_mqa_logits.h"

constexpr int64_t BLOCK_SIZE = 64;
constexpr int64_t MAX_MODEL_LEN = 8192;
constexpr int64_t HEADS = 64;
constexpr int64_t DIM = 128;
constexpr int64_t MAX_ALLOC_SIZE = 2000LL * 1024 * 1024;

static inline float fast_value(int64_t i)
{
    uint64_t x = static_cast<uint64_t>(i) * 2862933555777941757ULL + 3037000493ULL;
    int64_t v = static_cast<int64_t>((x >> 32) & 1023);
    return static_cast<float>(v - 512) * (1.0f / 1536.0f);
}

static TestcaseParams make_params(int case_id)
{
    TestcaseParams p;
    p.batch_size = case_id == 1 ? 32 : 128;
    p.next_n = case_id == 1 ? 2 : 1;
    p.num_heads = HEADS;
    p.dim = DIM;
    p.block_size = BLOCK_SIZE;
    p.max_model_len = MAX_MODEL_LEN;
    p.check_correctness = false;
    p.num_runs = 1;
    p.avg_kv_len = case_id == 1 ? 1024 : 4096;
    return p;
}

static TestcaseData generate_profile_data(const TestcaseParams &p, Allocator &allocator)
{
    int64_t max_num_blocks = ceil_div(p.max_model_len, p.block_size);
    int64_t total_num_blocks = p.batch_size * max_num_blocks;

    auto q = create_tensor<bfloat16_t, 4>(allocator, {p.batch_size, p.next_n, p.num_heads, p.dim});
    auto kv_cache = create_tensor<bfloat16_t, 4>(allocator, {total_num_blocks, p.block_size, 1, p.dim});
    auto block_tables = create_tensor<int64_t, 2>(allocator, {p.batch_size, max_num_blocks});
    auto context_lens = create_tensor<int64_t, 1>(allocator, {p.batch_size});
    auto weights = create_tensor<float, 2>(allocator, {p.batch_size * p.next_n, p.num_heads});
    auto logits = create_tensor<float, 2>(allocator, {p.batch_size * p.next_n, p.max_model_len});
    auto ref_logits = create_tensor<float, 2>(allocator, {p.batch_size * p.next_n, p.max_model_len});

    for (int64_t i = 0; i < q.numel(); ++i) {
        q.data_ptr()[i] = to_bf16(fast_value(i));
    }

    #pragma omp parallel for
    for (int64_t i = 0; i < kv_cache.numel(); ++i) {
        kv_cache.data_ptr()[i] = to_bf16(fast_value(i + 1000003));
    }

    for (int64_t i = 0; i < weights.numel(); ++i) {
        weights.data_ptr()[i] = fast_value(i + 2000003);
    }

    int64_t total_context_len = 0;
    for (int64_t b = 0; b < p.batch_size; ++b) {
        int64_t delta = ((b * 37) % 21) - 10;
        int64_t len = p.avg_kv_len + delta * std::max<int64_t>(1, p.avg_kv_len / 100);
        len = std::min<int64_t>(std::max<int64_t>(p.next_n, len), p.max_model_len);
        context_lens.data_ptr()[b] = len;
        total_context_len += len;
    }

    std::vector<int64_t> ids(total_num_blocks);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 rng(20260718);
    std::shuffle(ids.begin(), ids.end(), rng);
    for (int64_t i = 0; i < total_num_blocks; ++i) {
        block_tables.data_ptr()[i] = ids[i];
    }

    return {q, kv_cache, block_tables, context_lens, weights, logits, ref_logits, total_context_len};
}

int main(int argc, char **argv)
{
    int case_id = argc > 1 ? std::atoi(argv[1]) : 2;
    int64_t runs = argc > 2 ? std::atoll(argv[2]) : (case_id == 1 ? 5000 : 1500);
    int64_t warmups = argc > 3 ? std::atoll(argv[3]) : 20;
    int64_t dataset_count = argc > 4
        ? std::atoll(argv[4])
        : (case_id == 1 ? 8 : 2);

    runs = std::max<int64_t>(runs, 1);
    warmups = std::max<int64_t>(warmups, 0);
    dataset_count = std::max<int64_t>(dataset_count, 1);

    auto p = make_params(case_id);
    Allocator allocator(MAX_ALLOC_SIZE);
    std::vector<TestcaseData> datasets;
    datasets.reserve(dataset_count);
    for (int64_t i = 0; i < dataset_count; ++i) {
        datasets.push_back(generate_profile_data(p, allocator));
    }

    for (int64_t i = 0; i < warmups; ++i) {
        auto &d = datasets[i % datasets.size()];
        indexer_bf16_paged_mqa_logits(d.q, d.kv_cache, d.block_tables, d.context_lens,
                                      d.weights, d.logits, p.batch_size, p.next_n,
                                      p.num_heads, p.dim, p.block_size, p.max_model_len);
    }

    auto begin = get_clock_us();
    for (int64_t i = 0; i < runs; ++i) {
        auto &d = datasets[i % datasets.size()];
        indexer_bf16_paged_mqa_logits(d.q, d.kv_cache, d.block_tables, d.context_lens,
                                      d.weights, d.logits, p.batch_size, p.next_n,
                                      p.num_heads, p.dim, p.block_size, p.max_model_len);
    }
    auto end = get_clock_us();

    volatile float checksum = 0.0f;
    double avg_context_len = 0.0;
    for (const auto &d : datasets) {
        avg_context_len += d.total_context_len;
        for (int64_t i = 0; i < d.logits.numel(); i += 4096) {
            checksum += d.logits.data_ptr()[i];
        }
    }
    avg_context_len /= static_cast<double>(datasets.size());

    double avg_us = (end - begin) / runs;
    double flops = 2.0 * avg_context_len * p.next_n * p.num_heads * p.dim;

    std::cout << "Profile Case: " << case_id << std::endl;
    std::cout << "Parameters: batch_size = " << p.batch_size
              << ", next_n = " << p.next_n
              << ", avg_kv = " << p.avg_kv_len << std::endl;
    std::cout << "Runs: " << runs
              << ", warmups: " << warmups
              << ", datasets: " << datasets.size() << std::endl;
    std::cout << "checksum: " << checksum << std::endl;
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Avg kernel time: " << avg_us << " us" << std::endl;
    std::cout << "Kernel Performance: " << (flops / avg_us) / (1e12 / 1e6) << " TFLOPS" << std::endl;

    return 0;
}
