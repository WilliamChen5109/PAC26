#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sys/auxv.h>
#include <sys/prctl.h>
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

#ifndef PR_SME_SET_VL
#define PR_SME_SET_VL 63
#endif
#ifndef PR_SME_GET_VL
#define PR_SME_GET_VL 64
#endif
#ifndef PR_SME_VL_LEN_MASK
#define PR_SME_VL_LEN_MASK 0xffff
#endif
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif
#ifndef HWCAP2_SME
#define HWCAP2_SME (1UL << 23)
#endif

static void initialize_sme()
{
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
    std::cerr << "AT_HWCAP2=0x"
              << std::hex << hwcap2 << std::dec << std::endl;

    if ((hwcap2 & HWCAP2_SME) == 0) {
        std::cerr << "Error: SME is not supported on this CPU" << std::endl;
        std::exit(1);
    }

    errno = 0;
    const int set_result =
        prctl(PR_SME_SET_VL, PR_SME_VL_LEN_MASK, 0, 0, 0);
    if (set_result < 0) {
        const int saved_errno = errno;
        std::cerr << "PR_SME_SET_VL failed: errno="
                  << saved_errno << " ("
                  << std::strerror(saved_errno) << ")" << std::endl;
    } else {
        const int set_vl_bytes = set_result & PR_SME_VL_LEN_MASK;
        std::cerr << "PR_SME_SET_VL succeeded: raw=" << set_result
                  << ", vl_bytes=" << set_vl_bytes
                  << ", vlw=" << set_vl_bytes / 4 << std::endl;
    }

    errno = 0;
    const int get_result = prctl(PR_SME_GET_VL, 0, 0, 0, 0);
    if (get_result < 0) {
        const int saved_errno = errno;
        std::cerr << "PR_SME_GET_VL failed: errno="
                  << saved_errno << " ("
                  << std::strerror(saved_errno) << ")" << std::endl;
    } else {
        const int vl_bytes = get_result & PR_SME_VL_LEN_MASK;
        const int vlw = vl_bytes / 4;
        std::cerr << "PR_SME_GET_VL succeeded: raw=" << get_result
                  << ", vl_bytes=" << vl_bytes
                  << ", vlw=" << vlw
                  << ", vlw16_fast_path="
                  << (vlw == 16 ? "YES" : "NO") << std::endl;
    }
}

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

static TestcaseData generate_profile_data(const TestcaseParams &p,
                                          Allocator &allocator,
                                          std::mt19937 &rng)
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
    std::normal_distribution<double> context_scale(1.0, 0.1);
    for (int64_t b = 0; b < p.batch_size; ++b) {
        const double scale = std::clamp(context_scale(rng), 0.7, 1.3);
        int64_t len = static_cast<int64_t>(p.avg_kv_len * scale);
        len = std::min<int64_t>(std::max<int64_t>(p.next_n, len), p.max_model_len);
        context_lens.data_ptr()[b] = len;
        total_context_len += len;
    }

    std::vector<int64_t> ids(total_num_blocks);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    for (int64_t i = 0; i < total_num_blocks; ++i) {
        block_tables.data_ptr()[i] = ids[i];
    }

    return {q, kv_cache, block_tables, context_lens, weights, logits, ref_logits, total_context_len};
}

int main(int argc, char **argv)
{
    initialize_sme();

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
    std::mt19937 rng(0);
    std::vector<TestcaseData> datasets;
    datasets.reserve(dataset_count);
    for (int64_t i = 0; i < dataset_count; ++i) {
        datasets.push_back(generate_profile_data(p, allocator, rng));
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

    // Sample only unmasked positions so the checksum remains useful as a
    // liveness check (masked tails are intentionally -INFINITY).
    volatile float checksum = 0.0f;
    double avg_context_len = 0.0;
    for (const auto &d : datasets) {
        avg_context_len += d.total_context_len;
        const int64_t rows = p.batch_size * p.next_n;
        for (int64_t row = 0; row < rows; ++row) {
            checksum += d.logits.data_ptr()[row * p.max_model_len];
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
