/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
 *
 * Licensed under a modified version of the MIT license. See LICENSE in the project root for license information.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#pragma once

#include <cstdlib>
#include <cassert>
#include <algorithm>
#include <arm_neon.h>
#include <arm_bf16.h>
#include <arm_sve.h>
#include <arm_sme.h>
#include <omp.h>

#include "ref_mqa_logits.h"
#include "allocator.h"
#include "Tensor.h"
#include "utils.h"

inline void indexer_bf16_mqa_logits(
    const Tensor<bfloat16_t, 3> &q,                             // [seq_len, num_heads, dim]
    const Tensor<bfloat16_t, 2> &kv,                            // [seq_len_kv, dim]
    const Tensor<float, 2> &weights,                            // [seq_len, num_heads]
    const Tensor<int64_t, 1> &cu_seqlen_ks,                     // [seq_len]
    const Tensor<int64_t, 1> &cu_seqlen_ke,                     // [seq_len]
    const Tensor<float, 2> &logits                              // [seq_len, seq_len_kv]
) {
    ref_bf16_mqa_logits<float>(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, logits);
}