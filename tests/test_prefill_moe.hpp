#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace extensa::test_prefill_moe {

// -----------------------------------------------------------------------------
// Test 1: l2.cuh + discard_l2_buffer safety (exact 128B interior boundary check)
// -----------------------------------------------------------------------------
inline void test_l2_discard_safety(void* stream) {
    std::string err;
    constexpr size_t kTotalBytes = 4096u;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(kTotalBytes, err), err.c_str());

    std::vector<uint8_t> h_init(kTotalBytes);
    for (size_t i = 0; i < kTotalBytes; ++i) h_init[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(arena.base(), h_init.data(), kTotalBytes, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    // Discard an unaligned interior slice [100, 3900): interior 128B lines are [128, 3840).
    // Bytes [0..127] and [3840..4095] MUST remain 100% intact!
    EXTENSA_ASSERT_MSG(ops::discard_l2_buffer(arena.base() + 100, 3800, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    std::vector<uint8_t> h_after(kTotalBytes, 0);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_after.data(), arena.base(), kTotalBytes, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    for (size_t i = 0; i < 128u; ++i) {
        EXTENSA_ASSERT_MSG(h_after[i] == h_init[i], "l2 discard corrupted leading canary byte");
    }
    for (size_t i = 3840u; i < kTotalBytes; ++i) {
        EXTENSA_ASSERT_MSG(h_after[i] == h_init[i], "l2 discard corrupted trailing canary byte");
    }
    std::printf("[PASS] l2_discard_buffer safety (enabled=%d, canaries 100%% intact)\n",
                ops::prefill_l2_discard_enabled() ? 1 : 0);
}

inline void run_all_prefill_moe_tests() {
    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());
    test_l2_discard_safety(stream);
    cuda_stream_destroy(stream);
}

}  // namespace extensa::test_prefill_moe
