// Module: Shared internal header for split Qwen4Engine prefill/decode translation units.
// Siblings: engine_prefill.cpp, engine_prefill_cache.cpp, engine_decode.cpp, engine_decode_spec.cpp.
// Shared helpers: read_prefill_cpu_share_env() inline env helper.
// Targets: host orchestration (Linux/Windows).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace extensa::models::qwen4_moe {

inline float read_prefill_cpu_share_env() {
    if (const char* env_cs = std::getenv("EXTENSA_PREFILL_CPU_SHARE"); env_cs && env_cs[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(env_cs, &end);
        if (end != env_cs && *end == '\0' && std::isfinite(v)) {
            return std::clamp(v, 0.0f, 1.0f);
        }
    }
    return -1.0f;  // auto-tune
}

}  // namespace extensa::models::qwen4_moe
