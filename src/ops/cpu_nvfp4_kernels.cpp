// Module: CPU NVFP4 topology discovery, SC6 6-bit scale packing/stamping, and WAITPKG spin/wait helpers.
// Siblings: cpu_nvfp4.cpp (pool, scheduling, dispatch); shared header: cpu_nvfp4_internal.hpp.
// Entry points: read_pcore_spin_us_env, parse_cpu_list_file, cpu_has_l3_cache, ue4m3_scales_all_normal,
//   sc6_pack_scales, pack_expert_slot_sc6, stamp_expert_{sc6_outlier,scale_flags}; owns spin/wait globals.
// Targets: Linux/Windows x86-64 (optional WAITPKG/TPAUSE with portable pause fallback).

#include "cpu_nvfp4_internal.hpp"

namespace extensa::ops {
namespace cpu_nvfp4_detail {

// Cached low-power CUDA wait toggle (-1 = uninitialized, 0 = disabled, 1 = enabled),
// hybrid P-core spin toggle, and P-core busy-spin window (EXTENSA_PCORE_SPIN_US, default 35 us).
// Refreshed in CpuNvfp4Pool::init() so env overrides in tests take effect immediately.
std::atomic<int> g_low_power_cuda_wait{-1};
std::atomic<int> g_hybrid_cuda_wait{-1};
std::atomic<uint32_t> g_pcore_spin_us{35u};

uint32_t read_pcore_spin_us_env() {
    if (const char* env_ps = std::getenv("EXTENSA_PCORE_SPIN_US"); env_ps && env_ps[0] != '\0') {
        const int v = std::atoi(env_ps);
        if (v >= 0 && v <= 20000) return static_cast<uint32_t>(v);
    }
    return 35u;
}

}  // namespace cpu_nvfp4_detail

using namespace cpu_nvfp4_detail;
namespace {

#ifndef _WIN32
// Parse Linux sysfs CPU list file (e.g. "0-5" or "0,2-5,8") into vector of CPU IDs.
void parse_cpu_list_file(const char* path, std::vector<uint32_t>& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return;
    std::string line;
    std::getline(ifs, line);
    std::vector<uint32_t> parsed = parse_cpu_list_string(line);
    out.insert(out.end(), parsed.begin(), parsed.end());
}
#endif

#ifndef _WIN32
bool cpu_has_l3_cache(uint32_t cpu_id) {
    const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu_id) + "/cache/index3/size";
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::string line;
    return static_cast<bool>(std::getline(ifs, line)) && !line.empty();
}
#endif

}  // namespace

bool ue4m3_scales_all_normal(const uint8_t* scales, size_t nbytes) {
    if (scales == nullptr || nbytes == 0u) return true;
    size_t i = 0u;
    const __m256i kEight = _mm256_set1_epi8(8);
    const __m256i kNan = _mm256_set1_epi8(0x7F);
    __m256i any_bad = _mm256_setzero_si256();
    for (; i + 31u < nbytes; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scales + i));
        // Signed comparison: (8 > v) is true for ALL bytes in [0x00..0x07] AND [0x80..0xFF]!
        // Combined with (v == 0x7F), catches every byte outside [0x08..0x7E] in 2 SIMD ops/32B!
        const __m256i bad = _mm256_or_si256(_mm256_cmpgt_epi8(kEight, v), _mm256_cmpeq_epi8(v, kNan));
        any_bad = _mm256_or_si256(any_bad, bad);
    }
    if (!_mm256_testz_si256(any_bad, any_bad)) return false;
    for (; i < nbytes; ++i) {
        const uint8_t b = scales[i];
        if (b < 0x08u || b > 0x7Eu) return false;
    }
    return true;
}

Sc6ScanResult sc6_scan_scales(const uint8_t* scales, size_t nbytes) {
    Sc6ScanResult res{};
    if (scales == nullptr || nbytes == 0u) {
        res.fits_sc6 = true;
        res.all_normal = true;
        return res;
    }
    size_t i = 0u;
    __m256i vmin = _mm256_set1_epi8(static_cast<char>(0xFFu));
    __m256i vmax = _mm256_setzero_si256();
    for (; i + 31u < nbytes; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scales + i));
        vmin = _mm256_min_epu8(vmin, v);
        vmax = _mm256_max_epu8(vmax, v);
    }
    alignas(32) uint8_t mn_arr[32], mx_arr[32];
    _mm256_store_si256(reinterpret_cast<__m256i*>(mn_arr), vmin);
    _mm256_store_si256(reinterpret_cast<__m256i*>(mx_arr), vmax);
    uint8_t mn = 0xFFu;
    uint8_t mx = 0x00u;
    if (i > 0u) {
        for (int k = 0; k < 32; ++k) {
            if (mn_arr[k] < mn) mn = mn_arr[k];
            if (mx_arr[k] > mx) mx = mx_arr[k];
        }
    }
    for (; i < nbytes; ++i) {
        if (scales[i] < mn) mn = scales[i];
        if (scales[i] > mx) mx = scales[i];
    }
    res.min_val = mn;
    res.max_val = mx;
    res.fits_sc6 = (static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn)) <= 63u;
    res.all_normal = (mn >= 0x08u && mx <= 0x7Eu);
    return res;
}

void sc6_pack_scales(const uint8_t* src_u8, size_t n_scales, uint8_t base_u8, uint8_t* dst_sc6) {
    if (src_u8 == nullptr || dst_sc6 == nullptr || n_scales == 0u) return;
    size_t i = 0u;
    size_t o = 0u;
    for (; i + 3u < n_scales; i += 4u, o += 3u) {
        const uint32_t v0 = static_cast<uint32_t>(static_cast<uint8_t>(src_u8[i + 0u] - base_u8)) & 0x3Fu;
        const uint32_t v1 = static_cast<uint32_t>(static_cast<uint8_t>(src_u8[i + 1u] - base_u8)) & 0x3Fu;
        const uint32_t v2 = static_cast<uint32_t>(static_cast<uint8_t>(src_u8[i + 2u] - base_u8)) & 0x3Fu;
        const uint32_t v3 = static_cast<uint32_t>(static_cast<uint8_t>(src_u8[i + 3u] - base_u8)) & 0x3Fu;
        const uint32_t w24 = v0 | (v1 << 6) | (v2 << 12) | (v3 << 18);
        dst_sc6[o + 0u] = static_cast<uint8_t>(w24 & 0xFFu);
        dst_sc6[o + 1u] = static_cast<uint8_t>((w24 >> 8) & 0xFFu);
        dst_sc6[o + 2u] = static_cast<uint8_t>((w24 >> 16) & 0xFFu);
    }
}

bool pack_expert_slot_sc6(uint8_t* sc6_slot,
                          const uint8_t* gate_scales_u8,
                          uint64_t gate_scale_u8_bytes,
                          uint64_t sc6_gate_scale_off,
                          const uint8_t* up_scales_u8,
                          uint64_t up_scale_u8_bytes,
                          uint64_t sc6_up_scale_off,
                          const uint8_t* down_scales_u8,
                          uint64_t down_scale_u8_bytes,
                          uint64_t sc6_down_scale_off,
                          uint64_t sc6_meta_off) {
    if ((gate_scale_u8_bytes & 3ull) != 0ull || (up_scale_u8_bytes & 3ull) != 0ull ||
        (down_scale_u8_bytes & 3ull) != 0ull) {
        return false;
    }
    const Sc6ScanResult sg = sc6_scan_scales(gate_scales_u8, static_cast<size_t>(gate_scale_u8_bytes));
    const Sc6ScanResult su = sc6_scan_scales(up_scales_u8, static_cast<size_t>(up_scale_u8_bytes));
    const Sc6ScanResult sd = sc6_scan_scales(down_scales_u8, static_cast<size_t>(down_scale_u8_bytes));
    if (!sg.fits_sc6 || !su.fits_sc6 || !sd.fits_sc6) {
        return false;
    }
    sc6_pack_scales(gate_scales_u8, static_cast<size_t>(gate_scale_u8_bytes), sg.min_val, sc6_slot + sc6_gate_scale_off);
    sc6_pack_scales(up_scales_u8, static_cast<size_t>(up_scale_u8_bytes), su.min_val, sc6_slot + sc6_up_scale_off);
    sc6_pack_scales(down_scales_u8, static_cast<size_t>(down_scale_u8_bytes), sd.min_val, sc6_slot + sc6_down_scale_off);
    auto* meta = reinterpret_cast<ExpertMetaPod*>(sc6_slot + sc6_meta_off);
    uint32_t flags = kExpertScaleFlagsMagic | kExpertScalePackedSc6;
    if (sg.all_normal) flags |= kExpertScaleFastGate;
    if (su.all_normal) flags |= kExpertScaleFastUp;
    if (sd.all_normal) flags |= kExpertScaleFastDown;
    meta->scale_flags = flags;
    meta->sc6_bases = static_cast<uint32_t>(sg.min_val)
                    | (static_cast<uint32_t>(su.min_val) << 8)
                    | (static_cast<uint32_t>(sd.min_val) << 16)
                    | kExpertSc6BasesTag;
    meta->outlier_scales_ptr = 0ull;
    return true;
}

void stamp_expert_sc6_outlier(uint8_t* sc6_slot,
                              uint64_t sc6_meta_off,
                              const uint8_t* outlier_scales_u8_contiguous,
                              uint64_t gate_scale_u8_bytes,
                              uint64_t up_scale_u8_bytes,
                              uint64_t down_scale_u8_bytes) {
    auto* meta = reinterpret_cast<ExpertMetaPod*>(sc6_slot + sc6_meta_off);
    uint32_t flags = kExpertScaleFlagsMagic | kExpertScaleOutlierCpuOnly;
    if (outlier_scales_u8_contiguous != nullptr) {
        if (ue4m3_scales_all_normal(outlier_scales_u8_contiguous, static_cast<size_t>(gate_scale_u8_bytes))) {
            flags |= kExpertScaleFastGate;
        }
        if (ue4m3_scales_all_normal(outlier_scales_u8_contiguous + gate_scale_u8_bytes,
                                    static_cast<size_t>(up_scale_u8_bytes))) {
            flags |= kExpertScaleFastUp;
        }
        if (ue4m3_scales_all_normal(outlier_scales_u8_contiguous + gate_scale_u8_bytes + up_scale_u8_bytes,
                                    static_cast<size_t>(down_scale_u8_bytes))) {
            flags |= kExpertScaleFastDown;
        }
    }
    meta->scale_flags = flags;
    meta->sc6_bases = 0u;
    meta->outlier_scales_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(outlier_scales_u8_contiguous));
}

uint32_t stamp_expert_scale_flags(uint8_t* host_slot,
                                  uint64_t gate_scale_off,
                                  uint64_t gate_scale_bytes,
                                  uint64_t up_scale_off,
                                  uint64_t up_scale_bytes,
                                  uint64_t down_scale_off,
                                  uint64_t down_scale_bytes,
                                  uint64_t meta_off) {
    uint32_t flags = kExpertScaleFlagsMagic;
    if (ue4m3_scales_all_normal(host_slot + gate_scale_off, static_cast<size_t>(gate_scale_bytes))) {
        flags |= kExpertScaleFastGate;
    }
    if (ue4m3_scales_all_normal(host_slot + up_scale_off, static_cast<size_t>(up_scale_bytes))) {
        flags |= kExpertScaleFastUp;
    }
    if (ue4m3_scales_all_normal(host_slot + down_scale_off, static_cast<size_t>(down_scale_bytes))) {
        flags |= kExpertScaleFastDown;
    }
    auto* meta = reinterpret_cast<ExpertMetaPod*>(host_slot + meta_off);
    meta->scale_flags = flags;
    return flags;
}

void stamp_all_expert_scale_flags(uint8_t* host_base,
                                  uint64_t slot_stride,
                                  uint32_t num_experts,
                                  uint64_t gate_scale_off,
                                  uint64_t gate_scale_bytes,
                                  uint64_t up_scale_off,
                                  uint64_t up_scale_bytes,
                                  uint64_t down_scale_off,
                                  uint64_t down_scale_bytes,
                                  uint64_t meta_off,
                                  uint32_t num_threads,
                                  uint32_t* out_fast_tensors) {
    if (host_base == nullptr || num_experts == 0u) {
        if (out_fast_tensors) *out_fast_tensors = 0u;
        return;
    }
    const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    const uint32_t nt = (num_threads > 0u)
                            ? std::clamp(num_threads, 1u, std::min(hw, num_experts))
                            : std::min<uint32_t>({10u, hw, num_experts});
    std::atomic<uint32_t> fast_count{0u};
    auto worker = [&](uint32_t t0, uint32_t t1) {
        uint32_t local_fast = 0u;
        for (uint32_t e = t0; e < t1; ++e) {
            const uint32_t fl = stamp_expert_scale_flags(
                host_base + static_cast<uint64_t>(e) * slot_stride,
                gate_scale_off, gate_scale_bytes,
                up_scale_off, up_scale_bytes,
                down_scale_off, down_scale_bytes,
                meta_off);
            local_fast += ((fl & kExpertScaleFastGate) ? 1u : 0u) +
                          ((fl & kExpertScaleFastUp) ? 1u : 0u) +
                          ((fl & kExpertScaleFastDown) ? 1u : 0u);
        }
        fast_count.fetch_add(local_fast, std::memory_order_relaxed);
    };
    if (nt <= 1u || num_experts < 64u) {
        worker(0u, num_experts);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(nt - 1u);
        for (uint32_t ti = 1u; ti < nt; ++ti) {
            const uint32_t e0 = (num_experts * ti) / nt;
            const uint32_t e1 = (num_experts * (ti + 1u)) / nt;
            ts.emplace_back(worker, e0, e1);
        }
        worker(0u, num_experts / nt);
        for (auto& t : ts) t.join();
    }
    if (out_fast_tensors) *out_fast_tensors = fast_count.load(std::memory_order_relaxed);
}

bool cpu_supports_waitpkg() {
    static const bool supported = []() -> bool {
#if EXTENSA_HAS_WAITPKG_INTRIN
        if (cpuid_max_leaf() < 7u) return false;
        uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
        query_cpuid(7u, 0u, eax, ebx, ecx, edx);
        return (ecx & (1u << 5)) != 0u;
#else
        return false;
#endif
    }();
    return supported;
}

CpuSpinMode parse_cpu_spin_mode(const char* env_val) {
    if (env_val == nullptr || env_val[0] == '\0') return CpuSpinMode::Auto;
    std::string s(env_val);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "legacy") return CpuSpinMode::Legacy;
    if (s == "tpause" || s == "umwait" || s == "waitpkg") return CpuSpinMode::Tpause;
    if (s == "short") return CpuSpinMode::Short;
    if (s == "hybrid") return CpuSpinMode::Hybrid;
    return CpuSpinMode::Auto;
}

bool cpu_low_power_cuda_wait_enabled() {
    int v = g_low_power_cuda_wait.load(std::memory_order_relaxed);
    if (v < 0) {
        const CpuSpinMode m = parse_cpu_spin_mode(std::getenv("EXTENSA_CPU_SPIN_MODE"));
        v = (m != CpuSpinMode::Legacy && cpu_supports_waitpkg()) ? 1 : 0;
        g_low_power_cuda_wait.store(v, std::memory_order_relaxed);
        g_hybrid_cuda_wait.store((m == CpuSpinMode::Auto || m == CpuSpinMode::Hybrid) ? 1 : 0,
                                 std::memory_order_relaxed);
        g_pcore_spin_us.store(read_pcore_spin_us_env(), std::memory_order_relaxed);
    }
    return v != 0;
}

void cpu_low_power_cuda_wait_step(uint32_t poll_iter) {
    const uint64_t tpu = query_tsc_per_us();
    int hyb = g_hybrid_cuda_wait.load(std::memory_order_relaxed);
    if (hyb < 0) {
        const CpuSpinMode m = parse_cpu_spin_mode(std::getenv("EXTENSA_CPU_SPIN_MODE"));
        hyb = (m == CpuSpinMode::Auto || m == CpuSpinMode::Hybrid) ? 1 : 0;
        g_hybrid_cuda_wait.store(hyb, std::memory_order_relaxed);
        g_pcore_spin_us.store(read_pcore_spin_us_env(), std::memory_order_relaxed);
    }
    if (hyb != 0) {
        // Hybrid P-core short-spin: keep Core 0 P-core boosted across tight inter-layer CUDA waits
        // for EXTENSA_PCORE_SPIN_US (default 35 us) before entering TPAUSE C0.2 on longer waits.
        thread_local uint64_t t_wait_start_tsc = 0ull;
        const uint64_t now = read_tsc_fast();
        if (poll_iter == 0u) t_wait_start_tsc = now;
        const uint64_t spin_us = static_cast<uint64_t>(g_pcore_spin_us.load(std::memory_order_relaxed));
        if (spin_us > 0ull && (now - t_wait_start_tsc) < spin_us * tpu) {
            _mm_pause();
            return;
        }
    } else if (poll_iter < 32u) {
        // Legacy pure-Tpause mode: short hot poll (~10-15 us) for almost-complete GPU events
        _mm_pause();
        return;
    }
    // WaitPkg TPAUSE C0.2: 4 us steps for inter-layer GPU waits (~200 us, ~2 us avg wake),
    // 10 us steps for multi-ms draft/lm_head waits, 25 us steps for >5 ms prefill waits.
    const uint64_t step_us = (poll_iter < 100u) ? 4ull : ((poll_iter < 600u) ? 10ull : 25ull);
    waitpkg_tpause_c02(read_tsc_fast() + step_us * tpu);
}

std::vector<uint32_t> parse_cpu_list_string(const std::string& text) {
    constexpr uint32_t kMaxCpuId = 4096u;
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() &&
               (text[i] == ',' || text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) {
            ++i;
        }
        if (i >= text.size()) break;
        size_t j = i;
        while (j < text.size() && text[j] >= '0' && text[j] <= '9') ++j;
        if (j == i) break;
        uint32_t a = 0u;
        const auto res_a = std::from_chars(text.data() + i, text.data() + j, a);
        const bool a_ok = (res_a.ec == std::errc() && a <= kMaxCpuId);
        if (j < text.size() && text[j] == '-') {
            const size_t k = j + 1;
            size_t m = k;
            while (m < text.size() && text[m] >= '0' && text[m] <= '9') ++m;
            if (m > k) {
                uint32_t b = 0u;
                const auto res_b = std::from_chars(text.data() + k, text.data() + m, b);
                if (a_ok && res_b.ec == std::errc() && b >= a && b <= kMaxCpuId) {
                    for (uint32_t c = a; c <= b; ++c) out.push_back(c);
                } else if (a_ok) {
                    out.push_back(a);
                }
                i = m;
                continue;
            }
        }
        if (a_ok) {
            out.push_back(a);
        }
        i = j;
    }
    return out;
}

std::vector<uint32_t> select_one_per_physical_core(const std::vector<uint32_t>& candidates,
                                                   const std::vector<std::vector<uint32_t>>& siblings_by_cpu) {
    uint32_t max_id = 0;
    for (uint32_t c : candidates) max_id = std::max(max_id, c);
    for (const auto& sibs : siblings_by_cpu) {
        for (uint32_t s : sibs) max_id = std::max(max_id, s);
    }

    std::vector<uint8_t> claimed(static_cast<size_t>(max_id) + 1u, 0u);
    std::vector<uint32_t> selected;
    selected.reserve(candidates.size());

    for (uint32_t c : candidates) {
        if (claimed[c]) continue;
        selected.push_back(c);
        claimed[c] = 1u;
        if (c < siblings_by_cpu.size()) {
            for (uint32_t sib : siblings_by_cpu[c]) {
                claimed[sib] = 1u;
            }
        }
    }
    return selected;
}

CpuTopologyPlan build_cpu_topology_plan(uint32_t hw,
                                        const std::vector<uint32_t>& p_cores,
                                        const std::vector<uint32_t>& e_cores,
                                        const std::vector<std::vector<uint32_t>>& siblings_by_cpu) {
    hw = std::max<uint32_t>(1u, hw);
    CpuTopologyPlan plan;

    std::vector<uint32_t> candidates;
    if (!p_cores.empty()) {
        candidates.reserve(p_cores.size() + e_cores.size());
        candidates.insert(candidates.end(), p_cores.begin(), p_cores.end());
        candidates.insert(candidates.end(), e_cores.begin(), e_cores.end());
    } else {
        candidates.reserve(hw);
        for (uint32_t c = 0; c < hw; ++c) candidates.push_back(c);
    }

    plan.physical_cpus = select_one_per_physical_core(candidates, siblings_by_cpu);
    if (!p_cores.empty() && !e_cores.empty()) {
        plan.p_core_count = static_cast<uint32_t>(select_one_per_physical_core(p_cores, siblings_by_cpu).size());
    } else {
        plan.p_core_count = 0u;
    }
    if (plan.physical_cpus.empty()) {
        for (uint32_t c = 0; c < hw; ++c) plan.physical_cpus.push_back(c);
    }

    uint32_t max_id = hw - 1u;
    for (uint32_t c : plan.physical_cpus) max_id = std::max(max_id, c);
    for (uint32_t c : candidates) max_id = std::max(max_id, c);

    std::vector<uint8_t> added(static_cast<size_t>(max_id) + 1u, 0u);
    plan.all_cpus.reserve(std::max<size_t>(hw, plan.physical_cpus.size()));
    auto push_unique = [&](uint32_t c) {
        if (c < added.size() && !added[c]) {
            added[c] = 1u;
            plan.all_cpus.push_back(c);
        }
    };
    for (uint32_t c : plan.physical_cpus) push_unique(c);
    for (uint32_t c : candidates) push_unique(c);
    for (uint32_t c = 0; c < hw; ++c) push_unique(c);

    constexpr uint32_t kMaxDefaultThreads = 16u;
    const uint32_t phys = static_cast<uint32_t>(plan.physical_cpus.size());
    if (phys >= hw && hw >= 4u) {
        // Non-SMT, non-hybrid (or sysfs topology unavailable): leave 1 core for OS/CUDA headroom.
        plan.default_threads = std::min<uint32_t>(phys - 1u, kMaxDefaultThreads);
    } else {
        // Intel hybrid (LP-E cores provide headroom) or SMT (idle siblings provide headroom): 1 worker per physical core.
        plan.default_threads = std::clamp(phys, 1u, kMaxDefaultThreads);
    }
    // Arrow Lake / Intel hybrid active default: P + min(4, E/2) (e.g. 6P+4E = 10T on Core Ultra 7 255H),
    // avoiding 2nd E-core cluster ring/DDR5 contention while keeping full P+E pool ready for online auto-probe.
    const uint32_t e_phys = (plan.p_core_count > 0u && phys > plan.p_core_count)
                                ? (phys - plan.p_core_count)
                                : 0u;
    if (plan.p_core_count > 0u && e_phys >= 4u) {
        plan.hybrid_default_active = std::min<uint32_t>(
            plan.default_threads,
            plan.p_core_count + std::min<uint32_t>(4u, e_phys / 2u));
    } else {
        plan.hybrid_default_active = plan.default_threads;
    }
    // Online-probe middle arm P + min(6, E) (6P+6E = 12T on 255H): fills the 10T -> 14T gap where the second
    // E-core cluster is only partly awake. Never the default; the probe keeps 10T unless 12T measurably wins.
    plan.hybrid_mid_active = 0u;
    if (plan.p_core_count > 0u && e_phys >= 4u) {
        const uint32_t mid = std::min<uint32_t>(plan.default_threads,
                                                plan.p_core_count + std::min<uint32_t>(6u, e_phys));
        if (mid > plan.hybrid_default_active && mid < plan.default_threads) {
            plan.hybrid_mid_active = mid;
        }
    }
    return plan;
}

uint32_t select_hybrid_probe_winner(const HybridProbeArm* arms, uint32_t num_arms) {
    if (arms == nullptr || num_arms == 0u || !(arms[0].ms > 0.0) || !(arms[0].gb > 0.0)) return 0u;
    uint32_t best = 0u;
    double best_ms_per_gb = (arms[0].ms / arms[0].gb) * 0.98;
    for (uint32_t i = 1; i < num_arms; ++i) {
        if (!(arms[i].ms > 0.0) || !(arms[i].gb > 0.0)) continue;
        const double v = arms[i].ms / arms[i].gb;
        if (v < best_ms_per_gb) {
            best = i;
            best_ms_per_gb = v;
        }
    }
    return best;
}

CpuTopologyPlan discover_cpu_topology() {
    const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    std::vector<uint32_t> p_cores, e_cores;
    std::vector<std::vector<uint32_t>> siblings_by_cpu;
#ifdef _WIN32
    extensa::compat::query_windows_cpu_topology(hw, p_cores, e_cores, siblings_by_cpu);
#else
    parse_cpu_list_file("/sys/devices/cpu_core/cpus", p_cores);
    parse_cpu_list_file("/sys/devices/cpu_atom/cpus", e_cores);

    // Exclude LP-E cores lacking L3 cache from e_cores (e.g. Arrow Lake SoC-tile LP-E 14-15 have no L3
    // and cause 6.4x barrier stalls if ever listed in cpu_atom/cpus).
    if (!p_cores.empty() && !e_cores.empty()) {
        bool p_has_l3 = false;
        for (uint32_t c : p_cores) {
            if (cpu_has_l3_cache(c)) {
                p_has_l3 = true;
                break;
            }
        }
        if (p_has_l3) {
            std::vector<uint32_t> e_with_l3;
            e_with_l3.reserve(e_cores.size());
            for (uint32_t c : e_cores) {
                if (cpu_has_l3_cache(c)) e_with_l3.push_back(c);
            }
            if (!e_with_l3.empty()) {
                e_cores = std::move(e_with_l3);
            }
        }
    }

    uint32_t max_cpu = hw;
    for (uint32_t c : p_cores) max_cpu = std::max(max_cpu, c + 1u);
    for (uint32_t c : e_cores) max_cpu = std::max(max_cpu, c + 1u);

    siblings_by_cpu.resize(max_cpu);
    for (uint32_t c = 0; c < max_cpu; ++c) {
        const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
        parse_cpu_list_file(path.c_str(), siblings_by_cpu[c]);
    }
#endif
    return build_cpu_topology_plan(hw, p_cores, e_cores, siblings_by_cpu);
}

void quantize_split_q8_16_interleaved_ref(const float* x,
                                          uint32_t n,
                                          int8_t* q_even,
                                          int8_t* q_odd,
                                          int32_t* bias12,
                                          float* scales) {
    quantize_split_q8_16_interleaved(x, n, q_even, q_odd, bias12, scales);
}

}  // namespace extensa::ops
