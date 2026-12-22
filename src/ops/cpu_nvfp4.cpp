// Module: CpuNvfp4Pool thread pool, hybrid P/E-core scheduling, V2/V3 partition planning, and expert execution.
// Siblings: cpu_nvfp4_kernels.cpp (topology, sc6, spin/wait); shared header: cpu_nvfp4_internal.hpp.
// Entry points: CpuNvfp4Pool::{init,shutdown,worker_loop,dispatch_stage,plan_v2_partitions,
//   select_hybrid_active_threads,run_experts}, pin_thread_to_cpu, sc6_unpack_scales.
// Targets: x86-64 hybrid & homogeneous CPUs (AVX2/F16C/AVX-VNNI with portable fallback).

#include "cpu_nvfp4_internal.hpp"

namespace extensa::ops {
using namespace cpu_nvfp4_detail;
namespace {

void pin_thread_to_cpu(uint32_t cpu_idx) {
    extensa::compat::pin_thread_to_cpu(cpu_idx);
}

}  // namespace

// Keep SC6 unpacking visible for constant propagation in run_stage_slice.
void sc6_unpack_scales(const uint8_t* src_sc6, size_t n_scales, uint8_t base_u8, uint8_t* dst_u8) {
    if (src_sc6 == nullptr || dst_u8 == nullptr || n_scales == 0u) return;
    size_t i = 0u;
    size_t o = 0u;
    for (; o + 3u < n_scales; i += 3u, o += 4u) {
        const uint32_t w24 = static_cast<uint32_t>(src_sc6[i + 0u])
                           | (static_cast<uint32_t>(src_sc6[i + 1u]) << 8)
                           | (static_cast<uint32_t>(src_sc6[i + 2u]) << 16);
        dst_u8[o + 0u] = static_cast<uint8_t>((w24 & 0x3Fu) + base_u8);
        dst_u8[o + 1u] = static_cast<uint8_t>(((w24 >> 6) & 0x3Fu) + base_u8);
        dst_u8[o + 2u] = static_cast<uint8_t>(((w24 >> 12) & 0x3Fu) + base_u8);
        dst_u8[o + 3u] = static_cast<uint8_t>(((w24 >> 18) & 0x3Fu) + base_u8);
    }
}

CpuNvfp4Pool::~CpuNvfp4Pool() { shutdown(); }

void CpuNvfp4Pool::init(uint32_t num_threads) {
    shutdown();
    const CpuTopologyPlan topo = discover_cpu_topology();
    const uint32_t hw = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.all_cpus.size()));
    worker_cpus_ = topo.all_cpus;
    explicit_threads_ = (num_threads != 0u);
    num_threads_ = explicit_threads_ ? std::clamp(num_threads, 1u, hw) : topo.default_threads;
    num_pcores_ = (topo.p_core_count > 0u && topo.p_core_count < num_threads_) ? topo.p_core_count : 0u;
    spin_mode_ = parse_cpu_spin_mode(std::getenv("EXTENSA_CPU_SPIN_MODE"));
    pcore_spin_us_ = read_pcore_spin_us_env();
    use_hybrid_spin_ = (spin_mode_ == CpuSpinMode::Auto || spin_mode_ == CpuSpinMode::Hybrid);
    use_waitpkg_ = cpu_supports_waitpkg() &&
                   (spin_mode_ == CpuSpinMode::Auto || spin_mode_ == CpuSpinMode::Hybrid ||
                    spin_mode_ == CpuSpinMode::Tpause);
    g_low_power_cuda_wait.store((spin_mode_ != CpuSpinMode::Legacy && cpu_supports_waitpkg()) ? 1 : 0,
                                std::memory_order_relaxed);
    g_hybrid_cuda_wait.store(use_hybrid_spin_ ? 1 : 0, std::memory_order_relaxed);
    g_pcore_spin_us.store(pcore_spin_us_, std::memory_order_relaxed);
    down_pf16_ = true;
    if (const char* env_pf = std::getenv("EXTENSA_CPU_DOWN_PF16"); env_pf != nullptr && env_pf[0] != '\0') {
        down_pf16_ = (std::atoi(env_pf) != 0);
    }
    bool hybrid_auto_env = true;
    if (const char* env_ha = std::getenv("EXTENSA_CPU_HYBRID_AUTO"); env_ha != nullptr && env_ha[0] != '\0') {
        hybrid_auto_env = (std::atoi(env_ha) != 0);
    }
    hybrid_auto_eligible_ = !explicit_threads_ && hybrid_auto_env &&
                            (num_pcores_ > 0u) &&
                            (topo.hybrid_default_active > num_pcores_) &&
                            (topo.hybrid_default_active < num_threads_);
    // Probe arms, ascending: low default (6P+4E=10T), optional mid (6P+6E=12T), high (all P+E, 14T on 255H).
    for (auto& a : hybrid_arms_) a = HybridProbeArm{};
    hybrid_num_arms_ = 0u;
    hybrid_arms_[hybrid_num_arms_++].threads = hybrid_auto_eligible_ ? topo.hybrid_default_active : num_threads_;
    if (hybrid_auto_eligible_) {
        if (topo.hybrid_mid_active > topo.hybrid_default_active && topo.hybrid_mid_active < num_threads_) {
            hybrid_arms_[hybrid_num_arms_++].threads = topo.hybrid_mid_active;
        }
        hybrid_arms_[hybrid_num_arms_++].threads = num_threads_;
    }
    hybrid_chosen_threads_ = hybrid_arms_[0].threads;
    hybrid_probe_phase_ = 0u;
    hybrid_probe_step_ = 0u;
    active_threads_ = hybrid_chosen_threads_;
    last_dispatched_active_ = active_threads_;
    active_threads_atomic_.store(active_threads_, std::memory_order_release);

    tsc_per_us_ = query_tsc_per_us();
    s5_start_.assign(num_threads_, 0u);
    s5_end_.assign(num_threads_, 0u);
    s6_start_.assign(num_threads_, 0u);
    s6_end_.assign(num_threads_, 0u);
    stop_.store(false, std::memory_order_relaxed);
    epoch_.store(0, std::memory_order_relaxed);

    inter_f32_.assign(static_cast<size_t>(kMaxGroupedPairs) * 2048u, 0.0f);
    inter_q8_even_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u * 8u, 0);
    inter_q8_odd_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u * 8u, 0);
    inter_bias12_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u, 0);
    inter_scales_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u, 0.0f);

    // Pin calling thread (worker 0) to first fast P-core and spawn workers pinned to discovered P+E topology.
    init_thread_id_ = std::this_thread::get_id();
    if (worker_cpus_.size() >= num_threads_ && hw >= 4u) {
#ifndef _WIN32
        has_saved_affinity_ = (sched_getaffinity(0, sizeof(cpu_set_t), &saved_caller_affinity_) == 0);
        pin_thread_to_cpu(worker_cpus_[0]);
#else
        if (worker_cpus_[0] < 64u) {
            const DWORD_PTR prev = ::SetThreadAffinityMask(::GetCurrentThread(),
                                                           static_cast<DWORD_PTR>(1ULL << worker_cpus_[0]));
            if (prev != 0) {
                saved_win_affinity_ = static_cast<uintptr_t>(prev);
                has_saved_affinity_ = true;
            }
        } else {
            pin_thread_to_cpu(worker_cpus_[0]);
        }
#endif
    }
    workers_.reserve(num_threads_ - 1);
    for (uint32_t tid = 1; tid < num_threads_; ++tid) {
        workers_.emplace_back(&CpuNvfp4Pool::worker_loop, this, tid);
    }
}

void CpuNvfp4Pool::shutdown() {
    if (!workers_.empty()) {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(cv_mu_);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }
    num_threads_ = 0;
    active_threads_ = 0;
    last_dispatched_active_ = 0;
    active_threads_atomic_.store(0u, std::memory_order_release);
    if (has_saved_affinity_ && std::this_thread::get_id() == init_thread_id_) {
#ifndef _WIN32
        (void) sched_setaffinity(0, sizeof(cpu_set_t), &saved_caller_affinity_);
#else
        if (saved_win_affinity_ != 0) {
            (void) ::SetThreadAffinityMask(::GetCurrentThread(), static_cast<DWORD_PTR>(saved_win_affinity_));
        }
#endif
        has_saved_affinity_ = false;
    }
}

void CpuNvfp4Pool::worker_loop(uint32_t tid) {
    if (tid < worker_cpus_.size() && std::thread::hardware_concurrency() >= 4u) {
        pin_thread_to_cpu(worker_cpus_[tid]);
    }
    uint64_t seen = 0;
    const CpuSpinMode mode = spin_mode_;
    const bool use_waitpkg = use_waitpkg_;
    const bool use_hybrid_spin = use_hybrid_spin_;
    const bool is_pcore_worker = (num_pcores_ == 0u) || (tid < num_pcores_);
    const uint64_t pcore_spin_us = static_cast<uint64_t>(pcore_spin_us_);
    const uint64_t tpu = tsc_per_us_;
    while (true) {
        // Parked E-core workers (tid >= active_threads_, e.g. threads 10..13 in 6P+4E mode) sleep at 0% CPU
        // without bumping sleeping_ so active-path dispatches pay zero mutex/futex overhead.
        if (tid >= active_threads_atomic_.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> lk(cv_mu_);
                cv_.wait(lk, [&]() {
                    if (stop_.load(std::memory_order_seq_cst)) return true;
                    return tid < active_threads_atomic_.load(std::memory_order_acquire) &&
                           epoch_.load(std::memory_order_seq_cst) != seen;
                });
            }
            if (stop_.load(std::memory_order_acquire)) return;
            const uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (tid >= active_threads_atomic_.load(std::memory_order_acquire) || cur == seen) {
                continue;
            }
            seen = cur;
            run_stage_slice(tid, cur_job_);
            done_count_.fetch_add(1, std::memory_order_release);
            continue;
        }

        // Worker wait policy (EXTENSA_CPU_SPIN_MODE=auto|hybrid|legacy|tpause|waitpkg|short):
        // - auto/hybrid (default): P-core workers busy-spin (_mm_pause) for EXTENSA_PCORE_SPIN_US (default 35 us)
        //   to keep P-cores boosted across active decode inter-layer gaps before transitioning to UMWAIT C0.1 ->
        //   futex sleep between turns; E-core workers spin briefly (15 us) then enter UMWAIT C0.1 -> futex.
        // - tpause/waitpkg: original 25 us hot spin then 15 ms UMWAIT C0.1 -> futex.
        // - short: 700 us hot spin then futex.
        // - legacy: original 400,000-iter _mm_pause() spin then futex.
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            if (mode == CpuSpinMode::Legacy) {
                for (int spin = 0; spin < 400000; ++spin) {
                    _mm_pause();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            } else if (use_hybrid_spin) {
                const uint64_t hot_us = is_pcore_worker
                                            ? (use_waitpkg ? pcore_spin_us : std::max<uint64_t>(pcore_spin_us, 700ull))
                                            : (use_waitpkg ? 15ull : 700ull);
                if (hot_us > 0ull) {
                    const uint64_t hot_deadline = read_tsc_fast() + hot_us * tpu;
                    while (read_tsc_fast() < hot_deadline) {
                        _mm_pause();
                        cur = epoch_.load(std::memory_order_acquire);
                        if (cur != seen) break;
                    }
                }
                if (cur == seen && use_waitpkg) {
                    const uint64_t wait_deadline = read_tsc_fast() + 15000ull * tpu;
                    while ((cur = epoch_.load(std::memory_order_acquire)) == seen) {
                        if (stop_.load(std::memory_order_acquire)) break;
                        const uint64_t now = read_tsc_fast();
                        if (now >= wait_deadline) break;
                        waitpkg_umwait_epoch(&epoch_, seen, wait_deadline);
                    }
                }
            } else if (use_waitpkg) {
                const uint64_t hot_deadline = read_tsc_fast() + 25ull * tpu;
                while (read_tsc_fast() < hot_deadline) {
                    _mm_pause();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
                if (cur == seen) {
                    const uint64_t wait_deadline = read_tsc_fast() + 15000ull * tpu;
                    while ((cur = epoch_.load(std::memory_order_acquire)) == seen) {
                        if (stop_.load(std::memory_order_acquire)) break;
                        const uint64_t now = read_tsc_fast();
                        if (now >= wait_deadline) break;
                        waitpkg_umwait_epoch(&epoch_, seen, wait_deadline);
                    }
                }
            } else {
                // Short spin (~700 us) matching tight inter-layer decode gaps, then OS sleep across draft/lm_head.
                const uint64_t hot_deadline = read_tsc_fast() + 700ull * tpu;
                while (read_tsc_fast() < hot_deadline) {
                    _mm_pause();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            }
        }
        if (cur == seen && !stop_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(cv_mu_);
            sleeping_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lk, [&]() {
                return stop_.load(std::memory_order_seq_cst) ||
                       epoch_.load(std::memory_order_seq_cst) != seen;
            });
            sleeping_.fetch_sub(1, std::memory_order_seq_cst);
            cur = epoch_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = cur;
        if (tid >= active_threads_atomic_.load(std::memory_order_acquire)) {
            continue;
        }

        run_stage_slice(tid, cur_job_);
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void CpuNvfp4Pool::dispatch_stage(int stage, uint32_t active_t) {
    const uint32_t eff_t = (active_t == 0u) ? active_threads_ : std::clamp(active_t, 1u, num_threads_);
    cur_job_.stage = stage;
    cur_job_.active_threads = eff_t;
    next_work_.store((stage == 58) ? s5_dyn_start_ : 0u, std::memory_order_relaxed);
    next_xq_.store(0, std::memory_order_relaxed);
    xq_done_.store(0, std::memory_order_relaxed);
    phase5_done_.store(0, std::memory_order_relaxed);
    next_work6_.store((stage == 58) ? s6_dyn_start_ : 0u, std::memory_order_relaxed);
    if (eff_t <= 1u) {
        run_stage_slice(0, cur_job_);
        return;
    }
    const bool need_wake_parked = (eff_t > last_dispatched_active_);
    last_dispatched_active_ = eff_t;
    active_threads_atomic_.store(eff_t, std::memory_order_release);

    done_count_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (need_wake_parked || sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(cv_mu_);
        cv_.notify_all();
    }

    run_stage_slice(0, cur_job_);

    const uint32_t expected = eff_t - 1u;
    if (use_waitpkg_) {
        const uint64_t tpu = tsc_per_us_;
        if (use_hybrid_spin_ && pcore_spin_us_ > 0u) {
            const uint64_t spin_deadline = read_tsc_fast() + static_cast<uint64_t>(pcore_spin_us_) * tpu;
            while (done_count_.load(std::memory_order_acquire) < expected && read_tsc_fast() < spin_deadline) {
                _mm_pause();
            }
        }
        while (done_count_.load(std::memory_order_acquire) < expected) {
            waitpkg_umwait_u32_lt(&done_count_, expected, read_tsc_fast() + 500ull * tpu);
        }
    } else {
        while (done_count_.load(std::memory_order_acquire) < expected) {
            _mm_pause();
        }
    }
}

void CpuNvfp4Pool::plan_v2_partitions(uint32_t num_unique, uint32_t hidden_size, uint32_t inter_size, uint32_t active_t) {
    const uint32_t inter_groups = inter_size >> 4;
    const uint32_t total_chunks5 = num_unique * inter_groups;
    const bool is_hybrid = (num_pcores_ > 0u && num_pcores_ < active_t);
    auto core_weight = [&](uint32_t t) -> uint32_t {
        if (!is_hybrid) return 1u;
        return (t < num_pcores_) ? 17u : 10u;
    };
    uint32_t wsum = 0u;
    for (uint32_t t = 0; t < active_t; ++t) wsum += core_weight(t);

    if (active_t <= 1u) {
        s5_start_[0] = 0u;
        s5_end_[0] = total_chunks5;
        s5_dyn_start_ = total_chunks5;
        s6_start_[0] = 0u;
        s6_end_[0] = hidden_size;
        s6_dyn_start_ = hidden_size;
        return;
    }

    // Small-num_unique (1..2) P-first guided steal: give P-cores contiguous initial chunks (zero atomic
    // contention!) and give E-cores ZERO static chunks so slow E-cores never trap P-cores waiting on
    // exp_s5_done_[0] < inter_groups; E-cores steal dynamically from s5_dyn_start_ and yield final tail!
    if (num_unique <= 2u && is_hybrid) {
        const uint32_t p_chunks = (total_chunks5 * 50u) / 100u;
        uint32_t pos = 0u;
        for (uint32_t t = 0; t < active_t; ++t) {
            if (t < num_pcores_) {
                s5_start_[t] = pos;
                pos = (p_chunks * (t + 1u)) / num_pcores_;
                s5_end_[t] = pos;
            } else {
                s5_start_[t] = 0u;
                s5_end_[t] = 0u;
            }
        }
        s5_dyn_start_ = pos;
    } else {
        const uint32_t static_c5 = (total_chunks5 * 78u) / 100u;
        uint32_t acc = 0u;
        uint32_t pos = 0u;
        for (uint32_t t = 0; t < active_t; ++t) {
            s5_start_[t] = pos;
            acc += core_weight(t);
            pos = (static_c5 * acc) / wsum;
            s5_end_[t] = pos;
        }
        s5_dyn_start_ = pos;
    }

    // Stage 6: 16-row (64B-aligned output) blocks
    const uint32_t total_b6 = hidden_size / 16u;
    const uint32_t static_b6 = (total_b6 >= 16u) ? ((total_b6 * 78u) / 100u) : 0u;
    uint32_t acc = 0u;
    uint32_t pos = 0u;
    for (uint32_t t = 0; t < active_t; ++t) {
        s6_start_[t] = pos * 16u;
        acc += core_weight(t);
        pos = (static_b6 * acc) / wsum;
        s6_end_[t] = pos * 16u;
    }
    s6_dyn_start_ = pos * 16u;
}

uint32_t CpuNvfp4Pool::select_hybrid_active_threads(uint32_t num_unique, bool& out_measure) {
    out_measure = false;
    if (!hybrid_auto_eligible_ || num_unique < 3u) {
        return active_threads_;
    }
    constexpr uint32_t kWarmupCalls = 12u;
    constexpr uint32_t kReprobeInterval = 2000u;
    auto reset_arms = [&]() {
        for (uint32_t i = 0; i < hybrid_num_arms_; ++i) {
            hybrid_arms_[i].ms = 0.0;
            hybrid_arms_[i].gb = 0.0;
        }
    };

    if (hybrid_probe_phase_ == 0u) {
        if (++hybrid_probe_step_ >= kWarmupCalls) {
            hybrid_probe_phase_ = 1u;
            hybrid_probe_step_ = 0u;
            reset_arms();
        }
        return hybrid_chosen_threads_;
    }
    if (hybrid_probe_phase_ == 1u) {
        out_measure = true;
        // Interleave arms 2-by-2 (L,L,M,M,H,H,L,L,...) to cancel thermal/prompt drift while amortizing E-core wake.
        return hybrid_arms_[(hybrid_probe_step_ >> 1) % hybrid_num_arms_].threads;
    }
    // Steady phase: re-probe periodically to adapt to thermal throttle or workload shifts.
    if (++hybrid_probe_step_ >= kReprobeInterval) {
        hybrid_probe_phase_ = 1u;
        hybrid_probe_step_ = 0u;
        reset_arms();
        out_measure = true;
        return hybrid_arms_[0].threads;
    }
    return hybrid_chosen_threads_;
}

void CpuNvfp4Pool::record_hybrid_probe_sample(uint32_t used_threads, double dt_ms, double bytes_gb) {
    if (hybrid_probe_phase_ != 1u || !(dt_ms > 0.0) || !(bytes_gb > 0.0)) return;
    uint32_t arm = 0u;
    for (uint32_t i = 1; i < hybrid_num_arms_; ++i) {
        if (hybrid_arms_[i].threads == used_threads) arm = i;
    }
    hybrid_arms_[arm].ms += dt_ms;
    hybrid_arms_[arm].gb += bytes_gb;
    constexpr uint32_t kProbeCallsPerArm = 8u;
    if (++hybrid_probe_step_ >= kProbeCallsPerArm * hybrid_num_arms_) {
        const uint32_t winner = hybrid_arms_[select_hybrid_probe_winner(hybrid_arms_, hybrid_num_arms_)].threads;
        hybrid_chosen_threads_ = winner;
        active_threads_ = winner;
        hybrid_probe_phase_ = 2u;
        hybrid_probe_step_ = 0u;
    }
}

void CpuNvfp4Pool::run_stage_slice(uint32_t tid, const Job& job) {
    auto body = [&](auto VnniTag) {
        constexpr bool kVnni = decltype(VnniTag)::value;
    if (job.stage == 1) {
        const uint32_t total_rows = job.num_experts * job.inter_size;
        const uint32_t num_groups = job.hidden_size >> 4;
        const uint32_t inter_groups = job.inter_size >> 4;
        const uint32_t row_data_bytes = job.hidden_size >> 1;
        constexpr uint32_t kChunk = 16u;
        ResolvedExpertScales sc_arr[kMaxExperts];
        for (uint32_t k = 0; k < job.num_experts; ++k) {
            const uint8_t* slot = job.host_slots[k];
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
            sc_arr[k] = resolve_expert_scales(slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                                              num_groups, job.inter_size, inter_groups);
        }
        uint8_t gs_tmp[kMaxGroups], us_tmp[kMaxGroups];

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= total_rows) break;
            const uint32_t r1 = std::min(r0 + kChunk, total_rows);
            for (uint32_t flat = r0; flat < r1; ++flat) {
                const uint32_t k = flat / job.inter_size;
                const uint32_t row = flat % job.inter_size;
                const uint8_t* slot = job.host_slots[k];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const ResolvedExpertScales& sc = sc_arr[k];
                const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* g_scale = resolve_row_u8_scales(sc.gate_base_ptr, row, sc.gu_row_stride, num_groups,
                                                               sc.is_sc6, sc.gate_base_u8, gs_tmp);
                const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* u_scale = resolve_row_u8_scales(sc.up_base_ptr, row, sc.gu_row_stride, num_groups,
                                                               sc.is_sc6, sc.up_base_u8, us_tmp);
                float gv = 0.0f, uv = 0.0f;
                nvfp4_gate_up_dot_avx2<kVnni>(g_data, g_scale, u_data, u_scale,
                                       x_q8_even_, x_q8_odd_, x_bias12_, x_scales_, num_groups, gv, uv);
                gv *= meta->gate_weight_scale2;
                uv *= meta->up_weight_scale2;
                inter_f32_[k * job.inter_size + row] =
                    (job.gate_softcap > 0.0f || job.up_softcap > 0.0f)
                        ? apply_gated_swiglu_scalar(gv, uv, job.gate_softcap, job.up_softcap)
                        : ((gv / (1.0f + std::exp(-gv))) * uv);
            }
        }
    } else if (job.stage == 2) {
        const uint32_t num_groups = job.inter_size >> 4;
        const uint32_t ng_in = job.hidden_size >> 4;
        const uint32_t row_data_bytes = job.inter_size >> 1;
        constexpr uint32_t kChunk = 64u;

        float ws[kMaxExperts];
        ResolvedExpertScales sc_arr[kMaxExperts];
        for (uint32_t k = 0; k < job.num_experts; ++k) {
            const uint8_t* slot = job.host_slots[k];
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
            ws[k] = meta->down_weight_scale2 * job.weights[k];
            sc_arr[k] = resolve_expert_scales(slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                                              ng_in, job.inter_size, num_groups);
        }
        uint8_t ds_tmp[kMaxGroups];

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.hidden_size);
            for (uint32_t row = r0; row < r1; ++row) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < job.num_experts; ++k) {
                    const uint8_t* slot = job.host_slots[k];
                    const ResolvedExpertScales& sc = sc_arr[k];
                    const uint8_t* d_data = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                    const uint8_t* d_scale = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups,
                                                                   sc.is_sc6, sc.down_base_u8, ds_tmp);
                    const float dv = nvfp4_row_dot_avx2<kVnni>(
                        d_data, d_scale,
                        inter_q8_even_.data() + k * num_groups * 8u,
                        inter_q8_odd_.data() + k * num_groups * 8u,
                        inter_bias12_.data() + k * num_groups,
                        inter_scales_.data() + k * num_groups,
                        num_groups);
                    acc += dv * ws[k];
                }
                job.out_f32[row] = acc;
            }
        }
    } else if (job.stage == 3) {
        const uint32_t num_groups = job.hidden_size >> 4;
        const uint32_t inter_groups = job.inter_size >> 4;
        const uint32_t row_data_bytes = job.hidden_size >> 1;
        const uint8_t* slot = job.single_slot;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
        const ResolvedExpertScales sc = resolve_expert_scales(
            slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
            num_groups, job.inter_size, inter_groups);
        constexpr uint32_t kChunk = 16u;
        uint8_t gs_tmp[kMaxGroups], us_tmp[kMaxGroups];

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.inter_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.inter_size);
            for (uint32_t row = r0; row < r1; ++row) {
                const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* g_scale = resolve_row_u8_scales(sc.gate_base_ptr, row, sc.gu_row_stride, num_groups,
                                                               sc.is_sc6, sc.gate_base_u8, gs_tmp);
                const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* u_scale = resolve_row_u8_scales(sc.up_base_ptr, row, sc.gu_row_stride, num_groups,
                                                               sc.is_sc6, sc.up_base_u8, us_tmp);
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    float gv = 0.0f, uv = 0.0f;
                    nvfp4_gate_up_dot_avx2<kVnni>(g_data, g_scale, u_data, u_scale,
                                           x_q8_even_ + b * num_groups * 8u,
                                           x_q8_odd_ + b * num_groups * 8u,
                                           x_bias12_ + b * num_groups,
                                           x_scales_ + b * num_groups,
                                           num_groups, gv, uv);
                    gv *= meta->gate_weight_scale2;
                    uv *= meta->up_weight_scale2;
                    inter_f32_[b * job.inter_size + row] =
                        (job.gate_softcap > 0.0f || job.up_softcap > 0.0f)
                            ? apply_gated_swiglu_scalar(gv, uv, job.gate_softcap, job.up_softcap)
                            : ((gv / (1.0f + std::exp(-gv))) * uv);
                }
            }
        }
    } else if (job.stage == 4) {
        const uint32_t num_groups = job.inter_size >> 4;
        const uint32_t ng_in = job.hidden_size >> 4;
        const uint32_t row_data_bytes = job.inter_size >> 1;
        const uint8_t* slot = job.single_slot;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
        const ResolvedExpertScales sc = resolve_expert_scales(
            slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
            ng_in, job.inter_size, num_groups);
        const float ds2 = meta->down_weight_scale2;
        constexpr uint32_t kChunk = 64u;
        uint8_t ds_tmp[kMaxGroups];

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.hidden_size);
            for (uint32_t row = r0; row < r1; ++row) {
                const uint8_t* d_data = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* d_scale = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups,
                                                               sc.is_sc6, sc.down_base_u8, ds_tmp);
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    const float dv = nvfp4_row_dot_avx2<kVnni>(
                        d_data, d_scale,
                        inter_q8_even_.data() + b * num_groups * 8u,
                        inter_q8_odd_.data() + b * num_groups * 8u,
                        inter_bias12_.data() + b * num_groups,
                        inter_scales_.data() + b * num_groups,
                        num_groups);
                    job.batch_out_ptrs[b][row] += dv * (ds2 * job.weights[b]);
                }
            }
        }
    } else if (job.stage == 57) {
        // Large-batch hybrid prefill MoE: arbitrary batch & cnt (up to 16K+), dynamic q8_16 buffers,
        // V2 zero-Port-5 interleaved dot + 16-wide F16C / load-verified fast scale decode + pre-unpacked rows for cnt > 4!
        const uint32_t num_groups_in = job.hidden_size >> 4;
        int8_t* xe_base = pf_x_q8_even_.data();
        int8_t* xo_base = pf_x_q8_odd_.data();
        int32_t* xb_base = pf_x_bias12_.data();
        float* xs_base = pf_x_scales_.data();

        if (job.x_batch_f32 != nullptr || job.x_batch_bf16 != nullptr) {
            constexpr uint32_t kXqChunk = 8u;
            while (true) {
                const uint32_t b0 = next_xq_.fetch_add(kXqChunk, std::memory_order_relaxed);
                if (b0 >= job.batch_toks) break;
                const uint32_t b1 = std::min(b0 + kXqChunk, job.batch_toks);
                for (uint32_t b = b0; b < b1; ++b) {
                    if (job.x_batch_f32 != nullptr) {
                        quantize_split_q8_16_interleaved(
                            job.x_batch_f32 + static_cast<size_t>(b) * job.hidden_size, job.hidden_size,
                            xe_base + static_cast<size_t>(b) * num_groups_in * 8u,
                            xo_base + static_cast<size_t>(b) * num_groups_in * 8u,
                            xb_base + static_cast<size_t>(b) * num_groups_in,
                            xs_base + static_cast<size_t>(b) * num_groups_in);
                    } else {
                        quantize_split_bf16_q8_16_interleaved(
                            job.x_batch_bf16 + static_cast<size_t>(b) * job.hidden_size, job.hidden_size,
                            xe_base + static_cast<size_t>(b) * num_groups_in * 8u,
                            xo_base + static_cast<size_t>(b) * num_groups_in * 8u,
                            xb_base + static_cast<size_t>(b) * num_groups_in,
                            xs_base + static_cast<size_t>(b) * num_groups_in);
                    }
                }
                xq_done_.fetch_add(b1 - b0, std::memory_order_acq_rel);
            }
            while (xq_done_.load(std::memory_order_acquire) < job.batch_toks) {
                _mm_pause();
            }
        }

        const uint32_t inter_groups = job.inter_size >> 4;
        const uint32_t total_chunks5 = job.num_experts * inter_groups;
        const uint32_t row_bytes_in = job.hidden_size >> 1;
        constexpr uint32_t kTokTile = 64u;
        const bool can_preunpack_in = (num_groups_in <= kMaxGroups);


        while (true) {
            const uint32_t chunk_id = next_work_.fetch_add(1u, std::memory_order_relaxed);
            if (chunk_id >= total_chunks5) break;

            const uint32_t u = chunk_id / inter_groups;
            const uint32_t g_idx = chunk_id % inter_groups;
            const uint32_t r0 = g_idx * 16u;
            const uint8_t* slot = job.host_slots[u];
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
            const ResolvedExpertScales sc = resolve_expert_scales(
                slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                num_groups_in, job.inter_size, inter_groups);
            const bool fast_gu =
                expert_has_fast_scales(meta, kExpertScaleFastGate | kExpertScaleFastUp, fast_scales_);
            const uint32_t off = job.unique_off[u];
            const uint32_t cnt = job.unique_cnt[u];
            const __m256 v_gsc = _mm256_set1_ps(meta->gate_weight_scale2);
            const __m256 v_usc = _mm256_set1_ps(meta->up_weight_scale2);
            const uint32_t inter_slot = group_slot_interleaved(g_idx, inter_groups);

            if (cnt == 1u) {
                const uint32_t tok = job.pair_tok[off];
                const int8_t* xe = xe_base + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int8_t* xo = xo_base + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int32_t* xb = xb_base + static_cast<size_t>(tok) * num_groups_in;
                const float* xs = xs_base + static_cast<size_t>(tok) * num_groups_in;

                alignas(32) float g16[16], u16[16], sw16[16];
                dispatch_fast_sc6(fast_gu, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                    constexpr bool kFast = FastTag.value;
                    constexpr bool kSc6 = Sc6Tag.value;
                    for (uint32_t dr = 0; dr < 16u; dr += 2u) {
                        const uint32_t r = r0 + dr;
                        const uint8_t* g0 = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* gs0 = sc.gate_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                        const uint8_t* u0 = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* us0 = sc.up_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                        if (dr + 2u < 16u) {
                            _mm_prefetch(reinterpret_cast<const char*>(g0 + 2u * row_bytes_in), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(u0 + 2u * row_bytes_in), _MM_HINT_T0);
                        }
                        float out4[4];
                        nvfp4_row_dot4_v2_avx2<kFast, kSc6, kVnni>(
                            g0, gs0, u0, us0,
                            g0 + row_bytes_in, gs0 + sc.gu_row_stride,
                            u0 + row_bytes_in, us0 + sc.gu_row_stride,
                            xe, xo, xb, xs, num_groups_in, out4,
                            sc.gate_base_u8, sc.up_base_u8, sc.gate_base_u8, sc.up_base_u8);
                        g16[dr] = out4[0];
                        u16[dr] = out4[1];
                        g16[dr + 1u] = out4[2];
                        u16[dr + 1u] = out4[3];
                    }
                });
                if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                    const float gsc = meta->gate_weight_scale2;
                    const float usc = meta->up_weight_scale2;
                    for (uint32_t dr = 0; dr < 16u; ++dr) {
                        sw16[dr] = apply_gated_swiglu_scalar(g16[dr] * gsc, u16[dr] * usc, job.gate_softcap, job.up_softcap);
                    }
                } else {
                    const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16), v_gsc);
                    const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16), v_usc);
                    const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16 + 8u), v_gsc);
                    const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16 + 8u), v_usc);
                    _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                    _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                }
                const size_t p_g = static_cast<size_t>(off) * inter_groups + g_idx;
                quantize_one_group_q8_16(sw16,
                                         pf_inter_q8_even_.data() + p_g * 8u,
                                         pf_inter_q8_odd_.data() + p_g * 8u,
                                         pf_inter_bias12_[p_g - g_idx + inter_slot],
                                         pf_inter_scales_[p_g - g_idx + inter_slot]);
            } else {
                alignas(32) float g16[kTokTile][16];
                alignas(32) float u16[kTokTile][16];
                alignas(32) uint8_t ug_ev[kMaxGroups * 8];
                alignas(32) uint8_t ug_od[kMaxGroups * 8];
                alignas(32) float ug_sc[kMaxGroups];
                alignas(32) uint8_t uu_ev[kMaxGroups * 8];
                alignas(32) uint8_t uu_od[kMaxGroups * 8];
                alignas(32) float uu_sc[kMaxGroups];

                for (uint32_t k0 = 0; k0 < cnt; k0 += kTokTile) {
                    const uint32_t tc = std::min<uint32_t>(kTokTile, cnt - k0);
                    const bool preunpack = can_preunpack_in && (tc > 4u);
                    dispatch_fast_sc6(fast_gu, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        constexpr bool kFast = FastTag.value;
                        constexpr bool kSc6 = Sc6Tag.value;
                        for (uint32_t dr = 0; dr < 16u; ++dr) {
                            const uint32_t r = r0 + dr;
                            const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                            const uint8_t* g_scale = sc.gate_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                            const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                            const uint8_t* u_scale = sc.up_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                            if (dr + 1u < 16u) {
                                _mm_prefetch(reinterpret_cast<const char*>(g_data + row_bytes_in), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(u_data + row_bytes_in), _MM_HINT_T0);
                            }
                            float gv[kTokTile], uv[kTokTile];
                            if (preunpack) {
                                unpack_nvfp4_row2_v2_avx2<kFast, kSc6>(
                                    g_data, g_scale, u_data, u_scale, num_groups_in,
                                    ug_ev, ug_od, ug_sc, uu_ev, uu_od, uu_sc,
                                    sc.gate_base_u8, sc.up_base_u8);
                                nvfp4_preunpacked_dot2_multi_v2_avx2<kSc6, kVnni>(
                                    ug_ev, ug_od, ug_sc, uu_ev, uu_od, uu_sc,
                                    g_data, g_scale, u_data, u_scale,
                                    xe_base, xo_base, xb_base, xs_base,
                                    job.pair_tok + off + k0, tc, num_groups_in, gv, uv,
                                    sc.gate_base_u8, sc.up_base_u8);
                            } else {
                                nvfp4_row_dot2_multi_v2_avx2<kFast, kSc6, kVnni>(
                                    g_data, g_scale, u_data, u_scale,
                                    xe_base, xo_base, xb_base, xs_base,
                                    job.pair_tok + off + k0, tc, num_groups_in,
                                    gv, uv,
                                    sc.gate_base_u8, sc.up_base_u8);
                            }
                            for (uint32_t k = 0; k < tc; ++k) {
                                g16[k][dr] = gv[k];
                                u16[k][dr] = uv[k];
                            }
                        }
                    });
                    alignas(32) float sw16[16];
                    for (uint32_t k = 0; k < tc; ++k) {
                        if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                            const float gsc = meta->gate_weight_scale2;
                            const float usc = meta->up_weight_scale2;
                            for (uint32_t dr = 0; dr < 16u; ++dr) {
                                sw16[dr] = apply_gated_swiglu_scalar(g16[k][dr] * gsc, u16[k][dr] * usc,
                                                                     job.gate_softcap, job.up_softcap);
                            }
                        } else {
                            const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16[k]), v_gsc);
                            const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16[k]), v_usc);
                            const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16[k] + 8u), v_gsc);
                            const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16[k] + 8u), v_usc);
                            _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                            _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                        }
                        const size_t p_g = static_cast<size_t>(off + k0 + k) * inter_groups + g_idx;
                        quantize_one_group_q8_16(sw16,
                                                 pf_inter_q8_even_.data() + p_g * 8u,
                                                 pf_inter_q8_odd_.data() + p_g * 8u,
                                                 pf_inter_bias12_[p_g - g_idx + inter_slot],
                                                 pf_inter_scales_[p_g - g_idx + inter_slot]);
                    }
                }
            }
            phase5_done_.fetch_add(1u, std::memory_order_acq_rel);
        }

        while (phase5_done_.load(std::memory_order_acquire) < total_chunks5) {
            _mm_pause();
        }

        // Phase B: Cache-line-aligned (16 floats = 64B) deterministic Down + Weighted Accumulate!
        // When writing FP16 outputs, accumulates into a compact L2-resident [batch, 16] slice buffer (<= 538 KB at 8K!)
        // to eliminate scattered DRAM write misses, then streams out compact 32B F16C stores!
        const uint32_t num_groups_down = inter_groups;
        const uint32_t row_bytes_down = job.inter_size >> 1;
        const bool can_preunpack_down = (num_groups_down <= kMaxGroups);
        constexpr uint32_t kChunk6 = 16u;
        const bool use_slice_acc = (job.out_f16 != nullptr);
        std::vector<float> slice_acc;
        if (use_slice_acc) {
            slice_acc.resize(static_cast<size_t>(job.batch_toks) * kChunk6);
        }

        alignas(32) uint8_t ud0_ev[kMaxGroups * 8];
        alignas(32) uint8_t ud0_od[kMaxGroups * 8];
        alignas(32) float ud0_sc[kMaxGroups];
        alignas(32) uint8_t ud1_ev[kMaxGroups * 8];
        alignas(32) uint8_t ud1_od[kMaxGroups * 8];
        alignas(32) float ud1_sc[kMaxGroups];

        while (true) {
            const uint32_t r0 = next_work6_.fetch_add(kChunk6, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk6, job.hidden_size);
            float* out_base = use_slice_acc ? slice_acc.data() : job.out_f32;
            const size_t out_stride = use_slice_acc ? static_cast<size_t>(kChunk6) : static_cast<size_t>(job.hidden_size);
            const uint32_t out_row_off = use_slice_acc ? r0 : 0u;
            if (use_slice_acc) {
                std::memset(slice_acc.data(), 0, static_cast<size_t>(job.batch_toks) * kChunk6 * sizeof(float));
            } else {
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    std::memset(job.out_f32 + static_cast<size_t>(b) * job.hidden_size + r0, 0,
                                (r1 - r0) * sizeof(float));
                }
            }
            for (uint32_t u = 0; u < job.num_experts; ++u) {
                const uint8_t* slot = job.host_slots[u];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const ResolvedExpertScales sc = resolve_expert_scales(
                    slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                    num_groups_in, job.inter_size, num_groups_down);
                const bool fast_d =
                    expert_has_fast_scales(meta, kExpertScaleFastDown, fast_scales_);
                const float ds2 = meta->down_weight_scale2;
                const uint32_t off = job.unique_off[u];
                const uint32_t cnt = job.unique_cnt[u];

                if (cnt == 1u) {
                    const uint32_t tok = job.pair_tok[off];
                    const float w = ds2 * job.pair_w[off];
                    float* dst = out_base + static_cast<size_t>(tok) * out_stride;
                    const int8_t* ie = pf_inter_q8_even_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int8_t* io = pf_inter_q8_odd_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int32_t* ib = pf_inter_bias12_.data() + static_cast<size_t>(off) * num_groups_down;
                    const float* is = pf_inter_scales_.data() + static_cast<size_t>(off) * num_groups_down;

                    if (num_groups_down == 32u) {
                        dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                            down_range_cnt1_ng32_v2<FastTag.value, Sc6Tag.value, kVnni>(
                                slot + job.down_data_off, sc.down_base_ptr,
                                ie, io, ib, is, dst, r0, r1, w, out_row_off, sc.down_base_u8, down_pf16_);
                        });
                    } else {
                        dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                            constexpr bool kFast = FastTag.value;
                            constexpr bool kSc6 = Sc6Tag.value;
                            uint32_t row = r0;
                            if (down_pf16_) {
                                prefetch_down_prologue(slot + job.down_data_off, sc.down_base_ptr, r0, r1,
                                                       row_bytes_down, sc.dn_row_stride);
                            }
                            for (; row + 3u < r1; row += 4u) {
                                const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                                const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                                if (down_pf16_) {
                                    prefetch_down_staged(slot + job.down_data_off, sc.down_base_ptr, row, 4u, r1,
                                                         row_bytes_down, sc.dn_row_stride);
                                } else if (row + 4u < r1) {
                                    _mm_prefetch(reinterpret_cast<const char*>(d0 + 4u * row_bytes_down), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(d0 + 5u * row_bytes_down), _MM_HINT_T0);
                                }
                                float out4[4];
                                nvfp4_row_dot4_v2_avx2<kFast, kSc6, kVnni>(
                                    d0, s0,
                                    d0 + row_bytes_down, s0 + sc.dn_row_stride,
                                    d0 + 2u * row_bytes_down, s0 + 2u * sc.dn_row_stride,
                                    d0 + 3u * row_bytes_down, s0 + 3u * sc.dn_row_stride,
                                    ie, io, ib, is, num_groups_down, out4,
                                    sc.down_base_u8, sc.down_base_u8, sc.down_base_u8, sc.down_base_u8);
                                const uint32_t dr = row - out_row_off;
                                dst[dr + 0u] += out4[0] * w;
                                dst[dr + 1u] += out4[1] * w;
                                dst[dr + 2u] += out4[2] * w;
                                dst[dr + 3u] += out4[3] * w;
                            }
                            for (; row < r1; ++row) {
                                const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                                const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                                const float dv = nvfp4_row_dot_v2_avx2<kFast, kSc6, kVnni>(
                                    d0, s0, ie, io, ib, is, num_groups_down, sc.down_base_u8);
                                dst[row - out_row_off] += dv * w;
                            }
                        });
                    }
                } else if (cnt == 2u && num_groups_down == 32u) {
                    const uint32_t tok0 = job.pair_tok[off];
                    const uint32_t tok1 = job.pair_tok[off + 1u];
                    const float w0 = ds2 * job.pair_w[off];
                    const float w1 = ds2 * job.pair_w[off + 1u];
                    dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        down_range_cnt2_ng32_v2<FastTag.value, Sc6Tag.value, kVnni>(
                            slot + job.down_data_off, sc.down_base_ptr,
                            pf_inter_q8_even_.data() + static_cast<size_t>(off) * 32u * 8u,
                            pf_inter_q8_odd_.data() + static_cast<size_t>(off) * 32u * 8u,
                            pf_inter_bias12_.data() + static_cast<size_t>(off) * 32u,
                            pf_inter_scales_.data() + static_cast<size_t>(off) * 32u,
                            pf_inter_q8_even_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            pf_inter_q8_odd_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            pf_inter_bias12_.data() + static_cast<size_t>(off + 1u) * 32u,
                            pf_inter_scales_.data() + static_cast<size_t>(off + 1u) * 32u,
                            out_base + static_cast<size_t>(tok0) * out_stride,
                            out_base + static_cast<size_t>(tok1) * out_stride,
                            r0, r1, w0, w1, out_row_off, sc.down_base_u8, down_pf16_);
                    });
                } else if (cnt == 3u && num_groups_down == 32u) {
                    const uint32_t tok0 = job.pair_tok[off];
                    const uint32_t tok1 = job.pair_tok[off + 1u];
                    const uint32_t tok2 = job.pair_tok[off + 2u];
                    const float w0 = ds2 * job.pair_w[off];
                    const float w1 = ds2 * job.pair_w[off + 1u];
                    const float w2 = ds2 * job.pair_w[off + 2u];
                    dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        down_range_cnt3_ng32_v2<FastTag.value, Sc6Tag.value, kVnni>(
                            slot + job.down_data_off, sc.down_base_ptr,
                            pf_inter_q8_even_.data() + static_cast<size_t>(off) * 32u * 8u,
                            pf_inter_q8_odd_.data() + static_cast<size_t>(off) * 32u * 8u,
                            pf_inter_bias12_.data() + static_cast<size_t>(off) * 32u,
                            pf_inter_scales_.data() + static_cast<size_t>(off) * 32u,
                            pf_inter_q8_even_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            pf_inter_q8_odd_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            pf_inter_bias12_.data() + static_cast<size_t>(off + 1u) * 32u,
                            pf_inter_scales_.data() + static_cast<size_t>(off + 1u) * 32u,
                            pf_inter_q8_even_.data() + static_cast<size_t>(off + 2u) * 32u * 8u,
                            pf_inter_q8_odd_.data() + static_cast<size_t>(off + 2u) * 32u * 8u,
                            pf_inter_bias12_.data() + static_cast<size_t>(off + 2u) * 32u,
                            pf_inter_scales_.data() + static_cast<size_t>(off + 2u) * 32u,
                            out_base + static_cast<size_t>(tok0) * out_stride,
                            out_base + static_cast<size_t>(tok1) * out_stride,
                            out_base + static_cast<size_t>(tok2) * out_stride,
                            r0, r1, w0, w1, w2, out_row_off, sc.down_base_u8, down_pf16_);
                    });
                } else {
                    const bool preunpack = can_preunpack_down && (cnt > 4u);
                    dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        constexpr bool kFast = FastTag.value;
                        constexpr bool kSc6 = Sc6Tag.value;
                        uint32_t row = r0;
                        if (down_pf16_) {
                            prefetch_down_prologue(slot + job.down_data_off, sc.down_base_ptr, r0, r1,
                                                   row_bytes_down, sc.dn_row_stride);
                        }
                        for (; row + 1u < r1; row += 2u) {
                            const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                            const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                            const uint8_t* d1 = d0 + row_bytes_down;
                            const uint8_t* s1 = s0 + sc.dn_row_stride;
                            if (down_pf16_) {
                                prefetch_down_staged(slot + job.down_data_off, sc.down_base_ptr, row, 2u, r1,
                                                     row_bytes_down, sc.dn_row_stride);
                            } else if (row + 2u < r1) {
                                _mm_prefetch(reinterpret_cast<const char*>(d0 + 2u * row_bytes_down), _MM_HINT_T0);
                            }
                            if (preunpack) {
                                unpack_nvfp4_row2_v2_avx2<kFast, kSc6>(
                                    d0, s0, d1, s1, num_groups_down,
                                    ud0_ev, ud0_od, ud0_sc, ud1_ev, ud1_od, ud1_sc,
                                    sc.down_base_u8, sc.down_base_u8);
                            }
                            const uint32_t dr = row - out_row_off;
                            for (uint32_t k0 = 0; k0 < cnt; k0 += kTokTile) {
                                const uint32_t tc = std::min<uint32_t>(kTokTile, cnt - k0);
                                uint32_t pair_indices[kTokTile];
                                for (uint32_t k = 0; k < tc; ++k) pair_indices[k] = off + k0 + k;
                                float v0[kTokTile], v1[kTokTile];
                                if (preunpack) {
                                    nvfp4_preunpacked_dot2_multi_v2_avx2<kSc6, kVnni>(
                                        ud0_ev, ud0_od, ud0_sc, ud1_ev, ud1_od, ud1_sc,
                                        d0, s0, d1, s1,
                                        pf_inter_q8_even_.data(), pf_inter_q8_odd_.data(),
                                        pf_inter_bias12_.data(), pf_inter_scales_.data(),
                                        pair_indices, tc, num_groups_down, v0, v1,
                                        sc.down_base_u8, sc.down_base_u8);
                                } else {
                                    nvfp4_row_dot2_multi_v2_avx2<kFast, kSc6, kVnni>(
                                        d0, s0, d1, s1,
                                        pf_inter_q8_even_.data(), pf_inter_q8_odd_.data(),
                                        pf_inter_bias12_.data(), pf_inter_scales_.data(),
                                        pair_indices, tc, num_groups_down, v0, v1,
                                        sc.down_base_u8, sc.down_base_u8);
                                }
                                for (uint32_t k = 0; k < tc; ++k) {
                                    const uint32_t p = off + k0 + k;
                                    const uint32_t tok = job.pair_tok[p];
                                    const float w = ds2 * job.pair_w[p];
                                    float* dst = out_base + static_cast<size_t>(tok) * out_stride;
                                    dst[dr] += v0[k] * w;
                                    dst[dr + 1u] += v1[k] * w;
                                }
                            }
                        }
                        for (; row < r1; ++row) {
                            const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                            const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                            const uint32_t dr = row - out_row_off;
                            for (uint32_t k = 0; k < cnt; ++k) {
                                const uint32_t p = off + k;
                                const uint32_t tok = job.pair_tok[p];
                                const int8_t* ie_p = pf_inter_q8_even_.data() + static_cast<size_t>(p) * num_groups_down * 8u;
                                const int8_t* io_p = pf_inter_q8_odd_.data() + static_cast<size_t>(p) * num_groups_down * 8u;
                                const int32_t* ib_p = pf_inter_bias12_.data() + static_cast<size_t>(p) * num_groups_down;
                                const float* is_p = pf_inter_scales_.data() + static_cast<size_t>(p) * num_groups_down;
                                const float dv = nvfp4_row_dot_v2_avx2<kFast, kSc6, kVnni>(
                                    d0, s0, ie_p, io_p, ib_p, is_p, num_groups_down, sc.down_base_u8);
                                out_base[static_cast<size_t>(tok) * out_stride + dr] +=
                                    dv * (ds2 * job.pair_w[p]);
                            }
                        }
                    });
                }
            }
            if (use_slice_acc) {
                const uint32_t rw = r1 - r0;
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    store_f32_to_f16_slice(slice_acc.data() + static_cast<size_t>(b) * kChunk6,
                                           job.out_f16 + static_cast<size_t>(b) * job.hidden_size + r0, rw);
                }
            }
        }
    } else if (job.stage == 58) {
        // Phase 12C V2 + Wave 1 Decode Grouped Misses:
        //  1) Active-token-only P-first x_quant (zero unused tokens, zero atomic contention)
        //  2) Unified zero-Port-5 interleaved VNNI/AVX2 dot + 16-wide F16C / load-verified 3-instr fast scales
        //  3) P-weighted static + dynamic steal tail (100% guided fine steal for num_unique <= 2)
        //  4) Per-expert pipelined Stage 5 -> Stage 6 with Basalt prefetch_until_ready
        //  5) Specialized unrolled Stage 6 down_proj for ng==32 cnt in {1,2,3} + 1-pass K=5..8!
        const uint32_t num_groups_in = job.hidden_size >> 4;
        const uint32_t active_t = job.active_threads;
        const bool has_prequant_x = (job.x_q8_even != nullptr && job.x_q8_odd != nullptr &&
                                     job.x_bias12 != nullptr && job.x_scales != nullptr);
        const int8_t* x_even_ptr = has_prequant_x ? job.x_q8_even : x_q8_even_;
        const int8_t* x_odd_ptr = has_prequant_x ? job.x_q8_odd : x_q8_odd_;
        const int32_t* x_bias_ptr = has_prequant_x ? job.x_bias12 : x_bias12_;
        const float* x_scales_ptr = has_prequant_x ? job.x_scales : x_scales_;
        if (!has_prequant_x && job.x_batch_f32 != nullptr && n_active_toks_ > 0u) {
            for (uint32_t idx = tid; idx < n_active_toks_; idx += active_t) {
                const uint32_t b = active_toks_[idx];
                quantize_split_q8_16_interleaved(job.x_batch_f32 + static_cast<size_t>(b) * job.hidden_size,
                                                 job.hidden_size,
                                                 x_q8_even_ + static_cast<size_t>(b) * num_groups_in * 8u,
                                                 x_q8_odd_ + static_cast<size_t>(b) * num_groups_in * 8u,
                                                 x_bias12_ + static_cast<size_t>(b) * num_groups_in,
                                                 x_scales_ + static_cast<size_t>(b) * num_groups_in);
                xq_done_.fetch_add(1u, std::memory_order_release);
            }
            while (xq_done_.load(std::memory_order_acquire) < n_active_toks_) {
                _mm_pause();
            }
        }

        const uint32_t inter_groups = job.inter_size >> 4;
        const uint32_t total_chunks5 = job.num_experts * inter_groups;
        const uint32_t row_bytes_in = job.hidden_size >> 1;
        const bool is_ecore = (num_pcores_ > 0u && tid >= num_pcores_);

        auto exec_s5_chunk = [&](uint32_t chunk_id) -> uint32_t {
            const uint32_t u = chunk_id / inter_groups;
            const uint32_t g_idx = chunk_id % inter_groups;
            const uint32_t r0 = g_idx * 16u;
            const uint8_t* slot = job.host_slots[u];
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
            const ResolvedExpertScales sc = resolve_expert_scales(
                slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                num_groups_in, job.inter_size, inter_groups);
            const bool fast_gu =
                expert_has_fast_scales(meta, kExpertScaleFastGate | kExpertScaleFastUp, fast_scales_);
            const uint32_t off = job.unique_off[u];
            const uint32_t cnt = job.unique_cnt[u];
            const __m256 v_gsc = _mm256_set1_ps(meta->gate_weight_scale2);
            const __m256 v_usc = _mm256_set1_ps(meta->up_weight_scale2);

            if (cnt == 1u) {
                const uint32_t tok = job.pair_tok[off];
                const int8_t* xe = x_even_ptr + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int8_t* xo = x_odd_ptr + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int32_t* xb = x_bias_ptr + static_cast<size_t>(tok) * num_groups_in;
                const float* xs = x_scales_ptr + static_cast<size_t>(tok) * num_groups_in;

                alignas(32) float g16[16], u16[16], sw16[16];
                dispatch_fast_sc6(fast_gu, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                    constexpr bool kFast = FastTag.value;
                    constexpr bool kSc6 = Sc6Tag.value;
                    for (uint32_t dr = 0; dr < 16u; dr += 2u) {
                        const uint32_t r = r0 + dr;
                        const uint8_t* g0 = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* gs0 = sc.gate_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                        const uint8_t* u0 = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* us0 = sc.up_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                        if (dr + 2u < 16u) {
                            _mm_prefetch(reinterpret_cast<const char*>(g0 + 2u * row_bytes_in), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(u0 + 2u * row_bytes_in), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(gs0 + 2u * sc.gu_row_stride), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(us0 + 2u * sc.gu_row_stride), _MM_HINT_T0);
                        }
                        float out4[4];
                        nvfp4_row_dot4_v2_avx2<kFast, kSc6, kVnni>(
                            g0, gs0, u0, us0,
                            g0 + row_bytes_in, gs0 + sc.gu_row_stride,
                            u0 + row_bytes_in, us0 + sc.gu_row_stride,
                            xe, xo, xb, xs, num_groups_in, out4,
                            sc.gate_base_u8, sc.up_base_u8, sc.gate_base_u8, sc.up_base_u8);
                        g16[dr] = out4[0];
                        u16[dr] = out4[1];
                        g16[dr + 1u] = out4[2];
                        u16[dr + 1u] = out4[3];
                    }
                });
                if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                    const float gsc = meta->gate_weight_scale2;
                    const float usc = meta->up_weight_scale2;
                    for (uint32_t dr = 0; dr < 16u; ++dr) {
                        sw16[dr] = apply_gated_swiglu_scalar(g16[dr] * gsc, u16[dr] * usc,
                                                             job.gate_softcap, job.up_softcap);
                    }
                } else {
                    const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16), v_gsc);
                    const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16), v_usc);
                    const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16 + 8u), v_gsc);
                    const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16 + 8u), v_usc);
                    _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                    _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                }
                const size_t p_g = static_cast<size_t>(off) * inter_groups + g_idx;
                const size_t p_s = static_cast<size_t>(off) * inter_groups + group_slot_interleaved(g_idx, inter_groups);
                quantize_one_group_q8_16(sw16,
                                         inter_q8_even_.data() + p_g * 8u,
                                         inter_q8_odd_.data() + p_g * 8u,
                                         inter_bias12_[p_s],
                                         inter_scales_[p_s]);
            } else {
                alignas(32) float g16[kMaxBatchTok][16];
                alignas(32) float u16[kMaxBatchTok][16];
                dispatch_fast_sc6(fast_gu, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                    constexpr bool kFast = FastTag.value;
                    constexpr bool kSc6 = Sc6Tag.value;
                    for (uint32_t dr = 0; dr < 16u; ++dr) {
                        const uint32_t r = r0 + dr;
                        const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* g_scale = sc.gate_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                        const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* u_scale = sc.up_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                        if (dr + 1u < 16u) {
                            _mm_prefetch(reinterpret_cast<const char*>(g_data + row_bytes_in), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(u_data + row_bytes_in), _MM_HINT_T0);
                        }
                        float gv[kMaxBatchTok], uv[kMaxBatchTok];
                        nvfp4_row_dot2_multi_v2_avx2<kFast, kSc6, kVnni>(
                            g_data, g_scale, u_data, u_scale,
                            x_even_ptr, x_odd_ptr, x_bias_ptr, x_scales_ptr,
                            job.pair_tok + off, cnt, num_groups_in,
                            gv, uv,
                            sc.gate_base_u8, sc.up_base_u8);
                        for (uint32_t k = 0; k < cnt; ++k) {
                            g16[k][dr] = gv[k];
                            u16[k][dr] = uv[k];
                        }
                    }
                });
                alignas(32) float sw16[16];
                for (uint32_t k = 0; k < cnt; ++k) {
                    if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                        const float gsc = meta->gate_weight_scale2;
                        const float usc = meta->up_weight_scale2;
                        for (uint32_t dr = 0; dr < 16u; ++dr) {
                            sw16[dr] = apply_gated_swiglu_scalar(g16[k][dr] * gsc, u16[k][dr] * usc,
                                                                 job.gate_softcap, job.up_softcap);
                        }
                    } else {
                        const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16[k]), v_gsc);
                        const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16[k]), v_usc);
                        const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16[k] + 8u), v_gsc);
                        const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16[k] + 8u), v_usc);
                        _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                        _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                    }
                    const size_t p_g = static_cast<size_t>(off + k) * inter_groups + g_idx;
                    const size_t p_s = static_cast<size_t>(off + k) * inter_groups + group_slot_interleaved(g_idx, inter_groups);
                    quantize_one_group_q8_16(sw16,
                                             inter_q8_even_.data() + p_g * 8u,
                                             inter_q8_odd_.data() + p_g * 8u,
                                             inter_bias12_[p_s],
                                             inter_scales_[p_s]);
                }
            }
            return u;
        };

        // Stage 5 static contiguous range (batch per-expert atomic increments to minimize cache-line bounces!)
        uint32_t pending_u = UINT32_MAX;
        uint32_t pending_cnt = 0u;
        const uint32_t s5_b = s5_start_[tid];
        const uint32_t s5_e = s5_end_[tid];
        for (uint32_t cid = s5_b; cid < s5_e; ++cid) {
            const uint32_t u = exec_s5_chunk(cid);
            if (use_pipelined_s56_) {
                if (u == pending_u) {
                    ++pending_cnt;
                } else {
                    if (pending_cnt > 0u) {
                        exp_s5_done_[pending_u].val.fetch_add(pending_cnt, std::memory_order_release);
                    }
                    pending_u = u;
                    pending_cnt = 1u;
                }
            }
        }
        if (use_pipelined_s56_ && pending_cnt > 0u) {
            exp_s5_done_[pending_u].val.fetch_add(pending_cnt, std::memory_order_release);
        }

        // Stage 5 dynamic steal tail (E-cores yield final <=4 chunks to P-cores to eliminate straggler tail!)
        const uint32_t ecore_tail_guard = (job.num_experts <= 2u && num_pcores_ > 0u)
                                              ? std::min<uint32_t>(num_pcores_, 4u)
                                              : 4u;
        while (true) {
            if (is_ecore && total_chunks5 > 8u &&
                next_work_.load(std::memory_order_relaxed) + ecore_tail_guard >= total_chunks5) {
                break;
            }
            const uint32_t cid = next_work_.fetch_add(1u, std::memory_order_relaxed);
            if (cid >= total_chunks5) break;
            const uint32_t u = exec_s5_chunk(cid);
            if (use_pipelined_s56_) {
                exp_s5_done_[u].val.fetch_add(1u, std::memory_order_release);
            }
        }

        if (!use_pipelined_s56_) {
            phase5_done_.fetch_add(1u, std::memory_order_acq_rel);
            while (phase5_done_.load(std::memory_order_acquire) < active_t) {
                _mm_pause();
            }
        }

        // Stage 6: Deterministic u = 0..num_experts-1 Down + Weighted Accumulate!
        const uint32_t num_groups_down = inter_groups;
        const uint32_t row_bytes_down = job.inter_size >> 1;

        auto exec_s6_range = [&](uint32_t r0, uint32_t r1) {
            for (uint32_t b = 0; b < job.batch_toks; ++b) {
                std::memset(job.out_f32 + static_cast<size_t>(b) * job.hidden_size + r0, 0,
                            (r1 - r0) * sizeof(float));
            }
            for (uint32_t u = 0; u < job.num_experts; ++u) {
                const uint8_t* slot = job.host_slots[u];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const ResolvedExpertScales sc = resolve_expert_scales(
                    slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                    num_groups_in, job.inter_size, num_groups_down);
                if (use_pipelined_s56_) {
                    // Basalt prefetch_until_ready: warm upcoming down_proj rows into L1/L2 while waiting
                    // for Stage 5 completion instead of idle spinning!
                    // With EXTENSA_CPU_DOWN_PF16: rows [r0, r0+8) go to L1 and [r0+8, r0+16) to L2, one row per
                    // spin iteration, clamped to r1.
                    uint32_t pf_row = r0;
                    const uint32_t pf_end = std::min(r0 + (down_pf16_ ? 16u : 8u), r1);
                    while (exp_s5_done_[u].val.load(std::memory_order_acquire) < inter_groups) {
                        if (down_pf16_ && pf_row < pf_end) {
                            if (pf_row < r0 + 8u) {
                                prefetch_down_rows<false>(slot + job.down_data_off, sc.down_base_ptr, pf_row,
                                                          pf_row + 1u, r1, row_bytes_down, sc.dn_row_stride);
                            } else {
                                prefetch_down_rows<true>(slot + job.down_data_off, sc.down_base_ptr, pf_row,
                                                         pf_row + 1u, r1, row_bytes_down, sc.dn_row_stride);
                            }
                            ++pf_row;
                        } else if (pf_row < pf_end) {
                            const uint8_t* dpf = slot + job.down_data_off + static_cast<size_t>(pf_row) * row_bytes_down;
                            const uint8_t* spf = sc.down_base_ptr + static_cast<size_t>(pf_row) * sc.dn_row_stride;
                            _mm_prefetch(reinterpret_cast<const char*>(dpf), _MM_HINT_T0);
                            if (row_bytes_down >= 128u) {
                                _mm_prefetch(reinterpret_cast<const char*>(dpf + 128u), _MM_HINT_T0);
                            }
                            _mm_prefetch(reinterpret_cast<const char*>(spf), _MM_HINT_T0);
                            ++pf_row;
                        } else {
                            _mm_pause();
                        }
                    }
                }
                const bool fast_d = expert_has_fast_scales(meta, kExpertScaleFastDown, fast_scales_);
                const float ds2 = meta->down_weight_scale2;
                const uint32_t off = job.unique_off[u];
                const uint32_t cnt = job.unique_cnt[u];

                if (cnt == 1u) {
                    const uint32_t tok = job.pair_tok[off];
                    const float w = ds2 * job.pair_w[off];
                    float* dst = job.out_f32 + static_cast<size_t>(tok) * job.hidden_size;
                    const int8_t* ie = inter_q8_even_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int8_t* io = inter_q8_odd_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int32_t* ib = inter_bias12_.data() + static_cast<size_t>(off) * num_groups_down;
                    const float* is = inter_scales_.data() + static_cast<size_t>(off) * num_groups_down;

                    if (num_groups_down == 32u) {
                        dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                            down_range_cnt1_ng32_v2<FastTag.value, Sc6Tag.value, kVnni>(
                                slot + job.down_data_off, sc.down_base_ptr,
                                ie, io, ib, is, dst, r0, r1, w, 0u, sc.down_base_u8, down_pf16_);
                        });
                    } else {
                        dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                            constexpr bool kFast = FastTag.value;
                            constexpr bool kSc6 = Sc6Tag.value;
                            uint32_t row = r0;
                            if (down_pf16_) {
                                prefetch_down_prologue(slot + job.down_data_off, sc.down_base_ptr, r0, r1,
                                                       row_bytes_down, sc.dn_row_stride);
                            }
                            for (; row + 3u < r1; row += 4u) {
                                const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                                const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                                if (down_pf16_) {
                                    prefetch_down_staged(slot + job.down_data_off, sc.down_base_ptr, row, 4u, r1,
                                                         row_bytes_down, sc.dn_row_stride);
                                } else if (row + 4u < r1) {
                                    _mm_prefetch(reinterpret_cast<const char*>(d0 + 4u * row_bytes_down), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(d0 + 5u * row_bytes_down), _MM_HINT_T0);
                                }
                                float out4[4];
                                nvfp4_row_dot4_v2_avx2<kFast, kSc6, kVnni>(
                                    d0, s0,
                                    d0 + row_bytes_down, s0 + sc.dn_row_stride,
                                    d0 + 2u * row_bytes_down, s0 + 2u * sc.dn_row_stride,
                                    d0 + 3u * row_bytes_down, s0 + 3u * sc.dn_row_stride,
                                    ie, io, ib, is, num_groups_down, out4,
                                    sc.down_base_u8, sc.down_base_u8, sc.down_base_u8, sc.down_base_u8);
                                dst[row + 0u] += out4[0] * w;
                                dst[row + 1u] += out4[1] * w;
                                dst[row + 2u] += out4[2] * w;
                                dst[row + 3u] += out4[3] * w;
                            }
                            for (; row < r1; ++row) {
                                const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                                const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                                const float dv = nvfp4_row_dot_v2_avx2<kFast, kSc6, kVnni>(
                                    d0, s0, ie, io, ib, is, num_groups_down, sc.down_base_u8);
                                dst[row] += dv * w;
                            }
                        });
                    }
                } else if (cnt == 2u && num_groups_down == 32u) {
                    const uint32_t tok0 = job.pair_tok[off];
                    const uint32_t tok1 = job.pair_tok[off + 1u];
                    const float w0 = ds2 * job.pair_w[off];
                    const float w1 = ds2 * job.pair_w[off + 1u];
                    dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        down_range_cnt2_ng32_v2<FastTag.value, Sc6Tag.value, kVnni>(
                            slot + job.down_data_off, sc.down_base_ptr,
                            inter_q8_even_.data() + static_cast<size_t>(off) * 32u * 8u,
                            inter_q8_odd_.data() + static_cast<size_t>(off) * 32u * 8u,
                            inter_bias12_.data() + static_cast<size_t>(off) * 32u,
                            inter_scales_.data() + static_cast<size_t>(off) * 32u,
                            inter_q8_even_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            inter_q8_odd_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            inter_bias12_.data() + static_cast<size_t>(off + 1u) * 32u,
                            inter_scales_.data() + static_cast<size_t>(off + 1u) * 32u,
                            job.out_f32 + static_cast<size_t>(tok0) * job.hidden_size,
                            job.out_f32 + static_cast<size_t>(tok1) * job.hidden_size,
                            r0, r1, w0, w1, 0u, sc.down_base_u8, down_pf16_);
                    });
                } else if (cnt == 3u && num_groups_down == 32u) {
                    const uint32_t tok0 = job.pair_tok[off];
                    const uint32_t tok1 = job.pair_tok[off + 1u];
                    const uint32_t tok2 = job.pair_tok[off + 2u];
                    const float w0 = ds2 * job.pair_w[off];
                    const float w1 = ds2 * job.pair_w[off + 1u];
                    const float w2 = ds2 * job.pair_w[off + 2u];
                    dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        down_range_cnt3_ng32_v2<FastTag.value, Sc6Tag.value, kVnni>(
                            slot + job.down_data_off, sc.down_base_ptr,
                            inter_q8_even_.data() + static_cast<size_t>(off) * 32u * 8u,
                            inter_q8_odd_.data() + static_cast<size_t>(off) * 32u * 8u,
                            inter_bias12_.data() + static_cast<size_t>(off) * 32u,
                            inter_scales_.data() + static_cast<size_t>(off) * 32u,
                            inter_q8_even_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            inter_q8_odd_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            inter_bias12_.data() + static_cast<size_t>(off + 1u) * 32u,
                            inter_scales_.data() + static_cast<size_t>(off + 1u) * 32u,
                            inter_q8_even_.data() + static_cast<size_t>(off + 2u) * 32u * 8u,
                            inter_q8_odd_.data() + static_cast<size_t>(off + 2u) * 32u * 8u,
                            inter_bias12_.data() + static_cast<size_t>(off + 2u) * 32u,
                            inter_scales_.data() + static_cast<size_t>(off + 2u) * 32u,
                            job.out_f32 + static_cast<size_t>(tok0) * job.hidden_size,
                            job.out_f32 + static_cast<size_t>(tok1) * job.hidden_size,
                            job.out_f32 + static_cast<size_t>(tok2) * job.hidden_size,
                            r0, r1, w0, w1, w2, 0u, sc.down_base_u8, down_pf16_);
                    });
                } else {
                    uint32_t pair_indices[kMaxBatchTok];
                    for (uint32_t k = 0; k < cnt; ++k) pair_indices[k] = off + k;
                    dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        constexpr bool kFast = FastTag.value;
                        constexpr bool kSc6 = Sc6Tag.value;
                        uint32_t row = r0;
                        if (down_pf16_) {
                            prefetch_down_prologue(slot + job.down_data_off, sc.down_base_ptr, r0, r1,
                                                   row_bytes_down, sc.dn_row_stride);
                        }
                        for (; row + 1u < r1; row += 2u) {
                            const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                            const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                            if (down_pf16_) {
                                prefetch_down_staged(slot + job.down_data_off, sc.down_base_ptr, row, 2u, r1,
                                                     row_bytes_down, sc.dn_row_stride);
                            } else if (row + 6u < r1) {
                                const uint8_t* pf = d0 + 6u * row_bytes_down;
                                _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(pf + 128u), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(pf + row_bytes_down), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(pf + row_bytes_down + 128u), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(s0 + 6u * sc.dn_row_stride), _MM_HINT_T0);
                            }
                            float v0[kMaxBatchTok], v1[kMaxBatchTok];
                            nvfp4_row_dot2_multi_v2_avx2<kFast, kSc6, kVnni>(
                                d0, s0, d0 + row_bytes_down, s0 + sc.dn_row_stride,
                                inter_q8_even_.data(), inter_q8_odd_.data(),
                                inter_bias12_.data(), inter_scales_.data(),
                                pair_indices, cnt, num_groups_down, v0, v1,
                                sc.down_base_u8, sc.down_base_u8);
                            for (uint32_t k = 0; k < cnt; ++k) {
                                const uint32_t tok = job.pair_tok[off + k];
                                const float w = ds2 * job.pair_w[off + k];
                                float* dst = job.out_f32 + static_cast<size_t>(tok) * job.hidden_size;
                                dst[row] += v0[k] * w;
                                dst[row + 1u] += v1[k] * w;
                            }
                        }
                        for (; row < r1; ++row) {
                            const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                            const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                            for (uint32_t k = 0; k < cnt; ++k) {
                                const uint32_t p = off + k;
                                const uint32_t tok = job.pair_tok[p];
                                const int8_t* ie_p = inter_q8_even_.data() + static_cast<size_t>(p) * num_groups_down * 8u;
                                const int8_t* io_p = inter_q8_odd_.data() + static_cast<size_t>(p) * num_groups_down * 8u;
                                const int32_t* ib_p = inter_bias12_.data() + static_cast<size_t>(p) * num_groups_down;
                                const float* is_p = inter_scales_.data() + static_cast<size_t>(p) * num_groups_down;
                                const float dv = nvfp4_row_dot_v2_avx2<kFast, kSc6, kVnni>(
                                    d0, s0, ie_p, io_p, ib_p, is_p, num_groups_down, sc.down_base_u8);
                                job.out_f32[static_cast<size_t>(tok) * job.hidden_size + row] +=
                                    dv * (ds2 * job.pair_w[p]);
                            }
                        }
                    });
                }
            }
            if (job.out_f16 != nullptr) {
                const uint32_t rw = r1 - r0;
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    store_f32_to_f16_slice(job.out_f32 + static_cast<size_t>(b) * job.hidden_size + r0,
                                           job.out_f16 + static_cast<size_t>(b) * job.hidden_size + r0,
                                           rw);
                }
            }
        };

        // Stage 6 static contiguous band + 16-row dynamic steal tail (with P-only final-tail guard)
        if (s6_end_[tid] > s6_start_[tid]) {
            exec_s6_range(s6_start_[tid], s6_end_[tid]);
        }
        while (true) {
            if (is_ecore && job.hidden_size >= 256u &&
                next_work6_.load(std::memory_order_relaxed) + 64u >= job.hidden_size) {
                break;
            }
            const uint32_t r0 = next_work6_.fetch_add(16u, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            exec_s6_range(r0, std::min(r0 + 16u, job.hidden_size));
        }
    }
    };  // body

#if EXTENSA_AVXVNNI_RUNTIME_DISPATCH
    static const bool kUseVnni = cpu_supports_avx_vnni();
    if (kUseVnni) {
        invoke_noinline_vnni<true>(body);
    } else {
        invoke_noinline_vnni<false>(body);
    }
#elif EXTENSA_HAS_AVXVNNI_INTRIN
    body(std::true_type{});
#else
    body(std::false_type{});
#endif
}

void CpuNvfp4Pool::run_grouped_misses(const uint8_t* const* unique_slots,
                                      const uint32_t* unique_off,
                                      const uint32_t* unique_cnt,
                                      uint32_t num_unique,
                                      const uint32_t* pair_tok,
                                      const float* pair_w,
                                      const float* x_batch,
                                      float* out_batch,
                                      uint32_t batch,
                                      uint32_t hidden_size,
                                      uint32_t inter_size,
                                      uint64_t gate_data_off,
                                      uint64_t gate_scale_off,
                                      uint64_t up_data_off,
                                      uint64_t up_scale_off,
                                      uint64_t down_data_off,
                                      uint64_t down_scale_off,
                                      uint64_t meta_off,
                                      CpuStageProfile* prof,
                                      float gate_softcap,
                                      float up_softcap) {
    if (num_unique == 0 || batch == 0) return;
    if (num_threads_ == 0) init(0);

    using Clock = std::chrono::steady_clock;
    const auto t0 = prof ? Clock::now() : Clock::time_point{};

    // 1. Setup fused job (x_batch quantized in parallel by all workers at entry of Stage 58!)
    cur_job_.host_slots = unique_slots;
    cur_job_.unique_off = unique_off;
    cur_job_.unique_cnt = unique_cnt;
    cur_job_.pair_tok = pair_tok;
    cur_job_.pair_w = pair_w;
    cur_job_.x_batch_f32 = x_batch;
    cur_job_.x_batch_bf16 = nullptr;
    cur_job_.x_q8_even = nullptr;
    cur_job_.x_q8_odd = nullptr;
    cur_job_.x_bias12 = nullptr;
    cur_job_.x_scales = nullptr;
    cur_job_.out_f32 = out_batch;
    cur_job_.out_f16 = nullptr;
    cur_job_.batch_toks = batch;
    cur_job_.num_experts = num_unique;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    // 2. Single-barrier fused x_quant + Stage 5 (Gate+Up+SiLU+inline q8_16 quant) -> Stage 6 (Down+Accum)!
    // Build active-token list so x_quant skips tokens with zero CPU misses.
    n_active_toks_ = 0u;
    if (batch <= 64u) {
        uint64_t mask = 0ull;
        for (uint32_t u = 0; u < num_unique; ++u) {
            const uint32_t off = unique_off[u];
            const uint32_t cnt = unique_cnt[u];
            for (uint32_t k = 0; k < cnt; ++k) {
                const uint32_t tok = pair_tok[off + k];
                if (tok < batch) {
                    const uint64_t bit = 1ull << tok;
                    if ((mask & bit) == 0ull) {
                        mask |= bit;
                        active_toks_[n_active_toks_++] = tok;
                    }
                }
            }
        }
    } else {
        for (uint32_t b = 0; b < std::min<uint32_t>(batch, 64u); ++b) {
            active_toks_[n_active_toks_++] = b;
        }
    }

    // Per-expert Stage 5->6 pipelining (eliminates global Stage-5 barrier tail when num_unique <= 32).
    use_pipelined_s56_ = (num_unique <= kMaxPipelinedExperts);
    if (use_pipelined_s56_) {
        for (uint32_t u = 0; u < num_unique; ++u) {
            exp_s5_done_[u].val.store(0u, std::memory_order_relaxed);
        }
    }

    bool measure_probe = false;
    const uint32_t eff_t = select_hybrid_active_threads(num_unique, measure_probe);
    plan_v2_partitions(num_unique, hidden_size, inter_size, eff_t);
    const auto tp0 = measure_probe ? Clock::now() : Clock::time_point{};
    dispatch_stage(58, eff_t);
    if (measure_probe) {
        const double dt_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        const double bytes_gb =
            static_cast<double>(num_unique) *
            (static_cast<double>(hidden_size) * static_cast<double>(inter_size) * (27.0 / 16.0)) * 1e-9;
        record_hybrid_probe_sample(eff_t, dt_ms, bytes_gb);
    }

    if (prof) {
        const auto t2 = Clock::now();
        prof->calls += 1;
        prof->stage5_ms += std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
}

void CpuNvfp4Pool::run_grouped_misses_q8_f16(const uint8_t* const* unique_slots,
                                             const uint32_t* unique_off,
                                             const uint32_t* unique_cnt,
                                             uint32_t num_unique,
                                             const uint32_t* pair_tok,
                                             const float* pair_w,
                                             const int8_t* x_q8_even,
                                             const int8_t* x_q8_odd,
                                             const int32_t* x_bias12,
                                             const float* x_scales,
                                             float* out_batch_f32,
                                             uint16_t* out_batch_f16,
                                             uint32_t batch,
                                             uint32_t hidden_size,
                                             uint32_t inter_size,
                                             uint64_t gate_data_off,
                                             uint64_t gate_scale_off,
                                             uint64_t up_data_off,
                                             uint64_t up_scale_off,
                                             uint64_t down_data_off,
                                             uint64_t down_scale_off,
                                             uint64_t meta_off,
                                             CpuStageProfile* prof,
                                             float gate_softcap,
                                             float up_softcap) {
    if (num_unique == 0 || batch == 0) return;
    if (num_threads_ == 0) init(0);

    using Clock = std::chrono::steady_clock;
    const auto t0 = prof ? Clock::now() : Clock::time_point{};

    cur_job_.host_slots = unique_slots;
    cur_job_.unique_off = unique_off;
    cur_job_.unique_cnt = unique_cnt;
    cur_job_.pair_tok = pair_tok;
    cur_job_.pair_w = pair_w;
    cur_job_.x_batch_f32 = nullptr;
    cur_job_.x_batch_bf16 = nullptr;
    cur_job_.x_q8_even = x_q8_even;
    cur_job_.x_q8_odd = x_q8_odd;
    cur_job_.x_bias12 = x_bias12;
    cur_job_.x_scales = x_scales;
    cur_job_.out_f32 = out_batch_f32;
    cur_job_.out_f16 = out_batch_f16;
    cur_job_.batch_toks = batch;
    cur_job_.num_experts = num_unique;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    n_active_toks_ = 0u;
    use_pipelined_s56_ = (num_unique <= kMaxPipelinedExperts);
    if (use_pipelined_s56_) {
        for (uint32_t u = 0; u < num_unique; ++u) {
            exp_s5_done_[u].val.store(0u, std::memory_order_relaxed);
        }
    }

    bool measure_probe = false;
    const uint32_t eff_t = select_hybrid_active_threads(num_unique, measure_probe);
    plan_v2_partitions(num_unique, hidden_size, inter_size, eff_t);
    const auto tp0 = measure_probe ? Clock::now() : Clock::time_point{};
    dispatch_stage(58, eff_t);
    if (measure_probe) {
        const double dt_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        const double bytes_gb =
            static_cast<double>(num_unique) *
            (static_cast<double>(hidden_size) * static_cast<double>(inter_size) * (27.0 / 16.0)) * 1e-9;
        record_hybrid_probe_sample(eff_t, dt_ms, bytes_gb);
    }

    if (prof) {
        const auto t2 = Clock::now();
        prof->calls += 1;
        prof->stage5_ms += std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
}

void CpuNvfp4Pool::run_prefill_misses(const uint8_t* const* unique_slots,
                                      const uint32_t* unique_off,
                                      const uint32_t* unique_cnt,
                                      uint32_t num_unique,
                                      const uint32_t* pair_tok,
                                      const float* pair_w,
                                      uint32_t total_pairs,
                                      const float* x_batch,
                                      float* out_batch,
                                      uint32_t batch,
                                      uint32_t hidden_size,
                                      uint32_t inter_size,
                                      uint64_t gate_data_off,
                                      uint64_t gate_scale_off,
                                      uint64_t up_data_off,
                                      uint64_t up_scale_off,
                                      uint64_t down_data_off,
                                      uint64_t down_scale_off,
                                      uint64_t meta_off,
                                      CpuStageProfile* prof,
                                      float gate_softcap,
                                      float up_softcap) {
    if (batch == 0 || hidden_size == 0) return;
    if (num_unique == 0 || total_pairs == 0) {
        std::memset(out_batch, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float));
        return;
    }
    if (num_threads_ == 0) init(0);

    using Clock = std::chrono::steady_clock;
    const auto t0 = prof ? Clock::now() : Clock::time_point{};

    const size_t x_groups = static_cast<size_t>(batch) * (hidden_size >> 4);
    const size_t x_bytes = x_groups * 8u;
    if (pf_x_q8_even_.size() < x_bytes) {
        pf_x_q8_even_.resize(x_bytes);
        pf_x_q8_odd_.resize(x_bytes);
        pf_x_bias12_.resize(x_groups);
        pf_x_scales_.resize(x_groups);
    }

    const size_t inter_groups = static_cast<size_t>(total_pairs) * (inter_size >> 4);
    const size_t inter_bytes = inter_groups * 8u;
    if (pf_inter_q8_even_.size() < inter_bytes) {
        pf_inter_q8_even_.resize(inter_bytes);
        pf_inter_q8_odd_.resize(inter_bytes);
        pf_inter_bias12_.resize(inter_groups);
        pf_inter_scales_.resize(inter_groups);
    }

    cur_job_.host_slots = unique_slots;
    cur_job_.unique_off = unique_off;
    cur_job_.unique_cnt = unique_cnt;
    cur_job_.pair_tok = pair_tok;
    cur_job_.pair_w = pair_w;
    cur_job_.x_batch_f32 = x_batch;
    cur_job_.x_batch_bf16 = nullptr;
    cur_job_.out_f32 = out_batch;
    cur_job_.out_f16 = nullptr;
    cur_job_.batch_toks = batch;
    cur_job_.num_experts = num_unique;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    dispatch_stage(57);

    if (prof) {
        const auto t2 = Clock::now();
        prof->calls += 1;
        prof->stage5_ms += std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
}

void CpuNvfp4Pool::run_prefill_misses_bf16_f16(const uint8_t* const* unique_slots,
                                               const uint32_t* unique_off,
                                               const uint32_t* unique_cnt,
                                               uint32_t num_unique,
                                               const uint32_t* pair_tok,
                                               const float* pair_w,
                                               uint32_t total_pairs,
                                               const uint16_t* x_batch_bf16,
                                               uint16_t* out_batch_f16,
                                               uint32_t batch,
                                               uint32_t hidden_size,
                                               uint32_t inter_size,
                                               uint64_t gate_data_off,
                                               uint64_t gate_scale_off,
                                               uint64_t up_data_off,
                                               uint64_t up_scale_off,
                                               uint64_t down_data_off,
                                               uint64_t down_scale_off,
                                               uint64_t meta_off,
                                               CpuStageProfile* prof,
                                               float gate_softcap,
                                               float up_softcap) {
    if (batch == 0 || hidden_size == 0) return;
    if (num_unique == 0 || total_pairs == 0) {
        std::memset(out_batch_f16, 0, static_cast<size_t>(batch) * hidden_size * sizeof(uint16_t));
        return;
    }
    if (num_threads_ == 0) init(0);

    using Clock = std::chrono::steady_clock;
    const auto t0 = prof ? Clock::now() : Clock::time_point{};

    const size_t x_groups = static_cast<size_t>(batch) * (hidden_size >> 4);
    const size_t x_bytes = x_groups * 8u;
    if (pf_x_q8_even_.size() < x_bytes) {
        pf_x_q8_even_.resize(x_bytes);
        pf_x_q8_odd_.resize(x_bytes);
        pf_x_bias12_.resize(x_groups);
        pf_x_scales_.resize(x_groups);
    }

    const size_t inter_groups = static_cast<size_t>(total_pairs) * (inter_size >> 4);
    const size_t inter_bytes = inter_groups * 8u;
    if (pf_inter_q8_even_.size() < inter_bytes) {
        pf_inter_q8_even_.resize(inter_bytes);
        pf_inter_q8_odd_.resize(inter_bytes);
        pf_inter_bias12_.resize(inter_groups);
        pf_inter_scales_.resize(inter_groups);
    }

    cur_job_.host_slots = unique_slots;
    cur_job_.unique_off = unique_off;
    cur_job_.unique_cnt = unique_cnt;
    cur_job_.pair_tok = pair_tok;
    cur_job_.pair_w = pair_w;
    cur_job_.x_batch_f32 = nullptr;
    cur_job_.x_batch_bf16 = x_batch_bf16;
    cur_job_.out_f32 = nullptr;
    cur_job_.out_f16 = out_batch_f16;
    cur_job_.batch_toks = batch;
    cur_job_.num_experts = num_unique;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    dispatch_stage(57);

    if (prof) {
        const auto t2 = Clock::now();
        prof->calls += 1;
        prof->stage5_ms += std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
}

void CpuNvfp4Pool::run_single_expert_batched(const uint8_t* host_slot,
                                             const float* const* x_ptrs,
                                             const float* weights,
                                             float* const* out_ptrs,
                                             uint32_t n_tok,
                                             uint32_t hidden_size,
                                             uint32_t inter_size,
                                             uint64_t gate_data_off,
                                             uint64_t gate_scale_off,
                                             uint64_t up_data_off,
                                             uint64_t up_scale_off,
                                             uint64_t down_data_off,
                                             uint64_t down_scale_off,
                                             uint64_t meta_off,
                                             float gate_softcap,
                                             float up_softcap) {
    if (n_tok == 0) return;
    if (num_threads_ == 0) init(10);

    const uint32_t x_groups = hidden_size >> 4;
    for (uint32_t b = 0; b < n_tok; ++b) {
        quantize_split_q8_16(x_ptrs[b], hidden_size,
                             x_q8_even_ + b * x_groups * 8u,
                             x_q8_odd_ + b * x_groups * 8u,
                             x_bias12_ + b * x_groups,
                             x_scales_ + b * x_groups);
    }

    cur_job_.single_slot = host_slot;
    cur_job_.weights = weights;
    cur_job_.batch_out_ptrs = out_ptrs;
    cur_job_.batch_toks = n_tok;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    dispatch_stage(3);

    const uint32_t inter_groups = inter_size >> 4;
    for (uint32_t b = 0; b < n_tok; ++b) {
        quantize_split_q8_16(inter_f32_.data() + b * inter_size, inter_size,
                             inter_q8_even_.data() + b * inter_groups * 8u,
                             inter_q8_odd_.data() + b * inter_groups * 8u,
                             inter_bias12_.data() + b * inter_groups,
                             inter_scales_.data() + b * inter_groups);
    }

    dispatch_stage(4);
}

void CpuNvfp4Pool::run_experts(const uint8_t* const* host_slots,
                               const float* weights,
                               uint32_t num_experts,
                               const float* x_f32,
                               float* out_f32,
                               uint32_t hidden_size,
                               uint32_t inter_size,
                               uint64_t gate_data_off,
                               uint64_t gate_scale_off,
                               uint64_t up_data_off,
                               uint64_t up_scale_off,
                               uint64_t down_data_off,
                               uint64_t down_scale_off,
                               uint64_t meta_off,
                               float gate_softcap,
                               float up_softcap) {
    if (num_experts == 0) {
        std::memset(out_f32, 0, static_cast<size_t>(hidden_size) * sizeof(float));
        return;
    }
    if (num_threads_ == 0) init(8);

    quantize_split_q8_16(x_f32, hidden_size, x_q8_even_, x_q8_odd_, x_bias12_, x_scales_);

    cur_job_.host_slots = host_slots;
    cur_job_.weights = weights;
    cur_job_.out_f32 = out_f32;
    cur_job_.num_experts = num_experts;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    dispatch_stage(1);

    const uint32_t inter_groups = inter_size >> 4;
    for (uint32_t k = 0; k < num_experts; ++k) {
        quantize_split_q8_16(inter_f32_.data() + k * inter_size, inter_size,
                             inter_q8_even_.data() + k * inter_groups * 8u,
                             inter_q8_odd_.data() + k * inter_groups * 8u,
                             inter_bias12_.data() + k * inter_groups,
                             inter_scales_.data() + k * inter_groups);
    }

    dispatch_stage(2);
}

}  // namespace extensa::ops
