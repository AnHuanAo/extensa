#pragma once

// Cross-request 4-way set-associative suffix ring cache (ported from qwengine 2.0
// src/text/prompt_lookup.cpp, Apache 2.0). Bounded fixed memory (~2.25 MiB lazily
// allocated on first recorded output), O(1) 4-way LRU lookup over windows 8 and 4,
// thread-safe, and strictly lossless at both T=0 and T>0 (deterministic proposals
// verify against exact target p(d) with 0% TVD drift).
// Toggle via EXTENSA_SUFFIX_CACHE=1/0 (default 1).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace extensa::models::qwen4_moe {

class CrossRequestSuffixCache {
public:
    static constexpr std::array<uint32_t, 2> kWindows{8u, 4u};
    static constexpr size_t kCapacity = 65536u;  // power of 2 (~256 KiB ring)
    static constexpr size_t kMask = kCapacity - 1u;
    static constexpr int32_t kSentinel = -1;
    static constexpr size_t kSets = 16384u;      // 16384 sets x 4 ways x 16 B = 1 MiB / table
    static constexpr size_t kWays = 4u;
    static constexpr size_t kMatchFloor = 8u;
    static constexpr size_t kMatchLimit = 128u;
    static constexpr double kDecay = 0.9;
    static constexpr double kPriorHits = 1.0;
    static constexpr double kPriorMisses = 4.0;
    static constexpr double kMinProb = 0.01;
    static constexpr double kMaxProb = 0.97;

    static_assert((kCapacity & (kCapacity - 1u)) == 0u, "kCapacity must be a power of 2");
    static_assert((kSets & (kSets - 1u)) == 0u, "kSets must be a power of 2");

    struct Proposal {
        uint32_t count{0u};
        uint32_t match_len{0u};
        int32_t window_idx{-1};
        float token_prob{0.0f};
        float expected_accepted{0.0f};
    };

    static bool env_enabled() {
        const char* env = std::getenv("EXTENSA_SUFFIX_CACHE");
        if (env != nullptr && env[0] != '\0') {
            return std::atoi(env) != 0;
        }
        return true;
    }

    void cache_env_setting() {
        std::lock_guard<std::mutex> lock(mu_);
        env_mode_ = env_enabled() ? 1 : 0;
    }

    static double expected_accepted_for(double p, size_t count) noexcept {
        double sum = 0.0;
        double run = 1.0;
        for (size_t i = 0u; i < count; ++i) {
            run *= p;
            sum += run;
        }
        return sum;
    }

    void set_enabled_override(int mode) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        enabled_override_ = mode;  // -1 = follow env, 0 = force off, 1 = force on
    }

    bool is_enabled() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return is_enabled_unlocked();
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mu_);
        ring_.clear();
        pos_ = 0ull;
        for (auto& tbl : tables_) tbl.slots.clear();
        estimates_ = {};
        last_proposal_.clear();
        last_window_ = -1;
        total_recorded_ = 0ull;
        total_proposals_ = 0ull;
        total_accepted_ = 0ull;
    }

    // Record a completed/generated sequence into the ring buffer, separated by a sentinel
    // so continuations never bleed across distinct requests or turns.
    void record_output(const int32_t* tokens, size_t count) {
        if (tokens == nullptr || count < 5u) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (!is_enabled_unlocked()) return;
        if (ring_.empty()) ring_.assign(kCapacity, kSentinel);
        if (pos_ > 0ull && ring_[(pos_ - 1ull) & kMask] != kSentinel) {
            ring_[pos_ & kMask] = kSentinel;
            ++pos_;
        }
        size_t run_len = 0u;
        for (size_t i = 0u; i < count; ++i) {
            const int32_t tok = tokens[i];
            if (tok < 0) {
                ring_[pos_ & kMask] = kSentinel;
                ++pos_;
                run_len = 0u;
                continue;
            }
            ring_[pos_ & kMask] = tok;
            ++run_len;
            ++total_recorded_;
            if (i + 1u < count && tokens[i + 1u] >= 0) {
                for (size_t w = 0u; w < kWindows.size(); ++w) {
                    const uint32_t len = kWindows[w];
                    if (run_len < len) continue;
                    tables_[w].insert(window_hash(tokens + i + 1u - len, len), pos_);
                }
            }
            ++pos_;
        }
    }

    void record_output(const std::vector<int32_t>& tokens) {
        record_output(tokens.data(), tokens.size());
    }

    // Query the longest matching cross-request suffix continuation (windows 8, 4).
    // `context[0..length-1]` must end with the current round's anchor token.
    // Writes up to `max_out` continuation tokens into `out_tokens` (stopping at sentinel or EOS/EOT if provided).
    Proposal propose(const int32_t* context,
                     size_t length,
                     int32_t* out_tokens,
                     uint32_t max_out,
                     int32_t eos_id = -1,
                     int32_t eot_id = -1) {
        std::lock_guard<std::mutex> lock(mu_);
        last_proposal_.clear();
        last_window_ = -1;
        Proposal res{};
        if (!is_enabled_unlocked() || context == nullptr || out_tokens == nullptr ||
            max_out == 0u || pos_ == 0ull || length < kWindows.back() || ring_.empty()) {
            return res;
        }

        const uint64_t hist_min = (pos_ > kCapacity) ? (pos_ - kCapacity) : 0ull;
        for (size_t w = 0u; w < kWindows.size(); ++w) {
            const uint32_t size = kWindows[w];
            if (length < size) continue;
            const int32_t* suffix = context + length - size;
            const uint64_t end1 = tables_[w].find(window_hash(suffix, size));
            if (end1 == 0ull) continue;
            const uint64_t end = end1 - 1ull;
            if (end + 1ull < size || (end + 1ull - size) < hist_min) continue;
            if (end + 1ull >= pos_) continue;
            if (ring_[(end + 1ull) & kMask] == kSentinel) continue;

            bool exact = true;
            for (uint32_t i = 0u; i < size; ++i) {
                if (ring_[(end + 1ull - size + i) & kMask] != suffix[i]) {
                    exact = false;
                    break;
                }
            }
            if (!exact) continue;

            size_t match = size;
            while (match < kMatchLimit && end >= match && (end - match) >= hist_min &&
                   length - 1u >= match) {
                const int32_t ht = ring_[(end - match) & kMask];
                if (ht == kSentinel || ht != context[length - 1u - match]) break;
                ++match;
            }

            uint32_t count = 0u;
            while (count < max_out && end + 1ull + count < pos_) {
                const int32_t tok = ring_[(end + 1ull + count) & kMask];
                if (tok == kSentinel || tok < 0) break;
                if ((eos_id >= 0 && tok == eos_id) || (eot_id >= 0 && tok == eot_id)) break;
                out_tokens[count++] = tok;
            }
            if (count == 0u) continue;

            const double prob = compute_probability(estimates_[w].hits, estimates_[w].misses, match);
            res.count = count;
            res.match_len = static_cast<uint32_t>(match);
            res.window_idx = static_cast<int32_t>(w);
            res.token_prob = static_cast<float>(prob);
            res.expected_accepted = static_cast<float>(expected_accepted_for(prob, count));

            last_proposal_.assign(out_tokens, out_tokens + count);
            last_window_ = static_cast<int32_t>(w);
            ++total_proposals_;
            return res;
        }
        return res;
    }

    // Score the most recent proposal against committed draft tokens (decayed online EMA).
    void observe(const int32_t* committed, uint32_t committed_count) {
        std::lock_guard<std::mutex> lock(mu_);
        if (last_window_ < 0 || last_proposal_.empty()) return;
        const size_t limit = std::min<size_t>(last_proposal_.size(), committed_count);
        size_t hits = 0u;
        while (hits < limit && committed != nullptr && last_proposal_[hits] == committed[hits]) {
            ++hits;
        }
        Estimate& est = estimates_[static_cast<size_t>(last_window_)];
        est.hits = kDecay * est.hits + static_cast<double>(hits);
        est.misses = kDecay * est.misses + (hits < limit ? 1.0 : 0.0);
        total_accepted_ += static_cast<uint64_t>(hits);
        last_window_ = -1;
        last_proposal_.clear();
    }

    uint64_t total_recorded() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return total_recorded_;
    }

    uint64_t total_proposals() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return total_proposals_;
    }

    uint64_t total_accepted() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return total_accepted_;
    }

private:
    struct HistoryTable {
        struct Slot {
            uint64_t key{0ull};
            uint64_t end1{0ull};  // monotonic logical ring index + 1; 0 marks empty
        };
        std::vector<Slot> slots;

        void ensure_allocated() {
            if (slots.empty()) slots.resize(kSets * kWays);
        }

        void insert(uint64_t key, uint64_t end) {
            ensure_allocated();
            const size_t base = static_cast<size_t>(key & (kSets - 1u)) * kWays;
            size_t victim = base;
            uint64_t min_end1 = slots[base].end1;
            for (size_t w = 0u; w < kWays; ++w) {
                Slot& s = slots[base + w];
                if (s.end1 != 0ull && s.key == key) {
                    s.end1 = end + 1ull;
                    return;
                }
                if (s.end1 < min_end1) {
                    min_end1 = s.end1;
                    victim = base + w;
                }
            }
            slots[victim] = Slot{key, end + 1ull};
        }

        uint64_t find(uint64_t key) const noexcept {
            if (slots.empty()) return 0ull;
            const size_t base = static_cast<size_t>(key & (kSets - 1u)) * kWays;
            for (size_t w = 0u; w < kWays; ++w) {
                const Slot& s = slots[base + w];
                if (s.end1 != 0ull && s.key == key) return s.end1;
            }
            return 0ull;
        }
    };

    struct Estimate {
        double hits{0.0};
        double misses{0.0};
    };

    static uint64_t window_hash(const int32_t* tokens, uint32_t length) noexcept {
        uint64_t hash = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(length);
        for (uint32_t i = 0u; i < length; ++i) {
            hash ^= static_cast<uint32_t>(tokens[i]);
            hash *= 0xff51afd7ed558ccdull;
            hash ^= hash >> 32;
        }
        return hash;
    }

    static double compute_probability(double hits, double misses, size_t match) noexcept {
        const double matched = static_cast<double>(match > kMatchFloor ? (match - kMatchFloor) : 0u);
        const double prob = (hits + kPriorHits + matched) /
                            (hits + misses + kPriorHits + kPriorMisses + matched);
        return std::clamp(prob, kMinProb, kMaxProb);
    }

    bool is_enabled_unlocked() const noexcept {
        if (enabled_override_ >= 0) return enabled_override_ != 0;
        return env_mode_ >= 0 ? env_mode_ != 0 : env_enabled();
    }

    mutable std::mutex mu_;
    int enabled_override_{-1};
    int env_mode_{-1};
    std::vector<int32_t> ring_;
    uint64_t pos_{0ull};
    std::array<HistoryTable, kWindows.size()> tables_{};
    std::array<Estimate, kWindows.size()> estimates_{};
    std::vector<int32_t> last_proposal_;
    int32_t last_window_{-1};
    uint64_t total_recorded_{0ull};
    uint64_t total_proposals_{0ull};
    uint64_t total_accepted_{0ull};
};

}  // namespace extensa::models::qwen4_moe
