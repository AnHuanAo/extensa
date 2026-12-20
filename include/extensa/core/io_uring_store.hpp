#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifndef _WIN32
struct io_uring;
#endif

namespace extensa {

struct IoReadReq {
    uint32_t file_index{0};
    uint64_t file_offset{0};
    uint32_t nbytes{0};
    void* dst{nullptr};
};

// High-throughput asynchronous SSD reader built on Linux io_uring or Windows IOCP.
// Supports unbuffered direct I/O (O_DIRECT on Linux, FILE_FLAG_NO_BUFFERING on Windows)
// via pre-allocated 4 KiB-aligned bounce slabs, or buffered async reads.
class IoUringStore {
public:
    IoUringStore();
    ~IoUringStore();

    IoUringStore(const IoUringStore&) = delete;
    IoUringStore& operator=(const IoUringStore&) = delete;

    bool init(const std::vector<std::string>& paths, uint32_t queue_depth, bool use_direct_io, std::string& err);
    void close();

    // Submit a batch of asynchronous reads (non-blocking) and wait for completion with bounded timeout.
    // On io_uring CQE timeout (-ETIME), tears down the stalled ring and completes remaining requests via pread().
    bool read_batch(const IoReadReq* reqs, size_t count, std::string& err);

    // One outstanding batch per store. Keep requests and destinations alive and
    // untouched through wait_batch() (or close()). IOCP, pread and batches larger
    // than one ring complete synchronously. Waiting on an idle store succeeds.
    bool submit_batch(const IoReadReq* reqs, size_t count, std::string& err);
    bool wait_batch(std::string& err);

    static constexpr uint32_t kDefaultTimeoutMs = 10000u;
    void set_timeout_ms(uint32_t timeout_ms) { timeout_ms_ = timeout_ms; }
    uint32_t timeout_ms() const { return timeout_ms_; }
    bool used_pread_fallback() const { return fallback_to_pread_; }
    uint64_t pread_fallback_events() const { return pread_fallback_events_; }

    bool direct_io() const { return direct_io_; }
#ifdef _WIN32
    size_t file_count() const { return handles_.size(); }
#else
    size_t file_count() const { return fds_.size(); }
#endif

private:
    static constexpr size_t kBlockAlign = 4096;
    static constexpr size_t kMaxBounceBytes = 16384;  // Fits any unaligned read up to 12 KiB

    bool pread_one(const IoReadReq& r, std::string& err) const;
    bool read_batch_pread(const IoReadReq* reqs, size_t count, std::string& err) const;

#ifdef _WIN32
    void* iocp_{nullptr};
    std::vector<void*> handles_;
#else
    struct Pending {
        size_t req_idx{0};
        size_t head_skip{0};
        uint32_t expected_read{0};
        uint8_t* bounce_ptr{nullptr};
    };

    struct MtPool;
    static constexpr size_t kMtAsyncMinBatch = 12u;
    bool ensure_mt_pool(std::string& err);
    bool submit_batch_mt(const IoReadReq* reqs, size_t count, std::string& err);
    bool wait_batch_mt(std::string& err);
    void cancel_and_drain(size_t submitted, size_t done);
    void fallback_to_sync();

    io_uring* ring_{nullptr};
    const IoReadReq* active_reqs_{nullptr};
    size_t active_count_{0};
    bool active_mt_{false};
    bool fixed_buf_{false};
    bool fixed_files_{false};
    std::vector<int> fds_;
    std::vector<Pending> pending_;
    std::unique_ptr<MtPool> mt_pool_;
#endif
    std::vector<uint8_t> completed_;
    uint32_t queue_depth_{0};
    uint32_t timeout_ms_{kDefaultTimeoutMs};
    bool direct_io_{false};
    bool fallback_to_pread_{false};
    uint64_t pread_fallback_events_{0};
    uint8_t* bounce_pool_{nullptr};
    size_t bounce_pool_bytes_{0};
};

}  // namespace extensa
