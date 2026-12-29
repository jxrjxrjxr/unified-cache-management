/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <exception>
#include <fcntl.h>
#include <memory>
#include <thread>
#include <unistd.h>
#include <utility>
#include "template/spsc_ring_queue.h"

namespace UC::Cache2 {

// V1 is a little-endian, single-Buffer stream. Never write a native pointer.
enum class ResidencyReason : uint8_t { None = 0, Replace = 1, Overwrite = 2 };

struct ResidencyEvent {
    uint64_t ns;
    uint64_t key[2];
    uint32_t slot;
    uint16_t shard;
    uint8_t type;  // 1 = ENTER, 2 = EXIT
    ResidencyReason reason;
};

struct ResidencyHeader {
    char magic[8]{'K', 'V', 'R', 'E', 'A', 'D', 'Y', '\0'};
    uint16_t version{1};
    uint16_t eventSize{sizeof(ResidencyEvent)};
    uint32_t pid;
    uint32_t rank;
    uint32_t shards;
    uint64_t instance;
    uint64_t slots;
    uint64_t startNs;
};

struct ResidencyFooter {
    char magic[8]{'K', 'V', 'R', 'D', 'O', 'N', 'E', '\0'};
    uint64_t produced{0};
    uint64_t written{0};
    uint64_t dropped{0};
    uint64_t errors{0};
    uint64_t endNs{0};
    uint64_t complete{0};
};

static_assert(sizeof(ResidencyHeader) == 48 && sizeof(ResidencyEvent) == 32 &&
              sizeof(ResidencyFooter) == 56);

class ResidencyProbe {
    // Preallocate on the worker, outside slot locks. A thread owns its index
    // until teardown, even if it exits. A new Buffer never reuses a TLS pointer.
    static constexpr size_t kProducers = 64;
    static constexpr size_t kDepth = 8192;
    using Queue = SpscRingQueue<ResidencyEvent>;
    std::unique_ptr<Queue[]> queues_;
    std::atomic<size_t> claimed_{0};
    std::atomic<uint64_t> produced_{0};
    std::atomic<uint64_t> dropped_{0};
    std::atomic<bool> stop_{false};
    std::thread writer_;
    std::FILE* file_{nullptr};
    ResidencyHeader header_{};
    ResidencyFooter footer_{};

    static uint64_t Now()
    {
        timespec t{};
        if (::clock_gettime(CLOCK_MONOTONIC, &t) != 0) { return 0; }
        return static_cast<uint64_t>(t.tv_sec) * 1000000000ULL + t.tv_nsec;
    }

    size_t Producer()
    {
        static thread_local uint64_t instance = 0;
        static thread_local size_t index = 0;
        if (instance != header_.instance) {
            index = claimed_.fetch_add(1, std::memory_order_relaxed);
            instance = header_.instance;
        }
        return index;
    }

    void WriterLoop()
    {
        std::array<ResidencyEvent, 512> batch;
        for (;;) {
            // Once Stop observes all producers joined, a final pass is enough.
            const bool finalPass = stop_.load(std::memory_order_acquire);
            auto count = std::min(claimed_.load(std::memory_order_relaxed), kProducers);
            for (size_t i = 0; i < count; ++i) {
                // Bound work per queue so a busy producer cannot starve the others.
                for (size_t drained = 0; drained < kDepth;) {
                    size_t n = 0;
                    while (n < batch.size() && queues_[i].TryPop(batch[n])) { ++n; }
                    if (n == 0) { break; }
                    size_t written = std::fwrite(batch.data(), sizeof(ResidencyEvent), n, file_);
                    footer_.written += written;
                    if (written != n) { ++footer_.errors; }
                    drained += n;
                    if (n < batch.size()) { break; }
                }
            }
            if (std::fflush(file_) != 0) { ++footer_.errors; }
            if (finalPass) { return; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

public:
    ~ResidencyProbe() { Stop(); }

    bool Enabled() const { return file_ != nullptr; }

    bool Start(const char* path, size_t rank, size_t slots, size_t shards)
    {
        const uint16_t endian = 1;
        if (*reinterpret_cast<const unsigned char*>(&endian) != 1 || Enabled() ||
            stop_.load() || rank > UINT32_MAX || slots == 0 || slots - 1 > UINT32_MAX ||
            shards == 0 || shards - 1 > UINT16_MAX) {
            return false;
        }
        static std::atomic<uint64_t> next{1};
        header_.pid = static_cast<uint32_t>(::getpid());
        header_.rank = static_cast<uint32_t>(rank);
        header_.slots = slots;
        header_.shards = static_cast<uint32_t>(shards);
        header_.instance = next.fetch_add(1);
        header_.startNs = Now();
        int fd = ::open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0) { return false; }
        file_ = ::fdopen(fd, "wb");
        if (file_ == nullptr) {
            ::close(fd);
            return false;
        }
        if (header_.startNs && std::fwrite(&header_, sizeof(header_), 1, file_) == 1 &&
            std::fflush(file_) == 0) {
            try {
                queues_ = std::make_unique<Queue[]>(kProducers);
                for (size_t i = 0; i < kProducers; ++i) { queues_[i].Setup(kDepth); }
                writer_ = std::thread(&ResidencyProbe::WriterLoop, this);
                return true;
            } catch (const std::exception&) {
                // Failed startup leaves the file without a valid footer.
            }
        }
        std::fclose(file_);
        file_ = nullptr;
        return false;
    }

    // Caller holds an owner reference or kSlotClaimed. No allocation, blocking
    // push, or references into the slot survive this call.
    void Emit(size_t slot, const std::atomic<size_t> (&key)[3], ResidencyReason reason)
    {
        const auto ns = Now();
        const auto shard = key[2].load(std::memory_order_relaxed);
        const auto index = Producer();
        produced_.fetch_add(1, std::memory_order_relaxed);
        if (!ns || slot >= header_.slots || shard >= header_.shards || index >= kProducers) {
            dropped_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        ResidencyEvent event{ns,
                             {key[0].load(std::memory_order_relaxed),
                              key[1].load(std::memory_order_relaxed)},
                             static_cast<uint32_t>(slot), static_cast<uint16_t>(shard),
                             static_cast<uint8_t>(reason == ResidencyReason::None ? 1 : 2),
                             reason};
        if (!queues_[index].TryPush(std::move(event))) {
            dropped_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Buffer outlives TransManager and its queue threads. No concurrent Emit.
    void Stop()
    {
        if (!Enabled()) { return; }
        stop_.store(true, std::memory_order_release);
        writer_.join();
        footer_.produced = produced_.load();
        footer_.dropped = dropped_.load();
        footer_.endNs = Now();
        footer_.complete = footer_.endNs != 0 && footer_.errors == 0 &&
                           footer_.written + footer_.dropped == footer_.produced;
        // A missing or partial trailer also invalidates the file on read.
        const auto written = std::fwrite(&footer_, sizeof(footer_), 1, file_);
        const auto closed = std::fclose(file_);
        if (written != 1 || closed != 0) {
            std::fputs("Cache2 residency probe failed to finalize trace\n", stderr);
        }
        file_ = nullptr;
    }
};

}  // namespace UC::Cache2
