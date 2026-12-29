/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "cache/v2/cache_buffer.h"
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <thread>
#include <vector>

namespace UC::Cache2 {
namespace {

class UCResidencyTest : public ::testing::Test {
protected:
    char directory_[64]{"/tmp/ucm-residency-XXXXXX"};
    std::string path_;
    std::optional<std::string> oldValue_;

    void SetUp() override
    {
        if (auto* old = std::getenv("UCM_RESIDENCY_PATH")) { oldValue_ = old; }
        ASSERT_NE(::mkdtemp(directory_), nullptr);
        path_ = std::string(directory_) + "/trace.bin";
        ASSERT_EQ(::setenv("UCM_RESIDENCY_PATH", path_.c_str(), 1), 0);
    }

    void TearDown() override
    {
        if (oldValue_) {
            ::setenv("UCM_RESIDENCY_PATH", oldValue_->c_str(), 1);
        } else {
            ::unsetenv("UCM_RESIDENCY_PATH");
        }
        if (!path_.empty()) {
            ::unlink(path_.c_str());
            ::rmdir(directory_);
        }
    }

    void CheckTrace(std::vector<ResidencyEvent>& events, size_t dropped = 0)
    {
        std::ifstream f(path_, std::ios::binary);
        ResidencyHeader header{};
        ResidencyFooter footer{};
        ASSERT_TRUE(f.read(reinterpret_cast<char*>(&header), sizeof(header)));
        EXPECT_EQ(header.version, 1);
        EXPECT_EQ(header.pid, static_cast<uint32_t>(::getpid()));
        ASSERT_TRUE(f.read(reinterpret_cast<char*>(events.data()),
                           events.size() * sizeof(ResidencyEvent)));
        ASSERT_TRUE(f.read(reinterpret_cast<char*>(&footer), sizeof(footer)));
        EXPECT_EQ(f.peek(), std::char_traits<char>::eof());
        EXPECT_EQ(footer.complete, 1);
        EXPECT_EQ(footer.errors, 0);
        EXPECT_EQ(footer.dropped, dropped);
        EXPECT_EQ(footer.written, events.size());
        EXPECT_EQ(footer.produced, events.size() + dropped);
        for (const auto& event : events) {
            EXPECT_GE(event.ns, header.startNs);
            EXPECT_LE(event.ns, footer.endNs);
        }
    }
};

TEST_F(UCResidencyTest, SingleSlotWorkerFiltersNonReadyAndRecordsBothEvictionPaths)
{
    Config cfg;
    cfg.uniqueId = "residency_" + std::to_string(::getpid());
    cfg.shardSize = cfg.bufferCapacity = 4096;
    cfg.blockSize = cfg.shardSize * 2048;
    cfg.localRankSize = 1;
    cfg.loadExclusiveBufferNumber = 0;
    cfg.numaBindingEnabled = false;
    cfg.sdmaDirect = false;
    Buffer scheduler;
    ASSERT_TRUE(scheduler.Setup(cfg).Success());
    EXPECT_NE(::access(path_.c_str(), F_OK), 0);
    Detail::BlockId key{};
    key[0] = std::byte{42};
    {
        cfg.deviceId = 0;
        Buffer worker;
        ASSERT_TRUE(worker.Setup(cfg).Success());
        ASSERT_EQ(worker.BucketCount(), 1024);
        worker.Prealloc(key, 5);
        auto acquire = [&](size_t offset, bool overwrite = false) {
            return worker.Get(key, offset, false, kInvalid, std::chrono::milliseconds(100),
                              overwrite);
        };
        acquire(4).Value().MarkFailed();
        acquire(4).Value().MarkReady();
        EXPECT_TRUE(worker.Exist(key, 4));
        EXPECT_FALSE(acquire(4).Value().Owner());
        acquire(4, true).Value().MarkReady();
        // With the power-of-two shard hash, +bucketCount keeps the same bucket.
        acquire(1028).Value().MarkReady();
        worker.Prealloc(key, 7);
        EXPECT_FALSE(worker.Exist(key, 1028));
        acquire(7).Value().MarkReady();
    }
    std::vector<ResidencyEvent> events(7);
    CheckTrace(events);
    const uint16_t shards[] = {4, 4, 4, 4, 1028, 1028, 7};
    for (size_t i = 0; i < events.size(); ++i) {
        EXPECT_EQ(events[i].slot, 0);
        EXPECT_EQ(events[i].key[0], 42);
        EXPECT_EQ(events[i].shard, shards[i]);
        EXPECT_EQ(events[i].type, i % 2 + 1);
        if (i % 2 == 0) { EXPECT_EQ(events[i].reason, ResidencyReason::None); }
    }
    EXPECT_EQ(events[1].reason, ResidencyReason::Overwrite);
    EXPECT_EQ(events[3].reason, ResidencyReason::Replace);
    EXPECT_EQ(events[5].reason, ResidencyReason::Replace);
}

TEST_F(UCResidencyTest, FlushesBeforeStopAndRejectsAnExistingFile)
{
    ResidencyProbe probe;
    ASSERT_TRUE(probe.Start(path_.c_str(), 0, 1, 1));
    ResidencyProbe other;
    EXPECT_FALSE(other.Start(path_.c_str(), 0, 1, 1));
    std::atomic<size_t> key[3]{1, 0, 0};
    probe.Emit(0, key, ResidencyReason::None);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    const std::streamoff expected = sizeof(ResidencyHeader) + sizeof(ResidencyEvent);
    while (std::chrono::steady_clock::now() < deadline) {
        std::ifstream f(path_, std::ios::binary | std::ios::ate);
        if (f.tellg() == std::streampos(expected)) { break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::ifstream visible(path_, std::ios::binary | std::ios::ate);
    EXPECT_EQ(visible.tellg(), std::streampos(expected));
    probe.Stop();
    std::vector<ResidencyEvent> events(1);
    CheckTrace(events);
}

TEST_F(UCResidencyTest, DrainsExitedProducersAndCountsOutOfRangeEvents)
{
    ResidencyProbe probe;
    ASSERT_TRUE(probe.Start(path_.c_str(), 0, 4, 1));
    std::vector<std::thread> threads;
    for (size_t i = 0; i < 4; ++i) {
        threads.emplace_back([&probe, i] {
            std::atomic<size_t> key[3]{i, 0, 0};
            for (size_t j = 0; j < 1000; ++j) {
                probe.Emit(i, key, ResidencyReason::None);
                probe.Emit(i, key, ResidencyReason::Replace);
            }
            probe.Emit(4, key, ResidencyReason::None);
        });
    }
    for (auto& thread : threads) { thread.join(); }
    probe.Stop();
    std::vector<ResidencyEvent> events(8000);
    CheckTrace(events, 4);
    for (const auto& event : events) { EXPECT_EQ(event.slot, event.key[0]); }
}

}  // namespace
}  // namespace UC::Cache2
