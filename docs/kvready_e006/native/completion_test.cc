// CPU simulation of the production DumpQueue. Uses existing UCM dependencies.
#include <chrono>
#include <future>
#include <iostream>
#include <vector>
#include "dump_queue.h"

class Backend final : public UC::StoreV1 {
public:
    std::promise<void> entered;
    std::promise<void> release;
    std::future<void> released = release.get_future();
    UC::Status result;
    explicit Backend(UC::Status value) : result(value) {}
    UC::Status Setup(const UC::Detail::Dictionary&) override { return UC::Status::OK(); }
    std::string Readme() const override { return "CPU completion test"; }
    UC::Expected<std::vector<uint8_t>> Lookup(const UC::Detail::BlockId*, size_t n) override
    { return std::vector<uint8_t>(n, 0); }
    UC::Expected<ssize_t> LookupOnPrefix(const UC::Detail::BlockId*, size_t) override
    { return ssize_t(-1); }
    void Prefetch(const UC::Detail::BlockId*, size_t) override {}
    UC::Expected<UC::Detail::TaskHandle> Load(UC::Detail::TaskDesc) override
    { return UC::Status::Error(); }
    UC::Expected<UC::Detail::TaskHandle> Dump(UC::Detail::TaskDesc) override
    { return UC::Detail::TaskHandle(1); }
    UC::Expected<bool> Check(UC::Detail::TaskHandle) override { return false; }
    UC::Status Wait(UC::Detail::TaskHandle) override
    { entered.set_value(); released.wait(); return result; }
};

bool CheckCompletion(bool failure)
{
    using namespace UC::CacheStore;
    Backend backend(failure ? UC::Status::Error() : UC::Status::OK());
    auto entered = backend.entered.get_future();
    UC::HashSet<UC::Detail::TaskHandle> failures;
    Config config;
    config.storeBackend = &backend;
    config.waitBackend = true;
    config.tensorSizes = {32768};
    config.shardSize = config.blockSize = 32768;
    config.bufferCapacity = 32768 * 128;
    config.loadExclusiveBufferNumber = 4;
    config.deviceId = 0;
    config.shareBufferEnable = false;
    TransBuffer buffer;
    if (buffer.Setup(config).Failure()) { return false; }
    std::vector<unsigned char> bytes(config.blockSize, 17);
    DumpQueue queue;
    if (queue.Setup(config, &failures, &buffer).Failure()) { return false; }
    UC::Detail::BlockId id{};
    UC::Detail::TaskDesc desc{{id, 0, {bytes.data()}}};
    auto task = std::make_shared<TransTask>(TransTask::Type::DUMP, desc);
    auto waiter = std::make_shared<UC::Latch>();
    queue.Submit(task, waiter);
    auto reached = entered.wait_for(std::chrono::seconds(2));
    bool premature = waiter->Check();
    backend.release.set_value();
    bool completed = waiter->WaitForDuration(2000);
    return reached == std::future_status::ready && !premature && completed &&
           failures.Contains(task->id) == failure;
}

int main()
{
    if (!CheckCompletion(false) || !CheckCompletion(true)) {
        std::cerr << "E006 CPU completion check requires attention\n";
        return 1;
    }
    std::cout << "CPU_COMPLETION_OK success_and_failure=2\n";
    return 0;
}
