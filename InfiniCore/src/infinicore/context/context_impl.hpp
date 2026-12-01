#pragma once
#include "infinicore/context/context.hpp"
#include "runtime/runtime.hpp"

#include <array>
#include <deque>
#include <mutex>

namespace infinicore {
class ContextImpl {
private:
    struct RuntimeSlot {
        std::once_flag initialized;
        std::unique_ptr<Runtime> runtime;
    };

    std::array<std::deque<RuntimeSlot>, size_t(Device::Type::COUNT)> runtime_table_;
    Runtime *default_runtime_ = nullptr;

    Runtime *getOrCreateRuntime(Device device);
    // Active runtime for current thread. Can use "static thread local" because context is a process singleton.
    static thread_local Runtime *current_runtime_;

protected:
    ContextImpl();

public:
    Runtime *getCurrentRuntime();

    void setDevice(Device);

    size_t getDeviceCount(Device::Type type);

    static ContextImpl &singleton();

    friend class Runtime;
};
} // namespace infinicore
