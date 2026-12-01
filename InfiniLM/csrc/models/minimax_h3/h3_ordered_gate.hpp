#pragma once

#include "h3_ordered_gate_qualification.hpp"
#include "../../engine/distributed/communication_group.hpp"

#include <infinicore/device_event.hpp>
#include <infiniop/ops/h3_ordered_gate.h>

#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace infinilm::models::minimax_h3 {

class OrderedGate {
public:
    static constexpr size_t rows = 27570;
    static constexpr size_t width = 5376;

    static std::shared_ptr<OrderedGate> for_group(const engine::distributed::CommunicationGroup *group) {
        static std::mutex mutex;
        static std::map<const engine::distributed::CommunicationGroup *, std::weak_ptr<OrderedGate>> groups;
        const std::lock_guard<std::mutex> lock(mutex);
        for (auto it = groups.begin(); it != groups.end();) {
            it = it->second.expired() ? groups.erase(it) : std::next(it);
        }
        auto &entry = groups[group];
        auto state = entry.lock();
        if (!state) {
            state = std::make_shared<OrderedGate>();
            entry = state;
        }
        return state;
    }

    bool prepare(const infinicore::Device &device, infinicclComm_t comm, int rank) {
        using namespace ordered_gate_detail;
        if (rank < 0 || static_cast<size_t>(rank) >= ranks_.size()) {
            throw std::out_of_range("H3 ordered gate rank is outside the TP8 group");
        }
        auto &slot = ranks_[rank];
        if (slot.initialized) return qualified();

        infinicore::Tensor probe, pattern_table, mismatch_counts;
        std::vector<int32_t> host_counts;
        try {
            const auto status = infiniopH3PrepareOrderedGate(rank);
            if (status == INFINI_STATUS_SUCCESS) {
                slot.input_ready = std::make_unique<infinicore::DeviceEvent>(device, INFINIRT_EVENT_DISABLE_TIMING);
                slot.reads_done = std::make_unique<infinicore::DeviceEvent>(device, INFINIRT_EVENT_DISABLE_TIMING);
                probe = infinicore::Tensor::empty({count}, infinicore::DataType::BF16, device);
                pattern_table = infinicore::Tensor::empty(
                    {(rank_count + 1) * pattern_size}, infinicore::DataType::BF16, device);
                mismatch_counts = infinicore::Tensor::empty(
                    {mismatch_tiles}, infinicore::DataType::I32, device);
                host_counts.resize(mismatch_tiles);
                slot.qualified = true;
            } else {
                std::fprintf(stderr, "H3_ORDERED_GATE_PEER_ACCESS rank=%d status=%d\n", rank, int(status));
            }
        } catch (const std::exception &error) {
            constexpr auto device_bytes = count * sizeof(uint16_t)
                + (rank_count + 1) * pattern_size * sizeof(uint16_t)
                + mismatch_tiles * sizeof(int32_t);
            std::fprintf(stderr, "H3_ORDERED_GATE_SETUP rank=%d device_probe_bytes=%zu %s\n",
                         rank, size_t(device_bytes), error.what());
        }
        arrive();
        const auto can_probe = qualified();
        // Keep the vote immutable until every rank has read it.
        arrive();
        if (can_probe) {
            try {
                slot.qualified = verify_model_ring(
                    probe, pattern_table, mismatch_counts, host_counts, comm, rank);
            } catch (...) {
                fail();
                throw;
            }
        }
        slot.initialized = true;
        arrive();
        const auto enabled = qualified();
        if (rank == 0) {
            std::fprintf(stderr, "H3_ORDERED_GATE_ENABLED %d\n", enabled);
            if (!enabled) {
                for (size_t i = 0; i < ranks_.size(); ++i) {
                    if (!ranks_[i].qualified) {
                        std::fprintf(stderr, "H3_ORDERED_GATE_FALLBACK rank=%zu phase=%s\n",
                                     i, can_probe ? "rccl_qualification" : "preparation");
                    }
                }
            }
        }
        return enabled;
    }

    infinicore::Tensor apply(const infinicore::Tensor &partial, const infinicore::Tensor &residual,
                             const infinicore::Tensor &table, const infinicore::Tensor &indices,
                             int rank, size_t row_offset, size_t gate_slot) {
        using namespace infinicore;
        try {
            auto output = Tensor::empty(residual->shape(), residual->dtype(), residual->device());
            auto gate = table->narrow({{1, gate_slot * width, width}});
            auto stream = context::getStream();
            auto &slot = ranks_[rank];
            slot.partial = partial->data();
            slot.input_ready->record(stream);
            arrive();
            const void *inputs[8];
            for (size_t i = 0; i < ranks_.size(); ++i) {
                const auto &peer = ranks_[ordered_gate_detail::ring[i]];
                context::streamWaitEvent(stream, peer.input_ready->get());
                inputs[i] = peer.partial;
            }
            if (infiniopH3OrderedGate(stream, inputs, residual->data(), gate->data(), indices->data(),
                    static_cast<int32_t>(row_offset * width), output->numel(),
                    table->size(0), table->stride(0), output->data()) != INFINI_STATUS_SUCCESS) {
                throw std::runtime_error("H3 ordered BF16 gate launch failed");
            }
            slot.reads_done->record(stream);
            arrive();
            for (const auto &peer : ranks_) {
                context::streamWaitEvent(stream, peer.reads_done->get());
            }
            return output;
        } catch (...) {
            fail();
            throw;
        }
    }

    template <typename CopyRows, typename ProjectRows>
    void copy_peer_row_groups(const infinicore::Tensor &input, int rank,
                              infinirtStream_t copy_stream, CopyRows copy_rows,
                              ProjectRows project_rows) {
        using namespace infinicore;
        try {
            const auto compute = context::getStream();
            auto &slot = ranks_[rank];
            slot.partial = input->data();
            slot.input_ready->record(compute);
            arrive();
            const size_t group_size = ranks_.size() / 2;
            const size_t local_group = size_t(rank) / group_size;
            for (size_t stage = 0; stage < 2; ++stage) {
                const size_t group = stage == 0 ? local_group : 1 - local_group;
                const size_t first_peer = group * group_size;
                for (size_t lane = 0; lane < group_size; ++lane) {
                    const size_t peer = first_peer + (size_t(rank) + lane) % group_size;
                    const auto &source = ranks_[peer];
                    context::streamWaitEvent(copy_stream, source.input_ready->get());
                    copy_rows(peer, source.partial);
                }
                project_rows(stage, group);
            }
            slot.reads_done->record(copy_stream);
            arrive();
            // Keep source allocations alive until all peer copies are done.
            for (const auto &peer : ranks_) {
                context::streamWaitEvent(compute, peer.reads_done->get());
            }
        } catch (...) {
            fail();
            throw;
        }
    }

    template <typename CopyHeads>
    void pull_peer_heads(const infinicore::Tensor &heads, int rank,
                         infinirtStream_t stream, CopyHeads copy_heads) {
        using namespace infinicore;
        try {
            const auto compute = context::getStream();
            auto &slot = ranks_[rank];
            slot.partial = heads->data();
            slot.input_ready->record(compute);
            arrive();
            for (size_t lane = 0; lane < ranks_.size(); ++lane) {
                const size_t peer = (size_t(rank) + lane) % ranks_.size();
                const auto &source = ranks_[peer];
                context::streamWaitEvent(stream, source.input_ready->get());
                copy_heads(peer, source.partial, stream);
            }
            slot.reads_done->record(stream);
            arrive();
            for (const auto &peer : ranks_) {
                context::streamWaitEvent(compute, peer.reads_done->get());
            }
        } catch (...) {
            fail();
            throw;
        }
    }

private:
    struct Rank {
        std::unique_ptr<infinicore::DeviceEvent> input_ready, reads_done;
        const void *partial = nullptr;
        bool initialized = false;
        bool qualified = false;
    };
    std::array<Rank, 8> ranks_{};
    std::mutex mutex_;
    std::condition_variable ready_;
    size_t round_ = 0;
    size_t arrived_ = 0;
    bool failed_ = false;

    bool qualified() const {
        return std::all_of(ranks_.begin(), ranks_.end(), [](const Rank &rank) { return rank.qualified; });
    }

    void arrive() {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto round = round_;
        if (!failed_ && ++arrived_ == ranks_.size()) {
            arrived_ = 0;
            ++round_;
            ready_.notify_all();
        } else if (!ready_.wait_for(lock, std::chrono::seconds(15),
                                   [&] { return failed_ || round_ != round; })) {
            failed_ = true;
            ready_.notify_all();
        }
        if (failed_) throw std::runtime_error("H3 ordered BF16 gate ranks did not rendezvous");
    }

    void fail() {
        const std::lock_guard<std::mutex> lock(mutex_);
        failed_ = true;
        ready_.notify_all();
    }
};

} // namespace infinilm::models::minimax_h3
