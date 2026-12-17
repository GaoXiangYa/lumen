#pragma once

#include "turn.hpp"
#include <list>

namespace lumen::runtime {

class Scheduler {
  public:
    Scheduler(std::shared_ptr<Backend> backend, const BackendInfo& info)
        : backend_{std::move(backend)}, info_{info} {}
    auto submit(std::span<const TokenId> prompt, const GenerationOptions& options) -> RequestId;
    auto cancel(RequestId id) -> bool;
    bool pending() const noexcept { return !active_.empty(); }
    auto step() -> std::vector<RequestOutput>;
    void require_idle() const;

  private:
    // List nodes have stable addresses. The turn borrows the owned prompt,
    // callbacks and state even when the engine itself is moved.
    struct Request {
        RequestId id;
        GenerationRequest input;
        SequenceState state;
        Turn turn;
        Request(RequestId id, std::span<const TokenId> prompt, const GenerationOptions& options,
                const BackendInfo& info);
    };
    std::shared_ptr<Backend> backend_;
    BackendInfo info_;
    std::list<Request> active_;
    RequestId next_ = 1;
    bool running_ = false;
};

} // namespace lumen::runtime
