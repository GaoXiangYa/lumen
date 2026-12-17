#pragma once

#include "turn.hpp"
#include <list>

namespace lumen::runtime {

class Scheduler {
  public:
    Scheduler(std::shared_ptr<Backend> backend, const BackendInfo& info, SchedulerOptions options);
    auto options() const noexcept -> SchedulerOptions { return options_; }
    auto submit(std::span<const TokenId> prompt, const GenerationOptions& options) -> RequestId;
    auto cancel(RequestId id) -> bool;
    bool pending() const noexcept {
        return !active_.empty() || !waiting_.empty() || !completed_.empty();
    }
    auto step() -> std::vector<RequestOutput>;
    // Guard the public queue even while a blocking call drives a private batch.
    class Drive {
      public:
        explicit Drive(Scheduler& scheduler) : scheduler_{scheduler} {
            scheduler_.require_idle();
            scheduler_.running_ = true;
        }
        Drive(const Drive&) = delete;
        auto operator=(const Drive&) -> Drive& = delete;
        ~Drive() { scheduler_.running_ = false; }

      private:
        Scheduler& scheduler_;
    };

  private:
    void require_idle() const;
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
    SchedulerOptions options_;
    std::list<Request> waiting_, active_;
    std::vector<RequestOutput> completed_;

    RequestId next_ = 1;
    bool running_ = false;
};

} // namespace lumen::runtime
