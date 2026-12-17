#include "scheduler.hpp"

#include <algorithm>
#include <stdexcept>

namespace lumen::runtime {

Scheduler::Scheduler(std::shared_ptr<Backend> backend, const BackendInfo& info,
                     SchedulerOptions options)
    : backend_{std::move(backend)}, info_{info}, options_{options} {
    if (!options.max_sequences || !options.max_batched_tokens || !options.prefill_chunk)
        throw std::invalid_argument("scheduler limits must be positive");
}

Scheduler::Request::Request(RequestId key, std::span<const TokenId> prompt,
                            const GenerationOptions& options, const BackendInfo& info)
    : id{key}, input{{prompt.begin(), prompt.end()}, options},
      turn{state, info, input.prompt, input.options} {}

void Scheduler::require_idle() const {
    if (running_)
        throw std::logic_error("cannot modify the scheduler from a callback");
}

auto Scheduler::submit(std::span<const TokenId> prompt,
                       const GenerationOptions& options) -> RequestId {
    require_idle();
    if (!next_)
        throw std::overflow_error("request IDs exhausted");
    auto& request = waiting_.emplace_back(next_, prompt, options, info_);
    if (request.turn.done()) {
        RequestOutput event{};
        event.id = next_;
        event.stop_reason = request.turn.result.stop_reason;
        completed_.push_back(event);
        waiting_.pop_back();
    }
    return next_++;
}

bool Scheduler::cancel(RequestId id) {
    require_idle();
    for (auto* queue : {&active_, &waiting_}) {
        auto it = std::ranges::find(*queue, id, &Request::id);
        if (it == queue->end())
            continue;
        auto& event = completed_.emplace_back();
        event.id = id;
        event.phase = it->turn.decoding() ? Phase::decode : Phase::prefill;
        event.position = it->turn.result.position;
        event.stop_reason = StopReason::cancelled;
        queue->erase(it); // Release the slot now, deliver the event next round.
        return true;
    }
    return false;
}

auto Scheduler::step() -> std::vector<RequestOutput> {
    require_idle();
    while (!waiting_.empty() && active_.size() < options_.max_sequences)
        active_.splice(active_.end(), waiting_, waiting_.begin());

    // Reserve one position for each remaining request if the budget permits.
    // Rotate served requests behind skipped ones when the budget is smaller.
    auto remaining = options_.max_batched_tokens;
    const auto count = std::min(active_.size(), remaining);
    completed_.reserve(completed_.size() + count);
    std::vector<RequestOutput> events;
    events.swap(completed_);
    running_ = true;
    for (auto left = count; left; --left) {
        const auto it = active_.begin();
        auto& turn = it->turn;
        auto& out = events.emplace_back();
        out.id = it->id;
        out.phase = turn.decoding() ? Phase::decode : Phase::prefill;
        const auto before = turn.result.position;
        const auto emitted = turn.result.tokens.size();
        const auto budget = turn.decoding()
                                ? 1U
                                : std::min({options_.prefill_chunk, remaining - (left - 1),
                                            it->input.prompt.size() - before});
        remaining -= budget;
        try {
            turn.advance(*backend_, budget);
            if (turn.result.tokens.size() != emitted)
                out.token = turn.result.tokens.back();
            if (turn.done())
                out.stop_reason = turn.result.stop_reason;
        } catch (...) {
            // A broken callback or sequence must not drop another request's event.
            out.error = std::current_exception();
        }
        out.position = turn.result.position;
        out.processed = out.position - before;
        if (out.finished())
            active_.erase(it);
        else
            active_.splice(active_.end(), active_, it);
    }
    running_ = false;
    return events;
}

} // namespace lumen::runtime
