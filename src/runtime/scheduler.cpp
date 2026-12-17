#include "scheduler.hpp"

#include <algorithm>
#include <stdexcept>

namespace lumen::runtime {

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
    active_.emplace_back(next_, prompt, options, info_);
    return next_++;
}

bool Scheduler::cancel(RequestId id) {
    require_idle();
    auto it = std::ranges::find(active_, id, &Request::id);
    if (it == active_.end() || it->turn.done())
        return false;
    it->turn.cancel();
    return true;
}

auto Scheduler::step() -> std::vector<RequestOutput> {
    require_idle();
    std::vector<RequestOutput> events;
    events.reserve(active_.size());
    running_ = true;
    for (auto it = active_.begin(); it != active_.end();) {
        auto& turn = it->turn;
        auto& out = events.emplace_back();
        out.id = it->id;
        out.phase = turn.decoding() ? Phase::decode : Phase::prefill;
        const auto before = turn.result.position;
        const auto emitted = turn.result.tokens.size();
        try {
            turn.advance(*backend_, it->input.prompt.size());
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
            it = active_.erase(it);
        else
            ++it;
    }
    running_ = false;
    return events;
}

} // namespace lumen::runtime
