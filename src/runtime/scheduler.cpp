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
        event.reused_tokens = it->turn.result.reused_tokens;
        event.stop_reason = StopReason::cancelled;
        queue->erase(it); // Release the slot now, deliver the event next round.
        return true;
    }
    return false;
}

namespace {
struct PendingDecode {
    Turn& turn;
    RequestOutput& event;
};

void decode(Backend& backend, std::span<const DecodeInput> rows,
            std::span<PendingDecode> requests) {
    try {
        if (rows.size() == 1)
            rows.front().sequence.step(rows.front().token);
        else
            backend.decode_batch(rows);
    } catch (...) {
        // The device might have advanced only some rows. None can be retried.
        for (auto& request : requests)
            request.event.error = std::current_exception();
        return;
    }
    for (auto& [turn, event] : requests) {
        event.decode_batch_size = rows.size();
        try {
            turn.finish_decode();
        } catch (...) {
            event.error = std::current_exception();
        }
    }
}
} // namespace

auto Scheduler::step() -> std::vector<RequestOutput> {
    const Drive drive{*this};
    while (!waiting_.empty() && active_.size() < options_.max_sequences)
        active_.splice(active_.end(), waiting_, waiting_.begin());

    // Reserve one position for each remaining request if the budget permits.
    // Rotate served requests behind skipped ones when the budget is smaller.
    auto remaining = options_.max_batched_tokens;
    const auto count = std::min(active_.size(), remaining);
    std::vector<std::size_t> emitted;
    emitted.reserve(count);
    std::vector<DecodeInput> rows;
    std::vector<PendingDecode> requests;
    rows.reserve(count);
    requests.reserve(count);
    const auto offset = completed_.size();
    completed_.reserve(offset + count);
    std::vector<RequestOutput> events;
    events.swap(completed_);
    const auto capacity = options_.batch_decode ? backend_->decode_capacity() : 1U;
    auto it = active_.begin();
    for (auto left = count; left; --left, ++it) {
        auto& turn = it->turn;
        auto& out = events.emplace_back();
        out.id = it->id;
        out.phase = turn.decoding() ? Phase::decode : Phase::prefill;
        out.position = turn.result.position;
        emitted.push_back(turn.result.tokens.size());
        const auto budget = turn.decoding()
                                ? 1U
                                : std::min({options_.prefill_chunk, remaining - (left - 1),
                                            it->input.prompt.size() - out.position});
        remaining -= budget;
        try {
            if (turn.decoding() && capacity > 1) {
                if (const auto row = turn.begin_decode()) {
                    rows.push_back(*row);
                    requests.push_back({turn, out});
                }
            } else {
                turn.advance(*backend_, budget);
                if (out.phase == Phase::decode && turn.result.position > out.position)
                    out.decode_batch_size = 1;
            }
        } catch (...) {
            out.error = std::current_exception();
        }
    }

    for (std::size_t start = 0; start < rows.size();) {
        const auto n = std::min(capacity, rows.size() - start);
        decode(*backend_, std::span{rows}.subspan(start, n), std::span{requests}.subspan(start, n));
        start += n;
    }

    // Report in scheduled order even when prefill and decode ran separately.
    for (std::size_t i = 0; i < count; ++i) {
        auto& out = events[offset + i];
        auto& turn = active_.front().turn;
        out.reused_tokens = turn.result.reused_tokens;
        out.processed = turn.result.position - std::max(out.position, out.reused_tokens);
        out.position = turn.result.position;
        if (!out.error) {
            if (turn.done())
                out.stop_reason = turn.result.stop_reason;
            if (turn.result.tokens.size() > emitted[i])
                out.token = turn.result.tokens.back();
        }
        if (out.finished())
            active_.pop_front();
        else
            active_.splice(active_.end(), active_, active_.begin());
    }
    return events;
}

} // namespace lumen::runtime
