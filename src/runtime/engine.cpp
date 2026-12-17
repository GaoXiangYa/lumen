#include <lumen/engine.hpp>

#include "scheduler.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace lumen {

Engine::Engine(std::unique_ptr<Backend> backend, SchedulerOptions scheduler)
    : backend_{std::move(backend)} {
    if (!backend_) {
        throw std::invalid_argument("engine requires a backend");
    }
    info_ = backend_->info();
    if (info_.name.empty() || !info_.max_context || !info_.vocab_size ||
        info_.vocab_size - 1 > std::numeric_limits<TokenId>::max() ||
        (info_.eos_id && *info_.eos_id >= info_.vocab_size)) {
        throw std::invalid_argument("invalid backend metadata");
    }
    scheduler_ = std::make_unique<runtime::Scheduler>(backend_, info_, scheduler);
}

Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
auto Engine::operator=(Engine&&) noexcept -> Engine& = default;

auto Engine::submit(std::span<const TokenId> prompt,
                    const GenerationOptions& options) -> RequestId {
    return scheduler_->submit(prompt, options);
}

bool Engine::cancel(RequestId id) { return scheduler_->cancel(id); }
bool Engine::has_pending_requests() const noexcept { return scheduler_->pending(); }
auto Engine::step() -> std::vector<RequestOutput> { return scheduler_->step(); }

auto Engine::generate_batch(std::span<const GenerationRequest> requests)
    -> std::vector<GenerationResult> {
    const runtime::Scheduler::Drive drive{*scheduler_};
    runtime::Scheduler batch{backend_, info_, scheduler_->options()};
    std::vector<GenerationResult> results(requests.size());
    // This private queue assigns consecutive IDs starting at one.
    for (const auto& request : requests)
        batch.submit(request.prompt, request.options);
    std::exception_ptr failure;
    while (batch.pending()) {
        for (const auto& event : batch.step()) {
            auto& result = results.at(event.id - 1);
            if (event.token)
                result.tokens.push_back(*event.token);
            result.position = event.position;
            result.reused_tokens = event.reused_tokens;
            if (event.stop_reason)
                result.stop_reason = *event.stop_reason;
            if (event.error && !failure)
                failure = event.error;
        }
    }
    if (failure)
        std::rethrow_exception(failure);
    return results;
}

void Engine::clear_cache() {
    const runtime::Scheduler::Drive drive{*scheduler_};
    backend_->clear_cache();
}

auto Engine::start_session() const -> Session { return Session{backend_, info_}; }

auto Engine::generate(std::span<const TokenId> prompt,
                      const GenerationOptions& options) -> GenerationResult {
    const runtime::Scheduler::Drive drive{*scheduler_};
    return start_session().generate(prompt, options);
}

} // namespace lumen
