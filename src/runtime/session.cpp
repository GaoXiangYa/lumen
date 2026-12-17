#include <lumen/engine.hpp>

#include "turn.hpp"

#include <stdexcept>
#include <utility>

namespace lumen {

struct Session::Impl {
    // Destroy the sequence before releasing its backend, even if the Engine is gone.
    std::shared_ptr<Backend> backend;
    BackendInfo info;
    runtime::SequenceState state;
    bool running = false;

    Impl(std::shared_ptr<Backend> owner, const BackendInfo& metadata)
        : backend{std::move(owner)}, info{metadata} {}
};

Session::Session(std::shared_ptr<Backend> backend, const BackendInfo& info)
    : impl_{std::make_unique<Impl>(std::move(backend), info)} {}
Session::~Session() = default;
Session::Session(Session&&) noexcept = default;
auto Session::operator=(Session&&) noexcept -> Session& = default;

auto Session::position() const noexcept -> std::size_t { return impl_->state.prefix.size(); }

void Session::reset() {
    if (impl_->running) {
        throw std::logic_error("cannot reset a running session");
    }
    impl_->state = {};
}

auto Session::generate(std::span<const TokenId> prompt,
                       const GenerationOptions& options) -> GenerationResult {
    if (impl_->running) {
        throw std::logic_error("session is already generating");
    }
    runtime::Turn turn{impl_->state, impl_->info, prompt, options};
    impl_->running = true;
    try {
        while (!turn.done())
            turn.advance(*impl_->backend, prompt.size());
    } catch (...) {
        impl_->running = false;
        impl_->state = {};
        throw;
    }
    impl_->running = false;
    if (turn.result.stop_reason == StopReason::cancelled)
        impl_->state = {};
    return std::move(turn.result);
}

} // namespace lumen
