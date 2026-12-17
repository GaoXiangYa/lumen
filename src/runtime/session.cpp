#include <lumen/engine.hpp>

#include "request_sampler.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace lumen {

struct Session::Impl {
    // Destroy the sequence before releasing its backend, even if the Engine is gone.
    std::shared_ptr<Backend> backend;
    BackendInfo info;
    std::unique_ptr<BackendSequence> sequence;
    std::vector<TokenId> prefix;
    bool running = false;

    Impl(std::shared_ptr<Backend> owner, const BackendInfo& metadata)
        : backend{std::move(owner)}, info{metadata} {}

    void discard() noexcept {
        sequence.reset();
        prefix.clear();
    }

    void check_position() const {
        if (!sequence || sequence->position() != prefix.size()) {
            throw std::runtime_error(info.name + ": unexpected sequence position");
        }
    }

    void prepare(std::span<const TokenId> prompt) {
        if (!sequence) {
            sequence = backend->create_sequence();
        } else if (prompt.size() < prefix.size() ||
                   !std::ranges::equal(prefix, prompt.first(prefix.size()))) {
            // KV alone could be truncated, but the convolution and recurrent
            // state cannot be rewound. Replay all layers from the same origin.
            sequence->reset();
            prefix.clear();
        }
        check_position();
    }

    void step(TokenId id) {
        sequence->step(id);
        prefix.push_back(id);
        check_position();
    }

    void run(std::span<const TokenId> prompt, const GenerationOptions& options,
             RequestSampler& sampler, std::size_t limit, GenerationResult& result) {
        const auto cancelled = [&] {
            if (options.should_stop && options.should_stop()) {
                result.stop_reason = StopReason::cancelled;
                return true;
            }
            return false;
        };
        if (cancelled()) {
            return;
        }
        prepare(prompt);
        result.reused_tokens = prefix.size();
        const auto suffix = prompt.subspan(prefix.size());
        if (options.should_stop) {
            for (const auto id : suffix) {
                if (cancelled()) {
                    result.position = prefix.size();
                    return;
                }
                step(id);
            }
        } else if (!suffix.empty()) {
            sequence->prefill(suffix);
            prefix.insert(prefix.end(), suffix.begin(), suffix.end());
            check_position();
        }

        while (!cancelled()) {
            const auto logits = sequence->logits();
            check_position();
            if (logits.size() != info.vocab_size) {
                throw std::runtime_error(info.name + ": logits size does not match vocabulary");
            }
            if (cancelled()) {
                break;
            }
            const auto id = sampler.sample(logits);
            if (options.on_logits) {
                options.on_logits(prefix.size(), logits);
            }
            if (id == info.eos_id) {
                result.stop_reason = StopReason::eos;
                break;
            }
            result.tokens.push_back(id);
            if (options.on_token) {
                options.on_token(id);
            }
            if (result.tokens.size() == limit || cancelled()) {
                break;
            }
            // An emitted ID enters the reusable prefix only after a forward pass.
            step(id);
        }
        result.position = prefix.size();
    }
};

Session::Session(std::shared_ptr<Backend> backend, const BackendInfo& info)
    : impl_{std::make_unique<Impl>(std::move(backend), info)} {}
Session::~Session() = default;
Session::Session(Session&&) noexcept = default;
auto Session::operator=(Session&&) noexcept -> Session& = default;

auto Session::position() const noexcept -> std::size_t { return impl_->prefix.size(); }

void Session::reset() {
    if (impl_->running) {
        throw std::logic_error("cannot reset a running session");
    }
    impl_->discard();
}

auto Session::generate(std::span<const TokenId> prompt,
                       const GenerationOptions& options) -> GenerationResult {
    if (impl_->running) {
        throw std::logic_error("session is already generating");
    }
    const auto& info = impl_->info;
    const auto context = options.context.value_or(info.max_context);
    if (context == 0 || context > info.max_context) {
        throw std::invalid_argument("context: expected 1.." + std::to_string(info.max_context) +
                                    ", got " + std::to_string(context));
    }
    if (prompt.empty()) {
        throw std::invalid_argument("generate needs at least one prompt token");
    }
    if (prompt.size() > context) {
        throw std::length_error("prompt exceeds context limit " + std::to_string(context) +
                                ", got " + std::to_string(prompt.size()) + " tokens");
    }
    for (const auto id : prompt) {
        if (id >= info.vocab_size) {
            throw std::out_of_range("token ID " + std::to_string(id) + " outside vocabulary");
        }
    }

    // Sample from the complete history even when only a suffix needs prefill.
    RequestSampler sampler{options.sampling, prompt};
    const auto remaining = context - prompt.size();
    const auto limit = std::min(options.max_new_tokens, remaining);
    const auto reason =
        options.max_new_tokens <= remaining ? StopReason::max_new_tokens : StopReason::context;
    GenerationResult result{{}, reason, 0};
    if (!limit) {
        return result;
    }

    // Validation above leaves an existing prefix intact. Once computation starts,
    // any failure or cancellation invalidates the whole turn, including its caches.
    impl_->running = true;
    try {
        impl_->run(prompt, options, sampler, limit, result);
    } catch (...) {
        impl_->running = false;
        impl_->discard();
        throw;
    }
    impl_->running = false;
    if (result.stop_reason == StopReason::cancelled) {
        impl_->discard();
    }
    return result;
}

} // namespace lumen
