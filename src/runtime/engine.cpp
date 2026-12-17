#include <lumen/engine.hpp>

#include "request_sampler.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace lumen {

Engine::Engine(std::unique_ptr<Backend> backend) : backend_{std::move(backend)} {
    if (!backend_) {
        throw std::invalid_argument("engine requires a backend");
    }
    info_ = backend_->info();
    if (info_.name.empty() || !info_.max_context || !info_.vocab_size ||
        info_.vocab_size - 1 > std::numeric_limits<TokenId>::max() ||
        (info_.eos_id && *info_.eos_id >= info_.vocab_size)) {
        throw std::invalid_argument("invalid backend metadata");
    }
}

auto Engine::generate(std::span<const TokenId> prompt,
                      const GenerationOptions& options) -> GenerationResult {
    const auto context = options.context.value_or(info_.max_context);
    if (context == 0 || context > info_.max_context) {
        throw std::invalid_argument("context: expected 1.." + std::to_string(info_.max_context) +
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
        if (id >= info_.vocab_size) {
            throw std::out_of_range("token ID " + std::to_string(id) + " outside vocabulary");
        }
    }

    RequestSampler sampler{options.sampling, prompt};
    const auto remaining = context - prompt.size();
    const auto limit = std::min(options.max_new_tokens, remaining);
    const auto reason =
        options.max_new_tokens <= remaining ? StopReason::max_new_tokens : StopReason::context;
    GenerationResult result{{}, reason, 0};
    if (!limit) {
        return result;
    }

    const auto cancelled = [&] {
        if (options.should_stop && options.should_stop()) {
            result.stop_reason = StopReason::cancelled;
            return true;
        }
        return false;
    };
    if (cancelled()) {
        return result;
    }
    auto sequence = backend_->create_sequence();
    if (!sequence || sequence->position() != 0) {
        throw std::runtime_error(info_.name + ": expected a fresh sequence");
    }
    // Preserve token-level cancellation for interactive users. Otherwise the
    // backend can process the whole prompt with its own prefill implementation.
    if (options.should_stop) {
        for (const auto id : prompt) {
            if (cancelled()) {
                result.position = sequence->position();
                return result;
            }
            sequence->step(id);
        }
    } else {
        sequence->prefill(prompt);
    }

    // The last prompt position predicts the first new token. Only feed a
    // sampled token back when another prediction is actually needed.
    while (!cancelled()) {
        const auto position = prompt.size() + result.tokens.size();
        if (sequence->position() != position) {
            throw std::runtime_error(info_.name + ": unexpected sequence position");
        }
        const auto logits = sequence->logits();
        if (logits.size() != info_.vocab_size) {
            throw std::runtime_error(info_.name + ": logits size does not match vocabulary");
        }
        if (cancelled()) {
            break;
        }
        const auto id = sampler.sample(logits);
        if (options.on_logits) {
            options.on_logits(position, logits);
        }
        if (id == info_.eos_id) {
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
        sequence->step(id);
    }
    result.position = sequence->position();
    return result;
}

} // namespace lumen
