#include <lumen/engine.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lumen {

auto greedy_sample(std::span<const float> logits) -> TokenId {
    if (logits.empty()) {
        throw std::invalid_argument("cannot sample empty logits");
    }
    if (logits.size() - 1 > std::numeric_limits<TokenId>::max()) {
        throw std::length_error("vocabulary exceeds token ID range");
    }
    std::size_t best = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("non-finite logit at token ID " + std::to_string(i));
        }
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return static_cast<TokenId>(best);
}

auto Engine::generate(std::span<const TokenId> prompt,
                      const GenerationOptions& options) -> GenerationResult {
    const auto context = options.context.value_or(model_.max_context());
    if (context == 0 || context > model_.max_context()) {
        throw std::invalid_argument("context: expected 1.." + std::to_string(model_.max_context()) +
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
        if (id >= model_.vocab_size()) {
            throw std::out_of_range("token ID " + std::to_string(id) + " outside vocabulary");
        }
    }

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
    auto sequence = model_.start_sequence();
    for (const auto id : prompt) {
        if (cancelled()) {
            result.position = sequence.position();
            return result;
        }
        sequence.step(id);
    }

    // The last prompt position predicts the first new token. Only feed a
    // sampled token back when another prediction is actually needed.
    while (!cancelled()) {
        const auto logits = sequence.logits();
        if (cancelled()) {
            break;
        }
        const auto id = greedy_sample(logits);
        if (options.on_logits) {
            options.on_logits(sequence.position(), logits);
        }
        if (id == model_.eos_id()) {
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
        sequence.step(id);
    }
    result.position = sequence.position();
    return result;
}

} // namespace lumen
