#include "turn.hpp"

#include <algorithm>
#include <stdexcept>

namespace lumen::runtime {

Turn::Turn(SequenceState& state, const BackendInfo& info, std::span<const TokenId> prompt,
           const GenerationOptions& options)
    : state_{state}, info_{info}, prompt_{prompt}, options_{options},
      sampler_{options.sampling, prompt} {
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

    const auto remaining = context - prompt.size();
    limit_ = std::min(options.max_new_tokens, remaining);
    result.stop_reason =
        options.max_new_tokens <= remaining ? StopReason::max_new_tokens : StopReason::context;
    done_ = limit_ == 0;
}

void Turn::check_position() const {
    if (!state_.sequence || state_.sequence->position() != state_.prefix.size())
        throw std::runtime_error(info_.name + ": unexpected sequence position");
}

void Turn::prepare(Backend& backend) {
    auto& [sequence, prefix] = state_;
    if (!sequence) {
        sequence = backend.create_sequence();
    } else if (prompt_.size() < prefix.size() ||
               !std::ranges::equal(prefix, prompt_.first(prefix.size()))) {
        // Neither the convolution nor the recurrent matrix can be rewound.
        sequence->reset();
        prefix.clear();
    }
    check_position();
    if (prefix.empty() && sequence->checkpoint_interval()) {
        const auto restored = sequence->restore_prefix(prompt_);
        if (restored > prompt_.size() || restored % sequence->checkpoint_interval())
            throw std::runtime_error("invalid restored prefix length");
        const auto ids = prompt_.first(restored);
        prefix.assign(ids.begin(), ids.end());
        check_position();
    }
    result.position = result.reused_tokens = prefix.size();
    started_ = true;
}

void Turn::cancel() {
    if (!done_) {
        result.stop_reason = StopReason::cancelled;
        done_ = true;
    }
}

bool Turn::cancelled() {
    if (options_.should_stop && options_.should_stop())
        cancel();
    return done_;
}

auto Turn::begin_decode() -> std::optional<DecodeInput> {
    if (!decoding() || cancelled())
        return std::nullopt;
    state_.sequence->prepare_decode();
    return DecodeInput{*state_.sequence, result.tokens.back()};
}

void Turn::finish_decode() {
    state_.prefix.push_back(result.tokens.back());
    check_position();
    result.position = state_.prefix.size();
    sample();
}

void Turn::advance(Backend& backend, std::size_t budget) {
    if (done_ || !budget)
        return;
    if (decoding()) {
        if (const auto row = begin_decode()) {
            row->sequence.step(row->token);
            finish_decode();
        }
        return;
    }
    if (cancelled())
        return;
    if (!started_)
        prepare(backend);
    auto& [sequence, prefix] = state_;
    const auto interval = sequence->checkpoint_interval();
    while (budget && prefix.size() < prompt_.size()) {
        auto n = std::min(budget, prompt_.size() - prefix.size());
        if (interval)
            n = std::min(n, interval - prefix.size() % interval);
        if (options_.should_stop) {
            if (cancelled())
                return;
            n = 1;
            sequence->step(prompt_[prefix.size()]);
        } else {
            sequence->prefill(prompt_.subspan(prefix.size(), n));
        }
        const auto block = prompt_.subspan(prefix.size(), n);
        prefix.insert(prefix.end(), block.begin(), block.end());
        budget -= n;
        result.position = prefix.size();
        check_position();
        if (interval && prefix.size() % interval == 0)
            sequence->save_prefix(prefix);
    }
    // Finishing prefill already produces the first distribution. Do not
    // forward the final prompt token again on the first decode iteration.
    if (prefix.size() >= prompt_.size())
        sample();
}

void Turn::sample() {
    if (cancelled())
        return;
    const auto logits = state_.sequence->logits();
    check_position();
    if (logits.size() != info_.vocab_size)
        throw std::runtime_error(info_.name + ": logits size does not match vocabulary");
    if (cancelled())
        return;
    const auto id = sampler_.sample(logits);
    if (options_.on_logits)
        options_.on_logits(result.position, logits);
    if (id == info_.eos_id) {
        result.stop_reason = StopReason::eos;
        done_ = true;
        return;
    }
    result.tokens.push_back(id);
    if (options_.on_token)
        options_.on_token(id);
    done_ = result.tokens.size() == limit_;
}

} // namespace lumen::runtime
