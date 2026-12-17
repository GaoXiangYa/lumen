#include <lumen/sampler.hpp>

#include "request_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace lumen {
namespace {
void check_vocabulary(std::span<const float> logits) {
    if (logits.empty()) {
        throw std::invalid_argument("cannot sample empty logits");
    }
    if (logits.size() - 1 > std::numeric_limits<TokenId>::max()) {
        throw std::length_error("vocabulary exceeds token ID range");
    }
}

auto checked_score(float score, std::size_t id) -> float {
    if (!std::isfinite(score)) {
        throw std::runtime_error("non-finite logit at token ID " + std::to_string(id));
    }
    return score;
}

auto recent(std::span<const TokenId> history, std::size_t limit) -> std::span<const TokenId> {
    return limit && history.size() > limit ? history.last(limit) : history;
}

struct RankedToken {
    TokenId id;
    double score;
};
} // namespace

void SamplingOptions::validate() const {
    if (!std::isfinite(temperature) || temperature < 0) {
        throw std::invalid_argument("temperature must be finite and nonnegative");
    }
    if (!(top_p > 0 && top_p <= 1)) {
        throw std::invalid_argument("top-p must be in (0, 1]");
    }
    if (!(min_p >= 0 && min_p <= 1)) {
        throw std::invalid_argument("min-p must be in [0, 1]");
    }
    if (!std::isfinite(repeat_penalty) || repeat_penalty <= 0) {
        throw std::invalid_argument("repeat-penalty must be finite and positive");
    }
}

auto greedy_sample(std::span<const float> logits) -> TokenId {
    check_vocabulary(logits);
    std::size_t best = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (checked_score(logits[i], i) > logits[best]) {
            best = i;
        }
    }
    return static_cast<TokenId>(best);
}

auto sampling_distribution(std::span<const float> logits, const SamplingOptions& options,
                           std::span<const TokenId> history) -> std::vector<Candidate> {
    options.validate();
    if (options.temperature == 0 && options.repeat_penalty == 1) {
        return {{greedy_sample(logits), 1}};
    }

    check_vocabulary(logits);
    std::vector<RankedToken> ranked;
    ranked.reserve(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        ranked.push_back({static_cast<TokenId>(i), checked_score(logits[i], i)});
    }
    if (options.repeat_penalty != 1) {
        for (const auto id : recent(history, options.repeat_last_n)) {
            if (id >= logits.size()) {
                throw std::out_of_range("history token ID " + std::to_string(id) +
                                        " outside vocabulary");
            }
            // Always read the original score. Repeated IDs then receive the
            // same adjustment once, and diagnostics can still read raw logits.
            const double score = logits[id];
            ranked[id].score =
                score < 0 ? score * options.repeat_penalty : score / options.repeat_penalty;
        }
    }
    if (options.temperature == 0) {
        const auto best = std::ranges::max_element(ranked, {}, &RankedToken::score);
        return {{best->id, 1}};
    }

    const auto higher = [](RankedToken a, RankedToken b) {
        return a.score == b.score ? a.id < b.id : a.score > b.score;
    };
    if (options.top_k && options.top_k < ranked.size()) {
        const auto end = ranked.begin() + static_cast<std::ptrdiff_t>(options.top_k);
        std::partial_sort(ranked.begin(), end, ranked.end(), higher);
        ranked.resize(options.top_k);
    } else {
        std::ranges::sort(ranked, higher);
    }

    // Subtract in double before scaling. Even at tiny temperatures the best
    // weight stays exactly one and the denominator cannot vanish.
    const auto maximum = ranked.front().score;
    std::vector<Candidate> candidates;
    candidates.reserve(ranked.size());
    double total = 0;
    for (const auto& token : ranked) {
        const auto weight = std::exp((token.score - maximum) / options.temperature);
        // The largest weight is one, so the ratio to it is already available.
        if (weight < options.min_p) {
            break;
        }
        candidates.push_back({token.id, weight});
        total += weight;
    }

    // Compare unnormalized mass so only the retained prefix needs normalization.
    if (options.top_p < 1) {
        const auto target = options.top_p * total;
        double prefix = 0;
        std::size_t count = 0;
        do {
            prefix += candidates[count++].probability;
        } while (prefix < target && count < candidates.size());
        candidates.resize(count);
        total = prefix;
    }
    for (auto& candidate : candidates) {
        candidate.probability /= total;
    }
    return candidates;
}

RequestSampler::RequestSampler(const SamplingOptions& options, std::span<const TokenId> prompt)
    : options_{options} {
    options_.validate();
    if (options_.repeat_penalty != 1) {
        const auto tail = recent(prompt, options_.repeat_last_n);
        history_.assign(tail.begin(), tail.end());
    }
}

void RequestSampler::remember(TokenId id) {
    // The penalty depends on membership, not order. Overwrite the oldest ID
    // without shifting the window after every token.
    const auto limit = options_.repeat_last_n;
    if (limit && history_.size() == limit) {
        history_[oldest_] = id;
        oldest_ = (oldest_ + 1) % limit;
    } else {
        history_.push_back(id);
    }
}

auto RequestSampler::sample(std::span<const float> logits) -> TokenId {
    if (options_.temperature == 0 && options_.repeat_penalty == 1) {
        return greedy_sample(logits);
    }

    const auto candidates = sampling_distribution(logits, options_, history_);
    const auto id = options_.temperature == 0 ? candidates.front().id : draw(candidates);
    if (options_.repeat_penalty != 1) {
        remember(id);
    }
    return id;
}

auto RequestSampler::draw(std::span<const Candidate> candidates) -> TokenId {
    if (!random_) {
        random_.emplace(options_.seed ? *options_.seed : std::random_device{}());
    }
    // Map the high 53 bits to [0, 1). This fixes the draw convention across
    // standard libraries and uses exactly one engine output per decision.
    const auto draw = static_cast<double>((*random_)() >> 11) * 0x1.0p-53;
    double cumulative = 0;
    TokenId last_positive = candidates.front().id;
    for (const auto& candidate : candidates) {
        if (candidate.probability > 0) {
            last_positive = candidate.id;
        }
        cumulative += candidate.probability;
        if (draw < cumulative) {
            return candidate.id;
        }
    }
    // Roundoff can leave the sum just below one. Never select a zero-mass tail.
    return last_positive;
}

} // namespace lumen
