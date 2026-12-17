#include "evaluation.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace lumen::eval {
namespace {
void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

auto budget(const Plan& plan, const BackendInfo& info) -> std::size_t {
    require(!plan.prompt.empty() && plan.prompt.size() < plan.context &&
                plan.context <= info.max_context && plan.max_new_tokens > 0,
            "invalid prompt, context or generation limit");
    require(plan.top_k > 0 && plan.top_k <= info.vocab_size, "invalid top-k");
    for (auto id : plan.prompt) {
        require(id < info.vocab_size, "prompt ID outside vocabulary");
    }
    return std::min(plan.max_new_tokens, plan.context - plan.prompt.size());
}

auto limit_reason(const Plan& plan) -> StopReason {
    return plan.max_new_tokens <= plan.context - plan.prompt.size() ? StopReason::max_new_tokens
                                                                    : StopReason::context;
}

auto start(Backend& backend, const Plan& plan) -> std::unique_ptr<BackendSequence> {
    auto sequence = backend.create_sequence();
    require(sequence && sequence->position() == 0, "expected a fresh sequence");
    for (auto id : plan.prompt) {
        sequence->step(id);
    }
    return sequence;
}

auto rank(std::span<const float> scores, std::span<const TokenId> ids, std::size_t k,
          std::size_t vocab) -> std::pair<std::vector<TokenId>, std::vector<float>> {
    require(scores.size() >= k && scores.size() == (ids.empty() ? vocab : ids.size()),
            "incorrect score count");
    if (!ids.empty()) {
        auto sorted = std::vector<TokenId>(ids.begin(), ids.end());
        std::ranges::sort(sorted);
        require(sorted.back() < vocab && std::ranges::adjacent_find(sorted) == sorted.end(),
                "duplicate or out-of-range reference ID");
    }
    // Validate all scores before sorting, including candidates outside the top-k.
    (void)greedy_sample(scores);
    std::vector<TokenId> order(scores.size());
    std::iota(order.begin(), order.end(), 0U);
    const auto id = [&](TokenId i) { return ids.empty() ? i : ids[i]; };
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(),
                      [&](auto a, auto b) {
                          return scores[a] == scores[b] ? id(a) < id(b) : scores[a] > scores[b];
                      });
    order.resize(k);
    std::vector<float> top_scores;
    top_scores.reserve(k);
    for (auto& index : order) {
        top_scores.push_back(scores[index]);
        index = id(index);
    }
    return {std::move(order), std::move(top_scores)};
}
} // namespace

auto compare(std::span<const float> expected, std::span<const float> actual,
             Tolerance tolerance) -> Errors {
    require(!expected.empty() && actual.size() == expected.size(), "invalid comparison shape");
    require(std::isfinite(tolerance.absolute) && tolerance.absolute >= 0 &&
                std::isfinite(tolerance.relative) && tolerance.relative >= 0,
            "invalid tolerance");
    Errors errors;
    errors.count = expected.size();
    for (std::size_t i = 0; i < expected.size(); ++i) {
        require(std::isfinite(expected[i]) && std::isfinite(actual[i]), "non-finite score");
        const auto magnitude = std::abs(static_cast<double>(expected[i]));
        const auto delta = std::abs(static_cast<double>(actual[i]) - expected[i]);
        errors.max_absolute = std::max(errors.max_absolute, delta);
        errors.max_relative = std::max(errors.max_relative, delta / std::max(magnitude, 1e-8));
        if (!errors.first_bad && delta > tolerance.absolute + tolerance.relative * magnitude) {
            errors.first_bad = i;
        }
    }
    return errors;
}

auto record(Backend& backend, const Plan& plan, const LayerReader& layers) -> Reference {
    const auto info = backend.info();
    const auto limit = budget(plan, info);
    Reference ref{{}, {}, info.name, info.vocab_size, info.eos_id, plan, {}, limit_reason(plan)};
    auto sequence = start(backend, plan);
    for (std::size_t i = 0; i < limit; ++i) {
        auto scores = sequence->logits();
        require(scores.size() == info.vocab_size && sequence->position() == plan.prompt.size() + i,
                "invalid backend output");
        const auto id = greedy_sample(scores);
        ref.frames.push_back({{}, std::move(scores), layers ? layers(*sequence) : Layers{}});
        if (id == info.eos_id) {
            ref.stop = StopReason::eos;
            break;
        }
        if (i + 1 < limit) {
            sequence->step(id);
        }
    }
    return ref;
}

auto evaluate(std::unique_ptr<Backend> backend, const Reference& ref, Tolerance tolerance,
              const LayerReader& layers) -> Report {
    require(backend != nullptr, "missing backend");
    Report report;
    report.backend = backend->info();
    const auto& plan = ref.plan;
    const auto limit = budget(plan, report.backend);
    require(ref.vocab_size == report.backend.vocab_size && ref.eos == report.backend.eos_id,
            "reference vocabulary or EOS mismatch");
    require(!ref.frames.empty() && ref.frames.size() <= limit, "invalid reference length");
    auto sequence = start(*backend, plan);
    std::vector<TokenId> expected_tokens;
    auto reason = limit_reason(plan);
    for (std::size_t i = 0; i < ref.frames.size(); ++i) {
        const auto& frame = ref.frames[i];
        Decision step;
        step.position = plan.prompt.size() + i;
        std::tie(step.expected_top, step.expected_scores) =
            rank(frame.scores, frame.ids, plan.top_k, ref.vocab_size);
        const auto scores = sequence->logits();
        require(sequence->position() == step.position, "incorrect backend position");
        std::tie(step.actual_top, step.actual_scores) =
            rank(scores, {}, plan.top_k, ref.vocab_size);
        auto expected_set = step.expected_top;
        auto actual_set = step.actual_top;
        std::ranges::sort(expected_set);
        std::ranges::sort(actual_set);
        step.top_k_match = actual_set == expected_set;
        std::vector<float> sampled;
        for (auto id : frame.ids) {
            sampled.push_back(scores[id]);
        }
        step.errors = compare(frame.scores, frame.ids.empty() ? scores : sampled, tolerance);
        if (step.errors.first_bad) {
            const auto index = *step.errors.first_bad;
            step.first_bad_id = frame.ids.empty() ? static_cast<TokenId>(index) : frame.ids[index];
        }
        report.max_absolute = std::max(report.max_absolute, step.errors.max_absolute);
        report.max_relative = std::max(report.max_relative, step.errors.max_relative);
        if (!frame.hidden.empty()) {
            require(bool(layers), "reference requires layer tracing");
            const auto actual = layers(*sequence);
            require(actual.size() == frame.hidden.size(), "incorrect layer count");
            for (std::size_t layer = 0; layer < actual.size(); ++layer) {
                ++step.layers_compared;
                if (compare(frame.hidden[layer], actual[layer], tolerance).first_bad &&
                    !step.first_bad_layer) {
                    step.first_bad_layer = layer;
                }
            }
        }

        // Keep both sides on exactly the same trajectory even after a wrong prediction.
        const auto id = step.expected_top.front();
        if (!report.first_difference && (step.first_bad_id || step.first_bad_layer ||
                                         !step.top_k_match || step.actual_top.front() != id)) {
            report.first_difference = step.position;
        }
        report.steps.push_back(std::move(step));
        const bool last = i + 1 == ref.frames.size();
        if (id == ref.eos) {
            require(last, "unexpected frames after EOS");
            reason = StopReason::eos;
        } else {
            expected_tokens.push_back(id);
            if (!last) {
                sequence->step(id);
            } else {
                require(i + 1 == limit, "incomplete reference");
            }
        }
    }
    require(reason == ref.stop, "inconsistent reference stop reason");
    sequence.reset();

    // A second, free-running pass checks actual Engine stopping and token feedback.
    GenerationOptions options;
    options.max_new_tokens = plan.max_new_tokens;
    options.context = plan.context;
    report.generated = Engine{std::move(backend)}.generate(plan.prompt, options);
    report.generation_match = report.generated.tokens == expected_tokens &&
                              report.generated.stop_reason == ref.stop &&
                              report.generated.position == report.steps.back().position;
    if (!report.generation_match && !report.first_difference) {
        const auto mismatch = std::ranges::mismatch(expected_tokens, report.generated.tokens);
        const auto common = static_cast<std::size_t>(mismatch.in1 - expected_tokens.begin());
        report.first_difference =
            std::min(plan.prompt.size() + common, report.steps.back().position);
    }
    return report;
}
} // namespace lumen::eval
