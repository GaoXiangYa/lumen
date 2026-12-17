#include "benchmark.hpp"

#include <lumen/sampler.hpp>

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace lumen::bench {
namespace {
using Clock = std::chrono::steady_clock;

auto ms(Clock::duration elapsed) -> double {
    return std::chrono::duration<double, std::milli>{elapsed}.count();
}

auto measure(CpuSequence& sequence, std::span<const TokenId> prompt, const Options& options,
             std::vector<TokenId>& output) -> Sample {
    sequence.reset();
    output.clear();
    Sample sample;
    auto* profile = options.profile ? &sample.profile : nullptr;
    const auto start = Clock::now();
    for (auto token : prompt) {
        sequence.step(token, profile);
    }
    const auto prefilled = Clock::now();
    sample.prefill_ms = sample.total_ms = ms(prefilled - start);

    // Fixed work even when the greedy choice is EOS. Only feed a token back
    // if a subsequent prediction needs it, as in Engine::generate.
    for (std::size_t i = 0; i < options.generate; ++i) {
        if (i != 0) {
            const auto before = Clock::now();
            sequence.step(output.back(), profile);
            sample.decode_forward_ms += ms(Clock::now() - before);
        }
        const auto before = Clock::now();
        const auto logits = sequence.logits();
        const auto projected = Clock::now();
        output.push_back(greedy_sample(logits));
        const auto emitted = Clock::now();
        sample.logits_ms += ms(projected - before);
        sample.sampling_ms += ms(emitted - projected);
        sample.total_ms = ms(emitted - start);
        if (i == 0) {
            sample.ttft_ms = sample.total_ms;
        }
    }
    return sample;
}
} // namespace

auto summarize(const Options& options, std::span<const Sample> runs) -> std::vector<Metric> {
    if (runs.empty()) {
        throw std::invalid_argument("no measured runs");
    }
    std::vector<Metric> metrics;
    const auto add = [&](std::string_view name, auto value) {
        // Welford's algorithm. Compute derived rates per run before aggregating.
        double mean = 0, m2 = 0, count = 0;
        for (const auto& sample : runs) {
            const double x = value(sample);
            if (!std::isfinite(x)) {
                throw std::runtime_error("timer resolution too low, increase the token count");
            }
            const double delta = x - mean;
            mean += delta / ++count;
            m2 += delta * (x - mean);
        }
        metrics.push_back({name, mean, count > 1 ? std::sqrt(m2 / (count - 1)) : 0});
    };
    add("prefill_ms", [](const Sample& s) { return s.prefill_ms; });
    add("prefill_tokens_per_s", [&](const Sample& s) {
        return 1000.0 * static_cast<double>(options.prompt) / s.prefill_ms;
    });
    if (options.generate > 0) {
        add("ttft_ms", [](const Sample& s) { return s.ttft_ms; });
    }
    if (options.generate > 1) {
        const double intervals = static_cast<double>(options.generate - 1);
        const auto decode = [](const Sample& s) { return s.total_ms - s.ttft_ms; };
        add("decode_ms", decode);
        add("decode_tokens_per_s", [&](const Sample& s) { return 1000.0 * intervals / decode(s); });
        add("tpot_ms", [&](const Sample& s) { return decode(s) / intervals; });
        add("decode_forward_ms", [](const Sample& s) { return s.decode_forward_ms; });
    }
    if (options.generate > 0) {
        add("logits_ms", [](const Sample& s) { return s.logits_ms; });
        add("sampling_ms", [](const Sample& s) { return s.sampling_ms; });
    }
    add("total_ms", [](const Sample& s) { return s.total_ms; });
    if (options.profile) {
        add("embedding_ms", [](const Sample& s) { return s.profile.embedding.count(); });
        add("attention_projections_ms",
            [](const Sample& s) { return s.profile.attention_projections.count(); });
        add("delta_net_ms", [](const Sample& s) { return s.profile.delta_net.count(); });
        add("full_attention_ms", [](const Sample& s) { return s.profile.full_attention.count(); });
        add("ffn_ms", [](const Sample& s) { return s.profile.ffn.count(); });
    }
    return metrics;
}

auto run(const std::filesystem::path& path, const Options& options) -> Report {
    if (!options.prompt || !options.repeats) {
        throw std::invalid_argument("prompt length and repetitions must be positive");
    }
    const auto start = Clock::now();
    CpuModel model{path, options.threads};
    if (options.prompt > model.max_context() ||
        options.generate > model.max_context() - options.prompt) {
        throw std::length_error("prompt plus generation exceeds context limit " +
                                std::to_string(model.max_context()));
    }
    auto sequence = model.start_sequence(); // Materializes the full decoder and output norm.
    const auto load_ms = ms(Clock::now() - start);
    std::vector<TokenId> prompt(options.prompt);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<TokenId>(i % model.vocab_size());
    }
    std::vector<TokenId> output;
    output.reserve(options.generate);
    for (std::size_t i = 0; i < options.warmup; ++i) {
        measure(sequence, prompt, options, output);
    }
    std::vector<Sample> runs;
    std::vector<TokenId> reference;
    for (std::size_t i = 0; i < options.repeats; ++i) {
        runs.push_back(measure(sequence, prompt, options, output));
        if (i == 0) {
            reference = output;
        } else if (reference != output) {
            throw std::runtime_error("non-reproducible greedy output between repetitions");
        }
    }
    return {sequence.layer_count(), load_ms, std::move(reference), summarize(options, runs)};
}
} // namespace lumen::bench
