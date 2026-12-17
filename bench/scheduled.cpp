#include "scheduled.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace lumen::bench {
namespace {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;

auto ms(Time end, Time start) -> double {
    return std::chrono::duration<double, std::milli>{end - start}.count();
}

struct Timing {
    Time submitted;
    std::optional<Time> previous_token;
    bool scheduled = false;
};

struct Run {
    Sample sample;
    std::vector<std::vector<TokenId>> output;
    std::size_t widest{};
};

auto measure(Engine& engine, std::span<const GenerationRequest> inputs,
             std::vector<std::vector<RequestOutput>>* trace) -> Run {
    Run run;
    run.output.resize(inputs.size());
    std::vector<Timing> timing(inputs.size());
    auto& sample = run.sample;
    RequestId first{};
    const auto start = Clock::now();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        timing[i].submitted = Clock::now();
        const auto id = engine.submit(inputs[i].prompt, inputs[i].options);
        if (!i)
            first = id;
    }
    while (engine.has_pending_requests()) {
        const auto scheduled = Clock::now();
        auto events = engine.step();
        // The caller observes the complete round at once. Charge other rows'
        // work to token latency, not to time spent waiting for admission.
        const auto delivered = Clock::now();
        for (const auto& event : events) {
            if (event.error)
                std::rethrow_exception(event.error);
            const auto index = event.id - first;
            auto& request = timing.at(index);
            if (!request.scheduled) {
                sample.queue_ms += ms(scheduled, request.submitted);
                request.scheduled = true;
            }
            run.widest = std::max(run.widest, event.decode_batch_size);
            if (!event.token)
                continue;
            if (request.previous_token) {
                sample.itl_ms += ms(delivered, *request.previous_token);
                ++sample.intervals;
            } else {
                sample.ttft_ms += ms(delivered, request.submitted);
                ++sample.first_tokens;
            }
            request.previous_token = delivered;
            run.output[index].push_back(*event.token);
            ++sample.tokens;
        }
        if (trace)
            trace->push_back(std::move(events));
    }
    sample.total_ms = ms(Clock::now(), start);
    sample.queue_ms /= static_cast<double>(inputs.size());
    if (sample.first_tokens)
        sample.ttft_ms /= static_cast<double>(sample.first_tokens);
    if (sample.intervals)
        sample.itl_ms /= static_cast<double>(sample.intervals);
    return run;
}
} // namespace

auto run_scheduled(std::unique_ptr<Backend> model, const Options& options, std::size_t layers,
                   double load_ms) -> Report {
    if (!options.requests || !options.generate || options.profile)
        throw std::invalid_argument("scheduled runs need requests, generation and no --profile");
    Engine engine{std::move(model), options.scheduler};
    std::vector<GenerationRequest> inputs(options.requests);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        auto& input = inputs[i];
        const bool short_request = options.mixed && i % 2;
        input.prompt.resize(short_request ? std::max<std::size_t>(1, options.prompt / 4)
                                          : options.prompt);
        if (options.shared_prefix > input.prompt.size())
            throw std::invalid_argument("shared prefix exceeds shortest prompt");
        for (std::size_t j = 0; j < input.prompt.size(); ++j) {
            const auto offset = j < options.shared_prefix ? 0 : i;
            input.prompt[j] = static_cast<TokenId>((offset + j) % engine.backend_info().vocab_size);
        }
        input.options.max_new_tokens = options.generate;
    }
    for (std::size_t i = 0; i < options.warmup; ++i)
        (void)measure(engine, inputs, nullptr);

    const auto before = engine.cache_stats();
    Report report{};
    report.layers = layers;
    report.load_ms = load_ms;
    std::vector<Sample> samples;
    for (std::size_t i = 0; i < options.repeats; ++i) {
        auto run = measure(engine, inputs, options.trace && !i ? &report.trace : nullptr);
        samples.push_back(run.sample);
        if (!i) {
            report.requests = std::move(run.output);
            report.max_decode_batch = run.widest;
        } else if (report.requests != run.output) {
            throw std::runtime_error("non-reproducible scheduled generation");
        }
    }
    report.cache = engine.cache_stats();
    report.measured_hits = report.cache.hits - before.hits;
    report.measured_reuse = report.cache.reused_tokens - before.reused_tokens;
    report.metrics = summarize(options, samples);
    return report;
}
} // namespace lumen::bench
