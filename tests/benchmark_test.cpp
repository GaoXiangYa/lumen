#include "benchmark.hpp"
#include "sample_file.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace lumen::bench {
namespace {
auto find(std::span<const Metric> metrics, std::string_view name) -> const Metric& {
    const auto it = std::ranges::find(metrics, name, &Metric::name);
    if (it == metrics.end()) {
        throw std::runtime_error("missing benchmark metric");
    }
    return *it;
}

TEST(Benchmark, SeparatesFirstTokenAndAggregatesPerRunRates) {
    Options options;
    options.prompt = 10;
    options.generate = 3;
    const std::array<Sample, 2> samples{{
        {.prefill_ms = 10, .ttft_ms = 20, .total_ms = 30},
        {.prefill_ms = 20, .ttft_ms = 30, .total_ms = 50},
    }};
    const auto values = summarize(options, samples);
    EXPECT_DOUBLE_EQ(find(values, "prefill_tokens_per_s").mean, 750);
    EXPECT_DOUBLE_EQ(find(values, "ttft_ms").mean, 25);
    EXPECT_DOUBLE_EQ(find(values, "decode_ms").mean, 15);
    EXPECT_DOUBLE_EQ(find(values, "decode_tokens_per_s").mean, 150);
    EXPECT_DOUBLE_EQ(find(values, "tpot_ms").mean, 7.5);
    EXPECT_DOUBLE_EQ(find(values, "total_ms").stddev, std::sqrt(200.0));
    EXPECT_THROW((void)summarize(options, {}), std::invalid_argument);
}

TEST(Benchmark, OmitsUndefinedRatesAndOnlyReportsStagesOnRequest) {
    const std::array<Sample, 1> samples{{{.prefill_ms = 1, .ttft_ms = 2, .total_ms = 2}}};
    Options options;
    options.generate = 0;
    const auto prefill = summarize(options, samples);
    EXPECT_EQ(prefill.size(), 3U);
    EXPECT_DOUBLE_EQ(find(prefill, "prefill_ms").stddev, 0);
    EXPECT_THROW((void)find(prefill, "ttft_ms"), std::runtime_error);

    options.generate = 1;
    options.profile = true;
    const auto one = summarize(options, samples);
    EXPECT_DOUBLE_EQ(find(one, "ttft_ms").mean, 2);
    EXPECT_EQ(find(one, "ffn_ms").mean, 0);
    EXPECT_THROW((void)find(one, "decode_tokens_per_s"), std::runtime_error);
    EXPECT_THROW((void)find(one, "tpot_ms"), std::runtime_error);
}

TEST(Benchmark, ScheduledRatesUseEmittedTokensAndSkipUndefinedIntervals) {
    Options options;
    options.requests = 4;
    Sample sample{};
    sample.queue_ms = 7;
    sample.total_ms = 500;
    sample.tokens = 2;
    sample.first_tokens = 2;
    sample.ttft_ms = 32;
    const auto metrics = summarize(options, std::span{&sample, 1});
    EXPECT_DOUBLE_EQ(find(metrics, "requests_per_s").mean, 8);
    EXPECT_DOUBLE_EQ(find(metrics, "output_tokens_per_s").mean, 4);
    EXPECT_DOUBLE_EQ(find(metrics, "ttft_ms").mean, 32);
    EXPECT_THROW((void)find(metrics, "itl_ms"), std::runtime_error);
}

TEST(Benchmark, ScheduledCpuTraceMatchesIndependentGenerationAndRespectsBudget) {
    const test::SampleFile file{test::Sample::deep_decoder};
    Options options;
    options.prompt = 8;
    options.generate = 4;
    options.requests = 5;
    options.scheduler = {2, 4, 3};
    options.mixed = true;
    options.trace = true;
    const auto report = run(file.path(), options);
    EXPECT_EQ(report.max_decode_batch, 1U);
    ASSERT_EQ(report.requests.size(), 5U);
    ASSERT_FALSE(report.trace.empty());
    std::size_t finished = 0;
    for (const auto& round : report.trace) {
        EXPECT_LE(round.size(), 2U);
        std::size_t count = 0;
        for (const auto& event : round) {
            count += event.processed;
            if (event.finished())
                ++finished;
        }
        EXPECT_LE(count, 4U);
    }
    EXPECT_EQ(finished, options.requests);
    Engine engine{file.path()};
    GenerationOptions generation;
    generation.max_new_tokens = 4;
    for (std::size_t i = 0; i < report.requests.size(); ++i) {
        std::vector<TokenId> ids(i % 2 ? 2 : 8);
        for (std::size_t j = 0; j < ids.size(); ++j)
            ids[j] = static_cast<TokenId>((i + j) % engine.backend_info().vocab_size);
        EXPECT_EQ(report.requests[i], engine.generate(ids, generation).tokens);
    }
    EXPECT_GT(find(report.metrics, "requests_per_s").mean, 0);
}

TEST(Benchmark, UsesFixedWorkAndResetsAfterWarmup) {
    const test::SampleFile file{test::Sample::numeric};
    Options options;
    options.prompt = 1;
    options.generate = 5;
    options.repeats = 3;
    options.warmup = 2;
    options.profile = true;
    const auto result = run(file.path(), options);
    EXPECT_EQ(result.output, (std::vector<TokenId>{1, 0, 1, 0, 1}));
    EXPECT_EQ(result.layers, 2U);
    EXPECT_GT(find(result.metrics, "prefill_tokens_per_s").mean, 0);
    EXPECT_GT(find(result.metrics, "decode_tokens_per_s").mean, 0);
    options.generate = 0;
    options.prompt = 16;
    EXPECT_TRUE(run(file.path(), options).output.empty());
    options.generate = 1;
    EXPECT_THROW((void)run(file.path(), options), std::length_error);
}
} // namespace
} // namespace lumen::bench
