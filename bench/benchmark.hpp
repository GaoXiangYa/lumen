#pragma once

#include <lumen/cpu_model.hpp>
#include <lumen/engine.hpp>

#include <span>
#include <string_view>
#include <vector>

namespace lumen::bench {

struct Options {
    std::size_t prompt = 8;
    std::size_t generate = 4;
    std::size_t repeats = 3;
    std::size_t warmup = 1;
    int threads = 1;
    bool profile = false;
    bool use_cuda = false;
    AttentionMode attention = AttentionMode::standard;
    std::size_t requests{}; // Zero selects the original single-sequence microbenchmark.
    SchedulerOptions scheduler{};
    CacheOptions cache{};
    std::size_t shared_prefix{};
    bool mixed = false;
    bool trace = false;
};

struct Sample {
    double prefill_ms{}, ttft_ms{}, total_ms{};
    double decode_forward_ms{}, logits_ms{}, sampling_ms{};
    CpuProfile profile{};
    double queue_ms{}, itl_ms{};
    std::size_t tokens{}, first_tokens{}, intervals{};
};

struct Metric {
    std::string_view name;
    double mean, stddev;
};

struct Report {
    std::size_t layers;
    double load_ms;
    std::vector<TokenId> output;
    std::vector<Metric> metrics;
    std::vector<std::vector<TokenId>> requests{};
    std::vector<std::vector<RequestOutput>> trace{};
    std::size_t max_decode_batch{};
    CacheStats cache{};
    std::size_t measured_hits{}, measured_reuse{};
};

[[nodiscard]] auto summarize(const Options& options,
                             std::span<const Sample> runs) -> std::vector<Metric>;
[[nodiscard]] auto run(const std::filesystem::path& path, const Options& options) -> Report;

} // namespace lumen::bench
