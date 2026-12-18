#include "benchmark.hpp"
#include "device.hpp"
#include "diagnostics.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace {
using namespace lumen::bench;

constexpr std::string_view help =
    "Usage: lumen-bench [-m] MODEL.gguf [options]\n"
    "  -m, --model PATH       Qwen3.5 GGUF model\n"
    "  -p, --prompt-tokens N  Synthetic prompt length (default 8, IDs cycle from 0)\n"
    "  -n, --n-gen N          Greedy tokens including the first, ignoring EOS (default 4)\n"
    "  -t, --threads N        CPU matrix row threads (default 1)\n"
    "  -r, --repetitions N    Measured runs (default 3)\n"
    "  -w, --warmup N         Discarded warmup runs (default 1)\n"
    "      --profile          Include decoder stage timings\n"
    "      --num-requests N   Schedule N greedy requests, respecting EOS (-n > 0)\n"
    "      --batch-size N     Maximum active sequences (default 4)\n"
    "      --max-batched-tokens N  Forwarded positions per round (default 128)\n"
    "      --prefill-chunk N  Per-request prefill budget (default 32)\n"
    "      --page-tokens N    Positions per KV page (default 16)\n"
    "      --cache-mib N      Limit KV and state slot storage, in MiB\n"
    "      --prefix-cache N   Keep at most N prefix checkpoints (default 0)\n"
    "      --shared-prefix N  Give requests N identical leading IDs\n"
    "      --mixed            Alternate full and quarter-length prompts\n"
    "      --no-batch-decode  Run scheduled decodes individually\n"
    "      --trace-schedule   Print first measured schedule to stderr\n"
    "  -o, --output FORMAT    table (default) or json\n"
    "Use -n 0 for prefill only. Decode and TPOT require at least two generated tokens.\n";

struct Arguments {
    std::string model;
    Options options;
    bool json = false;
};

auto number(std::string_view flag, std::string_view value, bool allow_zero = false) -> unsigned {
    unsigned result{};
    const auto end = value.data() + value.size();
    const auto [ptr, error] = std::from_chars(value.data(), end, result);
    if (error != std::errc{} || ptr != end || (!allow_zero && !result)) {
        throw std::invalid_argument(std::string{flag} + (allow_zero
                                                             ? " requires a nonnegative integer"
                                                             : " requires a positive integer"));
    }
    return result;
}

auto parse(int argc, char** argv) -> Arguments {
    Arguments args;
    lumen::cli::DeviceArgs device;
    auto& options = args.options;
    bool scheduling = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--mixed" || flag == "--trace-schedule" || flag == "--no-batch-decode") {
            scheduling = true;
            if (flag == "--mixed")
                options.mixed = true;
            else if (flag == "--trace-schedule")
                options.trace = true;
            else
                options.scheduler.batch_decode = false;
            continue;
        }
        if (flag == "--profile") {
            options.profile = true;
            continue;
        }
        if (!flag.starts_with('-') && args.model.empty()) {
            args.model = flag;
            continue;
        }
        if (++i == argc) {
            throw std::invalid_argument("missing value or invalid option: " + std::string{flag});
        }
        const std::string_view value = argv[i];
        if ((flag == "-m" || flag == "--model") && args.model.empty()) {
            args.model = value;
        } else if (flag == "--num-requests") {
            options.requests = number(flag, value);
        } else if (flag == "--page-tokens") {
            scheduling = true;
            options.cache.page_tokens = number(flag, value);
        } else if (flag == "--cache-mib") {
            scheduling = true;
            const std::size_t mib = number(flag, value);
            if (mib > std::numeric_limits<std::size_t>::max() / (1024 * 1024))
                throw std::invalid_argument("cache budget overflow");
            options.cache.max_bytes = mib * 1024 * 1024;
        } else if (flag == "--prefix-cache") {
            scheduling = true;
            options.cache.max_prefixes = number(flag, value, true);
        } else if (flag == "--shared-prefix") {
            scheduling = true;
            options.shared_prefix = number(flag, value, true);
        } else if (flag == "--batch-size") {
            scheduling = true;
            options.scheduler.max_sequences = number(flag, value);
        } else if (flag == "--max-batched-tokens") {
            scheduling = true;
            options.scheduler.max_batched_tokens = number(flag, value);
        } else if (flag == "--prefill-chunk") {
            scheduling = true;
            options.scheduler.prefill_chunk = number(flag, value);
        } else if (device.parse(flag, value)) {
            continue;
        } else if (flag == "-p" || flag == "--prompt-tokens") {
            options.prompt = number(flag, value);
        } else if (flag == "-n" || flag == "--n-gen" || flag == "--max-new-tokens") {
            options.generate = number(flag, value, true);
        } else if (flag == "-r" || flag == "--repetitions") {
            options.repeats = number(flag, value);
        } else if (flag == "-w" || flag == "--warmup") {
            options.warmup = number(flag, value, true);
        } else if (flag == "-t" || flag == "--threads") {
            const auto threads = number(flag, value);
            const auto limit = lumen::CpuModel::max_threads();
            if (threads > static_cast<unsigned>(limit)) {
                throw std::invalid_argument("CPU threads: expected 1.." + std::to_string(limit) +
                                            " (multiple threads require OpenMP)");
            }
            options.threads = static_cast<int>(threads);
        } else if (flag == "-o" || flag == "--output") {
            if (value != "table" && value != "json") {
                throw std::invalid_argument("output must be table or json");
            }
            args.json = value == "json";
        } else {
            throw std::invalid_argument("invalid or conflicting option: " + std::string{flag});
        }
    }
    options.use_cuda = device.is_cuda();
    options.attention = device.attention();
    if (args.model.empty()) {
        throw std::invalid_argument("missing GGUF path");
    }
    if (scheduling && !options.requests)
        throw std::invalid_argument("scheduler flags require --num-requests");
    if (options.requests && (!options.generate || options.profile))
        throw std::invalid_argument("--num-requests requires -n > 0 and excludes --profile");
    if (options.use_cuda && (options.threads != 1 || options.profile))
        throw std::invalid_argument("CPU threads and --profile require --device cpu");
    return args;
}

auto peak_rss_mib() -> std::optional<double> {
#if defined(__linux__) || defined(__APPLE__)
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#ifdef __APPLE__
        return static_cast<double>(usage.ru_maxrss) / (1024 * 1024);
#else
        return static_cast<double>(usage.ru_maxrss) / 1024;
#endif
    }
#endif
    return std::nullopt;
}

void table(const Arguments& args, const Report& report, std::optional<double> peak) {
    const auto& o = args.options;
    std::cout << "lumen-bench | " << (o.use_cuda ? "CUDA" : "CPU") << " | " LUMEN_BENCH_BUILD "\n"
              << args.model << '\n'
              << "layers=" << report.layers << " threads=" << o.threads << " prompt=" << o.prompt
              << " flash_attn=" << (o.attention == lumen::AttentionMode::flash ? "on" : "off")
              << " generate=" << o.generate << " warmup=" << o.warmup
              << " repetitions=" << o.repeats << " profile=" << (o.profile ? "on" : "off") << '\n'
              << std::fixed << std::setprecision(3) << "load_ms=" << report.load_ms
              << " peak_rss_mib=";
    if (peak) {
        std::cout << *peak;
    } else {
        std::cout << "n/a";
    }
    if (o.requests)
        std::cout << "\nrequests=" << o.requests << " batch_size=" << o.scheduler.max_sequences
                  << " max_batched_tokens=" << o.scheduler.max_batched_tokens
                  << " prefill_chunk=" << o.scheduler.prefill_chunk << " mixed=" << o.mixed
                  << " max_decode_batch=" << report.max_decode_batch
                  << "\npage_tokens=" << report.cache.page_tokens
                  << " page_bytes=" << report.cache.page_bytes
                  << " slot_bytes=" << report.cache.slot_bytes
                  << " cache_peak_bytes=" << report.cache.peak_bytes
                  << " prefix_hits=" << report.measured_hits
                  << " reused_tokens=" << report.measured_reuse;
    if (!report.output.empty()) {
        std::cout << " first_id=" << report.output.front() << " last_id=" << report.output.back();
    }
    std::cout << "\n\n"
              << std::left << std::setw(28) << "metric" << std::right << std::setw(16) << "mean"
              << std::setw(16) << "stddev" << '\n';
    for (const auto& metric : report.metrics) {
        std::cout << std::left << std::setw(28) << metric.name << std::right << std::setw(16)
                  << std::setprecision(6) << metric.mean << std::setw(16) << metric.stddev << '\n';
    }
}

// Keep machine-readable reporting available even without the chat submodules.
void json_path(std::string_view path) {
    constexpr char hex[] = "0123456789abcdef";
    std::cout << '"';
    for (const char c : path) {
        const auto byte = static_cast<unsigned char>(c);
        if (byte < 32) {
            std::cout << "\\u00" << hex[byte >> 4] << hex[byte & 15];
        } else {
            if (c == '"' || c == '\\') {
                std::cout << '\\';
            }
            std::cout << c;
        }
    }
    std::cout << '"';
}

void json(const Arguments& args, const Report& report, std::optional<double> peak) {
    const auto& o = args.options;
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10) << R"({"backend":")"
              << (o.use_cuda ? "cuda" : "cpu") << R"(","build":")" << LUMEN_BENCH_BUILD
              << R"(","model":)";
    json_path(args.model);
    std::cout << R"(,"layers":)" << report.layers << R"(,"threads":)" << o.threads
              << R"(,"prompt_tokens":)" << o.prompt << R"(,"generated_tokens":)" << o.generate
              << R"(,"warmup":)" << o.warmup << R"(,"repetitions":)" << o.repeats
              << R"(,"profile":)" << std::boolalpha << o.profile << R"(,"flash_attn":)"
              << (o.attention == lumen::AttentionMode::flash) << R"(,"load_ms":)" << report.load_ms
              << R"(,"peak_rss_mib":)";
    if (peak) {
        std::cout << *peak;
    } else {
        std::cout << "null";
    }
    const auto ids = [](std::span<const lumen::TokenId> output) {
        std::cout << '[';
        for (std::size_t i = 0; i < output.size(); ++i)
            std::cout << (i ? "," : "") << output[i];
        std::cout << ']';
    };
    if (o.requests) {
        std::cout << R"(,"num_requests":)" << o.requests << R"(,"batch_size":)"
                  << o.scheduler.max_sequences << R"(,"max_batched_tokens":)"
                  << o.scheduler.max_batched_tokens << R"(,"prefill_chunk":)"
                  << o.scheduler.prefill_chunk << R"(,"batch_decode":)" << o.scheduler.batch_decode
                  << R"(,"max_decode_batch":)" << report.max_decode_batch << R"(,"mixed":)"
                  << o.mixed << R"(,"shared_prefix":)" << o.shared_prefix << R"(,"max_prefixes":)"
                  << o.cache.max_prefixes << R"(,"cache_limit_bytes":)";
        if (o.cache.max_bytes == std::numeric_limits<std::size_t>::max())
            std::cout << "null";
        else
            std::cout << o.cache.max_bytes;
        const auto& c = report.cache;
        std::cout << R"(,"cache":{"page_tokens":)" << c.page_tokens << R"(,"page_bytes":)"
                  << c.page_bytes << R"(,"slot_bytes":)" << c.slot_bytes << R"(,"peak_bytes":)"
                  << c.peak_bytes << R"(,"reserved_bytes":)" << c.reserved_bytes
                  << R"(,"used_pages":)" << c.used_pages << R"(,"used_slots":)" << c.used_slots
                  << R"(,"prefixes":)" << c.prefixes << R"(,"evictions":)" << c.evictions
                  << R"(,"page_reuses":)" << c.page_reuses << R"(,"slot_reuses":)" << c.slot_reuses
                  << R"(,"measured_hits":)" << report.measured_hits
                  << R"(,"measured_reused_tokens":)" << report.measured_reuse
                  << R"(},"request_outputs":[)";
        for (std::size_t i = 0; i < report.requests.size(); ++i) {
            if (i)
                std::cout << ',';
            ids(report.requests[i]);
        }
        std::cout << ']';
    } else {
        std::cout << R"(,"output_ids":)";
        ids(report.output);
    }
    std::cout << R"(,"metrics":{)";
    bool first = true;
    for (const auto& metric : report.metrics) {
        std::cout << (first ? "" : ",") << '"' << metric.name << R"(":{"mean":)" << metric.mean
                  << R"(,"stddev":)" << metric.stddev << '}';
        first = false;
    }
    std::cout << "}}\n";
}

void trace(const Report& report) {
    for (std::size_t i = 0; i < report.trace.size(); ++i) {
        for (const auto& event : report.trace[i]) {
            std::cerr << "round=" << i + 1 << " id=" << event.id
                      << " phase=" << (event.phase == lumen::Phase::prefill ? "prefill" : "decode")
                      << " processed=" << event.processed << " position=" << event.position
                      << " reused=" << event.reused_tokens
                      << " decode_batch=" << event.decode_batch_size;
            if (event.token)
                std::cerr << " token=" << *event.token;
            if (event.stop_reason) {
                using enum lumen::StopReason;
                switch (*event.stop_reason) {
                case eos:
                    std::cerr << " stop=eos";
                    break;
                case context:
                    std::cerr << " stop=context";
                    break;
                case max_new_tokens:
                    std::cerr << " stop=max_new_tokens";
                    break;
                case cancelled:
                    std::cerr << " stop=cancelled";
                    break;
                }
            }
            std::cerr << '\n';
        }
    }
}
} // namespace

auto main(int argc, char** argv) -> int {
    lumen::cli::Diagnostics log{"lumen-bench"};
    try {
        log.configure(argc, argv);
    } catch (const lumen::cli::UsageError& error) {
        log.error(error);
        return 2;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            std::cout << help << lumen::cli::log_usage << lumen::cli::device_usage
                      << "CPU thread limit: " << lumen::CpuModel::max_threads() << '\n';
            return 0;
        }
    }
    Arguments args;
    try {
        args = parse(argc, argv);
    } catch (const std::invalid_argument& error) {
        log.error(error);
        std::cerr << help;
        return 2;
    }
    try {
        std::cout.exceptions(std::ios::badbit | std::ios::failbit);
        log.info("model=", args.model, " repetitions=", args.options.repeats);
        log.debug("prompt=", args.options.prompt, " generate=", args.options.generate,
                  " warmup=", args.options.warmup);
        const auto report = run(args.model, args.options);
        trace(report);
        (args.json ? json : table)(args, report, peak_rss_mib());
        std::cout.flush();
    } catch (const std::exception& error) {
        log.error(error, args.model, " | ");
        return 1;
    }
}
