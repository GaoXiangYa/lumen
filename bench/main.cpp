#include "benchmark.hpp"
#include "device.hpp"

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
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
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
        } else if (flag == "--device") {
            device.set(value);
            options.use_cuda = device.is_cuda();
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
    if (args.model.empty()) {
        throw std::invalid_argument("missing GGUF path");
    }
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
              << " generate=" << o.generate << " warmup=" << o.warmup
              << " repetitions=" << o.repeats << " profile=" << (o.profile ? "on" : "off") << '\n'
              << std::fixed << std::setprecision(3) << "load_ms=" << report.load_ms
              << " peak_rss_mib=";
    if (peak) {
        std::cout << *peak;
    } else {
        std::cout << "n/a";
    }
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
              << R"(,"profile":)" << std::boolalpha << o.profile << R"(,"load_ms":)"
              << report.load_ms << R"(,"peak_rss_mib":)";
    if (peak) {
        std::cout << *peak;
    } else {
        std::cout << "null";
    }
    std::cout << R"(,"output_ids":[)";
    for (std::size_t i = 0; i < report.output.size(); ++i) {
        std::cout << (i ? "," : "") << report.output[i];
    }
    std::cout << R"(],"metrics":{)";
    bool first = true;
    for (const auto& metric : report.metrics) {
        std::cout << (first ? "" : ",") << '"' << metric.name << R"(":{"mean":)" << metric.mean
                  << R"(,"stddev":)" << metric.stddev << '}';
        first = false;
    }
    std::cout << "}}\n";
}
} // namespace

auto main(int argc, char** argv) -> int {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            std::cout << help << lumen::cli::device_usage
                      << "CPU thread limit: " << lumen::CpuModel::max_threads() << '\n';
            return 0;
        }
    }
    Arguments args;
    try {
        args = parse(argc, argv);
    } catch (const std::invalid_argument& error) {
        std::cerr << "lumen-bench: " << error.what() << '\n' << help;
        return 2;
    }
    try {
        const auto report = run(args.model, args.options);
        (args.json ? json : table)(args, report, peak_rss_mib());
    } catch (const std::exception& error) {
        std::cerr << "lumen-bench: " << args.model << ": " << error.what() << '\n';
        return 1;
    }
}
