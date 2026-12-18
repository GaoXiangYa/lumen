#include "arguments.hpp"
#include "cpu.hpp"
#include "device.hpp"
#include "diagnostics.hpp"
#ifdef LUMEN_CUDA
#include <lumen/cuda_backend.hpp>
#endif
#include "json.hpp"
#include "qwen35.hpp"
#include "revision.hpp"
#include "sha256.hpp"
#ifdef LUMEN_LLAMA_REVISION
#include "llama_reference.hpp"
#endif

#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace lumen;
using namespace lumen::eval;
using cli::parse_number;
using cli::UsageError;
constexpr std::string_view usage =
    "Usage: lumen-eval record MODEL.gguf --ids ID,ID,... [--context N] [--max-new-tokens N]\n"
    "                         [--top-k K] [--layers] [--threads N] > reference.json\n"
    "       lumen-eval check MODEL.gguf reference.json [--atol A] [--rtol R] [--threads N]\n"
    "       lumen-eval check MODEL.gguf --qwen35 [--atol 0.05] [--threads N]\n"
#ifdef LUMEN_LLAMA_REVISION
    "  record --llama uses llama.cpp CPU logits (default context 512, no --layers).\n"
#endif
    "  Defaults: model context, 5 greedy decisions, top 1, 1 CPU thread, exact comparison.\n";

auto parse_ids(std::string_view value) -> std::vector<TokenId> {
    std::vector<TokenId> prompt;
    for (;;) {
        const auto comma = value.find(',');
        prompt.push_back(parse_number<TokenId>(value.substr(0, comma), "invalid --ids"));
        if (comma == value.npos) {
            return prompt;
        }
        value.remove_prefix(comma + 1);
    }
}

auto run(std::span<char*> args, const lumen::cli::Diagnostics& log) -> int {
    if (args.size() == 2 && std::string_view{args[1]} == "--help") {
        std::cout << usage << lumen::cli::log_usage << lumen::cli::device_usage;
        return 0;
    }
    if (args.size() < 4) {
        throw UsageError("missing arguments");
    }
    const std::string_view mode = args[1];
    const bool recording = mode == "record";
    if (!recording && mode != "check") {
        throw UsageError("expected record or check");
    }
    Plan plan{{}, 0, 5, 1};
    std::optional<std::size_t> context;
    const bool builtin = !recording && std::string_view{args[3]} == "--qwen35";
    Tolerance tolerance{builtin ? 0.05 : 0., 0.};
    bool layers = false;
#ifdef LUMEN_LLAMA_REVISION
    bool use_llama = false;
#endif
    cli::DeviceArgs device;
    int threads = 1;
    for (std::size_t i = recording ? 3U : 4U; i < args.size(); ++i) {
        const std::string_view flag = args[i];
#ifdef LUMEN_LLAMA_REVISION
        if (recording && flag == "--llama") {
            use_llama = true;
            continue;
        }
#endif
        if (recording && flag == "--layers") {
            layers = true;
            continue;
        }
        if (++i == args.size()) {
            throw UsageError("missing value for " + std::string{flag});
        }
        const std::string_view value = args[i];
        if (device.parse(flag, value)) {
            continue;
        } else if (flag == "--threads") {
            threads = parse_number<int>(value, "invalid --threads");
        } else if (recording && flag == "--ids") {
            plan.prompt = parse_ids(value);
        } else if (recording && flag == "--context") {
            context = parse_number<std::size_t>(value, "invalid --context");
        } else if (recording && flag == "--max-new-tokens") {
            plan.max_new_tokens = parse_number<std::size_t>(value, "invalid --max-new-tokens");
        } else if (recording && flag == "--top-k") {
            plan.top_k = parse_number<std::size_t>(value, "invalid --top-k");
        } else if (!recording && flag == "--atol") {
            tolerance.absolute = parse_number<double>(value, "invalid --atol");
        } else if (!recording && flag == "--rtol") {
            tolerance.relative = parse_number<double>(value, "invalid --rtol");
        } else {
            throw UsageError("unknown option " + std::string{flag});
        }
    }
    if (threads < 1 || tolerance.absolute < 0 || tolerance.relative < 0 ||
        (recording &&
         (plan.prompt.empty() || !plan.top_k || !plan.max_new_tokens || context == 0))) {
        throw UsageError("invalid evaluation parameters");
    }
    const std::filesystem::path model = args[2];
    log.info("mode=", mode, " model=", model);
    log.debug("device=", device.is_cuda() ? "cuda" : "cpu", " threads=", threads);
    LayerReader trace = cpu_layers;
#ifdef LUMEN_CUDA
    if (device.is_cuda())
        trace = cuda_hidden_layers;
#endif
    std::string build = "lumen " LUMEN_EVAL_REVISION " " LUMEN_EVAL_BUILD;
    if (device.attention() == AttentionMode::flash)
        build += " flash_attn=on";
    if (recording) {
#ifdef LUMEN_LLAMA_REVISION
        if (use_llama) {
            if (device.attention() == AttentionMode::flash)
                throw UsageError("--flash-attn on requires a Lumen backend");
            if (device.is_cuda())
                throw UsageError("--llama requires CPU");
            if (layers) {
                throw UsageError("--llama does not export hidden layers");
            }
            plan.context = context.value_or(512);
            auto ref = record_llama(model, plan, threads);
            ref.sha256 = sha256(model);
            write_reference(std::cout, ref);
            return 0;
        }
#endif
        auto backend = device.open(model, threads);
        plan.context = context.value_or(backend->info().max_context);
        auto ref = record(*backend, plan, layers ? trace : LayerReader{});
        ref.source =
            build + (device.is_cuda() ? " cuda fp32" : " threads=" + std::to_string(threads));
        ref.sha256 = sha256(model);
        write_reference(std::cout, ref);
        return 0;
    }
    const auto digest = sha256(model);
    Reference ref;
    if (builtin) {
        ref = qwen35_reference(digest);
    } else {
        std::ifstream file{args[3]};
        if (!file) {
            throw std::runtime_error("cannot open reference");
        }
        ref = read_reference(file);
    }
    if (ref.sha256 != digest) {
        throw std::runtime_error("model SHA-256 mismatch: expected " + ref.sha256 + ", got " +
                                 digest);
    }
    const auto result = evaluate(device.open(model, threads), ref, tolerance, trace);
    write_report(std::cout, result, ref, tolerance, build, threads);
    if (result.first_difference)
        log.warn("reference mismatch, see the JSON report");
    return result.first_difference ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) {
    lumen::cli::Diagnostics log{"lumen-eval"};
    try {
        log.configure(argc, argv);
        std::cout.exceptions(std::ios::badbit | std::ios::failbit);
        const auto status = run({argv, static_cast<std::size_t>(argc)}, log);
        std::cout.flush();
        return status;
    } catch (const lumen::cli::UsageError& error) {
        log.error(error);
        std::cerr << usage << lumen::cli::log_usage << lumen::cli::device_usage;
    } catch (const std::exception& error) {
        log.error(error, argc > 2 ? argv[2] : "evaluation", " | ");
    }
    return 2;
}
