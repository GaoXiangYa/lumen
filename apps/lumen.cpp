#include "arguments.hpp"
#include "device.hpp"
#include "report.hpp"
#ifdef LUMEN_CHAT
#include <lumen/chat_template.hpp>
#endif
#include <lumen/cpu_model.hpp>
#include <lumen/engine.hpp>
#include <lumen/inspect.hpp>
#include <lumen/model.hpp>
#ifdef LUMEN_TOKENIZER
#include <lumen/tokenizer.hpp>
#endif

#include <algorithm>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Args = std::span<char* const>;
constexpr std::string_view usage =
    "Usage: lumen inspect MODEL.gguf [--context N] [--tensors]\n"
    "  --context N  Estimate per-request state for N positions (default up to 4096)\n"
    "  --tensors    List names, GGUF dimensions, encodings, byte sizes and offsets\n"
    "       lumen memory MODEL.gguf [--layer N] [--format text|json|html]\n"
    "  Memory / trace: --strategy first-fit|best-fit --alignment BYTES (power of two, 4..4096)\n"
    "                  --flash-attn on|off. Defaults: first-fit, 4 bytes, off.\n"
    "       lumen graph MODEL.gguf [--layer N] [--format text|dot|json|html]\n"
#ifdef LUMEN_TOKENIZER
    "       lumen trace MODEL.gguf --text TEXT [--literal] [--layers N] [--flash-attn on|off]\n"
    "       lumen generate MODEL.gguf --prompt TEXT [options]\n"
    "       lumen tokenize MODEL.gguf --text TEXT [--literal]\n"
    "       lumen detokenize MODEL.gguf --ids ID,ID,...\n"
#endif
#ifdef LUMEN_CHAT
    "       lumen chat MODEL.gguf --prompt TEXT [--system TEXT] [--thinking auto|on|off]\n"
    "                  [--show-prompt] [options]\n"
    "  Chat: auto follows the GGUF template. --show-prompt prints rendered text to stderr.\n"
#endif
    "       lumen trace MODEL.gguf --ids ID,ID,... [--layers N] [--flash-attn on|off]\n"
    "  Trace: [--trace-ops] [--layer N] [--format text|json|html|chrome] [--check-finite]\n"
    "         [--page-tokens N] sets the KV page size. Layer IDs start at 0.\n"
    "         HTML includes state previews. --values adds outputs and state previews to JSON.\n"
    "       lumen embed MODEL.gguf --ids ID,ID,...\n"
    "       lumen project MODEL.gguf --hidden X,X,...\n"
    "       lumen generate MODEL.gguf --ids ID,ID,... [options]\n"
    "  Generation: [--max-new-tokens N] [--context N] [--show-top K]\n"
    "  Defaults: CPU greedy, 32 new tokens, model context. --show-top prints scores to stderr.\n";

using lumen::cli::parse_number;
using lumen::cli::UsageError;

template <class T> auto parse_list(Args args, std::string_view flag) -> std::vector<T> {
    if (args.size() != 2 || args[0] != flag) {
        throw UsageError("expected " + std::string{flag} + " followed by a comma-separated list");
    }
    std::string_view list = args[1];
    std::vector<T> values;
    while (true) {
        const auto comma = list.find(',');
        values.push_back(parse_number<T>(list.substr(0, comma), "invalid numeric list"));
        if (comma == std::string_view::npos) {
            return values;
        }
        list.remove_prefix(comma + 1);
    }
}

template <class T> void print_row(std::span<const T> values, std::ostream& out = std::cout) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << values[i];
    }
    out << '\n';
}

auto positive_number(std::string_view text, const char* message) -> std::uint32_t {
    const auto value = parse_number<std::uint32_t>(text, message);
    if (!value) {
        throw UsageError(message);
    }
    return value;
}

auto inspect_options(Args args) -> lumen::InspectOptions {
    lumen::InspectOptions options;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view flag = args[i];
        if (flag == "--tensors") {
            options.list_tensors = true;
        } else if (flag == "--context" && i + 1 < args.size() && !options.context) {
            constexpr auto message = "--context requires a positive integer";
            options.context = positive_number(args[++i], message);
        } else {
            throw UsageError("Invalid argument: " + std::string{flag});
        }
    }
    return options;
}

#ifdef LUMEN_TOKENIZER
auto tokenize(const char* path, Args args) -> std::vector<lumen::TokenId> {
    const bool literal = args.size() == 3 && args[2] == std::string_view{"--literal"};
    if ((args.size() != 2 && !literal) || args[0] != std::string_view{"--text"}) {
        throw UsageError("expected --text TEXT [--literal]");
    }
    const auto mode = literal ? lumen::SpecialTokens::literal : lumen::SpecialTokens::recognize;
    return lumen::Tokenizer{path}.encode(args[1], mode);
}
#endif

struct ViewArgs {
    lumen::cli::ReportOptions report;
    std::optional<std::size_t> layers, page_tokens;
    lumen::cli::DeviceArgs device;
    lumen::MemoryOptions memory;
    bool ops = false;
};

auto view_options(Args args, std::string_view command) -> ViewArgs {
    const bool trace = command == "trace", memory = command == "memory";
    ViewArgs view;
    auto& report = view.report;
    report.memory = memory;
    bool format = false, strategy = false, alignment = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view flag = args[i];
        if (trace && flag == "--trace-ops" && !view.ops) {
            view.ops = true;
            continue;
        }
        if (trace && flag == "--check-finite" && !report.check_finite) {
            report.check_finite = true;
            continue;
        }
        if (trace && flag == "--values" && !report.values) {
            report.values = true;
            continue;
        }
        if (++i == args.size())
            throw UsageError(
                std::string{memory  ? "missing value for memory option: "
                            : trace ? "missing value for trace option: "
                                    : "graph expects only a GGUF path and valid options: "} +
                std::string{flag});
        const std::string_view value = args[i];
        if (flag == "--format" && !format) {
            format = true;
            report.format = value;
            if (value != "text" && value != "json" && value != "html" &&
                (memory || value != (trace ? "chrome" : "dot")))
                throw UsageError(memory  ? "memory --format expects text, json or html"
                                 : trace ? "trace --format expects text, json, html or chrome"
                                         : "graph --format expects text, json, html or dot");
        } else if (flag == "--layer" && !report.layer) {
            report.layer = parse_number<std::uint32_t>(value, "--layer expects a zero-based index");
        } else if ((trace || memory) && flag == "--strategy" && !strategy) {
            strategy = true;
            if (value == "best-fit")
                view.memory.strategy = lumen::FitStrategy::best_fit;
            else if (value != "first-fit")
                throw UsageError("--strategy expects first-fit or best-fit");
        } else if ((trace || memory) && flag == "--alignment" && !alignment) {
            alignment = true;
            view.memory.alignment =
                positive_number(value, "--alignment expects a positive integer");
            try {
                view.memory.validate();
            } catch (const std::invalid_argument& e) {
                throw UsageError(e.what());
            }
        } else if (trace && flag == "--page-tokens" && !view.page_tokens) {
            view.page_tokens = positive_number(value, "--page-tokens requires a positive integer");
        } else if (trace && flag == "--layers" && !view.layers) {
            view.layers = positive_number(value, "--layers requires a positive integer");
        } else if ((!trace && !memory) || flag != "--flash-attn" ||
                   !view.device.parse(flag, value)) {
            throw UsageError("invalid or duplicate option: " + std::string{flag});
        }
    }
    if (report.values && report.format != "json")
        throw UsageError("--values requires --format json");
    if (report.layer && view.layers && *report.layer >= *view.layers)
        throw UsageError("--layer must be smaller than --layers");
    view.ops |= report.layer.has_value() || report.check_finite || report.format != "text";
    return view;
}

void graph(const char* path, Args args, const lumen::cli::Diagnostics& log,
           std::string_view command) {
    const auto view = view_options(args, command);
    const auto& options = view.report;
    const auto model = lumen::builtin_models().load(path);
    log.debug("decoder blocks=", model->layer_count(), " format=", options.format);
    if (options.layer && *options.layer >= model->layer_count())
        throw UsageError("--layer outside model with " + std::to_string(model->layer_count()) +
                         " layers");
    if (!options.memory && options.format == "text" && !options.layer) {
        model->print_graph(std::cout);
        return;
    }
    lumen::cli::Report report{std::cout, log, options, false};
    model->visit_cpu_graph([&](const auto& node) { report.graph_node(node); },
                           {.attention = view.device.attention(), .memory = view.memory});
    report.finish(true);
}

void trace(const char* path, Args args, const lumen::cli::Diagnostics& log) {
    if (args.size() < 2)
        throw UsageError("trace needs --ids or --text followed by input");
    const auto input_count = args.size() > 2 && std::string_view{args[2]} == "--literal" ? 3U : 2U;
    const auto view = view_options(args.subspan(input_count), "trace");
    const auto input = args.first(input_count);
    std::vector<lumen::TokenId> ids;
#ifdef LUMEN_TOKENIZER
    if (std::string_view{input.front()} == "--text")
        ids = tokenize(path, input);
    else
#endif
        ids = parse_list<lumen::TokenId>(input, "--ids");
    if (ids.empty())
        throw UsageError("trace needs at least one token");

    lumen::CacheOptions cache;
    if (view.page_tokens)
        cache.page_tokens = *view.page_tokens;
    // The whole trace length is known, so one layout describes every position.
    lumen::CpuModel model{path,        1,
                          cache,       view.device.attention(),
                          view.memory, std::max<std::size_t>(128, ids.size())};
    if (ids.size() > model.max_context())
        throw std::length_error("trace input exceeds context limit " +
                                std::to_string(model.max_context()));
    for (std::size_t i = 0; i < ids.size(); ++i)
        if (ids[i] >= model.vocab_size())
            throw std::out_of_range("position=" + std::to_string(i) + " token ID " +
                                    std::to_string(ids[i]) + " outside vocabulary [0, " +
                                    std::to_string(model.vocab_size()) + ")");
    const auto layer = view.report.layer;
    if (layer && *layer >= model.layer_count())
        throw UsageError("--layer outside model with " + std::to_string(model.layer_count()) +
                         " layers");
    auto sequence = model.start_sequence(layer ? *layer + 1 : view.layers.value_or(4));
    log.info("CPU trace tokens=", ids.size(), " executed_layers=", sequence.layer_count(),
             " workspace_bytes=", sequence.workspace_bytes(), " format=", view.report.format,
             " strategy=",
             view.memory.strategy == lumen::FitStrategy::best_fit ? "best-fit" : "first-fit",
             " alignment=", view.memory.alignment);
    if (view.ops) {
        lumen::cli::Report report{std::cout, log, view.report, true};
        const lumen::TraceObserver observe = [&](const auto& event) { report.observe(event); };
        try {
            for (const auto id : ids) {
                log.debug("step position=", sequence.position(), " token=", id);
                sequence.trace_step(id, observe, layer);
            }
        } catch (...) {
            if (std::cout)
                report.finish(false);
            throw;
        }
        report.finish(true);
        return;
    }
    for (const auto id : ids) {
        sequence.step(id);
        std::cout << "position=" << sequence.position() - 1 << " token=" << id << '\n';
        for (std::size_t i = 0; i < sequence.layer_count(); ++i) {
            const auto layer = sequence.layer(i);
            double squares = 0;
            for (double value : layer.hidden) {
                squares += value * value;
            }
            std::cout << "  layer=" << i;
            if (!layer.recurrent.empty()) {
                std::cout << " DeltaNet conv=" << layer.convolution.size()
                          << " recurrent=" << layer.recurrent.size();
            } else {
                std::cout << " FullAttention keys=" << layer.keys.size()
                          << " values=" << layer.values.size();
            }
            std::cout << " hidden=" << layer.hidden.size() << " h[0]=" << layer.hidden.front()
                      << " L2=" << std::sqrt(squares) << '\n';
        }
    }
}

void print_top(std::size_t position, std::span<const float> scores, std::size_t count) {
    count = std::min(count, scores.size());
    std::vector<lumen::TokenId> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0U);
    std::partial_sort(
        ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(count), ids.end(),
        [&](auto a, auto b) { return scores[a] == scores[b] ? a < b : scores[a] > scores[b]; });
    std::cerr << std::setprecision(std::numeric_limits<float>::max_digits10)
              << "position=" << position << " top:";
    for (const auto id : std::span{ids}.first(count)) {
        std::cerr << ' ' << id << '=' << scores[id];
    }
    std::cerr << '\n';
}

#ifdef LUMEN_CHAT
struct ChatArgs {
    std::optional<std::string_view> system;
    std::optional<std::string_view> thinking;
    bool show_prompt = false;

    auto render(const char* path, std::string_view prompt) const -> std::string {
        lumen::ChatOptions options;
        if (thinking && *thinking != "auto") {
            if (*thinking != "on" && *thinking != "off") {
                throw UsageError("--thinking expects auto, on or off");
            }
            options.enable_thinking = *thinking == "on";
        }
        std::vector<lumen::ChatMessage> messages;
        if (system) {
            messages.push_back({lumen::ChatRole::system, std::string{*system}});
        }
        messages.push_back({lumen::ChatRole::user, std::string{prompt}});
        return lumen::ChatTemplate::from_gguf(path).render(messages, options);
    }
};
#endif

void generate(const char* path, Args args, const lumen::cli::Diagnostics& log, bool chat = false) {
#ifdef LUMEN_CHAT
    ChatArgs chat_args;
#endif
    lumen::GenerationOptions options;
    std::vector<lumen::TokenId> ids;
#ifdef LUMEN_TOKENIZER
    std::optional<std::string> prompt;
    std::optional<lumen::Tokenizer> tokenizer;
#endif
    lumen::cli::SamplingArgs sampling;
    lumen::cli::DeviceArgs device;
    bool has_input = false, has_limit = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view flag = args[i];
        if (flag == "--greedy") {
            sampling.greedy();
            continue;
        }
#ifdef LUMEN_CHAT
        if (chat && flag == "--show-prompt" && !chat_args.show_prompt) {
            chat_args.show_prompt = true;
            continue;
        }
#endif
        if (i + 1 == args.size()) {
            throw UsageError("missing value or invalid flag: " + std::string{flag});
        }
        const std::string_view value = args[++i];
        if (sampling.parse(flag, value) || device.parse(flag, value)) {
            continue;
        }
        if (flag == "--ids" && !chat && !has_input) {
            ids = parse_list<lumen::TokenId>(args.subspan(i - 1, 2), "--ids");
            has_input = true;
#ifdef LUMEN_TOKENIZER
        } else if (flag == "--prompt" && !has_input) {
            prompt = value;
            has_input = true;
#endif
#ifdef LUMEN_CHAT
        } else if (chat && flag == "--system" && !chat_args.system) {
            chat_args.system = value;
        } else if (chat && flag == "--thinking" && !chat_args.thinking) {
            chat_args.thinking = value;
#endif
        } else if (flag == "--max-new-tokens" && !has_limit) {
            options.max_new_tokens = parse_number<std::uint32_t>(
                value, "--max-new-tokens requires a nonnegative integer");
            has_limit = true;
        } else if (flag == "--context" && !options.context) {
            options.context = positive_number(value, "--context requires a positive integer");
        } else if (flag == "--show-top" && !options.on_logits) {
            const auto count = positive_number(value, "--show-top requires a positive integer");
            options.on_logits = [count](auto position, auto scores) {
                print_top(position, scores, count);
            };
        } else {
            throw UsageError(std::string{chat ? "invalid or conflicting chat option: "
                                              : "invalid or conflicting generate option: "} +
                             std::string{flag});
        }
    }
    options.sampling = sampling.options();
#ifdef LUMEN_CHAT
    if (chat) {
        if (!prompt || prompt->empty()) {
            throw UsageError("chat requires a non-empty --prompt");
        }
        prompt = chat_args.render(path, *prompt);
        if (chat_args.show_prompt) {
            std::cerr << *prompt;
            if (options.on_logits && !prompt->ends_with('\n')) {
                std::cerr << '\n';
            }
        }
    }
#endif
#ifdef LUMEN_TOKENIZER
    if (prompt) {
        tokenizer.emplace(path);
        ids = tokenizer->encode(*prompt);
    }
#endif
    if (ids.empty()) {
        throw UsageError("generate needs at least one prompt token");
    }
    if (options.on_logits) {
        std::cerr << "prompt=";
        print_row<lumen::TokenId>(ids, std::cerr);
    }
    lumen::Engine engine{device.open(path)};
    log.info("backend=", engine.backend_info().name, " prompt_tokens=", ids.size());
    log.debug("vocab=", engine.backend_info().vocab_size, " context=", engine.max_context(),
              " max_new_tokens=", options.max_new_tokens);
    const auto result = engine.generate(ids, options);
    log.info("generated=", result.tokens.size(), " position=", result.position);
    if (options.on_logits) {
        using enum lumen::StopReason;
        const auto reason = result.stop_reason;
        std::cerr << "stop="
                  << (reason == eos       ? "eos"
                      : reason == context ? "context"
                                          : "max_new_tokens")
                  << " position=" << result.position << '\n';
    }
#ifdef LUMEN_TOKENIZER
    if (tokenizer) {
        std::cout << tokenizer->decode(result.tokens);
        return;
    }
#endif
    print_row<lumen::TokenId>(result.tokens);
}

void run(std::string_view command, const char* path, Args args,
         const lumen::cli::Diagnostics& log) {
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (command == "inspect") {
        lumen::inspect(path, inspect_options(args), std::cout);
    } else if (command == "graph" || command == "memory") {
        graph(path, args, log, command);
#ifdef LUMEN_TOKENIZER
    } else if (command == "tokenize") {
        print_row<lumen::TokenId>(tokenize(path, args));
    } else if (command == "detokenize") {
        const auto ids = parse_list<lumen::TokenId>(args, "--ids");
        std::cout << lumen::Tokenizer{path}.decode(ids);
#endif
#ifdef LUMEN_CHAT
    } else if (command == "chat") {
        generate(path, args, log, true);
#endif
    } else if (command == "trace") {
        trace(path, args, log);
    } else if (command == "generate") {
        generate(path, args, log);
    } else if (command == "embed") {
        const auto ids = parse_list<lumen::TokenId>(args, "--ids");
        lumen::CpuModel model{path};
        const auto rows = model.embed(ids);
        for (std::size_t i = 0; i < rows.size(); i += model.hidden_size()) {
            print_row(std::span{rows}.subspan(i, model.hidden_size()));
        }
    } else if (command == "project") {
        const auto hidden = parse_list<float>(args, "--hidden");
        print_row<float>(lumen::CpuModel{path}.project(hidden));
    } else {
        throw UsageError("unknown command: " + std::string{command});
    }
}
} // namespace

auto main(int argc, char** argv) -> int {
    lumen::cli::Diagnostics log{"lumen"};
    try {
        log.configure(argc, argv);
    } catch (const UsageError& e) {
        log.error(e);
        return 2;
    }
    const Args args{argv, static_cast<std::size_t>(argc)};
    if ((args.size() == 2 || args.size() == 3) && args.back() == std::string_view{"--help"}) {
        std::cout << usage << lumen::cli::log_usage << lumen::cli::device_usage
                  << lumen::cli::sampling_usage;
        return 0;
    }
    if (args.size() < 3) {
        std::cerr << usage << lumen::cli::log_usage << lumen::cli::device_usage
                  << lumen::cli::sampling_usage;
        return 2;
    }
    try {
        std::cout.exceptions(std::ios::badbit | std::ios::failbit);
        log.info("command=", args[1], " model=", args[2]);
        run(args[1], args[2], args.subspan(3), log);
        std::cout.flush();
        log.debug("completed ", args[1]);
    } catch (const UsageError& error) {
        log.error(error, args[1], " | ");
        std::cerr << usage << lumen::cli::log_usage << lumen::cli::device_usage
                  << lumen::cli::sampling_usage;
        return 2;
    } catch (const std::exception& error) {
        log.error(error, args[1], " | ", args[2], " | ");
        return 1;
    }
}
