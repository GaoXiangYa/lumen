#include "arguments.hpp"
#include "device.hpp"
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
    "       lumen graph MODEL.gguf\n"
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

void trace(const char* path, Args args) {
    std::optional<std::size_t> layers;
    lumen::cli::DeviceArgs device;
    while (args.size() >= 4) {
        const std::string_view flag = args[args.size() - 2];
        if (flag == "--layers" && !layers)
            layers = positive_number(args.back(), "--layers requires a positive integer");
        else if (flag != "--flash-attn" || !device.parse(flag, args.back()))
            throw UsageError("invalid or duplicate trace option: " + std::string{flag});
        args = args.first(args.size() - 2);
    }
    std::vector<lumen::TokenId> ids;
#ifdef LUMEN_TOKENIZER
    if (!args.empty() && args.front() == std::string_view{"--text"}) {
        ids = tokenize(path, args);
    } else
#endif
    {
        ids = parse_list<lumen::TokenId>(args, "--ids");
    }
    if (ids.empty()) {
        throw UsageError("trace needs at least one token");
    }

    auto sequence =
        lumen::CpuModel{path, 1, {}, device.attention()}.start_sequence(layers.value_or(4));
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

void generate(const char* path, Args args, bool chat = false) {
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
    const auto result = lumen::Engine{device.open(path)}.generate(ids, options);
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

void run(std::string_view command, const char* path, Args args) {
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (command == "inspect") {
        lumen::inspect(path, inspect_options(args), std::cout);
    } else if (command == "graph") {
        if (!args.empty())
            throw UsageError("graph expects only a GGUF path");
        lumen::builtin_models().load(path)->print_graph(std::cout);
#ifdef LUMEN_TOKENIZER
    } else if (command == "tokenize") {
        print_row<lumen::TokenId>(tokenize(path, args));
    } else if (command == "detokenize") {
        const auto ids = parse_list<lumen::TokenId>(args, "--ids");
        std::cout << lumen::Tokenizer{path}.decode(ids);
#endif
#ifdef LUMEN_CHAT
    } else if (command == "chat") {
        generate(path, args, true);
#endif
    } else if (command == "trace") {
        trace(path, args);
    } else if (command == "generate") {
        generate(path, args);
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
    const Args args{argv, static_cast<std::size_t>(argc)};
    if ((args.size() == 2 || args.size() == 3) && args.back() == std::string_view{"--help"}) {
        std::cout << usage << lumen::cli::device_usage << lumen::cli::sampling_usage;
        return 0;
    }
    if (args.size() < 3) {
        std::cerr << usage << lumen::cli::device_usage << lumen::cli::sampling_usage;
        return 2;
    }
    try {
        run(args[1], args[2], args.subspan(3));
    } catch (const UsageError& error) {
        std::cerr << error.what() << '\n'
                  << usage << lumen::cli::device_usage << lumen::cli::sampling_usage;
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "lumen: " << args[2] << ": " << error.what() << '\n';
        return 1;
    }
}
