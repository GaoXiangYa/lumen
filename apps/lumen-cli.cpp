#include "arguments.hpp"
#include "device.hpp"
#include "diagnostics.hpp"
#include "utf8_stream.hpp"
#include <lumen/chat_template.hpp>
#include <lumen/engine.hpp>
#include <lumen/tokenizer.hpp>

#include <charconv>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {
constexpr std::string_view usage =
    "Usage: lumen-cli [MODEL.gguf] [options]\n"
    "  -m, --model PATH        GGUF file (default: LUMEN_MODEL or ask in terminal)\n"
    "  -p, --prompt TEXT       Ask an initial question, then read further turns from stdin\n"
    "  -s, --system TEXT       System message retained by /clear\n"
    "  -n, --max-new-tokens N  Maximum generated tokens per turn (default: 256)\n"
    "  -c, --context N         Total context in tokens (default: model limit)\n"
    "      --show-reuse        Report reused and newly prefilled prompt tokens on stderr\n"
    "      --thinking MODE     auto, on or off (default: auto)\n";
constexpr std::string_view commands =
    "/help  Show commands     /clear  Clear history     /exit  Quit\n"
    "/thinking auto|on|off    Ctrl+C  Cancel the current reply\n";

auto is_terminal() -> bool {
#ifdef _WIN32
    return _isatty(_fileno(stdin)) && _isatty(_fileno(stderr));
#else
    return isatty(fileno(stdin)) && isatty(fileno(stderr));
#endif
}

struct Config {
    lumen::cli::Diagnostics log{"lumen-cli"};
    std::filesystem::path model;
    std::optional<std::string> system, prompt;
    lumen::ChatOptions chat;
    lumen::GenerationOptions generation;
    lumen::cli::DeviceArgs device;
    bool show_reuse = false;
};

auto thinking(std::string_view mode) -> std::optional<bool> {
    if (mode == "auto") {
        return std::nullopt;
    }
    if (mode == "on" || mode == "off") {
        return mode == "on";
    }
    throw std::invalid_argument("thinking expects auto, on or off");
}

auto positive(std::string_view flag, std::string_view value) -> std::size_t {
    std::size_t n{};
    const auto end = value.data() + value.size();
    const auto [ptr, error] = std::from_chars(value.data(), end, n);
    if (error != std::errc{} || ptr != end || n == 0) {
        throw std::invalid_argument(std::string{flag} + " requires a positive integer");
    }
    return n;
}

auto parse(int argc, char** argv) -> Config {
    Config config;
    config.log.configure(argc, argv);
    lumen::cli::SamplingArgs sampling;
    config.generation.max_new_tokens = 256;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            std::cout << usage << lumen::cli::log_usage << lumen::cli::device_usage
                      << lumen::cli::sampling_usage << commands;
            std::exit(0);
        }
        if (flag == "--show-reuse" && !config.show_reuse) {
            config.show_reuse = true;
            continue;
        }
        if (flag == "--greedy") {
            sampling.greedy();
            continue;
        }
        if (!flag.starts_with('-') && config.model.empty()) {
            config.model = flag;
            continue;
        }
        if (++i == argc) {
            throw std::invalid_argument("missing value or invalid option: " + std::string{flag});
        }
        const std::string_view value = argv[i];
        if (sampling.parse(flag, value) || config.device.parse(flag, value)) {
            continue;
        }
        if ((flag == "-m" || flag == "--model") && config.model.empty()) {
            config.model = value;
        } else if (flag == "-p" || flag == "--prompt") {
            config.prompt = value;
        } else if (flag == "-s" || flag == "--system") {
            config.system = value;
        } else if (flag == "-n" || flag == "--max-new-tokens") {
            config.generation.max_new_tokens = positive(flag, value);
        } else if (flag == "-c" || flag == "--context") {
            config.generation.context = positive(flag, value);
        } else if (flag == "--thinking") {
            config.chat.enable_thinking = thinking(value);
        } else {
            throw std::invalid_argument("invalid option: " + std::string{flag});
        }
    }
    config.generation.sampling = sampling.options();
    if (config.model.empty()) {
        if (const auto* path = std::getenv("LUMEN_MODEL")) {
            config.model = path;
        }
    }
    if (config.model.empty() && is_terminal()) {
        std::cerr << "GGUF model path: " << std::flush;
        std::string path;
        std::getline(std::cin, path);
        config.model = path;
    }
    if (config.model.empty()) {
        throw std::invalid_argument("provide a GGUF path or set LUMEN_MODEL");
    }
    return config;
}

volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }

// Only intercept Ctrl+C during a turn. No I/O or model operations in the handler.
class ReplyGuard {
  public:
    ReplyGuard() {
        interrupted = 0;
        previous_ = std::signal(SIGINT, interrupt);
    }
    void show_status() {
        if (is_terminal()) {
            waiting_ = true;
            std::cerr << "Processing..." << std::flush;
        }
    }
    void clear_status() {
        if (waiting_) {
            std::cerr << "\r             \r" << std::flush;
            waiting_ = false;
        }
    }
    ~ReplyGuard() {
        clear_status();
        if (previous_ != SIG_ERR) {
            std::signal(SIGINT, previous_);
        }
    }

  private:
    bool waiting_ = false;
    void (*previous_)(int);
};

class Conversation {
  public:
    explicit Conversation(const Config& config)
        : log_{config.log}, chat_{lumen::ChatTemplate::from_gguf(config.model)},
          tokenizer_{config.model}, engine_{config.device.open(config.model)},
          session_{engine_.start_session()}, options_{config.generation},
          chat_options_{config.chat}, show_reuse_{config.show_reuse} {
        log_.info("backend=", engine_.backend_info().name, " context=", engine_.max_context());
        if (options_.context && *options_.context > engine_.max_context()) {
            throw std::invalid_argument("context exceeds model limit of " +
                                        std::to_string(engine_.max_context()));
        }
        if (config.system) {
            history_.push_back({lumen::ChatRole::system, *config.system});
        }
    }

    void clear() {
        session_.reset();
        const bool system = !history_.empty() && history_.front().role == lumen::ChatRole::system;
        history_.resize(system ? 1 : 0);
    }

    void set_thinking(std::string_view mode) { chat_options_.enable_thinking = thinking(mode); }

    void reply(const std::string& line) {
        ReplyGuard guard;
        // Commit a complete pair only after successful generation.
        auto messages = history_;
        messages.push_back({lumen::ChatRole::user, line});
        // Templates can rewrite earlier replies, and BPE can merge across a
        // message boundary. Only the freshly encoded full prompt is authoritative.
        const auto ids = tokenizer_.encode(chat_.render(messages, chat_options_));
        if (ids.size() >= options_.context.value_or(engine_.max_context())) {
            throw std::length_error("context full, use /clear or shorten your message");
        }
        lumen::cli::Utf8Stream stream;
        std::string answer;
        auto options = options_;
        options.should_stop = [] { return interrupted != 0; };
        options.on_token = [&](lumen::TokenId id) {
            const auto text = stream.push(tokenizer_.decode(std::span{&id, 1}));
            if (!text.empty()) {
                guard.clear_status();
                std::cout << text << std::flush;
                answer += text;
            }
        };
        log_.debug("prompt_tokens=", ids.size(), " history_messages=", history_.size());
        guard.show_status();
        const auto result = session_.generate(ids, options);
        guard.clear_status();
        if (!answer.ends_with('\n')) {
            std::cout << '\n' << std::flush;
        }
        log_.info("generated=", result.tokens.size(), " reused=", result.reused_tokens,
                  " prefill=", ids.size() - result.reused_tokens);
        if (result.stop_reason == lumen::StopReason::cancelled) {
            std::cerr << "[cancelled]\n";
            return;
        }
        if (show_reuse_) {
            std::cerr << "[reused=" << result.reused_tokens
                      << " prefill=" << ids.size() - result.reused_tokens << "]\n";
        }
        if (result.stop_reason == lumen::StopReason::context) {
            std::cerr << "[context full, use /clear]\n";
        } else if (result.stop_reason == lumen::StopReason::max_new_tokens) {
            std::cerr << "[token limit reached]\n";
        }
        messages.push_back({lumen::ChatRole::assistant, std::move(answer)});
        history_ = std::move(messages);
    }

  private:
    lumen::cli::Diagnostics log_;
    lumen::ChatTemplate chat_;
    lumen::Tokenizer tokenizer_;
    lumen::Engine engine_;
    lumen::Session session_;
    lumen::GenerationOptions options_;
    lumen::ChatOptions chat_options_;
    bool show_reuse_;
    std::vector<lumen::ChatMessage> history_;
};

auto run(const Config& config) -> int {
    const bool terminal = is_terminal();
    if (terminal) {
        std::cerr << "Lumen  /  " << config.model.filename().string() << "\n"
                  << "/help for commands  ·  /clear to start over  ·  /exit to quit\n\n";
    }
    Conversation conversation{config};
    if (config.prompt) {
        if (terminal) {
            std::cerr << "> " << *config.prompt << '\n';
        }
        conversation.reply(*config.prompt);
    }
    int status = 0;
    std::string line;
    while (true) {
        if (terminal) {
            std::cerr << "> " << std::flush;
        }
        if (!std::getline(std::cin, line)) {
            if (terminal) {
                std::cerr << '\n';
            }
            return std::cin.eof() ? status : 1;
        }
        if (line.ends_with('\r')) {
            line.pop_back();
        }
        if (line.find_first_not_of(" \t") == std::string::npos) {
            continue;
        }
        try {
            if (line == "/exit" || line == "/quit" || line == "/bye") {
                return status;
            }
            if (line == "/clear" || line == "/reset") {
                conversation.clear();
                std::cerr << "[history cleared]\n";
            } else if (line == "/help") {
                std::cerr << commands;
            } else if (line == "/thinking") {
                std::cerr << "Usage: /thinking auto|on|off\n";
            } else if (line.starts_with("/thinking ")) {
                const auto mode = std::string_view{line}.substr(10);
                conversation.set_thinking(mode);
                std::cerr << "[thinking " << mode << "]\n";
            } else {
                conversation.reply(line);
            }
        } catch (const std::exception& error) {
            config.log.error(error, "turn | ");
            if (!std::cout)
                return 1;
            if (!terminal) {
                status = 1;
            }
        }
    }
}
} // namespace

auto main(int argc, char** argv) -> int {
    Config config;
    try {
        config = parse(argc, argv);
    } catch (const std::invalid_argument& error) {
        config.log.error(error);
        std::cerr << usage << lumen::cli::log_usage << lumen::cli::device_usage
                  << lumen::cli::sampling_usage;
        return 2;
    }
    try {
        std::cout.exceptions(std::ios::badbit | std::ios::failbit);
        return run(config);
    } catch (const std::exception& error) {
        config.log.error(error, config.model, " | ");
        return 1;
    }
}
