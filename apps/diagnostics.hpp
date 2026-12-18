#pragma once

#include "arguments.hpp"
#include <lumen/cache.hpp>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <new>
#include <optional>
#include <utility>

namespace lumen::cli {

inline constexpr std::string_view log_usage =
    "  Global: --log-level error|warn|info|debug (first or last option, default warn)\n"
    "          LUMEN_LOG_LEVEL sets the default. Diagnostics go to stderr.\n";

class Diagnostics {
  public:
    explicit Diagnostics(std::string_view tool) : tool_(tool) {}

    // Accept global options only at the ends. Do not scan message or prompt values.
    void configure(int& argc, char** argv) {
        // A failed report stream must not throw again when stderr prints the cause.
        std::cerr.tie(nullptr);
        std::optional<std::string_view> level;
        if (argc > 1 && std::string_view{argv[1]} == "--log-level") {
            if (argc < 3)
                throw UsageError("missing --log-level value");
            level = argv[2];
            for (int i = 1; i < argc - 2; ++i)
                argv[i] = argv[i + 2];
            argc -= 2;
        }
        if (argc >= 3 && std::string_view{argv[argc - 2]} == "--log-level") {
            if (level)
                throw UsageError("duplicate --log-level");
            level = argv[argc - 1];
            argc -= 2;
        }
        if (!level) {
            if (const char* env = std::getenv("LUMEN_LOG_LEVEL"))
                level = env;
        }
        if (!level || *level == "warn")
            level_ = Level::warn;
        else if (*level == "error")
            level_ = Level::error;
        else if (*level == "info")
            level_ = Level::info;
        else if (*level == "debug")
            level_ = Level::debug;
        else
            throw UsageError("--log-level expects error, warn, info or debug");
    }

    template <class... Args> void info(const Args&... args) const {
        if (level_ >= Level::info)
            line("info", args...);
    }
    template <class... Args> void debug(const Args&... args) const {
        if (level_ >= Level::debug)
            line("debug", args...);
    }
    template <class... Args> void warn(const Args&... args) const {
        if (level_ >= Level::warn)
            line("warn", args...);
    }
    template <class... Args> void error(const std::exception& e, const Args&... context) const {
        if (!std::cout) {
            std::cout.exceptions(std::ios::goodbit);
            line("error", context...,
                 "cannot write stdout, check output destination and free space");
            return;
        }
        line("error", context..., e.what());
        cause(e);
    }

  private:
    enum class Level { error, warn, info, debug };
    Level level_ = Level::warn;
    std::string_view tool_;

    template <class... Args> void line(std::string_view level, const Args&... args) const {
        std::cerr << '[' << level << "] " << tool_ << " | ";
        (std::cerr << ... << args) << '\n';
    }
    void cause(const std::exception& e) const {
        if (dynamic_cast<const CacheExhausted*>(&e))
            line("hint", "Reduce active requests or context length, or increase the cache budget.");
        else if (dynamic_cast<const std::bad_alloc*>(&e))
            line("hint", "Insufficient memory. Try fewer layers or a smaller model.");
        try {
            std::rethrow_if_nested(e);
        } catch (const std::exception& nested) {
            line("cause", nested.what());
            cause(nested);
        } catch (...) {
            line("cause", "non-standard exception");
        }
    }
};
} // namespace lumen::cli
