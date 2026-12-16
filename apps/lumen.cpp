#include <lumen/inspect.hpp>

#include <charconv>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>

namespace {
constexpr std::string_view usage =
    "Usage: lumen inspect MODEL.gguf [--context N] [--tensors]\n"
    "  --context N  Estimate per-request state for N positions (default up to 4096)\n"
    "  --tensors    List names, GGUF dimensions, encodings, byte sizes and offsets\n";

auto parse_context(std::string_view text) -> std::uint32_t {
    std::uint32_t value{};
    const auto* end = text.data() + text.size();
    const auto [next, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || next != end || value == 0) {
        throw std::invalid_argument("--context requires a positive integer");
    }
    return value;
}
} // namespace

auto main(int argc, char** argv) -> int {
    const std::span args{argv, static_cast<std::size_t>(argc)};
    if ((args.size() == 2 && args[1] == std::string_view{"--help"}) ||
        (args.size() == 3 && args[1] == std::string_view{"inspect"} &&
         args[2] == std::string_view{"--help"})) {
        std::cout << usage;
        return 0;
    }
    if (args.size() < 3 || args[1] != std::string_view{"inspect"}) {
        std::cerr << usage;
        return 2;
    }

    lumen::InspectOptions options;
    try {
        for (std::size_t i = 3; i < args.size(); ++i) {
            const std::string_view flag = args[i];
            if (flag == "--tensors") {
                options.list_tensors = true;
            } else if (flag == "--context" && i + 1 < args.size() && !options.context) {
                options.context = parse_context(args[++i]);
            } else {
                std::cerr << "Invalid argument: " << flag << '\n' << usage;
                return 2;
            }
        }
    } catch (const std::invalid_argument& error) {
        std::cerr << error.what() << '\n' << usage;
        return 2;
    }

    try {
        lumen::inspect(args[2], options, std::cout);
    } catch (const std::exception& error) {
        std::cerr << "lumen: " << args[2] << ": " << error.what() << '\n';
        return 1;
    }
}
