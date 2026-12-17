#pragma once

#include <lumen/sampler.hpp>

#include <charconv>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace lumen::cli {

struct UsageError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

template <class T> auto parse_number(std::string_view text, const char* message) -> T {
    T value{};
    const auto* end = text.data() + text.size();
    const auto [next, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || next != end || !std::isfinite(value)) {
        throw UsageError(message);
    }
    return value;
}

inline constexpr std::string_view sampling_usage =
    "  Sampling: [--greedy] [--temperature T] [--top-k K] [--top-p P] [--seed N]\n"
    "            [--min-p P] [--repeat-penalty R] [--repeat-last-n N]\n"
    "  Min-p 0 and penalty 1 disable filtering and penalties. History defaults to 64 (0 = all).\n"
    "  Temperature 0 (default) is greedy. Use T > 0 for sampling. K=0 and P=1 disable filters.\n";

// Keep explicit zeros distinct from omitted flags when checking duplicates.
class SamplingArgs {
  public:
    void greedy() {
        if (greedy_) {
            throw UsageError("duplicate --greedy");
        }
        greedy_ = true;
    }

    auto parse(std::string_view flag, std::string_view value) -> bool {
        if (flag == "--temperature") {
            set(temperature_, flag, value);
        } else if (flag == "--top-k") {
            set(top_k_, flag, value);
        } else if (flag == "--top-p") {
            set(top_p_, flag, value);
        } else if (flag == "--min-p") {
            set(min_p_, flag, value);
        } else if (flag == "--repeat-penalty") {
            set(repeat_penalty_, flag, value);
        } else if (flag == "--repeat-last-n") {
            set(repeat_last_n_, flag, value);
        } else if (flag == "--seed") {
            set(seed_, flag, value);
        } else {
            return false;
        }
        return true;
    }

    [[nodiscard]] auto options() const -> SamplingOptions {
        SamplingOptions result;
        result.temperature = temperature_.value_or(result.temperature);
        result.top_k = top_k_.value_or(result.top_k);
        result.top_p = top_p_.value_or(result.top_p);
        result.seed = seed_;
        result.min_p = min_p_.value_or(result.min_p);
        result.repeat_penalty = repeat_penalty_.value_or(result.repeat_penalty);
        result.repeat_last_n = repeat_last_n_.value_or(result.repeat_last_n);
        try {
            result.validate();
        } catch (const std::invalid_argument& error) {
            throw UsageError(error.what());
        }
        if (greedy_ && result.temperature > 0) {
            throw UsageError("--greedy conflicts with positive --temperature");
        }
        return result;
    }

  private:
    template <class T>
    static void set(std::optional<T>& field, std::string_view flag, std::string_view value) {
        if (field) {
            throw UsageError("duplicate " + std::string{flag});
        }
        const auto message = "invalid value for " + std::string{flag};
        field = parse_number<T>(value, message.c_str());
    }

    bool greedy_ = false;
    std::optional<double> temperature_, top_p_, min_p_;
    std::optional<std::size_t> top_k_, repeat_last_n_;
    std::optional<float> repeat_penalty_;
    std::optional<std::uint64_t> seed_;
};

} // namespace lumen::cli
