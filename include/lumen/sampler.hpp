#pragma once

#include "token.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace lumen {

struct SamplingOptions {
    double temperature = 0; // Zero selects the maximum without drawing a random number.
    std::size_t top_k = 0;  // Zero keeps the entire vocabulary.
    double top_p = 1;
    std::optional<std::uint64_t> seed{}; // Empty uses fresh entropy for stochastic sampling.

    void validate() const;
};

struct Candidate {
    TokenId id;
    double probability;
};

// Scores must be finite. Equal maxima prefer the lowest token ID.
[[nodiscard]] auto greedy_sample(std::span<const float> logits) -> TokenId;

// Return normalized probabilities in descending score order, breaking ties by ID.
[[nodiscard]] auto sampling_distribution(std::span<const float> logits,
                                         const SamplingOptions& options) -> std::vector<Candidate>;

} // namespace lumen
