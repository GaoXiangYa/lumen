#pragma once

#include "token.hpp"

#include <span>

namespace lumen {

// Scores must be finite. Equal maxima prefer the lowest token ID.
[[nodiscard]] auto greedy_sample(std::span<const float> logits) -> TokenId;

} // namespace lumen
