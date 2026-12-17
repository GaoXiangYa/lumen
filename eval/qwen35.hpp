#pragma once

#include "evaluation.hpp"

#include <string_view>

namespace lumen::eval {

// Five llama.cpp decisions for the two specific GGUFs recorded in the README.
[[nodiscard]] auto qwen35_reference(std::string_view sha256) -> Reference;

} // namespace lumen::eval
