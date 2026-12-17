#pragma once

#include "evaluation.hpp"

namespace lumen::eval {
[[nodiscard]] auto record_llama(const std::filesystem::path& path, const Plan& plan,
                                int threads) -> Reference;
} // namespace lumen::eval
