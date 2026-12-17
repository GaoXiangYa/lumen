#pragma once

#include <filesystem>
#include <string>

namespace lumen::eval {
[[nodiscard]] auto sha256(const std::filesystem::path& path) -> std::string;
} // namespace lumen::eval
