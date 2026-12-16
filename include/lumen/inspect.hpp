#pragma once

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <optional>

namespace lumen {

struct InspectOptions {
    std::optional<std::uint32_t> context; // Default to min(model context, 4096).
    bool list_tensors = false;
};

// Validate the GGUF directory without loading weight payloads. Throws on invalid input.
void inspect(const std::filesystem::path& path, const InspectOptions& options, std::ostream& out);

} // namespace lumen
