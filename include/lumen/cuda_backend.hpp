#pragma once

#include "backend.hpp"
#include <filesystem>

namespace lumen {
// Available when built with LUMEN_CUDA. The public API uses no CUDA headers.
[[nodiscard]] auto
make_cuda_backend(const std::filesystem::path& path, std::size_t prefill_chunk = 32,
                  CacheOptions cache = {},
                  AttentionMode attention = AttentionMode::standard) -> std::unique_ptr<Backend>;
[[nodiscard]] auto cuda_layer_count(const Backend& backend) -> std::size_t;
// Explicit diagnostic transfer of the latest hidden vectors, in layer order.
[[nodiscard]] auto
cuda_hidden_layers(const BackendSequence& sequence) -> std::vector<std::vector<float>>;
} // namespace lumen
