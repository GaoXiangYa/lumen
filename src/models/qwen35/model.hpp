#pragma once

#include <ggufpp/document.hpp>

#include <cstdint>
#include <lumen/token.hpp>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace lumen::qwen35 {

enum class LayerKind { full_attention, delta_net };

struct ModelConfig {
    std::uint32_t max_context;
    std::uint32_t hidden;
    std::uint32_t intermediate;
    std::uint64_t vocab;
    std::uint32_t query_heads;
    std::uint32_t kv_heads;
    std::uint32_t head_dim;
    std::uint32_t rotary_dim;
    float rope_base;
    float rms_epsilon;
    std::uint32_t key_heads;
    std::uint32_t value_heads;
    std::uint32_t state_dim;
    std::uint32_t conv_kernel;
    std::uint32_t mtp_layers; // Trailing prediction blocks excluded from the text backbone.
    std::vector<LayerKind> layers;

    [[nodiscard]] auto value_width() const -> std::uint64_t {
        return std::uint64_t{value_heads} * state_dim;
    }

    // The depthwise convolution runs over concatenated Q, K and V channels.
    [[nodiscard]] auto conv_channels() const -> std::uint64_t {
        return 2ULL * key_heads * state_dim + value_width();
    }
};

struct StateBudget {
    std::uint64_t kv_per_token;
    std::uint64_t recurrent;
    std::uint64_t convolution;
    std::uint64_t total;
};

[[nodiscard]] auto read_config(const ggufpp::Document& doc) -> ModelConfig;
[[nodiscard]] auto estimate_state(const ModelConfig& config, std::uint32_t context) -> StateBudget;
[[nodiscard]] auto validate_model(const ggufpp::Document& doc,
                                  const ModelConfig& config) -> std::optional<TokenId>;
void validate_weights(const ggufpp::Document& doc, const ModelConfig& config);
[[nodiscard]] auto format_shape(std::span<const std::uint64_t> dimensions) -> std::string;

} // namespace lumen::qwen35
