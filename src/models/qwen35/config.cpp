#include "io/metadata.hpp"
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace lumen::qwen35 {
namespace {

auto read_layers(const ggufpp::Document& doc, std::uint32_t count,
                 std::uint32_t mtp) -> std::vector<LayerKind> {
    constexpr auto key = "qwen35.attention.recurrent_layers";
    std::vector<LayerKind> layers(count, LayerKind::delta_net);
    if (doc.find_metadata(key)) {
        const auto* flags = metadata<ggufpp::MetadataArray>(doc, key).get_if<bool>();
        if (!flags || flags->size() != count + mtp) {
            throw std::runtime_error(
                "qwen35.attention.recurrent_layers: expected one bool per layer");
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (!(*flags)[i]) {
                layers[i] = LayerKind::full_attention;
            }
        }
    } else {
        // Qwen3.5 uses every fourth block for full attention by default.
        constexpr auto interval_key = "qwen35.full_attention_interval";
        const auto interval =
            doc.find_metadata(interval_key) ? metadata<std::uint32_t>(doc, interval_key) : 4U;
        if (interval == 0 || interval > count) {
            throw std::runtime_error("qwen35.full_attention_interval must be in [1, block_count]");
        }
        for (std::size_t i = interval - 1; i < count; i += interval) {
            layers[i] = LayerKind::full_attention;
        }
    }
    return layers;
}

} // namespace

auto read_config(const ggufpp::Document& doc) -> ModelConfig {
    if (doc.version() != 3) {
        throw std::runtime_error("expected GGUF v3, got v" + std::to_string(doc.version()));
    }
    const auto& arch = metadata<std::string>(doc, "general.architecture");
    if (arch != "qwen35") {
        throw std::runtime_error("general.architecture: expected qwen35, got " + arch);
    }
    if (doc.find_metadata("split.count") && metadata<std::uint16_t>(doc, "split.count") != 1) {
        throw std::runtime_error("split GGUF is unsupported; provide a single GGUF file");
    }
    // Bound dimensions by the largest supported dense model before doing shape arithmetic.
    const auto dimension = [&](std::string_view name, std::uint32_t maximum) {
        const auto key = "qwen35." + std::string{name};
        const auto value = metadata<std::uint32_t>(doc, key);
        if (value == 0 || value > maximum) {
            throw std::runtime_error(key + ": expected 1.." + std::to_string(maximum) + ", got " +
                                     std::to_string(value));
        }
        return value;
    };
    const auto positive_float = [&](std::string_view key) {
        const auto value = metadata<float>(doc, key);
        if (!std::isfinite(value) || value <= 0) {
            throw std::runtime_error(std::string{key} + ": expected a positive finite float");
        }
        return value;
    };
    // Newer files count a trailing MTP block in block_count. Ordinary decoding
    // ends before it, including when interpreting explicit recurrent-layer flags.
    constexpr auto mtp_key = "qwen35.nextn_predict_layers";
    const auto mtp = doc.find_metadata(mtp_key) ? metadata<std::uint32_t>(doc, mtp_key) : 0U;
    if (mtp > 1) {
        throw std::runtime_error("qwen35.nextn_predict_layers: expected 0 or 1");
    }
    const auto blocks = dimension("block_count", 32 + mtp);
    if (mtp && (blocks <= mtp || !doc.find_tensor("blk." + std::to_string(blocks - mtp) +
                                                  ".nextn.eh_proj.weight"))) {
        throw std::runtime_error("qwen35.nextn_predict_layers: expected a trailing MTP block");
    }
    const auto& tokens = metadata<ggufpp::MetadataArray>(doc, "tokenizer.ggml.tokens");
    if (tokens.element_type() != ggufpp::value_type::string || tokens.size() == 0) {
        throw std::runtime_error("tokenizer.ggml.tokens: expected a nonempty string array");
    }

    ModelConfig config{
        .max_context = dimension("context_length", std::numeric_limits<std::uint32_t>::max()),
        .hidden = dimension("embedding_length", 4096),
        .intermediate = dimension("feed_forward_length", 12288),
        .vocab = tokens.size(),
        .query_heads = dimension("attention.head_count", 16),
        .kv_heads = dimension("attention.head_count_kv", 4),
        .head_dim = dimension("attention.key_length", 256),
        .rotary_dim = dimension("rope.dimension_count", 256),
        .rope_base = positive_float("qwen35.rope.freq_base"),
        .rms_epsilon = positive_float("qwen35.attention.layer_norm_rms_epsilon"),
        .key_heads = dimension("ssm.group_count", 16),
        .value_heads = dimension("ssm.time_step_rank", 32),
        .state_dim = dimension("ssm.state_size", 128),
        .conv_kernel = dimension("ssm.conv_kernel", 4),
        .mtp_layers = mtp,
        .layers = read_layers(doc, blocks - mtp, mtp),
    };
    if (dimension("attention.value_length", 256) != config.head_dim ||
        config.query_heads % config.kv_heads != 0) {
        throw std::runtime_error(
            "attention requires equal key/value lengths and head_count divisible by head_count_kv");
    }
    if (config.rotary_dim > config.head_dim || config.rotary_dim % 2 != 0) {
        throw std::runtime_error(
            "rope.dimension_count must be even and at most attention.key_length");
    }
    if (config.value_heads % config.key_heads != 0 ||
        dimension("ssm.inner_size", 4096) != config.value_width()) {
        throw std::runtime_error("ssm requires time_step_rank divisible by group_count and "
                                 "inner_size = time_step_rank * state_size");
    }
    return config;
}

auto estimate_state(const ModelConfig& config, std::uint32_t context) -> StateBudget {
    if (context == 0 || context > config.max_context) {
        throw std::invalid_argument("context: expected 1.." + std::to_string(config.max_context) +
                                    ", got " + std::to_string(context));
    }
    const auto full =
        static_cast<std::uint64_t>(std::ranges::count(config.layers, LayerKind::full_attention));
    const auto linear = config.layers.size() - full;
    // K and V use two bytes per element. DeltaNet retains one FP32 matrix per
    // value head and the previous kernel_size - 1 inputs per convolution channel.
    const auto kv = full * 2 * config.kv_heads * config.head_dim * 2;
    const auto recurrent = linear * config.value_width() * config.state_dim * 4;
    const auto conv = linear * (config.conv_kernel - 1) * config.conv_channels() * 4;
    return {kv, recurrent, conv, kv * context + recurrent + conv};
}

} // namespace lumen::qwen35
