#include "io/metadata.hpp"
#include "model.hpp"
#include <lumen/weight_reader.hpp>

#include <algorithm>
#include <initializer_list>
#include <stdexcept>

namespace lumen::qwen35 {

auto format_shape(std::span<const std::uint64_t> dimensions) -> std::string {
    std::string result = "[";
    for (const auto dim : dimensions) {
        if (result.size() > 1) {
            result += ", ";
        }
        result += std::to_string(dim);
    }
    return result + "]";
}

void validate_weights(const ggufpp::Document& doc, const ModelConfig& c) {
    // GGUF lists the contiguous (input) dimension first. Report every discrepancy
    // in one pass so a bad conversion can be diagnosed from a single invocation.
    std::string errors;
    const auto expect = [&](const std::string& name, std::initializer_list<std::uint64_t> shape) {
        const auto* tensor = doc.find_tensor(name);
        if (!tensor) {
            errors += "\n  missing tensor: " + name + " expected " + format_shape(shape);
        } else if (!std::ranges::equal(tensor->dimensions, shape)) {
            errors += "\n  " + name + ": expected " + format_shape(shape) + ", got " +
                      format_shape(tensor->dimensions);
        }
    };

    const auto hidden = c.hidden;
    expect("token_embd.weight", {hidden, c.vocab});
    expect("output_norm.weight", {hidden});
    if (doc.find_tensor("output.weight")) {
        expect("output.weight", {hidden, c.vocab});
    }

    for (std::size_t i = 0; i < c.layers.size(); ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        expect(prefix + "attn_norm.weight", {hidden});
        expect(prefix + "post_attention_norm.weight", {hidden});
        expect(prefix + "ffn_gate.weight", {hidden, c.intermediate});
        expect(prefix + "ffn_up.weight", {hidden, c.intermediate});
        expect(prefix + "ffn_down.weight", {c.intermediate, hidden});

        if (c.layers[i] == LayerKind::full_attention) {
            const auto q = c.query_heads * c.head_dim;
            const auto kv = c.kv_heads * c.head_dim;
            // The query projection includes one output gate per query element.
            if (doc.find_tensor(prefix + "attn_qkv.weight")) {
                expect(prefix + "attn_qkv.weight", {hidden, 2 * q + 2 * kv});
            } else {
                expect(prefix + "attn_q.weight", {hidden, 2 * q});
                expect(prefix + "attn_k.weight", {hidden, kv});
                expect(prefix + "attn_v.weight", {hidden, kv});
            }
            expect(prefix + "attn_q_norm.weight", {c.head_dim});
            expect(prefix + "attn_k_norm.weight", {c.head_dim});
            expect(prefix + "attn_output.weight", {q, hidden});
        } else {
            if (doc.find_tensor(prefix + "attn_qkv_gate.weight")) {
                expect(prefix + "attn_qkv_gate.weight",
                       {hidden, c.conv_channels() + c.value_width()});
            } else {
                expect(prefix + "attn_qkv.weight", {hidden, c.conv_channels()});
                expect(prefix + "attn_gate.weight", {hidden, c.value_width()});
            }
            expect(prefix + "ssm_conv1d.weight", {c.conv_kernel, c.conv_channels()});
            expect(prefix + "ssm_dt.bias", {c.value_heads});
            expect(prefix + "ssm_a", {c.value_heads});
            if (doc.find_tensor(prefix + "ssm_beta_alpha.weight")) {
                expect(prefix + "ssm_beta_alpha.weight", {hidden, 2 * c.value_heads});
            } else {
                expect(prefix + "ssm_alpha.weight", {hidden, c.value_heads});
                expect(prefix + "ssm_beta.weight", {hidden, c.value_heads});
            }
            expect(prefix + "ssm_norm.weight", {c.state_dim});
            expect(prefix + "ssm_out.weight", {c.value_width(), hidden});
        }
    }
    if (!errors.empty()) {
        throw std::runtime_error("invalid Qwen3.5 tensor directory:" + errors);
    }
}

auto validate_model(const ggufpp::Document& doc,
                    const ModelConfig& config) -> std::optional<TokenId> {
    validate_weights(doc, config);
    std::optional<TokenId> eos;
    constexpr auto eos_key = "tokenizer.ggml.eos_token_id";
    if (doc.find_metadata(eos_key)) {
        eos = metadata<TokenId>(doc, eos_key);
        if (*eos >= config.vocab) {
            throw std::runtime_error("tokenizer.ggml.eos_token_id outside vocabulary");
        }
    }
    const auto mtp_prefix = "blk." + std::to_string(config.layers.size()) + ".";
    for (const auto& tensor : doc.tensors()) {
        if (config.mtp_layers && tensor.name.starts_with(mtp_prefix)) {
            continue;
        }
        WeightReader::check_encoding(tensor);
    }
    return eos;
}
} // namespace lumen::qwen35
