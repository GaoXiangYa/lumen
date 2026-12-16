// A tiny, independent GGUF writer for directory tests. Most payloads are zeroes.
#include "gguf_sample.hpp"
#include "bpe_vocab.hpp"

#include <bit>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>

namespace lumen::test {
namespace {
using Bytes = std::string;

void u32(Bytes& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<char>(value & 0xffU));
        value >>= 8;
    }
}

void u64(Bytes& out, std::uint64_t value) {
    u32(out, static_cast<std::uint32_t>(value));
    u32(out, static_cast<std::uint32_t>(value >> 32));
}

void string_field(Bytes& out, std::string_view text) {
    u64(out, text.size());
    out.append(text);
}

void align(Bytes& bytes) {
    while (bytes.size() % 32 != 0) {
        bytes.push_back('\0');
    }
}

} // namespace

auto make_gguf(Sample sample) -> std::string {
    Bytes metadata;
    std::uint64_t entries = 0;
    const auto field = [&](std::string_view key, std::uint32_t type) {
        ++entries;
        string_field(metadata, key);
        u32(metadata, type);
    };
    const auto dimension = [&](const std::string& name, std::uint32_t value) {
        field("qwen35." + name, 4); // UINT32
        u32(metadata, value);
    };

    field("general.architecture", 8);
    string_field(metadata, sample == Sample::wrong_arch ? "qwen35moe" : "qwen35");
    if (sample == Sample::tokenizer) {
        const BpeVocab vocab;
        field("tokenizer.ggml.model", 8);
        string_field(metadata, "gpt2");
        field("tokenizer.ggml.pre", 8);
        string_field(metadata, "qwen35");
        const auto strings = [&](std::string_view key, const auto& values) {
            field(key, 9);
            u32(metadata, 8);
            u64(metadata, values.size());
            for (const auto& value : values) {
                string_field(metadata, value);
            }
        };
        strings("tokenizer.ggml.tokens", vocab.tokens);
        strings("tokenizer.ggml.merges", vocab.merges);
        field("tokenizer.ggml.token_type", 9);
        u32(metadata, 5); // INT32[]
        u64(metadata, vocab.types.size());
        for (const auto type : vocab.types) {
            u32(metadata, static_cast<std::uint32_t>(type));
        }
        field("tokenizer.ggml.eos_token_id", 4);
        u32(metadata, 261);
        Bytes header = "GGUF";
        u32(header, 3);
        u64(header, 0);
        u64(header, entries);
        return header + metadata;
    }
    field("tokenizer.ggml.tokens", 9);
    u32(metadata, 8); // STRING[]
    u64(metadata, 3);
    for (const auto* token : {"a", "b", "c"}) {
        string_field(metadata, token);
    }
    const bool fused = sample == Sample::fused_decoder;
    const bool decoder = fused || sample == Sample::decoder;
    const unsigned blocks = decoder ? 4 : 2;
    dimension("block_count", blocks);
    dimension("context_length", 16);
    dimension("embedding_length", 4);
    dimension("feed_forward_length", 8);
    dimension("attention.head_count", 2);
    dimension("attention.head_count_kv", 1);
    dimension("attention.key_length", 2);
    dimension("attention.value_length", 2);
    dimension("rope.dimension_count", 2);
    field("qwen35.rope.freq_base", 6);
    u32(metadata, std::bit_cast<std::uint32_t>(10000.F));
    field("qwen35.attention.layer_norm_rms_epsilon", 6);
    u32(metadata, std::bit_cast<std::uint32_t>(1e-6F));
    dimension("ssm.group_count", 1);
    dimension("ssm.time_step_rank", 2);
    dimension("ssm.state_size", 2);
    dimension("ssm.inner_size", 4);
    dimension("ssm.conv_kernel", 3);
    const bool explicit_layers = sample == Sample::explicit_layers;
    dimension("full_attention_interval", sample == Sample::zero_interval ? 0 : blocks);
    if (explicit_layers) {
        field("qwen35.attention.recurrent_layers", 9);
        u32(metadata, 7); // BOOL[]
        u64(metadata, 2);
        metadata.append("\0\1", 2);
    }

    Bytes directory;
    Bytes data;
    std::uint64_t tensors = 0;
    std::size_t element = 0;
    const auto tensor = [&](const std::string& name, std::initializer_list<std::uint32_t> shape,
                            bool bf16 = false) {
        ++tensors;
        string_field(directory, name);
        u32(directory, static_cast<std::uint32_t>(shape.size()));
        std::size_t bytes = bf16 ? 2 : 4;
        for (auto dim : shape) {
            u64(directory, dim);
            bytes *= dim;
        }
        u32(directory, bf16 ? (sample == Sample::unsupported_encoding ? 1 : 30) : 0);
        align(data);
        u64(directory, data.size());
        if (decoder && name.starts_with("blk.")) {
            // A deterministic, nonzero stream shared by split and fused layouts.
            // The running element index ignores GGUF alignment padding.
            for (std::size_t i = 0; i < bytes / sizeof(float); ++i) {
                const float value =
                    name.ends_with("norm.weight") ? 1.F
                    : name.ends_with("ssm_a")
                        ? -1.F
                        : static_cast<float>(static_cast<int>((element * 17 + 5) % 37) - 18) / 32.F;
                u32(data, std::bit_cast<std::uint32_t>(value));
                ++element;
            }
        } else {
            data.resize(data.size() + bytes);
        }
    };
    tensor("token_embd.weight", {4, 3}, true);
    if (sample == Sample::numeric || explicit_layers || decoder) {
        // Three non-square embedding rows stored as little-endian BF16.
        data.clear();
        for (float value : {1.F, -2.F, 0.5F, 0.F, 0.F, 1.F, 0.F, 2.F, -1.F, 0.F, 2.F, 1.F}) {
            const auto bits = std::bit_cast<std::uint32_t>(value);
            data.push_back(static_cast<char>(bits >> 16));
            data.push_back(static_cast<char>(bits >> 24));
        }
    }
    tensor("output_norm.weight", {4});
    if (sample == Sample::numeric || explicit_layers || decoder) {
        data.resize(data.size() - 4 * sizeof(float));
        for (float value : {0.125F, -3.5F, 2.F, 1.F}) {
            u32(data, std::bit_cast<std::uint32_t>(value));
        }
    }
    if (explicit_layers) {
        tensor("output.weight", {4, 3});
        data.resize(data.size() - 12 * sizeof(float));
        for (float value : {1.F, 0.F, 0.F, 0.F, 0.F, 0.F, 0.F, -1.F, 1.F, 2.F, 3.F, 4.F}) {
            u32(data, std::bit_cast<std::uint32_t>(value));
        }
    }
    for (unsigned i = 0; i < blocks; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        tensor(prefix + "attn_norm.weight", {4});
        tensor(prefix + "post_attention_norm.weight", {4});
        tensor(prefix + "ffn_gate.weight", {4, 8});
        tensor(prefix + "ffn_up.weight", {4, 8});
        tensor(prefix + "ffn_down.weight", {8, 4});
    }

    for (unsigned i = 0; i + 1 < blocks; ++i) {
        const auto linear = "blk." + std::to_string(explicit_layers ? 1U : i) + ".";
        if (fused) {
            tensor(linear + "attn_qkv_gate.weight", {4, 12});
        } else {
            tensor(linear + "attn_qkv.weight", {4, 8});
            tensor(linear + "attn_gate.weight", {4, 4});
        }
        tensor(linear + "ssm_conv1d.weight", {3, 8});
        tensor(linear + "ssm_dt.bias", {2});
        if (sample != Sample::bad_weights) {
            tensor(linear + "ssm_a", {2});
        }
        if (fused) {
            tensor(linear + "ssm_beta_alpha.weight", {4, 4});
        } else {
            tensor(linear + "ssm_beta.weight", {4, 2});
            tensor(linear + "ssm_alpha.weight", {4, 2});
        }
        tensor(linear + "ssm_norm.weight", {2});
        tensor(linear + "ssm_out.weight", {4, 4});
    }

    const auto full = "blk." + std::to_string(explicit_layers ? 0U : blocks - 1) + ".";
    if (fused) {
        tensor(full + "attn_qkv.weight", {4, 12});
    } else {
        if (sample == Sample::bad_weights) {
            tensor(full + "attn_q.weight", {8, 4});
        } else {
            tensor(full + "attn_q.weight", {4, 8});
        }
        tensor(full + "attn_k.weight", {4, 2});
        tensor(full + "attn_v.weight", {4, 2});
    }
    tensor(full + "attn_q_norm.weight", {2});
    tensor(full + "attn_k_norm.weight", {2});
    tensor(full + "attn_output.weight", {4, 4});

    Bytes header = "GGUF";
    u32(header, sample == Sample::wrong_version ? 2 : 3);
    u64(header, tensors);
    u64(header, entries);
    header += metadata + directory;
    align(header);
    header += data;
    return header;
}

} // namespace lumen::test
