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
constexpr std::uint32_t f32 = 0, f16 = 1, i16 = 25, bf16 = 30;

void u16(Bytes& out, std::uint16_t value) {
    out.push_back(static_cast<char>(value & 0xffU));
    out.push_back(static_cast<char>(value >> 8));
}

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
    if (sample == Sample::classroom) {
        // Independent architecture with one FP32 matrix and no qwen35 metadata.
        Bytes file = "GGUF";
        u32(file, 3);
        u64(file, 1);
        u64(file, 1);
        string_field(file, "general.architecture");
        u32(file, 8);
        string_field(file, "classroom");
        string_field(file, "transition.weight");
        u32(file, 2);
        u64(file, 3);
        u64(file, 3);
        u32(file, f32);
        u64(file, 0);
        align(file);
        for (float x : {0.F, -1.F, 2.F, 2.F, 0.F, -1.F, -1.F, 2.F, 0.F})
            u32(file, std::bit_cast<std::uint32_t>(x));
        return file;
    }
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
    const bool generation = sample == Sample::generation || sample == Sample::session;
    std::uint32_t vocab_size = 3;
    if (sample == Sample::tokenizer || generation) {
        BpeVocab vocab;
        if (sample == Sample::session) {
            // Preserve the generated b and c as separate IDs when re-encoding history.
            vocab.merges = {"1 2"};
        }
        vocab_size = static_cast<std::uint32_t>(vocab.tokens.size());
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
        if (!generation) {
            Bytes header = "GGUF";
            u32(header, 3);
            u64(header, 0);
            u64(header, entries);
            return header + metadata;
        }
        // End the prompt with "a" to drive the existing a -> b -> c -> EOS weights.
        field("tokenizer.chat_template", 8);
        // The session fixture restores the assistant marker for old turns but
        // drops the optional thinking marker, exercising both reuse and replay.
        std::string chat = "{% for m in messages %}";
        if (sample == Sample::session) {
            chat += "{% if m.role == 'assistant' %}a{% endif %}";
        }
        chat += "{{ m.content }}{{ eos_token }}{% endfor %}"
                "{% if enable_thinking is defined and enable_thinking %}<think>{% endif %}"
                "{% if add_generation_prompt %}a{% endif %}";
        string_field(metadata, chat);
    } else {
        field("tokenizer.ggml.tokens", 9);
        u32(metadata, 8); // STRING[]
        u64(metadata, vocab_size);
        for (const auto* token : {"a", "b", "c"}) {
            string_field(metadata, token);
        }
    }
    const bool fused = sample == Sample::fused_decoder;
    const bool deep = sample == Sample::deep_decoder;
    const bool decoder = fused || sample == Sample::decoder || deep;
    const unsigned blocks = deep ? 8 : decoder ? 4 : 2;
    const unsigned interval = decoder ? 4 : 2;
    dimension("block_count", blocks + (deep ? 1 : 0));
    if (deep || sample == Sample::bad_mtp) {
        dimension("nextn_predict_layers", 1);
    }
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
    dimension("full_attention_interval", sample == Sample::zero_interval ? 0 : interval);
    if (explicit_layers || deep) {
        field("qwen35.attention.recurrent_layers", 9);
        u32(metadata, 7); // BOOL[]
        if (deep) {
            u64(metadata, 9);
            metadata.append("\1\1\1\0\1\1\1\0\0", 9); // Two groups plus MTP.
        } else {
            u64(metadata, 2);
            metadata.append("\0\1", 2);
        }
    }

    Bytes directory;
    Bytes data;
    std::uint64_t tensors = 0;
    std::size_t element = 0;
    const auto tensor = [&](const std::string& name, std::initializer_list<std::uint32_t> shape,
                            std::uint32_t type = f32) {
        ++tensors;
        string_field(directory, name);
        u32(directory, static_cast<std::uint32_t>(shape.size()));
        std::size_t bytes = type == f32 ? 4 : 2;
        for (auto dim : shape) {
            u64(directory, dim);
            bytes *= dim;
        }
        u32(directory, type);
        align(data);
        u64(directory, data.size());
        if (generation && !name.starts_with("blk.")) {
            // Identity residual blocks. Three basis vectors and an independent
            // output head give the deterministic path a -> b -> c -> EOS.
            for (std::size_t i = 0; i < bytes / sizeof(float); ++i) {
                const auto id = i / 4, channel = i % 4;
                bool one = name == "output_norm.weight";
                if (name == "token_embd.weight") {
                    one = channel < 3 && id == 64 + channel;
                } else if (name == "output.weight") {
                    one = (channel < 2 && id == 65 + channel) || (channel == 2 && id == 261);
                }
                u32(data, std::bit_cast<std::uint32_t>(one ? 1.F : 0.F));
            }
        } else if (sample == Sample::nonfinite && name == "blk.0.attn_norm.weight") {
            u32(data, 0x7fc00000U); // Inject a quiet NaN into the first RMSNorm only.
            data.resize(data.size() + bytes - sizeof(float));
        } else if (decoder && name.starts_with("blk.")) {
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
    const auto embedding_type = generation                               ? f32
                                : sample == Sample::unsupported_encoding ? i16
                                : sample == Sample::f16                  ? f16
                                                                         : bf16;
    tensor("token_embd.weight", {4, vocab_size}, embedding_type);
    if (sample == Sample::f16) {
        data.clear();
        // Same rows as the BF16 fixture, encoded directly as IEEE binary16.
        for (auto bits :
             {0x3c00, 0xc000, 0x3800, 0, 0, 0x3c00, 0, 0x4000, 0xbc00, 0, 0x4000, 0x3c00}) {
            u16(data, static_cast<std::uint16_t>(bits));
        }
    } else if (sample == Sample::numeric || explicit_layers || decoder) {
        // Three non-square embedding rows stored as little-endian BF16.
        data.clear();
        for (float value : {1.F, -2.F, 0.5F, 0.F, 0.F, 1.F, 0.F, 2.F, -1.F, 0.F, 2.F, 1.F}) {
            const auto bits = std::bit_cast<std::uint32_t>(value);
            u16(data, static_cast<std::uint16_t>(bits >> 16));
        }
    }
    tensor("output_norm.weight", {4});
    if (sample == Sample::numeric || explicit_layers || decoder) {
        data.resize(data.size() - 4 * sizeof(float));
        for (float value : {0.125F, -3.5F, 2.F, 1.F}) {
            u32(data, std::bit_cast<std::uint32_t>(value));
        }
    }
    if (generation) {
        tensor("output.weight", {4, vocab_size});
    } else if (explicit_layers) {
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

    for (unsigned i = 0; i < blocks; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        if (explicit_layers ? i == 0 : (i + 1) % interval == 0) {
            if (fused) {
                tensor(prefix + "attn_qkv.weight", {4, 12});
            } else {
                if (sample == Sample::bad_weights) {
                    tensor(prefix + "attn_q.weight", {8, 4});
                } else {
                    tensor(prefix + "attn_q.weight", {4, 8});
                }
                tensor(prefix + "attn_k.weight", {4, 2});
                tensor(prefix + "attn_v.weight", {4, 2});
            }
            tensor(prefix + "attn_q_norm.weight", {2});
            tensor(prefix + "attn_k_norm.weight", {2});
            tensor(prefix + "attn_output.weight", {4, 4});
            continue;
        }
        if (fused) {
            tensor(prefix + "attn_qkv_gate.weight", {4, 12});
        } else {
            tensor(prefix + "attn_qkv.weight", {4, 8});
            tensor(prefix + "attn_gate.weight", {4, 4});
        }
        tensor(prefix + "ssm_conv1d.weight", {3, 8});
        tensor(prefix + "ssm_dt.bias", {2});
        if (sample != Sample::bad_weights) {
            tensor(prefix + "ssm_a", {2});
        }
        if (fused) {
            tensor(prefix + "ssm_beta_alpha.weight", {4, 4});
        } else {
            tensor(prefix + "ssm_beta.weight", {4, 2});
            tensor(prefix + "ssm_alpha.weight", {4, 2});
        }
        tensor(prefix + "ssm_norm.weight", {2});
        tensor(prefix + "ssm_out.weight", {4, 4});
    }

    if (sample == Sample::f16) {
        // Exercise both formats in one file, including reads across block boundaries.
        for (const auto type : {f16, bf16}) {
            tensor(type == f16 ? "test.f16" : "test.bf16", {65536}, type);
            data.resize(data.size() - 65536 * 2);
            for (unsigned bits = 0; bits < 65536; ++bits) {
                u16(data, static_cast<std::uint16_t>(bits));
            }
        }
    }
    if (sample == Sample::projection) {
        // Multiple 32-row tiles, a partial final batch, and an odd input width.
        for (const auto type : {bf16, f16}) {
            tensor(type == bf16 ? "head.bf16" : "head.f16", {19, 269}, type);
            data.resize(data.size() - 19 * 269 * 2);
            for (unsigned i = 0; i < 19 * 269; ++i) {
                // Both encodings include signed values and subnormals.
                const auto bits = (i * 239U + 1) % 0x4300U;
                u16(data, static_cast<std::uint16_t>(bits | ((i % 3 == 0) ? 0x8000U : 0)));
            }
        }
    }
    if (deep) {
        tensor("blk.8.nextn.eh_proj.weight", {8, 4});
    }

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
