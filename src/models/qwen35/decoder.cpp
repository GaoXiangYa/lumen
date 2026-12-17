#include "decoder.hpp"
#include "backends/cpu/profile.hpp"

#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lumen::qwen35 {

namespace {
// GGUF stores [input, output] with input contiguous. The same bytes form a
// row-major [output, input] matrix. Split projections append complete rows.
auto read_rows(WeightReader& reader, std::initializer_list<std::string> names) -> Tensor<float> {
    std::vector<const ggufpp::tensor_info*> parts;
    parts.reserve(names.size());
    std::size_t rows = 0;
    std::size_t width = 0;
    for (const auto& name : names) {
        const auto* tensor = reader.document().find_tensor(name);
        if (!tensor || tensor->dimensions.size() != 2) {
            throw std::invalid_argument("expected a projection matrix: " + name);
        }
        parts.push_back(tensor);
        const auto& dims = tensor->dimensions;
        if (!std::in_range<std::size_t>(dims[0]) ||
            dims[1] > std::numeric_limits<std::size_t>::max() - rows) {
            throw std::overflow_error("projection dimensions overflow: " + name);
        }
        if (width && width != dims[0]) {
            throw std::invalid_argument("inconsistent projection input width: " + name);
        }
        width = static_cast<std::size_t>(dims[0]);
        rows += static_cast<std::size_t>(dims[1]);
    }

    Tensor<float> result{{rows, width}};
    auto remaining = result.view().span();
    for (const auto* part : parts) {
        const auto count = static_cast<std::size_t>(part->element_count);
        reader.read(part->name, 0, remaining.first(count));
        remaining = remaining.subspan(count);
    }
    return result;
}

auto load_attention(WeightReader& reader, const std::string& prefix,
                    LayerKind kind) -> HostWeights::Attention {
    const auto joined = [&](const std::string& fused, std::initializer_list<std::string> parts) {
        if (reader.document().find_tensor(prefix + fused)) {
            return read_rows(reader, {prefix + fused});
        }
        return read_rows(reader, parts);
    };
    if (kind == LayerKind::delta_net) {
        return HostWeights::Linear{joined("attn_qkv_gate.weight", {prefix + "attn_qkv.weight",
                                                                   prefix + "attn_gate.weight"}),
                                   joined("ssm_beta_alpha.weight", {prefix + "ssm_beta.weight",
                                                                    prefix + "ssm_alpha.weight"}),
                                   reader.load(prefix + "ssm_conv1d.weight"),
                                   reader.load(prefix + "ssm_dt.bias"),
                                   reader.load(prefix + "ssm_a"),
                                   reader.load(prefix + "ssm_norm.weight")};
    }
    return HostWeights::Full{
        joined("attn_qkv.weight",
               {prefix + "attn_q.weight", prefix + "attn_k.weight", prefix + "attn_v.weight"}),
        reader.load(prefix + "attn_q_norm.weight"), reader.load(prefix + "attn_k_norm.weight")};
}

} // namespace

auto load_layer(WeightReader& reader, std::size_t index, LayerKind kind) -> HostWeights {
    const auto prefix = "blk." + std::to_string(index) + ".";
    const auto* output = kind == LayerKind::delta_net ? "ssm_out.weight" : "attn_output.weight";
    return {load_attention(reader, prefix, kind),
            reader.load(prefix + "attn_norm.weight"),
            reader.load(prefix + "post_attention_norm.weight"),
            read_rows(reader, {prefix + output}),
            read_rows(reader, {prefix + "ffn_gate.weight"}),
            read_rows(reader, {prefix + "ffn_up.weight"}),
            read_rows(reader, {prefix + "ffn_down.weight"})};
}

void DecoderLayer::forward(const ModelConfig& c, cpu::Input input, LayerState& state, int threads,
                           CpuProfile* profile, const CpuKvPages* pages, AttentionMode mode) const {
    cpu::StageTimer timer{profile};
    cpu::Vector normalized(input.begin(), input.end());
    cpu::rms_norm(normalized, weights_.attn_norm, c.rms_epsilon);
    cpu::Vector attention;
    if (const auto* linear = std::get_if<HostWeights::Linear>(&weights_.attention)) {
        const auto qkv_gate = cpu::matvec(linear->qkv_gate.view(), normalized, threads);
        const auto beta_alpha = cpu::matvec(linear->beta_alpha.view(), normalized, threads);
        const cpu::Input qkvz{qkv_gate}, ba{beta_alpha};
        timer.lap(&CpuProfile::attention_projections);
        attention = delta_net(c,
                              {qkvz.first(c.conv_channels()), qkvz.last(c.value_width()),
                               ba.first(c.value_heads), ba.last(c.value_heads)},
                              {linear->kernel, linear->dt_bias, linear->decay_rate, linear->norm},
                              state.delta);
        timer.lap(&CpuProfile::delta_net);
    } else {
        const auto& full = std::get<HostWeights::Full>(weights_.attention);
        const auto projected = cpu::matvec(full.qkv.view(), normalized, threads);
        const cpu::Input qkv{projected};
        const auto qg_width = 2 * c.query_heads * c.head_dim;
        const auto kv_width = c.kv_heads * c.head_dim;
        timer.lap(&CpuProfile::attention_projections);
        attention = full_attention(
            c, {qkv.first(qg_width), qkv.subspan(qg_width, kv_width), qkv.last(kv_width)},
            full.q_norm, full.k_norm, state.kv, pages, mode);
        timer.lap(&CpuProfile::full_attention);
    }

    // Keep the residual stream unnormalized across each sublayer.
    auto residual = cpu::matvec(weights_.output.view(), attention, threads);
    cpu::add(residual, input);
    timer.lap(&CpuProfile::attention_projections);
    normalized = residual;
    cpu::rms_norm(normalized, weights_.post_norm, c.rms_epsilon);
    auto gate = cpu::matvec(weights_.gate.view(), normalized, threads);
    cpu::swiglu(gate, cpu::matvec(weights_.up.view(), normalized, threads));
    state.hidden = cpu::matvec(weights_.down.view(), gate, threads);
    cpu::add(state.hidden, residual);
    timer.lap(&CpuProfile::ffn);
}

} // namespace lumen::qwen35
