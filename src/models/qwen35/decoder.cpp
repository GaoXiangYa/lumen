#include "decoder.hpp"
#include "backends/cpu/profile.hpp"

#include <initializer_list>
#include <string>

namespace lumen::qwen35 {

DecoderLayer::DecoderLayer(WeightReader& reader, std::size_t index, LayerKind kind) {
    const auto prefix = "blk." + std::to_string(index) + ".";
    const auto load = [&](const char* suffix) { return reader.load(prefix + suffix); };

    // GGUF exporters may concatenate projections with a shared input. Store
    // both layouts in the same row order so the forward pass has one path.
    const auto joined = [&](const char* fused, std::initializer_list<const char*> parts) {
        if (reader.document().find_tensor(prefix + fused)) {
            return load(fused);
        }
        cpu::Vector rows;
        for (const auto* part : parts) {
            const auto name = prefix + part;
            const auto* tensor = reader.document().find_tensor(name);
            if (!tensor) {
                throw std::runtime_error("missing projection: " + name);
            }
            const auto offset = rows.size();
            rows.resize(offset + tensor->element_count);
            reader.read(name, 0, std::span{rows}.subspan(offset));
        }
        return rows;
    };

    attn_norm_ = load("attn_norm.weight");
    if (kind == LayerKind::delta_net) {
        attention_ =
            Linear{joined("attn_qkv_gate.weight", {"attn_qkv.weight", "attn_gate.weight"}),
                   joined("ssm_beta_alpha.weight", {"ssm_beta.weight", "ssm_alpha.weight"}),
                   load("ssm_conv1d.weight"),
                   load("ssm_dt.bias"),
                   load("ssm_a"),
                   load("ssm_norm.weight")};
        output_ = load("ssm_out.weight");
    } else {
        attention_ =
            Full{joined("attn_qkv.weight", {"attn_q.weight", "attn_k.weight", "attn_v.weight"}),
                 load("attn_q_norm.weight"), load("attn_k_norm.weight")};
        output_ = load("attn_output.weight");
    }
    post_norm_ = load("post_attention_norm.weight");
    gate_ = load("ffn_gate.weight");
    up_ = load("ffn_up.weight");
    down_ = load("ffn_down.weight");
}

void DecoderLayer::forward(const ModelConfig& c, cpu::Input input, LayerState& state, int threads,
                           CpuProfile* profile) const {
    cpu::StageTimer timer{profile};
    cpu::Vector normalized(input.begin(), input.end());
    cpu::rms_norm(normalized, attn_norm_, c.rms_epsilon);
    cpu::Vector attention;
    if (const auto* linear = std::get_if<Linear>(&attention_)) {
        const auto qkv_gate = cpu::matvec(linear->qkv_gate, normalized, threads);
        const auto beta_alpha = cpu::matvec(linear->beta_alpha, normalized, threads);
        const cpu::Input qkvz{qkv_gate}, ba{beta_alpha};
        timer.lap(&CpuProfile::attention_projections);
        attention = delta_net(c,
                              {qkvz.first(c.conv_channels()), qkvz.last(c.value_width()),
                               ba.first(c.value_heads), ba.last(c.value_heads)},
                              {linear->kernel, linear->dt_bias, linear->decay_rate, linear->norm},
                              state.delta);
        timer.lap(&CpuProfile::delta_net);
    } else {
        const auto& full = std::get<Full>(attention_);
        const auto projected = cpu::matvec(full.qkv, normalized, threads);
        const cpu::Input qkv{projected};
        const auto qg_width = 2 * c.query_heads * c.head_dim;
        const auto kv_width = c.kv_heads * c.head_dim;
        timer.lap(&CpuProfile::attention_projections);
        attention = full_attention(
            c, {qkv.first(qg_width), qkv.subspan(qg_width, kv_width), qkv.last(kv_width)},
            full.q_norm, full.k_norm, state.kv);
        timer.lap(&CpuProfile::full_attention);
    }

    // Keep the residual stream unnormalized across each sublayer.
    auto residual = cpu::matvec(output_, attention, threads);
    cpu::add(residual, input);
    timer.lap(&CpuProfile::attention_projections);
    normalized = residual;
    cpu::rms_norm(normalized, post_norm_, c.rms_epsilon);
    auto gate = cpu::matvec(gate_, normalized, threads);
    cpu::swiglu(gate, cpu::matvec(up_, normalized, threads));
    state.hidden = cpu::matvec(down_, gate, threads);
    cpu::add(state.hidden, residual);
    timer.lap(&CpuProfile::ffn);
}

} // namespace lumen::qwen35
