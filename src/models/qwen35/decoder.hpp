#pragma once

#include "core/tensor.hpp"
#include "delta_net.hpp"
#include "full_attention.hpp"
#include "io/weight_reader.hpp"

#include <lumen/cpu_model.hpp>
#include <variant>

namespace lumen::qwen35 {

struct LayerState {
    cpu::Vector hidden;
    DeltaState delta;
    KvState kv;
};

class DecoderLayer {
  public:
    DecoderLayer(WeightReader& reader, std::size_t index, LayerKind kind);
    void forward(const ModelConfig& config, cpu::Input input, LayerState& state, int threads = 1,
                 CpuProfile* profile = nullptr) const;

  private:
    struct Linear {
        Tensor<float> qkv_gate, beta_alpha;
        cpu::Vector kernel, dt_bias, decay_rate, norm;
    };
    struct Full {
        Tensor<float> qkv;
        cpu::Vector q_norm, k_norm;
    };

    using Attention = std::variant<Linear, Full>;
    DecoderLayer(WeightReader& reader, const std::string& prefix, LayerKind kind);
    static auto load_attention(WeightReader& reader, const std::string& prefix,
                               LayerKind kind) -> Attention;

    Attention attention_;
    cpu::Vector attn_norm_, post_norm_;
    Tensor<float> output_, gate_, up_, down_;
};

} // namespace lumen::qwen35
