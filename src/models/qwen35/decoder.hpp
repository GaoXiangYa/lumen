#pragma once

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
        cpu::Vector qkv_gate, beta_alpha, kernel, dt_bias, decay_rate, norm;
    };
    struct Full {
        cpu::Vector qkv, q_norm, k_norm;
    };

    std::variant<Linear, Full> attention_;
    cpu::Vector attn_norm_, output_, post_norm_;
    cpu::Vector gate_, up_, down_;
};

} // namespace lumen::qwen35
