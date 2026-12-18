#pragma once

#include "core/tensor.hpp"
#include "delta_net.hpp"
#include "full_attention.hpp"
#include "graph.hpp"
#include <lumen/weight_reader.hpp>

#include <lumen/cpu_model.hpp>
#include <variant>

namespace lumen::qwen35 {

struct LayerState {
    cpu::Vector hidden;
    DeltaState delta;
    KvState kv;
};

// Same names and packing on both devices. The loader stages one layer at a time.
template <class Matrix, class Vector> struct LayerWeights {
    struct Linear {
        Matrix qkv_gate, beta_alpha;
        Vector kernel, dt_bias, decay_rate, norm;
    };
    struct Full {
        Matrix qkv;
        Vector q_norm, k_norm;
    };
    using Attention = std::variant<Linear, Full>;
    Attention attention;
    Vector attn_norm, post_norm;
    Matrix output, gate, up, down;
};

using HostWeights = LayerWeights<Tensor<float>, cpu::Vector>;
[[nodiscard]] auto load_layer(WeightReader& reader, std::size_t index,
                              LayerKind kind) -> HostWeights;

struct TraceContext {
    std::size_t position, layer;
    TokenId token;
    const TraceObserver* observer;
};

class DecoderLayer {
  public:
    DecoderLayer(WeightReader& reader, std::size_t index, LayerKind kind, BlockGraph&& graph)
        : weights_{load_layer(reader, index, kind)}, graph_{std::move(graph)} {}
    void forward(const ModelConfig& config, cpu::Input input, LayerState& state, int threads = 1,
                 CpuProfile* profile = nullptr, const CpuKvPages* pages = nullptr,
                 AttentionMode mode = AttentionMode::standard, TraceContext trace = {}) const;

  private:
    HostWeights weights_;
    BlockGraph graph_;
};

} // namespace lumen::qwen35
