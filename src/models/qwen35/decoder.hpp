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

// A sequence owns one scratch area, independent of its cache slots and snapshots.
struct DecoderWorkspace {
    std::unique_ptr<float[]> storage;
    std::span<float> arena;
    void reserve(std::size_t count, std::size_t alignment);

    // All full-attention blocks of this sequence share one shape and policy.
    std::optional<MemoryPlan> expanded;
    std::size_t expanded_capacity{};
    std::vector<cpu::Input> values;
};

class DecoderLayer {
  public:
    DecoderLayer(WeightReader& reader, std::size_t index, LayerKind kind, BlockGraph&& graph,
                 const ModelConfig& c, AttentionMode mode = AttentionMode::standard,
                 MemoryOptions options = {}, std::size_t capacity = 128)
        : weights_{load_layer(reader, index, kind)}, graph_{std::move(graph)}, mode_{mode},
          capacity_{std::min<std::size_t>(capacity, c.max_context)},
          plan_{cpu_plan(graph_, c, mode, options, capacity_)} {}
    [[nodiscard]] auto arena_size() const noexcept -> std::size_t { return plan_.arena_size(); }
    void forward(const ModelConfig& config, cpu::Input input, LayerState& state,
                 DecoderWorkspace& work, int threads = 1, CpuProfile* profile = nullptr,
                 const CpuKvPages* pages = nullptr, TraceContext trace = {}) const;

  private:
    HostWeights weights_;
    BlockGraph graph_;
    AttentionMode mode_;
    std::size_t capacity_;
    MemoryPlan plan_;
};

} // namespace lumen::qwen35
