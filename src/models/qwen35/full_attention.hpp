#pragma once

#include "backends/cpu/ops.hpp"
#include "core/tensor.hpp"
#include "model.hpp"
#include <lumen/backend.hpp>
#include <memory>

namespace lumen::qwen35 {

struct KvState {
    cpu::Vector keys, values; // Both [position, KV head, feature], FP32.
};

// Borrow the model's page table only for this layer invocation.
struct CpuKvPages {
    std::span<const std::shared_ptr<Tensor<float>>> pages;
    std::size_t tokens, layer, position;

    auto row(std::size_t t, std::size_t plane) const -> std::span<float> {
        return pages[t / tokens]->view().slice(layer, plane, t % tokens).span();
    }
};

struct AttentionInputs {
    cpu::Input query_gate, key, value;
};

void full_attention_into(const ModelConfig& config, AttentionInputs x, cpu::Input q_norm,
                         cpu::Input k_norm, KvState& state, std::span<float> output,
                         const CpuKvPages* pages, AttentionMode mode, std::span<float> keys,
                         std::span<float> scores);

// Normalize and rotate Q/K, append this position, then read the causal prefix.
[[nodiscard]] auto full_attention(const ModelConfig& config, AttentionInputs x, cpu::Input q_norm,
                                  cpu::Input k_norm, KvState& state,
                                  const CpuKvPages* pages = nullptr,
                                  AttentionMode mode = AttentionMode::standard) -> cpu::Vector;

} // namespace lumen::qwen35
