#pragma once

#include "backends/cpu/ops.hpp"
#include "model.hpp"

namespace lumen::qwen35 {

struct KvState {
    cpu::Vector keys, values; // Both [position, KV head, feature], FP32.
};

struct AttentionInputs {
    cpu::Input query_gate, key, value;
};

// Normalize and rotate Q/K, append this position, then read the causal prefix.
[[nodiscard]] auto full_attention(const ModelConfig& config, AttentionInputs x, cpu::Input q_norm,
                                  cpu::Input k_norm, KvState& state) -> cpu::Vector;

} // namespace lumen::qwen35
