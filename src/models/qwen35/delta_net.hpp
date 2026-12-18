#pragma once

#include "backends/cpu/ops.hpp"
#include "model.hpp"
#include <lumen/trace.hpp>

namespace lumen::qwen35 {

struct DeltaState {
    cpu::Vector history; // [kernel - 1, channels], oldest projected token first
    cpu::Vector memory;  // [value head, key feature, value feature]
};

struct DeltaInputs {
    cpu::Input qkv, z, beta, alpha;
};

struct DeltaParameters {
    cpu::Input kernel, dt_bias, decay_rate, norm;
};

void delta_net_into(const ModelConfig& config, DeltaInputs x, DeltaParameters weights,
                    DeltaState& state, std::span<float> result, std::span<float> mixed,
                    std::span<float> delta, std::span<DeltaGate> gates = {});

// One token. Projections are computed by the decoder layer.
[[nodiscard]] auto delta_net(const ModelConfig& config, DeltaInputs x, DeltaParameters weights,
                             DeltaState& state, std::span<DeltaGate> gates = {}) -> cpu::Vector;

} // namespace lumen::qwen35
