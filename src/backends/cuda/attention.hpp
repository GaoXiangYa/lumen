#pragma once
#include "ops.hpp"
#include <optional>

namespace lumen::cuda {

// Packed projection [Q0, gate0, Q1, gate1, ..., K, V]. Cache layout is
// [capacity, kv_heads, dim]. Scores scratch needs query_heads * (position+1).
struct FullState {
    Output keys, values, scores;
};
void full_attention(Input qkv, Input q_norm, Input k_norm, FullState state, Output out,
                    std::size_t position, std::size_t rotary, float base, float epsilon,
                    const Stream& stream);

struct DeltaWeights {
    Input kernel, dt_bias, decay_rate, norm;
};
struct DeltaState {
    std::optional<Output> history;
    Output memory;
};
// The convolution overwrites the QKV prefix of qkvz. Z is kept for gating.
void delta_net(Output qkvz, Input beta_alpha, DeltaWeights weights, DeltaState state, Output out,
               std::size_t key_heads, float epsilon, const Stream& stream);
} // namespace lumen::cuda
