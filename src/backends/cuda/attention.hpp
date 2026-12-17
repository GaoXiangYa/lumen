#pragma once
#include "ops.hpp"
#include <optional>

namespace lumen::cuda {

// Packed projection [Q0, gate0, Q1, gate1, ..., K, V]. Cache layout is
// [capacity, kv_heads, dim]. A standard invocation uses one row and a scratch
// buffer of query_heads * (position+1) scores. With no scratch, FlashAttention
// accepts consecutive [rows, width] inputs fitting the current writable page.
struct FullState {
    Output keys, values;
    std::optional<Output> scores;
    // keys/values address the writable page. Historical reads follow the
    // device table, or use the contiguous reference layout when it is null.
    const float* const* pages = nullptr;
    std::size_t page_count{}, layer{};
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
