#include "full_attention.hpp"

#include <cmath>
#include <numeric>
#include <stdexcept>

namespace lumen::qwen35 {

auto full_attention(const ModelConfig& c, AttentionInputs x, cpu::Input q_norm, cpu::Input k_norm,
                    KvState& state) -> cpu::Vector {
    const std::size_t dim = c.head_dim;
    const auto width = c.kv_heads * dim;
    if (!width || !c.query_heads || c.query_heads % c.kv_heads != 0 ||
        x.query_gate.size() != 2 * c.query_heads * dim || x.key.size() != width ||
        x.value.size() != width || q_norm.size() != dim || k_norm.size() != dim ||
        state.keys.size() != state.values.size() || state.keys.size() % width != 0) {
        throw std::invalid_argument("invalid full attention input or KV shape");
    }
    const auto position = state.keys.size() / width;
    if (position >= c.max_context) {
        throw std::length_error("full attention context exhausted");
    }

    cpu::Vector keys(x.key.begin(), x.key.end());
    const TensorView<float> new_keys{std::span{keys}, {c.kv_heads, dim}};
    for (std::size_t h = 0; h < c.kv_heads; ++h) {
        auto key = new_keys.slice(h).span();
        cpu::rms_norm(key, k_norm, c.rms_epsilon);
        cpu::rope(key, c.rotary_dim, position, c.rope_base);
    }
    state.keys.insert(state.keys.end(), keys.begin(), keys.end());
    state.values.insert(state.values.end(), x.value.begin(), x.value.end());

    // Append first: insert may reallocate either cache and invalidate earlier views.
    const Shape cache{position + 1, c.kv_heads, dim};
    const TensorView<const float> key_cache{cpu::Input{state.keys}, cache};
    const TensorView<const float> value_cache{cpu::Input{state.values}, cache};
    const TensorView<const float> query_gate{x.query_gate, {c.query_heads, 2, dim}};

    const float scale = 1 / std::sqrt(static_cast<float>(dim));
    cpu::Vector scores(position + 1);
    cpu::Vector output(c.query_heads * dim);
    const TensorView<float> heads{std::span{output}, {c.query_heads, dim}};
    for (std::size_t h = 0; h < c.query_heads; ++h) {
        // GGUF row order is [Q0, gate0, Q1, gate1, ...], not [all Q, all gates].
        const auto q = query_gate.slice(h, 0).span();
        const auto gate = query_gate.slice(h, 1).span();
        cpu::Vector query(q.begin(), q.end());
        cpu::rms_norm(query, q_norm, c.rms_epsilon);
        cpu::rope(query, c.rotary_dim, position, c.rope_base);

        // GQA shares each KV head across a consecutive group of query heads.
        const auto kv_head = h / (c.query_heads / c.kv_heads);
        for (std::size_t t = 0; t <= position; ++t) {
            const auto key = key_cache.slice(t, kv_head).span();
            scores[t] = scale * std::inner_product(query.begin(), query.end(), key.begin(), 0.F);
        }
        cpu::softmax(scores);
        auto head = heads.slice(h).span();
        for (std::size_t t = 0; t <= position; ++t) {
            const auto value = value_cache.slice(t, kv_head).span();
            for (std::size_t j = 0; j < dim; ++j) {
                head[j] += scores[t] * value[j];
            }
        }
        for (std::size_t j = 0; j < dim; ++j) {
            head[j] *= cpu::sigmoid(gate[j]);
        }
    }
    return output;
}
} // namespace lumen::qwen35
