#include "full_attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace lumen::qwen35 {
namespace {
// One causal query, one KV tile at a time. The zero-initialized output doubles
// as the unnormalized numerator, so scratch space is independent of context.
void flash_attention(cpu::Input query, std::span<float> head, std::size_t length,
                     std::size_t kv_head, float scale, const auto& read_head,
                     std::span<float> scores) {
    float maximum = -std::numeric_limits<float>::infinity();
    float sum = 0;
    for (std::size_t start = 0; start < length; start += scores.size()) {
        const auto count = std::min(scores.size(), length - start);
        float next = maximum;
        for (std::size_t i = 0; i < count; ++i) {
            const auto key = read_head(start + i, 0, kv_head);
            scores[i] = scale * std::inner_product(query.begin(), query.end(), key.begin(), 0.F);
            next = std::max(next, scores[i]);
        }
        // A larger maximum changes the scale of BOTH accumulated quantities.
        const float correction = std::exp(maximum - next);
        maximum = next;
        sum *= correction;
        for (auto& x : head)
            x *= correction;
        for (std::size_t i = 0; i < count; ++i) {
            const float weight = std::exp(scores[i] - maximum);
            sum += weight;
            const auto value = read_head(start + i, 1, kv_head);
            for (std::size_t j = 0; j < head.size(); ++j)
                head[j] += weight * value[j];
        }
    }
    for (auto& x : head)
        x /= sum;
}
} // namespace

auto full_attention(const ModelConfig& c, AttentionInputs x, cpu::Input q_norm, cpu::Input k_norm,
                    KvState& state, const CpuKvPages* pages, AttentionMode mode) -> cpu::Vector {
    cpu::Vector output(x.query_gate.size() / 2);
    const auto position =
        pages ? pages->position : state.keys.size() / std::max<std::size_t>(1, x.key.size());
    cpu::Vector keys(x.key.size()),
        scores(mode == AttentionMode::flash ? 32
                                            : std::min<std::size_t>(position, c.max_context) + 1);
    full_attention_into(c, x, q_norm, k_norm, state, output, pages, mode, keys, scores);
    return output;
}

void full_attention_into(const ModelConfig& c, AttentionInputs x, cpu::Input q_norm,
                         cpu::Input k_norm, KvState& state, std::span<float> output,
                         const CpuKvPages* pages, AttentionMode mode, std::span<float> keys,
                         std::span<float> scores) {
    const std::size_t dim = c.head_dim;
    const auto width = c.kv_heads * dim;
    if (output.size() != c.query_heads * dim || !width || !c.query_heads ||
        c.query_heads % c.kv_heads != 0 || x.query_gate.size() != 2 * c.query_heads * dim ||
        x.key.size() != width || x.value.size() != width || q_norm.size() != dim ||
        k_norm.size() != dim || state.keys.size() != state.values.size() ||
        state.keys.size() % width != 0) {
        throw std::invalid_argument("invalid full attention input or KV shape");
    }
    const auto position = pages ? pages->position : state.keys.size() / width;
    if (position >= c.max_context) {
        throw std::length_error("full attention context exhausted");
    }

    const auto needed =
        mode == AttentionMode::flash ? std::min<std::size_t>(32, c.max_context) : position + 1;
    if (keys.size() != width || scores.size() < needed)
        throw std::length_error("invalid attention scratch capacity");
    scores = scores.first(needed);
    std::ranges::copy(x.key, keys.begin());
    const TensorView<float> new_keys{std::span{keys}, {c.kv_heads, dim}};
    for (std::size_t h = 0; h < c.kv_heads; ++h) {
        auto key = new_keys.slice(h).span();
        cpu::rms_norm(key, k_norm, c.rms_epsilon);
        cpu::rope(key, c.rotary_dim, position, c.rope_base);
    }
    if (pages) {
        std::ranges::copy(keys, pages->row(position, 0).begin());
        std::ranges::copy(x.value, pages->row(position, 1).begin());
    } else {
        // Keep the contiguous operator as a standalone numerical reference.
        state.keys.insert(state.keys.end(), keys.begin(), keys.end());
        state.values.insert(state.values.end(), x.value.begin(), x.value.end());
    }
    const auto read_head = [&](std::size_t t, std::size_t plane, std::size_t head) {
        const cpu::Input row =
            pages ? cpu::Input{pages->row(t, plane)}
                  : cpu::Input{plane ? state.values : state.keys}.subspan(t * width, width);
        return row.subspan(head * dim, dim);
    };
    const TensorView<const float> query_gate{x.query_gate, {c.query_heads, 2, dim}};

    const float scale = 1 / std::sqrt(static_cast<float>(dim));
    auto query = keys.first(dim);   // K is now read only from the cache.
    std::ranges::fill(output, 0.F); // Both attention paths accumulate into the destination.
    const TensorView<float> heads{std::span{output}, {c.query_heads, dim}};
    for (std::size_t h = 0; h < c.query_heads; ++h) {
        // GGUF row order is [Q0, gate0, Q1, gate1, ...], not [all Q, all gates].
        const auto q = query_gate.slice(h, 0).span();
        const auto gate = query_gate.slice(h, 1).span();
        std::ranges::copy(q, query.begin());
        cpu::rms_norm(query, q_norm, c.rms_epsilon);
        cpu::rope(query, c.rotary_dim, position, c.rope_base);

        // GQA shares each KV head across a consecutive group of query heads.
        const auto kv_head = h / (c.query_heads / c.kv_heads);
        auto head = heads.slice(h).span();
        if (mode == AttentionMode::flash) {
            flash_attention(query, head, position + 1, kv_head, scale, read_head, scores);
        } else {
            for (std::size_t t = 0; t <= position; ++t) {
                const auto key = read_head(t, 0, kv_head);
                scores[t] =
                    scale * std::inner_product(query.begin(), query.end(), key.begin(), 0.F);
            }
            cpu::softmax(scores);
            for (std::size_t t = 0; t <= position; ++t) {
                const auto value = read_head(t, 1, kv_head);
                for (std::size_t j = 0; j < dim; ++j) {
                    head[j] += scores[t] * value[j];
                }
            }
        }
        for (std::size_t j = 0; j < dim; ++j) {
            head[j] *= cpu::sigmoid(gate[j]);
        }
    }
}
} // namespace lumen::qwen35
