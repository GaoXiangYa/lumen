#include "delta_net.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lumen::qwen35 {
namespace {
using cpu::Input;
using cpu::Vector;

void causal_conv(Input raw, Input kernel, std::size_t width, Vector& history,
                 std::span<float> output) {
    const auto channels = raw.size();
    const cpu::Matrix filters{kernel, {channels, width}};
    for (std::size_t c = 0; c < channels; ++c) {
        const auto taps = filters.slice(c).span();
        float sum = 0;
        for (std::size_t t = 0; t + 1 < width; ++t) {
            sum += history[t * channels + c] * taps[t];
        }
        output[c] = cpu::silu(sum + raw[c] * taps.back());
    }
    // Cache the input projection, not the activated convolution output.
    if (width > 1) {
        std::ranges::copy(Input{history}.subspan(channels), history.begin());
        std::ranges::copy(raw, std::span{history}.last(channels).begin());
    }
}

// S <- decay * S; delta <- beta * (v - k^T S); S <- S + k delta^T.
// Read from the updated matrix. Each column is an independent value feature.
void update_head(Input q, Input k, Input v, float decay, float beta, TensorView<float> memory,
                 std::span<float> output, std::span<float> delta) {
    std::ranges::fill(delta, 0.F);
    for (std::size_t i = 0; i < k.size(); ++i) {
        auto row = memory.slice(i).span();
        for (std::size_t j = 0; j < v.size(); ++j) {
            row[j] *= decay;
            delta[j] += k[i] * row[j];
        }
    }
    for (std::size_t j = 0; j < v.size(); ++j) {
        delta[j] = beta * (v[j] - delta[j]);
    }
    const float scale = 1 / std::sqrt(static_cast<float>(q.size()));
    for (std::size_t i = 0; i < k.size(); ++i) {
        auto row = memory.slice(i).span();
        for (std::size_t j = 0; j < v.size(); ++j) {
            row[j] += k[i] * delta[j];
            output[j] += (q[i] * scale) * row[j];
        }
    }
}
} // namespace

auto delta_net(const ModelConfig& c, DeltaInputs x, DeltaParameters w, DeltaState& state,
               std::span<DeltaGate> gates) -> Vector {
    Vector result(x.z.size());
    Vector mixed(x.qkv.size()), delta(c.state_dim);
    delta_net_into(c, x, w, state, result, mixed, delta, gates);
    return result;
}

void delta_net_into(const ModelConfig& c, DeltaInputs x, DeltaParameters w, DeltaState& state,
                    std::span<float> result, std::span<float> mixed, std::span<float> delta,
                    std::span<DeltaGate> gates) {
    const std::size_t dim = c.state_dim;
    const auto channels = x.qkv.size();
    const auto heads = c.value_heads;
    if (mixed.size() != channels || delta.size() != dim || result.size() != x.z.size() ||
        dim == 0 || !c.key_heads || !heads || !c.conv_kernel || heads % c.key_heads != 0 ||
        channels != c.conv_channels() || x.z.size() != c.value_width() || x.beta.size() != heads ||
        x.alpha.size() != heads || w.kernel.size() != Shape{channels, c.conv_kernel}.numel() ||
        (!gates.empty() && gates.size() != heads) || w.dt_bias.size() != heads ||
        w.decay_rate.size() != heads || w.norm.size() != dim) {
        throw std::invalid_argument("invalid DeltaNet input or weight shape");
    }
    const Shape memory_shape{heads, dim, dim};
    const Shape value_shape{heads, dim};
    state.history.resize((c.conv_kernel - 1) * channels);
    state.memory.resize(memory_shape.numel());
    const TensorView<float> memory{std::span{state.memory}, memory_shape};

    causal_conv(x.qkv, w.kernel, c.conv_kernel, state.history, mixed);
    const Shape qk_shape{2, c.key_heads, dim};
    const TensorView<float> qk{std::span{mixed}.first(qk_shape.numel()), qk_shape};
    const auto q = qk.slice(0);
    const auto k = qk.slice(1);
    const TensorView<const float> v{Input{mixed}.subspan(qk_shape.numel()), value_shape};
    const TensorView<const float> gate{x.z, value_shape};
    for (std::size_t h = 0; h < c.key_heads; ++h) {
        cpu::l2_norm(q.slice(h).span(), c.rms_epsilon);
        cpu::l2_norm(k.slice(h).span(), c.rms_epsilon);
    }

    std::ranges::fill(result, 0.F); // update_head accumulates into recycled storage.
    const TensorView<float> output{std::span{result}, value_shape};
    for (std::size_t h = 0; h < heads; ++h) {
        // GGUF conversion tiles the V heads in groups of K heads. For two K
        // heads and four V heads the corresponding K indices are 0, 1, 0, 1.
        const auto key_head = h % c.key_heads;
        const auto decay = std::exp(w.decay_rate[h] * cpu::softplus(x.alpha[h] + w.dt_bias[h]));
        const float beta = cpu::sigmoid(x.beta[h]);
        if (!gates.empty())
            gates[h] = {decay, beta};
        auto head = output.slice(h).span();
        const auto z = gate.slice(h).span();
        update_head(q.slice(key_head).span(), k.slice(key_head).span(), v.slice(h).span(), decay,
                    beta, memory.slice(h), head, delta);
        cpu::rms_norm(head, w.norm, c.rms_epsilon);
        for (std::size_t j = 0; j < dim; ++j) {
            head[j] *= cpu::silu(z[j]);
        }
    }
}
} // namespace lumen::qwen35
