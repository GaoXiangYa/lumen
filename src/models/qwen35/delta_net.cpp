#include "delta_net.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lumen::qwen35 {
namespace {
using cpu::Input;
using cpu::Vector;

auto causal_conv(Input raw, Input kernel, std::size_t width, Vector& history) -> Vector {
    const auto channels = raw.size();
    Vector output(channels);
    for (std::size_t c = 0; c < channels; ++c) {
        const auto taps = kernel.subspan(c * width, width);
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
    return output;
}

// S <- decay * S; delta <- beta * (v - k^T S); S <- S + k delta^T.
// Read from the updated matrix. Each column is an independent value feature.
void update_head(Input q, Input k, Input v, float decay, float beta, std::span<float> memory,
                 std::span<float> output) {
    Vector delta(v.size());
    for (std::size_t i = 0; i < k.size(); ++i) {
        auto row = memory.subspan(i * v.size(), v.size());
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
        auto row = memory.subspan(i * v.size(), v.size());
        for (std::size_t j = 0; j < v.size(); ++j) {
            row[j] += k[i] * delta[j];
            output[j] += (q[i] * scale) * row[j];
        }
    }
}
} // namespace

auto delta_net(const ModelConfig& c, DeltaInputs x, DeltaParameters w,
               DeltaState& state) -> Vector {
    const std::size_t dim = c.state_dim;
    const auto channels = c.conv_channels();
    const auto heads = c.value_heads;
    if (dim == 0 || !c.key_heads || !heads || !c.conv_kernel || heads % c.key_heads != 0 ||
        x.qkv.size() != channels || x.z.size() != c.value_width() || x.beta.size() != heads ||
        x.alpha.size() != heads || w.kernel.size() != c.conv_kernel * channels ||
        w.dt_bias.size() != heads || w.decay_rate.size() != heads || w.norm.size() != dim) {
        throw std::invalid_argument("invalid DeltaNet input or weight shape");
    }
    state.history.resize((c.conv_kernel - 1) * channels);
    state.memory.resize(heads * dim * dim);

    auto mixed = causal_conv(x.qkv, w.kernel, c.conv_kernel, state.history);
    const auto key_width = c.key_heads * dim;
    auto q = std::span{mixed}.first(key_width);
    auto k = std::span{mixed}.subspan(key_width, key_width);
    const auto v = Input{mixed}.subspan(2 * key_width);
    for (std::size_t offset = 0; offset < key_width; offset += dim) {
        cpu::l2_norm(q.subspan(offset, dim), c.rms_epsilon);
        cpu::l2_norm(k.subspan(offset, dim), c.rms_epsilon);
    }

    Vector result(v.size());
    for (std::size_t h = 0; h < heads; ++h) {
        // GGUF conversion tiles the V heads in groups of K heads. For two K
        // heads and four V heads the corresponding K indices are 0, 1, 0, 1.
        const auto offset = (h % c.key_heads) * dim;
        const auto decay = std::exp(w.decay_rate[h] * cpu::softplus(x.alpha[h] + w.dt_bias[h]));
        auto memory = std::span{state.memory}.subspan(h * dim * dim, dim * dim);
        auto head = std::span{result}.subspan(h * dim, dim);
        update_head(q.subspan(offset, dim), k.subspan(offset, dim), v.subspan(h * dim, dim), decay,
                    cpu::sigmoid(x.beta[h]), memory, head);
        cpu::rms_norm(head, w.norm, c.rms_epsilon);
        for (std::size_t j = 0; j < dim; ++j) {
            head[j] *= cpu::silu(x.z[h * dim + j]);
        }
    }
    return result;
}
} // namespace lumen::qwen35
