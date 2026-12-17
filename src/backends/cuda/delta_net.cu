#include "attention.hpp"
#include "kernel.cuh"

namespace lumen::cuda {
namespace {
using namespace detail;
// One thread owns one channel and shifts its history from oldest to newest.
__global__ void convolve(float* x, const float* kernel, float* history, std::size_t channels,
                         std::size_t width) {
    const std::size_t c = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels)
        return;
    float sum = 0;
    for (std::size_t t = 0; t + 1 < width; ++t) {
        const auto index = t * channels + c;
        sum += history[index] * kernel[c * width + t];
        history[index] = t + 2 < width ? history[index + channels] : x[c];
    }
    sum += x[c] * kernel[c * width + width - 1];
    x[c] = sum * sigmoid(sum);
}

// One block per V head, one thread per column (or a sequence of columns).
// K and Q tile cyclically across V heads, unlike grouped full attention.
__global__ void recurrent(const float* mixed, const float* ba, const float* bias, const float* rate,
                          float* memory, float* out, std::size_t keys, std::size_t heads,
                          std::size_t dim) {
    const std::size_t h = blockIdx.x;
    const auto* q = mixed + (h % keys) * dim;
    const auto* k = q + keys * dim;
    const auto* v = mixed + (2 * keys + h) * dim;
    auto* state = memory + h * dim * dim;
    const float a = ba[heads + h] + bias[h];
    const float decay = expf(rate[h] * (fmaxf(a, 0.F) + log1pf(expf(-fabsf(a)))));
    const float beta = sigmoid(ba[h]);
    const float scale = 1.F / sqrtf(static_cast<float>(dim));
    for (std::size_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float prediction = 0;
        for (std::size_t i = 0; i < dim; ++i) {
            state[i * dim + j] *= decay;
            prediction += k[i] * state[i * dim + j];
        }
        const float delta = beta * (v[j] - prediction);
        float result = 0;
        for (std::size_t i = 0; i < dim; ++i) {
            state[i * dim + j] += k[i] * delta;
            result += (q[i] * scale) * state[i * dim + j];
        }
        out[h * dim + j] = result;
    }
}
} // namespace
void delta_net(Output qkvz, Input beta_alpha, DeltaWeights w, DeltaState state, Output out,
               std::size_t key_heads, float epsilon, const Stream& stream) {
    const auto shape = state.memory.shape();
    if (shape.rank() != 3 || shape[1] != shape[2] || !key_heads || shape[0] % key_heads ||
        w.kernel.shape().rank() != 2 || !(epsilon > 0))
        throw std::invalid_argument("invalid CUDA DeltaNet state or head count");
    const auto heads = shape[0], dim = shape[1], width = w.kernel.shape()[1];
    const auto channels = (2 * key_heads + heads) * dim;
    if (qkvz.shape() != Shape{channels + heads * dim} || beta_alpha.numel() != 2 * heads ||
        out.numel() != heads * dim || w.kernel.shape()[0] != channels ||
        w.dt_bias.numel() != heads || w.decay_rate.numel() != heads ||
        w.norm.shape() != Shape{dim} || (width > 1) != state.history.has_value() ||
        (state.history && state.history->shape() != Shape{width - 1, channels}))
        throw std::invalid_argument("invalid CUDA DeltaNet projection or history");
    auto* packed = dense(qkvz);
    auto* history = state.history ? dense(*state.history) : nullptr;
    const auto* kernel = dense(w.kernel);
    const auto* ba = dense(beta_alpha);
    const auto* bias = dense(w.dt_bias);
    const auto* rate = dense(w.decay_rate);
    auto* memory = dense(state.memory);
    auto* y = dense(out);
    convolve<<<blocks(channels), threads, 0, stream.get()>>>(packed, kernel, history, channels,
                                                             width);
    check(cudaGetLastError(), "causal convolution");
    l2_norm(qkvz.strided_slice(0, 0, 2 * key_heads * dim).reshape({2 * key_heads, dim}), epsilon,
            stream);
    recurrent<<<extent(heads), threads, 0, stream.get()>>>(packed, ba, bias, rate, memory, y,
                                                           key_heads, heads, dim);
    check(cudaGetLastError(), "DeltaNet update");
    const auto rows = out.reshape({heads, dim});
    rms_norm(rows, w.norm, rows, epsilon, stream);
    const auto z = qkvz.strided_slice(0, channels, heads * dim).reshape(out.shape());
    binary(Binary::swiglu, z, out, out, stream);
}
} // namespace lumen::cuda
