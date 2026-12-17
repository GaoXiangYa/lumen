#include "ops.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>
#include <stdexcept>

namespace lumen::cpu {
namespace {
void check_size(Input x, Input y) {
    if (x.empty() || x.size() != y.size()) {
        throw std::invalid_argument("expected matching, nonempty CPU vectors");
    }
}

auto sum_squares(Input x) -> float {
    return std::inner_product(x.begin(), x.end(), x.begin(), 0.0F);
}
} // namespace

void matvec_into(Matrix weights, Input input, std::span<float> output, int threads) {
    if (weights.shape() != Shape{output.size(), input.size()}) {
        throw std::invalid_argument("expected matrix shape [output length, input length]");
    }
    const auto dot = [&](std::size_t i) {
        const auto row = weights.slice(i);
        if (row.is_contiguous()) {
            output[i] = std::inner_product(input.begin(), input.end(), row.span().begin(), 0.0F);
            return;
        }
        float sum = 0;
        for (std::size_t j = 0; j < input.size(); ++j) {
            sum += input[j] * row.at(j);
        }
        output[i] = sum;
    };
    // Parallelize independent rows, keeping the reduction order within each row.
#ifdef _OPENMP
    if (threads > 1) {
        const auto rows = std::ssize(output);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (std::ptrdiff_t i = 0; i < rows; ++i) {
            dot(static_cast<std::size_t>(i));
        }
        return;
    }
#else
    (void)threads; // CpuModel rejects thread counts other than one in this build.
#endif
    for (std::size_t i = 0; i < output.size(); ++i) {
        dot(i);
    }
}

auto matvec(Matrix weights, Input input, int threads) -> Vector {
    Vector output(weights.shape()[0]);
    matvec_into(weights, input, output, threads);
    return output;
}

auto sigmoid(float x) -> float {
    const float e = std::exp(-std::abs(x));
    return x >= 0 ? 1 / (1 + e) : e / (1 + e);
}

auto silu(float x) -> float { return x * sigmoid(x); }

auto softplus(float x) -> float { return std::max(x, 0.0F) + std::log1p(std::exp(-std::abs(x))); }

void add(std::span<float> x, Input residual) {
    check_size(x, residual);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] += residual[i];
    }
}

void rms_norm(std::span<float> x, Input scale, float epsilon) {
    check_size(x, scale);
    const float inv_rms = 1 / std::sqrt(sum_squares(x) / static_cast<float>(x.size()) + epsilon);
    // GGUF already contains the effective scale, including Qwen's unit offset.
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = x[i] * inv_rms * scale[i];
    }
}

void l2_norm(std::span<float> x, float epsilon) {
    const float inverse = 1 / std::sqrt(sum_squares(x) + epsilon);
    for (auto& value : x) {
        value *= inverse;
    }
}

void softmax(std::span<float> scores) {
    if (scores.empty()) {
        throw std::invalid_argument("softmax requires at least one score");
    }
    const float maximum = *std::ranges::max_element(scores);
    float sum = 0;
    for (auto& score : scores) {
        score = std::exp(score - maximum);
        sum += score;
    }
    for (auto& score : scores) {
        score /= sum;
    }
}

void swiglu(std::span<float> gate, Input up) {
    check_size(gate, up);
    for (std::size_t i = 0; i < gate.size(); ++i) {
        gate[i] = silu(gate[i]) * up[i];
    }
}

void rope(std::span<float> head, std::size_t rotary_dim, std::size_t position, float base) {
    if (rotary_dim == 0 || rotary_dim > head.size() || rotary_dim % 2 != 0 || !(base > 0)) {
        throw std::invalid_argument("invalid rotary width or frequency base");
    }
    // Text uses the same position on all MRoPE axes. Pair the two halves of
    // the rotary prefix and leave the remaining head channels untouched.
    const auto half = rotary_dim / 2;
    for (std::size_t i = 0; i < half; ++i) {
        const float exponent = -static_cast<float>(i) / static_cast<float>(half);
        const float angle = static_cast<float>(position) * std::pow(base, exponent);
        const float x = head[i], y = head[i + half];
        head[i] = x * std::cos(angle) - y * std::sin(angle);
        head[i + half] = x * std::sin(angle) + y * std::cos(angle);
    }
}
} // namespace lumen::cpu
