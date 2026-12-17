#pragma once

#include "core/tensor_view.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace lumen::cpu {

// A single token, with contiguous FP32 features. Matrix rows are output channels.
using Input = std::span<const float>;
using Matrix = TensorView<const float>;
using Vector = std::vector<float>;

[[nodiscard]] auto matvec(Matrix weights, Input input, int threads = 1) -> Vector;
void matvec_into(Matrix weights, Input input, std::span<float> output, int threads);
[[nodiscard]] auto sigmoid(float x) -> float;
[[nodiscard]] auto silu(float x) -> float;
[[nodiscard]] auto softplus(float x) -> float;

// These operations overwrite their first argument. Other operands are read-only.
void add(std::span<float> x, Input residual);
void rms_norm(std::span<float> x, Input scale, float epsilon);
void l2_norm(std::span<float> x, float epsilon);
void softmax(std::span<float> scores);
void swiglu(std::span<float> gate, Input up);
void rope(std::span<float> head, std::size_t rotary_dim, std::size_t position, float base);

} // namespace lumen::cpu
