#pragma once
#include "runtime.hpp"

namespace lumen::cuda {
// FP32 throughout. Weights have shape [out, in], including for Y = X W^T.
// Outputs are contiguous and must not overlap the matrix operands.
void matvec(Input weights, Input x, Output y, const Stream& stream);
void matmul(Input weights, Input x, Output y, const Stream& stream);

// Normalize each row over its last axis. In-place x == y is allowed.
void rms_norm(Input x, Input scale, Output y, float epsilon, const Stream& stream);
void l2_norm(Output x, float epsilon, const Stream& stream);
void softmax(Output x, const Stream& stream);
void rope(Output x, std::size_t rotary, std::size_t position, float base, const Stream& stream);

enum class Binary { add, multiply, swiglu };
void binary(Binary op, Input a, Input b, Output out, const Stream& stream);
} // namespace lumen::cuda
