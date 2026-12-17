#pragma once
#include "ops.hpp"
#include <climits>
#include <cuda_runtime.h>

namespace lumen::cuda::detail {
constexpr int threads = 128;
inline auto extent(std::size_t n) -> int {
    if (!n || n > INT_MAX)
        throw std::invalid_argument("CUDA dimension outside supported range");
    return static_cast<int>(n);
}
inline auto blocks(std::size_t n) -> int { return extent(1 + (n - 1) / threads); }

__device__ inline float sigmoid(float x) {
    const float e = expf(-fabsf(x));
    return x >= 0 ? 1 / (1 + e) : e / (1 + e);
}

// Every thread participates, including lanes outside the logical row.
template <bool Maximum = false> __device__ float reduce(float value) {
    __shared__ float scratch[threads];
    const int t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    for (int step = threads / 2; step; step /= 2) {
        if (t < step) {
            const float next = scratch[t + step];
            scratch[t] = Maximum ? fmaxf(scratch[t], next) : scratch[t] + next;
        }
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads();
    return result;
}
} // namespace lumen::cuda::detail
