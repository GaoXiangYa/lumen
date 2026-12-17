#include "kernel.cuh"

namespace lumen::cuda {
namespace {
using namespace detail;

struct Matrix {
    const float* data;
    std::ptrdiff_t row, col;
    __device__ float at(std::size_t i, std::size_t j) const {
        return data[static_cast<std::ptrdiff_t>(i) * row + static_cast<std::ptrdiff_t>(j) * col];
    }
};
auto matrix(Input x) -> Matrix {
    if (x.shape().rank() != 2)
        throw std::invalid_argument("expected a CUDA matrix");
    return {DeviceAccess::pointer(x), x.stride(0), x.stride(1)};
}

// Each warp owns a row, with adjacent lanes reading adjacent features.
__global__ void gemv(Matrix w, const float* x, float* y, std::size_t rows, std::size_t width) {
    const auto row = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (row >= rows)
        return;
    const unsigned lane = threadIdx.x % 32;
    float sum = 0;
    for (std::size_t i = lane; i < width; i += 32)
        sum += w.at(row, i) * x[i];
    for (int d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!lane)
        y[row] = sum;
}

constexpr int tile = 16;
__global__ void gemm(Matrix w, Matrix x, float* y, std::size_t m, std::size_t n, std::size_t k) {
    __shared__ float a[tile][tile], b[tile][tile + 1];
    const auto i = threadIdx.y, j = threadIdx.x;
    const std::size_t row = std::size_t(blockIdx.y) * tile + i;
    const std::size_t col = std::size_t(blockIdx.x) * tile + j;
    const std::size_t weight_row = std::size_t(blockIdx.x) * tile + i;
    float sum = 0;
    for (std::size_t start = 0; start < k; start += tile) {
        // Zero-fill both edges. Even out-of-bounds threads must reach the barriers.
        a[i][j] = row < m && start + j < k ? x.at(row, start + j) : 0.F;
        b[i][j] = weight_row < n && start + j < k ? w.at(weight_row, start + j) : 0.F;
        __syncthreads();
        for (int l = 0; l < tile; ++l)
            sum += a[i][l] * b[j][l];
        __syncthreads();
    }
    if (row < m && col < n)
        y[row * n + col] = sum;
}
} // namespace

void matvec(Input weights, Input x, Output y, const Stream& stream) {
    if (x.shape().rank() != 1 || y.shape().rank() != 1 ||
        weights.shape() != Shape{y.numel(), x.numel()})
        throw std::invalid_argument("expected CUDA matvec [out,in] x [in] -> [out]");
    const auto w = matrix(weights);
    const auto* in = dense(x);
    auto* out = dense(y);
    gemv<<<extent(1 + (y.numel() - 1) / (threads / 32)), threads, 0, stream.get()>>>(
        w, in, out, y.numel(), x.numel());
    check(cudaGetLastError(), "GEMV");
}

void matmul(Input weights, Input x, Output y, const Stream& stream) {
    const auto w = matrix(weights), input = matrix(x);
    const auto m = x.shape()[0], n = weights.shape()[0], k = x.shape()[1];
    if (weights.shape()[1] != k || y.shape() != Shape{m, n} || m > 65535 * tile)
        throw std::invalid_argument("invalid CUDA matmul shapes or row count");
    auto* out = dense(y);
    const dim3 grid(extent(1 + (n - 1) / tile), extent(1 + (m - 1) / tile));
    gemm<<<grid, dim3(tile, tile), 0, stream.get()>>>(w, input, out, m, n, k);
    check(cudaGetLastError(), "GEMM");
}
} // namespace lumen::cuda
