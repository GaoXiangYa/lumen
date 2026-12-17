#include "kernel.cuh"
#include <cmath>

namespace lumen::cuda {
namespace {
using namespace detail;

__global__ void normalize(const float* x, const float* scale, float* y, std::size_t width,
                          float eps) {
    const auto row = blockIdx.x * width;
    float sum = 0;
    for (std::size_t j = threadIdx.x; j < width; j += blockDim.x) {
        const float v = x[row + j];
        sum += v * v;
    }
    sum = reduce(sum);
    const float inv = 1.F / sqrtf((scale ? sum / static_cast<float>(width) : sum) + eps);
    for (std::size_t j = threadIdx.x; j < width; j += blockDim.x)
        y[row + j] = x[row + j] * inv * (scale ? scale[j] : 1.F);
}

__global__ void row_softmax(float* x, std::size_t width) {
    x += blockIdx.x * width;
    float maximum = -INFINITY;
    for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
        maximum = fmaxf(maximum, x[i]);
    maximum = reduce<true>(maximum);
    float sum = 0;
    for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
        x[i] = expf(x[i] - maximum);
        sum += x[i];
    }
    sum = reduce(sum);
    for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
        x[i] /= sum;
}

__global__ void rotate(float* x, std::size_t width, std::size_t half, float position, float base) {
    x += blockIdx.x * width;
    for (std::size_t j = threadIdx.x; j < half; j += blockDim.x) {
        const float angle =
            position * powf(base, -static_cast<float>(j) / static_cast<float>(half));
        float s, c;
        sincosf(angle, &s, &c);
        const float a = x[j], b = x[j + half];
        x[j] = a * c - b * s;
        x[j + half] = a * s + b * c;
    }
}

// Pass only plain layout metadata to the kernel. Expanded axes have stride 0.
struct Operand {
    const float* data;
    std::size_t dims[Shape::max_rank];
    std::ptrdiff_t strides[Shape::max_rank];
    int rank;

    explicit Operand(Input view) : data{DeviceAccess::pointer(view)}, dims{}, strides{}, rank{} {
        if (view.is_contiguous())
            return;
        rank = static_cast<int>(view.shape().rank());
        for (int i = 0; i < rank; ++i) {
            dims[i] = view.shape()[i];
            strides[i] = view.stride(i);
        }
    }
    __device__ float read(std::size_t index) const {
        if (!rank)
            return data[index];
        std::ptrdiff_t offset = 0;
        for (int i = rank - 1; i >= 0; --i) {
            offset += static_cast<std::ptrdiff_t>(index % dims[i]) * strides[i];
            index /= dims[i];
        }
        return data[offset];
    }
};

__global__ void pointwise(Binary op, Operand a, Operand b, float* out, std::size_t count) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const float x = a.read(i), y = b.read(i);
    out[i] = op == Binary::add ? x + y : (op == Binary::swiglu ? x * sigmoid(x) : x) * y;
}

auto width_of(Input x) -> std::size_t { return x.shape()[x.shape().rank() - 1]; }
} // namespace

void rms_norm(Input x, Input scale, Output y, float epsilon, const Stream& stream) {
    const auto width = width_of(x);
    if (x.shape() != y.shape() || scale.shape() != Shape{width} || !(epsilon > 0))
        throw std::invalid_argument("invalid CUDA RMSNorm shape or epsilon");
    const auto* src = dense(x);
    const auto* weights = dense(scale);
    auto* dst = dense(y);
    normalize<<<extent(x.numel() / width), threads, 0, stream.get()>>>(src, weights, dst, width,
                                                                       epsilon);
    check(cudaGetLastError(), "RMSNorm");
}

void l2_norm(Output x, float epsilon, const Stream& stream) {
    if (!(epsilon > 0))
        throw std::invalid_argument("invalid CUDA L2 epsilon");
    const auto width = width_of(x);
    auto* data = dense(x);
    normalize<<<extent(x.numel() / width), threads, 0, stream.get()>>>(data, nullptr, data, width,
                                                                       epsilon);
    check(cudaGetLastError(), "L2Norm");
}

void softmax(Output x, const Stream& stream) {
    const auto width = width_of(x);
    auto* data = dense(x);
    row_softmax<<<extent(x.numel() / width), threads, 0, stream.get()>>>(data, width);
    check(cudaGetLastError(), "softmax");
}

void rope(Output x, std::size_t rotary, std::size_t position, float base, const Stream& stream) {
    const auto width = width_of(x);
    if (!rotary || rotary > width || rotary % 2 || !(base > 0))
        throw std::invalid_argument("invalid CUDA RoPE dimensions or base");
    auto* data = dense(x);
    rotate<<<extent(x.numel() / width), threads, 0, stream.get()>>>(
        data, width, rotary / 2, static_cast<float>(position), base);
    check(cudaGetLastError(), "RoPE");
}

void binary(Binary op, Input a, Input b, Output out, const Stream& stream) {
    if (broadcast_shape(a.shape(), b.shape()) != out.shape())
        throw std::invalid_argument("CUDA binary output shape mismatch");
    const Operand x{a.broadcast_to(out.shape())}, y{b.broadcast_to(out.shape())};
    auto* dst = dense(out);
    if ((x.data == dst && x.rank) || (y.data == dst && y.rank))
        throw std::invalid_argument("invalid in-place CUDA broadcast");
    pointwise<<<blocks(out.numel()), threads, 0, stream.get()>>>(op, x, y, dst, out.numel());
    check(cudaGetLastError(), "pointwise");
}
} // namespace lumen::cuda
