#include "attention.hpp"
#include "kernel.cuh"
#include <math_constants.h>

namespace lumen::cuda {
namespace {
using namespace detail;
__global__ void split(const float* packed, float* q, float* k, float* v, std::size_t dim,
                      std::size_t qw, std::size_t kw) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < qw)
        q[i] = packed[(i / dim) * 2 * dim + i % dim];
    if (i < kw) {
        k[i] = packed[2 * qw + i];
        v[i] = packed[2 * qw + kw + i];
    }
}

struct Plane {
    const float* contiguous;
    const float* const* pages;
    std::size_t tokens, width, offset;

    __device__ const float* row(std::size_t t) const {
        return pages ? pages[t / tokens] + offset + (t % tokens) * width : contiguous + t * width;
    }
};

// A block handles one GQA query head and up to four consecutive queries.
// Keep Q and one score tile on chip. Each K/V feature is read once per tile
// of queries, even when the visible prefix spans multiple cache pages.
constexpr int max_dim = 256;
constexpr int tile = 32;
template <bool Maximum = false> __device__ float warp_reduce(float x) {
    for (int step = 16; step; step /= 2) {
        const float other = __shfl_xor_sync(0xffffffff, x, step);
        x = Maximum ? fmaxf(x, other) : x + other;
    }
    return x;
}

template <int Rows>
__global__ void flash_attention(const float* packed, Plane keys, Plane values, float* out,
                                std::size_t position, std::size_t rows, std::size_t heads,
                                std::size_t group, std::size_t dim) {
    constexpr int features = max_dim / threads;
    static_assert(threads % tile == 0 && threads / tile >= Rows && max_dim % threads == 0);
    const int lane = threadIdx.x % tile, warp = threadIdx.x / tile;
    const auto head = blockIdx.x % heads;
    const auto first = blockIdx.x / heads * Rows;
    const int count = Rows == 1 ? 1 : (rows - first < Rows ? static_cast<int>(rows - first) : Rows);
    const auto length = position + first + count;
    const auto kv_offset = head / group * dim;
    const auto qw = heads * dim;
    const float scale = 1.F / sqrtf(static_cast<float>(dim));

    __shared__ float query[Rows][max_dim], scores[Rows][tile];
    __shared__ float correction[Rows], denominator[Rows];
    __shared__ const float* key_rows[tile];
    __shared__ const float* value_rows[tile];
    float acc[Rows][features]{};
    float maximum = -CUDART_INF_F, sum = 0;
    for (int r = 0; r < count; ++r)
        for (std::size_t j = threadIdx.x; j < dim; j += threads)
            query[r][j] = out[(first + r) * qw + head * dim + j];
    __syncthreads();

    for (std::size_t start = 0; start < length; start += tile) {
        const int size = length - start < tile ? static_cast<int>(length - start) : tile;
        // Resolve the page table once per key, in parallel across the tile.
        if (threadIdx.x < size) {
            const auto t = start + threadIdx.x;
            key_rows[threadIdx.x] = keys.row(t) + kv_offset;
            value_rows[threadIdx.x] = values.row(t) + kv_offset;
        }
        __syncthreads();
        // Each warp computes one column of Q K^T at a time.
        for (int i = warp; i < size; i += threads / tile) {
            const auto* key = key_rows[i];
            float dot[Rows]{};
            for (std::size_t j = lane; j < dim; j += tile) {
                const float k = key[j];
                for (int r = 0; r < count; ++r)
                    dot[r] += query[r][j] * k;
            }
            for (int r = 0; r < count; ++r) {
                const float result = warp_reduce(dot[r]);
                if (!lane)
                    scores[r][i] = result * scale;
            }
        }
        __syncthreads();

        // One warp per query maintains its online softmax across tiles.
        // K/V for the entire prompt block is present, so mask future tokens.
        if (warp < count) {
            const bool visible = start + lane <= position + first + warp;
            const float score = visible ? scores[warp][lane] : -CUDART_INF_F;
            const float next = fmaxf(maximum, warp_reduce<true>(score));
            const float alpha = expf(maximum - next);
            const float weight = expf(score - next);
            maximum = next;
            sum = alpha * sum + warp_reduce(weight);
            scores[warp][lane] = weight;
            if (!lane) {
                correction[warp] = alpha;
                denominator[warp] = sum;
            }
        }
        __syncthreads();

        for (int f = 0; f < features; ++f) {
            const auto j = threadIdx.x + f * threads;
            if (j >= dim)
                continue;
            for (int r = 0; r < count; ++r)
                acc[r][f] *= correction[r];
            for (int i = 0; i < size; ++i) {
                const float value = value_rows[i][j];
                for (int r = 0; r < count; ++r)
                    acc[r][f] += scores[r][i] * value;
            }
        }
        __syncthreads();
    }

    for (int r = 0; r < count; ++r) {
        const auto* gate = packed + (first + r) * 2 * (qw + keys.width) + (2 * head + 1) * dim;
        for (int f = 0; f < features; ++f) {
            const auto j = threadIdx.x + f * threads;
            if (j < dim)
                out[(first + r) * qw + head * dim + j] =
                    acc[r][f] / denominator[r] * sigmoid(gate[j]);
        }
    }
}

// Assign one block to each (query head, visible position) dot product.
__global__ void dots(const float* q, Plane keys, float* scores, std::size_t length,
                     std::size_t group, std::size_t dim) {
    const auto head = blockIdx.x / length;
    const auto t = blockIdx.x % length;
    q += head * dim;
    const auto* key = keys.row(t) + (head / group) * dim;
    float sum = 0;
    for (std::size_t j = threadIdx.x; j < dim; j += blockDim.x)
        sum += q[j] * key[j];
    const float dot = reduce(sum);
    if (!threadIdx.x)
        scores[blockIdx.x] = dot / sqrtf(static_cast<float>(dim));
}

__global__ void combine(const float* packed, const float* scores, Plane values, float* out,
                        std::size_t length, std::size_t group, std::size_t dim) {
    const std::size_t h = blockIdx.x;
    for (std::size_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float sum = 0;
        // Resolve the page address once, then walk rows in causal order.
        // Preserve the serial accumulation order of the contiguous reference.
        for (std::size_t start = 0, page = 0; start < length; start += values.tokens, ++page) {
            const auto* base =
                values.pages ? values.pages[page] + values.offset : values.contiguous;
            const auto count = length - start < values.tokens ? length - start : values.tokens;
            const auto* feature = base + (h / group) * dim + j;
            for (std::size_t t = 0; t < count; ++t)
                sum += scores[h * length + start + t] * feature[t * values.width];
        }
        out[h * dim + j] = sum * sigmoid(packed[(2 * h + 1) * dim + j]);
    }
}
} // namespace

void full_attention(Input qkv, Input q_norm, Input k_norm, FullState state, Output out,
                    std::size_t position, std::size_t rotary, float base, float epsilon,
                    const Stream& stream) {
    const auto cache = state.keys.shape();
    if (cache.rank() != 3 || cache != state.values.shape() ||
        position / cache[0] >= (state.pages ? state.page_count : 1))
        throw std::invalid_argument("invalid CUDA KV cache shape or position");
    const auto rows = out.shape().rank() == 2 ? out.shape()[0] : 1;
    const auto local = position % cache[0];
    const auto dim = cache[2], kv_heads = cache[1], qw = out.numel() / rows, heads = qw / dim,
               kw = kv_heads * dim, length = position + 1;
    if (!heads || heads % kv_heads || qw % dim || rows > cache[0] - local ||
        (out.shape() != Shape{qw} && out.shape() != Shape{rows, qw}) ||
        (qkv.shape() != Shape{rows, 2 * (qw + kw)} &&
         !(rows == 1 && qkv.shape() == Shape{2 * (qw + kw)})) ||
        q_norm.shape() != Shape{dim} || k_norm.shape() != Shape{dim} ||
        (state.scores ? rows != 1 || state.scores->numel() < Shape{heads, length}.numel()
                      : dim > max_dim) ||
        !rotary || rotary > dim || rotary % 2 || !(base > 0) || !(epsilon > 0))
        throw std::invalid_argument("invalid CUDA attention shape or parameters");
    const auto* packed = dense(qkv);
    auto* q = dense(out);
    auto* keys = dense(state.keys);
    auto* values = dense(state.values);
    const auto plane = cache[0] * kw;
    const Plane key_rows{keys, state.pages, cache[0], kw, 2 * state.layer * plane};
    const Plane value_rows{values, state.pages, cache[0], kw, (2 * state.layer + 1) * plane};
    const auto queries = out.reshape({rows, heads, dim});
    for (std::size_t r = 0; r < rows; ++r) {
        const auto offset = (local + r) * kw;
        split<<<blocks(qw), threads, 0, stream.get()>>>(
            packed + r * 2 * (qw + kw), q + r * qw, keys + offset, values + offset, dim, qw, kw);
        check(cudaGetLastError(), "split QKV");
        auto query = queries.slice(r);
        auto key = state.keys.slice(local + r);
        rms_norm(query, q_norm, query, epsilon, stream);
        rms_norm(key, k_norm, key, epsilon, stream);
        rope(query, rotary, position + r, base, stream);
        rope(key, rotary, position + r, base, stream);
    }
    if (!state.scores) {
        if (rows == 1)
            flash_attention<1><<<extent(heads), threads, 0, stream.get()>>>(
                packed, key_rows, value_rows, q, position, rows, heads, heads / kv_heads, dim);
        else
            flash_attention<4><<<extent(heads * ((rows + 3) / 4)), threads, 0, stream.get()>>>(
                packed, key_rows, value_rows, q, position, rows, heads, heads / kv_heads, dim);
        check(cudaGetLastError(), "flash attention");
        return;
    }
    auto scores = state.scores->reshape({state.scores->numel()})
                      .strided_slice(0, 0, heads * length)
                      .reshape({heads, length});
    auto* scratch = dense(scores);
    dots<<<extent(heads * length), threads, 0, stream.get()>>>(q, key_rows, scratch, length,
                                                               heads / kv_heads, dim);
    check(cudaGetLastError(), "attention dots");
    softmax(scores, stream);
    // All dot products have consumed Q. Reuse its storage for the gated output.
    combine<<<extent(heads), threads, 0, stream.get()>>>(packed, scratch, value_rows, q, length,
                                                         heads / kv_heads, dim);
    check(cudaGetLastError(), "attention values");
}
} // namespace lumen::cuda
