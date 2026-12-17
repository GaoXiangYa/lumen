#include "attention.hpp"
#include "kernel.cuh"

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
    const auto dim = cache[2], kv_heads = cache[1], heads = out.numel() / dim,
               length = position + 1;
    const auto kw = kv_heads * dim, qw = out.numel();
    if (!heads || heads % kv_heads || qw % dim || qkv.numel() != 2 * (qw + kw) ||
        q_norm.shape() != Shape{dim} || k_norm.shape() != Shape{dim} ||
        state.scores.numel() < Shape{heads, length}.numel() || !rotary || rotary > dim ||
        rotary % 2 || !(base > 0) || !(epsilon > 0))
        throw std::invalid_argument("invalid CUDA attention shape or parameters");
    auto query = out.reshape({heads, dim});
    auto scores = state.scores.reshape({state.scores.numel()})
                      .strided_slice(0, 0, heads * length)
                      .reshape({heads, length});
    const auto* packed = dense(qkv);
    auto* q = dense(query);
    auto* keys = dense(state.keys);
    auto* values = dense(state.values);
    auto* scratch = dense(scores);
    const auto local = position % cache[0];
    const auto plane = cache[0] * kw;
    const Plane key_rows{keys, state.pages, cache[0], kw, 2 * state.layer * plane};
    const Plane value_rows{values, state.pages, cache[0], kw, (2 * state.layer + 1) * plane};
    split<<<blocks(qw), threads, 0, stream.get()>>>(packed, q, keys + local * kw,
                                                    values + local * kw, dim, qw, kw);
    check(cudaGetLastError(), "split QKV");
    auto key = state.keys.slice(local);
    rms_norm(query, q_norm, query, epsilon, stream);
    rms_norm(key, k_norm, key, epsilon, stream);
    rope(query, rotary, position, base, stream);
    rope(key, rotary, position, base, stream);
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
