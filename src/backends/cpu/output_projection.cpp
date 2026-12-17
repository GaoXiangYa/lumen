#include "output_projection.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

#if defined(LUMEN_PACKED_PROJECTION) && defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define LUMEN_AVX2_PROJECTION
#endif

namespace lumen::cpu {
namespace {
constexpr std::size_t tile_rows = 32;
static_assert(tile_rows == 4 * 8); // Four vectors of eight FP32 logits.

#ifdef LUMEN_AVX2_PROJECTION
// One SIMD lane per logit. Accumulate in hidden-index order, with no horizontal
// reduction. Four independent accumulators hide the latency of the additions.
template <bool bf16>
__attribute__((target("avx2,f16c"))) void project_tile(const std::uint16_t* packed, Input hidden,
                                                       float* result) {
    __m256 sums[4]{};
    for (float x : hidden) {
        const auto factor = _mm256_set1_ps(x);
        for (int i = 0; i < 4; ++i) {
            const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + 8 * i));
            __m256 values;
            if constexpr (bf16) {
                values = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
            } else {
                values = _mm256_cvtph_ps(bits);
            }
            sums[i] = _mm256_add_ps(sums[i], _mm256_mul_ps(factor, values));
        }
        packed += tile_rows;
    }
    for (int i = 0; i < 4; ++i) {
        _mm256_storeu_ps(result + 8 * i, sums[i]);
    }
}
#endif
} // namespace

OutputProjection::OutputProjection(WeightReader& reader, const ggufpp::tensor_info& tensor,
                                   int threads)
    : reader_(reader), tensor_(tensor), threads_(threads) {
    if (threads < 1) {
        throw std::invalid_argument("projection requires a positive thread count");
    }
    if (tensor.dimensions.size() != 2 || !tensor.dimensions[0] || !tensor.dimensions[1]) {
        throw std::invalid_argument("projection requires a nonempty matrix");
    }
#ifdef LUMEN_AVX2_PROJECTION
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) {
        if (tensor.type == ggufpp::tensor_type::bf16) {
            kernel_ = project_tile<true>;
        } else if (tensor.type == ggufpp::tensor_type::f16) {
            kernel_ = project_tile<false>;
        }
    }
#endif
    if (!kernel_) {
        return;
    }

    const auto width = tensor.dimensions[0], vocab = tensor.dimensions[1];
    const auto tiles = 1 + (vocab - 1) / tile_rows;
    if (width >
        std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) / tile_rows / tiles) {
        throw std::length_error("packed output matrix is too large");
    }
    const auto stride = width * tile_rows;
    packed_ = std::make_unique_for_overwrite<std::uint16_t[]>(tiles * stride);
    // Read a batch serially, then transpose independent 32-row tiles in parallel.
    // Consecutive packed values multiply the same feature in different logits.
    const auto batch = std::min<std::size_t>(tiles, 4 * static_cast<std::size_t>(threads_));
    std::vector<std::uint16_t> rows(batch * stride);
    for (std::size_t start = 0; start < tiles; start += batch) {
        const auto n = std::min<std::size_t>(batch, tiles - start);
        const auto offset = start * stride;
        const auto valid = std::min<std::size_t>(n * stride, tensor.element_count - offset);
        reader.read_half(tensor.name, offset, std::span{rows}.first(valid));
        std::fill(rows.data() + valid, rows.data() + n * stride, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_) if (threads_ > 1 && n > 1)
#endif
        for (std::size_t tile = 0; tile < n; ++tile) {
            const auto* src = rows.data() + tile * stride;
            auto* dst = packed_.get() + offset + tile * stride;
            for (std::size_t j = 0; j < width; ++j) {
                for (std::size_t row = 0; row < tile_rows; ++row) {
                    *dst++ = src[row * width + j];
                }
            }
        }
    }
}

auto OutputProjection::project(Input hidden) const -> Vector {
    const auto width = hidden.size(), vocab = static_cast<std::size_t>(tensor_.dimensions[1]);
    if (width != tensor_.dimensions[0]) {
        throw std::invalid_argument("projection input width does not match output matrix");
    }
    Vector logits(vocab);
    if (!kernel_) {
        // Portable, low-memory reference path, including all F32 heads.
        constexpr std::size_t rows_per_block = 128;
        Vector block(std::min(rows_per_block, vocab) * width);
        for (std::size_t first = 0; first < vocab; first += rows_per_block) {
            const auto count = std::min(rows_per_block, vocab - first);
            auto rows = std::span{block}.first(count * width);
            reader_.read(tensor_.name, first * width, rows);
            matvec_into({rows, {count, width}}, hidden, std::span{logits}.subspan(first, count),
                        threads_);
        }
        return logits;
    }

    const auto tiles = static_cast<std::ptrdiff_t>(vocab / tile_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_) if (threads_ > 1 && tiles > 1)
#endif
    for (std::ptrdiff_t tile = 0; tile < tiles; ++tile) {
        const auto first = static_cast<std::size_t>(tile) * tile_rows;
        kernel_(packed_.get() + first * width, hidden, logits.data() + first);
    }
    if (const auto tail = vocab % tile_rows) {
        std::array<float, tile_rows> last;
        const auto first = vocab - tail;
        kernel_(packed_.get() + first * width, hidden, last.data());
        std::copy_n(last.data(), tail, logits.data() + first);
    }
    return logits;
}

} // namespace lumen::cpu
