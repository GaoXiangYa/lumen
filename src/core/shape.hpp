#pragma once

#include "dtype.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>

namespace lumen {

// Logical dimensions are independent of a view's physical strides.
class Shape {
  public:
    static constexpr std::size_t max_rank = 4;

    Shape(std::initializer_list<std::size_t> dims) : Shape(std::span{dims}) {}

    explicit Shape(std::span<const std::size_t> dims) : rank_{dims.size()} {
        if (dims.empty() || dims.size() > max_rank) {
            throw std::invalid_argument("tensor rank must be in [1, 4]");
        }
        for (std::size_t i = 0; i < rank_; ++i) {
            if (dims[i] == 0) {
                throw std::invalid_argument("tensor dimensions must be positive");
            }
            dims_[i] = dims[i];
            numel_ = checked_product(numel_, dims[i]);
        }
    }

    [[nodiscard]] auto dimensions() const noexcept { return dims_; }
    [[nodiscard]] auto rank() const noexcept -> std::size_t { return rank_; }
    [[nodiscard]] auto numel() const noexcept -> std::size_t { return numel_; }
    template <TensorElement T> [[nodiscard]] auto bytes() const -> std::size_t {
        return checked_product(numel_, sizeof(T));
    }

    [[nodiscard]] auto operator[](std::size_t axis) const -> std::size_t {
        if (axis >= rank_) {
            throw std::out_of_range("tensor axis outside rank");
        }
        return dims_[axis];
    }

    [[nodiscard]] auto suffix(std::size_t first) const -> Shape {
        if (first >= rank_) {
            throw std::out_of_range("tensor slice must leave at least one axis");
        }
        return Shape(std::span{dims_}.subspan(first, rank_ - first));
    }

    auto operator==(const Shape&) const -> bool = default;

  private:
    static auto checked_product(std::size_t a, std::size_t b) -> std::size_t {
        if (a > std::numeric_limits<std::size_t>::max() / b) {
            throw std::overflow_error("tensor size overflow");
        }
        return a * b;
    }

    std::array<std::size_t, max_rank> dims_{};
    std::size_t rank_;
    std::size_t numel_{1};
};

// Align trailing axes, treating missing leading dimensions as singletons.
[[nodiscard]] inline auto broadcast_shape(const Shape& a, const Shape& b) -> Shape {
    const auto rank = std::max(a.rank(), b.rank());
    std::array<std::size_t, Shape::max_rank> dims{};
    for (std::size_t i = 0; i < rank; ++i) {
        const auto x = i < a.rank() ? a[a.rank() - 1 - i] : 1;
        const auto y = i < b.rank() ? b[b.rank() - 1 - i] : 1;
        if (x != y && x != 1 && y != 1) {
            throw std::invalid_argument("incompatible tensor dimensions for broadcasting");
        }
        dims[rank - 1 - i] = std::max(x, y);
    }
    return Shape(std::span{dims}.first(rank));
}
} // namespace lumen
