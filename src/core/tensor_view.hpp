#pragma once

#include "shape.hpp"
#include <lumen/device.hpp>

#include <algorithm>
#include <concepts>
#include <utility>

namespace lumen {
namespace cuda {
struct DeviceAccess;
}

// A view borrows storage. data_ points to logical index [0, ... , 0], which
// need not be the lowest address when an axis runs backwards.
template <TensorElement T, Device D = Device::cpu> class TensorView {
    using Strides = std::array<std::ptrdiff_t, Shape::max_rank>;

  public:
    static constexpr Device device = D;
    static constexpr DType dtype = dtype_of<T>();

    template <typename U, std::size_t N>
        requires(D == Device::cpu && std::convertible_to<std::span<U, N>, std::span<T>>)
    TensorView(std::span<U, N> storage, Shape shape)
        : data_{storage.data()}, shape_{shape}, strides_{dense_strides(shape)} {
        if (storage.size() != shape.numel()) {
            throw std::invalid_argument("tensor shape does not match storage length");
        }
    }

    // Strides and offset count elements, not bytes. Check both extremes
    // before forming a pointer, even if the logical origin is in bounds.
    template <typename U, std::size_t N>
        requires(D == Device::cpu && std::convertible_to<std::span<U, N>, std::span<T>>)
    TensorView(std::span<U, N> storage, Shape shape, std::initializer_list<std::ptrdiff_t> strides,
               std::size_t offset = 0)
        : TensorView(storage, shape, std::span{strides}, offset) {}

    template <typename U, std::size_t N>
        requires(D == Device::cpu && std::convertible_to<std::span<U, N>, std::span<T>>)
    TensorView(std::span<U, N> storage, Shape shape, std::span<const std::ptrdiff_t> strides,
               std::size_t offset = 0)
        : data_{storage.data()}, shape_{shape} {
        if (strides.size() != shape.rank()) {
            throw std::invalid_argument("expected one stride per axis");
        }
        if (offset >= storage.size() || !std::in_range<std::ptrdiff_t>(storage.size())) {
            throw std::out_of_range("invalid tensor storage or offset");
        }
        std::size_t before = offset, after = storage.size() - offset - 1;
        std::size_t axis = 0;
        for (const auto stride : strides) {
            const auto extent = shape[axis];
            if (!std::is_const_v<T> && stride == 0 && extent > 1) {
                throw std::invalid_argument("expanded axes require a read-only view");
            }
            auto& room = stride < 0 ? before : after;
            room -= checked_distance(extent, stride, room);
            strides_[axis++] = stride;
        }
        data_ += offset;
    }

    template <typename U>
        requires(std::is_const_v<T> && std::same_as<U, std::remove_const_t<T>>)
    TensorView(const TensorView<U, D>& other)
        : data_{other.data_}, shape_{other.shape_}, strides_{other.strides_} {}

    [[nodiscard]] auto shape() const noexcept -> Shape { return shape_; }
    [[nodiscard]] auto numel() const noexcept -> std::size_t { return shape_.numel(); }
    [[nodiscard]] auto stride(std::size_t axis) const -> std::ptrdiff_t {
        if (axis >= shape_.rank()) {
            throw std::out_of_range("stride axis outside rank");
        }
        return strides_[axis];
    }

    [[nodiscard]] auto is_contiguous() const noexcept -> bool {
        std::size_t expected = 1;
        for (auto axis = shape_.rank(); axis-- > 0;) {
            // A singleton axis never contributes to the address.
            if (shape_[axis] > 1 && !std::cmp_equal(strides_[axis], expected)) {
                return false;
            }
            expected *= shape_[axis];
        }
        return true;
    }

    [[nodiscard]] auto span() const -> std::span<T>
        requires(D == Device::cpu)
    {
        if (!is_contiguous()) {
            throw std::invalid_argument("span requires a contiguous tensor");
        }
        return {data_, numel()};
    }

    template <std::integral... Indices>
        requires(D == Device::cpu)
    [[nodiscard]] auto at(Indices... indices) const -> T& {
        if (sizeof...(indices) != shape_.rank()) {
            throw std::invalid_argument("expected one index per axis");
        }
        return data_[offset({static_cast<std::size_t>(indices)...})];
    }

    // Flat indices follow logical row-major order regardless of physical layout.
    [[nodiscard]] auto flat(std::size_t index) const -> T& requires(D == Device::cpu) {
        if (index >= numel()) {
            throw std::out_of_range("flat index outside tensor");
        }
        std::ptrdiff_t distance = 0;
        for (auto axis = shape_.rank(); axis-- > 0;) {
            distance += static_cast<std::ptrdiff_t>(index % shape_[axis]) * strides_[axis];
            index /= shape_[axis];
        }
        return data_[distance];
    }

    // Expanded axes keep reading the same element. The result is read-only
    // even for mutable input, since multiple logical indices can alias.
    [[nodiscard]] auto broadcast_to(Shape target) const -> TensorView<const T, D> {
        if (target.rank() < shape_.rank()) {
            throw std::invalid_argument("broadcast cannot remove axes");
        }
        const auto leading = target.rank() - shape_.rank();
        Strides strides{};
        for (std::size_t i = 0; i < shape_.rank(); ++i) {
            if (shape_[i] == target[leading + i]) {
                strides[leading + i] = strides_[i];
            } else if (shape_[i] != 1) {
                throw std::invalid_argument("broadcast can only expand singleton axes");
            }
        }
        return TensorView<const T, D>(data_, target, strides);
    }

    [[nodiscard]] auto reshape(Shape shape) const -> TensorView {
        if (shape == shape_) {
            return *this;
        }
        if (shape.numel() != numel() || !is_contiguous()) {
            throw std::invalid_argument("reshape requires contiguous storage and equal size");
        }
        return TensorView(data_, shape, dense_strides(shape));
    }

    template <std::integral... Indices>
        requires(sizeof...(Indices) > 0)
    [[nodiscard]] auto slice(Indices... indices) const -> TensorView {
        const auto tail = shape_.suffix(sizeof...(indices));
        Strides strides{};
        for (std::size_t i = sizeof...(indices); i < Shape::max_rank; ++i) {
            strides[i - sizeof...(indices)] = strides_[i];
        }
        return TensorView(data_ + offset({static_cast<std::size_t>(indices)...}), tail, strides);
    }

    [[nodiscard]] auto strided_slice(std::size_t axis, std::size_t first, std::size_t count,
                                     std::ptrdiff_t step = 1) const -> TensorView {
        const auto extent = shape_[axis];
        if (first >= extent || count == 0 || step == 0) {
            throw std::invalid_argument("invalid slice start, length or step");
        }
        checked_distance(count, step, step < 0 ? first : extent - 1 - first);
        auto dims = shape_.dimensions();
        dims[axis] = count;
        auto strides = strides_;
        // A second selected element proves the new stride fits the storage.
        strides[axis] = count == 1 ? 0 : strides_[axis] * step;
        return TensorView(data_ + static_cast<std::ptrdiff_t>(first) * strides_[axis],
                          Shape(std::span{dims}.first(shape_.rank())), strides);
    }

    [[nodiscard]] auto permute(std::initializer_list<std::size_t> axes) const -> TensorView {
        if (axes.size() != shape_.rank()) {
            throw std::invalid_argument("permutation must contain every axis");
        }
        auto dims = shape_.dimensions();
        Strides strides{};
        std::array<bool, Shape::max_rank> seen{};
        std::size_t i = 0;
        for (auto axis : axes) {
            if (axis >= shape_.rank() || seen[axis]) {
                throw std::invalid_argument("invalid tensor permutation");
            }
            seen[axis] = true;
            dims[i] = shape_[axis];
            strides[i++] = strides_[axis];
        }
        return TensorView(data_, Shape(std::span{dims}.first(shape_.rank())), strides);
    }

    [[nodiscard]] auto transpose(std::size_t a, std::size_t b) const -> TensorView {
        auto dims = shape_.dimensions();
        if (a >= shape_.rank() || b >= shape_.rank()) {
            throw std::out_of_range("transpose axis outside rank");
        }
        auto strides = strides_;
        std::swap(dims[a], dims[b]);
        std::swap(strides[a], strides[b]);
        return TensorView(data_, Shape(std::span{dims}.first(shape_.rank())), strides);
    }

  private:
    template <TensorElement, Device> friend class TensorView;
    friend struct cuda::DeviceAccess;
    TensorView(T* data, Shape shape, Strides strides)
        : data_{data}, shape_{shape}, strides_{strides} {}

    static auto dense_strides(Shape shape) -> Strides {
        Strides strides{};
        std::size_t width = 1;
        for (auto axis = shape.rank(); axis-- > 0;) {
            strides[axis] = static_cast<std::ptrdiff_t>(width);
            width *= shape[axis];
        }
        return strides;
    }

    static auto checked_distance(std::size_t count, std::ptrdiff_t step,
                                 std::size_t room) -> std::size_t {
        // Use unsigned magnitude so even PTRDIFF_MIN cannot overflow on negation.
        const auto bits = static_cast<std::size_t>(step);
        const auto magnitude = step < 0 ? std::size_t{0} - bits : bits;
        if (magnitude && count - 1 > room / magnitude) {
            throw std::out_of_range("tensor strides exceed storage or slice bounds");
        }
        return (count - 1) * magnitude;
    }

    [[nodiscard]] auto offset(std::initializer_list<std::size_t> indices) const -> std::ptrdiff_t {
        std::ptrdiff_t distance = 0;
        std::size_t axis = 0;
        for (auto index : indices) {
            if (index >= shape_[axis]) {
                throw std::out_of_range("tensor index outside dimension");
            }
            distance += static_cast<std::ptrdiff_t>(index) * strides_[axis++];
        }
        return distance;
    }

    T* data_;
    Shape shape_;
    Strides strides_{};
};
} // namespace lumen
