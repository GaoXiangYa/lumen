#pragma once

#include "device.hpp"
#include "shape.hpp"

#include <concepts>

namespace lumen {

// A view borrows storage. Resize the owner before taking a view, and obtain
// a fresh view after any operation that may reallocate the underlying buffer.
template <TensorElement T, Device D = Device::cpu> class TensorView {
  public:
    static constexpr Device device = D;
    static constexpr DType dtype = dtype_of<T>();

    // Only a host view may be constructed from a span or expose one. Requiring
    // an explicit span also avoids borrowing a temporary vector by accident.
    template <typename U, std::size_t N>
        requires(D == Device::cpu && std::convertible_to<std::span<U, N>, std::span<T>>)
    TensorView(std::span<U, N> storage, Shape shape) : data_{storage.data()}, shape_{shape} {
        if (storage.size() != shape.numel()) {
            throw std::invalid_argument("tensor shape does not match storage length");
        }
    }

    template <typename U>
        requires(std::is_const_v<T> && std::same_as<U, std::remove_const_t<T>>)
    TensorView(TensorView<U, D> other) : data_{other.data_}, shape_{other.shape_} {}

    [[nodiscard]] auto shape() const noexcept -> const Shape& { return shape_; }
    [[nodiscard]] auto numel() const noexcept -> std::size_t { return shape_.numel(); }
    [[nodiscard]] auto span() const noexcept -> std::span<T>
        requires(D == Device::cpu)
    {
        return {data_, numel()};
    }

    [[nodiscard]] auto reshape(Shape shape) const -> TensorView {
        if (shape.numel() != numel()) {
            throw std::invalid_argument("reshape must preserve the element count");
        }
        return TensorView(data_, shape);
    }

    // Index the leading axes only. For [time, head, feature], slice(t, h)
    // returns a contiguous feature vector without copying or allocating.
    template <std::integral... Indices>
        requires(sizeof...(Indices) > 0)
    [[nodiscard]] auto slice(Indices... indices) const -> TensorView {
        const auto tail = shape_.suffix(sizeof...(Indices));
        std::size_t offset = 0;
        std::size_t axis = 0;
        for (const auto index : {static_cast<std::size_t>(indices)...}) {
            const auto extent = shape_[axis++];
            if (index >= extent) {
                throw std::out_of_range("tensor slice index outside dimension");
            }
            offset = offset * extent + index;
        }
        return TensorView(data_ + offset * tail.numel(), tail);
    }

  private:
    template <TensorElement, Device> friend class TensorView;
    TensorView(T* data, Shape shape) : data_{data}, shape_{shape} {}

    T* data_;
    Shape shape_;
};

} // namespace lumen
