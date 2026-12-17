#pragma once

#include "buffer.hpp"
#include "tensor_view.hpp"

#include <algorithm>

namespace lumen {

// The owner has a fixed shape and moves with its buffer. Only views can
// reshape or slice, so metadata on the owner always describes all storage.
template <TensorElement T, Device D = Device::cpu>
    requires(!std::is_const_v<T>)
class Tensor {
  public:
    static constexpr Device device = D;
    static constexpr DType dtype = dtype_of<T>();

    explicit Tensor(Shape shape) : shape_{shape}, buffer_{shape.bytes<T>() / sizeof(T)} {}

    [[nodiscard]] auto shape() const noexcept -> Shape { return shape_; }
    [[nodiscard]] auto numel() const noexcept -> std::size_t { return shape_.numel(); }
    [[nodiscard]] auto view() & -> TensorView<T, D> { return {buffer_.span(), shape_}; }
    [[nodiscard]] auto view() const& -> TensorView<const T, D> { return {buffer_.span(), shape_}; }
    auto view() const&& -> TensorView<const T, D> = delete;

  private:
    Shape shape_;
    Buffer<T, D> buffer_;
};

template <TensorElement T> void copy(Tensor<T>& destination, const Tensor<T>& source) {
    if (destination.shape() != source.shape()) {
        throw std::invalid_argument("tensor copy requires identical shapes");
    }
    if (&destination != &source) {
        std::ranges::copy(source.view().span(), destination.view().span().begin());
    }
}

template <TensorElement T> [[nodiscard]] auto clone(const Tensor<T>& source) -> Tensor<T> {
    Tensor<T> result{source.shape()};
    copy(result, source);
    return result;
}
// Materialize a view in logical order when a downstream operation needs a span.
template <TensorElement T>
[[nodiscard]] auto contiguous(TensorView<T> source) -> Tensor<std::remove_const_t<T>> {
    Tensor<std::remove_const_t<T>> result{source.shape()};
    auto output = result.view().span();
    if (source.is_contiguous()) {
        std::ranges::copy(source.span(), output.begin());
    } else {
        for (std::size_t i = 0; i < output.size(); ++i) {
            output[i] = source.flat(i);
        }
    }
    return result;
}
} // namespace lumen
