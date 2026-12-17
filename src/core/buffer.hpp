#pragma once

#include "tensor_view.hpp"

#include <span>
#include <vector>

namespace lumen {

// Each device specializes allocation and the construction of borrowed views.
template <TensorElement T, Device D = Device::cpu>
    requires(!std::is_const_v<T>)
class Buffer;

template <TensorElement T> class Buffer<T, Device::cpu> {
  public:
    explicit Buffer(std::size_t count) : storage_(count) {}
    Buffer(const Buffer&) = delete;
    auto operator=(const Buffer&) -> Buffer& = delete;
    Buffer(Buffer&&) noexcept = default;
    auto operator=(Buffer&&) noexcept -> Buffer& = default;

    [[nodiscard]] auto view(Shape shape) & -> TensorView<T> { return {span(), shape}; }
    [[nodiscard]] auto view(Shape shape) const& -> TensorView<const T> { return {span(), shape}; }
    auto view(Shape) const&& -> TensorView<const T> = delete;
    [[nodiscard]] auto span() & noexcept -> std::span<T> { return storage_; }
    [[nodiscard]] auto span() const& noexcept -> std::span<const T> { return storage_; }
    auto span() const&& -> std::span<const T> = delete;

  private:
    std::vector<T> storage_;
};
} // namespace lumen
