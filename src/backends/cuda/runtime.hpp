#pragma once

#include "core/tensor.hpp"
#include <cuda_runtime_api.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace lumen::cuda {

void check(cudaError_t status, const char* operation);

class Stream {
  public:
    Stream();
    ~Stream();
    Stream(const Stream&) = delete;
    auto operator=(const Stream&) -> Stream& = delete;
    [[nodiscard]] auto get() const noexcept -> cudaStream_t { return stream_; }
    void synchronize() const;

  private:
    cudaStream_t stream_{};
};

template <typename T> using View = TensorView<T, Device::cuda>;
using Input = View<const float>;
using Output = View<float>;
using Array = Tensor<float, Device::cuda>;

// Keep raw device addresses inside the CUDA implementation. They are passed
// to the runtime or a kernel, never exposed as a host span.
struct DeviceAccess {
    template <typename T> static auto view(T* data, Shape shape) -> View<T> {
        return View<T>(data, shape, View<T>::dense_strides(shape));
    }
    template <typename T> static auto pointer(View<T> view) -> T* { return view.data_; }
};

template <typename T> auto dense(View<T> view) -> T* {
    if (!view.is_contiguous()) {
        throw std::invalid_argument("CUDA operation requires contiguous storage");
    }
    return DeviceAccess::pointer(view);
}

template <typename T>
void upload(View<T> dst, std::span<const std::type_identity_t<T>> src, const Stream& stream) {
    if (dst.numel() != src.size())
        throw std::invalid_argument("CUDA upload size mismatch");
    check(cudaMemcpyAsync(dense(dst), src.data(), src.size_bytes(), cudaMemcpyHostToDevice,
                          stream.get()),
          "upload");
    // Callers may immediately reuse or release pageable host buffers.
    stream.synchronize();
}

template <typename T>
auto download(View<T> src, const Stream& stream) -> std::vector<std::remove_const_t<T>> {
    std::vector<std::remove_const_t<T>> result(src.numel());
    check(cudaMemcpyAsync(result.data(), dense(src), src.shape().template bytes<T>(),
                          cudaMemcpyDeviceToHost, stream.get()),
          "download");
    stream.synchronize();
    return result;
}

void zero(Output dst, const Stream& stream);
void copy(Output dst, Input src, const Stream& stream);
} // namespace lumen::cuda

namespace lumen {
template <TensorElement T> class Buffer<T, Device::cuda> {
  public:
    explicit Buffer(std::size_t count) : count_{count} {
        void* ptr = nullptr;
        cuda::check(cudaMalloc(&ptr, Shape{count}.bytes<T>()), "cudaMalloc");
        data_.reset(static_cast<T*>(ptr));
    }
    [[nodiscard]] auto view(Shape shape) & -> cuda::View<T> {
        validate(shape);
        return cuda::DeviceAccess::view(data_.get(), shape);
    }
    [[nodiscard]] auto view(Shape shape) const& -> cuda::View<const T> {
        validate(shape);
        return cuda::DeviceAccess::view(static_cast<const T*>(data_.get()), shape);
    }
    auto view(Shape) const&& -> cuda::View<const T> = delete;

  private:
    void validate(Shape shape) const {
        if (!data_ || count_ != shape.numel())
            throw std::invalid_argument("invalid CUDA buffer view");
    }
    struct Release {
        void operator()(T* data) const noexcept { cudaFree(data); }
    };
    std::unique_ptr<T, Release> data_;
    std::size_t count_;
};
} // namespace lumen
