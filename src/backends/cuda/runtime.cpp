#include "runtime.hpp"

namespace lumen::cuda {
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string{"CUDA "} + operation + ": " +
                                 cudaGetErrorString(status));
    }
}
Stream::Stream() {
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create stream");
}
Stream::~Stream() { cudaStreamDestroy(stream_); }
void Stream::synchronize() const { check(cudaStreamSynchronize(stream_), "synchronize"); }

void zero(Output dst, const Stream& stream) {
    check(cudaMemsetAsync(dense(dst), 0, dst.shape().bytes<float>(), stream.get()), "clear");
}
void copy(Output dst, Input src, const Stream& stream) {
    if (dst.shape() != src.shape())
        throw std::invalid_argument("CUDA copy shape mismatch");
    if (dense(dst) == dense(src))
        return;
    check(cudaMemcpyAsync(dense(dst), dense(src), dst.shape().bytes<float>(),
                          cudaMemcpyDeviceToDevice, stream.get()),
          "copy");
}
} // namespace lumen::cuda
