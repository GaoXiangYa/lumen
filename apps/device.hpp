#pragma once

#include "arguments.hpp"
#include <lumen/cpu_model.hpp>
#ifdef LUMEN_CUDA
#include <lumen/cuda_backend.hpp>
#endif

namespace lumen::cli {
#ifdef LUMEN_CUDA
inline constexpr auto device_usage = "  --device cpu|cuda       Inference backend (default: cpu)\n";
#else
inline constexpr auto device_usage =
    "  --device cpu            Inference backend (CUDA disabled)\n";
#endif

class DeviceArgs {
  public:
    void set(std::string_view value) {
        if (specified_)
            throw UsageError("duplicate --device");
        specified_ = true;
        if (value == "cpu")
            return;
#ifdef LUMEN_CUDA
        if (value != "cuda")
            throw UsageError("--device expects cpu or cuda");
        cuda_ = true;
#else
        throw UsageError("only --device cpu is supported in this build (enable LUMEN_CUDA)");
#endif
    }
    [[nodiscard]] auto is_cuda() const noexcept -> bool { return cuda_; }
    [[nodiscard]] auto open(const std::filesystem::path& model,
                            int threads = 1) const -> std::unique_ptr<Backend> {
#ifdef LUMEN_CUDA
        if (cuda_) {
            if (threads != 1)
                throw UsageError("--threads is for CPU evaluation");
            return make_cuda_backend(model);
        }
#endif
        return std::make_unique<CpuModel>(model, threads);
    }

  private:
    bool specified_ = false, cuda_ = false;
};
} // namespace lumen::cli
