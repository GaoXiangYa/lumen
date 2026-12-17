#pragma once

#include "arguments.hpp"
#include <lumen/cpu_model.hpp>
#ifdef LUMEN_CUDA
#include <lumen/cuda_backend.hpp>
#endif

namespace lumen::cli {
inline constexpr auto device_usage =
#ifdef LUMEN_CUDA
    "  --device cpu|cuda       Inference backend (default: cpu)\n"
#else
    "  --device cpu            Inference backend (CUDA disabled)\n"
#endif
    "  --flash-attn on|off     Tiled full attention (default: off)\n";

class DeviceArgs {
  public:
    auto parse(std::string_view flag, std::string_view value) -> bool {
        if (flag == "--flash-attn") {
            if (attention_)
                throw UsageError("duplicate --flash-attn");
            if (value != "on" && value != "off")
                throw UsageError("--flash-attn expects on or off");
            attention_ = value == "on" ? AttentionMode::flash : AttentionMode::standard;
            return true;
        }
        if (flag != "--device")
            return false;
        if (specified_)
            throw UsageError("duplicate --device");
        specified_ = true;
        if (value == "cpu")
            return true;
#ifdef LUMEN_CUDA
        if (value != "cuda")
            throw UsageError("--device expects cpu or cuda");
        cuda_ = true;
#else
        throw UsageError("only --device cpu is supported in this build (enable LUMEN_CUDA)");
#endif
        return true;
    }
    [[nodiscard]] auto attention() const noexcept -> AttentionMode {
        return attention_.value_or(AttentionMode::standard);
    }
    [[nodiscard]] auto is_cuda() const noexcept -> bool { return cuda_; }
    [[nodiscard]] auto open(const std::filesystem::path& model,
                            int threads = 1) const -> std::unique_ptr<Backend> {
#ifdef LUMEN_CUDA
        if (cuda_) {
            if (threads != 1)
                throw UsageError("--threads is for CPU evaluation");
            return make_cuda_backend(model, 32, {}, attention());
        }
#endif
        return std::make_unique<CpuModel>(model, threads, CacheOptions{}, attention());
    }

  private:
    std::optional<AttentionMode> attention_;
    bool specified_ = false, cuda_ = false;
};
} // namespace lumen::cli
