#pragma once

#include "ops.hpp"
#include <lumen/weight_reader.hpp>

#include <memory>

namespace lumen::cpu {

// The model owns the reader and validated GGUF directory for this object's lifetime.
class OutputProjection {
  public:
    OutputProjection(WeightReader& reader, const ggufpp::tensor_info& tensor, int threads);
    [[nodiscard]] auto project(Input hidden) const -> Vector;

  private:
    using Kernel = void (*)(const std::uint16_t*, Input, float*);
    WeightReader& reader_;
    const ggufpp::tensor_info& tensor_;
    int threads_;
    Kernel kernel_ = nullptr;
    std::unique_ptr<std::uint16_t[]> packed_;
};

} // namespace lumen::cpu
