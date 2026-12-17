#pragma once

#include <lumen/sampler.hpp>

#include <optional>
#include <random>

namespace lumen {

// One instance per generate() call. The backend never owns random state.
class RequestSampler {
  public:
    explicit RequestSampler(const SamplingOptions& options);
    [[nodiscard]] auto sample(std::span<const float> logits) -> TokenId;

  private:
    SamplingOptions options_;
    std::optional<std::mt19937_64> random_;
};

} // namespace lumen
