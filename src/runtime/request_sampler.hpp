#pragma once

#include <lumen/sampler.hpp>

#include <optional>
#include <random>

namespace lumen {

// One instance per generate() call. The backend never owns random state.
class RequestSampler {
  public:
    RequestSampler(const SamplingOptions& options, std::span<const TokenId> prompt);
    [[nodiscard]] auto sample(std::span<const float> logits) -> TokenId;

  private:
    [[nodiscard]] auto draw(std::span<const Candidate> candidates) -> TokenId;
    void remember(TokenId id);

    SamplingOptions options_;
    std::optional<std::mt19937_64> random_;
    std::vector<TokenId> history_;
    std::size_t oldest_ = 0;
};

} // namespace lumen
