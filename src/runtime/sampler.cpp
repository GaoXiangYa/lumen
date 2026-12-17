#include <lumen/sampler.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace lumen {

auto greedy_sample(std::span<const float> logits) -> TokenId {
    if (logits.empty()) {
        throw std::invalid_argument("cannot sample empty logits");
    }
    if (logits.size() - 1 > std::numeric_limits<TokenId>::max()) {
        throw std::length_error("vocabulary exceeds token ID range");
    }
    std::size_t best = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("non-finite logit at token ID " + std::to_string(i));
        }
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return static_cast<TokenId>(best);
}

} // namespace lumen
