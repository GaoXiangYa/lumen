#include <lumen/trace.hpp>

#include <algorithm>
#include <cmath>

namespace lumen {
auto tensor_stats(std::span<const float> values) -> TensorStats {
    TensorStats s;
    double m2 = 0, squares = 0;
    for (const double x : values) {
        if (!std::isfinite(x)) {
            if (std::isnan(x))
                ++s.nan;
            else if (x > 0)
                ++s.pos_inf;
            else
                ++s.neg_inf;
            continue;
        }
        s.min = s.finite ? std::min(s.min, x) : x;
        s.max = s.finite ? std::max(s.max, x) : x;
        const double delta = x - s.mean;
        s.mean += delta / static_cast<double>(++s.finite);
        m2 += delta * (x - s.mean);
        squares += x * x;
    }
    if (s.finite) {
        s.stddev = std::sqrt(m2 / static_cast<double>(s.finite));
        s.l2 = std::sqrt(squares);
    }
    return s;
}
} // namespace lumen
