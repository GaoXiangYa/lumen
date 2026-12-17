#include <lumen/sampler.hpp>

#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <stdexcept>

namespace lumen::test {
namespace {
TEST(GreedySample, ChoosesLowestIdAmongEqualMaxima) {
    EXPECT_EQ(greedy_sample(std::array{-5.F, -1.F, -1.F, -3.F}), 1U);
    EXPECT_EQ(greedy_sample(std::array{0.F, 0.F, 0.F}), 0U);
}

TEST(GreedySample, AcceptsSingleTokenAndFiniteExtremes) {
    constexpr auto lowest = std::numeric_limits<float>::lowest();
    EXPECT_EQ(greedy_sample(std::array{lowest}), 0U);
    EXPECT_EQ(greedy_sample(std::array{lowest, std::numeric_limits<float>::max()}), 1U);
}

TEST(GreedySample, RejectsEmptyOrNonFiniteScores) {
    EXPECT_THROW((void)greedy_sample({}), std::invalid_argument);
    constexpr auto inf = std::numeric_limits<float>::infinity();
    for (float x : {std::numeric_limits<float>::quiet_NaN(), inf, -inf}) {
        EXPECT_THROW((void)greedy_sample(std::array{x, 1.F}), std::runtime_error);
        EXPECT_THROW((void)greedy_sample(std::array{1.F, x}), std::runtime_error);
    }
}
} // namespace
} // namespace lumen::test
