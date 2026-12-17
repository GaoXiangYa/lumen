#include <lumen/sampler.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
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

TEST(SamplingDistribution, AppliesTopKBeforeNucleusAndRenormalizes) {
    const std::array logits{std::log(4.F), std::log(2.F), 0.F, 0.F};
    SamplingOptions options{1, 3, 1};
    auto result = sampling_distribution(logits, options);
    ASSERT_EQ(result.size(), 3U);
    for (std::size_t i = 0; i < result.size(); ++i) {
        EXPECT_EQ(result[i].id, i);
        EXPECT_NEAR(result[i].probability, (std::array{4., 2., 1.}[i] / 7.), 1e-7);
    }
    options.top_p = 0.8;
    result = sampling_distribution(logits, options);
    ASSERT_EQ(result.size(), 2U);
    EXPECT_EQ(result[0].id, 0U);
    EXPECT_EQ(result[1].id, 1U);
    EXPECT_NEAR(result[0].probability, 2. / 3., 1e-7);
    EXPECT_NEAR(result[1].probability, 1. / 3., 1e-7);
}

TEST(SamplingDistribution, TemperatureScalesScoresAndZeroIsGreedy) {
    const std::array logits{0.F, std::log(4.F)};
    const auto hot = sampling_distribution(logits, {2, 0, 1});
    ASSERT_EQ(hot.size(), 2U);
    EXPECT_EQ(hot[0].id, 1U);
    EXPECT_NEAR(hot[0].probability, 2. / 3., 1e-7);
    const auto cold = sampling_distribution(logits, {});
    ASSERT_EQ(cold.size(), 1U);
    EXPECT_EQ(cold[0].id, greedy_sample(logits));
    EXPECT_EQ(cold[0].probability, 1.);
}

TEST(SamplingDistribution, IncludesCrossingTokenAndKeepsSmallestIdsOnTies) {
    const std::array logits{0.F, 0.F, 0.F, 0.F};
    const auto half = sampling_distribution(logits, {1, 99, 0.5});
    ASSERT_EQ(half.size(), 2U);
    EXPECT_EQ(half[0].id, 0U);
    EXPECT_EQ(half[1].id, 1U);
    EXPECT_EQ(half[1].probability, 0.5);
    EXPECT_EQ(sampling_distribution(logits, {1, 0, 0.51}).size(), 3U);
    EXPECT_EQ(sampling_distribution(logits, {1, 0, 0.01}).size(), 1U);
}

TEST(SamplingDistribution, ExtremeScoresRemainFinite) {
    constexpr auto max = std::numeric_limits<float>::max();
    const auto result = sampling_distribution(std::array{-max, max, max}, {1e-300, 0, 1});
    ASSERT_EQ(result.size(), 3U);
    EXPECT_EQ(result[0].id, 1U);
    EXPECT_EQ(result[0].probability, 0.5);
    EXPECT_EQ(result[1].probability, 0.5);
    EXPECT_EQ(result[2].probability, 0.);
}

TEST(SamplingDistribution, RejectsInvalidOptionsAndScoresBeforeFiltering) {
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    for (double temperature : {-1., inf, nan}) {
        EXPECT_THROW((SamplingOptions{temperature, 0, 1}.validate()), std::invalid_argument);
    }
    for (double p : {0., -1., 1.01, inf, nan}) {
        EXPECT_THROW((SamplingOptions{0, 0, p}.validate()), std::invalid_argument);
    }
    const SamplingOptions options{1, 1, 1};
    EXPECT_THROW((void)sampling_distribution({}, options), std::invalid_argument);
    const std::array logits{1.F, -std::numeric_limits<float>::infinity()};
    EXPECT_THROW((void)sampling_distribution(logits, options), std::runtime_error);
}
TEST(SamplingDistribution, AppliesRelativeMinPBeforeNucleusFiltering) {
    const std::array logits{std::log(4.F), std::log(2.F), 0.F};
    SamplingOptions options{.temperature = 1, .min_p = 0.4};
    const auto kept = sampling_distribution(logits, options);
    ASSERT_EQ(kept.size(), 2U);
    EXPECT_NEAR(kept[0].probability, 2. / 3., 1e-7);
    EXPECT_NEAR(kept[1].probability, 1. / 3., 1e-7);
    options.top_p = 0.6;
    const auto nucleus = sampling_distribution(logits, options);
    ASSERT_EQ(nucleus.size(), 1U);
    EXPECT_EQ(nucleus[0].id, 0U);
    EXPECT_EQ(nucleus[0].probability, 1.);
    options.min_p = 1;
    options.top_p = 1;
    const auto tied = sampling_distribution(std::array{1.F, 2.F, 2.F}, options);
    ASSERT_EQ(tied.size(), 2U);
    EXPECT_EQ(tied[0].id, 1U);
    EXPECT_EQ(tied[1].id, 2U);
}

TEST(SamplingDistribution, PenalizesEachDistinctIdOnceBeforeRanking) {
    const std::array<TokenId, 3> history{0, 0, 1};
    const std::array logits{4.F, -1.F, 1.5F, -1.5F};
    SamplingOptions options{.temperature = 1, .top_k = 3, .repeat_penalty = 2};
    // Adjusted scores are [2, -2, 1.5, -1.5]. ID 1 drops out of top-k.
    const auto kept = sampling_distribution(logits, options, history);
    ASSERT_EQ(kept.size(), 3U);
    EXPECT_EQ(kept[0].id, 0U);
    EXPECT_EQ(kept[1].id, 2U);
    EXPECT_EQ(kept[2].id, 3U);
    EXPECT_NEAR(kept[1].probability / kept[0].probability, std::exp(-0.5), 1e-12);
    EXPECT_EQ(logits[0], 4.F);
}

TEST(SamplingDistribution, GreedyPenaltyUsesOnlyTheRequestedSuffix) {
    const std::array<TokenId, 2> history{0, 2};
    const std::array logits{4.F, 3.F, 1.F};
    SamplingOptions options{.repeat_penalty = 2, .repeat_last_n = 1};
    EXPECT_EQ(sampling_distribution(logits, options, history).front().id, 0U);
    options.repeat_last_n = 0;
    EXPECT_EQ(sampling_distribution(logits, options, history).front().id, 1U);
    EXPECT_THROW((void)sampling_distribution(logits, options, std::array<TokenId, 1>{3}),
                 std::out_of_range);
}

TEST(SamplingDistribution, RejectsInvalidRelativeThresholdsAndPenalties) {
    for (double p : {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_THROW((SamplingOptions{.min_p = p}.validate()), std::invalid_argument);
    }
    for (float penalty : {0.F, -1.F, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
        EXPECT_THROW((SamplingOptions{.repeat_penalty = penalty}.validate()),
                     std::invalid_argument);
    }
}

} // namespace
} // namespace lumen::test
