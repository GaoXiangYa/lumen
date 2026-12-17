#include "cpu.hpp"
#include "qwen35.hpp"
#include "sample_file.hpp"

#include <array>
#include <limits>
#include <stdexcept>

namespace lumen::test {
namespace {
using namespace eval;

TEST(Evaluation, PinsIndependentQwenBaselinesToExactWeights) {
    const auto bf =
        qwen35_reference("0725dd436546a8e3cefd6b1841e13262c5ee32c98ec30747e98e508fca6a5565");
    const auto fp =
        qwen35_reference("5eed180da446ad3abab6defd4b9775c7fb33cf87530fa742a82e6c8b789421e0");
    const auto bf16_native =
        qwen35_reference("b49f9aa3a61b46bed2d275f8f1d8378bdb9cddc0b7f83143368ef42744bec724");
    ASSERT_EQ(bf16_native.frames.size(), 5U);
    const auto f16_native =
        qwen35_reference("baff141b008cc17319489fefa83c8f6b8a8c306fa2a4f91dd7ece1713b337123");
    ASSERT_EQ(f16_native.frames.size(), 5U);
    ASSERT_EQ(bf.frames.size(), 5U);
    ASSERT_EQ(fp.frames.size(), bf.frames.size());
    EXPECT_EQ(bf.plan.prompt, fp.plan.prompt);
    for (std::size_t i = 0; i < bf.frames.size(); ++i) {
        EXPECT_EQ(bf.frames[i].ids, fp.frames[i].ids);
        EXPECT_EQ(bf16_native.frames[i].ids, bf.frames[i].ids);
        EXPECT_EQ(f16_native.frames[i].ids, fp.frames[i].ids);
        EXPECT_NE(bf16_native.frames[i].scores, bf.frames[i].scores);
        EXPECT_NE(f16_native.frames[i].scores, fp.frames[i].scores);
        EXPECT_EQ(bf.frames[i].scores.size(), 7U);
        EXPECT_NE(bf.frames[i].scores, fp.frames[i].scores);
    }
    EXPECT_THROW((void)qwen35_reference(std::string(64, '0')), std::invalid_argument);
}

TEST(Evaluation, ComparesWithCombinedToleranceAndReportsNearZero) {
    const std::array expected{0.F, 10.F, -4.F};
    const std::array actual{1e-6F, 10.5F, -5.F};
    const auto result = compare(expected, actual, {1e-5, 0.05});
    EXPECT_EQ(result.first_bad, 2U);
    EXPECT_DOUBLE_EQ(result.max_absolute, 1.);
    EXPECT_NEAR(result.max_relative, 100., 1e-4);
    EXPECT_THROW((void)compare(expected, {}, {}), std::invalid_argument);
    EXPECT_THROW((void)compare(expected, actual, {-1, 0}), std::invalid_argument);
    EXPECT_THROW(
        (void)compare(expected, std::array{0.F, 0.F, std::numeric_limits<float>::infinity()}, {}),
        std::invalid_argument);
}

TEST(Evaluation, ChecksAllLogitsAndStopReasonsIncludingEos) {
    const SampleFile file{Sample::generation};
    CpuModel model{file.path()};
    for (const auto& [plan, reason] : {std::pair{Plan{{64}, 16, 4, 3}, StopReason::eos},
                                       std::pair{Plan{{64}, 16, 2, 3}, StopReason::max_new_tokens},
                                       std::pair{Plan{{64}, 2, 4, 3}, StopReason::context}}) {
        const auto ref = record(model, plan, cpu_layers);
        EXPECT_EQ(ref.stop, reason);
        const auto result = evaluate(std::make_unique<CpuModel>(file.path()), ref, {}, cpu_layers);
        EXPECT_TRUE(result.generation_match);
        EXPECT_FALSE(result.first_difference);
        EXPECT_EQ(result.generated.stop_reason, reason);
        EXPECT_EQ(result.max_absolute, 0.);
        EXPECT_EQ(result.steps.front().errors.count, model.vocab_size());
        EXPECT_EQ(result.steps.front().actual_top, (std::vector<TokenId>{65, 0, 1}));
    }
}

TEST(Evaluation, KeepsReferenceHistoryAfterDivergenceAndLocatesLayer) {
    const SampleFile file{Sample::deep_decoder};
    CpuModel model{file.path()};
    auto ref = record(model, {{0, 1}, 16, 3, 2}, cpu_layers);
    ref.frames[1].hidden[3][0] += 1.F;
    ref.frames[1].hidden[5][0] += 1.F;
    ref.frames[2].scores[0] += 0.5F;
    const auto report = evaluate(std::make_unique<CpuModel>(file.path()), ref, {}, cpu_layers);
    EXPECT_EQ(report.first_difference, 3U);
    EXPECT_EQ(report.steps[1].first_bad_layer, 3U);
    EXPECT_EQ(report.steps[2].first_bad_id, 0U);
    EXPECT_NEAR(report.max_absolute, 0.5, 1e-5);
}

TEST(Evaluation, FollowsForcedIdsEvenWhenGreedyAndTopKDisagree) {
    const SampleFile file{Sample::numeric};
    CpuModel model{file.path()};
    auto ref = record(model, {{0}, 8, 2, 1});
    ref.frames[0].scores[2] = 100.F;
    // Reference now predicts ID 2. Replace the next frame by its true continuation.
    ref.frames[1] = record(model, {{0, 2}, 8, 1, 1}).frames.front();
    const auto report = evaluate(std::make_unique<CpuModel>(file.path()), ref, {200, 0});
    EXPECT_EQ(report.first_difference, 1U);
    EXPECT_FALSE(report.steps.front().top_k_match);
    EXPECT_EQ(report.steps.front().expected_scores, (std::vector<float>{100.F}));
    EXPECT_NE(report.steps.front().actual_scores, report.steps.front().expected_scores);
    EXPECT_FALSE(report.generation_match);
    EXPECT_EQ(report.steps[1].errors.max_absolute, 0.);
}

TEST(Evaluation, SeparatesTopKMembershipFromGreedyRankWithinTolerance) {
    const SampleFile file{Sample::numeric};
    CpuModel model{file.path()};
    auto ref = record(model, {{0}, 8, 1, 2});
    const auto check = [&] {
        return evaluate(std::make_unique<CpuModel>(file.path()), ref, {20., 0.});
    };
    // The fixture ranks IDs 1, 2, 0. Change only the runner-up first.
    auto& scores = ref.frames.front().scores;
    std::swap(scores[2], scores[0]);
    const auto membership = check();
    EXPECT_FALSE(membership.steps.front().first_bad_id);
    EXPECT_FALSE(membership.steps.front().top_k_match);
    EXPECT_TRUE(membership.generation_match);
    EXPECT_EQ(membership.first_difference, 1U);

    // Restore the set and reverse its leaders, as observed on BF16.
    std::swap(scores[2], scores[0]);
    std::swap(scores[1], scores[2]);
    const auto leader = check();
    EXPECT_FALSE(leader.steps.front().first_bad_id);
    EXPECT_TRUE(leader.steps.front().top_k_match);
    EXPECT_FALSE(leader.generation_match);
    EXPECT_EQ(leader.first_difference, 1U);
}

TEST(Evaluation, SupportsSampledScoresAndRejectsCorruptReferences) {
    const SampleFile file{Sample::numeric};
    CpuModel model{file.path()};
    auto ref = record(model, {{0}, 8, 1, 1});
    auto& frame = ref.frames.front();
    frame.scores = {frame.scores[1], frame.scores[0]};
    frame.ids = {1, 0};
    const auto check = [&] { return evaluate(std::make_unique<CpuModel>(file.path()), ref, {}); };
    EXPECT_FALSE(check().first_difference);
    frame.scores[1] -= 1;
    EXPECT_EQ(check().steps.front().first_bad_id, 0U);
    frame.ids[1] = 1;
    EXPECT_THROW((void)check(), std::invalid_argument);
    frame.ids[1] = 3;
    EXPECT_THROW((void)check(), std::invalid_argument);
    frame.ids[1] = 0;
    ref.stop = StopReason::eos;
    EXPECT_THROW((void)check(), std::invalid_argument);
    ref.plan.max_new_tokens = 2;
    EXPECT_THROW((void)check(), std::invalid_argument);
}
} // namespace
} // namespace lumen::test
