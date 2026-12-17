#include "cpu.hpp"
#include "sample_file.hpp"

#include <array>
#include <limits>
#include <stdexcept>

namespace lumen::test {
namespace {
using namespace eval;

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
    EXPECT_FALSE(report.generation_match);
    EXPECT_EQ(report.steps[1].errors.max_absolute, 0.);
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
