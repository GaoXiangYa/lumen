#include <lumen/cpu_model.hpp>

#include "sample_file.hpp"

#include <array>
#include <stdexcept>

namespace lumen::test {
namespace {
TEST(CpuModel, EmbedsInRequestOrderWithRepeatedIds) {
    const SampleFile sample{Sample::numeric};
    CpuModel model{sample.path()};
    EXPECT_EQ(model.hidden_size(), 4U);
    EXPECT_EQ(model.vocab_size(), 3U);
    EXPECT_EQ(model.embed(std::array<TokenId, 3>{2, 0, 2}),
              (std::vector{-1.F, 0.F, 2.F, 1.F, 1.F, -2.F, 0.5F, 0.F, -1.F, 0.F, 2.F, 1.F}));
    EXPECT_TRUE(model.embed({}).empty());
}

TEST(CpuModel, RejectsBadIdsAndOversizedInputs) {
    const SampleFile sample{Sample::numeric};
    CpuModel model{sample.path()};
    EXPECT_THROW((void)model.embed(std::array<TokenId, 2>{0, 3}), std::out_of_range);
    EXPECT_THROW((void)model.embed(std::vector<TokenId>(17)), std::length_error);
}

TEST(CpuModel, ChecksDirectoryAndEncodingBeforeReadingRows) {
    for (auto kind : {Sample::bad_weights, Sample::unsupported_encoding}) {
        const SampleFile sample{kind};
        EXPECT_THROW((void)CpuModel{sample.path()}, std::runtime_error);
    }
}
TEST(CpuModel, TiedProjectionUsesEmbeddingRowsWithoutSoftmax) {
    const SampleFile sample{Sample::numeric};
    CpuModel model{sample.path()};
    const auto row = model.embed(std::array<TokenId, 1>{0});
    EXPECT_EQ(model.project(row), (std::vector{5.25F, -2.F, 0.F}));
    EXPECT_THROW((void)model.project(std::array{1.F, 2.F}), std::invalid_argument);
}

TEST(CpuModel, F16EmbeddingAndTiedProjectionMatchBf16ForExactValues) {
    const SampleFile fp{Sample::f16};
    const SampleFile bf{Sample::numeric};
    CpuModel model{fp.path()}, reference{bf.path()};
    constexpr std::array<TokenId, 3> ids{2, 0, 1};
    EXPECT_EQ(model.embed(ids), reference.embed(ids));
    const auto row = model.embed(std::array<TokenId, 1>{0});
    EXPECT_EQ(model.project(row), reference.project(row));
}

TEST(CpuModel, IndependentProjectionUsesOutputMatrix) {
    const SampleFile sample{Sample::explicit_layers};
    CpuModel model{sample.path()};
    EXPECT_EQ(model.project(std::array{1.F, 2.F, 3.F, 4.F}), (std::vector{1.F, -4.F, 30.F}));
}
} // namespace
} // namespace lumen::test
