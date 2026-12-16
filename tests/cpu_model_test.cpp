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
} // namespace
} // namespace lumen::test
