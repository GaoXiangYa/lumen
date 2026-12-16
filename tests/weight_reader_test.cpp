#include "io/weight_reader.hpp"
#include "sample_file.hpp"

#include <array>
#include <stdexcept>

namespace lumen::test {
namespace {
TEST(WeightReader, ExpandsBf16AndReadsF32FromOneFile) {
    const SampleFile sample{Sample::numeric};
    WeightReader reader{sample.path()};
    EXPECT_EQ(reader.load("output_norm.weight"), (std::vector{0.125F, -3.5F, 2.F, 1.F}));
    EXPECT_EQ(reader.load("token_embd.weight"),
              (std::vector{1.F, -2.F, 0.5F, 0.F, 0.F, 1.F, 0.F, 2.F, -1.F, 0.F, 2.F, 1.F}));
}

TEST(WeightReader, OffsetsCountElementsForBothEncodings) {
    const SampleFile sample{Sample::numeric};
    WeightReader reader{sample.path()};
    std::array<float, 2> values{};
    reader.read("token_embd.weight", 10, values);
    EXPECT_EQ(values, (std::array{2.F, 1.F}));
    reader.read("output_norm.weight", 1, values);
    EXPECT_EQ(values, (std::array{-3.5F, 2.F}));
    EXPECT_NO_THROW(reader.read("output_norm.weight", 4, {}));
    EXPECT_THROW(reader.read("output_norm.weight", 3, values), std::out_of_range);
    EXPECT_THROW(reader.read("token_embd.weight", UINT64_MAX, values), std::out_of_range);
}

TEST(WeightReader, RejectsMissingAndUnsupportedTensors) {
    const SampleFile sample{Sample::unsupported_encoding};
    WeightReader reader{sample.path()};
    EXPECT_THROW((void)reader.load("absent"), std::runtime_error);
    EXPECT_THROW((void)reader.load("token_embd.weight"), std::runtime_error);
}
} // namespace
} // namespace lumen::test
