#include "sample_file.hpp"
#include <lumen/inspect.hpp>
#include <lumen/weight_reader.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <sstream>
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

TEST(WeightReader, PreservesRawHalfBitsAndChecksEncodingAndBounds) {
    const SampleFile sample{Sample::f16};
    WeightReader reader{sample.path()};
    std::array<std::uint16_t, 3> bits{};
    for (auto name : {"test.bf16", "test.f16"}) {
        reader.read_half(name, 16383, bits);
        EXPECT_EQ(bits, (std::array<std::uint16_t, 3>{16383, 16384, 16385}));
        EXPECT_THROW(reader.read_half(name, 65534, bits), std::out_of_range);
        EXPECT_THROW(reader.read_half(name, UINT64_MAX, bits), std::out_of_range);
    }
    EXPECT_THROW(reader.read_half("output_norm.weight", 0, bits), std::invalid_argument);
}

TEST(WeightReader, DecodesAllHalfPrecisionBitPatternsAcrossBlocks) {
    const SampleFile sample{Sample::f16};
    WeightReader reader{sample.path()};
    const auto fp = reader.load("test.f16");
    const auto bf = reader.load("test.bf16");
    ASSERT_EQ(fp.size(), 65536U);
    ASSERT_EQ(bf.size(), fp.size());
    for (std::uint32_t bits = 0; bits < fp.size(); ++bits) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(bf[bits]), bits << 16) << bits;
        const int exponent = static_cast<int>((bits >> 10) & 31U);
        const unsigned fraction = bits & 1023U;
        const bool negative = (bits & 0x8000U) != 0;
        const float value = fp[bits];
        ASSERT_EQ(std::signbit(value), negative) << bits; // Includes both zeros.
        if (exponent == 31) {
            ASSERT_TRUE(fraction ? std::isnan(value) : std::isinf(value)) << bits;
        } else {
            // The binary16 value formula is independent of the reader's bit expansion.
            const double expected = exponent == 0 ? std::ldexp(fraction, -24)
                                                  : std::ldexp(1024U + fraction, exponent - 25);
            ASSERT_EQ(std::abs(value), expected) << bits;
        }
    }

    std::array<float, 3> slice{};
    reader.read("test.f16", 16383, slice);
    EXPECT_EQ(slice, (std::array{1.9990234375F, 2.F, 2.001953125F}));
    EXPECT_THROW(reader.read("test.f16", 65534, slice), std::out_of_range);
}

TEST(WeightReader, InspectionAgreesWithSupportedCpuEncodings) {
    const SampleFile mixed{Sample::f16}, unsupported{Sample::unsupported_encoding};
    std::ostringstream report;
    inspect(mixed.path(), {}, report);
    EXPECT_NE(report.str().find("  f16: 2\n"), std::string::npos);
    EXPECT_NE(report.str().find("  bf16: 1\n"), std::string::npos);
    EXPECT_EQ(report.str().find("inspection only"), std::string::npos);
    std::ostringstream other;
    inspect(unsupported.path(), {}, other);
    EXPECT_NE(other.str().find("i16: 1 (inspection only"), std::string::npos);
}

TEST(WeightReader, RejectsMissingAndUnsupportedTensors) {
    const SampleFile sample{Sample::unsupported_encoding};
    WeightReader reader{sample.path()};
    EXPECT_THROW((void)reader.load("absent"), std::runtime_error);
    EXPECT_THROW((void)reader.load("token_embd.weight"), std::runtime_error);
}
} // namespace
} // namespace lumen::test
