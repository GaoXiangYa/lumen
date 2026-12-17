#include <lumen/cpu_model.hpp>

#include "sample_file.hpp"

#include <algorithm>
#include <stdexcept>

namespace lumen::test {
namespace {

void expect_same_layer(LayerTrace a, LayerTrace b) {
    EXPECT_TRUE(std::ranges::equal(a.hidden, b.hidden));
    EXPECT_TRUE(std::ranges::equal(a.convolution, b.convolution));
    EXPECT_TRUE(std::ranges::equal(a.recurrent, b.recurrent));
    EXPECT_TRUE(std::ranges::equal(a.keys, b.keys));
    EXPECT_TRUE(std::ranges::equal(a.values, b.values));
}

TEST(CpuSequence, ReusesWeightsButSeparatesRequestState) {
    const SampleFile sample{Sample::decoder};
    CpuModel model{sample.path()};
    auto a = model.start_sequence();
    auto b = model.start_sequence();
    ASSERT_EQ(a.layer_count(), 4U);
    EXPECT_EQ(a.position(), 0U);
    a.step(0);
    EXPECT_TRUE(b.layer(0).hidden.empty());
    b.step(2);
    a.step(2);
    EXPECT_EQ(a.position(), 2U);
    EXPECT_EQ(b.position(), 1U);
    EXPECT_FALSE(std::ranges::equal(a.layer(3).hidden, b.layer(3).hidden));
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(a.layer(i).convolution.size(), 16U);
        EXPECT_EQ(a.layer(i).recurrent.size(), 8U);
        EXPECT_TRUE(a.layer(i).keys.empty());
    }
    EXPECT_EQ(a.layer(3).keys.size(), 4U);
    EXPECT_EQ(a.layer(3).values.size(), 4U);
    EXPECT_EQ(b.layer(3).keys.size(), 2U);
    EXPECT_TRUE(a.layer(3).recurrent.empty());

    a.reset();
    EXPECT_EQ(a.position(), 0U);
    EXPECT_TRUE(a.layer(0).convolution.empty());
    EXPECT_TRUE(a.layer(0).recurrent.empty());
    EXPECT_TRUE(a.layer(3).values.empty());
    a.step(2);
    for (std::size_t i = 0; i < a.layer_count(); ++i) {
        expect_same_layer(a.layer(i), b.layer(i));
    }
}

TEST(CpuSequence, ReplaysMultipleTokensAfterReset) {
    const SampleFile sample{Sample::decoder};
    CpuModel model{sample.path()};
    auto a = model.start_sequence();
    auto b = model.start_sequence();
    for (auto* sequence : {&a, &b, &a}) {
        sequence->reset();
        for (TokenId id : {0U, 1U, 2U, 0U}) {
            sequence->step(id);
        }
    }
    for (std::size_t i = 0; i < a.layer_count(); ++i) {
        expect_same_layer(a.layer(i), b.layer(i));
    }
}

TEST(CpuSequence, RejectsBadInputsWithoutAdvancing) {
    const SampleFile sample{Sample::decoder};
    auto sequence = CpuModel{sample.path()}.start_sequence();
    sequence.step(1);
    EXPECT_THROW(sequence.step(3), std::out_of_range);
    EXPECT_EQ(sequence.position(), 1U);
    EXPECT_THROW((void)sequence.layer(4), std::out_of_range);
    for (int i = 1; i < 16; ++i) {
        sequence.step(1);
    }
    EXPECT_THROW(sequence.step(1), std::length_error);
    EXPECT_EQ(sequence.position(), 16U);
    EXPECT_EQ(sequence.layer(3).keys.size(), 32U);
}
} // namespace
} // namespace lumen::test
