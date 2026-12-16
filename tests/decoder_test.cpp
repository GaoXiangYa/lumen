#include "models/qwen35/decoder.hpp"
#include "sample_file.hpp"

namespace lumen::qwen35 {
namespace {
using test::Sample;
using test::SampleFile;

TEST(DecoderLayer, SplitAndFusedProjectionsGiveTheSameFourLayers) {
    const SampleFile a{Sample::decoder}, b{Sample::fused_decoder};
    WeightReader split{a.path()}, fused{b.path()};
    const auto c = read_config(split.document());
    validate_weights(split.document(), c);
    validate_weights(fused.document(), c);
    ASSERT_EQ(c.layers.size(), 4U);
    cpu::Vector x{1, -2, 0.5F, 0};
    for (std::size_t i = 0; i < c.layers.size(); ++i) {
        SCOPED_TRACE(i);
        LayerState one, two;
        const DecoderLayer separate{split, i, c.layers[i]}, combined{fused, i, c.layers[i]};
        separate.forward(c, x, one);
        combined.forward(c, x, two);
        EXPECT_NE(one.hidden, x);
        EXPECT_EQ(one.hidden, two.hidden);
        EXPECT_EQ(one.delta.memory, two.delta.memory);
        EXPECT_EQ(one.kv.keys, two.kv.keys);
        x = one.hidden;
    }
}

TEST(DecoderLayer, ZeroSublayersLeaveTheResidualStreamUnchanged) {
    const SampleFile file{Sample::numeric};
    WeightReader reader{file.path()};
    const auto c = read_config(reader.document());
    const cpu::Vector x{1, 2, -1, 0};
    for (std::size_t i = 0; i < c.layers.size(); ++i) {
        LayerState state;
        DecoderLayer{reader, i, c.layers[i]}.forward(c, x, state);
        EXPECT_EQ(state.hidden, x);
    }
}
} // namespace
} // namespace lumen::qwen35
