#include "models/qwen35/decoder.hpp"
#include "sample_file.hpp"
#include <limits>

namespace lumen::qwen35 {
namespace {
using test::Sample;
using test::SampleFile;

TEST(DecoderGraph, KeepsBothResidualsAndSharesTheFfnInput) {
    const SampleFile file{Sample::decoder};
    const auto c = read_config(WeightReader{file.path()}.document());
    for (const auto kind : {LayerKind::delta_net, LayerKind::full_attention}) {
        const auto graph = build_block(c, kind);
        const auto nodes = graph.nodes();
        const auto source = [&](const auto& node, std::size_t i) -> const auto& {
            return nodes[node.inputs.at(i) - 1];
        };
        const auto& out = nodes.back();
        ASSERT_EQ(out.op, Op::ffn_residual);
        const auto& residual = source(out, 1);
        ASSERT_EQ(residual.op, Op::attention_residual);
        EXPECT_EQ(residual.inputs.at(1), 0U);
        const auto& mix = source(source(residual, 0), 0);
        EXPECT_EQ(mix.op, kind == LayerKind::delta_net ? Op::delta_net : Op::full_attention);
        const auto& activation = source(source(out, 0), 0);
        ASSERT_EQ(activation.op, Op::swiglu);
        EXPECT_EQ(source(activation, 0).inputs, source(activation, 1).inputs);
        EXPECT_EQ(activation.width, c.intermediate);
        EXPECT_EQ(out.width, graph.width(0));
    }
}

TEST(DecoderLayer, SplitAndFusedProjectionsGiveTheSameFourLayers) {
    const SampleFile a{Sample::decoder}, b{Sample::fused_decoder};
    WeightReader split{a.path()}, fused{b.path()};
    const auto c = read_config(split.document());
    validate_weights(split.document(), c);
    validate_weights(fused.document(), c);
    ASSERT_EQ(c.layers.size(), 4U);
    DecoderWorkspace work;
    cpu::Vector x{1, -2, 0.5F, 0};
    for (std::size_t i = 0; i < c.layers.size(); ++i) {
        SCOPED_TRACE(i);
        LayerState one, two;
        const DecoderLayer separate{split, i, c.layers[i], build_block(c, c.layers[i]), c},
            combined{fused, i, c.layers[i], build_block(c, c.layers[i]), c};
        separate.forward(c, x, one, work);
        // Recycled outputs may contain anything. Accumulators must clear their own spans.
        std::ranges::fill(work.arena, std::numeric_limits<float>::quiet_NaN());
        combined.forward(c, x, two, work);
        EXPECT_NE(one.hidden, x);
        EXPECT_EQ(one.hidden, two.hidden);
        EXPECT_EQ(one.delta.memory, two.delta.memory);
        EXPECT_EQ(one.kv.keys, two.kv.keys);
        x = one.hidden;
    }
}

TEST(DecoderLayer, RejectsWrongInputWidthBeforeWritingIntoTheArena) {
    const SampleFile file{Sample::decoder};
    WeightReader reader{file.path()};
    const auto c = read_config(reader.document());
    const DecoderLayer layer{reader, 0, c.layers[0], build_block(c, c.layers[0]), c};
    DecoderWorkspace work;
    LayerState state;
    EXPECT_THROW(layer.forward(c, cpu::Vector(c.hidden + 1), state, work), std::invalid_argument);
    EXPECT_THROW(layer.forward(c, cpu::Vector(c.hidden - 1), state, work), std::invalid_argument);
    EXPECT_TRUE(work.arena.empty());
    EXPECT_TRUE(state.hidden.empty());
}

TEST(DecoderLayer, ZeroSublayersLeaveTheResidualStreamUnchanged) {
    const SampleFile file{Sample::numeric};
    WeightReader reader{file.path()};
    const auto c = read_config(reader.document());
    DecoderWorkspace work;
    const cpu::Vector x{1, 2, -1, 0};
    for (std::size_t i = 0; i < c.layers.size(); ++i) {
        LayerState state;
        DecoderLayer{reader, i, c.layers[i], build_block(c, c.layers[i]), c}.forward(c, x, state,
                                                                                     work);
        EXPECT_EQ(state.hidden, x);
    }
}
} // namespace
} // namespace lumen::qwen35
