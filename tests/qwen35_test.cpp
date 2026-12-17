#include "gguf_sample.hpp"
#include "models/qwen35/model.hpp"

#include <gtest/gtest.h>

#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace lumen::qwen35 {
namespace {
using test::Sample;

// ggufpp owns the parsed metadata, so the fixture bytes can be discarded immediately.
auto document(Sample sample = Sample::normal) -> ggufpp::Document {
    const auto bytes = test::make_gguf(sample);
    return ggufpp::parse(std::as_bytes(std::span{bytes}));
}

TEST(ModelConfig, DerivesLayerKindsFromInterval) {
    const auto config = read_config(document());
    EXPECT_EQ(config.layers, (std::vector{LayerKind::delta_net, LayerKind::full_attention}));
    EXPECT_EQ(config.hidden, 4U);
    EXPECT_EQ(config.rope_base, 10000.F);
    EXPECT_EQ(config.rms_epsilon, 1e-6F);
    EXPECT_EQ(config.intermediate, 8U);
    EXPECT_EQ(config.vocab, 3U);
    EXPECT_EQ(config.max_context, 16U);
}

TEST(ModelConfig, ExplicitLayersOverrideInterval) {
    const auto config = read_config(document(Sample::explicit_layers));
    EXPECT_EQ(config.layers, (std::vector{LayerKind::full_attention, LayerKind::delta_net}));
}

TEST(ModelConfig, UsesSeparateKeyAndValueHeadCounts) {
    const auto config = read_config(document());
    EXPECT_EQ(config.key_heads, 1U);
    EXPECT_EQ(config.value_heads, 2U);
    EXPECT_EQ(config.value_width(), 4U);
    EXPECT_EQ(config.conv_channels(), 8U);
}

TEST(ModelConfig, RejectsMoE) {
    EXPECT_THROW((void)read_config(document(Sample::wrong_arch)), std::runtime_error);
}

TEST(ModelConfig, RejectsGgufV2) {
    EXPECT_THROW((void)read_config(document(Sample::wrong_version)), std::runtime_error);
}

TEST(ModelConfig, RejectsZeroInterval) {
    EXPECT_THROW((void)read_config(document(Sample::zero_interval)), std::runtime_error);
}

TEST(ModelConfig, ExcludesOnlyAnIdentifiedMtpBlockFromTheBackbone) {
    const auto config = read_config(document(Sample::deep_decoder));
    EXPECT_EQ(config.mtp_layers, 1U);
    ASSERT_EQ(config.layers.size(), 8U);
    EXPECT_EQ(config.layers.back(), LayerKind::full_attention);
    EXPECT_EQ(estimate_state(config, 1).kv_per_token, 16U);
    EXPECT_THROW((void)read_config(document(Sample::bad_mtp)), std::runtime_error);
}

TEST(StateBudget, OnlyKvGrowsWithContext) {
    const auto config = read_config(document());
    const auto first = estimate_state(config, 1);
    const auto last = estimate_state(config, config.max_context);
    EXPECT_EQ(first.kv_per_token, 8U);
    EXPECT_EQ(first.recurrent, 32U);
    EXPECT_EQ(first.convolution, 64U);
    EXPECT_EQ(first.total, 104U);
    EXPECT_EQ(last.recurrent, first.recurrent);
    EXPECT_EQ(last.convolution, first.convolution);
    EXPECT_EQ(last.total, 224U);
}

TEST(StateBudget, RejectsOutOfRangeContexts) {
    const auto config = read_config(document());
    EXPECT_THROW((void)estimate_state(config, 0), std::invalid_argument);
    EXPECT_THROW((void)estimate_state(config, config.max_context + 1), std::invalid_argument);
}

TEST(StateBudget, MatchesQwen35SmallAt4096Positions) {
    ModelConfig config{};
    config.max_context = 262144;
    config.kv_heads = 2;
    config.head_dim = 256;
    config.key_heads = 16;
    config.value_heads = 16;
    config.state_dim = 128;
    config.conv_kernel = 4;
    for (int group = 0; group < 6; ++group) {
        config.layers.insert(config.layers.end(), 3, LayerKind::delta_net);
        config.layers.push_back(LayerKind::full_attention);
    }

    const auto budget = estimate_state(config, 4096);
    EXPECT_EQ(budget.kv_per_token, 12U * 1024);
    EXPECT_EQ(budget.recurrent, 18U * 1024 * 1024);
    EXPECT_EQ(budget.convolution, 1'327'104U);
    EXPECT_EQ(budget.total, 70'533'120U);
}

TEST(Weights, AcceptsTiedAndIndependentOutputWeights) {
    for (const auto sample : {Sample::normal, Sample::explicit_layers}) {
        const auto doc = document(sample);
        const auto config = read_config(doc);
        EXPECT_NO_THROW(validate_weights(doc, config));
    }
}

TEST(Weights, ReportsMissingAndTransposedTensorsTogether) {
    const auto doc = document(Sample::bad_weights);
    const auto config = read_config(doc);
    try {
        validate_weights(doc, config);
        FAIL() << "Invalid weights passed validation";
    } catch (const std::runtime_error& error) {
        const std::string_view message = error.what();
        EXPECT_NE(message.find("missing tensor: blk.0.ssm_a"), std::string_view::npos);
        EXPECT_NE(message.find("blk.1.attn_q.weight: expected [4, 8], got [8, 4]"),
                  std::string_view::npos);
    }
}

} // namespace
} // namespace lumen::qwen35
