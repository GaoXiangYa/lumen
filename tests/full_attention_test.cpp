#include "models/qwen35/full_attention.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

namespace lumen::qwen35 {
namespace {
using cpu::Vector;

auto attention_config() -> ModelConfig {
    ModelConfig c{};
    c.max_context = 2;
    c.query_heads = 4;
    c.kv_heads = 2;
    c.head_dim = c.rotary_dim = 2;
    c.rope_base = 10000;
    c.rms_epsilon = 1e-6F;
    return c;
}

TEST(FullAttention, GroupsAdjacentQueriesAndSplitsPerHeadGates) {
    const auto c = attention_config();
    KvState state;
    const Vector qg{1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, std::log(3.F)};
    const Vector k{1, 2, 3, 4}, v{2, 4, 6, 8}, norm{1, 1};
    const auto out = full_attention(c, {qg, k, v}, norm, norm, state);
    const Vector expected{1, 2, 1, 2, 3, 4, 3, 6};
    ASSERT_EQ(out.size(), expected.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_FLOAT_EQ(out[i], expected[i]);
    }
    EXPECT_EQ(state.values, v);
    ASSERT_EQ(state.keys.size(), 4U);
    EXPECT_NEAR(state.keys[0], 1 / std::sqrt(2.5F + c.rms_epsilon), 1e-6F);
}

TEST(FullAttention, SeparatesPositionsAndKvHeadsAcrossCacheGrowth) {
    const auto c = attention_config();
    KvState state;
    // Zero queries give both positions equal probability. Zero gates halve the mean.
    const Vector qg(16), keys(4), norm(2, 1);
    const Vector first{4, 8, 12, 16}, second{4, 12, 20, 28};
    (void)full_attention(c, {qg, keys, first}, norm, norm, state);
    const auto out = full_attention(c, {qg, keys, second}, norm, norm, state);
    EXPECT_EQ(out, (Vector{2, 5, 2, 5, 8, 11, 8, 11}));
    EXPECT_EQ(state.values, (Vector{4, 8, 12, 16, 4, 12, 20, 28}));
}

TEST(FullAttention, ReadsRotatedHistoryAndIncludesCurrentToken) {
    auto c = attention_config();
    c.query_heads = c.kv_heads = 1;
    KvState state;
    const Vector qg{1, 0, 0, 0}, k{1, 0}, v0{2, 0}, v1{0, 2}, norm{1, 1};
    const auto first = full_attention(c, {qg, k, v0}, norm, norm, state);
    EXPECT_EQ(first, (Vector{1, 0}));
    const auto second = full_attention(c, {qg, k, v1}, norm, norm, state);
    const float magnitude = 1 / std::sqrt(0.5F + c.rms_epsilon);
    const float diff = magnitude * magnitude * (1 - std::cos(1.F)) / std::sqrt(2.F);
    EXPECT_NEAR(second[0], 1 / (1 + std::exp(diff)), 1e-6F);
    EXPECT_NEAR(second[1], 1 - second[0], 1e-6F);
    ASSERT_EQ(state.keys.size(), 4U);
    EXPECT_NEAR(state.keys[3], magnitude * std::sin(1.F), 1e-6F);
    EXPECT_THROW((void)full_attention(c, {qg, k, v1}, norm, norm, state), std::length_error);
    EXPECT_EQ(state.values, (Vector{2, 0, 0, 2}));
}
} // namespace
} // namespace lumen::qwen35
