#include "models/qwen35/delta_net.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

namespace lumen::qwen35 {
namespace {
using cpu::Vector;

auto scalar_config() -> ModelConfig {
    ModelConfig c{};
    c.key_heads = c.value_heads = c.state_dim = 1;
    c.conv_kernel = 2;
    c.rms_epsilon = 1e-6F;
    return c;
}

TEST(DeltaNet, KeepsRawHistoryAndDecaysBeforeComputingPredictionError) {
    const auto c = scalar_config();
    DeltaState state;
    const Vector taps{1, 1, 1, 1, 1, 1}, ones{1}, zeros{0}, rate{-1};
    const DeltaParameters params{taps, zeros, rate, ones};
    const Vector first{1, 1, 1}, second{0, 0, 0};
    const float v = 0.73105858F;
    const float k = v / std::sqrt(v * v + c.rms_epsilon);
    DeltaGate gate{};
    const auto y = delta_net(c, {first, ones, zeros, zeros}, params, state, {&gate, 1});
    EXPECT_FLOAT_EQ(gate.decay, 0.5F);
    EXPECT_FLOAT_EQ(gate.beta, 0.5F);
    EXPECT_EQ(state.history, first);
    const auto s = k * 0.5F * v;
    ASSERT_EQ(state.memory.size(), 1U);
    EXPECT_NEAR(state.memory[0], s, 1e-6F);
    EXPECT_NEAR(y[0], v * k * s / std::sqrt(k * s * k * s + c.rms_epsilon), 1e-6F);

    // The second convolution still sees the previous input. With alpha = 0,
    // rate = -1 and beta logit = 0, both decay and update strength are 1/2.
    (void)delta_net(c, {second, ones, zeros, zeros}, params, state);
    EXPECT_EQ(state.history, second);
    EXPECT_NEAR(state.memory[0], s / 2 + k * 0.5F * (v - k * s / 2), 1e-6F);
}

TEST(DeltaNet, MapsTiledValueHeadsAndKeepsTheirStatesIndependent) {
    auto c = scalar_config();
    c.conv_kernel = 1;
    c.key_heads = 2;
    c.value_heads = 4;
    DeltaState state;
    const Vector qkv{1, 1, 1, -1, 1, 1, 2, 2}, z(4, 1), zeros(4), taps(8, 1), norm{1};
    const auto y = delta_net(c, {qkv, z, zeros, zeros}, {taps, zeros, zeros, norm}, state);
    ASSERT_EQ(state.memory.size(), 4U);
    EXPECT_TRUE(state.history.empty());
    EXPECT_GT(y[0], 0);
    EXPECT_LT(y[1], 0);
    EXPECT_GT(y[2], 0);
    EXPECT_LT(y[3], 0);
    EXPECT_GT(state.memory[2], state.memory[0]);
    EXPECT_LT(state.memory[3], state.memory[1]);
}

TEST(DeltaNet, StoresEachOuterProductByValueHeadKeyRowAndValueColumn) {
    auto c = scalar_config();
    c.state_dim = c.value_heads = 2;
    c.conv_kernel = 1;
    DeltaState state;
    const Vector qkv{1, 0, 0, 1, 1, 2, 3, 4}, taps(8, 1), z(4, 1);
    const Vector zeros(2), norm(2, 1), rate(2, -1);
    const DeltaParameters params{taps, zeros, rate, norm};
    // Q and K are orthogonal. K writes only to the second row of each head.
    const auto first = delta_net(c, {qkv, z, zeros, zeros}, params, state);
    EXPECT_EQ(first, Vector(4, 0));
    ASSERT_EQ(state.memory.size(), 8U);
    const float k = 0.73105858F / std::sqrt(0.73105858F * 0.73105858F + c.rms_epsilon);
    const Vector expected{0, 0, 0.73105858F, 1.76159416F, 0, 0, 2.85772238F, 3.92805516F};
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(state.memory[i], 0.5F * k * expected[i], 1e-6F);
    }
    const Vector next{0, 1, 0, 0, 0, 0, 0, 0};
    const auto second = delta_net(c, {next, z, zeros, zeros}, params, state);
    EXPECT_GT(second[1], second[0]);
    EXPECT_GT(second[3], second[2]);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(state.memory[i], 0.25F * k * expected[i], 1e-6F);
    }
}

TEST(DeltaNet, RejectsInvalidShapesBeforeChangingHistory) {
    DeltaState state;
    EXPECT_THROW((void)delta_net(scalar_config(), {}, {}, state), std::invalid_argument);
    EXPECT_TRUE(state.history.empty());
}
} // namespace
} // namespace lumen::qwen35
