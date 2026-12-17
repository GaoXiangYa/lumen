#include "backends/cpu/ops.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

namespace lumen::cpu {
namespace {
TEST(CpuOps, ProjectsNonSquareRowsAndAddsResidual) {
    const Vector weights{1, 2, 3, 4, 5, 6};
    const Matrix matrix{std::span{weights}, {2, 3}};
    auto x = matvec(matrix, Vector{2, 0, -1});
    EXPECT_EQ(x, (Vector{-1, 2}));
    add(x, Vector{4, 1});
    EXPECT_EQ(x, (Vector{3, 3}));
    EXPECT_THROW(add(x, Vector{1}), std::invalid_argument);
    // Equal element counts alone cannot distinguish these three layouts.
    EXPECT_THROW((void)matvec(matrix.reshape({3, 2}), Vector{1, 2, 3}), std::invalid_argument);
    EXPECT_THROW((void)matvec(matrix.reshape({6}), Vector{1, 2, 3}), std::invalid_argument);
    EXPECT_THROW(matvec_into(matrix, Vector{1, 2, 3}, std::span{x}.first(1), 1),
                 std::invalid_argument);
}

TEST(CpuOps, ProjectsTransposedReversedAndPaddedWeights) {
    const Vector data{1, 2, 3, 99, 4, 5, 6, 99};
    const Matrix matrix{std::span{data}, {2, 3}, {4, 1}};
    EXPECT_EQ(matvec(matrix, Vector{2, 0, -1}), (Vector{-1, 2}));
    EXPECT_EQ(matvec(matrix.transpose(0, 1), Vector{1, 2}, 2), (Vector{9, 12, 15}));
    EXPECT_EQ(matvec(matrix.strided_slice(1, 2, 3, -1), Vector{2, 0, -1}), (Vector{5, 8}));
}

TEST(CpuOps, RmsUsesMeanWhileL2UsesSum) {
    Vector x{3, 4};
    l2_norm(x, 1e-6F);
    EXPECT_NEAR(x[0], 0.6F, 1e-6F);
    EXPECT_NEAR(x[1], 0.8F, 1e-6F);
    x = {3, 4};
    rms_norm(x, Vector{2, -1}, 0.5F);
    EXPECT_NEAR(x[0], 1.6641006F, 1e-6F);
    EXPECT_NEAR(x[1], -1.1094004F, 1e-6F);
    x = {0, 0};
    l2_norm(x, 1e-6F);
    EXPECT_EQ(x, (Vector{0, 0}));
}

TEST(CpuOps, StableActivationsAndSoftmax) {
    EXPECT_FLOAT_EQ(softplus(1000), 1000);
    EXPECT_FLOAT_EQ(sigmoid(-1000), 0);
    Vector scores{1000, 1000, -1000};
    softmax(scores);
    EXPECT_EQ(scores, (Vector{0.5F, 0.5F, 0.F}));
    Vector gate{-1, 1};
    swiglu(gate, Vector{2, 3});
    EXPECT_NEAR(gate[0], -0.5378828F, 1e-6F);
    EXPECT_NEAR(gate[1], 2.1931758F, 1e-6F);
}

TEST(CpuOps, RotatesOnlySplitHalfPrefix) {
    Vector x{1, 1, 0, 0, 3, 4};
    rope(x, 4, 1, 100);
    EXPECT_NEAR(x[0], 0.5403023F, 1e-6F);
    EXPECT_NEAR(x[1], 0.9950042F, 1e-6F);
    EXPECT_NEAR(x[2], 0.8414710F, 1e-6F);
    EXPECT_NEAR(x[3], 0.0998334F, 1e-6F);
    EXPECT_EQ(x[4], 3);
    EXPECT_EQ(x[5], 4);
    EXPECT_THROW(rope(x, 3, 0, 100), std::invalid_argument);
}
} // namespace
} // namespace lumen::cpu
