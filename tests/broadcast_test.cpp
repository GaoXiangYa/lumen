#include "backends/cpu/broadcast.hpp"
#include "backends/cpu/ops.hpp"

#include <gtest/gtest.h>

#include <array>
#include <limits>

namespace lumen {
namespace {
TEST(Broadcast, AlignsTrailingAxesAndRejectsIncompatibleShapes) {
    EXPECT_EQ(broadcast_shape({2, 1, 4}, {3, 1}), (Shape{2, 3, 4}));
    EXPECT_EQ(broadcast_shape({3, 1}, {2, 1, 4}), (Shape{2, 3, 4}));
    EXPECT_EQ(broadcast_shape({1}, {2, 1, 3, 4}), (Shape{2, 1, 3, 4}));
    EXPECT_THROW((void)broadcast_shape({2}, {2, 3}), std::invalid_argument);
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)broadcast_shape({max, 1}, {2}), std::overflow_error);
}

TEST(Broadcast, ExpandsByAliasingReadOnlyAxesAndPreservesSlices) {
    std::array<float, 3> data{1, 2, 3};
    const TensorView<float> source{std::span{data}, {3, 1}};
    const auto expanded = source.broadcast_to({2, 3, 4});
    static_assert(std::same_as<decltype(expanded.at(0, 0, 0)), const float&>);
    static_assert(std::same_as<decltype(expanded.slice(0)), TensorView<const float>>);
    EXPECT_EQ(expanded.stride(0), 0);
    EXPECT_EQ(expanded.stride(1), 1);
    EXPECT_EQ(expanded.stride(2), 0);
    EXPECT_EQ(&expanded.at(1, 2, 3), &data[2]);
    data[2] = 7;
    EXPECT_EQ(expanded.slice(1, 2).flat(3), 7);
    EXPECT_FALSE(expanded.is_contiguous());
    EXPECT_THROW((void)expanded.span(), std::invalid_argument);
    EXPECT_THROW((void)expanded.reshape({24}), std::invalid_argument);
    EXPECT_THROW((void)source.broadcast_to({3}), std::invalid_argument);
    EXPECT_THROW((void)source.broadcast_to({1, 1}), std::invalid_argument);
    EXPECT_THROW((void)source.broadcast_to({2, 4, 1}), std::invalid_argument);
    EXPECT_TRUE(source.broadcast_to({1, 3, 1}).is_contiguous());
}

TEST(Broadcast, CombinesTwoStridedInputsAcrossFourDimensions) {
    const std::array<float, 6> values{1, 2, 3, 4, 5, 6};
    const std::array<float, 8> bias{1, 2, 3, 4, 5, 6, 7, 8};
    const TensorView<const float> a{std::span{values}, {2, 1, 3, 1}};
    const TensorView<const float> b{std::span{bias}, {4, 1, 2}};
    const auto x = a.strided_slice(2, 2, 3, -1);
    const auto y = b.transpose(0, 2);
    const auto result = cpu::broadcast_binary(x, y, std::minus<>{});
    ASSERT_EQ(result.shape(), (Shape{2, 2, 3, 4}));
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            for (std::size_t k = 0; k < 3; ++k) {
                for (std::size_t l = 0; l < 4; ++l) {
                    EXPECT_EQ(result.view().at(i, j, k, l),
                              values[3 * i + 2 - k] - bias[2 * l + j]);
                }
            }
        }
    }
}

TEST(Broadcast, AppliesScalarBiasAndDenseOperationsWithIndependentResults) {
    std::array<std::int32_t, 4> values{1, 2, 3, 4};
    const TensorView<std::int32_t> x{std::span{values}, {2, 2}};
    const auto scalar = x.reshape({4}).strided_slice(0, 1, 1);
    const auto scaled = cpu::broadcast_binary(x, scalar, std::multiplies<>{});
    const auto sum = cpu::broadcast_binary(scaled.view(), x, std::plus<>{});
    values.fill(0);
    EXPECT_TRUE(std::ranges::equal(sum.view().span(), std::array{3, 6, 9, 12}));
    EXPECT_THROW((void)cpu::broadcast_binary(x, x.reshape({4}), std::plus<>{}),
                 std::invalid_argument);
}

TEST(Broadcast, MatrixProjectionReadsRepeatedRowsAndColumns) {
    const std::array<float, 2> data{1, 2};
    const TensorView<const float> x{std::span{data}, {2}};
    EXPECT_EQ(cpu::matvec(x.broadcast_to({3, 2}), cpu::Vector{2, 3}), (cpu::Vector{8, 8, 8}));
    const auto columns = x.reshape({2, 1}).broadcast_to({2, 3});
    EXPECT_EQ(cpu::matvec(columns, cpu::Vector{1, 2, 3}), (cpu::Vector{6, 12}));
    const auto dense = contiguous(columns);
    EXPECT_TRUE(std::ranges::equal(dense.view().span(), std::array{1, 1, 1, 2, 2, 2}));
}
} // namespace
} // namespace lumen
