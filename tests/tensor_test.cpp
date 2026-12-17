#include "core/tensor_view.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <vector>

namespace lumen {
namespace {
TEST(Shape, DenseDimensionsAndStorageTypes) {
    const Shape kv{5, 2, 8};
    EXPECT_EQ(kv.rank(), 3U);
    EXPECT_EQ(kv[0], 5U);
    EXPECT_EQ(kv.numel(), 80U);
    EXPECT_EQ(kv.suffix(1), (Shape{2, 8}));
    EXPECT_EQ(kv.suffix(2), Shape{8});
    EXPECT_EQ(kv.bytes<float>(), 320U);
    EXPECT_EQ(kv.bytes<Float16>(), 160U);
    EXPECT_EQ(kv.bytes<BFloat16>(), 160U);
    EXPECT_EQ((Shape{2, 3, 4, 5}.numel()), 120U);
    static_assert(dtype_of<const float>() == DType::f32);
    static_assert(dtype_of<Float16>() == DType::f16);
    static_assert(dtype_of<BFloat16>() == DType::bf16);
    static_assert(dtype_of<std::int32_t>() == DType::i32);
    static_assert(!TensorElement<std::uint16_t>);
}

TEST(Shape, RejectsInvalidDimensionsAndOverflowBeforeAllocation) {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)Shape{}, std::invalid_argument);
    EXPECT_THROW((void)(Shape{1, 2, 3, 4, 5}), std::invalid_argument);
    EXPECT_THROW((void)(Shape{2, 0}), std::invalid_argument);
    EXPECT_THROW((void)(Shape{max, 2}), std::overflow_error);
    EXPECT_THROW((void)Shape{max}.bytes<float>(), std::overflow_error);
    EXPECT_THROW((void)Shape{3}[1], std::out_of_range);
    EXPECT_THROW((void)Shape{3}.suffix(1), std::out_of_range);
}

template <typename V>
concept HostAccessible = requires(V view) { view.span(); };

TEST(TensorView, SlicesLeadingAxesAndReshapesWithoutCopying) {
    std::array<float, 24> data{};
    const TensorView<float> kv{std::span{data}, {3, 2, 4}};
    const TensorView<const float> read = kv;
    EXPECT_EQ(read.device, Device::cpu);
    EXPECT_EQ(read.dtype, DType::f32);
    auto head = kv.slice(2, 1);
    EXPECT_EQ(head.shape(), Shape{4});
    EXPECT_EQ(head.span().data(), data.data() + 20);
    head.span()[2] = 17;
    EXPECT_EQ(read.slice(2).slice(1).span()[2], 17.F);
    EXPECT_EQ(read.reshape({6, 4}).slice(5).span()[2], 17.F);
    EXPECT_EQ(read.reshape({1, 3, 2, 4}).slice(0, 2, 1).span()[2], 17.F);
    static_assert(std::same_as<decltype(read.span()), std::span<const float>>);
    static_assert(!std::convertible_to<TensorView<const float>, TensorView<float>>);
    static_assert(!std::constructible_from<TensorView<float>, std::span<const float>, Shape>);
    static_assert(!std::constructible_from<TensorView<const float>, std::vector<float>, Shape>);
    using GpuView = TensorView<float, Device::cuda>;
    static_assert(!HostAccessible<GpuView>);
    static_assert(!std::constructible_from<GpuView, std::span<float>, Shape>);
    static_assert(!std::convertible_to<GpuView, TensorView<const float>>);
}

TEST(TensorView, ChecksShapeAndEachIndexBeforeTakingASlice) {
    const std::array<float, 12> data{};
    const TensorView<const float> kv{std::span{data}, {2, 2, 3}};
    EXPECT_THROW((void)(TensorView<const float>{std::span{data}, {2, 5}}), std::invalid_argument);
    EXPECT_THROW((void)kv.reshape({2, 2}), std::invalid_argument);
    EXPECT_THROW((void)kv.slice(2), std::out_of_range);
    EXPECT_THROW((void)kv.slice(0, 2), std::out_of_range);
    EXPECT_THROW((void)kv.slice(-1), std::out_of_range);
    EXPECT_THROW((void)kv.slice(0, 0, 0), std::out_of_range);
}
} // namespace
} // namespace lumen
