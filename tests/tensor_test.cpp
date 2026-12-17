#include "core/device.hpp"
#include "core/shape.hpp"

#include <gtest/gtest.h>

#include <limits>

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
} // namespace
} // namespace lumen
