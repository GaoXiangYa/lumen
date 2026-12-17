#include "core/tensor.hpp"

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

TEST(TensorView, ChecksSignedStridesAndBorrowsPaddedRows) {
    std::array<float, 10> data{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const TensorView<float> rows{std::span{data}, {2, 3}, {5, -1}, 3};
    EXPECT_FALSE(rows.is_contiguous());
    EXPECT_EQ(rows.stride(1), -1);
    EXPECT_EQ(rows.at(1, 0), 8);
    EXPECT_EQ(rows.slice(0).at(2), 1);
    rows.at(1, 2) = 27;
    EXPECT_EQ(data[6], 27);
    const TensorView<const float> read = rows;
    EXPECT_EQ(read.flat(5), 27);
    EXPECT_THROW((void)read.span(), std::invalid_argument);
    EXPECT_THROW((void)read.reshape({6}), std::invalid_argument);
    const auto copy = contiguous(read);
    EXPECT_TRUE(std::ranges::equal(copy.view().span(), std::array{3, 2, 1, 8, 7, 27}));
    EXPECT_NE(copy.view().span().data(), &rows.at(0, 0));
    const TensorView<float> singleton{std::span{data}, {2, 1, 3}, {3, -100, 1}, 1};
    EXPECT_TRUE(singleton.is_contiguous());
    EXPECT_EQ(singleton.span().data(), data.data() + 1);
}

TEST(TensorView, ComposesPermutationSteppedSlicesAndPrefixIndexing) {
    std::array<std::int32_t, 24> data{};
    const TensorView<std::int32_t> x{std::span{data}, {2, 3, 4}};
    const auto y = x.permute({2, 0, 1}).strided_slice(0, 3, 2, -2).transpose(1, 2);
    EXPECT_EQ(y.shape(), (Shape{2, 3, 2}));
    EXPECT_EQ(y.stride(0), -2);
    EXPECT_EQ(&y.slice(1, 2).at(1), &x.at(1, 2, 1));
    EXPECT_EQ(&y.flat(6), &x.at(0, 0, 1));
    const auto columns = x.strided_slice(2, 0, 2, 2);
    EXPECT_EQ(&columns.at(1, 2, 1), &x.at(1, 2, 2));
    EXPECT_TRUE(x.transpose(0, 2).transpose(2, 0).is_contiguous());
    EXPECT_TRUE(x.strided_slice(0, 1, 1).is_contiguous());
}

TEST(TensorView, MatchesEnumeratedAddressesForSmallSignedLayouts) {
    const std::array<float, 7> storage{};
    // Check every address independently of the constructor's extrema calculation.
    for (std::ptrdiff_t row = -4; row <= 4; ++row) {
        for (std::ptrdiff_t col = -3; col <= 3; ++col) {
            const std::array strides{row, col};
            for (std::size_t origin = 0; origin < storage.size(); ++origin) {
                std::array<std::ptrdiff_t, 6> addresses{};
                bool valid = true;
                for (std::size_t i = 0; i < addresses.size(); ++i) {
                    const auto index = static_cast<std::ptrdiff_t>(i);
                    addresses[i] =
                        static_cast<std::ptrdiff_t>(origin) + index / 3 * row + index % 3 * col;
                    valid = valid && addresses[i] >= 0 && addresses[i] < std::ssize(storage);
                }
                const auto make_view = [&] {
                    return TensorView<const float>{std::span{storage}, {2, 3}, strides, origin};
                };
                if (!valid) {
                    EXPECT_THROW((void)make_view(), std::out_of_range);
                    continue;
                }
                const auto view = make_view();
                for (std::size_t i = 0; i < addresses.size(); ++i) {
                    EXPECT_EQ(&view.flat(i), storage.data() + addresses[i]);
                    EXPECT_EQ(&view.at(i / 3, i % 3), &view.flat(i));
                }
            }
        }
    }
}

TEST(TensorView, RejectsOutOfBoundsLayoutsAndInvalidTransformations) {
    std::array<float, 6> data{};
    const auto s = std::span{data};
    const TensorView<float> x{s, {2, 3}};
    constexpr auto min = std::numeric_limits<std::ptrdiff_t>::min();
    constexpr auto max = std::numeric_limits<std::ptrdiff_t>::max();
    EXPECT_THROW((void)(TensorView<float>{s, {2, 3}, {1}}), std::invalid_argument);
    EXPECT_THROW((void)(TensorView<float>{s, {2, 3}, {3, 1}, 1}), std::out_of_range);
    EXPECT_THROW((void)(TensorView<float>{s, {2, 3}, {-3, -1}, 4}), std::out_of_range);
    EXPECT_THROW((void)(TensorView<float>{s, {1}, {1}, 6}), std::out_of_range);
    EXPECT_THROW((void)(TensorView<float>{s, {2}, {min}}), std::out_of_range);
    EXPECT_THROW((void)(TensorView<float>{s, {3}, {max}}), std::out_of_range);
    EXPECT_THROW((void)(TensorView<float>{s, {2}, {0}}), std::invalid_argument);
    EXPECT_THROW((void)x.permute({1, 1}), std::invalid_argument);
    EXPECT_THROW((void)x.permute({1}), std::invalid_argument);
    EXPECT_THROW((void)x.transpose(0, 2), std::out_of_range);
    EXPECT_THROW((void)x.strided_slice(1, 2, 2), std::out_of_range);
    EXPECT_THROW((void)x.strided_slice(1, 0, 2, -1), std::out_of_range);
    EXPECT_THROW((void)x.strided_slice(1, 1, 2, min), std::out_of_range);
    EXPECT_THROW((void)x.strided_slice(1, 1, 2, 0), std::invalid_argument);
    EXPECT_THROW((void)x.at(0, 3), std::out_of_range);
    EXPECT_THROW((void)x.at(0), std::invalid_argument);
    EXPECT_THROW((void)x.flat(6), std::out_of_range);
    EXPECT_THROW((void)x.stride(2), std::out_of_range);
}

template <typename T>
concept BorrowsTemporary = requires { T{Shape{1}}.view(); };

TEST(Tensor, MovesStorageAndKeepsConstViewsReadOnly) {
    static_assert(!std::is_copy_constructible_v<Tensor<float>>);
    static_assert(!std::is_copy_assignable_v<Buffer<float>>);
    static_assert(std::is_nothrow_move_constructible_v<Tensor<float>>);
    static_assert(!BorrowsTemporary<Tensor<float>>);
    Tensor<float> weights{{3, 4}};
    const auto data = weights.view().span().data();
    weights.view().slice(1).span()[2] = 3.F;
    const auto moved = std::move(weights);
    static_assert(std::same_as<decltype(moved.view()), TensorView<const float>>);
    EXPECT_EQ(moved.view().span().data(), data);
    EXPECT_EQ(moved.view().span()[6], 3.F);
    EXPECT_EQ(moved.view().span()[0], 0.F);
}

TEST(Tensor, CopiesExplicitlyAndRejectsShapeOrByteOverflow) {
    Tensor<BFloat16> original{{2, 3}};
    original.view().span()[0].bits = 0x3f80;
    auto other = clone(original);
    EXPECT_NE(original.view().span().data(), other.view().span().data());
    other.view().span()[0].bits = 0;
    EXPECT_EQ(original.view().span()[0].bits, 0x3f80);
    copy(other, original);
    copy(other, other);
    EXPECT_EQ(other.view().span()[0].bits, 0x3f80);
    Tensor<BFloat16> transposed{{3, 2}};
    EXPECT_THROW(copy(transposed, original), std::invalid_argument);
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)Tensor<float>{{max}}, std::overflow_error);
}
} // namespace
} // namespace lumen
