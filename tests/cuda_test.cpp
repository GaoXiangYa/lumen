#include "backends/cpu/ops.hpp"
#include "backends/cuda/ops.hpp"
#include <cmath>
#include <gtest/gtest.h>

namespace lumen::test {
namespace {
using cuda::Array;
using cuda::download;
using cuda::upload;

class CudaTest : public ::testing::Test {
  protected:
    void SetUp() override {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
            GTEST_SKIP() << "No CUDA device";
    }
};

TEST_F(CudaTest, OwnsStorageAndCopiesOnAnExplicitStream) {
    cuda::Stream stream;
    Array a{{2, 3}}, b{{2, 3}};
    const std::vector<float> values{1, 2, 3, 4, 5, 6};
    upload(a.view(), values, stream);
    auto moved = std::move(a);
    cuda::copy(b.view(), moved.view(), stream);
    cuda::zero(moved.view(), stream);
    EXPECT_EQ(download(b.view(), stream), values);
    EXPECT_EQ(download(moved.view(), stream), std::vector<float>(6));
    EXPECT_THROW(upload(b.view().slice(0), values, stream), std::invalid_argument);
    EXPECT_THROW(cuda::zero(b.view().transpose(0, 1), stream), std::invalid_argument);
    EXPECT_THROW(cuda::copy(b.view(), moved.view().reshape({6}), stream), std::invalid_argument);
}

auto values(std::size_t n, float phase = 0) -> cpu::Vector {
    cpu::Vector result(n);
    for (std::size_t i = 0; i < n; ++i)
        result[i] = std::sin(phase + static_cast<float>(i) * 0.31F) * 0.5F;
    return result;
}

void near(cpu::Input actual, cpu::Input expected, float tolerance = 2e-5F) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
        ASSERT_NEAR(actual[i], expected[i], tolerance) << "element " << i;
}

TEST_F(CudaTest, MatrixKernelsHandleRectangularTilesAndTransposedWeights) {
    cuda::Stream stream;
    constexpr std::size_t m = 19, n = 21, k = 137;
    const auto weights = values(k * n), input = values(m * k, 0.7F);
    const cpu::Matrix w{std::span{weights}, {k, n}};
    Array device_w{{k, n}}, x{{m, k}}, y{{m, n}}, single{{n}};
    upload(device_w.view(), weights, stream);
    upload(x.view(), input, stream);
    const auto transposed = device_w.view().transpose(0, 1);
    cuda::matmul(transposed, x.view(), y.view(), stream);
    const auto result = download(y.view(), stream);
    for (std::size_t i = 0; i < m; ++i) {
        const auto expected = cpu::matvec(w.transpose(0, 1), cpu::Input{input}.subspan(i * k, k));
        near(cpu::Input{result}.subspan(i * n, n), expected);
        cuda::matvec(transposed, x.view().slice(i), single.view(), stream);
        near(download(single.view(), stream), expected);
    }
    EXPECT_THROW(cuda::matmul(device_w.view(), x.view(), y.view(), stream), std::invalid_argument);
}

TEST_F(CudaTest, RowReductionsAndPartialRopeMatchCpu) {
    cuda::Stream stream;
    constexpr std::size_t width = 263;
    auto x = values(3 * width), scale = values(width, 0.4F);
    Array a{{3, width}}, weights{{width}};
    upload(a.view(), x, stream);
    upload(weights.view(), scale, stream);
    const auto rows = [&](auto op) {
        for (std::size_t i = 0; i < 3; ++i)
            op(std::span{x}.subspan(i * width, width));
        near(download(a.view(), stream), x);
    };
    cuda::rms_norm(a.view(), weights.view(), a.view(), 1e-6F, stream);
    rows([&](auto row) { cpu::rms_norm(row, scale, 1e-6F); });
    cuda::rope(a.view(), 170, 17, 10000.F, stream);
    rows([](auto row) { cpu::rope(row, 170, 17, 10000.F); });
    cuda::l2_norm(a.view(), 1e-6F, stream);
    rows([](auto row) { cpu::l2_norm(row, 1e-6F); });
    x[0] = 1000.F;
    upload(a.view(), x, stream);
    cuda::softmax(a.view(), stream);
    rows([](auto row) { cpu::softmax(row); });
    EXPECT_THROW(cuda::rope(a.view(), 3, 1, 1.F, stream), std::invalid_argument);
}

TEST_F(CudaTest, BroadcastResidualAndGatedActivation) {
    cuda::Stream stream;
    Array a{{2, 3}}, b{{3}}, out{{2, 3}};
    upload(a.view(), cpu::Vector{1, 2, 3, 4, 5, 6}, stream);
    upload(b.view(), cpu::Vector{3, 2, 1}, stream);
    cuda::binary(cuda::Binary::add, a.view(), b.view().strided_slice(0, 2, 3, -1), out.view(),
                 stream);
    cpu::Vector expected{2, 4, 6, 5, 7, 9};
    near(download(out.view(), stream), expected);
    cuda::binary(cuda::Binary::swiglu, out.view(), a.view(), out.view(), stream);
    cpu::swiglu(expected, cpu::Vector{1, 2, 3, 4, 5, 6});
    near(download(out.view(), stream), expected);
}
} // namespace
} // namespace lumen::test
