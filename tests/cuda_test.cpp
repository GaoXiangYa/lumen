#include "backends/cuda/runtime.hpp"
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
} // namespace
} // namespace lumen::test
