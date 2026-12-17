#include "backends/cpu/ops.hpp"
#include "backends/cuda/attention.hpp"
#include "backends/cuda/ops.hpp"
#include "models/qwen35/delta_net.hpp"
#include "models/qwen35/full_attention.hpp"
#include "sample_file.hpp"
#include <cmath>
#include <gtest/gtest.h>
#include <lumen/cpu_model.hpp>
#include <lumen/cuda_backend.hpp>
#include <lumen/engine.hpp>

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

TEST_F(CudaTest, GatedAttentionMatchesGroupedQueriesAndEveryCachedPosition) {
    cuda::Stream stream;
    qwen35::ModelConfig c{};
    c.head_dim = 10;
    c.query_heads = 6;
    c.kv_heads = 2;
    c.max_context = 5;
    c.rotary_dim = 6;
    c.rope_base = 10000;
    c.rms_epsilon = 1e-6F;
    qwen35::KvState cpu_state;
    const auto qn = values(10), kn = values(10, 1);
    Array q_norm{{10}}, k_norm{{10}}, keys{{5, 2, 10}}, v{{5, 2, 10}}, scores{{6, 5}}, out{{60}},
        qkv{{160}};
    upload(q_norm.view(), qn, stream);
    upload(k_norm.view(), kn, stream);
    const cuda::FullState state{keys.view(), v.view(), scores.view()};
    for (std::size_t t = 0; t < 5; ++t) {
        const auto data = values(160, static_cast<float>(t));
        const cpu::Input x{data};
        const auto expected = qwen35::full_attention(
            c, {x.first(120), x.subspan(120, 20), x.last(20)}, qn, kn, cpu_state);
        upload(qkv.view(), data, stream);
        cuda::full_attention(qkv.view(), q_norm.view(), k_norm.view(), state, out.view(), t, 6,
                             10000, 1e-6F, stream);
        near(download(out.view(), stream), expected);
        near(download(keys.view().strided_slice(0, 0, t + 1), stream), cpu_state.keys);
        near(download(v.view().strided_slice(0, 0, t + 1), stream), cpu_state.values);
    }
    EXPECT_THROW(cuda::full_attention(qkv.view(), q_norm.view(), k_norm.view(), state, out.view(),
                                      5, 6, 10000, 1e-6F, stream),
                 std::invalid_argument);
}

TEST_F(CudaTest, DeltaNetMatchesRawHistoryAndAllRecurrentColumns) {
    cuda::Stream stream;
    for (const auto width : {1U, 4U}) {
        qwen35::ModelConfig c{};
        c.key_heads = 2;
        c.value_heads = 4;
        c.state_dim = 9;
        c.conv_kernel = width;
        c.rms_epsilon = 1e-6F;
        qwen35::DeltaState ref;
        const auto kernel = values(width * 72), bias = values(4), norm = values(9, 1);
        const cpu::Vector rate(4, -0.6F);
        Array k{{72, width}}, b{{4}}, r{{4}}, n{{9}}, packed{{108}}, ba{{8}}, out{{36}},
            memory{{4, 9, 9}};
        upload(k.view(), kernel, stream);
        upload(b.view(), bias, stream);
        upload(r.view(), rate, stream);
        upload(n.view(), norm, stream);
        cuda::zero(memory.view(), stream);
        const cuda::DeltaWeights weights{k.view(), b.view(), r.view(), n.view()};
        cuda::DeltaState state{std::nullopt, memory.view()};
        std::optional<Array> history;
        if (width > 1) {
            history.emplace(Shape{width - 1, 72});
            state.history = history->view();
            cuda::zero(*state.history, stream);
        }
        for (int t = 0; t < 6; ++t) {
            const auto data = values(108, static_cast<float>(t)),
                       params = values(8, static_cast<float>(t));
            const cpu::Input x{data}, p{params};
            const auto expected =
                qwen35::delta_net(c, {x.first(72), x.last(36), p.first(4), p.last(4)},
                                  {kernel, bias, rate, norm}, ref);
            upload(packed.view(), data, stream);
            upload(ba.view(), params, stream);
            cuda::delta_net(packed.view(), ba.view(), weights, state, out.view(), 2, 1e-6F, stream);
            near(download(out.view(), stream), expected);
            near(download(memory.view(), stream), ref.memory);
            if (history)
                near(download(*state.history, stream), ref.history);
        }
    }
}

TEST_F(CudaTest, WholeModelKeepsIndependentSequencesAcrossGrowthAndReset) {
    for (const auto kind :
         {Sample::deep_decoder, Sample::fused_decoder, Sample::explicit_layers, Sample::f16}) {
        SampleFile file{kind};
        CpuModel cpu{file.path()};
        auto gpu = make_cuda_backend(file.path());
        EXPECT_EQ(gpu->info().name, "cuda");
        auto ref = cpu.start_sequence();
        auto a = gpu->create_sequence(), b = gpu->create_sequence();
        EXPECT_THROW((void)a->logits(), std::logic_error);
        EXPECT_THROW(a->step(static_cast<TokenId>(cpu.vocab_size())), std::out_of_range);
        b->step(0);
        const auto saved = b->logits();
        for (std::size_t t = 0; t < std::min<std::size_t>(12, cpu.max_context()); ++t) {
            const auto id = static_cast<TokenId>(t % cpu.vocab_size());
            ref.step(id);
            a->step(id);
            near(a->logits(), ref.logits(), 1e-4F);
            const auto trace = cuda_hidden_layers(*a);
            ASSERT_EQ(trace.size(), ref.layer_count());
            for (std::size_t i = 0; i < trace.size(); ++i)
                near(trace[i], ref.layer(i).hidden, 1e-4F);
        }
        EXPECT_EQ(b->logits(), saved);
        a->reset();
        EXPECT_EQ(a->position(), 0U);
        a->step(0);
        EXPECT_EQ(a->logits(), saved);
    }
}

TEST_F(CudaTest, ChunkedPromptMatchesStepsIncludingGrowthAndTail) {
    SampleFile file{Sample::deep_decoder};
    const std::vector<TokenId> ids{2, 0, 1, 0, 1, 2, 1, 1, 0, 2, 0, 1, 2};
    CpuModel cpu{file.path()};
    auto ref = cpu.start_sequence();
    ref.prefill(ids);
    const auto expected = ref.logits();
    ref.step(0);
    for (const auto chunk : {1U, 3U, 8U, 32U}) {
        SCOPED_TRACE(chunk);
        auto model = make_cuda_backend(file.path(), chunk);
        auto seq = model->create_sequence();
        seq->prefill(ids);
        EXPECT_EQ(seq->position(), ids.size());
        near(seq->logits(), expected, 1e-4F);
        seq->step(0);
        near(seq->logits(), ref.logits(), 1e-4F);
        EXPECT_THROW(seq->prefill(ids), std::length_error);
        seq->reset();
        seq->prefill(std::span{ids}.first(5));
        seq->prefill(std::span{ids}.subspan(5));
        near(seq->logits(), expected, 1e-4F);
    }
    EXPECT_THROW((void)make_cuda_backend(file.path(), 0), std::invalid_argument);
}

TEST_F(CudaTest, CancelledSessionReplaysBeforeResuming) {
    SampleFile file{Sample::deep_decoder};
    Engine engine{make_cuda_backend(file.path(), 3)};
    auto session = engine.start_session();
    std::array<TokenId, 4> ids{0, 1, 2, 0};
    GenerationOptions options;
    options.max_new_tokens = 2;
    int polls = 0;
    options.should_stop = [&] { return ++polls == 4; };
    EXPECT_EQ(session.generate(ids, options).stop_reason, StopReason::cancelled);
    EXPECT_EQ(session.position(), 0U);
    options.should_stop = {};
    EXPECT_EQ(session.generate(ids, options).tokens, engine.generate(ids, options).tokens);
}
} // namespace
} // namespace lumen::test
