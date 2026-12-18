#include "sample_file.hpp"
#include <lumen/cpu_model.hpp>
#include <lumen/model.hpp>
#include <lumen/weight_reader.hpp>

#include <array>
#include <sstream>

namespace lumen::test {
namespace {

TEST(ModelRegistry, RejectsMissingArchitecturesAndDuplicateFactories) {
    auto registry = builtin_models();
    const SampleFile unknown{Sample::wrong_arch};
    EXPECT_THROW((void)registry.load(unknown.path()), std::runtime_error);
    const auto empty = [](WeightReader) -> std::unique_ptr<Model> { return {}; };
    EXPECT_THROW(registry.add("", empty), std::invalid_argument);
    EXPECT_THROW(registry.add("invalid", {}), std::invalid_argument);
    EXPECT_THROW(registry.add("qwen35", empty), std::invalid_argument);
    registry.add("qwen35moe", empty);
    EXPECT_THROW((void)registry.load(unknown.path()), std::logic_error);
    EXPECT_THROW((void)builtin_models().load(unknown.path()), std::runtime_error);
}

TEST(ModelRegistry, BuildsTheValidatedTextBackboneAndTransfersItToCpu) {
    const SampleFile file{Sample::deep_decoder};
    auto model = builtin_models().load(file.path());
    EXPECT_EQ(model->layer_count(), 8U);
    std::ostringstream graph;
    model->print_graph(graph);
    EXPECT_NE(graph.str().find("DeltaNet"), std::string::npos);
    EXPECT_NE(graph.str().find("FullAttention"), std::string::npos);
    EXPECT_EQ(graph.str().find("block 8"), std::string::npos);
    const CacheOptions cache{.page_tokens = 2};
    auto backend =
        std::move(*model).create_backend({.cache = cache, .attention = AttentionMode::flash});
    model.reset();
    EXPECT_EQ(backend->cache_stats().page_tokens, 2U);
    auto sequence = backend->create_sequence();
    auto reference = CpuModel{file.path(), 1, cache, AttentionMode::flash}.start_sequence();
    for (TokenId id : {1U, 0U, 2U, 1U}) {
        sequence->step(id);
        reference.step(id);
        EXPECT_EQ(sequence->logits(), reference.logits());
    }
}

TEST(ModelRegistry, RejectsInvalidWeightsBeforeCreatingADevice) {
    const SampleFile file{Sample::bad_weights};
    EXPECT_THROW((void)builtin_models().load(file.path()), std::runtime_error);
    const SampleFile valid{Sample::decoder};
    EXPECT_THROW((void)load_backend(valid.path(), {.device = Device::cuda, .threads = 2}),
                 std::invalid_argument);
#ifndef LUMEN_CUDA
    EXPECT_THROW((void)load_backend(valid.path(), {.device = Device::cuda}), std::invalid_argument);
#endif
}
} // namespace
} // namespace lumen::test
