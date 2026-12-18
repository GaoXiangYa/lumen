#include "sample_file.hpp"
#include <array>
#include <lumen/cpu_model.hpp>
#include <lumen/memory_plan.hpp>
#include <lumen/model.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace lumen::test {
namespace {
TEST(Trace, StatisticsExcludeNonfiniteValuesAndUsePopulationVariance) {
    const float inf = std::numeric_limits<float>::infinity();
    const auto s = tensor_stats(std::array{-3.F, 4.F, inf, -inf, std::nanf("")});
    EXPECT_EQ(s.finite, 2U);
    EXPECT_EQ(s.nan, 1U);
    EXPECT_EQ(s.pos_inf, 1U);
    EXPECT_EQ(s.neg_inf, 1U);
    EXPECT_EQ(s.min, -3);
    EXPECT_EQ(s.max, 4);
    EXPECT_EQ(s.mean, .5);
    EXPECT_EQ(s.stddev, 3.5);
    EXPECT_EQ(s.l2, 5);
    EXPECT_EQ(tensor_stats(std::array{inf}).finite, 0U);
    EXPECT_EQ(tensor_stats({}).finite, 0U);
}

TEST(Trace, ObservesEveryActualValueBeforeReuseWithoutChangingLogits) {
    const SampleFile file{Sample::decoder};
    auto model = builtin_models().load(file.path());
    struct Saved {
        std::size_t layer, id;
        std::string op;
        std::size_t width;
        std::vector<std::size_t> inputs;
    };
    std::vector<Saved> nodes;
    model->visit_graph([&](const GraphNodeView& node) {
        nodes.push_back({node.layer,
                         node.id,
                         std::string(node.op),
                         node.width,
                         {node.inputs.begin(), node.inputs.end()}});
    });
    CpuModel cpu{file.path()};
    auto normal = cpu.start_sequence();
    auto traced = cpu.start_sequence();
    for (TokenId token : {1U, 0U, 2U}) {
        normal.step(token);
        std::size_t next = 0;
        std::vector<float> gate, up;
        traced.trace_step(token, [&](const OperatorTrace& event) {
            ASSERT_LT(next, nodes.size());
            const auto& node = nodes[next++];
            EXPECT_EQ(event.position, normal.position() - 1);
            EXPECT_EQ(event.token, token);
            EXPECT_EQ(event.node.layer, node.layer);
            EXPECT_EQ(event.node.id, node.id);
            EXPECT_EQ(event.node.op, node.op);
            EXPECT_EQ(event.output.size(), node.width);
            EXPECT_TRUE(std::ranges::equal(node.inputs, event.node.inputs));
            EXPECT_GE(event.elapsed.count(), 0);
            if (node.op == "Linear(gate)")
                gate.assign(event.output.begin(), event.output.end());
            if (node.op == "Linear(up)")
                up.assign(event.output.begin(), event.output.end());
            if (node.op == "SwiGLU") {
                ASSERT_EQ(gate.size(), node.width);
                ASSERT_EQ(up.size(), node.width);
                for (std::size_t i = 0; i < node.width; ++i)
                    EXPECT_NEAR(event.output[i], gate[i] / (1.F + std::exp(-gate[i])) * up[i],
                                1e-5);
            }
        });
        EXPECT_EQ(next, nodes.size());
        EXPECT_EQ(normal.logits(), traced.logits());
    }
}

TEST(Trace, StateUpdatesMatchIndependentSequenceAcrossPagesAndReset) {
    const SampleFile file{Sample::decoder};
    for (auto mode : {AttentionMode::standard, AttentionMode::flash}) {
        CpuModel cpu{file.path(), 1, {.page_tokens = 2}, mode};
        auto reference = cpu.start_sequence();
        auto traced = cpu.start_sequence();
        for (int pass = 0; pass < 2; ++pass) {
            for (TokenId token : {0U, 1U, 2U, 1U, 0U}) {
                reference.step(token);
                std::size_t updates = 0;
                traced.trace_step(token, [&](const OperatorTrace& e) {
                    const auto layer = reference.layer(e.node.layer);
                    if (e.node.op == "FullAttention") {
                        const auto& kv = std::get<KvUpdate>(e.state);
                        EXPECT_EQ(kv.page_tokens, 2U);
                        EXPECT_EQ(kv.heads, 1U);
                        ASSERT_EQ(kv.keys.size(), 2U);
                        EXPECT_TRUE(std::ranges::equal(kv.keys, layer.keys.last(2)));
                        EXPECT_TRUE(std::ranges::equal(kv.values, layer.values.last(2)));
                        ++updates;
                    } else if (e.node.op == "DeltaNet") {
                        const auto& d = std::get<DeltaUpdate>(e.state);
                        EXPECT_EQ(d.dim, 2U);
                        EXPECT_EQ(d.channels, 8U);
                        EXPECT_EQ(d.gates.size(), 2U);
                        EXPECT_TRUE(std::ranges::equal(d.history, layer.convolution));
                        EXPECT_TRUE(std::ranges::equal(d.memory, layer.recurrent));
                        ++updates;
                    } else {
                        EXPECT_TRUE(std::holds_alternative<std::monostate>(e.state));
                    }
                });
                EXPECT_EQ(updates, reference.layer_count());
                EXPECT_EQ(traced.logits(), reference.logits());
            }
            reference.reset();
            traced.reset();
        }
    }
}

TEST(Trace, PlannedSpansShareOneArenaAcrossLayersButNeverAcrossSequences) {
    const SampleFile file{Sample::decoder};
    CpuModel model{file.path()};
    auto a = model.start_sequence(), b = model.start_sequence();
    const auto inspect = [](CpuSequence& seq) {
        const float* base = nullptr;
        std::size_t maximum = 0;
        std::vector<const float*> hidden(seq.layer_count());
        const auto visit = [&](const OperatorTrace& e) {
            ASSERT_NE(e.node.memory, nullptr);
            const auto& plan = *e.node.memory;
            maximum = std::max(maximum, plan.arena_size());
            const auto& v = plan.value(e.node.id);
            EXPECT_EQ(e.output.size(), v.width);
            if (v.storage == MemoryPlan::Storage::arena) {
                if (!base) {
                    ASSERT_EQ(v.offset, 0U);
                    base = e.output.data();
                }
                EXPECT_EQ(e.output.data(), base + v.offset);
                EXPECT_LE(v.offset + v.width, plan.arena_size());
            } else if (v.storage == MemoryPlan::Storage::output) {
                auto& ptr = hidden.at(e.node.layer);
                if (v.inplace_from) {
                    EXPECT_EQ(ptr, e.output.data());
                }
                ptr = e.output.data();
            }
        };
        seq.trace_step(0, visit);
        seq.trace_step(1, visit);
        seq.reset();
        seq.trace_step(2, visit);
        EXPECT_EQ(seq.workspace_bytes(), maximum * sizeof(float));
        for (std::size_t i = 0; i < seq.layer_count(); ++i)
            EXPECT_EQ(seq.layer(i).hidden.data(), hidden[i]);
        return base;
    };
    const auto* first = inspect(a);
    const auto saved = a.logits();
    EXPECT_NE(first, inspect(b));
    EXPECT_EQ(a.logits(), saved);
    EXPECT_EQ(b.logits(), saved);
}

TEST(Trace, AlignedScratchAndGrowingScoresMatchDefaultAcrossResets) {
    const SampleFile file{Sample::decoder};
    for (auto mode : {AttentionMode::standard, AttentionMode::flash}) {
        CpuModel reference{file.path(), 1, {}, mode};
        auto normal = reference.start_sequence();
        for (auto strategy : {FitStrategy::first_fit, FitStrategy::best_fit}) {
            CpuModel model{file.path(), 1, {.page_tokens = 2}, mode, {strategy, 64}, 2};
            auto actual = model.start_sequence();
            std::size_t capacity = 2;
            for (int pass = 0; pass < 2; ++pass) {
                normal.reset();
                actual.reset();
                for (TokenId id : {0U, 1U, 2U, 1U, 0U, 1U, 2U, 0U, 1U}) {
                    normal.step(id);
                    if (actual.position() == capacity)
                        capacity *= 2;
                    std::size_t scratchCount = 0;
                    actual.trace_step(id, [&](const OperatorTrace& event) {
                        const auto& p = *event.node.memory;
                        const auto& v = p.value(event.node.id);
                        EXPECT_EQ(p.options().strategy, strategy);
                        EXPECT_EQ(p.options().alignment, 64U);
                        if (v.storage == MemoryPlan::Storage::arena) {
                            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(event.output.data()) % 64,
                                      0U);
                        }
                        if (v.scratch.empty())
                            return;
                        ASSERT_EQ(v.scratch.size(), 2U);
                        for (const auto& r : v.scratch) {
                            EXPECT_EQ(r.offset % 16, 0U);
                            EXPECT_LE(r.offset + r.width, p.arena_size());
                            ++scratchCount;
                        }
                        if (event.node.op == "FullAttention") {
                            EXPECT_EQ(v.scratch[1].width,
                                      mode == AttentionMode::flash ? 16U : capacity);
                        }
                    });
                    EXPECT_EQ(scratchCount, 8U);
                    EXPECT_EQ(normal.logits(), actual.logits());
                    for (std::size_t i = 0; i < actual.layer_count(); ++i)
                        EXPECT_TRUE(
                            std::ranges::equal(normal.layer(i).hidden, actual.layer(i).hidden));
                }
            }
        }
    }
}

TEST(Trace, FilterRunsDependenciesAndObserverFailureResetsSequence) {
    const SampleFile file{Sample::decoder};
    auto seq = CpuModel{file.path()}.start_sequence();
    seq.step(0);
    EXPECT_THROW(seq.trace_step(1, [](const auto&) {}, 4), std::out_of_range);
    EXPECT_EQ(seq.position(), 1U);
    try {
        seq.trace_step(
            1,
            [](const OperatorTrace& event) {
                EXPECT_EQ(event.node.layer, 3U);
                if (event.node.op == "FullAttention")
                    throw std::invalid_argument("sample failure");
            },
            3);
        FAIL() << "expected a nested exception";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(
            std::string{error.what()}.find("position=1 token=1 layer=3 node=%3 op=FullAttention"),
            std::string::npos);
        EXPECT_THROW(std::rethrow_if_nested(error), std::invalid_argument);
    }
    EXPECT_EQ(seq.position(), 0U);
    EXPECT_TRUE(seq.layer(0).hidden.empty());
    seq.step(0);
    EXPECT_EQ(seq.position(), 1U);
}
} // namespace
} // namespace lumen::test
