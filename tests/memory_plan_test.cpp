#include <gtest/gtest.h>
#include <lumen/memory_plan.hpp>

namespace {
using lumen::MemoryPlan;
using Storage = MemoryPlan::Storage;
enum class Op { linear, add };
using Graph = lumen::ComputeGraph<Op>;
auto allow(Op op) -> bool { return op == Op::add; }

TEST(MemoryPlan, ReusesGapsOnlyAfterLastReadAndKeepsSkipValues) {
    Graph g{4};
    const auto a = g.add(Op::linear, 4, {0});
    const auto b = g.add(Op::linear, 8, {a});
    const auto c = g.add(Op::linear, 4, {b});
    const auto d = g.add(Op::linear, 6, {c});
    (void)g.add(Op::linear, 4, {a, d});
    MemoryPlan p{g, allow};
    EXPECT_EQ(p.value(0).storage, Storage::input);
    EXPECT_EQ(p.value(a).last_use, 5U);
    EXPECT_EQ(p.value(b).offset, 4U);
    EXPECT_EQ(p.value(c).offset, 12U);
    EXPECT_EQ(p.value(d).offset, 4U);
    EXPECT_EQ(p.arena_size(), 16U);
    EXPECT_EQ(p.peak_live(), 16U);
    EXPECT_EQ(p.separate_size(), 22U);
}

TEST(MemoryPlan, AFreePrefixTooSmallForTheNextValueCausesFragmentation) {
    Graph g{2};
    auto a = g.add(Op::linear, 2, {0});
    auto b = g.add(Op::linear, 8, {a});
    auto c = g.add(Op::linear, 4, {b});
    (void)g.add(Op::linear, 2, {c});
    MemoryPlan p{g, allow};
    EXPECT_EQ(p.value(c).offset, 10U);
    EXPECT_EQ(p.peak_live(), 12U);
    EXPECT_EQ(p.arena_size(), 14U);
}

TEST(MemoryPlan, AliasesOnlyUniqueLastUsesAndPropagatesExternalOutput) {
    Graph g{4};
    auto a = g.add(Op::linear, 4, {0});
    auto b = g.pairwise(Op::add, a, 0);
    auto c = g.pairwise(Op::add, b, b);
    auto d = g.pairwise(Op::add, c, a);
    auto e = g.pairwise(Op::add, d, 0);
    MemoryPlan p{g, allow};
    EXPECT_EQ(p.value(b).inplace_from, 0U);
    EXPECT_EQ(p.value(c).inplace_from, 0U);
    EXPECT_EQ(p.value(d).inplace_from, c);
    EXPECT_EQ(p.value(e).inplace_from, d);
    EXPECT_EQ(p.value(c).storage, Storage::output);
    std::vector<float> arena(p.arena_size()), output(4);
    EXPECT_EQ(p.destination(c, arena, output).data(), output.data());
    EXPECT_EQ(p.destination(e, arena, output).data(), output.data());
    EXPECT_THROW((void)p.destination(0, arena, output), std::invalid_argument);
    EXPECT_THROW((void)p.destination(a, {}, output), std::length_error);
    EXPECT_THROW((void)p.destination(a, arena, {}), std::length_error);
    EXPECT_THROW((void)p.value(e + 1), std::out_of_range);
}

TEST(MemoryPlan, RejectsUnrepresentableSizesAndNeverOverwritesInput) {
    const auto max = std::numeric_limits<std::size_t>::max() / sizeof(float);
    Graph g{4};
    EXPECT_THROW((void)MemoryPlan(g, allow), std::invalid_argument);
    auto a = g.add(Op::add, 4, {0});
    auto wide = g.add(Op::add, 8, {a});
    (void)g.add(Op::linear, 4, {wide});
    MemoryPlan p{g, allow};
    EXPECT_EQ(p.value(a).inplace_from, 0U);
    EXPECT_EQ(p.value(wide).inplace_from, 0U);
    (void)g.add(Op::linear, max, {a});
    (void)g.add(Op::linear, 4, {a});
    EXPECT_THROW((void)MemoryPlan(g, allow), std::overflow_error);
    (void)g.add(Op::linear, max + 1, {a});
    EXPECT_THROW((void)MemoryPlan(g, allow), std::overflow_error);
}

TEST(MemoryPlan, InPlaceResultsRetainTheirAllocationUntilTheirOwnLastUse) {
    Graph g{4};
    auto a = g.add(Op::linear, 4, {0});
    auto b = g.pairwise(Op::add, a, 0);
    auto c = g.add(Op::linear, 4, {b});
    (void)g.add(Op::linear, 4, {b, c});
    MemoryPlan p{g, allow};
    EXPECT_EQ(p.value(b).inplace_from, a);
    EXPECT_EQ(p.value(b).offset, p.value(a).offset);
    EXPECT_NE(p.value(c).offset, p.value(b).offset);
    EXPECT_EQ(p.arena_size(), 8U);
    EXPECT_EQ(p.separate_size(), 12U);
}
} // namespace
