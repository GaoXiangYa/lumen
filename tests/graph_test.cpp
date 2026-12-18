#include <gtest/gtest.h>
#include <lumen/graph.hpp>

namespace {
enum class Op { square, add };

TEST(ComputeGraph, EvaluatesSharedDependenciesOnceAndReusesThePlan) {
    lumen::ComputeGraph<Op> graph{1};
    const auto x2 = graph.add(Op::square, 1, {0});
    const auto x4 = graph.add(Op::square, 1, {x2});
    const auto out = graph.add(Op::add, 1, {x4, x2});
    EXPECT_EQ(graph.width(out), 1U);
    std::vector<int> scratch;
    int calls = 0;
    const auto eval = [&](const auto& node, auto input) {
        ++calls;
        return node.op == Op::square ? input(0) * input(0) : input(0) + input(1);
    };
    EXPECT_EQ(graph.run(2, scratch, eval), 20);
    EXPECT_EQ(graph.run(3, scratch, eval), 90);
    EXPECT_EQ(calls, 6);
}

TEST(ComputeGraph, RejectsInvalidShapesAndForwardOrSelfReferences) {
    EXPECT_THROW((void)lumen::ComputeGraph<Op>{0}, std::invalid_argument);
    lumen::ComputeGraph<Op> graph{4};
    EXPECT_THROW((void)graph.add(Op::square, 0, {0}), std::invalid_argument);
    EXPECT_THROW((void)graph.add(Op::square, 4, {}), std::invalid_argument);
    EXPECT_THROW((void)graph.add(Op::square, 4, {1}), std::invalid_argument);
    EXPECT_THROW((void)graph.add(Op::add, 4, {0, 2}), std::invalid_argument);
    EXPECT_TRUE(graph.nodes().empty());
    EXPECT_EQ(graph.width(0), 4U);
}
} // namespace
