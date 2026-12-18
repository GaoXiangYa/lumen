#include "graph.hpp"

namespace lumen::qwen35 {

auto build_block(const ModelConfig& c, LayerKind kind) -> BlockGraph {
    BlockGraph graph{c.hidden};
    using enum Op;
    const auto norm = graph.add(attention_norm, c.hidden, {0});
    const auto packed_width = kind == LayerKind::delta_net
                                  ? c.conv_channels() + c.value_width()
                                  : 2 * (c.query_heads + c.kv_heads) * c.head_dim;
    const auto packed = graph.add(qkv, packed_width, {norm});
    const auto mix = [&] {
        if (kind == LayerKind::delta_net) {
            const auto ba = graph.add(beta_alpha, 2 * c.value_heads, {norm});
            return graph.add(delta_net, c.value_width(), {packed, ba});
        }
        return graph.add(full_attention, c.query_heads * c.head_dim, {packed});
    }();

    // Preserve both skip edges explicitly. Gate and up share the same normalized input.
    const auto projected = graph.add(attention_output, c.hidden, {mix});
    const auto residual = graph.pairwise(attention_residual, projected, 0);
    const auto post = graph.add(post_norm, c.hidden, {residual});
    const auto g = graph.add(gate, c.intermediate, {post});
    const auto u = graph.add(up, c.intermediate, {post});
    const auto activated = graph.pairwise(swiglu, g, u);
    const auto reduced = graph.add(down, c.hidden, {activated});
    const auto output = graph.pairwise(ffn_residual, reduced, residual);

    // CUDA uses fixed buffers and also overwrites the packed DeltaNet projection.
    graph.check_reuse(norm, post);
    graph.check_reuse(projected, residual);
    graph.check_reuse(g, activated);
    graph.check_reuse(reduced, output);
    if (kind == LayerKind::delta_net)
        graph.check_reuse(packed, mix);
    return graph;
}

auto cpu_plan(const BlockGraph& graph) -> MemoryPlan {
    return MemoryPlan{graph, [](Op op) {
                          return op == Op::attention_residual || op == Op::swiglu ||
                                 op == Op::ffn_residual;
                      }};
}

auto op_name(Op op) -> std::string_view {
    switch (op) {
    case Op::attention_norm:
        return "RMSNorm(attention)";
    case Op::qkv:
        return "Linear(qkv)";
    case Op::beta_alpha:
        return "Linear(beta_alpha)";
    case Op::full_attention:
        return "FullAttention";
    case Op::delta_net:
        return "DeltaNet";
    case Op::attention_output:
        return "Linear(attention_output)";
    case Op::attention_residual:
        return "Add(attention_residual)";
    case Op::post_norm:
        return "RMSNorm(post_attention)";
    case Op::gate:
        return "Linear(gate)";
    case Op::up:
        return "Linear(up)";
    case Op::swiglu:
        return "SwiGLU";
    case Op::down:
        return "Linear(down)";
    case Op::ffn_residual:
        return "Add(ffn_residual)";
    }
    throw std::logic_error("unknown qwen35 graph operation");
}
} // namespace lumen::qwen35
