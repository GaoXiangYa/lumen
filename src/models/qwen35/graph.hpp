#pragma once

#include "model.hpp"
#include <lumen/backend.hpp>
#include <lumen/graph.hpp>
#include <lumen/memory_plan.hpp>
#include <string_view>

namespace lumen::qwen35 {

// Each instruction identifies the operator and its weight binding in a block.
// Embedding and the optional vocabulary projection live outside the repeated DAG.
enum class Op {
    attention_norm,
    qkv,
    beta_alpha,
    delta_net,
    full_attention,
    attention_output,
    attention_residual,
    post_norm,
    gate,
    up,
    swiglu,
    down,
    ffn_residual
};
using BlockGraph = ComputeGraph<Op>;
[[nodiscard]] auto build_block(const ModelConfig& config, LayerKind kind) -> BlockGraph;
[[nodiscard]] auto cpu_plan(const BlockGraph& graph, const ModelConfig& c, AttentionMode mode,
                            MemoryOptions options, std::size_t capacity) -> MemoryPlan;
[[nodiscard]] auto op_name(Op op) -> std::string_view;

} // namespace lumen::qwen35
