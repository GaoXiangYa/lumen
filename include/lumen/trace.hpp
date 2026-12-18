#pragma once

#include "token.hpp"

#include <chrono>
#include <cstddef>
#include <functional>
#include <span>
#include <string_view>
#include <variant>

namespace lumen {
class MemoryPlan;

// IDs are local to a decoder block. ID 0 denotes its input. All views in a
// callback are borrowed only until the callback returns (in-place operations).
struct GraphNodeView {
    std::size_t layer, id;
    std::string_view op;
    std::size_t width;
    std::span<const std::size_t> inputs;
    const MemoryPlan* memory = nullptr; // borrowed CPU layout, if available
};
using GraphVisitor = std::function<void(const GraphNodeView&)>;

// Post-update state is borrowed for the same callback as the operator output.
// A KV event exposes only the appended [kv head, feature] row from each plane.
struct KvUpdate {
    std::span<const float> keys, values;
    std::size_t heads, page_tokens;
};

struct DeltaGate {
    float decay, beta;
};

struct DeltaUpdate {
    std::span<const float> history;   // [kernel - 1, channels], oldest first
    std::span<const float> memory;    // [value head, key feature, value feature]
    std::span<const DeltaGate> gates; // one per value head
    std::size_t channels, dim;
};
using StateUpdate = std::variant<std::monostate, KvUpdate, DeltaUpdate>;

struct OperatorTrace {
    using Clock = std::chrono::steady_clock;
    std::size_t position;
    TokenId token;
    GraphNodeView node;
    std::span<const float> output;
    Clock::time_point start;
    Clock::duration elapsed;
    StateUpdate state{};
};
using TraceObserver = std::function<void(const OperatorTrace&)>;

// Population statistics over finite elements. If none are finite the numeric
// fields are zero; serializers can distinguish that case using finite.
struct TensorStats {
    std::size_t finite{}, nan{}, pos_inf{}, neg_inf{};
    double min{}, max{}, mean{}, stddev{}, l2{};
};
[[nodiscard]] auto tensor_stats(std::span<const float> values) -> TensorStats;

} // namespace lumen
