#pragma once

#include <cstddef>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lumen {

// A single-input DAG. Value 0 is the caller's input. Every instruction produces
// one new value, so accepting only earlier IDs makes cycles impossible.
// Op belongs to the model. The graph has no knowledge of kernels or devices.
template <class Op> class ComputeGraph {
  public:
    using Id = std::size_t;
    struct Node {
        Op op;
        std::size_t width; // Features per row. Row count is determined at execution time.
        std::vector<Id> inputs;
    };

    explicit ComputeGraph(std::size_t input_width) : input_width_{input_width} {
        if (!input_width)
            throw std::invalid_argument("graph input width must be positive");
    }

    [[nodiscard]] auto add(Op op, std::size_t width, std::initializer_list<Id> inputs) -> Id {
        if (!width || inputs.size() == 0)
            throw std::invalid_argument("graph node requires positive width and inputs");
        for (auto id : inputs)
            if (id > nodes_.size())
                throw std::invalid_argument("graph input refers to an unknown value");
        nodes_.push_back({std::move(op), width, inputs});
        return nodes_.size();
    }

    // Equal-width binary operations, such as a residual sum (no broadcasting).
    [[nodiscard]] auto pairwise(Op op, Id a, Id b) -> Id {
        if (width(a) != width(b))
            throw std::invalid_argument("graph operand widths differ");
        return add(std::move(op), width(a), {a, b});
    }

    // Check a proposed in-place write *after* all edges have been added.
    // Reading the old value in the overwriting instruction itself is legal.
    void check_reuse(Id value, Id overwrite) const {
        if (value >= overwrite || overwrite > nodes_.size())
            throw std::invalid_argument("invalid graph storage reuse");
        for (const auto& node : nodes().subspan(overwrite))
            for (auto input : node.inputs)
                if (input == value)
                    throw std::invalid_argument("graph reads an overwritten value");
    }

    [[nodiscard]] auto nodes() const noexcept -> std::span<const Node> { return nodes_; }
    [[nodiscard]] auto width(Id id) const -> std::size_t {
        return id ? nodes_.at(id - 1).width : input_width_;
    }

    // Values are normally borrowed tensor views. Storage, stateful operators
    // and synchronization belong to the executor. Reuse the table across runs.
    template <class Value, class Evaluate>
    [[nodiscard]] auto run(Value input, std::vector<Value>& values,
                           Evaluate evaluate) const -> Value {
        values.clear();
        values.reserve(nodes_.size() + 1);
        values.push_back(std::move(input));
        for (const auto& node : nodes_) {
            const auto operand = [&](std::size_t index) -> const Value& {
                return values[node.inputs.at(index)];
            };
            values.push_back(evaluate(node, operand));
        }
        return values.back();
    }

  private:
    std::size_t input_width_;
    std::vector<Node> nodes_;
};

} // namespace lumen
