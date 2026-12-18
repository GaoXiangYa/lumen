#pragma once

#include "graph.hpp"

#include <algorithm>
#include <limits>

namespace lumen {

// A single row of contiguous FP32 values. Offsets and lengths count floats,
// so every subspan has the alignment of its element type.
class MemoryPlan {
  public:
    enum class Storage { input, arena, output };
    struct Value {
        Storage storage = Storage::arena;
        std::size_t width{}, last_use{}, offset{};
        std::size_t inplace_from{}; // 0 means no alias: input %0 is always read-only.
    };

    // A kernel can opt in to overwriting its first operand. The planner still
    // checks the last consumer, shape and repeated reads before granting it.
    template <class Op, class CanOverwrite>
    explicit MemoryPlan(const ComputeGraph<Op>& graph, CanOverwrite can_overwrite)
        : values_(graph.nodes().size() + 1) {
        const auto end = values_.size() - 1;
        if (!end)
            throw std::invalid_argument("memory plan requires a nonempty graph");
        for (std::size_t id = 0; id <= end; ++id) {
            auto& v = values_[id];
            v.width = graph.width(id);
            if (v.width > limit)
                throw std::overflow_error("FP32 graph value too large");
            v.last_use = id;
            if (id)
                for (auto input : graph.nodes()[id - 1].inputs)
                    values_[input].last_use = id;
        }
        values_.front().storage = Storage::input;
        values_.back().storage = Storage::output;
        // Walk backwards so the entire alias chain ending at the graph output
        // writes directly into caller-owned storage.
        for (auto id = end; id > 0; --id) {
            const auto& node = graph.nodes()[id - 1];
            const auto first = node.inputs.front();
            auto& src = values_[first];
            auto& dst = values_[id];
            if (first && can_overwrite(node.op) && src.last_use == id && src.width == dst.width &&
                std::ranges::count(node.inputs, first) == 1) {
                dst.inplace_from = first;
                src.storage = dst.storage;
            }
        }
        place();
    }

    [[nodiscard]] auto value(std::size_t id) const -> const Value& { return values_.at(id); }
    [[nodiscard]] auto arena_size() const noexcept -> std::size_t { return size_; }
    [[nodiscard]] auto peak_live() const noexcept -> std::size_t { return peak_; }
    [[nodiscard]] auto separate_size() const noexcept -> std::size_t { return separate_; }

    // Bind only after both buffers have their final sizes. The caller keeps
    // input, arena and output disjoint and stable for the entire execution.
    [[nodiscard]] auto destination(std::size_t id, std::span<float> arena,
                                   std::span<float> output) const -> std::span<float> {
        const auto& v = value(id);
        if (v.storage == Storage::input)
            throw std::invalid_argument("graph input is read-only");
        if (arena.size() < size_ || output.size() != values_.back().width)
            throw std::length_error("memory plan buffer size mismatch");
        return v.storage == Storage::output ? output : arena.subspan(v.offset, v.width);
    }

  private:
    static constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(float);
    std::vector<Value> values_;
    std::size_t size_{}, peak_{}, separate_{};

    // Linear scan in execution order. Active ranges stay sorted by address.
    // A last read at step i normally overlaps the result written at i.
    void place() {
        std::vector<std::size_t> active;
        std::size_t live = 0;
        for (std::size_t id = 1; id < values_.size(); ++id) {
            auto& v = values_[id];
            if (v.storage != Storage::arena)
                continue;
            if (v.width > limit - separate_)
                throw std::overflow_error("FP32 memory plan too large");
            separate_ += v.width;
            std::erase_if(active, [&](auto old) {
                if (values_[old].last_use >= id)
                    return false;
                live -= values_[old].width;
                return true;
            });
            if (v.inplace_from) {
                auto it = std::ranges::find(active, v.inplace_from);
                if (it == active.end())
                    throw std::logic_error("in-place operand is no longer live");
                v.offset = values_[*it].offset;
                *it = id;
                continue;
            }
            // First fit: reuse the lowest gap that can hold the entire value.
            auto it = active.begin();
            for (; it != active.end(); ++it) {
                const auto& occupied = values_[*it];
                if (occupied.offset - v.offset >= v.width)
                    break;
                v.offset = occupied.offset + occupied.width;
            }
            active.insert(it, id);
            live += v.width;
            peak_ = std::max(peak_, live);
            size_ = std::max(size_, v.offset + v.width);
        }
    }
};

} // namespace lumen
