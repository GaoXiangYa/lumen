#pragma once

#include "graph.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <string>

namespace lumen {

enum class FitStrategy { first_fit, best_fit };
struct MemoryOptions {
    FitStrategy strategy = FitStrategy::first_fit;
    std::size_t alignment = alignof(float); // bytes, applies to arena allocations only

    void validate() const {
        if (!std::has_single_bit(alignment) || alignment < sizeof(float) || alignment > 4096)
            throw std::invalid_argument("alignment must be a power of two from 4 to 4096 bytes");
    }
};

// A single row of contiguous FP32 values. Offsets and lengths count floats,
// so every subspan has the alignment of its element type.
class MemoryPlan {
  public:
    enum class Storage { input, arena, output };
    struct Scratch {
        std::string name;
        std::size_t width, offset{};
    };
    struct Request {
        std::size_t node;
        std::string name;
        std::size_t width;
    };
    struct Value {
        Storage storage = Storage::arena;
        std::size_t width{}, last_use{}, offset{};
        std::size_t inplace_from{};   // 0 means no alias: input %0 is always read-only.
        std::vector<Scratch> scratch; // live only during this instruction
    };

    // A kernel can opt in to overwriting its first operand. The planner still
    // checks the last consumer, shape and repeated reads before granting it.
    template <class Op, class CanOverwrite>
    explicit MemoryPlan(const ComputeGraph<Op>& graph, CanOverwrite can_overwrite,
                        MemoryOptions options = {}, std::span<const Request> requests = {})
        : options_(options), values_(graph.nodes().size() + 1) {
        options_.validate();
        for (const auto& r : requests) {
            if (!r.node || r.node >= values_.size() || !r.width || r.name.empty())
                throw std::invalid_argument("invalid scratch request");
            values_[r.node].scratch.push_back({r.name, r.width});
        }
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

    // Re-run only placement. Liveness and alias decisions stay identical.
    [[nodiscard]] auto replan(MemoryOptions options) const -> MemoryPlan {
        options.validate();
        auto copy = *this;
        copy.options_ = options;
        copy.place();
        return copy;
    }
    [[nodiscard]] auto options() const noexcept -> MemoryOptions { return options_; }
    [[nodiscard]] auto count() const noexcept -> std::size_t { return values_.size(); }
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
        check_arena(arena);
        if (output.size() != values_.back().width)
            throw std::length_error("memory plan buffer size mismatch");
        return v.storage == Storage::output ? output : arena.subspan(v.offset, v.width);
    }

    [[nodiscard]] auto scratch(std::size_t id, std::size_t index,
                               std::span<float> arena) const -> std::span<float> {
        check_arena(arena);
        const auto& s = value(id).scratch.at(index);
        return arena.subspan(s.offset, s.width);
    }

  private:
    void check_arena(std::span<float> arena) const {
        if (arena.size() < size_)
            throw std::length_error("memory plan buffer size mismatch");
        if (reinterpret_cast<std::uintptr_t>(arena.data()) % options_.alignment)
            throw std::invalid_argument("misaligned memory plan arena");
    }

    MemoryOptions options_;
    static constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(float);
    std::vector<Value> values_;
    std::size_t size_{}, peak_{}, separate_{};

    struct Range {
        std::size_t offset, width, last_use;
    };

    // Visit holes in address order, including a free suffix below the old
    // high-water mark. Equal fits keep the lower address. Grow only if needed.
    auto allocate(std::vector<Range>& active, std::size_t width, std::size_t last) -> std::size_t {
        const auto mask = options_.alignment / sizeof(float) - 1;
        const auto aligned = [mask](std::size_t x) { return (x + mask) & ~mask; };
        std::size_t start = 0, best = 0, slack = limit;
        auto where = active.end();
        for (auto it = active.begin();; ++it) {
            const auto stop = it == active.end() ? size_ : it->offset;
            if (start <= stop && width <= stop - start && stop - start - width < slack) {
                best = start;
                where = it;
                slack = stop - start - width;
                if (!slack || options_.strategy == FitStrategy::first_fit)
                    break;
            }
            if (it == active.end())
                break;
            start = aligned(it->offset + it->width);
        }
        if (slack == limit)
            best = start;
        if (best > limit || width > limit - best)
            throw std::overflow_error("aligned arena size overflow");
        active.insert(where, {best, width, last});
        size_ = std::max(size_, best + width);
        return best;
    }

    // Ordinary inputs remain live while producing the result. Allocate
    // scratch afterwards, then expire it before the next instruction.
    void place() {
        size_ = peak_ = separate_ = 0;
        std::vector<Range> active;
        const auto account = [&](std::size_t width) {
            if (width > limit - separate_)
                throw std::overflow_error("FP32 memory plan too large");
            separate_ += width;
        };
        for (std::size_t id = 1; id < values_.size(); ++id) {
            std::erase_if(active, [id](const Range& r) { return r.last_use < id; });
            auto& v = values_[id];
            if (v.storage == Storage::arena) {
                account(v.width);
                if (v.inplace_from) {
                    v.offset = values_[v.inplace_from].offset;
                    auto it = std::ranges::find(active, v.offset, &Range::offset);
                    if (it == active.end())
                        throw std::logic_error("in-place operand is no longer live");
                    it->last_use = v.last_use;
                } else {
                    v.offset = allocate(active, v.width, v.last_use);
                }
            }
            for (auto& s : v.scratch) {
                account(s.width);
                s.offset = allocate(active, s.width, id);
            }
            std::size_t live = 0;
            for (auto r : active)
                live += r.width;
            peak_ = std::max(peak_, live);
        }
    }
};

} // namespace lumen
