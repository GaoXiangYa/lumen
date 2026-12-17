#pragma once

#include "core/shape.hpp"
#include "model.hpp"
#include <lumen/cache.hpp>

#include <algorithm>
#include <memory>
#include <utility>

namespace lumen::qwen35 {

// A page covers the same token interval in every full attention layer.
// [full layer, K or V, token in page, kv_heads * head_dim]
struct CacheLayout {
    std::size_t tokens, width, full{};
    std::vector<std::size_t> index;
    std::size_t page_bytes{}, slot_bytes{};

    CacheLayout(const ModelConfig& c, CacheOptions options)
        : tokens{std::min<std::size_t>(options.page_tokens, c.max_context)},
          width{std::size_t{c.kv_heads} * c.head_dim} {
        if (!tokens)
            throw std::invalid_argument("cache page size must be positive");
        for (auto kind : c.layers) {
            index.push_back(full);
            if (kind == LayerKind::full_attention)
                ++full;
        }
        if (full)
            page_bytes = shape().bytes<float>();
        const auto state = estimate_state(c, 1);
        slot_bytes =
            state.recurrent + state.convolution + Shape{c.layers.size(), c.hidden}.bytes<float>();
    }

    auto shape() const -> Shape { return {full, 2, tokens, width}; }
};

// The last borrower returns a buffer to the free list. Reserve the free list
// before allocating so that returning storage in a destructor cannot throw.
template <class T> class FreeList {
    struct Storage {
        std::vector<std::unique_ptr<T>> idle;
        std::size_t count{}, reuses{};
    };
    std::shared_ptr<Storage> storage_ = std::make_shared<Storage>();

  public:
    auto used() const -> std::size_t { return storage_->count - storage_->idle.size(); }
    auto count() const -> std::size_t { return storage_->count; }
    auto reuses() const -> std::size_t { return storage_->reuses; }
    bool available() const { return !storage_->idle.empty(); }

    void trim() {
        storage_->count = used();
        storage_->idle.clear();
    }

    template <class... Args> auto take(Args&&... args) -> std::shared_ptr<T> {
        auto& s = *storage_;
        std::unique_ptr<T> value;
        if (available()) {
            value = std::move(s.idle.back());
            s.idle.pop_back();
            ++s.reuses;
        } else {
            if (s.count == s.idle.capacity())
                s.idle.reserve(2 * s.count + 1);
            value = std::make_unique<T>(std::forward<Args>(args)...);
            ++s.count;
        }
        return {value.release(),
                [storage = storage_](T* buffer) noexcept { storage->idle.emplace_back(buffer); }};
    }
};

template <class Page, class Slot> class CachePool {
  public:
    using Pages = std::vector<std::shared_ptr<Page>>;
    const CacheLayout layout;
    const CacheOptions options;

    CachePool(const ModelConfig& c, CacheOptions limits) : layout{c, limits}, options{limits} {}

    auto slot(const ModelConfig& c) -> std::shared_ptr<Slot> {
        if (!slots_.available())
            make_room(layout.slot_bytes);
        auto result = slots_.take(c);
        peak_ = std::max(peak_, reserved());
        return result;
    }

    void reserve(Pages& pages, std::size_t positions) {
        if (!layout.full || !positions)
            return;
        const auto required = 1 + (positions - 1) / layout.tokens;
        const auto before = pages.size();
        try {
            while (pages.size() < required) {
                if (!pages_.available())
                    make_room(layout.page_bytes);
                pages.push_back(pages_.take(layout.shape()));
                peak_ = std::max(peak_, reserved());
            }
        } catch (...) {
            pages.resize(before);
            throw;
        }
    }

    auto stats() const -> CacheStats {
        return {layout.tokens, layout.page_bytes, layout.slot_bytes, reserved(),     peak_,
                pages_.used(), slots_.used(),     pages_.reuses(),   slots_.reuses()};
    }

    void trim() {
        pages_.trim();
        slots_.trim();
    }

  private:
    auto reserved() const -> std::size_t {
        return pages_.count() * layout.page_bytes + slots_.count() * layout.slot_bytes;
    }
    void make_room(std::size_t bytes) {
        if (bytes > options.max_bytes - reserved())
            trim();
        if (bytes > options.max_bytes - reserved())
            throw CacheExhausted("model cache budget exhausted");
    }

    FreeList<Page> pages_;
    FreeList<Slot> slots_;
    std::size_t peak_{};
};
} // namespace lumen::qwen35
