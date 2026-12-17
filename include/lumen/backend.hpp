#pragma once

#include "cache.hpp"
#include "token.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace lumen {

// Selected once per model so cached prefixes use the same arithmetic as decoding.
enum class AttentionMode { standard, flash };

// Immutable for the lifetime of a loaded backend. Token IDs are in [0, vocab_size).
struct BackendInfo {
    std::string name;
    std::size_t vocab_size{};
    std::size_t max_context{};
    std::optional<TokenId> eos_id;
};

namespace runtime {
class Turn;
}

// A session owns its sequence. Backend calls are synchronous and may throw.
// After an error the engine discards the sequence.
class BackendSequence {
  public:
    virtual ~BackendSequence() = default;

    // Append one token, advancing position by one on success.
    virtual void step(TokenId id) = 0;
    // Equivalent to consecutive steps. Backends may process the prompt in blocks.
    virtual void prefill(std::span<const TokenId> prompt) {
        for (const auto id : prompt) {
            step(id);
        }
    }
    // Return one host FP32 score per vocabulary entry without advancing the sequence.
    [[nodiscard]] virtual auto logits() const -> std::vector<float> = 0;
    [[nodiscard]] virtual auto position() const -> std::size_t = 0;
    // Restore the same state as a fresh sequence, including all recurrent caches.
    virtual void reset() = 0;

  private:
    // Only the runtime can associate a verified token history with a snapshot.
    friend class runtime::Turn;
    virtual auto checkpoint_interval() const noexcept -> std::size_t { return 0; }
    virtual auto restore_prefix(std::span<const TokenId>) -> std::size_t { return 0; }
    virtual void save_prefix(std::span<const TokenId>) {}
    // Reserve before merging rows so a resource failure affects only its owner.
    virtual void prepare_decode() {}
};

struct DecodeInput {
    BackendSequence& sequence;
    TokenId token;
};

// A loaded model, including any device resources shared by its sequences.
// Serialize calls and keep the backend alive while using its sequences.
class Backend {
  public:
    virtual ~Backend() = default;
    [[nodiscard]] virtual auto info() const -> BackendInfo = 0;
    // Each call creates an independent, empty sequence.
    [[nodiscard]] virtual auto create_sequence() -> std::unique_ptr<BackendSequence> = 0;

    [[nodiscard]] virtual auto cache_stats() const -> CacheStats { return {}; }
    // Drop saved prefixes and idle buffers. Active sequences remain valid.
    virtual void clear_cache() {}

    // Opt in by advertising capacity > 1. Each row advances a distinct
    // sequence of this model by one position. On failure discard all rows.
    [[nodiscard]] virtual auto decode_capacity() const noexcept -> std::size_t { return 1; }
    virtual void decode_batch(std::span<const DecodeInput> rows) {
        for (const auto& row : rows)
            row.sequence.step(row.token);
    }
};

} // namespace lumen
