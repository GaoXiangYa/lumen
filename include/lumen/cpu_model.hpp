#pragma once

#include "backend.hpp"
#include "memory_plan.hpp"
#include "trace.hpp"

#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace lumen {

namespace qwen35 {
struct Definition;
}
struct ModelOptions;
class CpuSequence;

// Optional cumulative wall times for disjoint parts of step(). No clocks on the default path.
struct CpuProfile {
    using Duration = std::chrono::duration<double, std::milli>;
    Duration embedding{}, attention_projections{}, delta_net{}, full_attention{}, ffn{};
};

// Sequences share the model's GGUF stream. Serialize calls that use the same model.
class CpuModel final : public Backend {
  public:
    explicit CpuModel(const std::filesystem::path& path, int threads = 1, CacheOptions cache = {},
                      AttentionMode attention = AttentionMode::standard, MemoryOptions memory = {},
                      std::size_t score_capacity = 128);
    [[nodiscard]] static auto max_threads() noexcept -> int;
    ~CpuModel() override;
    CpuModel(CpuModel&&) noexcept;
    auto operator=(CpuModel&&) noexcept -> CpuModel&;
    CpuModel(const CpuModel&) = delete;
    auto operator=(const CpuModel&) -> CpuModel& = delete;

    [[nodiscard]] auto info() const -> BackendInfo override;
    [[nodiscard]] auto create_sequence() -> std::unique_ptr<BackendSequence> override;

    [[nodiscard]] auto cache_stats() const -> CacheStats override;
    void clear_cache() override;

    [[nodiscard]] auto layer_count() const -> std::size_t;
    [[nodiscard]] auto hidden_size() const -> std::size_t;
    [[nodiscard]] auto vocab_size() const -> std::size_t;
    [[nodiscard]] auto max_context() const -> std::size_t;
    [[nodiscard]] auto eos_id() const -> std::optional<TokenId>;

    // Row-major [ids.size(), hidden_size()]. No tokenizer or chat template involved.
    [[nodiscard]] auto embed(std::span<const TokenId> ids) -> std::vector<float>;

    // One already-normalized hidden vector -> raw logits, without softmax or sampling.
    [[nodiscard]] auto project(std::span<const float> hidden) -> std::vector<float>;

    // Run the full backbone by default. Pass a positive limit for a partial trace.
    [[nodiscard]] auto start_sequence(std::optional<std::size_t> layer_limit = {}) -> CpuSequence;

  private:
    friend class CpuSequence;
    friend struct qwen35::Definition;
    CpuModel(qwen35::Definition&& definition, const ModelOptions& options);
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

// Read-only views of one layer after the latest token. The next step or reset
// invalidates the views. Only the buffers relevant to this layer are populated.
struct LayerTrace {
    std::span<const float> hidden;
    std::span<const float> convolution, recurrent;
    std::span<const float> keys, values;
};

class CpuSequence final : public BackendSequence {
  public:
    ~CpuSequence() override;
    CpuSequence(CpuSequence&&) noexcept;
    auto operator=(CpuSequence&&) noexcept -> CpuSequence&;
    CpuSequence(const CpuSequence&) = delete;
    auto operator=(const CpuSequence&) -> CpuSequence& = delete;

    void step(TokenId id) override { step(id, nullptr); }
    void step(TokenId id, CpuProfile* profile);
    // Synchronous, CPU-only. Do not re-enter the sequence from the observer.
    // A throwing observer aborts the step and resets all sequence state.
    void trace_step(TokenId id, const TraceObserver& observer,
                    std::optional<std::size_t> layer = {});
    // Shared across the sequence's layers and steps. Excludes long-lived cache state.
    [[nodiscard]] auto workspace_bytes() const noexcept -> std::size_t;
    // Project the latest position on demand, without changing the residual stream
    // or caches. Requires a full sequence and at least one successful step.
    [[nodiscard]] auto logits() const -> std::vector<float> override;
    void reset() noexcept override;
    [[nodiscard]] auto position() const -> std::size_t override;
    [[nodiscard]] auto layer_count() const -> std::size_t;
    [[nodiscard]] auto layer(std::size_t index) const -> LayerTrace;

  private:
    friend class CpuModel;
    void step_impl(TokenId id, CpuProfile* profile, const TraceObserver* observer,
                   std::optional<std::size_t> layer);
    auto checkpoint_interval() const noexcept -> std::size_t override;
    auto restore_prefix(std::span<const TokenId> prompt) -> std::size_t override;
    void save_prefix(std::span<const TokenId> ids) override;
    CpuSequence(std::shared_ptr<CpuModel::Impl> model, std::size_t count);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lumen
