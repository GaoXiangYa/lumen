#pragma once

#include "token.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace lumen {

class CpuSequence;

// Sequences share the model's GGUF stream. Serialize calls that use the same model.
class CpuModel {
  public:
    explicit CpuModel(const std::filesystem::path& path);
    ~CpuModel();
    CpuModel(CpuModel&&) noexcept;
    auto operator=(CpuModel&&) noexcept -> CpuModel&;
    CpuModel(const CpuModel&) = delete;
    auto operator=(const CpuModel&) -> CpuModel& = delete;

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

class CpuSequence {
  public:
    ~CpuSequence();
    CpuSequence(CpuSequence&&) noexcept;
    auto operator=(CpuSequence&&) noexcept -> CpuSequence&;
    CpuSequence(const CpuSequence&) = delete;
    auto operator=(const CpuSequence&) -> CpuSequence& = delete;

    void step(TokenId id);
    // Project the latest position on demand, without changing the residual stream
    // or caches. Requires a full sequence and at least one successful step.
    [[nodiscard]] auto logits() const -> std::vector<float>;
    void reset() noexcept;
    [[nodiscard]] auto position() const -> std::size_t;
    [[nodiscard]] auto layer_count() const -> std::size_t;
    [[nodiscard]] auto layer(std::size_t index) const -> LayerTrace;

  private:
    friend class CpuModel;
    CpuSequence(std::shared_ptr<CpuModel::Impl> model, std::size_t count);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lumen
