#pragma once

#include "token.hpp"

#include <filesystem>
#include <memory>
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

    // Row-major [ids.size(), hidden_size()]. No tokenizer or chat template involved.
    [[nodiscard]] auto embed(std::span<const TokenId> ids) -> std::vector<float>;

    // One already-normalized hidden vector -> raw logits, without softmax or sampling.
    [[nodiscard]] auto project(std::span<const float> hidden) -> std::vector<float>;

    // M2 runs the first four decoder layers, or all layers of a smaller test model.
    [[nodiscard]] auto start_sequence() -> CpuSequence;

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
    void reset() noexcept;
    [[nodiscard]] auto position() const -> std::size_t;
    [[nodiscard]] auto layer_count() const -> std::size_t;
    [[nodiscard]] auto layer(std::size_t index) const -> LayerTrace;

  private:
    friend class CpuModel;
    explicit CpuSequence(std::shared_ptr<CpuModel::Impl> model);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lumen
