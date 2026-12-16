#pragma once

#include "token.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace lumen {

// A model owns its GGUF stream. Calls on one instance must be serialized.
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

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lumen
