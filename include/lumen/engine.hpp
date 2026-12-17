#pragma once

#include "backend.hpp"

#include <filesystem>
#include <functional>

namespace lumen {

enum class StopReason { eos, max_new_tokens, context, cancelled };

struct GenerationOptions {
    std::size_t max_new_tokens = 32;
    // Prompt plus generated IDs. Defaults to the model's context limit.
    std::optional<std::size_t> context;
    // Called once per sampling decision (including EOS). The scores are
    // borrowed for the duration of the call. Position counts completed steps.
    std::function<void(std::size_t position, std::span<const float> logits)> on_logits;
    // Synchronous, once per emitted token, before the next forward pass. Never includes EOS.
    std::function<void(TokenId)> on_token;
    // Polled between steps, including prefill. Cancellation returns any tokens already emitted.
    std::function<bool()> should_stop;
};

struct GenerationResult {
    std::vector<TokenId> tokens; // Continuation only, excluding EOS.
    StopReason stop_reason;
    std::size_t position;
};

// Scores must be finite. Equal maxima prefer the lowest token ID.
[[nodiscard]] auto greedy_sample(std::span<const float> logits) -> TokenId;

// One fresh sequence per request. Calls share model weights and must be serial.
class Engine {
  public:
    explicit Engine(std::unique_ptr<Backend> backend);
    // Convenience constructor supplied by lumen_core. Uses the CPU GGUF backend.
    explicit Engine(const std::filesystem::path& path);

    [[nodiscard]] auto backend_info() const noexcept -> const BackendInfo& { return info_; }

    [[nodiscard]] auto max_context() const -> std::size_t { return info_.max_context; }
    [[nodiscard]] auto generate(std::span<const TokenId> prompt,
                                const GenerationOptions& options = {}) -> GenerationResult;

  private:
    std::unique_ptr<Backend> backend_;
    BackendInfo info_;
};

} // namespace lumen
