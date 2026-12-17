#pragma once

#include "backend.hpp"
#include "sampler.hpp"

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
    SamplingOptions sampling{};
};

struct GenerationResult {
    std::vector<TokenId> tokens; // Continuation only, excluding EOS.
    StopReason stop_reason;
    std::size_t position;
    std::size_t reused_tokens{}; // Prompt IDs already present in this session's sequence.
};

// Supply the complete prompt on every turn. Only an unchanged prefix can
// retain both attention and recurrent state. Sessions share the loaded backend.
class Session {
  public:
    ~Session();
    Session(Session&&) noexcept;
    auto operator=(Session&&) noexcept -> Session&;
    Session(const Session&) = delete;
    auto operator=(const Session&) -> Session& = delete;

    [[nodiscard]] auto generate(std::span<const TokenId> prompt,
                                const GenerationOptions& options = {}) -> GenerationResult;
    [[nodiscard]] auto position() const noexcept -> std::size_t;
    void reset();

  private:
    friend class Engine;
    Session(std::shared_ptr<Backend> backend, const BackendInfo& info);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Calls on one backend, including all sessions, must be serial.
class Engine {
  public:
    explicit Engine(std::unique_ptr<Backend> backend);
    // Convenience constructor supplied by lumen_core. Uses the CPU GGUF backend.
    explicit Engine(const std::filesystem::path& path);

    Engine(const Engine&) = delete;
    auto operator=(const Engine&) -> Engine& = delete;
    Engine(Engine&&) noexcept = default;
    auto operator=(Engine&&) noexcept -> Engine& = default;

    [[nodiscard]] auto backend_info() const noexcept -> const BackendInfo& { return info_; }

    [[nodiscard]] auto max_context() const -> std::size_t { return info_.max_context; }
    [[nodiscard]] auto start_session() const -> Session;
    // One-shot generation still uses an independent, fresh sequence.
    [[nodiscard]] auto generate(std::span<const TokenId> prompt,
                                const GenerationOptions& options = {}) -> GenerationResult;

  private:
    std::shared_ptr<Backend> backend_;
    BackendInfo info_;
};

} // namespace lumen
