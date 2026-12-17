#pragma once

#include "backend.hpp"
#include "sampler.hpp"

#include <cstdint>
#include <exception>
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
    std::size_t reused_tokens{}; // Reused from this session or a shared checkpoint.
};

using RequestId = std::uint64_t;

struct SchedulerOptions {
    std::size_t max_sequences = 4;
    std::size_t max_batched_tokens = 128; // Forwarded positions per round.
    std::size_t prefill_chunk = 32;       // Per request per round.
    bool batch_decode = true;             // Disable for the interleaved reference path.
};

struct GenerationRequest {
    std::vector<TokenId> prompt;
    GenerationOptions options{};
};

enum class Phase { prefill, decode };

// Each scheduled request emits one event per round, even for a partial
// prefill. A final token and its stop reason can share the same event.
struct RequestOutput {
    RequestId id{};
    Phase phase{};
    std::size_t processed{}; // Input positions consumed in this round.
    std::size_t position{};
    std::size_t reused_tokens{};     // Total prompt positions restored for this request.
    std::size_t decode_batch_size{}; // Zero for prefill or no forward pass.
    std::optional<TokenId> token;
    std::optional<StopReason> stop_reason;
    std::exception_ptr error;
    [[nodiscard]] bool finished() const noexcept { return stop_reason.has_value() || error; }
};

namespace runtime {
class Scheduler;
}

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
    explicit Engine(std::unique_ptr<Backend> backend, SchedulerOptions scheduler = {});
    // Convenience constructor supplied by lumen_core. Uses the CPU GGUF backend.
    explicit Engine(const std::filesystem::path& path, SchedulerOptions scheduler = {});

    Engine(const Engine&) = delete;
    auto operator=(const Engine&) -> Engine& = delete;
    ~Engine();
    Engine(Engine&&) noexcept;
    auto operator=(Engine&&) noexcept -> Engine&;

    // Single-threaded API. Submit and cancel between rounds, never in callbacks.
    // The engine owns prompt IDs and copies the callbacks until completion.
    [[nodiscard]] auto submit(std::span<const TokenId> prompt,
                              const GenerationOptions& options = {}) -> RequestId;
    [[nodiscard]] auto cancel(RequestId id) -> bool;
    [[nodiscard]] auto has_pending_requests() const noexcept -> bool;
    [[nodiscard]] auto step() -> std::vector<RequestOutput>;
    // Runs a separate queue, returns in input order and rethrows the first
    // execution error after draining the other requests.
    [[nodiscard]] auto
    generate_batch(std::span<const GenerationRequest> requests) -> std::vector<GenerationResult>;

    [[nodiscard]] auto backend_info() const noexcept -> const BackendInfo& { return info_; }

    [[nodiscard]] auto cache_stats() const -> CacheStats { return backend_->cache_stats(); }
    void clear_cache();

    [[nodiscard]] auto max_context() const -> std::size_t { return info_.max_context; }
    [[nodiscard]] auto start_session() const -> Session;
    // One-shot generation still uses an independent, fresh sequence.
    [[nodiscard]] auto generate(std::span<const TokenId> prompt,
                                const GenerationOptions& options = {}) -> GenerationResult;

  private:
    std::shared_ptr<Backend> backend_;
    BackendInfo info_;
    std::unique_ptr<runtime::Scheduler> scheduler_;
};

} // namespace lumen
