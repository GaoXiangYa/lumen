#pragma once

#include "request_sampler.hpp"
#include <lumen/engine.hpp>

namespace lumen::runtime {

// The session retains only tokens whose forward pass completed. The last
// prediction belongs to the turn until the next decode actually consumes it.
struct SequenceState {
    std::unique_ptr<BackendSequence> sequence;
    std::vector<TokenId> prefix;
};

// All borrowed arguments outlive the turn. Construction validates the request
// without changing an existing session or allocating a backend sequence.
class Turn {
  public:
    Turn(SequenceState& state, const BackendInfo& info, std::span<const TokenId> prompt,
         const GenerationOptions& options);

    [[nodiscard]] bool done() const { return done_; }
    [[nodiscard]] bool decoding() const { return !done_ && !result.tokens.empty(); }
    void advance(Backend& backend, std::size_t budget);
    // The scheduler may combine the forward passes between these calls.
    auto begin_decode() -> std::optional<DecodeInput>;
    void finish_decode();
    void cancel();
    GenerationResult result{};

  private:
    void prepare(Backend& backend);
    void check_position() const;
    bool cancelled();
    void sample();

    SequenceState& state_;
    const BackendInfo& info_;
    std::span<const TokenId> prompt_;
    const GenerationOptions& options_;
    RequestSampler sampler_;
    std::size_t limit_;
    bool started_ = false;
    bool done_ = false;
};

} // namespace lumen::runtime
