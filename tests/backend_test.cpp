// This target links only lumen::runtime. No model files or CPU implementation.
#include <lumen/engine.hpp>

#include <gtest/gtest.h>

#include <array>
#include <stdexcept>
#include <utility>

namespace lumen::test {
namespace {
struct Calls {
    int created{}, destroyed{}, prefills{};
    std::vector<TokenId> steps;
    std::vector<float> fixed_logits;
    bool short_logits = false;
    bool skip_prefill = false;
    bool fail_step = false;
};

class TestSequence final : public BackendSequence {
  public:
    explicit TestSequence(Calls& calls) : calls_{calls} {}
    ~TestSequence() override { ++calls_.destroyed; }

    void step(TokenId id) override {
        if (calls_.fail_step) {
            throw std::runtime_error("device failure");
        }
        calls_.steps.push_back(id);
        ++position_;
    }
    void prefill(std::span<const TokenId> prompt) override {
        ++calls_.prefills;
        if (!calls_.skip_prefill) {
            BackendSequence::prefill(prompt);
        }
    }
    auto logits() const -> std::vector<float> override {
        if (!calls_.fixed_logits.empty()) {
            return calls_.fixed_logits;
        }
        if (calls_.short_logits) {
            return {1.F};
        }
        // Two prompt tokens predict ID 1. Feeding it back predicts EOS (ID 2).
        return {0.F, 2.F, position_ >= 3 ? 3.F : 1.F};
    }
    auto position() const -> std::size_t override { return position_; }
    void reset() override { position_ = 0; }

  private:
    Calls& calls_;
    std::size_t position_ = 0;
};

class TestBackend final : public Backend {
  public:
    explicit TestBackend(Calls& calls) : calls_{calls} {}
    BackendInfo metadata{"test", 3, 8, 2};
    bool return_null = false;
    auto info() const -> BackendInfo override { return metadata; }
    auto create_sequence() -> std::unique_ptr<BackendSequence> override {
        ++calls_.created;
        if (return_null) {
            return nullptr;
        }
        return std::make_unique<TestSequence>(calls_);
    }

  private:
    Calls& calls_;
};

constexpr std::array<TokenId, 2> prompt{0, 1};

TEST(Backend, InjectedModelUsesBulkPrefillAndSharedGenerationPolicy) {
    Calls calls;
    Engine engine{std::make_unique<TestBackend>(calls)};
    EXPECT_EQ(engine.backend_info().name, "test");
    EXPECT_EQ(engine.max_context(), 8U);
    GenerationOptions options;
    std::vector<TokenId> stream;
    std::vector<std::size_t> positions;
    std::vector<std::vector<float>> raw_logits;
    options.on_token = [&](TokenId token) { stream.push_back(token); };
    options.on_logits = [&](auto pos, auto scores) {
        positions.push_back(pos);
        raw_logits.emplace_back(scores.begin(), scores.end());
    };
    const auto result = engine.generate(prompt, options);
    EXPECT_EQ(result.stop_reason, StopReason::eos);
    EXPECT_EQ(result.tokens, (std::vector<TokenId>{1}));
    EXPECT_EQ(stream, result.tokens);
    EXPECT_EQ(positions, (std::vector<std::size_t>{2, 3}));
    // Diagnostics include the EOS decision and must see unmodified backend scores.
    EXPECT_EQ(raw_logits, (std::vector<std::vector<float>>{{0.F, 2.F, 1.F}, {0.F, 2.F, 3.F}}));
    EXPECT_EQ(calls.steps, (std::vector<TokenId>{0, 1, 1}));
    EXPECT_EQ(calls.prefills, 1);
    EXPECT_EQ(calls.destroyed, 1);
}

TEST(Backend, DoesNotAssumeAnEosIdOrFeedBackTheLastPrediction) {
    Calls calls;
    auto backend = std::make_unique<TestBackend>(calls);
    backend->metadata.eos_id.reset();
    Engine engine{std::move(backend)};
    GenerationOptions options;
    options.max_new_tokens = 2;
    const auto result = engine.generate(prompt, options);
    EXPECT_EQ(result.tokens, (std::vector<TokenId>{1, 2}));
    EXPECT_EQ(result.stop_reason, StopReason::max_new_tokens);
    EXPECT_EQ(result.position, 3U);
    EXPECT_EQ(calls.steps, (std::vector<TokenId>{0, 1, 1}));
}

TEST(Backend, CancelsWithinPromptAndDiscardsPartialState) {
    Calls calls;
    Engine engine{std::make_unique<TestBackend>(calls)};
    GenerationOptions options;
    options.should_stop = [&] { return calls.steps.size() == 1; };
    const auto partial = engine.generate(prompt, options);
    EXPECT_EQ(partial.position, 1U);
    EXPECT_EQ(partial.stop_reason, StopReason::cancelled);
    EXPECT_TRUE(partial.tokens.empty());
    EXPECT_EQ(calls.prefills, 0);
    EXPECT_EQ(calls.destroyed, 1);
    EXPECT_EQ(engine.generate(prompt).tokens, (std::vector<TokenId>{1}));
    EXPECT_EQ(calls.created, 2);
}

TEST(Backend, ValidatesRequestsBeforeAllocatingASequence) {
    Calls calls;
    Engine engine{std::make_unique<TestBackend>(calls)};
    EXPECT_THROW((void)engine.generate(std::array<TokenId, 1>{3}), std::out_of_range);
    GenerationOptions options;
    options.context = 9;
    EXPECT_THROW((void)engine.generate(prompt, options), std::invalid_argument);
    options.context = prompt.size();
    EXPECT_EQ(engine.generate(prompt, options).stop_reason, StopReason::context);
    EXPECT_EQ(calls.created, 0);
}

TEST(Backend, ReplaysSeededRequestsAfterInterleavingAndCancellation) {
    Calls calls;
    calls.fixed_logits = {0.F, 0.F, 0.F};
    auto backend = std::make_unique<TestBackend>(calls);
    backend->metadata.eos_id.reset();
    Engine engine{std::move(backend)};
    GenerationOptions options;
    options.sampling = {1, 0, 1, 42};
    options.max_new_tokens = 6;
    // Equal thirds and seed 42 draw 0.755..., 0.639..., 0.752..., ...
    const std::vector<TokenId> expected{2, 1, 2, 0, 2, 0};
    EXPECT_EQ(engine.generate(prompt, options).tokens, expected);
    auto other = options;
    other.sampling.seed = 0;
    EXPECT_NE(engine.generate(prompt, other).tokens, expected);
    EXPECT_EQ(engine.generate(prompt).tokens, (std::vector<TokenId>(6, 0)));

    std::vector<TokenId> emitted;
    auto cancelled = options;
    cancelled.should_stop = [&] { return emitted.size() == 2; };
    cancelled.on_token = [&](TokenId id) { emitted.push_back(id); };
    const auto partial = engine.generate(prompt, cancelled);
    EXPECT_EQ(partial.stop_reason, StopReason::cancelled);
    EXPECT_EQ(partial.tokens, (std::vector<TokenId>{2, 1}));
    EXPECT_EQ(emitted, partial.tokens);
    EXPECT_EQ(engine.generate(prompt, options).tokens, expected);
}

TEST(Backend, StochasticEosIsObservedButNeverEmittedOrFedBack) {
    Calls calls;
    calls.fixed_logits = {0.F, 0.F, 0.F};
    Engine engine{std::make_unique<TestBackend>(calls)};
    GenerationOptions options;
    options.sampling = {1, 0, 1, 42};
    int decisions = 0;
    options.on_logits = [&](auto position, auto scores) {
        ++decisions;
        EXPECT_EQ(position, prompt.size());
        EXPECT_EQ(std::vector<float>(scores.begin(), scores.end()), (std::vector<float>{0, 0, 0}));
    };
    options.on_token = [](TokenId) { FAIL() << "EOS must not be emitted"; };
    const auto result = engine.generate(prompt, options);
    EXPECT_TRUE(result.tokens.empty());
    EXPECT_EQ(result.stop_reason, StopReason::eos);
    EXPECT_EQ(decisions, 1);
    EXPECT_EQ(calls.steps, (std::vector<TokenId>{0, 1}));
}

TEST(Backend, RepeatWindowRollsFromPromptIntoGenerationAndResetsPerRequest) {
    Calls calls;
    calls.fixed_logits = {4.F, 3.F, 2.5F};
    auto backend = std::make_unique<TestBackend>(calls);
    backend->metadata.eos_id.reset();
    Engine engine{std::move(backend)};
    GenerationOptions options;
    options.max_new_tokens = 5;
    options.sampling = {.repeat_penalty = 2, .repeat_last_n = 2};
    options.on_logits = [&](auto, auto scores) {
        EXPECT_EQ(std::vector<float>(scores.begin(), scores.end()), calls.fixed_logits);
    };
    const std::vector<TokenId> rotating{2, 0, 1, 2, 0};
    EXPECT_EQ(engine.generate(prompt, options).tokens, rotating);
    options.sampling.repeat_last_n = 0;
    EXPECT_EQ(engine.generate(prompt, options).tokens, (std::vector<TokenId>{2, 0, 0, 0, 0}));
    options.sampling.repeat_last_n = 2;
    options.sampling.temperature = 1;
    options.sampling.min_p = 1;
    options.sampling.seed = 42;
    EXPECT_EQ(engine.generate(prompt, options).tokens, rotating);
}

TEST(Backend, ValidatesSamplingEvenWithoutGenerationBudget) {
    Calls calls;
    Engine engine{std::make_unique<TestBackend>(calls)};
    GenerationOptions options;
    options.sampling.top_p = 0;
    EXPECT_THROW((void)engine.generate(prompt, options), std::invalid_argument);
    options.max_new_tokens = 0;
    EXPECT_THROW((void)engine.generate(prompt, options), std::invalid_argument);
    EXPECT_EQ(calls.created, 0);
}

TEST(Backend, RejectsInvalidMetadataAndMissingSequences) {
    Calls calls;
    EXPECT_THROW((void)Engine{std::unique_ptr<Backend>{}}, std::invalid_argument);
    for (const auto& info : {BackendInfo{"test", 0, 8, {}}, BackendInfo{"test", 3, 0, {}},
                             BackendInfo{"test", 3, 8, 3}, BackendInfo{"", 3, 8, 2}}) {
        auto backend = std::make_unique<TestBackend>(calls);
        backend->metadata = info;
        EXPECT_THROW((void)Engine{std::move(backend)}, std::invalid_argument);
    }
    auto backend = std::make_unique<TestBackend>(calls);
    backend->return_null = true;
    Engine engine{std::move(backend)};
    EXPECT_THROW((void)engine.generate(prompt), std::runtime_error);
}

TEST(Backend, RejectsBrokenContractsAndReleasesSequencesOnFailure) {
    Calls calls;
    Engine engine{std::make_unique<TestBackend>(calls)};
    calls.short_logits = true;
    EXPECT_THROW((void)engine.generate(prompt), std::runtime_error);
    calls.short_logits = false;
    calls.skip_prefill = true;
    EXPECT_THROW((void)engine.generate(prompt), std::runtime_error);
    calls.skip_prefill = false;
    calls.fail_step = true;
    EXPECT_THROW((void)engine.generate(prompt), std::runtime_error);
    EXPECT_EQ(calls.destroyed, 3);
    calls.fail_step = false;
    EXPECT_EQ(engine.generate(prompt).stop_reason, StopReason::eos);
}
} // namespace
} // namespace lumen::test
