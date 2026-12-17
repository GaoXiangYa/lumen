// This target links only lumen::runtime. No model files or CPU implementation.
#include "runtime/turn.hpp"
#include <lumen/engine.hpp>

#include <gtest/gtest.h>

#include <array>
#include <stdexcept>
#include <utility>

namespace lumen::test {
namespace {
struct Calls {
    int created{}, destroyed{}, prefills{}, resets{};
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
    void reset() override {
        ++calls_.resets;
        position_ = 0;
    }

  private:
    Calls& calls_;
    std::size_t position_ = 0;
};

class TestBackend final : public Backend {
  public:
    explicit TestBackend(Calls& calls) : calls_{calls} {}
    BackendInfo metadata{"test", 3, 8, 2};
    bool return_null = false;
    std::size_t capacity = 1;
    bool fail_batch = false;
    auto decode_capacity() const noexcept -> std::size_t override { return capacity; }
    void decode_batch(std::span<const DecodeInput> rows) override {
        if (fail_batch) {
            rows.front().sequence.step(rows.front().token);
            throw std::runtime_error("partial batch");
        }
        Backend::decode_batch(rows);
    }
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

TEST(Scheduler, DiscardsAPartialDeviceBatchAndCompletesTheUnaffectedTail) {
    Calls calls;
    auto model = std::make_unique<TestBackend>(calls);
    model->capacity = 2;
    model->fail_batch = true;
    Engine engine{std::move(model)};
    for (int i = 0; i < 3; ++i)
        (void)engine.submit(prompt);
    EXPECT_EQ(engine.step().size(), 3U);
    const auto last = engine.step();
    ASSERT_EQ(last.size(), 3U);
    EXPECT_TRUE(last[0].error);
    EXPECT_TRUE(last[1].error);
    EXPECT_EQ(last[2].decode_batch_size, 1U);
    EXPECT_EQ(last[2].stop_reason, StopReason::eos);
    EXPECT_EQ(calls.destroyed, 3);
    EXPECT_FALSE(engine.has_pending_requests());
}

TEST(Scheduler, CancellingOneDecodeBeforeBatchingPreservesOtherRows) {
    Calls calls;
    auto model = std::make_unique<TestBackend>(calls);
    model->capacity = 4;
    Engine engine{std::move(model)};
    bool stop = false;
    GenerationOptions options;
    options.should_stop = [&] { return stop; };
    (void)engine.submit(prompt);
    (void)engine.submit(prompt, options);
    (void)engine.submit(prompt);
    EXPECT_EQ(engine.step().size(), 3U);
    stop = true;
    const auto last = engine.step();
    ASSERT_EQ(last.size(), 3U);
    EXPECT_EQ(last[0].decode_batch_size, 2U);
    EXPECT_EQ(last[1].stop_reason, StopReason::cancelled);
    EXPECT_EQ(last[1].processed, 0U);
    EXPECT_FALSE(last[1].token);
    EXPECT_EQ(last[2].decode_batch_size, 2U);
    EXPECT_EQ(calls.steps.size(), 8U);
}

TEST(Scheduler, AdmitsShortPromptsAndReusesFreedSlotsWithoutAllocatingForWaiters) {
    Calls calls;
    calls.fixed_logits = {0, 1, 0};
    auto backend = std::make_unique<TestBackend>(calls);
    backend->metadata.max_context = 32;
    Engine engine{std::move(backend), {2, 4, 3}};
    GenerationOptions one;
    one.max_new_tokens = 1;
    const auto a = engine.submit(std::vector<TokenId>(12, 0));
    const auto b = engine.submit(std::array<TokenId, 1>{1}, one);
    const auto c = engine.submit(prompt);
    const auto d = engine.submit(prompt);
    EXPECT_EQ(calls.created, 0);
    const auto first = engine.step();
    ASSERT_EQ(first.size(), 2U);
    EXPECT_EQ(first[0].id, a);
    EXPECT_EQ(first[0].processed, 3U);
    EXPECT_FALSE(first[0].token);
    EXPECT_EQ(first[1].id, b);
    EXPECT_EQ(first[1].processed, 1U);
    EXPECT_EQ(first[1].token, 1U);
    EXPECT_TRUE(first[1].finished());
    EXPECT_EQ(calls.created, 2);
    EXPECT_EQ(calls.destroyed, 1);
    EXPECT_TRUE(engine.cancel(d));
    const auto second = engine.step();
    ASSERT_EQ(second.size(), 3U);
    EXPECT_EQ(second[0].id, d);
    EXPECT_EQ(second[0].stop_reason, StopReason::cancelled);
    EXPECT_EQ(second[1].position, 6U);
    EXPECT_EQ(second[2].id, c);
    EXPECT_EQ(second[2].position, 1U);
    EXPECT_TRUE(engine.cancel(a));
    EXPECT_EQ(calls.destroyed, 2);
    const auto third = engine.step();
    ASSERT_EQ(third.size(), 2U);
    EXPECT_EQ(third[0].position, 6U);
    EXPECT_EQ(third[1].token, 1U);
    EXPECT_EQ(calls.created, 3);
    EXPECT_TRUE(engine.cancel(c));
    const auto last = engine.step();
    ASSERT_EQ(last.size(), 1U);
    EXPECT_EQ(last[0].phase, Phase::decode);
    EXPECT_FALSE(engine.has_pending_requests());
    EXPECT_EQ(calls.created, calls.destroyed);
}

TEST(Scheduler, RotatesWhenBudgetIsSmallerThanActiveCount) {
    Calls calls;
    calls.fixed_logits = {1, 0, 0};
    Engine engine{std::make_unique<TestBackend>(calls), {3, 1, 4}};
    const auto a = engine.submit(prompt);
    const auto b = engine.submit(std::array<TokenId, 1>{0});
    const auto c = engine.submit(prompt);
    for (auto id : {a, b, c, a, b, c}) {
        const auto round = engine.step();
        ASSERT_EQ(round.size(), 1U);
        EXPECT_EQ(round[0].id, id);
        EXPECT_EQ(round[0].processed, 1U);
    }
    while (engine.has_pending_requests())
        EXPECT_EQ(engine.step().size(), 1U);
}

TEST(Scheduler, RejectsZeroLimitsAndSkipsEmptyBudgetsEvenWhenFull) {
    Calls calls;
    for (const auto limits :
         {SchedulerOptions{0, 1, 1}, SchedulerOptions{1, 0, 1}, SchedulerOptions{1, 1, 0}})
        EXPECT_THROW((void)(Engine{std::make_unique<TestBackend>(calls), limits}),
                     std::invalid_argument);
    Engine engine{std::make_unique<TestBackend>(calls), {1, 1, 1}};
    (void)engine.submit(prompt);
    GenerationOptions zero;
    zero.context = 2;
    const auto empty = engine.submit(prompt, zero);
    const auto events = engine.step();
    ASSERT_EQ(events.size(), 2U);
    EXPECT_EQ(events[0].id, empty);
    EXPECT_EQ(events[0].stop_reason, StopReason::context);
    EXPECT_EQ(calls.created, 1);
}
TEST(EngineQueue, OwnsInputsAndReturnsAUniqueFinalEventAfterMoving) {
    Calls calls;
    Engine original{std::make_unique<TestBackend>(calls)};
    const auto a = original.submit(std::array<TokenId, 1>{0});
    const auto b = original.submit(prompt);
    Engine engine{std::move(original)};
    auto events = engine.step();
    ASSERT_EQ(events.size(), 2U);
    EXPECT_EQ(events[0].id, a);
    EXPECT_EQ(events[0].position, 1U);
    EXPECT_EQ(events[1].id, b);
    EXPECT_EQ(events[1].token, 1U);
    EXPECT_TRUE(engine.cancel(a));
    EXPECT_FALSE(engine.cancel(a));
    events = engine.step();
    ASSERT_EQ(events.size(), 2U);
    EXPECT_EQ(events[0].stop_reason, StopReason::cancelled);
    EXPECT_EQ(events[0].processed, 0U);
    EXPECT_EQ(events[1].phase, Phase::decode);
    EXPECT_EQ(events[1].stop_reason, StopReason::eos);
    EXPECT_FALSE(events[1].token);
    EXPECT_FALSE(engine.has_pending_requests());
    EXPECT_FALSE(engine.cancel(b));
    EXPECT_TRUE(engine.step().empty());
    EXPECT_EQ(calls.destroyed, 2);
}

TEST(EngineQueue, BatchPreservesInputOrderSeedsAndAnUnrelatedQueue) {
    Calls calls;
    auto backend = std::make_unique<TestBackend>(calls);
    backend->metadata.eos_id.reset();
    calls.fixed_logits = {0, 0, 0};
    Engine engine{std::move(backend)};
    const auto pending = engine.submit(prompt);
    std::vector<GenerationRequest> requests{{{0}}, {{1, 2}}, {{0, 1}}};
    for (std::size_t i = 0; i < requests.size(); ++i) {
        requests[i].options.sampling = {1, 0, 1, i};
        requests[i].options.max_new_tokens = 6 - 3 * i;
    }
    const auto results = engine.generate_batch(requests);
    ASSERT_EQ(results.size(), requests.size());
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto expected = engine.generate(requests[i].prompt, requests[i].options);
        EXPECT_EQ(results[i].tokens, expected.tokens);
        EXPECT_EQ(results[i].position, expected.position);
        EXPECT_EQ(results[i].stop_reason, expected.stop_reason);
    }
    EXPECT_TRUE(engine.cancel(pending));
    EXPECT_EQ(engine.step().at(0).stop_reason, StopReason::cancelled);
    EXPECT_TRUE(engine.generate_batch({}).empty());
}

TEST(EngineQueue, BlockingCallbacksCannotDriveThePublicQueueAndFailuresDrainTheBatch) {
    Calls calls;
    Engine engine{std::make_unique<TestBackend>(calls)};
    const auto pending = engine.submit(prompt);
    std::vector<GenerationRequest> requests{{{0, 1}}, {{1}}};
    requests[0].options.on_token = [&](TokenId) {
        EXPECT_THROW((void)engine.cancel(pending), std::logic_error);
        EXPECT_THROW((void)engine.step(), std::logic_error);
        EXPECT_THROW((void)engine.generate(prompt), std::logic_error);
        throw std::runtime_error("stream closed");
    };
    std::vector<TokenId> other;
    requests[1].options.on_token = [&](TokenId id) { other.push_back(id); };
    EXPECT_THROW((void)engine.generate_batch(requests), std::runtime_error);
    EXPECT_EQ(other, (std::vector<TokenId>{1, 1}));
    EXPECT_EQ(calls.created, 2);
    EXPECT_EQ(calls.destroyed, 2);
    EXPECT_TRUE(engine.cancel(pending));
    EXPECT_EQ(engine.step().size(), 1U);
    EXPECT_FALSE(engine.has_pending_requests());
}

TEST(EngineQueue, ValidationAndCallbackFailureDoNotPoisonOtherRequests) {
    Calls calls;
    Engine engine{std::make_unique<TestBackend>(calls)};
    GenerationOptions fail;
    fail.on_token = [&](TokenId) {
        EXPECT_THROW((void)engine.step(), std::logic_error);
        EXPECT_THROW((void)engine.submit(prompt), std::logic_error);
        throw std::runtime_error("bad callback");
    };
    EXPECT_THROW((void)engine.submit({}), std::invalid_argument);
    const auto a = engine.submit(prompt, fail);
    const auto b = engine.submit(prompt);
    const auto events = engine.step();
    ASSERT_EQ(events.size(), 2U);
    EXPECT_EQ(events[0].id, a);
    ASSERT_TRUE(events[0].error);
    EXPECT_THROW(std::rethrow_exception(events[0].error), std::runtime_error);
    EXPECT_EQ(events[1].id, b);
    EXPECT_EQ(events[1].token, 1U);
    EXPECT_EQ(engine.step().at(0).stop_reason, StopReason::eos);
    EXPECT_EQ(calls.created, calls.destroyed);
}

TEST(Turn, PausesAtPromptBoundariesAndOnlyFeedsBackPendingPredictions) {
    Calls calls;
    TestBackend backend{calls};
    runtime::SequenceState state;
    GenerationOptions options;
    runtime::Turn turn{state, backend.metadata, prompt, options};
    turn.advance(backend, 0);
    EXPECT_EQ(calls.created, 0);
    turn.advance(backend, 1);
    EXPECT_EQ(turn.result.position, 1U);
    EXPECT_TRUE(turn.result.tokens.empty());
    turn.advance(backend, 1);
    ASSERT_TRUE(turn.decoding());
    EXPECT_EQ(turn.result.tokens, (std::vector<TokenId>{1}));
    EXPECT_EQ(state.prefix.size(), 2U);
    turn.advance(backend, 4);
    EXPECT_TRUE(turn.done());
    EXPECT_EQ(turn.result.stop_reason, StopReason::eos);
    turn.advance(backend, 1);
    EXPECT_EQ(calls.steps, (std::vector<TokenId>{0, 1, 1}));
    EXPECT_EQ(calls.prefills, 2);
}

TEST(Session, ReusesOnlyForwardedTokensAndSkipsEmptyPrefills) {
    Calls calls;
    auto session = Engine{std::make_unique<TestBackend>(calls)}.start_session();
    GenerationOptions options;
    options.max_new_tokens = 1;
    const auto first = session.generate(prompt, options);
    ASSERT_EQ(first.tokens, (std::vector<TokenId>{1}));
    EXPECT_EQ(first.reused_tokens, 0U);
    EXPECT_EQ(session.position(), 2U);
    EXPECT_EQ(session.generate(prompt, options).reused_tokens, 2U);
    EXPECT_EQ(calls.prefills, 1);

    // The last sampled ID was never stepped. The new prompt must supply it.
    const std::array<TokenId, 4> next{0, 1, first.tokens.back(), 0};
    const auto second = session.generate(next);
    EXPECT_EQ(second.reused_tokens, 2U);
    EXPECT_EQ(second.stop_reason, StopReason::eos);
    EXPECT_EQ(session.position(), 4U);
    EXPECT_EQ(calls.steps, (std::vector<TokenId>{0, 1, 1, 0}));
    EXPECT_EQ(calls.prefills, 2);
    EXPECT_EQ(calls.created, 1);
    EXPECT_EQ(calls.resets, 0);
}

TEST(Session, ReplaysShortenedOrEditedPromptsAndClearsExplicitly) {
    Calls calls;
    Engine engine{std::make_unique<TestBackend>(calls)};
    auto session = engine.start_session();
    const auto first = session.generate(prompt);
    EXPECT_EQ(first.position, 3U);
    EXPECT_EQ(first.stop_reason, StopReason::eos);
    // The EOS decision itself did not advance the sequence.
    const std::array<TokenId, 4> next{0, 1, 1, 2};
    EXPECT_EQ(session.generate(next).reused_tokens, 3U);
    EXPECT_EQ(calls.steps, (std::vector<TokenId>{0, 1, 1, 2}));
    calls.steps.clear();
    EXPECT_EQ(session.generate(std::array<TokenId, 4>{0, 1, 0, 2}).reused_tokens, 0U);
    EXPECT_EQ(calls.steps, (std::vector<TokenId>{0, 1, 0, 2}));
    EXPECT_EQ(session.generate(prompt).reused_tokens, 0U);
    EXPECT_EQ(calls.resets, 2);
    session.reset();
    EXPECT_EQ(session.position(), 0U);
    EXPECT_EQ(calls.destroyed, 1);
    EXPECT_EQ(session.generate(next).reused_tokens, 0U);
    EXPECT_EQ(calls.created, 2);
}

TEST(Session, InvalidOrEmptyBudgetRequestsPreserveThePriorPrefix) {
    Calls calls;
    Engine engine{std::make_unique<TestBackend>(calls)};
    auto session = engine.start_session();
    (void)session.generate(prompt);
    GenerationOptions options;
    options.context = 1;
    EXPECT_THROW((void)session.generate(prompt, options), std::length_error);
    EXPECT_THROW((void)session.generate(std::array<TokenId, 1>{3}), std::out_of_range);
    options.context = 2;
    const auto full = session.generate(prompt, options);
    EXPECT_EQ(full.stop_reason, StopReason::context);
    EXPECT_EQ(full.position, 0U);
    options.context.reset();
    options.max_new_tokens = 0;
    EXPECT_EQ(session.generate(prompt, options).stop_reason, StopReason::max_new_tokens);
    options.sampling.top_p = 0;
    EXPECT_THROW((void)session.generate(prompt, options), std::invalid_argument);
    EXPECT_EQ(session.position(), 3U);
    EXPECT_EQ(session.generate(std::array<TokenId, 3>{0, 1, 1}).reused_tokens, 3U);
    EXPECT_EQ(calls.steps.size(), 3U);
}

TEST(Session, CancelsDuringSuffixAndDecodeThenReplaysOnRetry) {
    Calls calls;
    calls.fixed_logits = {0.F, 1.F, 0.F};
    Engine engine{std::make_unique<TestBackend>(calls)};
    auto session = engine.start_session();
    GenerationOptions options;
    options.max_new_tokens = 1;
    (void)session.generate(prompt, options);
    const std::array<TokenId, 4> next{0, 1, 1, 0};
    options.should_stop = [&] { return calls.steps.size() == 3; };
    const auto partial = session.generate(next, options);
    EXPECT_EQ(partial.reused_tokens, 2U);
    EXPECT_EQ(partial.position, 3U);
    EXPECT_EQ(partial.stop_reason, StopReason::cancelled);
    EXPECT_EQ(session.position(), 0U);
    EXPECT_EQ(calls.destroyed, 1);

    options.max_new_tokens = 3;
    bool stop = false;
    options.should_stop = [&] { return stop; };
    options.on_token = [&](TokenId) { stop = true; };
    const auto cancelled = session.generate(next, options);
    EXPECT_EQ(cancelled.tokens, (std::vector<TokenId>{1}));
    EXPECT_EQ(cancelled.stop_reason, StopReason::cancelled);
    EXPECT_EQ(session.position(), 0U);
    EXPECT_EQ(calls.destroyed, 2);
    const auto retry = session.generate(next);
    EXPECT_EQ(retry.reused_tokens, 0U);
    EXPECT_EQ(retry.tokens, engine.generate(next).tokens);
}

TEST(Session, DiscardsFailedTurnsAndRejectsReentrantCallbacks) {
    Calls calls;
    Engine engine{std::make_unique<TestBackend>(calls)};
    auto session = engine.start_session();
    (void)session.generate(prompt);
    calls.fail_step = true;
    const std::array<TokenId, 4> next{0, 1, 1, 0};
    EXPECT_THROW((void)session.generate(next), std::runtime_error);
    EXPECT_EQ(session.position(), 0U);
    calls.fail_step = false;
    GenerationOptions options;
    options.on_token = [&](TokenId) {
        EXPECT_THROW(session.reset(), std::logic_error);
        EXPECT_THROW((void)session.generate(prompt), std::logic_error);
        throw std::runtime_error("stream failed");
    };
    EXPECT_THROW((void)session.generate(prompt, options), std::runtime_error);
    EXPECT_EQ(calls.destroyed, 2);
    EXPECT_EQ(session.position(), 0U);
    EXPECT_EQ(session.generate(next).reused_tokens, 0U);
    EXPECT_EQ(calls.created, 3);
}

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
