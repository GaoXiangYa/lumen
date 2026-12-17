#include <lumen/cpu_model.hpp>
#include <lumen/engine.hpp>

#include "sample_file.hpp"

#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace lumen::test {
namespace {
TEST(CpuBackend, AbstractSequencesResetAndMatchDirectGeneration) {
    const SampleFile file{Sample::generation};
    std::unique_ptr<Backend> backend = std::make_unique<CpuModel>(file.path());
    const auto info = backend->info();
    EXPECT_EQ(info.name, "cpu");
    EXPECT_EQ(info.max_context, 16U);
    EXPECT_EQ(info.eos_id, 261U);
    const std::array<TokenId, 1> prompt{64};
    auto a = backend->create_sequence();
    auto b = backend->create_sequence();
    a->prefill(prompt);
    b->step(66);
    EXPECT_EQ(greedy_sample(b->logits()), info.eos_id);
    const auto scores = a->logits();
    EXPECT_EQ(scores.size(), info.vocab_size);
    EXPECT_EQ(greedy_sample(scores), 65U);
    b->reset();
    EXPECT_EQ(b->position(), 0U);
    EXPECT_THROW((void)b->logits(), std::logic_error);
    b->prefill(prompt);
    EXPECT_EQ(b->logits(), scores);

    Engine injected{std::move(backend)};
    const auto result = injected.generate(prompt);
    EXPECT_EQ(result.tokens, Engine{file.path()}.generate(prompt).tokens);
    EXPECT_EQ(result.stop_reason, StopReason::eos);
}

TEST(Engine, SeededCpuSamplingMatchesCliFixture) {
    const SampleFile file{Sample::numeric};
    Engine engine{file.path()};
    GenerationOptions options;
    options.max_new_tokens = 4;
    options.sampling = {10, 2, 0.95, 42};
    const std::array<TokenId, 1> prompt{0};
    const auto sampled = engine.generate(prompt, options);
    EXPECT_EQ(sampled.tokens, (std::vector<TokenId>{2, 2, 1, 0}));
    EXPECT_EQ(sampled.stop_reason, StopReason::max_new_tokens);
    options.sampling.top_k = 1;
    const auto top_one = engine.generate(prompt, options);
    options.sampling = {};
    EXPECT_EQ(top_one.tokens, engine.generate(prompt, options).tokens);
}

TEST(Engine, ProjectsOnlyLastPromptPositionAndStopsBeforeFeedingBackEos) {
    const SampleFile file{Sample::generation};
    Engine engine{file.path()};
    GenerationOptions options;
    std::vector<std::size_t> positions;
    std::vector<TokenId> choices;
    options.on_logits = [&](auto position, auto scores) {
        positions.push_back(position);
        choices.push_back(greedy_sample(scores));
    };
    const auto result = engine.generate(std::array<TokenId, 2>{66, 64}, options);
    EXPECT_EQ(result.tokens, (std::vector<TokenId>{65, 66}));
    EXPECT_EQ(result.stop_reason, StopReason::eos);
    EXPECT_EQ(result.position, 4U);
    EXPECT_EQ(positions, (std::vector<std::size_t>{2, 3, 4}));
    EXPECT_EQ(choices, (std::vector<TokenId>{65, 66, 261}));
    const auto first_eos = engine.generate(std::array<TokenId, 1>{66});
    EXPECT_TRUE(first_eos.tokens.empty());
    EXPECT_EQ(first_eos.stop_reason, StopReason::eos);
    EXPECT_EQ(first_eos.position, 1U);
}

TEST(Engine, StreamsBeforeTheNextProjectionAndNeverEmitsEos) {
    const SampleFile file{Sample::generation};
    Engine engine{file.path()};
    GenerationOptions options;
    std::vector<TokenId> streamed;
    std::size_t decisions = 0;
    options.on_logits = [&](auto, auto) { EXPECT_EQ(streamed.size(), decisions++); };
    options.on_token = [&](TokenId id) { streamed.push_back(id); };
    const auto result = engine.generate(std::array<TokenId, 1>{64}, options);
    EXPECT_EQ(decisions, 3U);
    EXPECT_EQ(streamed, (std::vector<TokenId>{65, 66}));
    EXPECT_EQ(streamed, result.tokens);
}

TEST(Engine, CancelsBeforePrefillAndBetweenTokensWithoutLeakingState) {
    const SampleFile file{Sample::generation};
    Engine engine{file.path()};
    const std::array<TokenId, 1> prompt{64};
    GenerationOptions options;
    bool stop = true;
    options.should_stop = [&] { return stop; };
    options.on_token = [&](TokenId) { stop = true; };
    const auto before = engine.generate(prompt, options);
    EXPECT_EQ(before.stop_reason, StopReason::cancelled);
    EXPECT_EQ(before.position, 0U);
    EXPECT_TRUE(before.tokens.empty());
    stop = false;
    const auto partial = engine.generate(prompt, options);
    EXPECT_EQ(partial.stop_reason, StopReason::cancelled);
    EXPECT_EQ(partial.position, 1U);
    EXPECT_EQ(partial.tokens, (std::vector<TokenId>{65}));
    EXPECT_EQ(engine.generate(prompt).tokens, (std::vector<TokenId>{65, 66}));
}

TEST(Engine, HonorsLengthAndContextWithoutAnExtraStep) {
    const SampleFile file{Sample::numeric};
    Engine engine{file.path()};
    const std::array<TokenId, 2> prompt{1, 0};
    GenerationOptions options;
    options.max_new_tokens = 1;
    auto result = engine.generate(prompt, options);
    EXPECT_EQ(result.tokens, (std::vector<TokenId>{1}));
    EXPECT_EQ(result.position, 2U);
    EXPECT_EQ(result.stop_reason, StopReason::max_new_tokens);

    options.max_new_tokens = std::numeric_limits<std::size_t>::max();
    options.context = 5;
    result = engine.generate(prompt, options);
    EXPECT_EQ(result.tokens, (std::vector<TokenId>{1, 0, 1}));
    EXPECT_EQ(result.position, 4U);
    EXPECT_EQ(result.stop_reason, StopReason::context);

    options.context = prompt.size();
    result = engine.generate(prompt, options);
    EXPECT_TRUE(result.tokens.empty());
    EXPECT_EQ(result.stop_reason, StopReason::context);
    EXPECT_EQ(result.position, 0U);
    options.context.reset();
    options.max_new_tokens = 0;
    result = engine.generate(prompt, options);
    EXPECT_TRUE(result.tokens.empty());
    EXPECT_EQ(result.stop_reason, StopReason::max_new_tokens);
    EXPECT_EQ(result.position, 0U);
}

TEST(Engine, RejectsInvalidPromptsAndBudgetsBeforePrefill) {
    const SampleFile file{Sample::numeric};
    Engine engine{file.path()};
    const std::array<TokenId, 2> prompt{1, 0};
    EXPECT_THROW((void)engine.generate({}), std::invalid_argument);
    EXPECT_THROW((void)engine.generate(std::array<TokenId, 2>{0, 3}), std::out_of_range);
    GenerationOptions options;
    options.context = 1;
    EXPECT_THROW((void)engine.generate(prompt, options), std::length_error);
    for (const auto context : {0U, 17U}) {
        options.context = context;
        EXPECT_THROW((void)engine.generate(prompt, options), std::invalid_argument);
    }
}

TEST(Session, InterleavedCpuSessionsMatchAllFreshLogitsAndSeededDecisions) {
    const SampleFile file{Sample::deep_decoder};
    Engine engine{file.path()};
    auto a = engine.start_session();
    auto b = engine.start_session();
    GenerationOptions options;
    options.max_new_tokens = 3;
    options.sampling = {.temperature = 2, .top_p = 0.95, .seed = 42, .repeat_penalty = 1.5F};
    using Trace = std::vector<std::pair<std::size_t, std::vector<float>>>;
    const auto compare = [&](Session& session, const std::vector<TokenId>& ids,
                             std::size_t reused) {
        Trace trace;
        auto turn = options;
        turn.on_logits = [&](auto pos, auto scores) {
            trace.emplace_back(pos, std::vector<float>{scores.begin(), scores.end()});
        };
        const auto reference = engine.generate(ids, turn);
        const auto expected = std::move(trace);
        trace.clear();
        const auto result = session.generate(ids, turn);
        EXPECT_EQ(result.reused_tokens, reused);
        EXPECT_EQ(result.position, reference.position);
        EXPECT_EQ(result.stop_reason, reference.stop_reason);
        EXPECT_EQ(result.tokens, reference.tokens);
        EXPECT_EQ(trace, expected);
        auto next = ids;
        next.insert(next.end(), result.tokens.begin(), result.tokens.end());
        next.push_back(2);
        return next;
    };

    const auto next_a = compare(a, {0, 1}, 0);
    const auto next_b = compare(b, {2, 0, 1}, 0);
    options.should_stop = [] { return false; }; // Interactive, cancellable prefill path.
    const auto third_a = compare(a, next_a, 4);
    EXPECT_EQ(b.position(), 5U);
    options.context = next_b.size() + 1;
    (void)compare(b, next_b, 5);
    b.reset();
    EXPECT_EQ(b.position(), 0U);
    options.context.reset();
    (void)compare(a, third_a, 8);
    (void)compare(b, next_b, 0);
}

TEST(Engine, RepeatedRequestsHaveFreshRecurrentStateAndKv) {
    const SampleFile file{Sample::deep_decoder};
    Engine engine{file.path()};
    const std::array<TokenId, 2> prompt{2, 1};
    GenerationOptions options;
    options.max_new_tokens = 3;
    std::vector<float> trace;
    options.on_logits = [&](auto, auto scores) {
        trace.insert(trace.end(), scores.begin(), scores.end());
    };
    const auto first = engine.generate(prompt, options);
    const auto reference = trace;
    ASSERT_EQ(reference.size(), 9U);
    (void)engine.generate(std::array<TokenId, 1>{0}, options);
    trace.clear();
    EXPECT_EQ(engine.generate(prompt, options).tokens, first.tokens);
    EXPECT_EQ(trace, reference);
}
} // namespace
} // namespace lumen::test
