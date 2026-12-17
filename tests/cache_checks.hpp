#pragma once

#include <gtest/gtest.h>
#include <lumen/engine.hpp>

#include <array>
#include <utility>

namespace lumen::test {

// Run the same checks on both backends. The tiny model has alternating state
// types and a 16-token context. Its pages hold two positions in these tests.
inline void check_prefixes(std::unique_ptr<Backend> backend) {
    Engine engine{std::move(backend)};
    GenerationOptions options;
    options.max_new_tokens = 3;
    const std::vector<TokenId> base{0, 1, 2, 0};
    const std::vector<TokenId> branch{0, 1, 1, 0, 2};
    std::vector<std::vector<float>> scores;
    options.on_logits = [&](auto, auto values) {
        scores.emplace_back(values.begin(), values.end());
    };
    const auto cold = engine.generate(branch, options);
    const auto expected = scores;
    engine.clear_cache();
    scores.clear();
    const auto original = engine.generate(base, options);
    const auto original_scores = scores;
    EXPECT_EQ(original.reused_tokens, 0U);
    EXPECT_EQ(engine.cache_stats().prefixes, 2U);
    EXPECT_EQ(engine.cache_stats().used_pages, 2U);
    scores.clear();
    const auto exact = engine.generate(base, options);
    EXPECT_EQ(exact.reused_tokens, 4U);
    EXPECT_EQ(exact.tokens, original.tokens);
    EXPECT_EQ(scores, original_scores);
    scores.clear();
    const auto fork = engine.generate(branch, options);
    EXPECT_EQ(fork.reused_tokens, 2U);
    EXPECT_EQ(fork.tokens, cold.tokens);
    EXPECT_EQ(fork.stop_reason, cold.stop_reason);
    EXPECT_EQ(scores, expected);
    // Replaying the first branch must still see its own convolution and matrix.
    scores.clear();
    const auto again = engine.generate(base, options);
    EXPECT_EQ(again.reused_tokens, 4U);
    EXPECT_EQ(scores, original_scores);
    EXPECT_EQ(engine.cache_stats().used_pages, 3U);
    EXPECT_EQ(engine.cache_stats().used_slots, 3U);
    EXPECT_EQ(engine.cache_stats().hits, 3U);
    EXPECT_EQ(engine.cache_stats().reused_tokens, 10U);
    auto batch =
        engine.generate_batch(std::vector<GenerationRequest>{{base, options}, {branch, options}});
    ASSERT_EQ(batch.size(), 2U);
    EXPECT_EQ(batch[0].reused_tokens, 4U);
    EXPECT_EQ(batch[1].reused_tokens, 4U);
    EXPECT_EQ(batch[0].tokens, original.tokens);
    EXPECT_EQ(batch[1].tokens, cold.tokens);
    engine.clear_cache();
    EXPECT_EQ(engine.cache_stats().reserved_bytes, 0U);
}

inline void check_shared_lifetime(std::unique_ptr<Backend> backend) {
    Engine engine{std::move(backend), {2, 2, 1}};
    GenerationOptions opts;
    opts.max_new_tokens = 3;
    const std::vector<TokenId> ids{0, 1, 2, 0};
    const auto reference = engine.generate(ids, opts);
    const auto a = engine.submit(ids, opts), b = engine.submit(ids, opts);
    const auto first = engine.step();
    ASSERT_EQ(first.size(), 2U);
    for (const auto& out : first) {
        ASSERT_FALSE(out.error);
        ASSERT_TRUE(out.token);
        EXPECT_EQ(out.processed, 0U);
        EXPECT_EQ(out.reused_tokens, 4U);
        EXPECT_EQ(out.position, 4U);
    }
    EXPECT_EQ(engine.cache_stats().used_pages, 2U);
    EXPECT_TRUE(engine.cancel(a));
    engine.clear_cache();
    EXPECT_EQ(engine.cache_stats().prefixes, 0U);
    EXPECT_EQ(engine.cache_stats().used_slots, 1U);
    EXPECT_EQ(engine.cache_stats().used_pages, 2U);
    std::vector<TokenId> tokens{*first[1].token};
    while (engine.has_pending_requests()) {
        for (const auto& event : engine.step()) {
            ASSERT_FALSE(event.error);
            if (event.id == a) {
                EXPECT_EQ(event.stop_reason, StopReason::cancelled);
            }
            if (event.id == b && event.token)
                tokens.push_back(*event.token);
        }
    }
    EXPECT_EQ(tokens, reference.tokens);
    EXPECT_EQ(engine.cache_stats().used_pages, 0U);
    EXPECT_EQ(engine.cache_stats().used_slots, 0U);
}

inline void check_budget_isolation(std::unique_ptr<Backend> backend) {
    // Enough for two prompt pages and one new page in the decode round.
    Engine engine{std::move(backend)};
    GenerationOptions opts;
    opts.max_new_tokens = 2;
    const std::array<TokenId, 2> prompt{0, 1};
    const auto a = engine.submit(prompt, opts), b = engine.submit(prompt, opts);
    const auto first = engine.step();
    ASSERT_EQ(first.size(), 2U);
    ASSERT_FALSE(first[0].finished());
    ASSERT_FALSE(first[1].finished());
    const auto second = engine.step();
    ASSERT_EQ(second.size(), 2U);
    EXPECT_EQ(second[0].id, a);
    EXPECT_EQ(second[0].stop_reason, StopReason::max_new_tokens);
    ASSERT_TRUE(second[1].error);
    EXPECT_EQ(second[1].id, b);
    EXPECT_THROW(std::rethrow_exception(second[1].error), CacheExhausted);
    EXPECT_FALSE(engine.has_pending_requests());
    EXPECT_EQ(engine.cache_stats().used_slots, 0U);
    EXPECT_EQ(engine.cache_stats().used_pages, 0U);
    EXPECT_EQ(engine.generate(prompt, opts).tokens.size(), 2U);
}
} // namespace lumen::test
