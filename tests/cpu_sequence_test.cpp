#include <lumen/cpu_model.hpp>
#include <lumen/engine.hpp>

#include "cache_checks.hpp"
#include "sample_file.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace lumen::test {
namespace {

void expect_same_layer(LayerTrace a, LayerTrace b) {
    EXPECT_TRUE(std::ranges::equal(a.hidden, b.hidden));
    EXPECT_TRUE(std::ranges::equal(a.convolution, b.convolution));
    EXPECT_TRUE(std::ranges::equal(a.recurrent, b.recurrent));
    EXPECT_TRUE(std::ranges::equal(a.keys, b.keys));
    EXPECT_TRUE(std::ranges::equal(a.values, b.values));
}

// Keep the test-only layer views out of the backend-neutral Session API.
class TraceBackend final : public Backend {
  public:
    explicit TraceBackend(CpuModel& model) : model_{model} {}
    auto info() const -> BackendInfo override { return model_.info(); }
    auto create_sequence() -> std::unique_ptr<BackendSequence> override {
        auto sequence = std::make_unique<CpuSequence>(model_.start_sequence());
        latest = sequence.get();
        return sequence;
    }

    const CpuSequence* latest = nullptr; // Borrowed while this test's session holds the sequence.

  private:
    CpuModel& model_;
};

TEST(CpuSequence, EvictsLeastRecentlyUsedPrefixAndIgnoresIncompleteTails) {
    SampleFile file{Sample::deep_decoder};
    Engine engine{std::make_unique<CpuModel>(file.path(), 1,
                                             CacheOptions{.page_tokens = 2, .max_prefixes = 2})};
    GenerationOptions one;
    one.max_new_tokens = 1;
    const std::vector<TokenId> a{0, 1}, b{1, 2}, c{0, 2};
    (void)engine.generate(a, one);
    (void)engine.generate(b, one);
    EXPECT_EQ(engine.generate(a, one).reused_tokens, 2U);
    (void)engine.generate(c, one);
    EXPECT_EQ(engine.cache_stats().evictions, 1U);
    EXPECT_EQ(engine.generate(a, one).reused_tokens, 2U);
    EXPECT_EQ(engine.generate(b, one).reused_tokens, 0U);
    EXPECT_EQ(engine.generate(std::array<TokenId, 1>{0}, one).reused_tokens, 0U);
}

TEST(CpuSequence, PressureEvictsSnapshotsBeforeFailingLiveRequests) {
    SampleFile file{Sample::deep_decoder};
    const auto layout = CpuModel{file.path(), 1, {.page_tokens = 2}}.cache_stats();
    for (std::size_t slots : {1U, 2U}) {
        const auto limit = layout.slot_bytes * slots + layout.page_bytes * 2;
        Engine engine{std::make_unique<CpuModel>(file.path(), 1, CacheOptions{2, limit, 4})};
        GenerationOptions one;
        one.max_new_tokens = 1;
        const std::array<TokenId, 4> prompt{0, 1, 2, 1};
        const auto first = engine.generate(prompt, one);
        EXPECT_EQ(engine.generate(prompt, one).tokens, first.tokens);
        EXPECT_LE(engine.cache_stats().peak_bytes, limit);
        if (slots == 1)
            EXPECT_EQ(engine.cache_stats().prefixes, 0U);
        else
            EXPECT_GT(engine.cache_stats().evictions, 0U);
    }
}

TEST(CpuSequence, PrefixForksMatchColdLogits) {
    SampleFile file{Sample::deep_decoder};
    const CacheOptions cache{.page_tokens = 2, .max_prefixes = 4};
    check_prefixes(std::make_unique<CpuModel>(file.path(), 1, cache));
}

TEST(CpuSequence, FlashReusesPagedPrefixes) {
    SampleFile file{Sample::deep_decoder};
    const CacheOptions cache{.page_tokens = 2, .max_prefixes = 4};
    check_prefixes(std::make_unique<CpuModel>(file.path(), 1, cache, AttentionMode::flash));
}

TEST(CpuSequence, PrefixCancellationKeepsSharedPagesAlive) {
    SampleFile file{Sample::deep_decoder};
    const CacheOptions cache{.page_tokens = 2, .max_prefixes = 4};
    check_shared_lifetime(std::make_unique<CpuModel>(file.path(), 1, cache));
}

TEST(CpuSequence, CacheExhaustionIsLocalToTheAffectedRow) {
    SampleFile file{Sample::deep_decoder};
    const auto layout = CpuModel{file.path(), 1, {.page_tokens = 2}}.cache_stats();
    const CacheOptions cache{.page_tokens = 2,
                             .max_bytes = layout.slot_bytes * 2 + layout.page_bytes * 3};
    check_budget_isolation(std::make_unique<CpuModel>(file.path(), 1, cache));
}

TEST(CpuSequence, PagedKvMatchesSinglePageAndRecyclesSlotsAfterReset) {
    const SampleFile file{Sample::deep_decoder};
    CpuModel model{file.path(), 1, {.page_tokens = 3}};
    auto sequence = model.start_sequence();
    auto replay = CpuModel{file.path()}.start_sequence();
    for (const auto id : {0U, 1U, 2U, 2U, 0U, 1U, 0U}) {
        sequence.step(id);
        replay.step(id);
        for (std::size_t i = 0; i < sequence.layer_count(); ++i)
            expect_same_layer(sequence.layer(i), replay.layer(i));
    }
    EXPECT_EQ(model.cache_stats().used_pages, 3U);
    EXPECT_EQ(model.cache_stats().used_slots, 1U);
    sequence.reset();
    EXPECT_EQ(model.cache_stats().used_pages, 0U);
    EXPECT_EQ(model.cache_stats().used_slots, 0U);
    sequence.step(2);
    replay.reset();
    replay.step(2);
    EXPECT_EQ(sequence.logits(), replay.logits());
    EXPECT_EQ(model.cache_stats().slot_reuses, 1U);
    EXPECT_EQ(model.cache_stats().page_reuses, 1U);
    model.clear_cache();
    EXPECT_EQ(sequence.logits(), replay.logits());
    sequence.reset();
    model.clear_cache();
    EXPECT_EQ(model.cache_stats().reserved_bytes, 0U);
}

TEST(CpuSequence, RefusesGrowthBeforeModifyingRecurrentState) {
    const SampleFile file{Sample::deep_decoder};
    const auto layout = CpuModel{file.path(), 1, {.page_tokens = 2}}.cache_stats();
    CpuModel model{
        file.path(), 1, {.page_tokens = 2, .max_bytes = layout.slot_bytes + layout.page_bytes}};
    auto s = model.start_sequence();
    s.step(0);
    s.step(1);
    const auto expected = s.logits();
    EXPECT_THROW(s.step(2), CacheExhausted);
    EXPECT_EQ(s.position(), 2U);
    EXPECT_EQ(s.logits(), expected);
    s.reset();
    auto other = model.start_sequence();
    other.step(0);
    other.step(1);
    EXPECT_EQ(other.logits(), expected);
}

TEST(CpuSequence, SessionMatchesFullReplayAtEveryLayerAfterReuseAndEdits) {
    const SampleFile sample{Sample::deep_decoder};
    CpuModel model{sample.path()};
    auto backend = std::make_unique<TraceBackend>(model);
    const auto* trace = backend.get();
    Engine engine{std::move(backend)};
    auto session = engine.start_session();
    GenerationOptions options;
    options.max_new_tokens = 1; // Only the prompt is forwarded for each decision.

    const auto compare = [&](const std::vector<TokenId>& ids, std::size_t reused) {
        const auto result = session.generate(ids, options);
        EXPECT_EQ(result.reused_tokens, reused);
        ASSERT_NE(trace->latest, nullptr);
        const auto& actual = *trace->latest;
        auto replay = model.start_sequence();
        replay.prefill(ids);
        ASSERT_EQ(actual.position(), ids.size());
        ASSERT_EQ(actual.layer_count(), 8U);
        EXPECT_EQ(actual.logits(), replay.logits());
        for (std::size_t layer = 0; layer < actual.layer_count(); ++layer) {
            SCOPED_TRACE(layer);
            expect_same_layer(actual.layer(layer), replay.layer(layer));
        }
    };
    compare({0, 1, 2}, 0);
    compare({0, 1, 2, 1, 0, 2}, 3);
    compare({0, 1, 0, 1, 0, 2}, 0);
    compare({0, 1}, 0);
    compare({0, 1, 2, 0}, 2);
}

TEST(CpuSequence, ProfilingAndParallelRowsPreserveLogitsAndLayerStates) {
    const SampleFile sample{Sample::decoder};
    EXPECT_THROW((void)CpuModel(sample.path(), 0), std::invalid_argument);
    if (CpuModel::max_threads() == 1) {
        EXPECT_THROW((void)CpuModel(sample.path(), 2), std::invalid_argument);
    }
    auto reference = CpuModel{sample.path()}.start_sequence();
    auto measured = CpuModel{sample.path(), std::min(2, CpuModel::max_threads())}.start_sequence();
    CpuProfile profile;
    for (const auto id : {0U, 2U, 1U}) {
        reference.step(id);
        measured.step(id, &profile);
        EXPECT_EQ(reference.logits(), measured.logits());
        for (std::size_t i = 0; i < measured.layer_count(); ++i) {
            expect_same_layer(reference.layer(i), measured.layer(i));
        }
    }
    EXPECT_GT(profile.embedding.count(), 0);
    EXPECT_GT(profile.attention_projections.count(), 0);
    EXPECT_GT(profile.delta_net.count(), 0);
    EXPECT_GT(profile.full_attention.count(), 0);
    EXPECT_GT(profile.ffn.count(), 0);
}

TEST(CpuSequence, ReusesWeightsButSeparatesRequestState) {
    const SampleFile sample{Sample::decoder};
    CpuModel model{sample.path()};
    auto a = model.start_sequence();
    auto b = model.start_sequence();
    ASSERT_EQ(a.layer_count(), 4U);
    EXPECT_EQ(a.position(), 0U);
    a.step(0);
    EXPECT_TRUE(b.layer(0).hidden.empty());
    b.step(2);
    a.step(2);
    EXPECT_EQ(a.position(), 2U);
    EXPECT_EQ(b.position(), 1U);
    EXPECT_FALSE(std::ranges::equal(a.layer(3).hidden, b.layer(3).hidden));
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(a.layer(i).convolution.size(), 16U);
        EXPECT_EQ(a.layer(i).recurrent.size(), 8U);
        EXPECT_TRUE(a.layer(i).keys.empty());
    }
    EXPECT_EQ(a.layer(3).keys.size(), 4U);
    EXPECT_EQ(a.layer(3).values.size(), 4U);
    EXPECT_EQ(b.layer(3).keys.size(), 2U);
    EXPECT_TRUE(a.layer(3).recurrent.empty());

    a.reset();
    EXPECT_EQ(a.position(), 0U);
    EXPECT_TRUE(a.layer(0).convolution.empty());
    EXPECT_TRUE(a.layer(0).recurrent.empty());
    EXPECT_TRUE(a.layer(3).values.empty());
    a.step(2);
    for (std::size_t i = 0; i < a.layer_count(); ++i) {
        expect_same_layer(a.layer(i), b.layer(i));
    }
}

TEST(CpuSequence, ReplaysMultipleTokensAfterReset) {
    const SampleFile sample{Sample::decoder};
    CpuModel model{sample.path()};
    auto a = model.start_sequence();
    auto b = model.start_sequence();
    for (auto* sequence : {&a, &b, &a}) {
        sequence->reset();
        for (TokenId id : {0U, 1U, 2U, 0U}) {
            sequence->step(id);
        }
    }
    for (std::size_t i = 0; i < a.layer_count(); ++i) {
        expect_same_layer(a.layer(i), b.layer(i));
    }
}

TEST(CpuSequence, RejectsBadInputsWithoutAdvancing) {
    const SampleFile sample{Sample::decoder};
    auto sequence = CpuModel{sample.path()}.start_sequence();
    sequence.step(1);
    EXPECT_THROW(sequence.step(3), std::out_of_range);
    EXPECT_EQ(sequence.position(), 1U);
    EXPECT_THROW((void)sequence.layer(4), std::out_of_range);
    for (int i = 1; i < 16; ++i) {
        sequence.step(1);
    }
    EXPECT_THROW(sequence.step(1), std::length_error);
    EXPECT_EQ(sequence.position(), 16U);
    EXPECT_EQ(sequence.layer(3).keys.size(), 32U);
}

TEST(CpuSequence, FullAndPartialSequencesKeepTheirOwnDepthAndState) {
    const SampleFile sample{Sample::deep_decoder};
    CpuModel model{sample.path()};
    EXPECT_THROW((void)model.start_sequence(0), std::invalid_argument);
    auto prefix = model.start_sequence(4);
    prefix.step(0);
    auto full = model.start_sequence();
    auto later = model.start_sequence(4);
    ASSERT_EQ(full.layer_count(), 8U);
    ASSERT_EQ(prefix.layer_count(), 4U);
    ASSERT_EQ(later.layer_count(), 4U);
    EXPECT_THROW((void)full.logits(), std::logic_error);
    EXPECT_THROW((void)prefix.logits(), std::logic_error);
    full.step(0);
    later.step(0);
    for (auto* sequence : {&full, &prefix, &later}) {
        sequence->step(2);
    }
    for (std::size_t i = 0; i < prefix.layer_count(); ++i) {
        expect_same_layer(full.layer(i), prefix.layer(i));
        expect_same_layer(full.layer(i), later.layer(i));
    }
    EXPECT_EQ(full.layer(7).keys.size(), 4U);
    EXPECT_FALSE(std::ranges::equal(full.layer(7).hidden, full.layer(3).hidden));
    const auto scores = full.logits();
    full.reset();
    EXPECT_THROW((void)full.logits(), std::logic_error);
    full.step(0);
    full.step(2);
    EXPECT_EQ(full.logits(), scores);
}

TEST(CpuSequence, FinalNormAndTiedHeadLeaveTheResidualStreamIntact) {
    const SampleFile sample{Sample::numeric};
    auto sequence = CpuModel{sample.path()}.start_sequence();
    sequence.step(0);
    // Identity decoder, residual [1,-2,0.5,0], scaled numerator [0.125,7,1,0].
    const auto rms = std::sqrt(5.25F / 4.F + 1e-6F);
    const auto scores = sequence.logits();
    ASSERT_EQ(scores.size(), 3U);
    EXPECT_NEAR(scores[0], -13.375F / rms, 2e-6F);
    EXPECT_NEAR(scores[1], 7.F / rms, 2e-6F);
    EXPECT_NEAR(scores[2], 1.875F / rms, 2e-6F);
    EXPECT_EQ(sequence.logits(), scores);
    EXPECT_EQ(sequence.position(), 1U);
    EXPECT_TRUE(std::ranges::equal(sequence.layer(1).hidden, std::array{1.F, -2.F, 0.5F, 0.F}));
}
} // namespace
} // namespace lumen::test
