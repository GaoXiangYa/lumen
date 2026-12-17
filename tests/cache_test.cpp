#include "core/tensor.hpp"
#include "models/qwen35/cache.hpp"
#include <gtest/gtest.h>

namespace lumen::qwen35 {
namespace {
struct Slot {
    explicit Slot(const ModelConfig&) {}
};
using Pool = CachePool<Tensor<float>, Slot>;

auto config() -> ModelConfig {
    ModelConfig c{};
    c.max_context = 16;
    c.kv_heads = 2;
    c.head_dim = 4;
    c.hidden = 4;
    c.value_heads = c.key_heads = 1;
    c.state_dim = 2;
    c.conv_kernel = 3;
    c.layers = {LayerKind::delta_net, LayerKind::full_attention, LayerKind::full_attention};
    return c;
}

TEST(CachePool, CountsAllLayersAndRecyclesOnlyAfterLastOwner) {
    const auto c = config();
    Pool pool{c, {.page_tokens = 3}};
    EXPECT_EQ(pool.layout.page_bytes, 3 * 2 * 2 * 2 * 4 * 4U);
    EXPECT_EQ(pool.layout.slot_bytes, (4 + 12 + 12) * 4U);
    Pool::Pages a;
    pool.reserve(a, 6);
    auto b = a;
    a.clear();
    pool.reserve(a, 1);
    EXPECT_NE(a.front(), b.front());
    EXPECT_EQ(pool.stats().used_pages, 3U);
    b.clear();
    pool.reserve(a, 7);
    EXPECT_EQ(pool.stats().page_reuses, 2U);
    auto first = pool.slot(c);
    first.reset();
    auto second = pool.slot(c);
    EXPECT_EQ(pool.stats().slot_reuses, 1U);
    EXPECT_EQ(pool.stats().used_slots, 1U);
}

TEST(CachePool, RollsBackFailedGrowthAndTrimsIdleStorageAcrossPoolTypes) {
    const auto c = config();
    EXPECT_THROW((void)(Pool{c, {.page_tokens = 0}}), std::invalid_argument);
    Pool pool{c, {.page_tokens = 1, .max_bytes = 256}};
    Pool::Pages a;
    pool.reserve(a, 1);
    const auto saved = a.front();
    EXPECT_THROW(pool.reserve(a, 3), CacheExhausted);
    ASSERT_EQ(a.size(), 1U);
    EXPECT_EQ(a.front(), saved);
    auto slot = pool.slot(c);
    EXPECT_EQ(pool.stats().used_pages, 1U);
    EXPECT_EQ(pool.stats().peak_bytes, 256U);
    EXPECT_LE(pool.stats().reserved_bytes, 256U);
    pool.trim();
    EXPECT_THROW((void)pool.slot(c), CacheExhausted);
}
} // namespace
} // namespace lumen::qwen35
