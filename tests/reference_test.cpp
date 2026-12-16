// Reference revisions and reproduction commands are recorded in README.md.
#include "io/weight_reader.hpp"
#include <lumen/cpu_model.hpp>
#ifdef LUMEN_TOKENIZER
#include <lumen/tokenizer.hpp>
#endif

#include <gtest/gtest.h>

#include <array>

namespace lumen::test {
namespace {
#ifdef LUMEN_TOKENIZER
TEST(Qwen35Reference, MatchesOfficialTokenizer) {
    const Tokenizer tokenizer{LUMEN_TEST_MODEL};
    // Generated with Hugging Face tokenizers 0.22.2, without a chat template.
    EXPECT_EQ(tokenizer.encode("你好，Lumen"), (std::vector<TokenId>{109266, 3709, 43, 26994}));
    EXPECT_EQ(tokenizer.encode("Hello, world!"), (std::vector<TokenId>{9419, 11, 1814, 0}));
    EXPECT_EQ(tokenizer.encode("I'm 12345\n\t🙂"),
              (std::vector<TokenId>{40, 2688, 220, 16, 17, 18, 19, 20, 198, 197, 169171}));
    EXPECT_EQ(tokenizer.encode("e\u0301 é"), (std::vector<TokenId>{933, 3825}));
    EXPECT_EQ(tokenizer.encode("   \r\n\n  "), (std::vector<TokenId>{262, 78035, 256}));
    EXPECT_EQ(tokenizer.encode("<think>hi</think>"), (std::vector<TokenId>{248068, 5834, 248069}));
    const std::string chat = "<|im_start|>user\n你好<|im_end|>\n";
    const std::vector<TokenId> ids{248045, 846, 198, 109266, 248046, 198};
    EXPECT_EQ(tokenizer.encode(chat), ids);
    EXPECT_EQ(tokenizer.decode(ids), chat);
    EXPECT_EQ(tokenizer.eos_id(), 248046U);
}
#endif

TEST(Qwen35Reference, ReadsAcrossBf16BlocksAndSeeksToF32) {
    WeightReader reader{LUMEN_TEST_MODEL};
    std::vector<float> rows(32769);
    reader.read("token_embd.weight", 0, rows);
    EXPECT_EQ(rows[16383], -0.0159912109375F);
    EXPECT_EQ(rows[16384], -0.0089111328125F);
    EXPECT_EQ(rows[32768], 0.0026702880859375F);
    const auto norm = reader.load("output_norm.weight");
    ASSERT_EQ(norm.size(), 1024U);
    EXPECT_EQ(norm[0], 0.22265625F);
    EXPECT_EQ(norm[1], 3.75F);
}

TEST(Qwen35Reference, ProjectsSelectedRealEmbeddingRows) {
    CpuModel model{LUMEN_TEST_MODEL};
    const auto row = model.embed(std::array<TokenId, 1>{0});
    ASSERT_EQ(row.size(), 1024U);
    EXPECT_EQ(row[0], 0.013671875F);
    EXPECT_EQ(row[2], -0.017822265625F);

    // Independently decoded BF16 rows, dot products accumulated in double.
    // This isolates the output head and deliberately bypasses the decoder layers.
    const auto logits = model.project(row);
    ASSERT_EQ(logits.size(), 248320U);
    EXPECT_NEAR(logits[0], 0.5231527340140616, 1e-6);
    EXPECT_NEAR(logits[1], 0.1550498566502938, 1e-6);
    EXPECT_NEAR(logits[248045], 0.015596202905726386, 1e-6);
}
} // namespace
} // namespace lumen::test
