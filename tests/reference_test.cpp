// Reference revisions and reproduction commands are recorded in README.md.
#include "io/weight_reader.hpp"
#include <lumen/cpu_model.hpp>
#ifdef LUMEN_TOKENIZER
#include <lumen/tokenizer.hpp>
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>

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

auto norm(std::span<const float> values) -> double {
    double squares = 0;
    for (double value : values) {
        squares += value * value;
    }
    return std::sqrt(squares);
}

TEST(Qwen35Reference, FourTokenDecoderTraceAndReset) {
    // Independent FP64 reference, in [token, layer] order. For a linear layer
    // compare convolution and recurrent state; for full attention compare K and V.
    struct Expected {
        double first, hidden_norm, state_a_norm, state_b_norm;
    };
    constexpr std::array<TokenId, 4> ids{109266, 3709, 43, 26994};
    constexpr std::array<Expected, 16> expected{{
        {0.1619681993, 1.696271045, 96.12626568, 1.571386296},
        {-0.1040830305, 1.932150744, 105.2493678, 1.548232237},
        {-0.6483165983, 2.069395088, 123.14581, 2.48614246},
        {0.1270940939, 2.901502801, 32.48093574, 14.73097432},
        {-0.3835177254, 0.882990613, 148.6146865, 2.873479027},
        {-0.4575041128, 1.387123901, 136.496441, 4.340390655},
        {-0.325462224, 1.659531823, 152.3988585, 4.154328757},
        {-0.6342267346, 1.745350927, 45.33671638, 21.53509579},
        {-0.656485558, 1.147638978, 179.7856319, 3.949051791},
        {-0.8500900915, 1.468826736, 156.0364186, 4.96151663},
        {-0.8811103739, 1.708636188, 175.1704262, 6.55421115},
        {-1.020154017, 1.779330364, 55.49943623, 25.5993103},
        {-0.2018281867, 1.347848027, 176.0325289, 4.291682541},
        {-0.1006570998, 1.607605409, 144.7953611, 7.067528129},
        {-0.09049109711, 1.935751148, 155.8578128, 7.100692844},
        {-0.2825574488, 2.000038004, 64.09601955, 30.25334979},
    }};
    auto sequence = CpuModel{LUMEN_TEST_MODEL}.start_sequence();
    ASSERT_EQ(sequence.layer_count(), 4U);
    std::vector<float> first_pass;
    for (int pass = 0; pass < 2; ++pass) {
        sequence.reset();
        for (const auto id : ids) {
            sequence.step(id);
            const auto position = sequence.position() - 1;
            SCOPED_TRACE(position);
            for (std::size_t i = 0; i < 4; ++i) {
                SCOPED_TRACE(i);
                const auto layer = sequence.layer(i);
                const auto& ref = expected[position * 4 + i];
                ASSERT_EQ(layer.hidden.size(), 1024U);
                const auto a = i < 3 ? layer.convolution : layer.keys;
                const auto b = i < 3 ? layer.recurrent : layer.values;
                ASSERT_EQ(a.size(), i < 3 ? 18432 : 512 * (position + 1));
                ASSERT_EQ(b.size(), i < 3 ? 262144 : 512 * (position + 1));
                EXPECT_NEAR(layer.hidden.front(), ref.first, 1e-5);
                EXPECT_NEAR(norm(layer.hidden), ref.hidden_norm, ref.hidden_norm * 1e-5);
                EXPECT_NEAR(norm(a), ref.state_a_norm, ref.state_a_norm * 1e-5);
                EXPECT_NEAR(norm(b), ref.state_b_norm, ref.state_b_norm * 1e-5);
                if (pass == 0) {
                    first_pass.insert(first_pass.end(), layer.hidden.begin(), layer.hidden.end());
                } else {
                    const auto offset = (position * 4 + i) * layer.hidden.size();
                    EXPECT_TRUE(std::ranges::equal(
                        layer.hidden, std::span{first_pass}.subspan(offset, layer.hidden.size())));
                }
            }
        }
    }
}
} // namespace
} // namespace lumen::test
