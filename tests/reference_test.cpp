// Reference revisions and reproduction commands are recorded in README.md.
#include "io/weight_reader.hpp"
#ifdef LUMEN_CHAT
#include <lumen/chat_template.hpp>
#endif
#include <lumen/cpu_model.hpp>
#include <lumen/engine.hpp>
#ifdef LUMEN_TOKENIZER
#include <lumen/tokenizer.hpp>
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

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

#ifdef LUMEN_CHAT
TEST(Qwen35Reference, RendersGgufChatHistoryAndMatchesPromptIds) {
    // Jinja2 with trim_blocks/lstrip_blocks, then HF tokenizers without extra tokens.
    const auto chat = ChatTemplate::from_gguf(LUMEN_TEST_MODEL);
    const std::array single{ChatMessage{ChatRole::user, "你好"}};
    const std::string prefix = "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n";
    const auto prompt = chat.render(single);
    EXPECT_EQ(prompt, prefix + "\n</think>\n\n");
    EXPECT_EQ(chat.render(single, {.enable_thinking = true}), prefix);
    EXPECT_EQ(chat.render(single, {.enable_thinking = false}), prompt);
    EXPECT_EQ(Tokenizer{LUMEN_TEST_MODEL}.encode(prompt),
              (std::vector<TokenId>{248045, 846, 198, 109266, 248046, 198, 248045, 74455, 198,
                                    248068, 271, 248069, 271}));

    const std::array history{ChatMessage{ChatRole::system, " 简短回答 "},
                             ChatMessage{ChatRole::user, "问题一"},
                             ChatMessage{ChatRole::assistant, "<think>旧思考</think>\n\n回答一"},
                             ChatMessage{ChatRole::user, "问题二"}};
    EXPECT_EQ(chat.render(history, {.add_generation_prompt = false}),
              "<|im_start|>system\n简短回答<|im_end|>\n<|im_start|>user\n问题一<|im_end|>\n"
              "<|im_start|>assistant\n回答一<|im_end|>\n<|im_start|>user\n问题二<|im_end|>\n");
    const std::array invalid{history[1], history[0]};
    EXPECT_THROW((void)chat.render(invalid), std::runtime_error);
}
#endif

// These two reference files have a common F32 subset and differ in matrix storage.
// Select the baseline by the actual embedding type, independently of the filename.
auto has_f16_embeddings(const WeightReader& reader) -> bool {
    const auto* tensor = reader.document().find_tensor("token_embd.weight");
    if (!tensor ||
        (tensor->type != ggufpp::tensor_type::bf16 && tensor->type != ggufpp::tensor_type::f16)) {
        throw std::runtime_error("reference model needs BF16 or F16 embeddings");
    }
    return tensor->type == ggufpp::tensor_type::f16;
}

TEST(Qwen35Reference, ReadsAcrossHalfPrecisionBlocksAndSeeksToF32) {
    WeightReader reader{LUMEN_TEST_MODEL};
    std::vector<float> rows(32769);
    reader.read("token_embd.weight", 0, rows);
    EXPECT_EQ(rows[16383], -0.0159912109375F);
    EXPECT_EQ(rows[16384], -0.0089111328125F);
    // A real subnormal in the F16 file, rounded from the BF16 source.
    EXPECT_EQ(rows[24031],
              has_f16_embeddings(reader) ? 2.8014183044433594e-6F : 2.7865171432495117e-6F);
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

    // Independently decoded rows give the same three dot products in double.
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
    // FP64 checkpoints from the BF16 file also bound the F16 trace. For a linear layer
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
    auto sequence = CpuModel{LUMEN_TEST_MODEL}.start_sequence(4);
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

TEST(Qwen35Reference, DefaultAndTopOneMatchGreedyContinuation) {
    // Both half-precision references below agree on these five decisions.
    const std::array<TokenId, 3> prompt{114033, 134780, 96948};
    const std::vector<TokenId> expected{3709, 100590, 102612, 97486, 99470};
    Engine engine{LUMEN_TEST_MODEL};
    GenerationOptions options;
    options.max_new_tokens = expected.size();
    EXPECT_EQ(engine.generate(prompt, options).tokens, expected);
    options.sampling = {0.8, 1, 0.9, 42};
    EXPECT_EQ(engine.generate(prompt, options).tokens, expected);
}

TEST(Qwen35Reference, SessionSuffixMatchesFullVocabularyReplay) {
    Engine engine{LUMEN_TEST_MODEL};
    auto session = engine.start_session();
    GenerationOptions options;
    options.max_new_tokens = 2;
    std::vector<TokenId> ids{114033, 134780, 96948};
    const auto first = session.generate(ids, options);
    ASSERT_EQ(first.tokens, (std::vector<TokenId>{3709, 100590}));
    ids.insert(ids.end(), first.tokens.begin(), first.tokens.end());

    std::vector<float> logits;
    options.on_logits = [&](auto, auto scores) {
        logits.insert(logits.end(), scores.begin(), scores.end());
    };
    const auto incremental = session.generate(ids, options);
    EXPECT_EQ(incremental.reused_tokens, 4U);
    const auto saved = logits;
    logits.clear();
    const auto replay = engine.generate(ids, options);
    EXPECT_EQ(incremental.tokens, replay.tokens);
    EXPECT_EQ(incremental.stop_reason, replay.stop_reason);
    ASSERT_EQ(logits.size(), 2U * 248320U);
    EXPECT_EQ(saved, logits);
}

TEST(Qwen35Reference, FullDecoderOnFixedGreedyHistory) {
    // llama.cpp CPU with each GGUF, FP32 KV, one token at a time. Keep the
    // history fixed even on a mismatch so the first divergence is observable.
    struct Expected {
        std::array<TokenId, 5> top;
        std::array<float, 5> scores;
        float zero, eos;
    };
    constexpr std::array<Expected, 5> bf16{{
        {{3709, 198, 95849, 95761, 1710},
         {16.168293F, 14.181410F, 14.010608F, 13.946752F, 13.910212F},
         9.244040F,
         11.638101F},
        {{100590, 95761, 198, 95772, 95849},
         {13.591911F, 13.481937F, 12.879208F, 12.775263F, 12.745752F},
         4.924089F,
         9.692946F},
        {{102612, 108541, 110556, 95849, 97486},
         {17.071173F, 16.782944F, 15.656113F, 15.385226F, 14.886481F},
         5.404445F,
         10.098003F},
        {{97486, 145755, 99470, 103619, 96065},
         {18.072271F, 17.670645F, 16.947983F, 16.305853F, 16.243635F},
         5.767023F,
         8.837297F},
        {{99470, 96239, 104415, 145755, 96891},
         {19.088299F, 17.026276F, 16.321310F, 16.281956F, 16.266165F},
         6.660130F,
         11.027437F},
    }};
    constexpr std::array<Expected, 5> f16{{
        {{3709, 198, 95849, 95761, 1710},
         {16.1660366F, 14.1791649F, 14.0115471F, 13.9501305F, 13.9076996F},
         9.24584579F,
         11.6237106F},
        {{100590, 95761, 198, 95772, 95849},
         {13.586894F, 13.4840069F, 12.8875017F, 12.7745771F, 12.7491798F},
         4.92412472F,
         9.6934824F},
        {{102612, 108541, 110556, 95849, 97486},
         {17.0861664F, 16.7952824F, 15.6804562F, 15.3809681F, 14.9045935F},
         5.39245033F,
         10.0831079F},
        {{97486, 145755, 99470, 103619, 96065},
         {18.0665245F, 17.6862793F, 16.9350567F, 16.3046227F, 16.224762F},
         5.74891424F,
         8.82661629F},
        {{99470, 96239, 104415, 145755, 96891},
         {19.0751534F, 17.0026512F, 16.3239326F, 16.2668114F, 16.2504044F},
         6.6393671F,
         11.0301247F},
    }};
    const auto& expected = has_f16_embeddings(WeightReader{LUMEN_TEST_MODEL}) ? f16 : bf16;
    CpuModel model{LUMEN_TEST_MODEL};
    ASSERT_EQ(model.eos_id(), 248046U);
    auto sequence = model.start_sequence();
    ASSERT_EQ(sequence.layer_count(), 24U);
    sequence.step(114033);
    sequence.step(134780);
    TokenId input = 96948; // Last prompt token of 春天的第一场雨.
    for (const auto& ref : expected) {
        sequence.step(input);
        SCOPED_TRACE(sequence.position());
        const auto logits = sequence.logits();
        ASSERT_EQ(logits.size(), 248320U);
        EXPECT_EQ(greedy_sample(logits), ref.top.front());
        std::vector<TokenId> ids(logits.size());
        std::iota(ids.begin(), ids.end(), 0U);
        std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(),
                          [&](auto a, auto b) { return logits[a] > logits[b]; });
        EXPECT_TRUE(std::is_permutation(ref.top.begin(), ref.top.end(), ids.begin()));
        for (std::size_t i = 0; i < ref.top.size(); ++i) {
            EXPECT_NEAR(logits[ref.top[i]], ref.scores[i], 0.05F);
        }
        EXPECT_NEAR(logits.front(), ref.zero, 0.05F);
        EXPECT_NEAR(logits[*model.eos_id()], ref.eos, 0.05F);
        input = ref.top.front();
    }
}
} // namespace
} // namespace lumen::test
