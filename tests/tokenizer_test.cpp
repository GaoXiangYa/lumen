#include <lumen/tokenizer.hpp>

#include "sample_file.hpp"

namespace lumen::test {
namespace {

TEST(Tokenizer, SplitsDigitsAndPreservesLeadingSpace) {
    const SampleFile file{Sample::tokenizer};
    const Tokenizer tokenizer{file.path()};
    // There is a "1 2" merge in this test vocabulary. The split must prevent it.
    EXPECT_EQ(tokenizer.encode("12 a"), (std::vector<TokenId>{16, 17, 260}));
    EXPECT_TRUE(tokenizer.encode("").empty());
}

TEST(Tokenizer, NormalizesUnicodeAndRoundTripsMultibyteText) {
    const SampleFile file{Sample::tokenizer};
    const Tokenizer tokenizer{file.path()};
    EXPECT_EQ(tokenizer.encode("e\u0301"), tokenizer.encode("é"));
    const std::string text = "中文 English\t🙂\r\n  ";
    EXPECT_EQ(tokenizer.decode(tokenizer.encode(text)), text);
}

TEST(Tokenizer, DistinguishesSpecialTokensFromLiteralTextAndUnusedPadding) {
    const SampleFile file{Sample::tokenizer};
    const Tokenizer tokenizer{file.path()};
    EXPECT_EQ(tokenizer.eos_id(), 261U);
    const std::string text = "<think>ab<|im_end|>";
    EXPECT_EQ(tokenizer.encode(text), (std::vector<TokenId>{262, 256, 261}));
    const auto literal = tokenizer.encode(text, SpecialTokens::literal);
    EXPECT_GT(literal.size(), 3U);
    EXPECT_EQ(tokenizer.decode(literal), text);
    EXPECT_GT(tokenizer.encode("[PAD]").size(), 1U);
}

TEST(Tokenizer, RejectsMissingMetadata) {
    const SampleFile file{Sample::normal};
    EXPECT_THROW((void)Tokenizer{file.path()}, std::runtime_error);
}
} // namespace
} // namespace lumen::test
