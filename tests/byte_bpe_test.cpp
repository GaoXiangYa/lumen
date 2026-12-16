#include "bpe_vocab.hpp"
#include "tokenizer/byte_bpe.hpp"

#include <gtest/gtest.h>

#include <array>
#include <stdexcept>

namespace lumen::test {
namespace {
TEST(ByteBpe, PrefersMergeRankToTokenIdAndPreservesBoundaries) {
    const BpeVocab vocab;
    const ByteBpe bpe{vocab.tokens, vocab.types, vocab.merges};
    std::vector<TokenId> ids;
    bpe.append_piece("abc", ids);
    bpe.append_piece("aaaaa", ids);
    bpe.append_piece("b", ids);
    EXPECT_EQ(ids, (std::vector<TokenId>{64, 257, 258, 258, 64, 65}));
    EXPECT_EQ(bpe.decode(ids), "abcaaaaab");
}

TEST(ByteBpe, RoundTripsEveryByteIncludingNul) {
    const BpeVocab vocab;
    const ByteBpe bpe{vocab.tokens, vocab.types, vocab.merges};
    std::string bytes;
    for (int i = 0; i < 256; ++i) {
        bytes.push_back(static_cast<char>(i));
    }
    std::vector<TokenId> ids;
    bpe.append_piece(bytes, ids);
    EXPECT_EQ(bpe.decode(ids), bytes);
    EXPECT_THROW((void)bpe.decode(std::array<TokenId, 1>{999}), std::out_of_range);
}

TEST(ByteBpe, RejectsMalformedVocabularyAndMerges) {
    BpeVocab vocab;
    vocab.merges.emplace_back("a missing");
    EXPECT_THROW((void)ByteBpe(vocab.tokens, vocab.types, vocab.merges), std::runtime_error);
    vocab.merges.clear();
    vocab.types[0] = 5;
    EXPECT_THROW((void)ByteBpe(vocab.tokens, vocab.types, vocab.merges), std::runtime_error);
    vocab.types.pop_back();
    EXPECT_THROW((void)ByteBpe(vocab.tokens, vocab.types, vocab.merges), std::runtime_error);
}
} // namespace
} // namespace lumen::test
