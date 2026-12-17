#include "utf8_stream.hpp"

#include <gtest/gtest.h>

namespace lumen::cli {
namespace {
TEST(Utf8Stream, EmitsCompleteCharactersWithoutWaitingForTheNextToken) {
    Utf8Stream stream;
    EXPECT_EQ(stream.push("a\xe4"), "a");
    EXPECT_EQ(stream.push("\xb8"), "");
    EXPECT_EQ(stream.push("\xad\xf0\x9f"), "中");
    EXPECT_EQ(stream.push("\x99"), "");
    EXPECT_EQ(stream.push("\x82!"), "🙂!");
    EXPECT_EQ(stream.push("é\n"), "é\n");
}

TEST(Utf8Stream, HandlesArbitrarySplitsAndMalformedBytes) {
    const std::string input = "你好，Lumen! 👩‍💻";
    for (std::size_t i = 0; i <= input.size(); ++i) {
        Utf8Stream stream;
        auto output = stream.push(input.substr(0, i));
        output += stream.push(input.substr(i));
        EXPECT_EQ(output, input) << i;
    }
    Utf8Stream stream;
    EXPECT_EQ(stream.push("\xff"), "�");
    EXPECT_EQ(stream.push("\xc3"), "");
    EXPECT_EQ(stream.push("!"), "�!");
}
} // namespace
} // namespace lumen::cli
