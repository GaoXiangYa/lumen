#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace lumen::test {

// The 256 GPT-2 byte symbols in canonical ID order, then a few overlapping merges.
struct BpeVocab {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    std::vector<std::string> merges{"b c", "a b", "a a", "1 2", "Ġ a"};

    BpeVocab() {
        for (int code = 33; code <= 323; ++code) {
            if ((code > 126 && code < 161) || code == 173) {
                continue;
            }
            if (code < 128) {
                tokens.emplace_back(1, static_cast<char>(code));
            } else {
                tokens.push_back(
                    {static_cast<char>(0xc0 | (code >> 6)), static_cast<char>(0x80 | (code & 63))});
            }
        }
        tokens.insert(tokens.end(), {"ab", "bc", "aa", "12", "Ġa"});
        types.resize(tokens.size(), 1);
        tokens.insert(tokens.end(), {"<|im_end|>", "<think>", "[PAD]"});
        types.insert(types.end(), {3, 4, 5});
    }
};

} // namespace lumen::test
