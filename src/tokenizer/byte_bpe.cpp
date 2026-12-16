#include "byte_bpe.hpp"

#include <unicode/unistr.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace lumen {
namespace {

// GPT-2 stores each byte as one printable Unicode character. Bytes without a
// printable Latin-1 representation are numbered consecutively from U+0100.
constexpr auto byte_decoder() {
    std::array<int, 512> table{};
    table.fill(-1);
    std::size_t next = 256;
    for (std::size_t byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        table[direct ? byte : next++] = static_cast<int>(byte);
    }
    return table;
}

auto unescape_bytes(const std::string& spelling) -> std::string {
    static constexpr auto decoder = byte_decoder();
    const auto characters = icu::UnicodeString::fromUTF8(spelling);
    std::string result;
    for (std::int32_t i = 0; i < characters.length(); ++i) {
        const auto character = characters.charAt(i);
        if (character >= decoder.size() || decoder[character] < 0) {
            throw std::runtime_error("invalid byte-level token in tokenizer.ggml.tokens");
        }
        result.push_back(static_cast<char>(decoder[character]));
    }
    return result;
}

auto pair_key(TokenId left, TokenId right) -> std::uint64_t {
    return (std::uint64_t{left} << 32) | right;
}
} // namespace

ByteBpe::ByteBpe(std::span<const std::string> tokens, std::span<const std::int32_t> types,
                 std::span<const std::string> merges) {
    if (tokens.size() != types.size() || tokens.size() > std::numeric_limits<TokenId>::max()) {
        throw std::runtime_error("tokenizer.ggml.token_type: expected one type per token");
    }
    constexpr auto missing = std::numeric_limits<TokenId>::max();
    alphabet_.fill(missing);
    bytes_.reserve(tokens.size());
    std::unordered_map<std::string_view, TokenId> ids;
    ids.reserve(tokens.size());
    for (TokenId id = 0; id < tokens.size(); ++id) {
        const auto& spelling = tokens[id];
        if (spelling.empty() || !ids.emplace(spelling, id).second) {
            throw std::runtime_error("empty or duplicate vocabulary entry at ID " +
                                     std::to_string(id));
        }
        switch (types[id]) {
        case 1: // NORMAL
            bytes_.push_back(unescape_bytes(spelling));
            if (bytes_.back().size() == 1) {
                alphabet_[static_cast<unsigned char>(bytes_.back()[0])] = id;
            }
            break;
        case 3: // CONTROL
        case 4: // USER_DEFINED
            special_.push_back(id);
            bytes_.push_back(spelling);
            break;
        case 5: // UNUSED padding entries retain their IDs but cannot match input.
            bytes_.push_back(spelling);
            break;
        default:
            throw std::runtime_error("unsupported token type at ID " + std::to_string(id));
        }
    }
    if (std::ranges::find(alphabet_, missing) != alphabet_.end()) {
        throw std::runtime_error("incomplete byte alphabet in tokenizer.ggml.tokens");
    }

    const auto normal_id = [&](std::string_view text) {
        const auto it = ids.find(text);
        if (it == ids.end() || types[it->second] != 1) {
            throw std::runtime_error("tokenizer.ggml.merges refers to an unknown or non-BPE token");
        }
        return it->second;
    };
    rules_.reserve(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const auto& rule = merges[rank];
        const auto space = rule.find(' ');
        if (space == std::string::npos) {
            throw std::runtime_error("malformed tokenizer.ggml.merges entry");
        }
        const auto left = rule.substr(0, space);
        const auto right = rule.substr(space + 1);
        const auto key = pair_key(normal_id(left), normal_id(right));
        if (!rules_.emplace(key, Merge{rank, normal_id(left + right)}).second) {
            throw std::runtime_error("duplicate tokenizer.ggml.merges entry");
        }
    }
}

void ByteBpe::append_piece(std::string_view piece, std::vector<TokenId>& output) const {
    const auto begin = output.size();
    for (char byte : piece) {
        output.push_back(alphabet_[static_cast<unsigned char>(byte)]);
    }

    // Rank is the merge's position in GGUF, independent of the result token's ID.
    // Each pass merges all non-overlapping occurrences of the best pair in place.
    while (output.size() > begin + 1) {
        const Merge* best = nullptr;
        std::uint64_t selected = 0;
        for (auto i = begin; i + 1 < output.size(); ++i) {
            const auto key = pair_key(output[i], output[i + 1]);
            const auto it = rules_.find(key);
            if (it != rules_.end() && (!best || it->second.rank < best->rank)) {
                best = &it->second;
                selected = key;
            }
        }
        if (!best) {
            break;
        }
        auto write = begin;
        for (auto i = begin; i < output.size();) {
            if (i + 1 < output.size() && pair_key(output[i], output[i + 1]) == selected) {
                output[write++] = best->result;
                i += 2;
            } else {
                output[write++] = output[i++];
            }
        }
        output.resize(write);
    }
}

auto ByteBpe::decode(std::span<const TokenId> ids) const -> std::string {
    std::string result;
    for (const auto id : ids) {
        // A UTF-8 code point may span several token IDs. Join bytes before interpreting text.
        result += token(id);
    }
    return result;
}

} // namespace lumen
