#pragma once

#include <unicode/unistr.h>
#include <unicode/utf8.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace lumen::cli {

// Byte BPE can split a code point between IDs. Hold only its unfinished suffix.
// End a truncated turn by discarding this object, never carrying bytes across turns.
class Utf8Stream {
  public:
    auto push(std::string_view bytes) -> std::string {
        pending_.append(bytes);
        if (pending_.size() > std::numeric_limits<std::int32_t>::max()) {
            throw std::length_error("token exceeds ICU text limit");
        }
        auto length = static_cast<std::int32_t>(pending_.size());
        const auto* data = reinterpret_cast<const std::uint8_t*>(pending_.data());
        U8_TRUNCATE_IF_INCOMPLETE(data, 0, length);
        std::string text;
        // ICU replaces malformed sequences in the complete portion with U+FFFD.
        icu::UnicodeString::fromUTF8(icu::StringPiece{pending_.data(), length}).toUTF8String(text);
        pending_.erase(0, static_cast<std::size_t>(length));
        return text;
    }

  private:
    std::string pending_;
};

} // namespace lumen::cli
