#include <lumen/tokenizer.hpp>

#include "byte_bpe.hpp"
#include "io/metadata.hpp"
#include <ggufpp/file.hpp>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>

#include <limits>
#include <stdexcept>

namespace lumen {
namespace {
void check_icu(UErrorCode status) {
    if (U_FAILURE(status)) {
        throw std::runtime_error(std::string{"Qwen3.5 tokenizer: "} + u_errorName(status));
    }
}

// Qwen3.5 splits a number into individual digits and keeps combining marks with
// letters. GPT-2's default split would produce different merge boundaries.
constexpr auto pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

auto read_bpe(const ggufpp::Document& doc) -> ByteBpe {
    if (doc.version() != 3 || metadata<std::string>(doc, "general.architecture") != "qwen35" ||
        metadata<std::string>(doc, "tokenizer.ggml.model") != "gpt2" ||
        metadata<std::string>(doc, "tokenizer.ggml.pre") != "qwen35") {
        throw std::runtime_error("expected GGUF v3 qwen35 with gpt2/qwen35 tokenizer");
    }
    return {metadata_array<std::string>(doc, "tokenizer.ggml.tokens"),
            metadata_array<std::int32_t>(doc, "tokenizer.ggml.token_type"),
            metadata_array<std::string>(doc, "tokenizer.ggml.merges")};
}
} // namespace

struct Tokenizer::Impl {
    ByteBpe bpe;
    TokenId eos;
    std::unique_ptr<icu::RegexPattern> split;

    explicit Impl(const ggufpp::Document& doc)
        : bpe{read_bpe(doc)}, eos{metadata<TokenId>(doc, "tokenizer.ggml.eos_token_id")} {
        if (eos >= metadata_array<std::string>(doc, "tokenizer.ggml.tokens").size()) {
            throw std::runtime_error("tokenizer.ggml.eos_token_id outside vocabulary");
        }
        UErrorCode status = U_ZERO_ERROR;
        split.reset(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern), 0, status));
        check_icu(status);
    }

    void append_text(std::string_view text, std::vector<TokenId>& ids) const {
        if (text.empty()) {
            return;
        }
        if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::length_error("input exceeds ICU text limit");
        }
        UErrorCode status = U_ZERO_ERROR;
        const auto* nfc = icu::Normalizer2::getNFCInstance(status);
        check_icu(status);
        const auto input = icu::UnicodeString::fromUTF8(
            icu::StringPiece{text.data(), static_cast<std::int32_t>(text.size())});
        const auto normalized = nfc->normalize(input, status);
        check_icu(status);
        const std::unique_ptr<icu::RegexMatcher> matcher{split->matcher(normalized, status)};
        check_icu(status);
        std::string piece;
        while (matcher->find(status)) {
            piece.clear();
            matcher->group(status).toUTF8String(piece);
            check_icu(status);
            bpe.append_piece(piece, ids);
        }
        check_icu(status);
    }
};

Tokenizer::Tokenizer(const std::filesystem::path& path) {
    const auto file = ggufpp::File::open(path);
    impl_ = std::make_unique<Impl>(file.document());
}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
auto Tokenizer::operator=(Tokenizer&&) noexcept -> Tokenizer& = default;

auto Tokenizer::encode(std::string_view text, SpecialTokens mode) const -> std::vector<TokenId> {
    std::vector<TokenId> ids;
    // Match control and user-defined strings before normalization. At the same
    // offset, prefer the longest spelling so a shorter prefix cannot consume it.
    while (mode == SpecialTokens::recognize && !text.empty()) {
        auto position = std::string_view::npos;
        std::size_t length = 0;
        TokenId selected{};
        for (const auto id : impl_->bpe.special_ids()) {
            const auto spelling = impl_->bpe.token(id);
            const auto found = text.find(spelling);
            if (found != std::string_view::npos &&
                (found < position || (found == position && spelling.size() > length))) {
                position = found;
                length = spelling.size();
                selected = id;
            }
        }
        if (position == std::string_view::npos) {
            break;
        }
        impl_->append_text(text.substr(0, position), ids);
        ids.push_back(selected);
        text.remove_prefix(position + length);
    }
    impl_->append_text(text, ids);
    return ids;
}

auto Tokenizer::decode(std::span<const TokenId> ids) const -> std::string {
    return impl_->bpe.decode(ids);
}

auto Tokenizer::eos_id() const -> TokenId { return impl_->eos; }

} // namespace lumen
