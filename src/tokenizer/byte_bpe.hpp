#pragma once

#include <lumen/token.hpp>

#include <array>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lumen {

// BPE operates on one pre-tokenized piece. Merges never cross a piece boundary.
class ByteBpe {
  public:
    ByteBpe(std::span<const std::string> tokens, std::span<const std::int32_t> types,
            std::span<const std::string> merges);

    void append_piece(std::string_view piece, std::vector<TokenId>& output) const;
    [[nodiscard]] auto decode(std::span<const TokenId> ids) const -> std::string;
    [[nodiscard]] auto special_ids() const -> std::span<const TokenId> { return special_; }
    [[nodiscard]] auto token(TokenId id) const -> std::string_view { return bytes_.at(id); }

  private:
    struct Merge {
        std::size_t rank;
        TokenId result;
    };
    std::array<TokenId, 256> alphabet_{};
    std::vector<std::string> bytes_;
    std::vector<TokenId> special_;
    std::unordered_map<std::uint64_t, Merge> rules_;
};

} // namespace lumen
