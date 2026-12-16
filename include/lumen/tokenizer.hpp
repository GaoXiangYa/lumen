#pragma once

#include "token.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace lumen {

enum class SpecialTokens { recognize, literal };

class Tokenizer {
  public:
    explicit Tokenizer(const std::filesystem::path& path);
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    auto operator=(Tokenizer&&) noexcept -> Tokenizer&;
    Tokenizer(const Tokenizer&) = delete;
    auto operator=(const Tokenizer&) -> Tokenizer& = delete;

    // Normalize ordinary text to NFC. Never insert a chat template, BOS or EOS.
    [[nodiscard]] auto
    encode(std::string_view text,
           SpecialTokens mode = SpecialTokens::recognize) const -> std::vector<TokenId>;
    [[nodiscard]] auto decode(std::span<const TokenId> ids) const -> std::string;
    [[nodiscard]] auto eos_id() const -> TokenId;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lumen
