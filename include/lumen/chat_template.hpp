#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace lumen {

enum class ChatRole { system, user, assistant };

struct ChatMessage {
    ChatRole role;
    std::string content;
};

struct ChatOptions {
    bool add_generation_prompt = true;
    // Omit the variable entirely to preserve the template's default.
    std::optional<bool> enable_thinking = std::nullopt;
};

// Compile trusted Jinja source once and use a fresh context for every render.
class ChatTemplate {
  public:
    // Explicit source has no vocabulary. The caller must check special tokens.
    explicit ChatTemplate(std::string_view source);
    // Also binds available BOS/EOS spellings and rejects special tokens in
    // system/user text. Assistant history may contain reasoning delimiters.
    [[nodiscard]] static auto from_gguf(const std::filesystem::path& path) -> ChatTemplate;

    [[nodiscard]] auto render(std::span<const ChatMessage> messages,
                              ChatOptions options = {}) const -> std::string;

  private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    explicit ChatTemplate(std::shared_ptr<const Impl> impl);
};

} // namespace lumen
