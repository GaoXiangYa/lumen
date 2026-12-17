#include <lumen/chat_template.hpp>

#include "io/metadata.hpp"
#include <ggufpp/file.hpp>
#include <minja/minja.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lumen {
namespace {
using Json = nlohmann::ordered_json;

auto role_name(ChatRole role) -> std::string_view {
    switch (role) {
    case ChatRole::system:
        return "system";
    case ChatRole::user:
        return "user";
    case ChatRole::assistant:
        return "assistant";
    }
    throw std::invalid_argument("invalid chat role");
}
} // namespace

struct ChatTemplate::Impl {
    std::shared_ptr<const minja::TemplateNode> root;
    Json globals = Json::object();
    std::vector<std::string> special;

    explicit Impl(std::string_view source) {
        if (source.find_first_not_of(" \t\r\n") == std::string_view::npos) {
            throw std::runtime_error("empty tokenizer.chat_template");
        }
        try {
            root = minja::Parser::parse(
                std::string{source},
                {.trim_blocks = true, .lstrip_blocks = true, .keep_trailing_newline = false});
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string{"cannot parse tokenizer.chat_template: "} +
                                     error.what());
        }
    }
};

ChatTemplate::ChatTemplate(std::string_view source) : impl_{std::make_shared<Impl>(source)} {}
ChatTemplate::ChatTemplate(std::shared_ptr<const Impl> impl) : impl_{std::move(impl)} {}

auto ChatTemplate::from_gguf(const std::filesystem::path& path) -> ChatTemplate {
    const auto file = ggufpp::File::open(path);
    const auto& doc = file.document();
    auto impl = std::make_shared<Impl>(metadata<std::string>(doc, "tokenizer.chat_template"));
    const auto& tokens = metadata_array<std::string>(doc, "tokenizer.ggml.tokens");
    const auto& types = metadata_array<std::int32_t>(doc, "tokenizer.ggml.token_type");
    if (tokens.size() != types.size()) {
        throw std::runtime_error("tokenizer.ggml.token_type: expected one type per token");
    }
    for (std::size_t i = 0; i < types.size(); ++i) {
        if (types[i] == 3 || types[i] == 4) { // CONTROL and USER_DEFINED, as in ByteBpe
            impl->special.push_back(tokens[i]);
        }
    }
    for (const std::string name : {"bos_token", "eos_token"}) {
        const auto key = "tokenizer.ggml." + name + "_id";
        if (doc.find_metadata(key)) {
            const auto id = metadata<std::uint32_t>(doc, key);
            if (id >= tokens.size()) {
                throw std::runtime_error(key + " outside vocabulary");
            }
            impl->globals[name] = tokens[id];
        }
    }
    return ChatTemplate{std::move(impl)};
}

auto ChatTemplate::render(std::span<const ChatMessage> messages,
                          ChatOptions options) const -> std::string {
    if (messages.empty()) {
        throw std::invalid_argument("chat needs at least one message");
    }
    auto data = impl_->globals;
    data["add_generation_prompt"] = options.add_generation_prompt;
    if (options.enable_thinking.has_value()) {
        data["enable_thinking"] = *options.enable_thinking;
    }
    auto& history = data["messages"] = Json::array();
    for (const auto& message : messages) {
        if (message.role != ChatRole::assistant &&
            std::ranges::any_of(impl_->special, [&](const auto& token) {
                return message.content.find(token) != std::string::npos;
            })) {
            throw std::invalid_argument("special token in " + std::string{role_name(message.role)} +
                                        " message");
        }
        history.push_back({{"role", role_name(message.role)}, {"content", message.content}});
    }
    try {
        return impl_->root->render(minja::Context::make(minja::Value(data)));
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string{"cannot render tokenizer.chat_template: "} +
                                 error.what());
    }
}
} // namespace lumen
