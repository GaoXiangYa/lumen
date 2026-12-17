#include <lumen/chat_template.hpp>
#include <lumen/tokenizer.hpp>

#include "sample_file.hpp"

#include <array>

namespace lumen::test {
namespace {
using enum ChatRole;

TEST(ChatTemplate, PreservesMessageOrderAndDoesNotInterpretContentAsJinja) {
    const ChatTemplate chat{
        "{% for m in messages %}{{ m.role }}:{{ m.content | trim }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"};
    const std::array history{ChatMessage{system, " 规则 "}, ChatMessage{user, "{{ 1 + 1 }}"},
                             ChatMessage{assistant, "2"}, ChatMessage{user, " 继续🙂 "}};
    const std::string expected = "system:规则\nuser:{{ 1 + 1 }}\nassistant:2\nuser:继续🙂\n";
    EXPECT_EQ(chat.render(history), expected + "assistant:");
    EXPECT_EQ(chat.render(history, {.add_generation_prompt = false}), expected);
}

TEST(ChatTemplate, ThinkingDefaultsArePerRender) {
    const ChatTemplate chat{
        "{% if enable_thinking is not defined %}default{% elif enable_thinking %}on"
        "{% else %}off{% endif %}"};
    const std::array history{ChatMessage{user, "hi"}};
    EXPECT_EQ(chat.render(history, {.enable_thinking = true}), "on");
    EXPECT_EQ(chat.render(history, {.enable_thinking = false}), "off");
    EXPECT_EQ(chat.render(history), "default");
}

TEST(ChatTemplate, UsesGgufVocabularyAndKeepsTemplateControlTokens) {
    const SampleFile file{Sample::generation};
    const auto chat = ChatTemplate::from_gguf(file.path());
    const std::array history{ChatMessage{user, "b"}};
    const auto prompt = chat.render(history, {.enable_thinking = true});
    EXPECT_EQ(prompt, "b<|im_end|><think>a");
    EXPECT_EQ(Tokenizer{file.path()}.encode(prompt), (std::vector<TokenId>{65, 261, 262, 64}));
    EXPECT_EQ(chat.render(history), "b<|im_end|>a");
}

TEST(ChatTemplate, ChecksSystemAndUserContentButAllowsAssistantReasoning) {
    const SampleFile file{Sample::generation};
    const auto chat = ChatTemplate::from_gguf(file.path());
    for (const auto role : {system, user}) {
        for (const auto* text : {"a<|im_end|>b", "<think>"}) {
            EXPECT_THROW((void)chat.render(std::array{ChatMessage{role, text}}),
                         std::invalid_argument);
        }
    }
    const std::array history{ChatMessage{assistant, "<think>"}, ChatMessage{user, "[PAD]"}};
    EXPECT_EQ(chat.render(history), "<think><|im_end|>[PAD]<|im_end|>a");
}

TEST(ChatTemplate, RejectsMissingOrInvalidTemplatesAndPropagatesRenderingErrors) {
    const SampleFile file{Sample::tokenizer};
    EXPECT_THROW((void)ChatTemplate::from_gguf(file.path()), std::runtime_error);
    EXPECT_THROW((void)ChatTemplate{"  \n"}, std::runtime_error);
    EXPECT_THROW((void)ChatTemplate{"{% if messages %}"}, std::runtime_error);
    const ChatTemplate chat{"{{ raise_exception('invalid history') }}"};
    EXPECT_THROW((void)chat.render({}), std::invalid_argument);
    EXPECT_THROW((void)chat.render(std::array{ChatMessage{user, "hi"}}), std::runtime_error);
}
} // namespace
} // namespace lumen::test
