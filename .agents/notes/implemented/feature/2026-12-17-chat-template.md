# Agent Note: GGUF 聊天模板与生成的边界

Status: implemented

## Problem

同属 Qwen3.5 的模型也会选择不同的生成前缀。本地 0.8B BF16 在未指定思考模式时会补全空的思考段，4B Q4_1 则只打开思考段。硬编码一个默认布尔值会改变其中一份模型的输入 ID。普通续写实验还要能重放原始文本和 ID。

## Decision

`ChatTemplate::from_gguf` 读取模型自己的 `tokenizer.chat_template`，绑定已有的 BOS 和 EOS 字符串。Minja 解析一次，每次渲染用独立上下文。`enable_thinking` 缺省时省略整个变量，保留模板的 `is defined` 分支。调用者把完整结果交给分词器，避免在片段边界打断合并。后续沿用[单请求生成](2026-12-17-cpu-generation.md)的 ID 和停止契约。

Minja 与 nlohmann/json 的版本由 Git 子模块固定。它们只在实现内部出现。`LUMEN_CHAT` 随文本功能启用，可单独关闭。模型缺少模板或模板无法解析时报告错误，普通续写不读取模板。

`chat` 命令把一条用户消息和可选的系统消息交给模板，复用 `generate` 的采样与停止逻辑。只有显式给出 `--show-prompt` 才把提示词写入标准错误，避免污染管道中的回答。多轮历史由 C++ 调用方维护。

`lumen-cli` 在单个进程中复用模型、模板和分词器。它将本轮输入追加到临时消息列表，渲染完整历史后交给引擎。完成后才保存这一对消息。Ctrl+C 取消或渲染失败时，下一轮仍使用原来的历史。`/clear` 移除对话并重置会话序列，保留系统消息和思考选项。

引擎把非 EOS 的 ID 逐个交给应用。字节级 BPE 的单个 ID 可能只包含半个字符，直接逐 ID 转换为 UTF-8 会引入替代符。`Utf8Stream` 只暂存未完成的字符后缀，完整部分立即刷新到标准输出。截断产生的末尾残片随本轮销毁，不会进入下一轮。

## Alternatives considered

- 手写 ChatML 拼接可以减少构建依赖，但每次模型调整默认思考段、空白或多轮历史处理时都要修改引擎。
- 自研解释器能控制全部语义，但当前模板已经使用宏、切片和命名空间，解释器测试与推理教学目标相距较远。
- llama.cpp 的 Jinja 实现能标记用户输入来源。独立使用该版本还需要适配 Unicode 和 JSON 等代码，当前文本对话用独立的 Minja 即可。

## Consequences

每轮重新渲染完整历史并分词，遵守模板清理旧思考段的规则。M3.5 的 `Session` 对比已前向的 ID 和新提示词开头。完全匹配时复用 KV、卷积窗口和递推矩阵，仅预填充后缀。前缀变化时重置全部状态并重放。通过 `--show-reuse` 检查两条路径。

固定依赖便于复现，但克隆后需要初始化子模块。Minja 只覆盖部分 Jinja 语法，模板须来自可信来源。GGUF 模式按词表拒绝 system、user 正文中的控制和用户定义标记，因此也限制了对这些字面串的讨论。助手历史可以包含思考标记，只接受可信历史。显式源码构造没有词表，输入检查由调用者负责。若要允许普通用户原样引用控制标记，应重新评估带输入来源标记的渲染方案。

## Testing

`ctest --test-dir build -R 'ChatTemplate|RendersGguf|chat|interactive|Utf8Stream|Engine' --output-on-failure` 覆盖三态参数、上下文隔离、保留标记、逐 token 时序、跨 token 字符、CLI 多轮历史与失败恢复。配置 `LUMEN_TEST_MODEL` 时还用 0.8B BF16 的原始模板对照 Jinja2 字节结果和 Hugging Face 的 13 个输入 ID，检查历史思考段的剔除。工具调用和多模态不在验证范围内。
