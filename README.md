# Lumen

Lumen 是面向教学的 C++20 大模型推理引擎，目标是让读者能从一个 GGUF 文件出发，沿着代码看懂每一个 token 如何生成、每一层保留了什么状态，以及单张 GPU 如何加速同一套计算。

**已支持 CPU 与[单卡 CUDA](#单卡-cuda-推理) 的多轮流式对话和性能基准。** Lumen 可以执行 Qwen3.5-0.8B 的全部 24 层，输入聊天消息、原始文本或 token ID，逐步查看候选分数，按贪心或随机采样续写。已验证 0.8B 的 BF16 和 FP16 两份 GGUF，按张量读取 BF16、F16 或 F32 权重，使用 FP32 计算和缓存。支持[手写 FlashAttention](#手写-flashattention)、[多请求调度与批量解码](#m5-多请求推理)、[分页缓存与前缀复用](#m6-分页缓存与前缀复用)，保留前四层跟踪实验。

建议先做[算子调试实验](examples/debugging.md)，从离线计算图找到第一个 NaN。想新增模型，可以接着做[模型与计算图实验](examples/graph-model.md)。两项实验只需 CPU 和测试生成的微型 GGUF。

## 直接对话

默认构建会生成 [lumen-cli](apps/lumen-cli.cpp)。启动后在 `>` 后输入问题，按回车发送。模型生成文字后，终端会立即显示完整的 UTF-8 字符。下面的路径换成自己的 GGUF 文件即可。

```sh
./build/lumen-cli -m /path/to/Qwen3.5-0.8B-F16.gguf
```

也可以直接运行 `./build/lumen-cli` 并按提示输入模型路径。经常使用同一模型时，在当前 shell 中设置一次 `LUMEN_MODEL`。命令行指定的模型优先。

```sh
export LUMEN_MODEL=/path/to/Qwen3.5-0.8B-BF16.gguf
./build/lumen-cli
```

| 操作 | 效果 |
| --- | --- |
| `/clear` | 清空本次对话历史和序列缓存，保留系统提示词和思考模式 |
| `/thinking on`、`/thinking off`、`/thinking auto` | 开启、关闭思考或采用模型模板默认值 |
| 生成时按 Ctrl+C | 取消当前轮，继续对话。已显示的部分回答不写入历史 |
| `/help` | 显示命令 |
| `/exit` 或输入时按 Ctrl+D | 结束会话 |

用 `-s` 设置系统提示词，`-p` 指定开场问题，`-n` 限制每轮新 token 数（默认 256），`-c` 限制总上下文。管道输入按行提问，标准输出只写回答，提示和诊断写到标准错误。原有的 `lumen chat` 适合一次性请求。

每轮重新渲染完整历史并分词。当已计算的 ID 与新提示词的开头完全一致时，`lumen-cli` 只预填充新增部分。用 `--show-reuse` 在标准错误查看[每轮复用量](#m35-实验观察跨轮复用)。上下文不足时可用 `/clear` 重新开始。

## 构建与试用

需要 C++20 编译器和 CMake 3.20 或更高版本。默认启用测试，使用本机安装的 GoogleTest（GTest）。仅构建引擎和 CLI 时可在配置命令后追加 `-DBUILD_TESTING=OFF`，此时无需 GoogleTest。默认构建会下载固定版本的 [ggufpp](https://github.com/GaoXiangYa/ggufpp/tree/381dd7187bcc9ff9c6474e5a3c3673ac43d003d4) 并校验 SHA-256。CPU 推理无需 CUDA、Rust、Python 或 llama.cpp。

聊天模板依赖 [ochafik/minja](https://github.com/ochafik/minja) 和 [nlohmann/json](https://github.com/nlohmann/json)，版本由 Git 子模块固定。新克隆可使用 `git clone --recurse-submodules`，已有工作区运行下方第一条命令。离线构建前需先准备好子模块。可配置 `-DLUMEN_CHAT=OFF` 跳过 minja。检测到 JSON 子模块时默认构建 [lumen-eval](eval/README.md)，同时关闭 `LUMEN_CHAT` 和 `LUMEN_EVAL` 可以跳过 JSON。关闭 `LUMEN_TOKENIZER` 也会关闭聊天功能。关闭聊天功能后仍可构建 `lumen` 和 `lumen-bench`。

默认启用文本功能，需安装 ICU 开发库（`uc`、`i18n`）。在 Ubuntu 上可使用 `libicu-dev` 和 `libgtest-dev`。配置时追加 `-DLUMEN_TOKENIZER=OFF` 即可省去 ICU 依赖，仍可检查文件、按 ID 提取嵌入、跟踪解码层、执行投影和按 ID 生成。

```sh
git submodule update --init --recursive
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# 使用 CLI 集成测试生成的两层微型模型，权重全为零，仅用于验证目录和预算
./build/lumen inspect build/tests/tiny.gguf --context 4 --tensors

# 另一个微型模型同时包含词表和权重。输入 a，生成 b、c，随后遇到 EOS
./build/lumen generate build/tests/generation.gguf --prompt a --show-top 2
# 同一个例子可在无 ICU 的构建中运行，输出 65,66
./build/lumen generate build/tests/generation.gguf --ids 64
```

离线构建时，在 CMake 配置命令后追加 `-DFETCHCONTENT_SOURCE_DIR_GGUFPP=/absolute/path/to/ggufpp`。使用 GCC 或 Clang 时可追加 `-DLUMEN_SANITIZERS=ON` 启用 ASan 和 UBSan。

```sh
./build/lumen inspect model.gguf
./build/lumen inspect model.gguf --context 8192 --tensors
```

`inspect --context` 默认取 4096 和模型上下文上限中的较小值。`--tensors` 按 GGUF 原始维度顺序列出名称、形状、编码、字节数和文件绝对偏移。退出码 0 表示所需张量的目录检查通过，1 表示文件或模型检查失败，2 表示命令行参数有误。可以检查量化张量的布局，不能据此判断权重数值正确或模型可执行。

### M0 样本验证

下表使用各样本的前 12 MiB 和原文件长度构造稀疏文件，覆盖完整元数据与张量目录。逐项对照 ggufpp 的目录输出，并检查主干层形状。未下载或校验全部权重。单请求预算按 4096 个位置、16 位 KV 和 FP32 线性注意力状态估算，不含权重和工作区。

| 样本 | 张量数 | 输出权重 | 状态预算 |
| --- | ---: | --- | ---: |
| [0.8B BF16](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-BF16.gguf) | 320 | 共享 | 67.27 MiB |
| [2B BF16](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-BF16.gguf) | 320 | 共享 | 67.27 MiB |
| [4B BF16](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-BF16.gguf) | 426 | 共享 | 178.25 MiB |
| [9B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf) | 427 | 独立 | 178.25 MiB |

从 [CLI 入口](apps/lumen.cpp) 跟到 [文件检查](src/io/inspect.cpp)，再阅读 [模型配置与状态估算](src/models/qwen35/config.cpp) 和 [权重形状检查](src/models/qwen35/weights.cpp)，即可走完 M0 的代码路径。

### M1 实验：从文本到向量

使用上表的 0.8B BF16 文件。命令行用逗号分隔 ID 和浮点数，列表中不加空格。

```sh
model=Qwen3.5-0.8B-BF16.gguf
./build/lumen tokenize "$model" --text "你好，Lumen"
# 109266,3709,43,26994
./build/lumen detokenize "$model" --ids 109266,3709,43,26994
# 你好，Lumen
./build/lumen embed "$model" --ids 109266,3709,43,26994
# 按输入顺序输出四行，每行 1024 个 FP32 数值
```

默认识别 GGUF 中的控制符和用户定义标记，保留原有标记，不自动插入 BOS、EOS 或聊天模板。把含有 `<|im_end|>` 的输入当作普通文本处理时，使用 `./build/lumen tokenize "$model" --text "<|im_end|>" --literal`。`detokenize` 直接写出解码后的字节，不追加换行。

用 CTest 生成的非零微型权重可以手算投影。这里把第一行嵌入直接用作测试向量，单独检查输出矩阵。完整模型的投影输入应来自最后一次 RMSNorm。

```sh
./build/lumen embed build/tests/numeric.gguf --ids 0,2
# 1,-2,0.5,0
# -1,0,2,1
./build/lumen project build/tests/numeric.gguf --hidden 1,-2,0.5,0
# 5.25,-2,0
```

`project` 按词表 ID 顺序输出全部原始 logits。第一个分数是第一行与自身的点积，即 1 + 4 + 0.25 = 5.25。真实模型的输出可达数十万个数值。优先使用 `output.weight`，共享权重的模型则使用 `token_embd.weight`。

C++ 入口为 [Tokenizer](include/lumen/tokenizer.hpp) 和 [CpuModel](include/lumen/cpu_model.hpp)。[WeightReader](src/io/weight_reader.cpp) 支持将整个张量或连续切片转换到 FP32，也可读取半精度张量的原始位模式。CPU 模型在读取数值前检查主干形状及编码，暂不支持量化权重计算。

### M2 实验：跟踪前四层

先用 CTest 生成的四层微型模型试跑。每一行对应一个位置的一层，位置和层号从 0 开始。

```sh
./build/lumen trace build/tests/decoder.gguf --ids 0,1
```

换成上表的 0.8B BF16 模型，下面两条命令应给出相同的跟踪结果。

```sh
./build/lumen trace "$model" --text "你好，Lumen"
./build/lumen trace "$model" --ids 109266,3709,43,26994
```

观察第一个 token 和第四个 token。下表中的数字都是每层保存的 FP32 元素个数。CLI 同时显示输出向量的长度 `hidden`、首元素 `h[0]` 和欧几里得范数 `L2`。

| 层 | 缓存 | 处理 1 个 token | 处理 4 个 token |
| --- | --- | ---: | ---: |
| 0、1、2 各层 | 卷积历史 `conv` | 18,432 | 18,432 |
| 0、1、2 各层 | 递推矩阵 `recurrent` | 262,144 | 262,144 |
| 3 | `keys` 和 `values` 各自的长度 | 512 | 2,048 |

前三层用新投影更新固定长度的卷积窗口，再把新信息写入递推矩阵。第 3 层在计算注意力前追加当前位置的 K 和 V，每个位置各占 2 个 KV 头 × 256 维。当前 CPU 实现用 FP32 存储 KV，后文的 16 位内存预算用于对比。

在 C++ 中可用 [CpuModel 和 CpuSequence](include/lumen/cpu_model.hpp) 查看具体数值。

```cpp
lumen::CpuModel model{"Qwen3.5-0.8B-BF16.gguf"};
auto sequence = model.start_sequence(4);
sequence.step(109266);
const auto first = sequence.layer(0);
const auto fourth = sequence.layer(3);
std::cout << first.recurrent.size() << " " << fourth.keys.size() << '\n';
sequence.reset();
```

`start_sequence(4)` 最多加载前四层。`start_sequence()` 默认加载全部文本主干。CLI 的 `trace` 保持默认四层，可以在末尾加 `--layers 24` 查看 0.8B 全部层。多个序列共享权重和文件流，需串行调用，缓存与位置分别维护。`layer()` 返回只读视图，下一次 `step()` 或 `reset()` 会使旧视图失效。若要跨步比较，请先复制数据。重置保留模型权重并清空本序列状态。

建议从 [DecoderLayer::forward](src/models/qwen35/decoder.cpp) 阅读两次残差相加，再分别跟进 [Gated DeltaNet](src/models/qwen35/delta_net.cpp)、[全注意力](src/models/qwen35/full_attention.cpp) 和 [CPU 基础算子](src/backends/cpu/ops.cpp)。

### M3 实验：从提示词到续写

使用完整的 Qwen3.5-0.8B BF16 或 F16 文件。输入直接按普通续写处理，沿用分词器的特殊标记识别规则，不拼接聊天模板。

```sh
model=Qwen3.5-0.8B-BF16.gguf
./build/lumen generate "$model" --device cpu --prompt "春天的第一场雨" --max-new-tokens 11 --greedy
# ，总是来得那么突然，就像一场突如其来的风暴。
./build/lumen generate "$model" --ids 114033,134780,96948 --max-new-tokens 3 --show-top 5
# 3709,100590,102612
```

- `--prompt` 和 `--ids` 二选一。标准输出仅包含续写的字节或逗号分隔的 ID。文本不追加换行。`--show-top K` 将输入 ID、每步分数最高的 K 个候选和停止原因写到标准错误，不改变采样。
- 默认使用 CPU 贪心生成，分数相同取较小的 ID。遇到 GGUF 声明的 EOS 时停止并省略 EOS。默认最多生成 32 个 token，`--max-new-tokens 0` 返回空结果。
- `generate --context N` 限制提示词与续写的总 token 数，默认取模型上下文上限，缓存按需增长。空提示词、超长提示词和越界 ID 会报错。提示词正好占满上下文时返回空结果。生成长度和上下文同时到达上限时报告 `max_new_tokens`。
- 例如上述第二条命令完成了 5 次前向，3 个提示词 token 加上前 2 个新 token。最后一个新 token 无需再写入缓存。若一开始就没有生成额度，前向次数为 0。

[Engine::generate](include/lumen/engine.hpp) 为每次请求创建独立序列，串行请求可复用同一份权重。以下代码只需要 ID 接口。

```cpp
#include <lumen/engine.hpp>
#include <array>

int main() {
    lumen::Engine engine{"Qwen3.5-0.8B-BF16.gguf"};
    const std::array<lumen::TokenId, 3> prompt{114033, 134780, 96948};
    lumen::GenerationOptions options;
    options.max_new_tokens = 3;
    const auto result = engine.generate(prompt, options);
    return result.tokens.size() == 3 ? 0 : 1;
}
```

默认 CPU 路径从 [Engine::generate](src/runtime/engine.cpp) 进入[会话生成循环](src/runtime/session.cpp)，通过 [BackendSequence](include/lumen/backend.hpp) 调用 [CpuSequence::logits](src/models/qwen35/cpu_model.cpp)。`step()` 更新各层状态，`logits()` 复制最后一层残差向量，执行最终 RMSNorm 和输出投影。空序列和只执行部分层的序列不能取 logits。`GenerationOptions::on_logits` 可以读取每次选择前的完整词表分数，视图仅在回调期间有效。`on_token` 在选出每个非 EOS 的 ID 后同步调用。设置 `should_stop` 可以在预填充或解码步骤间取消请求，返回已发出的 ID 与 `StopReason::cancelled`。

### M3.1 实验：用模型自带的聊天模板提问

`chat` 读取 GGUF 的 `tokenizer.chat_template`，先渲染消息，再走原有的分词和生成流程。仅使用可信来源的模型和模板。下面以 0.8B BF16 为例。换成 `Qwen3.5-0.8B-F16.gguf` 即可运行 FP16 权重，无需精度开关。

```sh
model=Qwen3.5-0.8B-BF16.gguf
./build/lumen chat "$model" --prompt "只回答数字：1+1等于几？" --max-new-tokens 6
# 2
./build/lumen chat "$model" --system "用中文简短回答。" --prompt "什么是向量？" --thinking off
# 查看渲染文本和输入 ID，不执行前向计算
./build/lumen chat "$model" --prompt "你好" --thinking auto --show-prompt --show-top 1 --max-new-tokens 0
```

- `lumen chat` 每次接收一条非空 `--prompt` 和可选的 `--system`。支持 `generate` 的生成参数。`--show-prompt` 将渲染后的完整对话写到标准错误，可能含敏感内容。标准输出只写模型生成的文本。
- `--thinking auto` 是默认值，渲染时省略 `enable_thinking`。本地 0.8B 模板默认补齐空的思考段，4B 模板默认打开思考段。`on` 和 `off` 显式传入布尔值，具体行为取决于模板。该选项不改变权重格式支持范围。
- 从 GGUF 构建的模板拒绝 system 和 user 正文中的控制标记与用户定义标记，例如 `<|im_end|>`。缺少模板或渲染失败时会报错。普通续写仍使用 `generate`。
- [ChatTemplate](include/lumen/chat_template.hpp) 支持多轮纯文本消息。构建一次可重复渲染不同的历史。助手历史可含思考标记，应来自可信来源。当前不处理工具调用、多模态或跨请求缓存。

```cpp
#include <lumen/chat_template.hpp>
#include <lumen/tokenizer.hpp>
#include <array>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    using enum lumen::ChatRole;
    const auto chat = lumen::ChatTemplate::from_gguf(argv[1]);
    const std::array messages{
        lumen::ChatMessage{user, "1+1 等于几？"},
        lumen::ChatMessage{assistant, "2"},
        lumen::ChatMessage{user, "再加 1 呢？"},
    };
    const auto prompt = chat.render(messages, {.enable_thinking = false});
    const auto ids = lumen::Tokenizer{argv[1]}.encode(prompt);
    return ids.empty() ? 1 : 0;
}
```

`ChatOptions::add_generation_prompt` 默认开启。需要单独渲染已有历史时可设为 `false`。使用 `ChatTemplate{source}` 直接解析 Jinja 源码时没有 GGUF 词表，调用者负责检查消息中的特殊标记。Minja 支持部分 Jinja 语法。

### M3.2 实验：用 lumen-bench 测量 CPU 推理

使用 Release 构建。第一条基准命令显式给出默认参数，第二条增加线程数，记录各阶段耗时并保存 JSON。将模型路径换成对应的 F16 文件即可对比两种权重。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target lumen-bench --parallel
model=Qwen3.5-0.8B-BF16.gguf
./build/lumen-bench -m "$model" -p 8 -n 4 -t 1 -w 1 -r 3
./build/lumen-bench -m "$model" -p 8 -n 4 -t 8 -w 1 -r 3 --profile -o json > bench.json
```

- `-p` 个输入 ID 从 0 开始，按词表大小循环。贪心生成固定的 `-n` 个 token，遇到 EOS 也继续。两者之和不能超过模型上下文长度。计时排除分词、模板、终端输出和每轮开始前的状态重置。
- `-t` 设置矩阵按行并行的线程数。CMake 自动检测 OpenMP，缺少 OpenMP 时仅支持 `-t 1`。用 `--help` 查看本机上限。比较线程数时需保持模型、输入与生成长度、预热次数和 `--profile` 开关一致。
- `-w` 轮预热后测量 `-r` 轮。每轮重新计算速率，再报告均值和样本标准差。单轮标准差记为 0。程序核对每轮测量的输出 ID，JSON 中的 `output_ids` 保留完整结果。

| 指标 | 计时范围 |
| --- | --- |
| `load_ms`、`peak_rss_mib` | 加载只测一次，包含首次创建序列和读取解码层。峰值常驻内存覆盖整个进程，包括预热。Linux 和 macOS 可用，无法获取时 JSON 返回 `null` |
| `prefill_ms`、`prefill_tokens_per_s` | 逐个处理输入 token，截止到最后一个输入的主干计算结束。`-n 0` 可单独测预填充 |
| `ttft_ms`、`total_ms` | 都从预填充开始，分别截止到选出首个和最后一个生成 token，不含加载时间 |
| `decode_ms`、`decode_tokens_per_s`、`tpot_ms` | 从首 token 到末 token 的 `n - 1` 个间隔。TPOT 为每个间隔的平均毫秒数。`n < 2` 时省略这三项 |
| `decode_forward_ms`、`logits_ms`、`sampling_ms` | 分别为首 token 之后的主干计算、全部输出的归一化与词表投影（含首次缓存构建或分块读取）、全部贪心采样的累计时间 |

`--profile` 额外统计预填充和解码期间的嵌入、注意力投影、DeltaNet、全注意力和 FFN 耗时。这些时间已包含在主干计算中，不能与总耗时相加。分阶段计时会引入额外开销，测整体吞吐时建议关闭。

### CPU 输出投影

[0.8B 实测对照](bench/cpu-projection.md)列出 BF16 与 FP16 的单线程和 8 线程结果，分别比较首次投影、连续生成、首 token 延迟及内存开销。

[输出投影](src/backends/cpu/output_projection.cpp) 在支持 AVX2 和 F16C 的 x86-64 CPU 上使用半精度缓存（GCC 或 Clang 构建）。首次投影时，每 32 个词表行组成一块，块内按隐藏维排列。每个 SIMD 通道独立计算一个 logit，按原顺序执行 FP32 乘法与累加。一次投影只需一次并行调度。缓存由模型持有，序列重置和后续对话均可复用。只执行预填充或查看嵌入时无需创建缓存。

- 对 0.8B 的 `248320 × 1024` 输出表，BF16 和 F16 缓存各需 485 MiB。F32 输出表、缺少指令支持的机器以及配置 `-DLUMEN_PACKED_PROJECTION=OFF` 的构建沿用每次按 128 行分块读取的低内存路径。
- `load_ms` 不包含首次投影。用 `-w 0 -r 1 -n 1` 测首次投影，`-w 1 -r 5 -n 8` 测缓存复用。报告中的 `logits_ms` 为所有生成步骤的累计值，除以生成长度即可得到每次投影的平均耗时。

### M3.3 实验：接入自己的推理后端

[后端接口](include/lumen/backend.hpp)以 token ID 和完整词表的 FP32 分数为边界。外部系统可以保留自己的权重格式、设备和缓存管理，复用 Lumen 的采样策略、长度限制、EOS、取消和流式回调。现有 `Engine{path}` 和 CLI 默认使用 CPU。

| 接口 | 接入要求 |
| --- | --- |
| `Backend::info()` | 返回固定的后端名称、词表大小、最大上下文和可选 EOS ID。应用负责让分词器与后端词表匹配 |
| `Backend::create_sequence()` | 为首次执行前向的会话创建位置为 0 的独立序列。后端持有共享模型资源 |
| `BackendSequence::step(id)`、`prefill(ids)` | 每个成功输入使位置加一。默认逐 token 预填充，也可覆盖为分块执行。请求设置了 `should_stop` 时引擎逐步调用 `step`，以便及时取消 |
| `logits()`、`position()`、`reset()` | 返回当前步骤的主机侧分数，不推进位置。重置清空该序列的全部状态。发生异常后引擎丢弃当前序列 |

完整构建中，链接 `lumen_core` 即可使用默认入口，也可以显式注入后端。引擎接管后端，已创建的会话也持有后端，因此可以在引擎释放后继续使用。共享同一后端的调用须串行执行。

```cpp
#include <lumen/cpu_model.hpp>
#include <lumen/engine.hpp>
#include <memory>

lumen::Engine engine{std::make_unique<lumen::CpuModel>("model.gguf")};
```

只使用自有后端时，在宿主 CMake 项目中设置 `LUMEN_RUNTIME_ONLY=ON` 和 `BUILD_TESTING=OFF`，通过 `add_subdirectory` 引入 Lumen，链接 `lumen::runtime`。该目标只提供注入式构造入口，不含 GGUF 加载、CPU 模型和文本组件。可运行[独立示例](examples/custom-backend/main.cpp)检查接入，构建方式见[示例 CMake 配置](examples/custom-backend/CMakeLists.txt)。

```sh
cmake -S examples/custom-backend -B build-custom-backend
cmake --build build-custom-backend --parallel
./build-custom-backend/custom_backend
# 1
# 2
```

示例使用四个 token 的转移表。输入 0 后依次生成 1、2、3，ID 3 是 EOS，因此回调只收到 1 和 2。替换示例中的模型与序列实现即可接入其他 C++ 推理系统。当前接口要求同步返回 logits，只有文本生成接口的系统无法直接接入。

### M3.4 实验：观察一次随机采样

`lumen generate`、`lumen chat` 和 `lumen-cli` 共用以下参数。默认温度为 0，保持贪心选择。将温度设为正数即可启用随机采样。下面用默认测试生成的微型 GGUF 比较两次续写，关闭分词器也可以运行。

```sh
./build/lumen generate build/tests/numeric.gguf --ids 0 --max-new-tokens 4 --greedy
# 1,0,1,0
./build/lumen generate build/tests/numeric.gguf --ids 0 --max-new-tokens 4 \
    --temperature 10 --top-k 2 --top-p 0.95 --seed 42 --show-top 3
# 2,2,1,0
```

第一次预测中 ID 1 的原始分数最高。第二条命令保留前两名，温度 10 让两者概率更接近，固定种子的第一次抽样选中 ID 2。`--show-top` 仍显示过滤前的三个分数。`lumen-bench` 固定使用贪心，便于比较性能。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--temperature T` | 0 | 非负有限值。0 直接选择最高分，正数控制分布的平缓程度。`--greedy` 与正温度互斥 |
| `--top-k K` | 0 | 取分数最高的 K 项。同分时小 ID 优先。0 或大于词表大小时保留全部 |
| `--min-p P` | 0 | 相对于最高概率的下限。取值为 `[0, 1]`，1 只保留并列最高项 |
| `--top-p P` | 1 | 在 Top-K 和 Min-P 之后保留累计概率首次达到 P 的最短前缀，再归一化。范围为 `(0, 1]` |
| `--repeat-penalty R` | 1 | 正有限值。大于 1 时抑制重复，小于 1 时鼓励重复，1 关闭 |
| `--repeat-last-n N` | 64 | 查看最近 N 个 ID，包含提示词与本轮已生成内容。0 使用全部历史 |
| `--seed N` | 未指定 | 无符号 64 位整数，0 也有效。未指定时随机采样从系统获取种子 |

先做重复惩罚。窗口中同一 ID 只调整一次，非负分数除以 R，负分数乘以 R。例如 R 为 2 时，4 变成 2，−1 变成 −2。温度为 0 时直接取调整后的最高分。正温度下依次执行 Top-K、温度缩放与 softmax、Min-P、Top-P，再从归一化分布抽样。若最大概率为 0.4，Min-P 为 0.1，则低于 0.04 的候选会被移除。原始 logits 始终保留给诊断回调。

C++ 调用方通过 [GenerationOptions](include/lumen/engine.hpp) 配置同一组参数。每次 `generate` 都有独立的随机数状态，包括交互程序的每一轮。相同实现、输入、参数和种子可复现，后端数值差异可能改变采样结果。

```cpp
lumen::GenerationOptions options;
options.sampling = {.temperature = 0.8, .top_k = 40, .top_p = 0.95, .seed = 42};
options.sampling.min_p = 0.05;
options.sampling.repeat_penalty = 1.1F;
const auto result = engine.generate(prompt, options);
```

想单独观察候选概率，可以调用 [sampling_distribution](include/lumen/sampler.hpp)。它只计算分布，不消耗随机数。启用重复惩罚时，将按时间顺序排列的历史 ID 作为第三个参数传入。对照[手算示例](ROADMAP.md#m34-采样系统)和[单元测试](tests/sampler_test.cpp)可检查过滤顺序。

### M3.5 实验：观察跨轮复用

运行默认测试后，可以用两层微型 GGUF 观察预填充。以下命令将回答写到标准输出，复用统计写到标准错误。

```sh
printf 'x\ny\n' | ./build/lumen-cli build/tests/session.gguf --show-reuse
# 第一轮回答 bc，统计 [reused=0 prefill=3]
# 第二轮回答 bc，统计 [reused=5 prefill=4]
```

第一轮提示词有 3 个 ID。模型依次预测 b、c、EOS。为了预测 EOS，它已经处理过 b 和 c，所以后端位置是 5。第二轮模板保留这 5 个 ID，9 个提示词 ID 中只需再计算 4 个。加上 `-n 1` 重跑时，第一轮预测 b 就停止，b 尚未回送。第二轮统计变为 `[reused=3 prefill=5]`。

C++ 调用方每轮都传入**完整提示词 ID**。下面使用同一个测试文件的输入，省去聊天模板和分词步骤。

```cpp
#include <lumen/engine.hpp>
#include <array>

int main() {
    lumen::Engine engine{"build/tests/session.gguf"};
    auto session = engine.start_session();
    const std::array<lumen::TokenId, 3> first{87, 261, 64};
    const std::array<lumen::TokenId, 9> next{87, 261, 64, 65, 66, 261, 88, 261, 64};
    const auto a = session.generate(first);
    const auto b = session.generate(next);
    session.reset();
    return a.position == 5 && b.reused_tokens == 5 && session.position() == 0 ? 0 : 1;
}
```

[Session](src/runtime/session.cpp) 保存已经成功前向的 ID。每轮按完整提示词重新初始化采样器，固定种子和重复惩罚的行为与 `Engine::generate` 一致。多个会话共享权重，各自独占序列。单次调用 `Engine::generate` 仍使用临时会话。

| 情况 | 会话的处理方式 |
| --- | --- |
| 已计算的全部 ID 都匹配新提示词开头 | 只处理后缀。后缀为空时直接用当前位置的 logits |
| 历史缩短、模板清理思考段或 BPE 合并改变了已计算的 ID | 重置序列。默认完整重放，开启 M6 前缀缓存时可从匹配的快照恢复 |
| 输入非法、超出上下文、没有生成额度 | 前向开始前结束，保留已有缓存。无额度时结果的 `position` 为 0，可用 `session.position()` 查看保留的位置 |
| 生成中取消、后端或回调抛出异常 | 释放序列。取消时结果保留已输出的 ID 和中断位置。交互程序不提交这一轮，下轮从已完成的消息重放 |
| `session.reset()` 或 `/clear` | 释放会话序列，仍可复用模型权重。请在生成结束后重置，回调中禁止重入同一个会话 |

以下实验中，模板会清理旧回答前的思考标记，第二轮统计为 `[reused=0 prefill=9]`。真实模型能否复用同样取决于模板和分词结果。

```sh
printf '/thinking on\nx\n/thinking off\ny\n' | ./build/lumen-cli build/tests/session.gguf --show-reuse
```

`GenerationResult` 末尾新增 `reused_tokens`。使用结构化绑定读取结果时需绑定四个字段，也可按成员名读取。

### M3.6 实验：定位推理差异

用 CTest 生成的八层模型记录全词表 logits 和各层隐藏向量，随后重放相同的提示词和参考 ID。评估器还会独立运行一次贪心生成，核对输出和停止原因。

```sh
./build/lumen-eval record build/tests/deep.gguf --ids 0,1 \
    --max-new-tokens 3 --top-k 2 --layers > build/deep.reference.json
./build/lumen-eval check build/tests/deep.gguf build/deep.reference.json
```

把参考文件中的 `frames[1].hidden[3][0]` 改为 `1000` 后再检查，报告会给出 `first_difference=3`，对应步骤的 `first_bad_layer=3`。退出码 0 表示通过，1 表示发现差异，2 表示无法完成对照。

使用 `./build/lumen-eval check "$model" --qwen35 --threads 4` 可运行内置的五步抽样对照。完整的 [M3.6 实验说明](eval/README.md)提供独立 llama.cpp 导出命令、参考哈希和报告解读。本次新转出的 0.8B 两份文件均通过五步抽样。32 步全词表对照中，F16 通过，BF16 在位置 10 的 Top-5 集合和位置 12 的贪心 ID 上出现差异。

### M3.7 实验：从一块内存读取一个注意力头

[Tensor](src/core/tensor.hpp) 通过 [Buffer](src/core/buffer.hpp) 独占连续内存。把 [TensorView](src/core/tensor_view.hpp) 传给算子时，只复制指针、形状和步长。下面用 3 个位置、每个位置 2 个头、每个头 4 个特征演示下标含义。在项目根目录运行以下示例只需要 C++20 编译器。

```sh
mkdir -p build
c++ -std=c++20 -Isrc -x c++ -o build/tensor-demo - <<'CPP'
#include "core/tensor.hpp"
#include <iostream>

int main() {
    lumen::Tensor<float> keys{{3, 2, 4}};
    auto head = keys.view().slice(2, 1);
    head.span()[2] = 17.F;

    const auto rows = keys.view().reshape({6, 4});
    std::cout << rows.slice(5).span()[2] << ' ' << keys.view().span()[22] << '\n';
}
CPP
./build/tensor-demo
```

预期输出为 `17 17`。三个索引从 0 开始，元素偏移量是 `(2 * 2 + 1) * 4 + 2 = 22`。切片和 reshape 都借用原存储。需要独立副本时用 `clone(keys)`，已有同形状目标时用 `copy(destination, keys)`。

| 阅读入口 | 形状和生命周期 |
| --- | --- |
| [Shape](src/core/shape.hpp) | 1～4 维，正整数维度，检查元素数与字节数溢出。拥有存储的张量按行连续排列，视图可以指定各轴步长 |
| [投影权重](src/models/qwen35/decoder.cpp) | GGUF 的 `[输入, 输出]` 在内存中按 `[输出, 输入]` 解释，每行对应一个输出通道。合并多个投影时顺序追加整行，无需转置数据 |
| [全注意力](src/models/qwen35/full_attention.cpp) | KV 的形状为 `[位置, KV 头, 特征]`。M6 按位置分页存放，单页内的 KV 头和特征仍然连续 |
| [DeltaNet](src/models/qwen35/delta_net.cpp) | 递推矩阵为 `[V 头, K 特征, V 特征]`。先按 V 头切出矩阵，再按 K 特征取行。卷积核宽度为 1 时，历史向量保持为空 |

类型参数决定元素编码和设备。CPU 使用 `TensorView<const float>` 读权重，使用 `TensorView<float>` 写状态。一维 CPU 算子继续使用 `std::span`。`Float16` 和 `BFloat16` 分别保存两种 16 位编码，现有 GGUF 解码和 FP32 累加规则保持不变。`Device::cuda` 视图没有主机 `span()` 接口。设备分配与传输见 [CUDA Runtime 封装](src/backends/cuda/runtime.hpp)。

运行 `ctest --test-dir build -R '^(Shape|TensorView|Tensor|Broadcast|CpuOps|FullAttention|DeltaNet)\.' --output-on-failure` 可验证边界条件与手算样例。重构前后还做了 [0.8B 零容差对照](eval/README.md#m37-重构回归)。

#### 非连续布局与广播

视图的步长和起始偏移都用**元素个数**表示。二维元素的存储下标为 `offset + i * stride(0) + j * stride(1)`。下面的每一行末尾都有一个填充值 99。通过起始偏移 2 和列步长 -1，逐行从右向左读取有效数据，再给每一行加上同一个偏置向量。

```sh
mkdir -p build
c++ -std=c++20 -Isrc -x c++ -o build/broadcast-demo - <<'CPP'
#include "backends/cpu/broadcast.hpp"
#include <array>
#include <functional>
#include <iostream>

int main() {
    const std::array<float, 8> storage{1, 2, 3, 99, 4, 5, 6, 99};
    const std::array<float, 3> bias{10, 20, 30};
    const lumen::TensorView<const float> x{std::span{storage}, {2, 3}, {4, -1}, 2};
    const lumen::TensorView<const float> b{std::span{bias}, {3}};
    const auto y = lumen::cpu::broadcast_binary(x, b, std::plus<>{});
    for (auto value : y.view().span()) {
        std::cout << value << ' ';
    }
    std::cout << '\n';
}
CPP
./build/broadcast-demo
```

预期输出为 `13 22 31 16 25 34`。输入视图都借用原存储，[逐元素运算](src/backends/cpu/broadcast.hpp)只为输出分配内存。

- `broadcast_shape(a, b)` 从末轴对齐，缺少的前导轴按 1 处理。每对维度必须相等或至少有一个为 1。例如 `[2, 1, 4]` 和 `[3, 1]` 得到 `[2, 3, 4]`。标量可用 `[1]` 表示。
- `b.broadcast_to({2, 3})` 返回只读视图，步长为 `[0, 1]`。两行共享同一个偏置向量。手动提供的步长也可能使下标重叠，读取重叠窗口时请使用 `TensorView<const T>`。
- `transpose(a, b)` 交换两轴，`permute({2, 0, 1})` 重排轴。`strided_slice(axis, first, count, step)` 从指定下标起取 count 个元素，支持负步长。所有变换都不复制数据。
- `at(i, j)` 按多维坐标访问，`flat(k)` 按逻辑行优先顺序访问。只有连续视图能取 `span()` 或直接改变形状。需要展平转置结果时，先用 `auto dense = lumen::contiguous(view)` 得到独立副本，再取 `dense.view()`。借用期间应保持底层存储有效。

### 0.8B 半精度权重与对照测试

[WeightReader](src/io/weight_reader.cpp) 读取每个张量的类型。GGUF 的 `f16` 表示 IEEE FP16。嵌入、解码层与低内存投影按最多 16,384 个元素分块将半精度转换到 FP32，F32 张量直接读取。启用半精度投影缓存时保留原始 16 位数据，在计算时转换。CPU 运算与 KV 缓存仍使用 FP32。

可选的 [GoogleTest 对照用例](tests/reference_test.cpp) 每次接收一份完整的 0.8B GGUF，按完整文件 SHA-256 选择对应的 logits 基准，支持下表和 [M3.6 实测](eval/README.md#08b-实测)中的四份文件。以下命令假设两份文件都在当前目录。只验证一种格式时，保留循环中的对应名称即可。测试不会下载模型。

```sh
for precision in BF16 F16; do
    dir="build-reference-$precision"
    cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release \
        -DLUMEN_TEST_MODEL="$PWD/Qwen3.5-0.8B-$precision.gguf"
    cmake --build "$dir" --target lumen_reference_tests --parallel
    ctest --test-dir "$dir" -L reference --output-on-failure
done
```

- 无需真实权重的 [WeightReader 测试](tests/weight_reader_test.cpp) 在同一文件中覆盖 BF16 和 F16 各 65,536 个位模式，包括符号零、非正规数、无穷和 NaN。
- 分词基准使用 Hugging Face tokenizers 0.22.2 与 [Qwen 官方词表和分词配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/tokenizer.json)。开发时另做了 1,013 条混合文本对照，ID 全部一致。仓库保留了其中的代表性输入。
- 聊天基准使用 Jinja2 渲染 GGUF 原始模板，启用 `trim_blocks` 和 `lstrip_blocks`。用上面的官方分词器对完整文本编码，禁用额外特殊标记。核对“你好”的 13 个输入 ID、思考开关、历史思考段清理与换行。
- 两份文件的嵌入抽样均以独立解码结果为准。第 24,031 号元素在 F16 中为非正规数，单独校验舍入结果。第 0 行与第 0、1、248045 行的点积以双精度累加，允许 FP32 结果与基准相差 `1e-6`。
- M2 使用相同版本 GGUF 的前四层全部 53 个张量和四行输入嵌入，独立用 NumPy FP64 按整段输入计算参考值。BF16 样本开发时逐元素比较 4 个位置的 16 份隐藏向量及其缓存，隐藏向量最大绝对误差为 `4.90e-6` 以内，缓存最大绝对误差为 `2.36e-5` 以内。F16 的前四层回归沿用这些 BF16 检查点和原有容差。
- 仓库中的 `FourTokenDecoderTraceAndReset` 回归测试保存每个位置、每层的输出首元素、输出与缓存的范数，并校验重置后所有隐藏向量能逐元素复现。默认单元测试另外覆盖合并和拆分的投影权重、不同 K/V 头数以及请求隔离。

以下为早期两份 GGUF 的独立实验记录。两份实测文件各有 335 个张量，其中 195 个为对应的半精度格式，140 个为 F32。`block_count=25` 包含末尾一个 MTP 模块。Lumen 核对 `nextn_predict_layers=1` 和最后一块的 `nextn.eh_proj.weight`，跳过该模块，只执行 24 层主干。M0 表中 320 个张量的旧版文件没有这个附加模块。

| Qwen3.5-0.8B 权重 | GGUF 的 SHA-256 | 相对同文件 llama.cpp 的最大 logits 绝对误差 |
| --- | --- | ---: |
| BF16 | `0725dd436546a8e3cefd6b1841e13262c5ee32c98ec30747e98e508fca6a5565` | 0.06960 |
| F16 | `5eed180da446ad3abab6defd4b9775c7fb33cf87530fa742a82e6c8b789421e0` | 0.01123 |

使用 [llama.cpp 781dbc5ac](https://github.com/ggml-org/llama.cpp/commit/781dbc5ac98921dbdb5e5b2ec5b7a50960e937d4) 离线生成参考值。CPU 4 线程，FP32 KV，上下文 512，关闭 Flash Attention，逐个输入 ID。提示词为 `114033,134780,96948`，随后两端都输入参考端贪心选出的 ID。

- 对每份文件分别比较了 34 个位置上各 248,320 个 logits。每个位置的贪心 ID 和 Top-5 集合都与对应参考值相同，独立生成的 32 个新 token 也逐项一致。这组结论仅适用于上述样本与输入。
- `SessionSuffixMatchesFullVocabularyReplay` 在第二轮对照增量执行与完整重放的全词表 logits、输出 ID 和停止原因。
- `DefaultAndTopOneMatchGreedyContinuation` 检查默认参数和正温度 Top-K=1 在同一个提示词下是否生成参考的前 5 个 ID。
- `FullDecoderOnFixedGreedyHistory` 保留前 5 次生成决策的对照数据。每步校验贪心 ID、Top-5 集合，以及这 5 个 ID、ID 0 和 EOS 的原始分数，抽样分数的绝对容差为 0.05。

## 单卡 CUDA 推理

默认构建只启用 CPU。启用 CUDA 需要支持 C++20 的 NVCC 和 NVIDIA GPU。下例在 RTX 3060 Ti 上使用架构号 86。其他显卡请替换架构号，或省略 `CMAKE_CUDA_ARCHITECTURES` 使用编译器默认值。CPU 仍为默认后端，指定 `--device cuda` 后若设备不可用会直接报错。

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
    -DLUMEN_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure

model=/path/to/Qwen3.5-0.8B-F16.gguf
./build-cuda/lumen generate "$model" --device cuda --ids 114033,134780,96948 --max-new-tokens 5
./build-cuda/lumen chat "$model" --device cuda --prompt "中国的首都是哪里？" --thinking off
./build-cuda/lumen-cli "$model" --device cuda --show-reuse
./build-cuda/lumen-bench "$model" --device cuda -p 128 -n 32 -w 1 -r 3 -o json
```

CUDA 后端使用手写 kernel，依赖 CUDA Runtime，不链接 cuBLAS。加载时由主机按块或按层解码 GGUF，将 FP32 权重上传一次。共享词嵌入和输出投影的模型只保留一份表。推理时权重、工作区、KV、卷积历史和递推矩阵都在显存中。分词、模板、调度和采样仍在主机上执行，每次采样前回传全词表 FP32 logits。使用 `--layers` 评估时还会显式回传各层隐藏向量。

C++ 调用方可通过[后端工厂](include/lumen/cuda_backend.hpp)选择预填充块大小。每个会话有独立的流和缓存。同一模型的多个会话仍需串行调用。

```cpp
#include <lumen/cuda_backend.hpp>
#include <lumen/engine.hpp>

lumen::Engine engine{lumen::make_cuda_backend(model_path, 32)};
auto session = engine.start_session();
auto result = session.generate(prompt_ids);
```

| 阅读入口 | 观察重点 |
| --- | --- |
| [设备内存与流](src/backends/cuda/runtime.hpp) | 设备缓冲区独占显存，传输与 kernel 使用显式流，返回主机数据前同步 |
| [矩阵乘](src/backends/cuda/matrix.cu) | 单 token 的 GEMV 每个 warp 计算一行。多 token 的 GEMM 用 16×16 共享内存分块计算 `X Wᵀ`，边缘补零 |
| [基础算子](src/backends/cuda/ops.cu) | RMSNorm、L2Norm、Softmax 按行归约。RoPE 仅旋转前缀，逐元素运算支持广播与带步长的输入 |
| [全注意力](src/backends/cuda/attention.cu) | 拆分交错的 Q 和门，旋转 Q/K，按位置写入 KV，分组读取可见前缀 |
| [DeltaNet](src/backends/cuda/delta_net.cu) | 每个通道维护卷积历史，每个 V 头独立按列更新递推矩阵，按 K 头数循环映射 |
| [整模前向](src/models/qwen35/cuda_model.cpp) | 默认每块最多 32 个 token，投影和 FFN 成批计算，注意力依次更新状态。按需添加 KV 页，重置时归还页和递推状态槽 |

预填充块大小设为 1 可观察逐 token 路径。设置 `should_stop` 的请求会逐个处理提示词 ID，以便在每步之间检查取消。交互程序采用这条路径。基准测试的预填充和解码计时包含流同步，`peak_rss_mib` 只表示主机常驻内存，`--profile` 和多线程行并行仅供 CPU 使用。

实测范围为 Qwen3.5-0.8B 的两份半精度 GGUF，参见[整模数值、显存与吞吐记录](eval/README.md#单卡-cuda-对照)。显存预算需按 FP32 权重计算。更大模型和量化文件尚未验证。

## 手写 FlashAttention

`--flash-attn on` 为全注意力层启用分块在线 Softmax。默认值为 `off`，可以随时用同一组输入对照标准实现。两端都使用 FP32，保留 GQA、部分 RoPE、输出门和分页 KV。DeltaNet 层的卷积和递推不变。

```sh
model=/path/to/Qwen3.5-0.8B-F16.gguf
./build/lumen-cli "$model" --device cpu --flash-attn on
./build-cuda/lumen-cli "$model" --device cuda --flash-attn on
./build-cuda/lumen chat "$model" --device cuda --flash-attn off --prompt "中国的首都是哪里？" --thinking off
```

`lumen generate`、`lumen chat`、`lumen-cli`、`lumen-bench` 和 `lumen-eval` 共用这个开关。`lumen trace` 只在 CPU 上运行，把开关放在输入参数之后。C++ 接口在建模时选择模式，同一模型的所有会话和前缀快照共用该模式。

```cpp
lumen::CpuModel cpu{model_path, 1, {}, lumen::AttentionMode::flash};
auto gpu = lumen::make_cuda_backend(model_path, 32, {}, lumen::AttentionMode::flash);
```

[CPU 实现](src/models/qwen35/full_attention.cpp)每次处理一个查询和最多 32 个键。[CUDA 实现](src/backends/cuda/attention.cu)在一个线程块内为同一头的最多 4 个查询共享 K/V 读取，融合点积、因果遮罩、在线归一化、加权求和和输出门。解码时每个请求只处理自己的一个查询。两端都省去随上下文增长的分数缓冲区，KV 缓存的大小不变。浮点归约顺序会改变，详见[计算过程、正确性对照与吞吐实测](bench/flash-attention.md)。

## M5 多请求推理

[离线示例](examples/schedule.cpp)用两个活跃槽位、每轮 4 个输入位置、单条提示词每轮最多 3 个位置，演示等待、补位和取消。可以直接用测试生成的微型 GGUF 观察调度过程。

```sh
cmake --build build --parallel
ctest --test-dir build -R 'make_fixtures|schedule_example' --output-on-failure
./build/lumen-schedule build/tests/deep.gguf
```

| 轮次 | 请求 1 | 请求 2 | 请求 3 |
| --- | --- | --- | --- |
| 1 | 预填充 3 个位置 | 输入 1 个 ID，输出首个 token 并结束 | 在两轮之间提交 |
| 2 | 再处理 3 个位置，随后被取消 | 已释放 | 处理第 1 个位置 |
| 3 | 返回取消事件，位置仍为 6 | | 处理第 2 个位置，输出首个 token |
| 4～5 | | | 逐个输入上次输出的 token，完成生成 |

### C++ 接口

[Engine](include/lumen/engine.hpp) 的 `submit` 复制提示词和生成选项，返回请求 ID。回调中引用的外部对象需保持有效。调用方在同一线程上驱动 `step()`，每次调用完成一轮。可以在两轮间追加请求或调用 `cancel(id)`。取消立即释放序列，在下一轮交付一次结束事件。请勿在生成回调内重入引擎。

```cpp
lumen::SchedulerOptions limits{.max_sequences = 4, .max_batched_tokens = 128,
                               .prefill_chunk = 32};
lumen::Engine engine{lumen::make_cuda_backend(model_path), limits};
const auto a = engine.submit(first_prompt);
const auto b = engine.submit(second_prompt);
while (engine.has_pending_requests()) {
    for (const auto& event : engine.step()) {
        if (event.error)
            std::rethrow_exception(event.error);
        if (event.token)
            std::cout << event.id << " " << *event.token << '\n';
        if (event.finished())
            std::cout << event.id << " finished\n";
    }
}
```

每个被调度的请求每轮收到一个事件。部分预填充可以没有输出。最后一个 token 和结束原因可以同时出现，EOS 只报告结束原因。错误由对应事件的 `error` 携带，示例选择立即抛出。实际调用方也可以记录该错误后继续处理其余请求。一次设备批量前向失败时，整组参与计算的序列都会被丢弃，避免重试已写入的状态。

只关心完整输出时，使用 `engine.generate_batch(requests)`。它在独立队列内执行，按输入顺序返回结果，已有的公开队列保持原状。参数错误在执行前抛出。执行期错误在其余请求完成后重新抛出。并发上限对每个队列分别生效。多轮对话可继续用 `Session::generate()` 复用已完成的前缀。

### 从调度到计算

1. [Turn](src/runtime/turn.cpp) 持有采样器和本轮生成进度。最后一个提示词位置可以直接采样，只有下一轮前向才会把采样结果写入序列。
2. [Scheduler](src/runtime/scheduler.cpp) 按到达顺序填满空位，等待请求无需分配后端序列。每轮为后面的活跃请求各预留一个输入位置。预算不足时，已处理请求排到队尾。每条请求每轮最多处理一个提示词块或一个解码位置。
3. [Backend](include/lumen/backend.hpp) 默认按请求串行执行。CPU 和已有的自定义后端可直接使用。调度器按后端的 `decode_capacity()` 拆分解码批次，单行走原有的 `step()`。
4. [CUDA 前向](src/models/qwen35/cuda_model.cpp) 借用第一条序列的流和工作区。解码时，每行对应不同的请求。注意力投影和 FFN 使用手写 GEMM，各行按自己的位置访问 KV、卷积历史和递推矩阵。每层结果写回对应序列，完成同步后逐请求输出 logits 并在主机采样。当前跨请求合并限于解码，预填充按请求分块执行。

[多请求实验记录](bench/scheduling.md)给出实际批宽、数值对照、显存、延迟和吞吐测量方法。

## M6 分页缓存与前缀复用

CPU 和单卡 CUDA 默认使用分页 KV 和可回收的 DeltaNet 状态槽。一个模型实例持有一个[缓存池](src/models/qwen35/cache.hpp)，不同模型之间不共享。默认每页 16 个位置，页长最多为模型上下文长度。默认不限制缓存池字节数，跨请求前缀复用需要显式开启。

### 一个分叉实验

以下命令使用测试生成的微型模型，提交 3 个长度为 5 的提示词，其中前 4 个 ID 相同。

```sh
./build/lumen-bench build/tests/deep.gguf --num-requests 3 --batch-size 2 \
    -p 5 -n 2 --shared-prefix 4 --page-tokens 2 --prefix-cache 4 \
    --cache-mib 1 --trace-schedule -w 0 -r 1 -o json
```

第一条请求依次完成两页，分别在位置 2 和 4 留下快照。第二条请求从位置 4 恢复，只需计算最后一个提示词 ID。第三条请求同样命中。JSON 中 `cache.measured_hits` 为 2，`cache.measured_reused_tokens` 为 8。调度日志中的 `processed` 只统计本轮新计算的位置，`reused` 是整条请求的复用长度。

### C++ 配置

```cpp
#include <lumen/cuda_backend.hpp>
#include <lumen/engine.hpp>

lumen::CacheOptions cache{
    .page_tokens = 16,
    .max_bytes = 192ULL * 1024 * 1024,
    .max_prefixes = 4
};
lumen::Engine engine{lumen::make_cuda_backend(model_path, 32, cache)};
auto first = engine.generate(prompt);
auto second = engine.generate(prompt);
const auto stats = engine.cache_stats();
engine.clear_cache();
```

CPU 可用 `std::make_unique<lumen::CpuModel>(model_path, 1, cache)` 作为后端。CUDA 工厂的第二个参数为投影工作区行数，调度器的 `prefill_chunk` 控制每轮可处理的位置数，`page_tokens` 控制存储粒度。三者可以不同。

- **分页 KV**。逻辑位置 t 落在第 `t / page_tokens` 页的第 `t % page_tokens` 行。每页包含所有全注意力层该区间的 K 和 V。[CPU](src/models/qwen35/full_attention.cpp) 和 [CUDA](src/backends/cuda/attention.cu) 直接按页读写，扩展上下文时只需新增页和更新页表。CPU 的 `layer()` 诊断接口按需拼出连续的 KV 视图。
- **状态槽**。每条计算中的序列独占卷积历史和递推矩阵。每份快照额外占用一个槽，保存相同位置的线性注意力状态和各层最新隐藏向量。因此完整提示词命中时可以直接计算 logits。恢复时复制可变状态和隐藏向量，已完成的 KV 页共享只读，分叉后使用独立的新页。
- **匹配规则**。会话优先使用仍然完整匹配的本地状态。新建或重置的序列按精确 ID 匹配最长的已存提示词前缀。仅在预填充完成整页时保存，未满一页的尾部重算。生成出的 ID 不会自动创建共享快照。每个请求从完整提示词初始化自己的采样器。
- **释放和淘汰**。请求结束或取消后释放自己的页引用和状态槽。已发布的完整快照仍可使用。超过上限时淘汰最近最少使用的快照。最后一个引用释放后，页回到池中。`engine.clear_cache()` 删除快照、释放空闲缓冲区，保留活跃请求及累计统计。若输入不能在调用者间共享，应关闭跨请求复用或隔离模型实例。
- **预算范围**。`max_bytes` 覆盖 KV 页和固定状态槽，包括池中空闲的缓冲区。权重、算子工作区、页表、提示词元数据和诊断副本另计。申请空间时先释放空闲缓冲区，再按需淘汰快照。放不下可选快照时跳过保存，放不下活跃状态时报告 `CacheExhausted`。批量解码在合并前逐请求预留缓存，预算不足的请求通过 `event.error` 报错，其他请求可继续。

[实验记录](bench/cache.md)列出了缓存开销、命中收益和完整重放对照。

## 第一个可用版本

**v0.1 在 CPU 上用一个 Qwen3.5-0.8B GGUF 文件完成单请求、纯文本、贪心生成。** 读者可以查看输入 token、逐层张量形状、状态占用和下一 token 的候选分数。保留这条参考路径，CUDA、量化和批处理都用它做对照。

| 范围 | 设计选择 |
| --- | --- |
| 模型 | Qwen3.5 Dense 文本主干，按 0.8B、2B、4B、9B 逐个验证，当前规划上限为 9B。暂缓视觉、视频、MoE 和多 token 预测（MTP） |
| 输入 | 仅 GGUF。先支持单文件、小端 v3，从同一文件读取配置、权重和词表。后续按大模型样本需要支持分片 GGUF |
| 执行 | CPU 或单张 NVIDIA GPU。每次运行选择一个后端，不做多卡、分布式或跨设备拆层 |
| 使用方式 | 离线 CLI 和小型 C++ API 支持聊天消息、原始文本和 token ID。`lumen-cli` 支持多轮流式输出，C++ API 支持多请求推理 |
| 工程 | C++20、CMake、GoogleTest、CTest。CUDA 可选，CPU 构建无需 CUDA Toolkit。推理运行时不依赖 Python、PyTorch 或 llama.cpp |

启用 CUDA 的构建支持以下两条命令。

```sh
lumen generate model.gguf --device cpu --prompt "春天的第一场雨" --max-new-tokens 32 --greedy
lumen generate model.gguf --device cuda --prompt "春天的第一场雨" --max-new-tokens 32 --greedy
```

## 教学主线：跟踪一个 token

先写一个容易单步调试的循环。空状态下按顺序读入提示词的所有 token（prefill），用最后一个位置的 logits 采样出首个新 token。此后每次把刚生成的 token 送回模型（decode），直到遇到停止标记、生成上限或上下文边界。状态中的位置计数只统计已完成前向的 token，刚采样出来的 token 要到下一次前向才写入状态。

```text
加载    GGUF → 模型配置、只读权重、分词器
聊天    消息列表 → GGUF 聊天模板 → 提示词文本
输入    文本 → 分词器 → 提示词 token IDs
前向    token ID → Embedding → N 个解码层 → RMSNorm → 输出投影 → logits
生成    logits → 采样 → 新 token → 检查停止条件 → 结束或进入下一次前向
```

每个解码层都先做 RMSNorm，进入对应的注意力分支并加上残差，再做 RMSNorm、SwiGLU 前馈层和第二次残差相加。Qwen3.5 的 Dense 指前馈层采用稠密网络，**注意力仍然是混合结构**。

| 分支 | 一步计算的重点 | 每层、每请求保留的状态 |
| --- | --- | --- |
| Gated DeltaNet（线性注意力） | Q/K/V 投影、因果深度卷积、Q/K 归一化、衰减与更新门、递推、门控归一化和输出投影 | 卷积历史与递推矩阵，大小不随序列长度增长 |
| Gated Attention（全注意力） | 按头拆分 Q 与门控、Q/K RMSNorm、部分维度 RoPE、因果 GQA、输出门控和投影 | 已处理位置的 K/V，随上下文长度增长 |

以 0.8B 为例，前四层依次为三层 Gated DeltaNet 和一层全注意力，共重复六次。第一个分组就能展示两类状态。建议把“跑完前四层并观察状态变化”作为第一次模型实验。[官方配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)和 [llama.cpp 的 GGUF 实现](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp)可供对照。

### 一个可以手算的内存实验

在 0.8B 上，假设 KV 用 16 位，递推矩阵和卷积历史用 FP32，卷积只保留最近三个输入。单请求的状态预算如下。

| 状态 | 计算 | 占用 |
| --- | --- | ---: |
| KV | 6 层 × K/V 两份 × 2 个 KV 头 × 256 维 × 2 字节 | 12 KiB/token |
| 递推矩阵 | 18 层 × 16 个 V 头 × 128 × 128 × 4 字节 | 18 MiB |
| 卷积历史 | 18 层 × 3 步 × 6144 通道 × 4 字节 | 约 1.27 MiB |

因此 4096 个位置的状态约为 **67.27 MiB**，另计权重、临时缓冲区和运行库开销。当前 CPU 和 CUDA 后端均使用 FP32 KV，KV 部分翻倍，4096 个位置的三项状态数据合计约 115.27 MiB。运行时按需增长，实际分配按整页计算。[4096 个位置的 CUDA 实验](eval/README.md#单卡-cuda-对照)同时记录了进程显存用量。

## 算子 Trace 与可视化

在测试生成微型模型后运行以下命令，直接用浏览器打开导出的 HTML。选择输入位置和解码层，点击节点查看输入依赖、输出形状、统计量和耗时。

```sh
./build/lumen graph build/tests/deep.gguf --format html > graph.html
./build/lumen trace build/tests/deep.gguf --ids 0,1,2,1,0 --page-tokens 2 --format html --check-finite > trace.html
./build/lumen trace build/tests/deep.gguf --ids 0 --layer 3 --format json --log-level debug > layer.json 2> trace.log
```

打开 `trace.html`，切换到**历史状态**，点击播放或按箭头单步前进。第 3 层 KV Cache 每步追加一对 K、V，第 0 层 DeltaNet 则滑动卷积窗口、更新固定大小的矩阵。点击矩阵中的格子可以连续观察衰减、写入修正和本步差值。详见[五个 token 的历史状态实验](examples/debugging.md#2-追踪五个-token-的历史状态)。

原有逐层摘要保持不变。加 `--trace-ops` 可在终端查看逐算子结果。`--check-finite` 遇到 NaN 或无穷时记录首个异常节点并停止。详见[调试实验](examples/debugging.md)，包括数值复算、异常样本、日志级别、Chrome Trace、Graphviz 和 C++ 回调。

## CPU 内存规划

```sh
ctest --test-dir build -R '^make_fixtures$' --output-on-failure
./build/lumen memory build/tests/deep.gguf --layer 0
./build/lumen memory build/tests/deep.gguf --format html > build/memory.html
./build/lumen trace build/tests/deep.gguf --ids 0,1,2 --strategy best-fit --alignment 64 \
    --format html > build/trace-memory.html
```

打开报告，在第 0 层的第 4 步查看 DeltaNet 的两个橙色 Scratch 区间。前进一步，观察它们如何释放。切换起点对齐，比较同时存活峰值和工作区容量。点击「试试双空隙例图」，可以在同一字节刻度下看到 First Fit 用了 96 B，Best Fit 用了 64 B。真实模型上两种策略可能只改变地址。详见[动手实验](examples/memory-plan.md)。

CPU 解码层使用[内存规划器](include/lumen/memory_plan.hpp)，每条序列在各层和 token 之间复用一块 FP32 工作区。`memory` 和 `trace` 支持 `--strategy first-fit|best-fit`、`--alignment N`（4 到 4096 字节的 2 的幂）和 `--flash-attn on|off`，默认使用 First Fit、4 B 对齐和标准注意力。`trace` 按命令行配置执行。完整 Trace 和静态图 HTML 也提供「内存规划」，页面中的切换只改变展示的预计算布局。

## 模型与计算图

```sh
# 生成微型 GGUF，查看 Qwen3.5 逐层依赖，再运行独立的三词元课堂模型
ctest --test-dir build -R '^make_fixtures$' --output-on-failure
./build/lumen graph build/tests/deep.gguf
./build/lumen-graph-example build/tests/classroom.gguf
```

[ModelRegistry](include/lumen/model.hpp) 按 GGUF 的 `general.architecture` 选择模型。内置架构目前仅有 `qwen35`。输入 token ID 的生成、聊天、评测和基准使用统一加载入口。`lumen graph` 直接读取模型定义，打印解码层的算子、输入 ID 和输出宽度，无需创建设备后端。

[ComputeGraph](include/lumen/graph.hpp) 在构建时检查依赖，执行时按拓扑顺序调用后端算子。每层的 `%0` 是输入，最后一个节点产生该层的输出。Embedding 和按需执行的词表投影位于解码层图之外。详见[接入新模型的完整示例](examples/graph-model.md)。

## 模块与所有权

按数据流组织代码。`Session` 与多请求调度器共用一套分步生成逻辑。

| 计划目录 | 责任与边界 |
| --- | --- |
| `include/lumen/`、`apps/` | 对外提供模型加载、生成参数和结果。CLI 负责解析参数、展示结果与错误 |
| `src/io/` | 用 ggufpp 读取文件，建立名称、形状和编码索引，检查权重范围并分批读入 |
| `src/chat/` | 从 GGUF 加载模板，使用 Minja 渲染消息。公共接口不依赖第三方类型 |
| `src/tokenizer/` | 从 GGUF 构建分词器，负责文本与 ID 转换。聊天模板和停止策略单独处理 |
| `src/core/` | `Buffer` 拥有内存，`TensorView` 借用数据并记录形状、布局、类型和设备。只实现模型用到的操作 |
| `src/models/qwen35/` | 解析模型配置和权重，构建 CPU 与 CUDA 共用的[解码层计算图](src/models/qwen35/graph.cpp)，分别绑定后端算子 |
| `src/backends/cpu/`、`src/backends/cuda/` | 共享算子语义和形状约定。CPU 保留朴素参考实现，CUDA 的矩阵乘、归约、注意力与逐元素运算都使用手写 kernel |
| `src/runtime/` | `Engine` 和各个 `Session` 共享 `Backend`，每个会话独占一个 `BackendSequence`。序列管理位置、KV、卷积和递推状态。[采样模块](src/runtime/sampler.cpp)根据后端返回的 logits 选择下一个 ID |
| `tests/`、`examples/`、`bench/` | 小张量单测、真实模型对照、逐层跟踪示例和分阶段性能测量 |

遵循 [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines)。文件、内存和 CUDA stream 用 RAII 管理，优先值语义和独占所有权。主机连续区间用 `std::span`，设备视图禁止主机解引用。显式传递请求状态，避免全局可变上下文。每个算子写明维度顺序、累加精度、是否允许原地修改。错误应给出层号、张量名、预期值和实际值。

## 先解决三个兼容性问题

### 1. 读懂 GGUF 与执行权重是两步

[ggufpp](https://github.com/GaoXiangYa/ggufpp) 负责结构解析、范围检查和读取原始字节。Lumen 负责模型字段、维度顺序、权重共享、数值转换和反量化。先做 `inspect`，在分配大块内存前列出所有缺失张量、形状错误和无法执行的编码。

已用本地 ggufpp 核对 [Unsloth 0.8B BF16 样本](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-BF16.gguf) 的文件头和张量目录。以下数据可直接用作首个验收样例，尚未校验完整权重内容。

- 架构为 `qwen35`，共 320 个张量，其中 187 个 BF16、133 个 F32，权重数据约 1.40 GiB。按张量类型选择读取路径。
- `token_embd.weight` 的 GGUF 维度为 `[1024, 248320]`，没有单独的 `output.weight`。该样本的输出投影使用词嵌入权重，启用缓存时只为投影保留一份重排后的半精度表。
- `blk.0.attn_qkv.weight` 为 `[1024, 6144]`，`blk.3.attn_q.weight` 为 `[1024, 4096]`。后者含查询和门控，两者需要按头拆分。用非方阵测试识别转置错误。

### 2. 只给一个 GGUF，也要能正确分词

从 `tokenizer.ggml.*` 读取词表、合并规则、token 类型和 EOS ID。样本的 `model` 为 `gpt2`，`pre` 为 `qwen35`。[分词器](src/tokenizer/tokenizer.cpp) 先识别特殊标记，再用 ICU 对普通文本做 NFC 规范化，按 Qwen3.5 的 Unicode 正则划分片段。[字节级 BPE](src/tokenizer/byte_bpe.cpp) 在每个片段内按 GGUF 记录的优先级合并。解码时先拼接字节，避免拆开一个跨 token 的字符。运行时只读取一个 GGUF 文件。

### 3. 同一套代码覆盖四种尺寸

下表来自各尺寸官方文本配置，作为测试依据。运行时从 GGUF 读取层布局、头数、旋转维度、卷积参数和投影形状，校验相互关系。优先读取显式层类型，否则根据全注意力间隔推导，并与层权重核对。

| 官方配置 | 主干层数 | 隐藏维度 | 全注意力 Q/KV 头 | 线性注意力 K/V 头 |
| --- | ---: | ---: | ---: | ---: |
| [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) | 24 | 1024 | 8 / 2 | 16 / 16 |
| [2B](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json) | 24 | 2048 | 8 / 2 | 16 / 16 |
| [4B](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) | 32 | 2560 | 16 / 4 | 16 / 32 |
| [9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json) | 32 | 4096 | 16 / 4 | 16 / 32 |

在小张量测试中提前覆盖线性注意力 K/V 头数比 1:1 和 1:2，以及独立输出权重和共享权重。对每个尺寸分别记录“目录校验通过”“CPU 生成通过”“CUDA 生成通过”和对应编码，只有实测通过的组合才列为支持。

## 交付路线与验收

详细范围与验收条件见[开发计划](ROADMAP.md)。当前已在 0.8B 上验证[多请求推理](#m5-多请求推理)和[分页缓存与前缀复用](#m6-分页缓存与前缀复用)。量化、CPU 性能调优和更大模型适配后移，`lumen-server` 暂不排期。

| 阶段 | 交付物 | 怎样确认做对了 |
| --- | --- | --- |
| M0 · 查看模型（已完成） | CMake、CPU 构建、CTest、ggufpp 接入、`inspect` | 复现样本目录与状态预算。错误架构、缺失权重、错误维度有明确诊断 |
| M1 · 文本与权重（已完成） | `tokenize`、token ID 入口、BF16/F16/F32 加载、嵌入与输出投影 | 中英文、空白、数字、emoji、特殊 token 的 ID 与参考实现逐项一致。抽查嵌入和投影数值 |
| M2 · 前四层（已完成） | CPU FP32 参考算子、两类注意力、残差和 FFN、逐层跟踪 | 用固定 token 序列核对第 0 至 3 层输出、卷积历史、递推矩阵和 KV。重复清空状态可复现 |
| M3 · v0.1（已完成） | 0.8B 全模型、单请求生成、贪心采样、停止条件 | 对同一 GGUF 和固定输入逐步比较 logits。覆盖首 token、连续生成、EOS、长度上限和上下文越界 |
| M3.1 · 聊天模板（已完成） | GGUF 模板渲染、单轮 `chat` 命令、多轮流式 `lumen-cli`、思考模式控制 | 对照 Jinja2 渲染字节与官方分词器 ID，验证特殊标记和真实模型 EOS |
| M3.2 · CPU 性能基准（已完成） | `lumen-bench`、预热与重复测量、分阶段计时、表格和 JSON 报告 | 验证统计公式、重置与边界条件。对照两种半精度权重下单线程、多线程与普通生成的输出 ID |
| M3.3 · 后端抽象（已完成） | 可注入的 `Backend`、独立请求序列、`lumen::runtime` 和外部 CMake 示例 | 不依赖 GGUF 即可运行自定义后端。对照默认与显式 CPU 入口，验证预填充、取消、流式回调和错误恢复 |
| M3.4 · 采样系统（已实现） | [采样模块](include/lumen/sampler.hpp)支持贪心、Temperature、Top-K、Top-P、Min-P、重复惩罚和随机种子 | 手算候选分布，检查固定种子复现和默认贪心回归 |
| M3.5 · 会话管理（已实现） | 跨轮序列、前缀核对、上下文与取消恢复 | 与完整重放对照，核对 KV、卷积历史和递推状态的一致性 |
| M3.6 · 正确性评估（已实现） | [固定历史回放和独立生成](eval/README.md)，按模型哈希匹配参考 | 对比全词表、Top-K、贪心 ID 和停止原因。通过人为扰动验证位置和层号 |
| M3.7 · 基础张量与内存（已实现） | [张量与零拷贝视图](src/core/tensor.hpp)、[非连续布局与广播](#非连续布局与广播)，迁移 CPU 投影、KV 与 DeltaNet | 检查形状、借用和越界。两份 0.8B 权重重构前后逐层与全词表零容差回归通过 |
| M4 · 单卡 CUDA（已实现） | [手写 CUDA 算子与分块预填充](#单卡-cuda-推理)，权重与状态常驻显存 | 与 CPU 对照各层及多步 logits。一次输入、不同分块和逐 token 输入在容差内一致，记录峰值显存 |
| M5 · 多请求推理（已实现） | 单请求分步执行、增量事件、连续批处理、分块调度与 CUDA 批量解码 | 对照独立执行，验证请求取消、槽位复用和状态隔离，测量排队时间、首 token 延迟和吞吐 |
| M6 · 缓存管理（已实现） | 分页 KV、DeltaNet 状态槽、内存预算与跨请求前缀复用 | 复用点的 KV、卷积历史和递推状态一致。覆盖资源不足、分叉和回收 |
| 暂缓 · 量化与模型适配 | 先用 0.8B Q4_1 验证，再支持 Q8_0、Q4_0 与 Q4_K_M 所需的混合编码 | 对同一量化文件核对块解码、矩阵乘、logits 和生成结果 |

### 对照与性能测试

- **单元测试**统一使用 GoogleTest。CTest 通过 `gtest_discover_tests` 自动发现用例。[Qwen3.5 单元测试](tests/qwen35_test.cpp) 在内存中构造 GGUF 样本，直接验证配置、状态预算和权重形状。CLI 集成测试单独运行可执行文件，检查退出码与诊断信息。

```sh
ctest --test-dir build -L unit --output-on-failure
ctest --test-dir build -L cli --output-on-failure
./build/tests/lumen_tests --gtest_filter='StateBudget.*'
```

- **默认测试**用手算的小张量和最小 GGUF 样本，覆盖数值、边界与错误路径。CPU 开启编译器警告、clang-tidy、ASan 和 UBSan 检查。
- **全模型测试**固定 GGUF 哈希、参考实现版本、输入 ID 和解码参数。使用 llama.cpp 离线导出对照数据。逐步喂给两端相同的历史 token，记录首个偏差的位置。参考数据包含隐藏向量时再定位异常层。按算子与精度设绝对、相对容差，另外报告 top-k 和贪心结果。
- **性能测试**固定硬件、精度、提示词长度和生成长度，预热后分别记录加载耗时、首 token 延迟、prefill 与 decode 的 tokens/s、峰值内存和显存。GPU 计时明确同步边界。

### 从参考项目借鉴什么

[nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine) 的 `generate → step → schedule → run → postprocess` 适合讲清生成循环。[mini-sglang](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler) 对 prefill、decode、请求表和缓存管理的拆分适合多请求阶段。两者的多卡通信和多进程服务层都不引入。

Lumen 的前缀复用有一个额外条件。复用到位置 p 时，全注意力层的 KV、所有线性层的卷积历史和递推矩阵必须对应同一段前缀。默认仅保留会话末尾的本地状态。开启共享快照后，M6 可从匹配的整页边界恢复，再重放剩余的提示词。
