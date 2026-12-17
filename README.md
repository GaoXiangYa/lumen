# Lumen

Lumen 是面向教学的 C++20 大模型推理引擎，目标是让读者能从一个 GGUF 文件出发，沿着代码看懂每一个 token 如何生成、每一层保留了什么状态，以及单张 GPU 如何加速同一套计算。

**已完成 M2。** Lumen 可以在 CPU 上逐个 token 执行 Qwen3.5 Dense 的前四个解码层，观察每层的隐藏向量、卷积历史、递推矩阵和 KV 缓存。当前使用 BF16/F32 GGUF 权重和 FP32 计算。全模型前向和文本生成安排在 M3。

## 构建与试用

需要 C++20 编译器和 CMake 3.20 或更高版本。默认启用测试，使用本机安装的 GoogleTest（GTest）。仅构建引擎和 CLI 时可在配置命令后追加 `-DBUILD_TESTING=OFF`，此时无需 GoogleTest。默认构建会下载固定版本的 [ggufpp](https://github.com/GaoXiangYa/ggufpp/tree/381dd7187bcc9ff9c6474e5a3c3673ac43d003d4) 并校验 SHA-256。M2 无需 CUDA、Rust 或 Python。

默认启用文本功能，需安装 ICU 开发库（`uc`、`i18n`）。在 Ubuntu 上可使用 `libicu-dev` 和 `libgtest-dev`。若只需要检查文件、按 ID 提取嵌入、跟踪解码层和执行投影，追加 `-DLUMEN_TOKENIZER=OFF` 即可省去 ICU 依赖。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# 使用 CLI 集成测试生成的两层微型模型，权重全为零，仅用于验证目录和预算
./build/lumen inspect build/tests/tiny.gguf --context 4 --tensors
```

离线构建时，在 CMake 配置命令后追加 `-DFETCHCONTENT_SOURCE_DIR_GGUFPP=/absolute/path/to/ggufpp`。使用 GCC 或 Clang 时可追加 `-DLUMEN_SANITIZERS=ON` 启用 ASan 和 UBSan。

```sh
./build/lumen inspect model.gguf
./build/lumen inspect model.gguf --context 8192 --tensors
```

`--context` 默认取 4096 和模型上下文上限中的较小值。`--tensors` 按 GGUF 原始维度顺序列出名称、形状、编码、字节数和文件绝对偏移。退出码 0 表示所需张量的目录检查通过，1 表示文件或模型检查失败，2 表示命令行参数有误。可以检查量化张量的布局，不能据此判断权重数值正确或模型可执行。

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

`project` 按词表 ID 顺序输出全部原始 logits。第一个分数是第一行与自身的点积，即 1 + 4 + 0.25 = 5.25。真实模型的输出可达数十万个数值。当前参考实现按 128 行分块读取输出矩阵，每次投影都会重新读取权重。共享输出权重时直接读词嵌入表。

C++ 入口为 [Tokenizer](include/lumen/tokenizer.hpp) 和 [CpuModel](include/lumen/cpu_model.hpp)。[WeightReader](src/io/weight_reader.cpp) 支持读取整个张量或连续切片，统一转换为 FP32。CPU 模型在读取数值前检查主干形状及编码，暂不支持量化权重计算。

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
auto sequence = model.start_sequence();
sequence.step(109266);
const auto first = sequence.layer(0);
const auto fourth = sequence.layer(3);
std::cout << first.recurrent.size() << " " << fourth.keys.size() << '\n';
sequence.reset();
```

首次调用 `start_sequence()` 时加载前四层权重。多个序列共享权重和文件流，需串行调用，缓存与位置分别维护。`layer()` 返回只读视图，下一次 `step()` 或 `reset()` 会使旧视图失效。若要跨步比较，请先复制数据。重置保留模型权重并清空本序列状态。

建议从 [DecoderLayer::forward](src/models/qwen35/decoder.cpp) 阅读两次残差相加，再分别跟进 [Gated DeltaNet](src/models/qwen35/delta_net.cpp)、[全注意力](src/models/qwen35/full_attention.cpp) 和 [CPU 基础算子](src/backends/cpu/ops.cpp)。

### M1 和 M2 对照测试

可选的 [GoogleTest 对照用例](tests/reference_test.cpp) 使用上表指定版本的 0.8B BF16 文件。测试不会自动下载模型。

```sh
cmake -S . -B build-reference -DCMAKE_BUILD_TYPE=Release \
    -DLUMEN_TEST_MODEL="$PWD/Qwen3.5-0.8B-BF16.gguf"
cmake --build build-reference --target lumen_reference_tests --parallel
ctest --test-dir build-reference -L reference --output-on-failure
```

- 分词基准使用 Hugging Face tokenizers 0.22.2 与 [Qwen 官方词表和分词配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/tokenizer.json)。开发时另做了 1,013 条混合文本对照，ID 全部一致。仓库保留了其中的代表性输入。
- 数值基准直接解码原文件中的 BF16 嵌入行和 F32 权重，用双精度累加第 0 行与第 0、1、248045 行的点积，允许 FP32 结果与基准相差 `1e-6`。开发时使用原文件的元数据、张量目录和上述抽样权重区间构造稀疏文件，只核对已取得的数值，未校验全部权重。
- M2 使用相同版本 GGUF 的前四层全部 53 个张量和四行输入嵌入，独立用 NumPy FP64 按整段输入计算参考值。开发时逐元素比较 4 个位置的 16 份隐藏向量及其缓存，隐藏向量最大绝对误差为 `4.90e-6` 以内，缓存最大绝对误差为 `2.36e-5` 以内。该对照仅覆盖 0.8B 的前四层。
- 仓库中的 `FourTokenDecoderTraceAndReset` 回归测试保存每个位置、每层的输出首元素、输出与缓存的范数，并校验重置后所有隐藏向量能逐元素复现。默认单元测试另外覆盖合并和拆分的投影权重、不同 K/V 头数以及请求隔离。

## 第一个可用版本

**v0.1 的目标是在 CPU 上，用一个 Qwen3.5-0.8B GGUF 文件完成单请求、纯文本、贪心生成。** 读者可以查看输入 token、逐层张量形状、状态占用和下一 token 的候选分数。保留这条参考路径，后续 CUDA、量化和批处理都用它做对照。

| 范围 | 设计选择 |
| --- | --- |
| 模型 | Qwen3.5 Dense 文本主干，按 0.8B、2B、4B、9B 逐个验证，当前规划上限为 9B。暂缓视觉、视频、MoE 和多 token 预测（MTP） |
| 输入 | 仅 GGUF。先支持单文件、小端 v3，从同一文件读取配置、权重和词表。后续按大模型样本需要支持分片 GGUF |
| 执行 | CPU 或单张 NVIDIA GPU。每次运行选择一个后端，不做多卡、分布式或跨设备拆层 |
| 使用方式 | 先提供离线 CLI 和小型 C++ API。先接收原始文本或 token ID，再增加聊天模板、流式输出和批量请求 |
| 工程 | C++20、CMake、GoogleTest、CTest。CUDA 可选，CPU 构建无需 CUDA Toolkit。推理运行时不依赖 Python、PyTorch 或 llama.cpp |

以下命令用于定义后续阶段的验收场景，暂未实现。

```sh
lumen generate model.gguf --device cpu --prompt "春天的第一场雨" --max-new-tokens 32 --greedy
lumen generate model.gguf --device cuda --prompt "春天的第一场雨" --max-new-tokens 32 --greedy
```

## 教学主线：跟踪一个 token

先写一个容易单步调试的循环。空状态下按顺序读入提示词的所有 token（prefill），用最后一个位置的 logits 采样出首个新 token。此后每次把刚生成的 token 送回模型（decode），直到遇到停止标记、生成上限或上下文边界。状态中的位置计数只统计已完成前向的 token，刚采样出来的 token 要到下一次前向才写入状态。

```text
加载    GGUF → 模型配置、只读权重、分词器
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

因此 4096 个位置的状态约为 **67.27 MiB**，另计权重、临时缓冲区和运行库开销。CPU 参考版若用 FP32 KV，KV 部分翻倍。运行时按用户指定的上下文预算分配，避免直接按模型最大长度预留。首轮 CUDA 实验建议在本机 8 GiB RTX 3060 Ti 上用 0.8B、单请求、4096 个位置验证估算与实测差异。

## 模块与所有权

按数据流组织代码。初期由 `Engine` 直接驱动单个请求，出现多请求需求后再提取调度器。

| 计划目录 | 责任与边界 |
| --- | --- |
| `include/lumen/`、`apps/` | 对外提供模型加载、生成参数和结果。CLI 负责解析参数、展示结果与错误 |
| `src/io/` | 用 ggufpp 读取文件，建立名称、形状和编码索引，检查权重范围并分批读入 |
| `src/tokenizer/` | 从 GGUF 构建分词器，负责文本与 ID 转换。聊天模板和停止策略单独处理 |
| `src/core/` | `Buffer` 拥有内存，`TensorView` 借用数据并记录形状、布局、类型和设备。只实现模型用到的操作 |
| `src/models/qwen35/` | 将 GGUF 映射为 `ModelConfig` 和只读 `Weights`，用普通 C++ 函数表达解码层和前向流程 |
| `src/backends/cpu/`、`src/backends/cuda/` | 共享算子语义和形状约定。CPU 保留朴素参考实现，CUDA 用 cuBLAS 做矩阵乘，自写关键教学算子 |
| `src/runtime/` | `Engine` 持有模型与执行资源，`SequenceState` 独占位置、KV、卷积和递推状态。工作区按执行批次复用 |
| `tests/`、`examples/`、`bench/` | 小张量单测、真实模型对照、逐层跟踪示例和分阶段性能测量 |

遵循 [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines)。文件、内存、CUDA stream 和 cuBLAS handle 用 RAII 管理，优先值语义和独占所有权。主机连续区间用 `std::span`，设备视图禁止主机解引用。显式传递请求状态，避免全局可变上下文。每个算子写明维度顺序、累加精度、是否允许原地修改。错误应给出层号、张量名、预期值和实际值。

## 先解决三个兼容性问题

### 1. 读懂 GGUF 与执行权重是两步

[ggufpp](https://github.com/GaoXiangYa/ggufpp) 负责结构解析、范围检查和读取原始字节。Lumen 负责模型字段、维度顺序、权重共享、数值转换和反量化。先做 `inspect`，在分配大块内存前列出所有缺失张量、形状错误和无法执行的编码。

已用本地 ggufpp 核对 [Unsloth 0.8B BF16 样本](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-BF16.gguf) 的文件头和张量目录。以下数据可直接用作首个验收样例，尚未校验完整权重内容。

- 架构为 `qwen35`，共 320 个张量，其中 187 个 BF16、133 个 F32，权重数据约 1.40 GiB。按张量类型选择读取路径。
- `token_embd.weight` 的 GGUF 维度为 `[1024, 248320]`，没有单独的 `output.weight`。该样本的输出投影复用词嵌入，避免重复分配。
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

| 阶段 | 交付物 | 怎样确认做对了 |
| --- | --- | --- |
| M0 · 查看模型（已完成） | CMake、CPU 构建、CTest、ggufpp 接入、`inspect` | 复现样本目录与状态预算。错误架构、缺失权重、错误维度有明确诊断 |
| M1 · 文本与权重（已完成） | `tokenize`、token ID 入口、BF16/F32 加载、嵌入与输出投影 | 中英文、空白、数字、emoji、特殊 token 的 ID 与参考实现逐项一致。抽查嵌入和投影数值 |
| M2 · 前四层（已完成） | CPU FP32 参考算子、两类注意力、残差和 FFN、逐层跟踪 | 用固定 token 序列核对第 0 至 3 层输出、卷积历史、递推矩阵和 KV。重复清空状态可复现 |
| M3 · v0.1 | 0.8B 全模型、单请求生成、贪心采样、停止条件 | 对同一 GGUF 和固定输入逐步比较 logits。覆盖首 token、连续生成、EOS、长度上限和上下文越界 |
| M4 · 单卡 CUDA | 权重与状态常驻显存，CUDA 算子、cuBLAS、分块 prefill | 与 CPU 对照各层及多步 logits。一次输入、不同分块和逐 token 输入在容差内一致，记录峰值显存 |
| M5 · 量化与模型适配 | 先支持 F16 和 Q8_0，再按真实 Q4_K_M 文件补齐 Q4_K、Q5_K、Q6_K 等混合编码，逐步验证到 9B | 对同一量化文件核对块解码、矩阵乘、logits 和生成结果。9B 在容量足够的 CPU 或单卡环境验收 |
| M6 · 多请求教学 | 批量生成、连续批处理、分块调度、分页 KV、请求取消与回收 | 交错请求与各自独立执行结果一致。中止、重置、资源不足和重复使用槽位均无状态串扰或泄漏 |

M3 后可独立推进 CPU 量化与 CUDA。聊天模板、流式解码、temperature、top-k 和 top-p 也可从此时逐项加入。性能优化以可复现的基线为前提，先测量，再决定是否引入算子融合、CUDA Graph 或前缀复用。

### 对照与性能测试

- **单元测试**统一使用 GoogleTest。CTest 通过 `gtest_discover_tests` 自动发现用例。[Qwen3.5 单元测试](tests/qwen35_test.cpp) 在内存中构造 GGUF 样本，直接验证配置、状态预算和权重形状。CLI 集成测试单独运行可执行文件，检查退出码与诊断信息。

```sh
ctest --test-dir build -L unit --output-on-failure
ctest --test-dir build -L cli --output-on-failure
./build/tests/lumen_tests --gtest_filter='StateBudget.*'
```

- **默认测试**用手算的小张量和最小 GGUF 样本，覆盖数值、边界与错误路径。CPU 开启编译器警告、clang-tidy、ASan 和 UBSan 检查。
- **后续全模型测试**固定 GGUF 哈希、参考实现版本、输入 ID 和解码参数。计划用 llama.cpp 离线导出对照数据。逐步喂给两端相同的历史 token，记录首个偏差的层和位置。按算子与精度设绝对、相对容差，另外报告 top-k 和贪心结果。
- **性能测试**固定硬件、精度、提示词长度和生成长度，预热后分别记录加载耗时、首 token 延迟、prefill 与 decode 的 tokens/s、峰值内存和显存。GPU 计时明确同步边界。

### 从参考项目借鉴什么

[nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine) 的 `generate → step → schedule → run → postprocess` 适合讲清生成循环。[mini-sglang](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler) 对 prefill、decode、请求表和缓存管理的拆分适合多请求阶段。两者的多卡通信和多进程服务层都不引入。

Lumen 的前缀复用有一个额外条件。复用到位置 p 时，全注意力层的 KV、所有线性层的卷积历史和递推矩阵必须对应同一段前缀。若缺少匹配的状态快照，就从更早的完整检查点重算。先完成请求隔离，再做这项实验。
