# 实验 · 一块内存能放多少个中间结果

输入一个 token，第 0 层会产生十几个向量。哪些值可以共用地址？试着先算出答案，再让 CPU 执行器验证它。实验使用测试生成的微型 GGUF，不需要下载模型。

## 准备

在仓库根目录配置一个精简 CPU 构建。需要 C++20、CMake 和 GoogleTest，离线依赖配置见[构建说明](../README.md#构建与试用)。已有测试构建时可以直接从生成夹具开始。

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DLUMEN_TOKENIZER=OFF -DLUMEN_EVAL=OFF
cmake --build build --target lumen lumen_fixtures --parallel
ctest --test-dir build -R '^make_fixtures$' --output-on-failure
./build/lumen memory build/tests/deep.gguf --layer 0
./build/lumen memory build/tests/deep.gguf --format html > build/memory.html
```

用浏览器打开 `build/memory.html`。上方两条地址图共用字节刻度，显示两种策略在本步的布局。斜线表示当前空闲，可能包含后续步骤才需要的空间。蓝色是仍要读取的值，绿色是正在产生的结果，橙色是算子内部临时区（Scratch）。下方每一行代表一个值，横轴是算子执行顺序。用箭头单步前进，点击某行可回到产生这个值的指令。

## 1. 先画生命周期

切到第 0 层，先在计算图里找出 `%1` 的所有消费者。它同时供给 `%2 Linear(qkv)` 和 `%3 Linear(beta_alpha)`，所以直到第 3 步读完才可以回收。切回内存规划，检查以下区间。地址从工作区起点开始，右端点不包含在分配内。

| 值 | 生命周期，含两端 | 字节区间 | 为什么可以放在这里 |
| --- | --- | --- | --- |
| %1 RMSNorm | 1～3 | [0, 16) | 4 个 FP32 元素 |
| %2 Linear(qkv) | 2～4 | [16, 64) | 计算期间仍在读取 %1 |
| %3 Linear(beta_alpha) | 3～4 | [64, 80) | %1 与 %2 都还活着 |
| %4 DeltaNet | 4～5 | [0, 16) | %1 已经用完，恰好能放下 %4 |
| ↳ conv_qkv | 4～4 | [80, 112) | 卷积后的 Q、K、V 供各头读取 |
| ↳ delta | 4～4 | [112, 120) | 单头更新向量，每换一个头就清零复用 |
| %5 Linear(attention_output) | 5～6 | [16, 32) | 可以使用原来 %2 的一部分 |
| %6 Add(attention_residual) | 6～12 | [16, 32) | 原地接替 %5，另一个输入 %0 保持只读 |

**先预测再点击第 9 步。** 此时 `%6` 的最后一个消费者是 `%12`，中间必须一直保留。把 `%6`、`%7`、`%8` 和正在生成的 `%9` 相加，得到 `16 + 16 + 32 + 32 = 96 B`。第 10 步的 SwiGLU 可以覆盖 Gate 的 `%8`，同一片地址只计一次。第 11、12 步直接写到本层保留的输出向量。

**回到第 4 步。** 如果只看图上的边，会漏掉两个只在 DeltaNet 内部使用的数组。此时 `%2`、`%3`、`%4` 及两段 Scratch 同时存活，合计 `48 + 16 + 16 + 32 + 8 = 120 B`。到第 5 步，两个 Scratch 都可回收，但 `%4` 仍要读取。回收表示这些地址可以再次使用，底层内存仍由序列持有。

报告顶部的三个数描述不同的问题。

- **独立分配总量 280 B**。给每个工作区临时值各留一段互不重叠的空间，包含本可原地接替的结果和所有 Scratch。这是教学对照，不能据此推算旧版本的内存占用。
- **同时存活峰值 120 B**。逐步统计仍需保留的临时区间，原地交接只计一次，再取最大值。
- **本层工作区 120 B**。所有放置区间的最大右端点。在这个例子中，恰好等于峰值。

## 2. 把对齐从 4 B 改到 64 B

留在第 4 步，把「起点对齐」切到 64 B。先算出每段的起点，再看橙色条和斜线。

| 起点对齐 | %4 | %2 | %3 | conv_qkv | delta | 本层工作区 |
| --- | --- | --- | --- | --- | --- | --- |
| 4 B 或 16 B | 0 | 16 | 64 | 80 | 112 | 120 B |
| 64 B | 0 | 64 | 128 | 192 | 256 | 264 B |

工作区基址已经对齐。对每个候选空隙，先把起点向上取到对齐单位的整数倍，再判断剩余长度够不够。比如 `%2` 在 112 B 结束，下一个 64 B 对齐地址是 128 B。中间虽然有 16 B，也无法在里面放入要求 64 B 对齐的 8 B 向量。最后一段只占 8 B，所以工作区结束在 `256 + 8 = 264 B`。峰值仍为 120 B，差额 144 B 来自本步各区间之间的空隙。

命令行可指定 4 到 4096 字节之间的 2 的幂。HTML 提供 4、16、64 B 及命令行指定值。这里只约束工作区内每段的起点，外部借用的输入和保留输出由调用者管理。[序列工作区](../src/models/qwen35/decoder.cpp)额外申请最多 `alignment - sizeof(float)` 字节以对齐基址，这部分预留另计。

## 3. 在两个空隙之间做选择

点击「试试双空隙例图」。这是独立的教学图，由同一套 C++ 规划器计算。保持 4 B 对齐，先退到第 4 步，此时四个值占满 64 B。第 4 步读完后 A 和 C 到期。第 5 步开始时 B 仍在 [32, 40)，D 仍在 [56, 64)。要先放 16 B 的 E，再放 32 B 的 Scratch。你会把 E 放在哪里？

| 策略 | E | Scratch | 工作区 |
| --- | --- | --- | --- |
| First Fit 从低地址取第一个放得下的空隙 | [0, 16) | [64, 96) | 96 B |
| Best Fit 取对齐后剩余空间最小的可用空隙 | [40, 56) | [0, 32) | 64 B |

First Fit 留下两段各 16 B 的空隙，合计够用，却无法容纳连续的 32 B。Best Fit 把 E 放入恰好等大的空隙。两者都考虑已有范围末尾的空闲段，余量相同时优先低地址，没有合适空隙时才扩展。两种策略都只根据当前请求做选择，不能保证整张图的最小容量。

点击两行的策略名称，检查下方 E 和 Scratch 的区间。继续到第 6 步，观察 E 和 Scratch 中谁仍然存活。再切换到 64 B 对齐，找出哪些空隙对齐后已经无法使用。点击「返回模型」恢复之前的选择。

## 4. 加一条边，让原地写入失效

将下面的代码保存为 `build/alias.cpp`，在仓库根目录执行 `c++ -std=c++20 -Iinclude build/alias.cpp -o build/alias && ./build/alias`。这个小实验只使用公开头文件。

```cpp
#include <iostream>
#include <lumen/memory_plan.hpp>

enum class Op { transform, add };
int main() {
    lumen::ComputeGraph<Op> graph{4};
    auto a = graph.add(Op::transform, 4, {0});
    auto b = graph.pairwise(Op::add, a, 0);
    (void)graph.add(Op::transform, 4, {b});
    lumen::MemoryPlan plan{graph, [](Op op) { return op == Op::add; }};
    std::cout << "arena bytes = " << plan.arena_size() * sizeof(float)
              << ", b replaces = " << plan.value(b).inplace_from << '\n';
}
```

首次输出为 `arena bytes = 16, b replaces = 1`。现在把最后一行 `graph.add` 的输入从 `{b}` 改为 `{b, a}`，再次运行。工作区变为 32 B，`inplace_from` 变为 0，表示没有原地接替。原因是第 3 步还需要原来的 `a`。假如第 2 步已经覆盖它，第 3 步读到的就是错误数据，程序却可能正常结束。

再把输入改回 `{b}`，让回调始终返回 `false`。工作区依然需要 32 B。允许原地写入需要两个条件同时成立，算子本身支持覆盖，并且图能证明旧值此后无人读取。规划器还会检查等宽、首输入在本条指令中只出现一次，以及禁止修改外部输入。

**给原地算子加一块 Scratch。** 恢复最初的程序，用下面几行替换构造 `plan` 的语句。请求中的 `3` 表示三个 float，即 12 B。

```cpp
const lumen::MemoryPlan::Request requests[] = {{b, "temp", 3}};
lumen::MemoryPlan plan{graph, [](Op op) { return op == Op::add; },
                       {.alignment = 64}, requests};
std::cout << "scratch offset = " << plan.value(b).scratch.at(0).offset * sizeof(float) << '\n';
```

虽然 b 接替了 a，算子计算期间仍要使用这 16 B。Scratch 从偏移 64 B 开始，整个工作区需要 76 B。把对齐改成 4 B，验证工作区是否缩小到 28 B。进一步阅读[算子请求声明](../src/models/qwen35/graph.cpp)和[执行器](../src/models/qwen35/decoder.cpp)，尝试从 `conv_qkv` 的声明追踪到 `plan.scratch` 绑定的实际视图。

## 5. 找到 0.8B 中的空隙

有本地 Qwen3.5-0.8B 文件时，设置 `model` 指向该文件再运行。该命令只读取模型定义，无需执行前向。

```sh
./build/lumen memory "$model" --format html > build/memory-large.html
./build/lumen memory "$model" --layer 0 --format json > build/layer0.json
```

本地 BF16、F16 模型的 CPU 图都使用 FP32 激活。第 0 层临时值独立分配总量为 125,568 B，同时存活峰值为 66,176 B，两种策略的工作区都是 69,760 B。查看第 4 步。

- `%1` 刚刚释放了开头 4,096 B。`%2` 和 `%3` 仍占用 [4,096, 36,992)。
- `%4` 需要连续的 8,192 B。起始空隙放不下，只好写到 [36,992, 45,184)。
- `conv_qkv` 占 [45,184, 69,760)，`delta` 刚好可以放回 [0, 512)。起始空隙还剩 3,584 B。

点击「查看首个差异」跳到第 5 步。现在只需保留 `%4`。First Fit 把 4,096 B 的结果放在偏移 0。Best Fit 选择较小的尾部空隙，从 45,184 B 开始。两者都没有超过第 4 步已经达到的 69,760 B。本地 BF16 和 FP16 模型各有 24 层。在 4、16、64 B 三种对齐下，两种策略都让其中 18 层的放置地址发生变化，各层所需容量保持不变。

再比较第 3 层的全注意力。

```sh
./build/lumen memory "$model" --layer 3 --flash-attn off
./build/lumen memory "$model" --layer 3 --flash-attn on
```

`key_query` 的 2,048 B 先用于旋转 K，写入 KV Cache 后再逐头处理 Q。标准注意力默认预留 128 个 FP32 分数（512 B），FlashAttention 复用 32 个分数的块（128 B）。两者都受模型上下文长度限制。此例中两种方式的工作区都是 36,864 B。试着在生命周期表中找到决定该容量的步骤。

没有大模型时，可修改[碎片测试](../tests/memory_plan_test.cpp)中的 `AFreePrefixTooSmallForTheNextValueCausesFragmentation`，把 4 个元素的结果缩成 2 个，预测偏移和峰值的变化。

## 6. 用真实执行验证布局

```sh
./build/lumen trace build/tests/deep.gguf --ids 0,1,2 --layers 8 \
    --format html --log-level info > build/trace-memory.html
./build/lumen trace build/tests/deep.gguf --ids 0,1,2 --layers 8 \
    --strategy best-fit --alignment 64 --format html --log-level info > build/aligned.html
cmake --build build --target lumen_tests lumen_backend_tests --parallel
ctest --test-dir build -R 'MemoryPlan|PlannedSpans|AlignedScratch|DecoderLayer|debug_cli' --output-on-failure
```

默认配置的日志显示 `workspace_bytes=136`，第二条命令显示 `workspace_bytes=264`。八层串行执行，分配量取各层最大值。默认配置下第 0 层需要 120 B，第 3 层需要 136 B。64 B 对齐后分别需要 264 B 和 256 B。切换三个输入位置，核对同一层的字节区间保持不变，再到「历史状态」查看逐步变化的 KV 和递推矩阵。

| 对象 | 谁持有 | 生命周期 |
| --- | --- | --- |
| 图与初始规划 | CPU 解码层 | 多条序列共享，层载入时确定 |
| FP32 临时工作区 | 每条 CPU 序列 | 跨层、跨 token、跨 reset 复用，销毁序列时释放 |
| 层输出、KV、递推矩阵和卷积窗口 | 状态槽和缓存页 | 按序列管理，前缀检查点可保留 |
| 回调借到的视图 | 同步 Trace 回调 | 返回前复制需要留存的数据，后续写入可能复用同址 |

**分数区何时扩容？** 普通 CPU 序列在标准注意力的容量不足时，先按当前前缀长度和原容量的两倍取较大者，再限制到上下文上限。序列会在绑定任何指向工作区的视图之前重新规划并按需扩容。重置时保留容量。命令行 Trace 预先知道输入长度，按默认容量和输入长度的较大者预留，确保同一份布局适用于所有位置。页面切换策略只查看对照布局，真实执行配置显示在上方。

**核对边界。** [规划器](../include/lumen/memory_plan.hpp)以 float 元素为单位，命令行和 JSON 使用字节。JSON 中每层 `%0` 的 `memory` 给出三个汇总值，节点各有 `storage`、`last_use` 和 `bytes`，工作区节点另有 `offset`，原地写入另有 `inplace_from`。节点的 `scratch` 按申请顺序给出名称、大小和偏移。每层的 `%0` 还提供 `strategy`、`alignment` 和 `layouts`，其中 `offsets[i]` 依次列出节点 i 的结果偏移和各 Scratch 偏移。外部输入输出的首项为占位值，按 `storage` 判断是否属于工作区。规划覆盖连续单行的图临时值和已声明的 Scratch。权重、保留输出、历史缓存、嵌入、词表投影、调试副本和容器元数据另计。CUDA 继续使用原有工作区。

**调试挑战。** 在[执行器](../src/models/qwen35/decoder.cpp)绑定 `destination` 后打断点，比较 `%8` 和 `%10` 的地址。[地址测试](../tests/trace_test.cpp)核对实际指针、序列隔离和重置复用。[解码层测试](../tests/decoder_test.cpp)先用 NaN 填满工作区，再检查注意力累加前是否正确清零。地址合法却读到了前一步的旧值时，仅做越界检测无法发现这个错误。
