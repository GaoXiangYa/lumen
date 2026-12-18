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

用浏览器打开 `build/memory.html`。上方显示当前指令执行期间的地址布局，斜线是空闲区域。下方每一行代表一个值，横轴是算子执行顺序。用箭头单步前进，点击某行可回到产生这个值的指令。

## 1. 先画生命周期

切到第 0 层，先在计算图里找出 `%1` 的所有消费者。它同时供给 `%2 Linear(qkv)` 和 `%3 Linear(beta_alpha)`，所以直到第 3 步读完才可以回收。切回内存规划，检查以下区间。地址从工作区起点开始，右端点不包含在分配内。

| 值 | 生命周期，含两端 | 字节区间 | 为什么可以放在这里 |
| --- | --- | --- | --- |
| %1 RMSNorm | 1～3 | [0, 16) | 4 个 FP32 元素 |
| %2 Linear(qkv) | 2～4 | [16, 64) | 计算期间仍在读取 %1 |
| %3 Linear(beta_alpha) | 3～4 | [64, 80) | %1 与 %2 都还活着 |
| %4 DeltaNet | 4～5 | [0, 16) | %1 已经用完，恰好能放下 %4 |
| %5 Linear(attention_output) | 5～6 | [16, 32) | 可以使用原来 %2 的一部分 |
| %6 Add(attention_residual) | 6～12 | [16, 32) | 原地接替 %5，另一个输入 %0 保持只读 |

**先预测再点击第 9 步。** 此时 `%6` 的最后一个消费者是 `%12`，中间必须一直保留。把 `%6`、`%7`、`%8` 和正在生成的 `%9` 相加，得到 `16 + 16 + 32 + 32 = 96 B`。第 10 步的 SwiGLU 可以覆盖 Gate 的 `%8`，同一片地址只计一次。第 11、12 步直接写到本层保留的输出向量。

三个数描述不同的问题。

- **独立分配总量 240 B**。给每个工作区临时值各留一段互不重叠的空间，包含本可原地接替的结果。这是教学对照，不能据此推算旧版本的内存占用。
- **同时存活峰值 96 B**。逐步统计仍需保留的临时区间，原地交接只计一次，再取最大值。
- **本层工作区 96 B**。所有放置区间的最大右端点。在这个例子中，恰好等于峰值。

## 2. 加一条边，让原地写入失效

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

## 3. 找到 0.8B 中的空隙

有本地 Qwen3.5-0.8B 文件时，设置 `model` 指向该文件再运行。该命令只读取模型定义，无需执行前向。

```sh
./build/lumen memory "$model" --format html > build/memory-large.html
./build/lumen memory "$model" --layer 0 --format json > build/layer0.json
```

本地 BF16、F16 模型的 CPU 图都使用 FP32 激活。第 0 层临时值独立分配总量为 100,480 B，同时存活峰值为 41,088 B，首次适配得到的工作区为 45,184 B。查看第 4 步。

- `%1` 刚刚释放了开头 4,096 B。`%2` 和 `%3` 仍占用 [4,096, 36,992)。
- `%4` 需要连续的 8,192 B。起始空隙放不下，只好写到 [36,992, 45,184)。
- 因此本步有 4,096 B 空闲。**空闲总量和最大连续空隙是两个不同指标。** 首次适配按地址从低到高寻找第一个能放下结果的区间，不保证全局最优。

没有大模型时，可修改[碎片测试](../tests/memory_plan_test.cpp)中的 `AFreePrefixTooSmallForTheNextValueCausesFragmentation`，把 4 个元素的结果缩成 2 个，预测偏移和峰值的变化。

## 4. 用真实执行验证布局

```sh
./build/lumen trace build/tests/deep.gguf --ids 0,1,2 --layers 8 \
    --format html --log-level info > build/trace-memory.html
cmake --build build --target lumen_tests lumen_backend_tests --parallel
ctest --test-dir build -R 'MemoryPlan|PlannedSpans|DecoderLayer|debug_cli' --output-on-failure
```

日志中的 `workspace_bytes=96` 对应这一条序列的图临时存储。八层串行执行，分配量取各层最大值。切换三个输入位置，核对同一层的字节区间保持不变，再到「历史状态」查看逐步变化的 KV 和递推矩阵。

| 对象 | 谁持有 | 生命周期 |
| --- | --- | --- |
| 图与只读规划 | CPU 解码层 | 多条序列共享，层载入时确定 |
| FP32 临时工作区 | 每条 CPU 序列 | 跨层、跨 token、跨 reset 复用，销毁序列时释放 |
| 层输出、KV、递推矩阵和卷积窗口 | 状态槽和缓存页 | 按序列管理，前缀检查点可保留 |
| 回调借到的视图 | 同步 Trace 回调 | 返回前复制需要留存的数据，后续写入可能复用同址 |

**核对边界。** [规划器](../include/lumen/memory_plan.hpp)以 float 元素为单位，命令行和 JSON 使用字节。JSON 中每层 `%0` 的 `memory` 给出三个汇总值，节点各有 `storage`、`last_use` 和 `bytes`，工作区节点另有 `offset`，原地写入另有 `inplace_from`。规划只计算连续单行的图临时值。权重、保留输出、历史缓存、嵌入、词表投影、算子内部数组和容器元数据另计。CUDA 继续使用原有工作区。

**调试挑战。** 在[执行器](../src/models/qwen35/decoder.cpp)绑定 `destination` 后打断点，比较 `%8` 和 `%10` 的地址。[地址测试](../tests/trace_test.cpp)核对实际指针、序列隔离和重置复用。[解码层测试](../tests/decoder_test.cpp)先用 NaN 填满工作区，再检查注意力累加前是否正确清零。地址合法却读到了前一步的旧值时，仅做越界检测无法发现这个错误。
