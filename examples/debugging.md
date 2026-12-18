# 实验 · 从计算图找到第一个 NaN

本实验用 CPU 跑一个微型 Qwen3.5 解码器。先逐步观察 KV 和 DeltaNet 如何保存历史，再复算一次残差相加，最后换成一份故意损坏的权重，找出哪个算子的哪个输出元素首次异常。全程不需要下载模型，也不需要启动服务。

## 准备微型模型

在仓库根目录执行。需要 C++20、CMake 3.20+ 和 GoogleTest。第一次配置会获取 ggufpp，离线构建方法见[构建说明](../README.md#构建与试用)。

```sh
cmake -S . -B build-lab -DBUILD_TESTING=ON -DLUMEN_TOKENIZER=OFF -DLUMEN_EVAL=OFF
cmake --build build-lab --target lumen lumen_fixtures --parallel
ctest --test-dir build-lab -R '^make_fixtures$' --output-on-failure
cd build-lab
```

下文命令都在这个构建目录运行。已有完整构建时也可以生成夹具后直接进入该构建目录。

## 1. 看清输入从哪里来

```sh
./lumen graph tests/deep.gguf --format html > graph.html
./lumen trace tests/deep.gguf --ids 0,1 --format html > trace.html
```

在浏览器中打开两个文件。页面内嵌数据和脚本，可以离线使用。静态图来自模型定义，不执行前向。Trace 记录两个输入位置各自的计算，默认执行前四层。位置、层号和元素下标都从 0 开始，节点编号在每层重新开始。

1. 在 `trace.html` 选择位置 0、第 0 层，点击 `%6 Add(attention_residual)`。沿虚线回到 `%0`，另一条输入来自 `%5`。方括号表示当前 token 的向量宽度。
2. 点击右侧输入编号或耗时条，可以跳到相应节点。选中 `%4 DeltaNet` 后切到位置 1，观察前向结果的变化。
3. 切到第 3 层，查看 `%3 FullAttention` 的输入。对照静态图，找出这一层为什么没有 `Linear(beta_alpha)` 分支。

## 2. 追踪五个 token 的历史状态

在同一个构建目录执行。把每页改成两个位置，这样只需五步就能看到两次跨页。默认页长是 16，实际页长不超过模型上下文上限。

```sh
./lumen trace tests/deep.gguf --ids 0,1,2,1,0 --page-tokens 2 --format html > history.html
```

打开 `history.html`，点击**历史状态**。按 **→** 单步前进，或点击**播放**。两个面板使用同一输入位置，显示各自的注意力算子处理完这个 token 后的状态。可以回退、拖动时间轴、选择层和头，也可以点击面板底部的链接返回对应算子。

先看第 3 层的 KV Cache，再看第 0 层 DeltaNet 的值头 0。点击矩阵左上角的格子，跟踪 `S[0,0]`。尝试在按下一步前预测哪一行会被保留。

| 位置 | token ID | KV 新增位置（页 / 行） | 单层有效 KV | 卷积窗口，从旧到新 | S[0,0] 约值 |
| ---: | ---: | --- | ---: | --- | ---: |
| 0 | 0 | 0 / 0 | 16 B | 零填充、位置 0 | 0.07548 |
| 1 | 1 | 0 / 1 | 32 B | 位置 0、位置 1 | 0.09157 |
| 2 | 2 | 1 / 0 | 48 B | 位置 1、位置 2 | 0.11937 |
| 3 | 1 | 1 / 1 | 64 B | 位置 2、位置 3 | 0.15757 |
| 4 | 0 | 2 / 0 | 80 B | 位置 3、位置 4 | 0.11275 |

**观察追加。** 在位置 2 点击第 0 行的 K 色块，回退一步再检查同一格。即使跨了页，旧位置的 K 和 V 仍原样保留。微型模型每层只有一个 KV 头，每个向量 2 维。每步新增 `2 × 1 × 2 × 4 = 16` 字节。当前查询会读取包括自己在内的全部前缀。K 已经过归一化和旋转位置编码，V 保存投影结果。热图显示特征值，不能由颜色直接推断注意力权重。

**观察滑动。** 卷积核宽度为 3。计算位置 2 时使用位置 0、1 和当前投影，算完后只保留位置 1、2 的原始 QKV 投影，供下一步使用。窗口占 `2 × 8 × 4 = 64` 字节。窗口中的编号表示位置，重复的 token ID 也有独立的位置。

**观察改写。** 第 0 层有两个值头，各维护一个 2×2 矩阵，总共 `2 × 2 × 2 × 4 = 32` 字节。加上窗口，这一层的历史状态一直是 **96 B**。每步对单个头执行以下操作。

```text
衰减后的记忆 = decay × S_old
预测误差     = v − kᵀ × 衰减后的记忆
S_new        = 衰减后的记忆 + k × (β × 预测误差)ᵀ
```

例如位置 1 的 `S[0,0]`，旧值约 0.07548，乘以衰减系数 0.56256 后约为 0.04246，再加约 0.04911 的写入修正，得到 0.09157。切换**显示本步差值**，看到的是新值减旧值，约 0.01609。修正量由新值与衰减后的旧值反推，存在浮点舍入误差。对比位置 0 和 4，虽然 token ID 都是 0，递推矩阵已有不同的历史。

### 报告范围

- 每个面板的字节数覆盖所选层的全部头，只计算逻辑状态。KV 页的空闲槽位、权重和临时缓冲区另计。页长影响写入位置，不改变有效 KV 的字节数。
- 每个 KV 头分别展示 K、V 的前 8 维，每个值头展示递推矩阵左上最多 6×6，窗口保留每行前 8 个通道。范数按完整单头计算。每种热图在同一层和头内跨位置固定色阶，比较绝对值请点击格子读取数字。长输入仅显示最近 64 行 KV，回退即可查看更早的行。
- HTML 自动嵌入状态样本。使用 `--format json --values` 时，对应注意力事件也包含 `state`。普通 JSON 不含状态样本。需要检查完整矩阵时，在 [OperatorTrace](../include/lumen/trace.hpp) 回调里用 `std::get_if<lumen::DeltaUpdate>(&event.state)` 读取 `memory`。KV 的 `KvUpdate` 只借出本步新写入的两行。
- 静态图没有运行时状态。单独使用 `--layer` 时只能观察指定层。想并排比较两种机制，请在这份模型上保留默认前四层，或使用 `--layers 8`。

切换到**内存规划**，可检查同一位置的临时向量何时释放。详见[工作区与生命周期实验](memory-plan.md)。

## 3. 用一个元素复算残差

```sh
./lumen trace tests/deep.gguf --ids 0 --layer 0 --format json --values > values.json
```

打开 `values.json`，在 `events` 中按 `id` 查找各节点的 `values[0]`。这里恰好只有一个位置和一层。多步报告要同时匹配 `position`、`layer` 和 `id`。

| 节点 | 第一个元素，约值 |
| --- | ---: |
| %0 input | 1.000000 |
| %5 Linear(attention_output) | 0.652990 |
| %6 Add(attention_residual) | 1.652990 |
| %11 Linear(down) | 0.485748 |
| %12 Add(ffn_residual) | 2.138738 |

第一次相加满足 `%6 = %5 + %0`。第二次相加复用 `%6`，得到 `%12 = %11 + %6`。允许 FP32 舍入误差。再用 `%8` 和 `%9` 验证 `%10 = SiLU(%8) × %9`，可以对照[自动化测试](../tests/trace_test.cpp)。

普通 JSON 默认只导出统计量。元素数较多时，`--values` 会显著增加输出体积，请先缩小输入和层范围。报告含 token ID，原始数值也可能透露输入信息，分享前请检查。

## 4. 定位一次数值错误

```sh
./lumen trace tests/nonfinite.gguf --ids 0 --check-finite --format html > failed.html 2> failed.log
echo $?  # 本实验预期为 1
cat failed.log
```

```text
[error] lumen | trace | tests/nonfinite.gguf | CPU position=0 token=0 layer=0 node=%1 op=RMSNorm(attention)
[cause] lumen | non-finite value at index 0 (nan)
```

打开 `failed.html`，页面停在红框标出的 `%1`。四个元素中有三个有限值，异常下标为 0。回到 `%0` 确认输入正常，再检查归一化权重和实现。[夹具生成器](../tests/gguf_sample.cpp)在 `blk.0.attn_norm.weight` 第一个元素写入了 NaN。这个例子中，出错的算子是症状出现的位置，根因在权重。

移除 `--check-finite` 再运行一次，观察异常如何传播。此时程序会警告并继续，执行完成仍可包含 NaN。严格模式会先记录异常节点，再停止执行，已开始写出的结构化报告以 `complete=false` 标明中断。参数错误、模型加载失败或输出介质写入失败时可能没有可用报告，请同时检查退出码和日志。

## 5. 选择调试工具

| 想看什么 | 命令或选项 |
| --- | --- |
| 隐藏向量、KV 和递推状态摘要 | `./lumen trace tests/deep.gguf --ids 0,1` |
| 逐算子文本与数值检查 | `./lumen trace tests/deep.gguf --ids 0,1 --trace-ops --check-finite` |
| 第 3 层的执行时间线 | `./lumen trace tests/deep.gguf --ids 0,1 --layer 3 --format chrome > timeline.json` |
| 静态依赖关系 | `./lumen graph tests/deep.gguf --format json > graph.json` |
| 用 Graphviz 排版 | `./lumen graph tests/deep.gguf --layer 0 --format dot > layer.dot`，安装 Graphviz 后可运行 `dot -Tsvg layer.dot -o layer.svg` |
| 记录调试日志 | `./lumen --log-level debug trace tests/deep.gguf --ids 0 --format json > report.json 2> trace.log` |

- `--layers N` 最多运行前 N 层。`--layer N` 运行到第 N 层，仅观测该层。两者并用时要求层号小于层数。寻找最早异常时应从第 0 层开始检查，避免过滤掉更早的来源。
- `--layer`、`--check-finite` 和非文本 Trace 格式自动启用算子观测。统计量只取有限元素，标准差使用总体公式。没有有限元素时，JSON 数值统计为 `null`。原始值中非有限元素也写成 `null`，事件另记三类异常的数量和首个异常下标。
- Chrome Trace 的 `ts` 和 `dur` 单位为微秒。每层的 `%0` 是输入，耗时记为零。算子计时排除回调内的统计与写出，事件之间仍可能有这些开销。比较吞吐量请用 `lumen-bench`。
- `lumen`、`lumen-cli`、`lumen-bench` 和 `lumen-eval` 的日志写到标准错误。级别从少到多为 `error`、`warn`（默认）、`info`、`debug`。用环境变量 `LUMEN_LOG_LEVEL` 设置默认值，或将 `--log-level debug` 放在命令行参数的最前或最后覆盖它。报告单独写到标准输出。
- `lumen trace` 成功返回 0，执行异常返回 1，选项用法错误返回 2。排查数值问题时先保留 `[error]` 上下文，再沿 `[cause]` 找原始原因。

## 6. 在 C++ 里打断点

从 [CpuSequence::trace_step](../src/models/qwen35/cpu_model.cpp) 进入[解码层](../src/models/qwen35/decoder.cpp)，在调用观察器的位置为目标层和节点设置条件断点。也可以自己订阅事件。

```cpp
#include <lumen/cpu_model.hpp>
#include <iostream>

int main() {
    lumen::CpuModel model{"tests/deep.gguf"};
    auto sequence = model.start_sequence(4);
    sequence.trace_step(0, [](const lumen::OperatorTrace& event) {
        if (event.node.layer == 0 && event.node.id == 6)
            std::cout << event.node.op << " " << event.output[0] << '\n';
    });
}
```

[事件视图](../include/lumen/trace.hpp)只在同步回调期间有效。后续算子可能原地复用内存，跨节点比较前先复制数据。回调中不要重入同一序列。算子或观察器在前向过程中抛出异常后，序列重置，重试需重新输入历史。

当前观测范围是 CPU 解码块的输入和图节点输出。嵌入计算、末尾归一化、词表投影、采样以及 CUDA kernel 不在这条时间线内。
