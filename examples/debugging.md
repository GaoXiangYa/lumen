# 实验 · 从计算图找到第一个 NaN

本实验用 CPU 跑一个微型 Qwen3.5 解码器。先跟着一次残差相加核对数值，再换成一份故意损坏的权重，找出哪个算子的哪个输出元素首次异常。全程不需要下载模型，也不需要启动服务。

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

## 2. 用一个元素复算残差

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

默认只导出统计量。元素数较多时，`--values` 会显著增加输出体积，请先缩小输入和层范围。报告含 token ID，原始数值也可能透露输入信息，分享前请检查。

## 3. 定位一次数值错误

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

## 4. 选择调试工具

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

## 5. 在 C++ 里打断点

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
