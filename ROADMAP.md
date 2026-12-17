# Lumen 开发计划

**M4 单卡 CUDA 已完成 0.8B 整模对照**，下一步是 **M5.1 量化读取**。CUDA 前向算子均采用手写 kernel，包括 GEMV 和 GEMM。

范围限定为 C++20、GGUF、CPU 与单卡 CUDA。先用 Qwen3.5 Dense 0.8B 文本主干讲清推理流程，再依次验证 2B、4B、9B。27B、多卡与 HTTP 服务不排期。

## 当前能力

- M0～M3 已打通 GGUF 检查、分词、权重读取、逐层跟踪与单请求贪心生成。M3.1 支持 GGUF 聊天模板和多轮流式对话，M3.2 提供 [CPU 基准及输出投影实测](bench/cpu-projection.md)。
- M3.3 通过 [Backend 和 BackendSequence](include/lumen/backend.hpp) 分离模型与请求状态。默认实现为 CPU，另有[独立 C++ 接入示例](examples/custom-backend/main.cpp)。
- M3.4 支持请求级采样。M3.5 支持[跨轮复用与完整重放](README.md#m35-实验观察跨轮复用)，通过 `lumen-cli --show-reuse` 观察预填充量。
- M3.6 支持[固定历史与独立生成对照](eval/README.md)，已记录 0.8B BF16 和 F16 的独立 CPU 基线。
- M3.7 引入 [Tensor 和 TensorView](src/core/tensor.hpp)，CPU 投影和两类注意力已使用显式形状。支持[非连续布局与广播](README.md#非连续布局与广播)。
- M4 支持[单卡 CUDA](README.md#单卡-cuda-推理) 逐 token 解码和分块预填充，保留默认 CPU 构建。两份半精度 0.8B 文件相对 Lumen CPU 的[全词表与逐层验证](eval/README.md#单卡-cuda-对照)均通过。
- 已完成阶段的运行方式和验收记录见 [README](README.md#交付路线与验收)。

## 近期执行顺序

### M3.4 采样系统

[运行时](src/runtime/engine.cpp)已经拿到主机上的完整 FP32 logits。采样放在 `lumen::runtime`，CPU、自定义后端及 CUDA 共用同一实现。[使用示例](README.md#m34-实验观察一次随机采样)通过微型 GGUF 演示固定种子和原始 logits。

| 步骤 | 交付物 | 验收 |
| --- | --- | --- |
| M3.4.0 · 贪心基线（已完成） | 抽出独立[采样模块](src/runtime/sampler.cpp)，保留 `greedy_sample` 和已有头文件入口。将[采样回归](tests/sampler_test.cpp)移入仅链接运行时的测试 | 并列选最小 ID，空输入和非有限值报错。回调看见原始 logits，包含 EOS 决策。基准仍按固定步数贪心生成 |
| M3.4.1 · 候选分布（已完成） | 加入 `SamplingOptions`，用纯函数计算 Temperature、Top-K 和 Top-P 过滤后的候选及概率 | 测试手算分布、阈值边界、极端分数和非法参数。默认贪心路径不分配候选表 |
| M3.4.2 · 请求级采样（已完成） | 在 `GenerationOptions` 追加采样配置，按请求持有随机数引擎与可选 seed。保留原有停止与回调逻辑 | 同一实现和输入下固定种子可复现。插入其他请求或取消一次生成不改变重试结果。默认输出与贪心逐步一致 |
| M3.4.3 · 命令行（已接入） | 为 `lumen generate`、`lumen chat`、`lumen-cli` 共用参数解析和校验，保留 `--greedy`。`--show-top` 仅展示原始分数 | 同一组输入 ID 和参数下与 C++ 结果一致。覆盖错误诊断、流式输出及关闭分词器的构建。用完整 0.8B BF16、F16 分别复查默认生成 |
| M3.4.4 · Min-P 与重复惩罚（已完成） | 先对窗口内的不同 ID 做一次重复惩罚，温度缩放后按最高概率的比例过滤，再执行 Top-P | 默认关闭。覆盖重复 ID、负分数、窗口滚动、提示词边界及请求隔离 |

**基础采样**　关闭重复惩罚和 Min-P 时，温度默认 0，直接走贪心。正温度下先按分数降序、同分按 ID 升序取 Top-K，再减去最大值、除以温度并计算 softmax。按累计概率达到 Top-P 的最短前缀截断，保留越过阈值的候选，最后重新归一化。K 为 0 表示不限，超过词表大小时取全表。P 默认 1，允许范围为 `(0, 1]`，取 1 时跳过截断。拒绝负温度、非有限数值及非法范围。

例如输入分数为 `[ln 4, ln 2, 0, 0]`，温度为 1，K 为 3，先留下 ID 0、1、2，概率为 `[4/7, 2/7, 1/7]`。P 为 0.8 时留下 ID 0、1，最终概率为 `[2/3, 1/3]`。直接验证候选和概率，避免靠随机抽样次数判断算法是否正确。

**整模回归已复测**　[M3.6 的两份完整 GGUF](eval/README.md#08b-实测)均通过 `DefaultAndTopOneMatchGreedyContinuation`，默认贪心和 Top-K=1 与五步参考 ID 一致。

仅开发采样和请求控制时可跳过模型、分词器和聊天依赖。

```sh
cmake -S . -B build-runtime -DLUMEN_RUNTIME_ONLY=ON -DBUILD_TESTING=ON
cmake --build build-runtime --parallel
ctest --test-dir build-runtime --output-on-failure
```

### M3.5 会话与上下文（已实现）

[Session](include/lumen/engine.hpp) 跨轮持有序列，`Engine::generate` 保留独立请求语义。只复用已成功前向且与新提示词完全匹配的前缀。模板改写、分词结果变化或历史缩短时重置并重放。运行中取消和异常会释放序列，下一次使用完整输入恢复。

| 验收项 | 覆盖范围 |
| --- | --- |
| [运行时](tests/backend_test.cpp) | 检查真实前向次数、未回送的末尾 ID、EOS、上下文、空额度、取消、异常及重试 |
| [CPU](tests/cpu_sequence_test.cpp) 与[交错会话](tests/engine_test.cpp) | 八层微型模型逐层核对隐藏向量、KV、卷积窗口和递推矩阵。对比多轮 logits、输出 ID、位置和停止原因 |
| [聊天模板](tests/chat_template_test.cpp) 与[交互程序](tests/interactive.cmake) | 验证正常复用、切换思考模式、历史重编码、清空和上下文超限后重试 |
| [完整 0.8B](tests/reference_test.cpp) | `SessionSuffixMatchesFullVocabularyReplay` 在 M3.6 的 BF16 和 F16 文件上均通过 |

### M3.6 推理正确性评估（已实现）

[评估工具](eval/README.md)固定 GGUF 哈希、参考版本、提示词 ID、上下文、生成上限和后端信息。第一遍沿参考历史对照 logits、Top-K 和贪心 ID，第二遍独立生成并检查停止原因。报告最大绝对与相对误差、首个差异位置、候选 ID 和分数。双方提供隐藏向量时还能定位异常层。

- [GoogleTest](tests/evaluation_test.cpp) 与 [CLI 回归](tests/evaluation.cmake)用微型模型验证分数与隐藏向量扰动、历史分叉、停止条件和错误哈希。默认构建和测试无需真实权重或 llama.cpp。
- [0.8B 实测](eval/README.md#08b-实测)中，两份新 GGUF 各通过 8 项整模回归。32 步全词表对照中 F16 通过。BF16 的 Top-5 首次在位置 10 不同，位置 12 贪心分叉，重复实验复现了该差异。保留严格的候选判据，跨实现逐层定位仍待补充。

### M3.7 基础张量与内存抽象（已实现）

| 步骤 | 实现与验收 |
| --- | --- |
| M3.7.1 | [Shape](src/core/shape.hpp)、[DType](src/core/dtype.hpp) 和 [Device](src/core/device.hpp)。拥有存储的张量为连续 1～4 维，检查非法形状及大小溢出 |
| M3.7.2 | [TensorView](src/core/tensor_view.hpp) 提供前缀切片、reshape 和只读转换。设备视图不开放主机访问 |
| M3.7.3 | [CPU Buffer](src/core/buffer.hpp) 和 [Tensor](src/core/tensor.hpp) 使用独占所有权。通过[单元测试](tests/tensor_test.cpp)验证移动、显式复制与借用约束 |
| M3.7.4 | 解码层投影保留矩阵行列，KV 按位置和头访问，DeltaNet 按头和矩阵行更新。保留单维 CPU 算子与现有后端接口 |
| M3.7.5 | [零容差回归](eval/README.md#m37-重构回归)覆盖两种精度的 32 步全词表、24 层隐藏向量、生成 ID 与停止原因 |
| M3.7.6 | [非连续视图](src/core/tensor_view.hpp) 支持偏移、带符号步长、轴重排和倒序切片。CPU 矩阵乘可直接读取转置或带填充的权重 |
| M3.7.7 | [通用广播](src/backends/cpu/broadcast.hpp) 按末轴对齐，用零步长只读视图扩展输入。[测试](tests/broadcast_test.cpp)覆盖四维运算、非连续输入、重复行列与形状冲突 |

## 后端与模型扩展

进入整模对照前，先按 [0.8B 对照测试](README.md#08b-半精度权重与对照测试)在同一份完整 GGUF 上跑通 CPU 参考测试。仅含目录或前四层的文件只用于对应阶段。对每个尺寸分别记录目录检查、CPU 生成、CUDA 生成及权重编码。

| 阶段 | 工作范围 | 验收条件 |
| --- | --- | --- |
| M4.1 单卡算子（已实现） | 可选 CUDA 构建，管理设备缓冲区、传输和同步。手写矩阵乘、归约、RoPE、全注意力与 DeltaNet 单步更新 | 小张量逐项对照 CPU，覆盖非方阵、不同 K/V 头数和连续多步状态。保留无 CUDA 的默认构建 |
| M4.2 单卡整模（0.8B 已验证） | 实现 `Backend` 与 `BackendSequence`，设备常驻权重和请求状态。先逐 token 跑通 0.8B，再做分块预填充 | 对照相同历史下的 CPU logits 和生成 ID。验证分块等价、取消和资源释放。显式同步后测量吞吐和峰值显存 |
| M5.1 量化读取 | 优先使用 0.8B Q4_1 样本，先做解码到 FP32 的参考实现，再增加 Q8_0 和 Q4_0。目录检查通过仅代表形状可识别 | 手算块解码，覆盖跨块切片、混合 F32 和量化权重、共享投影和越界诊断。用同一量化文件对照参考实现的 logits 与生成结果 |
| M5.2 混合量化与模型适配 | 按实际 Q4_K_M 文件补齐 Q4_K、Q5_K、Q6_K 等编码。0.8B 稳定后再扩展模型尺寸 | 分别记录文件校验、CPU 推理和 CUDA 推理的实测范围。没有对应模型和基线时不声明支持 |
| M6 多请求推理 | 在会话隔离验证通过后引入批量生成、连续批处理、分块调度、分页 KV 和槽位回收 | 批量与单独执行一致。交错请求的取消、失败和复用不泄漏其他会话的 KV 或递推状态。通过 C++ 接口验收，无需网络服务 |

## 暂缓事项

CPU GEMV、量化专用 SIMD、算子融合等性能工作后续再评估。恢复优化时使用相同硬件、模型、线程数和测量参数，分别报告首次请求与预热后的结果，并检查完整 logits 和峰值内存。
