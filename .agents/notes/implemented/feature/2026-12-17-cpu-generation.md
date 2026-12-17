# Agent Note: Qwen3.5 单请求生成与序列边界

Status: implemented

## Problem

四层跟踪无法给出下一个 token。0.8B 样本还可能把一个附加 MTP 层计入总层数。误把这层当成主干会改变输出，直接拒绝文件又会挡住标准的逐 token 生成。

## Decision

`CpuModel::start_sequence()` 默认加载全部文本层。`trace` 显式传入深度，默认四层。权重随需求加载，序列单独保存层数，这样同一模型上的完整序列与部分序列可以交错使用。若 GGUF 声明一个附加 MTP 层，则先确认末尾的 `nextn.eh_proj.weight`，再从总层数中扣除它。完整前向和内存估算使用相同的主干层数。

`CpuSequence::step()` 只更新状态。`logits()` 复制完整主干最后一层的输出再做 RMSNorm 和投影，保留可重复读取的原始残差。把部分序列误作完整前向会报错。

`Engine` 通过[后端接口](../architecture/2026-12-17-backend.md)创建独立序列，路径构造函数默认使用 CPU。

`Engine::generate()` 按提示词与续写的总长度限制上下文。位置单独统计成功前向的次数。只有还需预测下一个 token 才回送刚选出的 ID。EOS 不写入输出或缓存。没有生成空间时，验证输入后立即返回，位置为零。

`GenerationOptions::on_token` 在每个非 EOS 的 ID 进入结果后同步执行，先于下一步前向。它不依赖文本功能，调用者可以立即显示结果。`on_logits` 仍包括 EOS 的采样决策。仅从分数回调重新选 token 会把采样策略复制到应用。先生成完整回答再拆成片段也无法缩短首次显示的等待时间。

`should_stop` 允许在预填充和解码步骤间取消。引擎返回已经发出的 ID 和实际位置，当前算子执行期间仍需等待。每次请求的序列独立，取消不会留下半步状态。同步回调中的耗时直接计入生成时间。

[权重读取](2026-12-17-half-weights.md)按张量编码将 BF16、F16 和 F32 权重提供给 FP32 前向计算。

[聊天模板](2026-12-17-chat-template.md)在分词前处理消息。引擎仍只接受 ID，原始续写路径不受模板影响。

[CPU 基准测量](2026-12-17-cpu-benchmark.md)单独记录主干前向与输出投影时间，线程设置保留每行内部的累加顺序。

## Alternatives considered

- 每步直接返回 logits 可以简化调用，但预填充中间位置也会扫描整个输出矩阵。
- 强制所有序列加载完整模型能统一调用方式，但会提高四层实验的内存要求。
- 直接按文件声明的总层数执行可以简化配置读取，但带 MTP 的样本会多执行一个使用独立输入投影的模块。

## Consequences

预填充避免多余的词表投影，四层实验也可以独立运行。直接调用无参 `start_sequence()` 的旧程序会加载更多权重，需要限制内存时可传入 4。[输出投影缓存](../architecture/2026-12-17-packed-output.md)由模型在首次投影时创建，所有序列共享。重置只清除请求状态。推测解码需要额外的状态与输入，当前跳过 MTP 的规则只适用于逐 token 解码。

## Testing

运行 `ctest --test-dir build --output-on-failure`。八层微型模型覆盖交错跟踪和重置，带词表的模型覆盖首步与连续生成、EOS、逐 token 回调的时序、取消后的新请求和输出格式。配置 `LUMEN_TEST_MODEL` 后用 `ctest --test-dir build -L reference --output-on-failure` 核对四层检查点与 24 层固定历史的五步 logits。README 记录模型哈希和独立对照参数。
