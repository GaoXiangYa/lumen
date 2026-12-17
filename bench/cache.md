# M6 缓存实验

## 先理解每页和每槽的成本

[CacheLayout](../src/models/qwen35/cache.hpp) 从 GGUF 配置推导大小。以下数字针对 Qwen3.5-0.8B，KV 和线性注意力状态均为 FP32，每页 16 个位置。

| 存储 | 元素数 | 占用 |
| --- | --- | ---: |
| 一页 KV | 6 层 × 2 份 × 16 个位置 × 2 个 KV 头 × 256 维 | 384 KiB |
| 递推矩阵 | 18 层 × 16 个 V 头 × 128 × 128 | 18 MiB |
| 因果卷积历史 | 18 层 × 3 步 × 6144 通道 | 1.266 MiB |
| 各层隐藏向量 | 24 层 × 1024 维 | 0.094 MiB |
| 一个状态槽 | 递推矩阵、卷积历史与隐藏向量合计 | 19.359 MiB |

每条活跃序列和每份快照各持有一个状态槽。完整 KV 页按引用共享。同一前缀的第 16、32、48、64 个位置有四份快照时，累计持有四个槽和四页 KV。状态槽开销明显高于页本身。设置较大的页长可以减少保存快照的频率，但前缀分叉时需要重算更多尾部位置。

## 用真实模型比较开关前缀缓存

按[单卡构建说明](../README.md#单卡-cuda-推理)编译。实验使用 RTX 3060 Ti 8 GiB、CUDA 13.2、GCC 13.3、Release 和[同一份 0.8B F16 GGUF](../eval/README.md#单卡-cuda-对照)。给 8 条长度为 72 的提示词设置相同的前 64 个 ID，每条最多生成 8 个 token。4 个活跃槽位，缓存上限 192 MiB。预热 1 轮，在相同模型实例上重复测量 3 轮。

```sh
model=/path/to/Qwen3.5-0.8B-F16.gguf
for snapshots in 0 4; do
    ./build-cuda/lumen-bench "$model" --device cuda --num-requests 8 \
        --batch-size 4 -p 72 -n 8 -w 1 -r 3 --page-tokens 16 \
        --shared-prefix 64 --cache-mib 192 --prefix-cache "$snapshots" \
        -o json > "build-cuda/cache-$snapshots.json"
done
```

| 指标 | 关闭快照 | 最多 4 份快照 |
| --- | ---: | ---: |
| 测量期命中请求 | 0/24 | 24/24 |
| 测量期复用位置总数 | 0 | 1536 |
| 平均首 token 延迟，含排队 | 906.4 ms | 256.1 ms |
| 平均输出间隔 | 29.4 ms | 29.2 ms |
| 端到端输出吞吐 | 43.2 token/s | 104.1 token/s |
| 缓存池峰值 | 84.94 MiB | 158.63 MiB |

两个配置每轮均生成 64 个 token，按请求核对 ID 完全相同。启用快照后，每条请求仍需处理 8 个提示词位置和后续解码。这个负载刻意重复了较长前缀，主要收益来自减少预填充。若前缀很少重复，复制快照会占用额外带宽和显存。可用 `-w 0 -r 1` 观察首次填充，用 `--trace-schedule` 查看每个事件的 `processed` 和 `reused`。

### 如何复核预算

- 关闭快照时，最大已计算位置数为 72 + 7 = 79，每条请求用 5 页。峰值为 4 个状态槽加 20 页 KV。
- 开启快照时，4 条活跃序列与 4 份快照共同使用 8 个槽。前 4 页共享，每条序列另有 1 页私有尾部，共 8 页。峰值为 8 个槽加 8 页 KV。
- JSON 中 `cache.measured_hits`、`cache.measured_reused_tokens` 仅累计测量轮次。`peak_bytes`、`evictions`、`page_reuses`、`slot_reuses` 从模型加载起累计，包含预热。`used_pages` 和 `used_slots` 表示结束时仍被引用的物理对象数。`reserved_bytes` 还计入可复用的空闲对象。
- `--cache-mib` 限制缓存池的数据容量。实际进程还需要模型权重、工作区、页表和运行库等空间。`peak_rss_mib` 仅统计主机常驻内存。缓存不足时先丢弃空闲缓冲区，随后按 LRU 顺序淘汰快照。活跃请求的页在最后一个引用释放前不会回收。

## 正确性与错误恢复

[CPU 和 CUDA 共用的测试](../tests/cache_checks.hpp)覆盖精确命中、分叉、清理快照时仍有请求持页、取消后继续生成，以及仅剩一页时两个解码请求竞争预算。后者只让成功预留页的请求进入计算，另一条返回 `CacheExhausted`。测试随后复用缓存继续生成。

[真实 CUDA 对照](../tests/cuda_test.cpp)用 ID 0 到 47 构造提示词 A，复制后把下标 35 的 ID 改为 114033 得到 B。先完整运行 B 并保存分数，清空缓存，运行 A 后再运行 B。B 恢复到位置 32，从第 33 个提示词 ID 开始重算。F16 和 BF16 两份文件均通过 16 步全词表逐元素相等检查，每份比较 3,973,120 个分数。再次输入 A 时可复用全部 48 个位置。

```sh
cmake -S . -B build-cuda -DLUMEN_CUDA=ON -DLUMEN_TEST_MODEL="$model"
cmake --build build-cuda --target lumen_cuda_tests --parallel
./build-cuda/tests/lumen_cuda_tests --gtest_filter='*RealPrefix*:*RealBatch*'
```

将 `model` 换成 BF16 文件可复跑另一组。测试后用 `cmake -S . -B build-cuda -DLUMEN_TEST_MODEL=` 恢复默认配置。CPU 另按[重构回归](../eval/README.md#m37-重构回归)重放两份历史 CPU 快照，每份 32 步、768 份隐藏向量，最大 logits 绝对误差均为 0。

### 跨 256 页的长输入

按[此前的长上下文实验](../eval/README.md#单卡-cuda-对照)循环输入 4096 个 ID，默认 16 个位置一页，关闭跨请求快照。F16 模型仍输出 ID 134780。逐位置计算页号的初版运行约 47.9 秒。改为在 [CUDA 汇总核函数](../src/backends/cuda/attention.cu) 中每页解析一次地址，按原顺序累加，复测约 23.9 秒。两次均为单次墙钟测量，含模型加载。复测中进程显存 242 次采样的最高值为 3134 MiB。这项实验只验证长输入可运行和最终 ID，未逐位置比较全部分数。
