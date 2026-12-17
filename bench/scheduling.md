# 多请求推理实验

## 观察一次调度

先按[构建说明](../README.md#单卡-cuda-推理)编译并运行测试。下例使用生成的微型模型，预热次数为零，便于从请求 1 开始阅读轨迹。

```sh
./build-cuda/lumen-bench build-cuda/tests/deep.gguf --device cuda \
    --num-requests 4 --batch-size 2 --max-batched-tokens 4 --prefill-chunk 3 \
    --mixed -p 8 -n 4 -w 0 -r 1 --trace-schedule -o json
```

`--trace-schedule` 将第一轮测量的完整轨迹写入标准错误，标准输出仍可解析为 JSON。第 4 轮可看到两个解码请求处于不同位置，实际批宽均为 2。

```text
round=4 id=1 phase=decode processed=1 position=9 decode_batch=2 token=1
round=4 id=2 phase=decode processed=1 position=3 decode_batch=2 token=2
```

`processed` 表示本轮新完成的输入位置，`position` 为累计位置。每轮的 `processed` 之和不超过 `--max-batched-tokens`。`decode_batch` 为 0 表示本次没有解码前向，1 表示独立解码。轨迹会占用额外内存，测量性能时关闭。

## 真实模型的数值对照

[可选 GTest](../tests/cuda_test.cpp) 在同一 CUDA 模型上将四条不同提示词分别生成，再用 `generate_batch()` 一起生成。每条最多 32 步，逐步核对全词表 logits，并断言贪心 ID、位置和停止原因一致。使用[相同的两份 0.8B 文件](../eval/README.md#单卡-cuda-对照)，每份文件共比较 31,784,960 个分数。

| 文件编码 | 请求数 × 决策数 | logits 最大绝对误差（约） | 生成 ID 与停止原因 |
| --- | ---: | ---: | --- |
| F16 | 4 × 32 | 0.000039 | 全部一致 |
| BF16 | 4 × 32 | 0.000047 | 全部一致 |

对照基线是单条 CUDA 生成。GEMM 和 GEMV 的累加顺序不同，按 `0.002 + 0.0002 × |参考值|` 检查。结果仅覆盖这些输入，已有的 BF16 与 llama.cpp 分叉仍单独跟踪。微型模型还检查了批宽 1、2、4，调换批内行顺序、KV 扩容和提前结束时各层隐藏向量与缓存的行为。

```sh
model=/path/to/Qwen3.5-0.8B-F16.gguf
cmake -S . -B build-cuda -DLUMEN_CUDA=ON -DLUMEN_TEST_MODEL="$model"
cmake --build build-cuda --target lumen_cuda_tests --parallel
./build-cuda/tests/lumen_cuda_tests --gtest_filter='*RealBatch*' \
    --gtest_output=xml:build-cuda/batch-reference.xml
```

将模型换为 BF16 可复跑另一组。清空 CMake 变量 `LUMEN_TEST_MODEL` 可恢复默认测试集。

## 单卡测量

使用 RTX 3060 Ti 8 GiB、CUDA 13.2、GCC 13.3、Release 和 0.8B F16 GGUF。计算及缓存为 FP32。每次测量一次性提交 8 条请求，按提交顺序交替使用 32 和 8 个提示词 ID，最多各生成 16 个 token。三个配置都生成了 128 个 token，逐请求 ID 一致。预热一次，再取三次测量的均值。

```sh
run_schedule_bench() {
    ./build-cuda/lumen-bench "$model" --device cuda --num-requests 8 \
        --mixed -p 32 -n 16 -w 1 -r 3 -o json "$@"
}
run_schedule_bench --batch-size 1
run_schedule_bench --batch-size 4 --no-batch-decode
run_schedule_bench --batch-size 4
```

| 执行方式 | 最大解码批宽 | 平均排队 ms | 平均首 token ms | 平均输出间隔 ms | 请求/s | 输出 token/s | 显存采样最高值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐个执行 | 1 | 554.5 | 595.1 | 7.7 | 6.40 | 102.5 | 3032 |
| 4 路交错，逐条解码 | 1 | 313.0 | 476.0 | 30.9 | 6.39 | 102.2 | 3114 |
| 4 路交错，批量解码 | 4 | 299.6 | 462.4 | 29.1 | 6.68 | 106.8 | 3114 |

排队时间缩短使更多请求较早拿到首个 token。单条请求在相邻两次输出之间也要等待同轮其他请求的计算。本次批量解码相比逐个执行提升约 4.3% 的总吞吐，单请求的出字间隔则明显增加。该结果受批宽、提示词长度和 GPU 影响。

### 如何读报告

- [测量循环](scheduled.cpp)使用同步的 `Engine::step()`，同一轮的所有事件在返回时一起计时。排队时间从提交算到首次安排该请求的轮次开始。TTFT 从提交算到交付首 token，ITL 按全部相邻输出间隔取平均。没有输出的请求不参与 TTFT，没有相邻输出时省略 ITL。
- 多请求模式遵守 EOS，`-n` 为每条请求的上限。吞吐按实际输出总数和整组耗时计算，包含预填充、序列分配、输出投影和主机采样，模型加载单独计时。`request_outputs` 按提交顺序排列。省略 `--num-requests` 保留原有固定步数基准。
- `peak_rss_mib` 是主机进程常驻内存最高值，本次三种模式均约 239 MiB。显存另按 PID 轮询 `nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits`，每次查询后等 80 ms。三组分别采样 66、66、64 次，可能遗漏瞬时峰值。
- 以默认 32 行 CUDA 工作区为例，按[实际张量形状](../src/models/qwen35/cuda_model.cpp)计算，每条活跃序列约需 6.45 MiB 固定工作区，含逐层隐藏向量和 logits。另有 18 MiB 递推矩阵、约 1.27 MiB 卷积历史、每个已分配位置 24 KiB 的 KV 和 32 字节的注意力分数。这是 M5 连续 KV 布局的测量。M6 改用[分页和独立状态槽](cache.md)，共享权重和运行库仍另计。
