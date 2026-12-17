# 手写 FlashAttention 实验

## 为什么可以边读 KV 边计算

对一个查询头，记第 i 个分数为 `sᵢ = dot(q, kᵢ) / sqrt(d)`。标准路径先保存从位置 0 到当前查询位置的全部分数，做 Softmax，再加权求和。分块实现每次只保留最多 32 个分数，并为已处理的前缀维护三个量。

| 变量 | 意义 | 初始值 |
| --- | --- | --- |
| m | 目前最大的分数 | −∞ |
| l | 以 m 为基准的指数和 | 0 |
| a | 以同一基准累积的 V 加权向量 | 零向量 |

每读入一块可见的 K/V，就用下式更新。新最大值增大时，旧分母和旧分子必须同时缩放，否则不同块的权重会失去可比性。

```text
next = max(m, max(scores))
alpha = exp(m - next)
l = alpha * l + sum(exp(sᵢ - next))
a = alpha * a + sum(exp(sᵢ - next) * vᵢ)
m = next
```

读完可见前缀后输出 `(a / l) * sigmoid(gate)`。每个查询仍然访问它能看到的全部位置。分块节省了分数暂存空间，完整预填充的注意力计算量仍随长度平方增长。

- [CPU](../src/models/qwen35/full_attention.cpp) 复用输出向量累积 a，每个头的分数暂存只需 32 个 float。标准路径逐头复用一个长度为当前可见位置数的向量。
- [CUDA](../src/backends/cuda/attention.cu) 用 128 个线程处理一个查询头。预填充时一个线程块处理最多 4 行查询，按各自的绝对位置屏蔽未来的键。每个线程束先协作完成点积，再按查询行归约最大值和指数和。解码时使用单行特化。[序列工作区](../src/models/qwen35/cuda_model.cpp) 省去标准路径上形状为 `[query_heads, capacity]` 的全局分数缓冲区。
- KV 分页和计算分块独立。一次预填充写入限制在同一页，读取可以跨页。不同请求的解码行分别使用自己的页表和位置。已归一化、旋转的 Q/K 以及缓存中的 V 在两条路径中格式相同。

## 怎样复核数值

分别对 0.8B F16、BF16 GGUF 执行下列命令。每个文件使用自己的参考记录。记录会包含 32 步全词表分数和隐藏向量，约 163 MiB。

```sh
model=/path/to/Qwen3.5-0.8B-F16.gguf
./build/lumen-eval record "$model" --device cpu --threads 4 --flash-attn off \
    --ids 114033,134780,96948 --context 512 --max-new-tokens 32 --top-k 5 --layers > reference.json
./build/lumen-eval check "$model" reference.json --device cpu --threads 4 \
    --flash-attn on --atol 0.002 --rtol 0.0002
./build-cuda/lumen-eval check "$model" reference.json --device cuda \
    --flash-attn on --atol 0.002 --rtol 0.0002
```

本次使用已有的 Lumen CPU 四线程标准路径记录（`a4c7be6`）。四组均通过每步 248320 个 logits 和 24 层隐藏向量的容差检查，32 步的 Top-5 ID 及独立贪心生成结果均一致。表中给出全词表 logits 的最大绝对误差。

| 后端 | F16 | BF16 |
| --- | ---: | ---: |
| CPU，4 线程 | 3.81e-5 | 4.10e-5 |
| CUDA | 5.20e-5 | 5.10e-5 |

[CPU 单测](../tests/full_attention_test.cpp)覆盖相等分数、极大分数和跨块更新。[CUDA 单测](../tests/cuda_test.cpp)对比同一批查询的分块结果与逐位置标准结果，检查尾块、因果遮罩、分页前缀复用和批内重排。

## 分开测量预填充与解码

```sh
for p in 128 512; do
    for mode in off on; do
        ./build-cuda/lumen-bench "$model" --device cuda --flash-attn "$mode" \
            -p "$p" -n 32 -w 1 -r 3 -o json
    done
done
```

RTX 3060 Ti 8 GiB，Release，SM 86，Qwen3.5-0.8B F16 GGUF，单请求固定生成 32 个 token。预热 1 次，表中为 3 次测量的均值。两组提示词下开关前后各自的 32 个输出 ID 完全相同。JSON 中的 `flash_attn` 布尔字段记录本次开关状态。

| 提示词 token 数 | FlashAttention | 预填充 token/s | 解码 token/s | 首 token 延迟 ms |
| ---: | --- | ---: | ---: | ---: |
| 128 | off | 583.63 | 127.26 | 221.32 |
| 128 | on | 613.23 | 126.38 | 210.74 |
| 512 | off | 520.94 | 116.97 | 984.80 |
| 512 | on | 590.62 | 113.05 | 868.92 |

这两组测量中，开启后预填充吞吐分别提高约 5.1% 和 13.4%，解码吞吐分别下降约 0.7% 和 3.3%。一次解码只有一行查询，无法像分块预填充一样在多行之间共享 K/V 读取。交互程序为检查取消会逐 token 输入提示词，实际速度需要单独测量。这里的吞吐只代表上述 CUDA 配置。
