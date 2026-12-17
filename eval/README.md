# M3.6 推理正确性评估

[评估器](evaluation.cpp)回答两个问题。同一段历史下，两端算出的分数和候选是否一致？允许引擎把自己的输出送回下一步时，它最终生成了哪些 ID，为什么停止？

## 从微型模型开始

在项目根目录按[构建说明](../README.md#构建与试用)运行默认构建和 CTest。测试生成的八层微型 GGUF 足以演示全词表和逐层对照。

```sh
./build/lumen-eval record build/tests/deep.gguf --ids 0,1 \
    --max-new-tokens 3 --top-k 2 --layers > build/deep.reference.json
./build/lumen-eval check build/tests/deep.gguf build/deep.reference.json
```

这里两端都是 Lumen CPU，适合保存改动前的快照。相同构建重放时，预期 `passed=true`、`max_abs=0`。要观察失败，可将参考文件中 `frames[1].hidden[3][0]` 的值改为 `1000` 再检查。[CLI 测试](../tests/evaluation.cmake)自动做了该实验，也修改了下一步的 logit 并验证模型哈希不匹配会被拒绝。

- `record` 从原始 ID 开始，不补特殊标记。默认单线程、使用模型上下文、最多生成 5 个 token、报告 Top-1。`--top-k` 控制报告范围，始终贪心解码。
- `check` 读取参考文件中的请求设置，逐字节校验 GGUF 的 SHA-256。参考文件与报告分别采用 `lumen-reference-v1` 和 `lumen-report-v1`，标准输出只有 JSON。退出码 0 表示通过，1 表示对照发现差异，2 表示参数、文件或运行错误。
- 完整参考的每帧 `ids` 为空，`scores` 按词表顺序排列。抽样参考的两列一一对应，必须包含真实 Top-K。每步比较多少个分数见 `steps[].count`。32 步的 0.8B 完整参考约为 148 MiB，读取时还需 JSON 解析内存。建议保存在构建目录。
- `--layers` 在 CPU 和 CUDA 上都可为每次决策保存最近一次前向后的各层隐藏向量。首帧对应提示词最后一个 ID。层号从 0 开始，`layers_compared` 为 0 时无法定位异常层。当前 llama.cpp 导出仅提供 logits。

## 如何判断差异

第一遍逐个输入提示词 ID，随后始终送回**参考端**的贪心 ID。即使某一步选错，也能在相同历史下观察后续位置。第二遍通过 `Engine::generate` 独立生成，核对输出 ID、结束位置和停止原因。EOS 决策有分数，EOS 本身不进入返回的 token 列表。

| 报告字段 | 含义 |
| --- | --- |
| `reference`、`build`、`backend`、`threads` | 模型哈希、参考实现及请求设置，待测 Lumen 版本、编译器、构建类型、后端与线程数 |
| `first_difference`、`steps[].position` | 首次差异与每次决策前已经输入的 ID 数。提示词长度为 3 时，第 1 次决策的位置为 3 |
| `expected_top`、`actual_top` | 各端按分数降序排列的 ID，分数相同时小 ID 优先。对应分数为 `expected_scores` 和 `actual_scores` |
| `top_k_match`、`greedy_match` | 分别比较 Top-K 集合和第一名。分数都在容差内也可能换位，两项独立判定 |
| `max_abs`、`max_rel` | logits 的全程或单步最大绝对误差及最大相对误差。相对误差用绝对误差除以 `max(abs(reference), 1e-8)`。参考分数接近零时这个比值可能很大 |
| `first_bad_id`、`first_bad_layer` | 该步按参考顺序首个超出容差的 logit ID 和首个超出容差的隐藏层，未发现时为 `null` |
| `generation_match`、`tokens`、`stop`、`position` | 独立生成是否一致，以及实际输出、停止原因和最后位置 |

逐元素判据是 `abs(actual - reference) <= atol + rtol * abs(reference)`，适用于 logits 和隐藏向量。文件对照默认两项容差均为 0。放宽容差不会跳过候选、生成或停止检查。

## 用真实模型快速回归

```sh
./build/lumen-eval check "$model" --qwen35 --threads 4
```

`$model` 指向下表或[早期对照记录](../README.md#08b-半精度权重与对照测试)中列出的文件。[内置样本](qwen35.cpp)按完整 SHA-256 选取，保留 5 次决策的 Top-5、ID 0 和 EOS，共 35 个分数，默认 `atol=0.05`、`rtol=0`。只要文件哈希变化，就需要为该文件重新导出参考。

## 用 llama.cpp 导出独立参考

仅离线导出工具需要 llama.cpp。以下命令假设 `$llama` 是已检出版本 `781dbc5ac98921dbdb5e5b2ec5b7a50960e937d4` 的源码目录。使用带版本号的 CMake 安装包时可直接进行第二次配置。

```sh
cmake -S "$llama" -B build-llama -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PWD/build-llama/local" \
    -DLLAMA_BUILD_COMMIT="$(git -C "$llama" rev-parse HEAD)" \
    -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON -DGGML_CUDA=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
cmake --build build-llama --target install --parallel 4
cmake -S . -B build-llama-eval -DCMAKE_BUILD_TYPE=Release \
    -DLUMEN_EVAL=ON -DLUMEN_LLAMA_REFERENCE=ON \
    -DCMAKE_PREFIX_PATH="$PWD/build-llama/local"
cmake --build build-llama-eval --target lumen-eval --parallel 4
```

先将 `model` 设为所测 GGUF 的路径。下面的示例适用于本次 F16 文件。复现 BF16 时改用其文件和 `--atol 0.08`，预期检查退出码为 1。保留不同文件的参考时请分别命名。

```sh
./build-llama-eval/lumen-eval record "$model" --llama \
    --ids 114033,134780,96948 --context 512 --max-new-tokens 32 \
    --top-k 5 --threads 4 > build/reference.json
./build/lumen-eval check "$model" build/reference.json \
    --threads 4 --atol 0.02 > build/report.json
```

## 0.8B 实测

本次使用 Qwen3.5-0.8B 源版本 `2fc06364715b967f1860aea9cf38778875588b17`，单个 safetensors 分片的 SHA-256 为 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`。用上述 llama.cpp 的 `convert_hf_to_gguf.py Qwen3.5-0.8B --outtype bf16` 和 `--outtype f16` 分别转出。转换环境为 PyTorch 2.11.0 CPU、Transformers 4.57.6，转换器回退到直接读取原始 `config.json`。转换和模型下载均不属于引擎的构建步骤。

| 精度 | GGUF SHA-256 | 五步抽样最大绝对误差 |
| --- | --- | ---: |
| BF16 | `b49f9aa3a61b46bed2d275f8f1d8378bdb9cddc0b7f83143368ef42744bec724` | 0.0294271 |
| F16 | `baff141b008cc17319489fefa83c8f6b8a8c306fa2a4f91dd7ece1713b337123` | 0.00299263 |

Lumen `8a29841`，Ryzen 7 7700，GCC 13.3，Release。两端均用 CPU 4 线程、FP32 KV，参考端关闭 Flash Attention。按上面的命令对照 32 次生成决策，每次比较 248,320 个分数，共 7,946,240 个。两端都因达到生成上限而停止。下表的绝对容差按早期样本的误差范围预设，相对容差为 0。

| 精度 | 绝对容差 | 最大绝对误差 | 最大相对误差 | Top-5 集合一致 | 固定历史贪心一致 | 独立生成 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| BF16 | 0.08 | 0.0623810 | 1.303 × 10⁶ | 31/32 | 31/32 | 第 10 个新 ID 分叉 |
| F16 | 0.02 | 0.00812101 | 1055.59 | 32/32 | 32/32 | 32 个 ID 一致 |

**BF16 全词表对照未通过。** 位置 10 的第五名在参考端为 98128，Lumen 为 198。位置 12 的前两名在参考端为 111071 和 112395，分数分别为 14.496094 和 14.491675。Lumen 给这两个 ID 的分数分别为 14.497816 和 14.507683，第一名发生变化。独立重复导出与检查得到相同结果。现有跨实现数据不能确定首个产生差异的层。同文件的 Lumen CPU 对照和外部参考对照见[单卡 CUDA 实验](#单卡-cuda-对照)。

## M3.7 重构回归

用重构前的 Lumen CPU 版本 `a4c7be6` 记录快照，再用迁移投影、KV 和 DeltaNet 后的 `c453580` 检查。使用上表的两份 GGUF，GCC 13.3，Release，CPU 4 线程。把 `before` 和 `after` 分别设为两个版本的 `lumen-eval` 路径，`model_dir` 设为模型目录。在项目根目录运行以下命令。

```sh
(
set -e
mkdir -p build
for fmt in BF16 F16; do
    model="$model_dir/Qwen3.5-0.8B-$fmt.gguf"
    "$before" record "$model" --ids 114033,134780,96948 --context 512 \
        --max-new-tokens 32 --top-k 5 --layers --threads 4 > "build/$fmt.before.json"
    "$after" check "$model" "build/$fmt.before.json" --atol 0 --rtol 0 \
        --threads 4 > "build/$fmt.report.json"
done
)
```

每份文件比较 7,946,240 个 logits 和 768 份隐藏向量（32 步 × 24 层）。两份文件的 logits 最大绝对误差和最大相对误差均为 0，所有隐藏向量逐元素相等，Top-5 集合和贪心 ID 全部一致。独立生成均在 32 个新 token 后达到上限，生成序列与各自快照相同。该实验只验证 Lumen CPU 重构前后的行为。前节中 BF16 相对 llama.cpp 的分叉依然存在。

## 单卡 CUDA 对照

按[单卡构建说明](../README.md#单卡-cuda-推理)生成 Release 可执行文件。实验使用 RTX 3060 Ti 8 GiB、CUDA 13.2、GCC 13.3 和上文同一对 0.8B GGUF。F16、BF16 表示文件中的权重编码，两个后端都按 FP32 计算。

### 同一模型与 Lumen CPU 对照

实测使用上节的 CPU 快照和 `8630c87` 的 CUDA 前向。下面的命令可以在本地重新生成快照并检查两份文件。

```sh
model_dir=/path/to/models
for fmt in BF16 F16; do
    model="$model_dir/Qwen3.5-0.8B-$fmt.gguf"
    ./build-cuda/lumen-eval record "$model" --device cpu --threads 4 \
        --ids 114033,134780,96948 --context 512 --max-new-tokens 32 --top-k 5 \
        --layers > "build-cuda/$fmt.cpu.json"
    ./build-cuda/lumen-eval check "$model" "build-cuda/$fmt.cpu.json" \
        --device cuda --atol 0.002 --rtol 0.0002 > "build-cuda/$fmt.report.json"
done
```

| GGUF | logits 最大绝对误差 | Top-5 集合一致 | 贪心 ID 一致 | 隐藏向量通过 | 独立生成 |
| --- | ---: | ---: | ---: | ---: | --- |
| BF16 | 5.293 × 10⁻⁵ | 32/32 | 32/32 | 768/768 | 32 个 ID 和停止原因一致 |
| F16 | 5.198 × 10⁻⁵ | 32/32 | 32/32 | 768/768 | 32 个 ID 和停止原因一致 |

每份文件比较 7,946,240 个 logits。固定历史逐步检查各层，独立生成走默认分块预填充，两端都因达到生成上限而停止。微型 GGUF 测试另用 1、3、8、32 四种块大小检查跨块状态。

### 与 llama.cpp 独立参考对照

使用上文的 llama.cpp 全词表快照，给 `check` 追加 `--device cuda`。F16 使用绝对容差 0.02，最大绝对误差 0.008122，32 步与独立生成均通过。**BF16 未通过**。绝对容差 0.08 下最大绝对误差 0.062397，但位置 10 的 Top-5 集合有差异，位置 12 的贪心 ID 为 112395，参考为 111071，独立生成也发生分叉。Lumen CPU 上出现了相同的两处分歧。现有外部参考无法定位首个出现偏差的层。

### 吞吐与显存

对 F16 文件运行 `lumen-bench "$model" --device cuda -p 128 -n 32 -w 1 -r 3 -o json`，预热一次后取三轮均值。预填充为 584.8 token/s，解码为 127.4 token/s。计时包含流同步，解码包含输出投影和主机采样。模型加载单独计时。

另用 F16 文件循环输入 114033、134780、96948，截取前 4096 个 ID，设置 `--context 4097 --max-new-tokens 1 --greedy`，生成 ID 134780。按进程 PID 查询 `nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits`，每次查询后等待 80 ms。243 次有效采样中的最高值为 **3128 MiB**，包含权重、工作区、请求状态和运行库。采样可能遗漏瞬时峰值。这次长上下文实验只检查运行和显存占用，未做逐位置数值对照。
