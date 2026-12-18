# 实验：给 Lumen 接入一个新模型

先运行仓库内的[课堂模型](graph_model.cpp)。它的词表只有三个 token，只使用 CPU 和公开头文件。测试夹具会在本地写出一份包含矩阵和架构名的小 GGUF，不依赖下载模型文件。

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --target lumen lumen-graph-example lumen_fixtures
ctest --test-dir build -R '^make_fixtures$' --output-on-failure
./build/lumen-graph-example build/tests/classroom.gguf
./build/lumen graph build/tests/deep.gguf
```

## 先手算一步

`classroom.gguf` 只有一个 3×3 的 FP32 权重 `transition.weight`。将三个 token 分别表示为三个独热向量。输入 token 0 时，先取矩阵第一列，然后执行 ReLU 和残差相加。

```text
               ┌ 0 -1  2 ┐
W =            │ 2  0 -1 │
               └-1  2  0 ┘

%0 = x                 [1, 0,  0]
%1 = W × %0            [0, 2, -1]
%2 = ReLU(%1)          [0, 2,  0]
%3 = Add(%2, %0)       [1, 2,  0]
```

最大分数在下标 1，贪心采样选出 token 1。把上一步的结果作为下一步的输入 ID，四次选择依次为 `1 2 0 1`。用这个结果核对可执行文件的最后一行。

## 图、模型与执行

| 接口 | 本实验的分工 | Qwen3.5 的对应实现 |
| --- | --- | --- |
| [ComputeGraph](../include/lumen/graph.hpp) | `Network` 用自己的 `Op` 枚举和输入 ID 表达依赖 | [build_block](../src/models/qwen35/graph.cpp) 描述包含两次残差连接的解码层 |
| [Model](../include/lumen/model.hpp) | `Classroom` 检查 GGUF、提供图描述并选择后端 | [Definition](../src/models/qwen35/definition.cpp) 根据元数据确定层类型，校验权重目录，排除尾部 MTP 层 |
| [Backend](../include/lumen/backend.hpp) | `Cpu` 持有所有请求共享的网络 | [CPU](../src/models/qwen35/cpu_model.cpp) 按需载入层权重，[CUDA](../src/models/qwen35/cuda_model.cpp) 上传权重并管理工作区 |
| BackendSequence | `Sequence` 独占当前请求的位置、临时值和输出 | 每个序列独立管理位置、分页 KV 和线性注意力状态 |
| [Engine](../include/lumen/engine.hpp) | 用已有的生成循环和采样器产生四个 ID | 同样支持单请求、会话和多请求调度 |

### 读图规则

每张图有一个外部输入 `%0`。节点按插入顺序执行，每个节点产生一个新 ID，只能引用已有 ID。这样天然得到拓扑顺序。最后一个值是图的输出。方括号中的宽度表示每一行的特征数，行数可以在运行时变化。

```cpp
ComputeGraph<Op> graph{vocab};
const auto projected = graph.add(Op::linear, vocab, {0});
const auto activated = graph.add(Op::relu, vocab, {projected});
const auto output = graph.pairwise(Op::add, activated, 0);
```

`run(input, scratch, evaluate)` 会按边找到每个节点的输入，`evaluate(node, arg)` 中的 `arg(0)` 和 `arg(1)` 表示该节点的第一、第二个操作数。一次执行中同一个节点只计算一次。调用方负责保证借用的视图有效。操作数引用只在当前回调内使用。

`pairwise` 要求两个输入宽度一致。加入原地操作后，在建图末尾用 `check_reuse(old_id, write_id)` 检查覆盖之后是否还有节点读取旧值。形状推导、权重绑定和工作区安排仍由模型实现负责。把 `%2` 的结果直接写进 `%0` 会破坏上面的残差支路，可以试试 `graph.check_reuse(0, activated)`，观察它在执行前报错。

### 接入自己的架构

1. 给 GGUF 设置独立的 `general.architecture`。在 [WeightReader](../include/lumen/weight_reader.hpp) 上查验元数据、张量形状和支持的编码。文件里的矩阵维度按输入、输出排列，连续的一行对应一个输出通道。
2. 定义自己的算子类型，列出依赖并建图。先用小矩阵对照手算结果，再将计算替换为真实算子。图中不存放请求位置或历史 KV。
3. 实现 `Model` 的层数、图打印和后端创建接口。通过 `std::move(*model).create_backend(options)` 一次性移交模型资源。后端必须比它创建的序列活得更久。
4. 在自己的入口创建局部注册表。需要同时保留 Qwen3.5 时，从 `builtin_models()` 开始。用 `registry.load(path)` 分派并把创建的后端传给 `Engine`。

```cpp
auto registry = lumen::builtin_models();
registry.add("classroom", [](lumen::WeightReader file) {
    return std::make_unique<Classroom>(std::move(file));
});
auto model = registry.load(path);
model->print_graph(std::cout);
lumen::Engine engine{std::move(*model).create_backend({})};
```

5. 在 GoogleTest 中验证单步 logits、连续多步、重置、两个请求的状态隔离、非法 ID 和不支持的设备。准备正式接入时，把工厂加到[内置注册表](../src/models/registry.cpp)，并把实现文件加入 `lumen_core`。课堂示例只在自己的进程中注册，正式 CLI 会拒绝 `classroom.gguf`。

新架构可以先只支持 token ID 输入。文本输入还需匹配分词器和聊天模板。`inspect`、`trace`、`embed`、`project`、CPU 分段计时与逐层数值导出仍使用 Qwen3.5 专用接口。

## 再看真实解码层

对 `deep.gguf` 运行 `lumen graph`，比较第 0 层和第 3 层。第 0 层的 DeltaNet 接收两路投影，第 3 层的 FullAttention 接收一份打包投影。两个分支的后半段都有 Gate 和 Up 共享归一化结果，以及两条残差边。试着沿输入 ID 找到它们。

Qwen3.5 每层有一张图，层间顺序由模型控制。Embedding 在首层之前执行，最终 RMSNorm 和词表投影在请求 logits 时执行。CPU 和 CUDA 遍历相同的解码层拓扑，分别调用[主机算子](../src/models/qwen35/decoder.cpp)与[设备算子](../src/models/qwen35/cuda_model.cpp)。FlashAttention 开关改变全注意力节点内部的实现，图的边保持一致。
