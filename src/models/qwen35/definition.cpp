#include "definition.hpp"

#include <lumen/cpu_model.hpp>
#include <ostream>
#include <stdexcept>

namespace lumen::qwen35 {
Definition::Definition(WeightReader reader)
    : weights{std::move(reader)}, config{read_config(weights.document())},
      eos{validate_model(weights.document(), config)} {
    blocks.reserve(config.layers.size());
    for (auto kind : config.layers)
        blocks.push_back(build_block(config, kind));
}

void Definition::visit_graph(const GraphVisitor& visitor) const { visit_cpu_graph(visitor, {}); }

void Definition::visit_cpu_graph(const GraphVisitor& visitor, const ModelOptions& options) const {
    for (std::size_t layer = 0; layer < blocks.size(); ++layer) {
        const auto& graph = blocks[layer];
        const auto plan =
            cpu_plan(graph, config, options.attention, options.memory, options.score_capacity);
        visitor({layer, 0, "input", graph.width(0), {}, &plan});
        std::size_t id = 0;
        for (const auto& node : graph.nodes())
            visitor({layer, ++id, op_name(node.op), node.width, node.inputs, &plan});
    }
}

void Definition::print_graph(std::ostream& out) const {
    out << "qwen35 | " << blocks.size() << " decoder blocks\n"
        << "Embedding [" << config.hidden << "]\n";
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto& graph = blocks[i];
        out << "block " << i << "\n  %0 = input [" << graph.width(0) << "]\n";
        std::size_t id = 0;
        for (const auto& node : graph.nodes()) {
            out << "  %" << ++id << " = " << op_name(node.op);
            for (auto input : node.inputs)
                out << " %" << input;
            out << " [" << node.width << "]\n";
        }
    }
    out << "RMSNorm(output) -> Linear(vocabulary) [" << config.vocab << "] (on demand)\n";
}

auto Definition::create_backend(const ModelOptions& options) && -> std::unique_ptr<Backend> {
    if (options.device == Device::cpu)
        return std::make_unique<CpuModel>(CpuModel{std::move(*this), options});
    if (options.threads != 1)
        throw std::invalid_argument("CPU threads require the CPU backend");
#ifdef LUMEN_CUDA
    return make_cuda(std::move(*this), options);
#else
    throw std::invalid_argument("CUDA is disabled");
#endif
}
} // namespace lumen::qwen35
