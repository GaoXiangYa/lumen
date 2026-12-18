#pragma once

#include "graph.hpp"
#include <lumen/model.hpp>
#include <lumen/weight_reader.hpp>

namespace lumen::qwen35 {
struct Definition final : Model {
    explicit Definition(WeightReader reader);
    auto layer_count() const noexcept -> std::size_t override { return blocks.size(); }
    void visit_graph(const GraphVisitor& visitor) const override;
    void visit_cpu_graph(const GraphVisitor& visitor, const ModelOptions& options) const override;
    void print_graph(std::ostream& out) const override;
    auto create_backend(const ModelOptions& options) && -> std::unique_ptr<Backend> override;

    WeightReader weights;
    ModelConfig config;
    std::optional<TokenId> eos;
    std::vector<BlockGraph> blocks;
};

#ifdef LUMEN_CUDA
auto make_cuda(Definition&& model, const ModelOptions& options) -> std::unique_ptr<Backend>;
#endif
} // namespace lumen::qwen35
