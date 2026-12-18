// A three-token classroom model, registered only in this executable.
// GGUF rows encode a tiny transition matrix. No Qwen code or GPU is needed.
#include <lumen/engine.hpp>
#include <lumen/graph.hpp>
#include <lumen/model.hpp>
#include <lumen/weight_reader.hpp>

#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace lumen;
constexpr std::size_t vocab = 3, context = 16;
using Row = std::array<float, vocab>;
enum class Op { linear, relu, add };
using Graph = ComputeGraph<Op>;

struct Network {
    Graph graph{vocab};
    std::vector<float> weights;

    explicit Network(WeightReader& file) {
        const auto* tensor = file.document().find_tensor("transition.weight");
        if (!tensor || tensor->dimensions != std::vector<std::uint64_t>{vocab, vocab})
            throw std::runtime_error("expected a 3x3 transition.weight");
        weights = file.load(tensor->name);
        const auto projected = graph.add(Op::linear, vocab, {0});
        const auto activated = graph.add(Op::relu, vocab, {projected});
        (void)graph.add(Op::add, vocab, {activated, 0});
    }
};

// Only the position, intermediate values and logits are private to a request.
class Sequence final : public BackendSequence {
  public:
    explicit Sequence(const Network& net) : net_{net} {}
    void step(TokenId id) override {
        if (id >= vocab || position_ >= context)
            throw std::out_of_range("invalid classroom token or position");
        Row input{};
        input[id] = 1;
        output_ = net_.graph.run(input, scratch_, [&](const Graph::Node& node, auto arg) {
            const auto& x = arg(0);
            Row y{};
            for (std::size_t i = 0; i < node.width; ++i) {
                switch (node.op) {
                case Op::linear:
                    y[i] = std::inner_product(x.begin(), x.end(), net_.weights.data() + i * vocab,
                                              0.F);
                    break;
                case Op::relu:
                    y[i] = std::max(0.F, x[i]);
                    break;
                case Op::add:
                    y[i] = x[i] + arg(1)[i];
                    break;
                }
            }
            return y;
        });
        ++position_;
    }
    auto logits() const -> std::vector<float> override {
        if (!position_)
            throw std::logic_error("step before reading logits");
        return {output_.begin(), output_.end()};
    }
    auto position() const -> std::size_t override { return position_; }
    void reset() override { position_ = 0; }

  private:
    const Network& net_;
    std::vector<Row> scratch_;
    Row output_{};
    std::size_t position_ = 0;
};

struct Cpu final : Backend {
    explicit Cpu(Network net) : network{std::move(net)} {}
    auto info() const -> BackendInfo override { return {"cpu", vocab, context, std::nullopt}; }
    auto create_sequence() -> std::unique_ptr<BackendSequence> override {
        return std::make_unique<Sequence>(network);
    }
    Network network;
};

struct Classroom final : Model {
    explicit Classroom(WeightReader reader) : network{reader} {}
    auto layer_count() const noexcept -> std::size_t override { return 1; }
    void print_graph(std::ostream& out) const override {
        for (const auto& node : network.graph.nodes()) {
            out << (node.op == Op::linear ? "Linear" : node.op == Op::relu ? "ReLU" : "Add");
            for (auto id : node.inputs)
                out << " %" << id;
            out << '\n';
        }
    }
    auto create_backend(const ModelOptions& options) && -> std::unique_ptr<Backend> override {
        if (options.device != Device::cpu)
            throw std::invalid_argument("classroom model supports CPU only");
        return std::make_unique<Cpu>(std::move(network));
    }
    Network network;
};
} // namespace

auto main(int argc, char** argv) -> int {
    try {
        if (argc != 2)
            throw std::invalid_argument("usage: lumen-graph-example classroom.gguf");
        lumen::ModelRegistry registry;
        registry.add("classroom", [](lumen::WeightReader file) {
            return std::make_unique<Classroom>(std::move(file));
        });
        auto model = registry.load(argv[1]);
        model->print_graph(std::cout);
        lumen::Engine engine{std::move(*model).create_backend({})};
        lumen::GenerationOptions options;
        options.max_new_tokens = 4;
        const auto result = engine.generate(std::array<lumen::TokenId, 1>{0}, options);
        std::cout << "tokens";
        for (auto id : result.tokens)
            std::cout << ' ' << id;
        std::cout << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
