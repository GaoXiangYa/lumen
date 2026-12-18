#pragma once

#include "backend.hpp"
#include "device.hpp"
#include "memory_plan.hpp"
#include "trace.hpp"
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <map>
#include <stdexcept>

namespace lumen {
class WeightReader;

struct ModelOptions {
    Device device = Device::cpu;
    int threads = 1;
    std::size_t prefill_chunk = 32;
    CacheOptions cache{};
    AttentionMode attention = AttentionMode::standard;
    MemoryOptions memory{};
    std::size_t score_capacity = 128; // initial standard-attention workspace, grows on demand
};

// A parsed, device-independent architecture. Inspect its graph before moving
// its file and execution plan into a backend. No request state belongs here.
class Model {
  public:
    virtual ~Model() = default;
    [[nodiscard]] virtual auto layer_count() const noexcept -> std::size_t = 0;
    virtual void print_graph(std::ostream& out) const = 0;
    // Optional structured view. Models without decoder blocks can keep text-only output.
    virtual void visit_graph(const GraphVisitor&) const {
        throw std::logic_error("this model does not expose a structured decoder graph");
    }
    virtual void visit_cpu_graph(const GraphVisitor& visitor, const ModelOptions&) const {
        visit_graph(visitor);
    }
    [[nodiscard]] virtual auto
    create_backend(const ModelOptions& options) && -> std::unique_ptr<Backend> = 0;
};

// Registries are local values. A lesson can register a new GGUF architecture
// without changing global state or enabling it in the production CLI.
class ModelRegistry {
  public:
    using Factory = std::function<std::unique_ptr<Model>(WeightReader)>;
    void add(std::string architecture, Factory factory);
    [[nodiscard]] auto load(const std::filesystem::path& path) const -> std::unique_ptr<Model>;

  private:
    std::map<std::string, Factory> factories_;
};

[[nodiscard]] auto builtin_models() -> ModelRegistry;
[[nodiscard]] auto load_backend(const std::filesystem::path& path,
                                const ModelOptions& options = {}) -> std::unique_ptr<Backend>;
} // namespace lumen
