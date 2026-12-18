#include <lumen/model.hpp>

#include "io/metadata.hpp"
#include "qwen35/definition.hpp"
#include <stdexcept>
#include <utility>

namespace lumen {
void ModelRegistry::add(std::string architecture, Factory factory) {
    if (architecture.empty() || !factory)
        throw std::invalid_argument("model registration requires an architecture and a factory");
    if (!factories_.try_emplace(architecture, std::move(factory)).second)
        throw std::invalid_argument("duplicate model architecture: " + architecture);
}

auto ModelRegistry::load(const std::filesystem::path& path) const -> std::unique_ptr<Model> {
    WeightReader reader{path};
    const auto& arch = metadata<std::string>(reader.document(), "general.architecture");
    const auto it = factories_.find(arch);
    if (it == factories_.end())
        throw std::runtime_error("unsupported GGUF architecture: " + arch);
    auto model = it->second(std::move(reader));
    if (!model)
        throw std::logic_error("model factory returned null: " + it->first);
    return model;
}

auto builtin_models() -> ModelRegistry {
    ModelRegistry registry;
    registry.add("qwen35", [](WeightReader reader) {
        return std::make_unique<qwen35::Definition>(std::move(reader));
    });
    return registry;
}

auto load_backend(const std::filesystem::path& path,
                  const ModelOptions& options) -> std::unique_ptr<Backend> {
    auto model = builtin_models().load(path);
    return std::move(*model).create_backend(options);
}
} // namespace lumen
