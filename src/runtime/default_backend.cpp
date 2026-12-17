#include <lumen/cpu_model.hpp>
#include <lumen/engine.hpp>

namespace lumen {

// Only the full library links the GGUF loader and the default CPU backend.
Engine::Engine(const std::filesystem::path& path) : Engine{std::make_unique<CpuModel>(path)} {}

} // namespace lumen
