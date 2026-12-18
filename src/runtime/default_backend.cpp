#include <lumen/engine.hpp>
#include <lumen/model.hpp>

namespace lumen {

// Only the full library links the GGUF loader and the default CPU backend.
Engine::Engine(const std::filesystem::path& path, SchedulerOptions scheduler)
    : Engine{load_backend(path), scheduler} {}

} // namespace lumen
