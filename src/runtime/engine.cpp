#include <lumen/engine.hpp>

#include <limits>
#include <stdexcept>
#include <utility>

namespace lumen {

Engine::Engine(std::unique_ptr<Backend> backend) : backend_{std::move(backend)} {
    if (!backend_) {
        throw std::invalid_argument("engine requires a backend");
    }
    info_ = backend_->info();
    if (info_.name.empty() || !info_.max_context || !info_.vocab_size ||
        info_.vocab_size - 1 > std::numeric_limits<TokenId>::max() ||
        (info_.eos_id && *info_.eos_id >= info_.vocab_size)) {
        throw std::invalid_argument("invalid backend metadata");
    }
}

auto Engine::start_session() const -> Session { return Session{backend_, info_}; }

auto Engine::generate(std::span<const TokenId> prompt,
                      const GenerationOptions& options) -> GenerationResult {
    return start_session().generate(prompt, options);
}

} // namespace lumen
