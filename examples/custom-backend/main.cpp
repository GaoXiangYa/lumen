// A four-token transition table stands in for a model owned by another system.
#include <lumen/engine.hpp>

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using namespace lumen;
constexpr std::array<TokenId, 4> next_id{1, 2, 3, 3};
constexpr std::size_t context = 16;

class TableSequence final : public BackendSequence {
  public:
    void step(TokenId id) override {
        if (position_ == context) {
            throw std::length_error("context exhausted");
        }
        next_ = next_id.at(id);
        ++position_;
    }

    auto logits() const -> std::vector<float> override {
        if (!position_) {
            throw std::logic_error("missing input");
        }
        std::vector<float> scores(next_id.size(), 0.F);
        scores[next_] = 1.F;
        return scores;
    }

    auto position() const -> std::size_t override { return position_; }
    void reset() override { position_ = 0; }

  private:
    TokenId next_{};
    std::size_t position_{};
};

class TableBackend final : public Backend {
  public:
    auto info() const -> BackendInfo override { return {"table", next_id.size(), context, 3}; }

    auto create_sequence() -> std::unique_ptr<BackendSequence> override {
        return std::make_unique<TableSequence>();
    }
};
} // namespace

int main() {
    lumen::Engine engine{std::make_unique<TableBackend>()};
    lumen::GenerationOptions options;
    options.on_token = [](lumen::TokenId id) { std::cout << id << '\n' << std::flush; };
    const auto result = engine.generate(std::array<lumen::TokenId, 1>{0}, options);
    return result.stop_reason == lumen::StopReason::eos ? 0 : 1;
}
