#include <lumen/cpu_model.hpp>

#include "decoder.hpp"
#include "io/weight_reader.hpp"
#include "model.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace lumen {

struct CpuModel::Impl {
    WeightReader weights;
    qwen35::ModelConfig config;
    std::vector<qwen35::DecoderLayer> layers;

    void read_embedding(TokenId id, std::span<float> row) {
        if (id >= config.vocab) {
            throw std::out_of_range("token ID " + std::to_string(id) + " outside vocabulary");
        }
        weights.read("token_embd.weight", std::uint64_t{id} * config.hidden, row);
    }

    explicit Impl(const std::filesystem::path& path)
        : weights{path}, config{qwen35::read_config(weights.document())} {
        qwen35::validate_weights(weights.document(), config);
        for (const auto& tensor : weights.document().tensors()) {
            if (tensor.type != ggufpp::tensor_type::bf16 &&
                tensor.type != ggufpp::tensor_type::f32) {
                throw std::runtime_error(tensor.name + ": expected bf16 or f32, got " +
                                         std::string{ggufpp::layout_of(tensor.type)->name});
            }
        }
    }
};

CpuModel::CpuModel(const std::filesystem::path& path) : impl_{std::make_shared<Impl>(path)} {}
CpuModel::~CpuModel() = default;
CpuModel::CpuModel(CpuModel&&) noexcept = default;
auto CpuModel::operator=(CpuModel&&) noexcept -> CpuModel& = default;

auto CpuModel::hidden_size() const -> std::size_t { return impl_->config.hidden; }
auto CpuModel::vocab_size() const -> std::size_t { return impl_->config.vocab; }

auto CpuModel::embed(std::span<const TokenId> ids) -> std::vector<float> {
    if (ids.size() > impl_->config.max_context ||
        ids.size() > std::vector<float>{}.max_size() / hidden_size()) {
        throw std::length_error("embedding input exceeds context or buffer limit");
    }
    // GGUF dimensions [hidden, vocab] make each token's hidden vector contiguous.
    // Fetch only the requested rows, preserving order and repeated IDs.
    std::vector<float> output(ids.size() * hidden_size());
    auto rows = std::span{output};
    for (const auto id : ids) {
        impl_->read_embedding(id, rows.first(hidden_size()));
        rows = rows.subspan(hidden_size());
    }
    return output;
}

auto CpuModel::project(std::span<const float> hidden) -> std::vector<float> {
    if (hidden.size() != hidden_size()) {
        throw std::invalid_argument("projection expects " + std::to_string(hidden_size()) +
                                    " values, got " + std::to_string(hidden.size()));
    }
    // Tied models use the same rows for lookup and output. Each logit is the
    // dot product of one vocabulary row with the final normalized hidden state.
    const auto& doc = impl_->weights.document();
    const auto* name = doc.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    std::vector<float> logits(vocab_size());

    // Keep the reference path usable without materializing a second FP32 weight table.
    constexpr std::size_t rows_per_block = 128;
    std::vector<float> block(std::min(rows_per_block, vocab_size()) * hidden_size());
    for (std::size_t first = 0; first < vocab_size(); first += rows_per_block) {
        const auto count = std::min(rows_per_block, vocab_size() - first);
        auto rows = std::span{block}.first(count * hidden_size());
        impl_->weights.read(name, first * hidden_size(), rows);
        for (auto& logit : std::span{logits}.subspan(first, count)) {
            logit = std::inner_product(hidden.begin(), hidden.end(), rows.begin(), 0.0F);
            rows = rows.subspan(hidden_size());
        }
    }
    return logits;
}

auto CpuModel::start_sequence() -> CpuSequence {
    // Materialize each block once. The tokenizer, embed and project commands
    // never pay for these weights, and a reset only clears request state.
    const auto count = std::min<std::size_t>(4, impl_->config.layers.size());
    impl_->layers.reserve(count);
    while (impl_->layers.size() < count) {
        const auto index = impl_->layers.size();
        impl_->layers.emplace_back(impl_->weights, index, impl_->config.layers[index]);
    }
    return CpuSequence{impl_};
}

struct CpuSequence::Impl {
    std::shared_ptr<CpuModel::Impl> model;
    std::vector<qwen35::LayerState> states;
    std::size_t position = 0;

    explicit Impl(std::shared_ptr<CpuModel::Impl> owner)
        : model{std::move(owner)}, states(model->layers.size()) {}
};

CpuSequence::CpuSequence(std::shared_ptr<CpuModel::Impl> model)
    : impl_{std::make_unique<Impl>(std::move(model))} {}
CpuSequence::~CpuSequence() = default;
CpuSequence::CpuSequence(CpuSequence&&) noexcept = default;
auto CpuSequence::operator=(CpuSequence&&) noexcept -> CpuSequence& = default;

auto CpuSequence::position() const -> std::size_t { return impl_->position; }
auto CpuSequence::layer_count() const -> std::size_t { return impl_->states.size(); }

auto CpuSequence::layer(std::size_t index) const -> LayerTrace {
    const auto& s = impl_->states.at(index);
    return {s.hidden, s.delta.history, s.delta.memory, s.kv.keys, s.kv.values};
}

void CpuSequence::reset() noexcept {
    for (auto& state : impl_->states) {
        state = {};
    }
    impl_->position = 0;
}

void CpuSequence::step(TokenId id) {
    auto& model = *impl_->model;
    if (position() >= model.config.max_context) {
        throw std::length_error("sequence context exhausted");
    }
    cpu::Vector embedding(model.config.hidden);
    model.read_embedding(id, embedding);
    cpu::Input input = embedding;
    try {
        for (std::size_t i = 0; i < layer_count(); ++i) {
            auto& state = impl_->states[i];
            model.layers[i].forward(model.config, input, state);
            input = state.hidden;
        }
    } catch (...) {
        // Never expose a mix of caches from different positions after a partial step.
        reset();
        throw;
    }
    ++impl_->position;
}

} // namespace lumen
