#include <lumen/cpu_model.hpp>

#include "backends/cpu/profile.hpp"
#include "decoder.hpp"
#include "io/metadata.hpp"
#include "io/weight_reader.hpp"
#include "model.hpp"

#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdexcept>

namespace lumen {

struct CpuModel::Impl {
    int threads;
    WeightReader weights;
    qwen35::ModelConfig config;
    std::vector<qwen35::DecoderLayer> layers;
    cpu::Vector output_norm;
    std::optional<TokenId> eos;

    auto project(cpu::Input hidden) -> cpu::Vector;

    void read_embedding(TokenId id, std::span<float> row) {
        if (id >= config.vocab) {
            throw std::out_of_range("token ID " + std::to_string(id) + " outside vocabulary");
        }
        weights.read("token_embd.weight", std::uint64_t{id} * config.hidden, row);
    }

    Impl(const std::filesystem::path& path, int workers)
        : threads{workers}, weights{path}, config{qwen35::read_config(weights.document())} {
        qwen35::validate_weights(weights.document(), config);
        constexpr auto eos_key = "tokenizer.ggml.eos_token_id";
        if (weights.document().find_metadata(eos_key)) {
            eos = metadata<TokenId>(weights.document(), eos_key);
            if (*eos >= config.vocab) {
                throw std::runtime_error("tokenizer.ggml.eos_token_id outside vocabulary");
            }
        }
        const auto mtp_prefix = "blk." + std::to_string(config.layers.size()) + ".";
        for (const auto& tensor : weights.document().tensors()) {
            if (config.mtp_layers && tensor.name.starts_with(mtp_prefix)) {
                continue;
            }
            WeightReader::check_encoding(tensor);
        }
    }
};

auto CpuModel::max_threads() noexcept -> int {
#ifdef _OPENMP
    return std::min(omp_get_num_procs(), omp_get_thread_limit());
#else
    return 1;
#endif
}

CpuModel::CpuModel(const std::filesystem::path& path, int threads) {
    if (threads < 1 || threads > max_threads()) {
        throw std::invalid_argument("CPU threads: expected 1.." + std::to_string(max_threads()));
    }
    impl_ = std::make_shared<Impl>(path, threads);
}
CpuModel::~CpuModel() = default;
CpuModel::CpuModel(CpuModel&&) noexcept = default;
auto CpuModel::operator=(CpuModel&&) noexcept -> CpuModel& = default;

auto CpuModel::hidden_size() const -> std::size_t { return impl_->config.hidden; }
auto CpuModel::vocab_size() const -> std::size_t { return impl_->config.vocab; }
auto CpuModel::max_context() const -> std::size_t { return impl_->config.max_context; }
auto CpuModel::eos_id() const -> std::optional<TokenId> { return impl_->eos; }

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
    return impl_->project(hidden);
}

auto CpuModel::Impl::project(cpu::Input hidden) -> cpu::Vector {
    const std::size_t width = config.hidden, vocab = config.vocab;
    if (hidden.size() != width) {
        throw std::invalid_argument("projection expects " + std::to_string(width) +
                                    " values, got " + std::to_string(hidden.size()));
    }
    // Tied models use the same rows for lookup and output. Each logit is the
    // dot product of one vocabulary row with the final normalized hidden state.
    const auto& doc = weights.document();
    const auto* name = doc.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    cpu::Vector logits(vocab);

    // Keep the reference path usable without materializing a second FP32 weight table.
    constexpr std::size_t rows_per_block = 128;
    cpu::Vector block(std::min(rows_per_block, vocab) * width);
    for (std::size_t first = 0; first < vocab; first += rows_per_block) {
        const auto count = std::min(rows_per_block, vocab - first);
        auto rows = std::span{block}.first(count * width);
        weights.read(name, first * width, rows);
        cpu::matvec_into(rows, hidden, std::span{logits}.subspan(first, count), threads);
    }
    return logits;
}

auto CpuModel::start_sequence(std::optional<std::size_t> layer_limit) -> CpuSequence {
    // Materialize each block once. The tokenizer, embed and project commands
    // never pay for these weights, and a reset only clears request state.
    const auto depth = impl_->config.layers.size();
    const auto count = std::min(layer_limit.value_or(depth), depth);
    if (!count) {
        throw std::invalid_argument("layer limit must be positive");
    }
    impl_->layers.reserve(count);
    while (impl_->layers.size() < count) {
        const auto index = impl_->layers.size();
        impl_->layers.emplace_back(impl_->weights, index, impl_->config.layers[index]);
    }
    if (count == depth && impl_->output_norm.empty()) {
        impl_->output_norm = impl_->weights.load("output_norm.weight");
    }
    return CpuSequence{impl_, count};
}

struct CpuSequence::Impl {
    std::shared_ptr<CpuModel::Impl> model;
    std::vector<qwen35::LayerState> states;
    std::size_t position = 0;

    Impl(std::shared_ptr<CpuModel::Impl> owner, std::size_t count)
        : model{std::move(owner)}, states(count) {}
};

CpuSequence::CpuSequence(std::shared_ptr<CpuModel::Impl> model, std::size_t count)
    : impl_{std::make_unique<Impl>(std::move(model), count)} {}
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

void CpuSequence::step(TokenId id, CpuProfile* profile) {
    auto& model = *impl_->model;
    if (position() >= model.config.max_context) {
        throw std::length_error("sequence context exhausted");
    }
    cpu::StageTimer timer{profile};
    cpu::Vector embedding(model.config.hidden);
    model.read_embedding(id, embedding);
    timer.lap(&CpuProfile::embedding);
    cpu::Input input = embedding;
    try {
        for (std::size_t i = 0; i < layer_count(); ++i) {
            auto& state = impl_->states[i];
            model.layers[i].forward(model.config, input, state, model.threads, profile);
            input = state.hidden;
        }
    } catch (...) {
        // Never expose a mix of caches from different positions after a partial step.
        reset();
        throw;
    }
    ++impl_->position;
}

auto CpuSequence::logits() const -> std::vector<float> {
    auto& model = *impl_->model;
    if (!position() || layer_count() != model.config.layers.size()) {
        throw std::logic_error("logits require a completed token through all decoder layers");
    }
    auto normalized = impl_->states.back().hidden;
    cpu::rms_norm(normalized, model.output_norm, model.config.rms_epsilon);
    return model.project(normalized);
}

} // namespace lumen
