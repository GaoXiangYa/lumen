#include <lumen/cpu_model.hpp>

#include "backends/cpu/output_projection.hpp"
#include "backends/cpu/profile.hpp"
#include "cache.hpp"
#include "decoder.hpp"
#include "definition.hpp"
#include "model.hpp"
#include <lumen/weight_reader.hpp>

#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdexcept>

namespace lumen {

namespace {
struct CpuSlot {
    std::vector<qwen35::LayerState> layers;
    explicit CpuSlot(const qwen35::ModelConfig& config) : layers(config.layers.size()) {}
    void clear() {
        for (auto& layer : layers) {
            // resize() in delta_net will zero the contents while reusing capacity.
            layer.delta.history.clear();
            layer.delta.memory.clear();
            layer.hidden.clear();
        }
    }
};
using CpuCache = qwen35::CachePool<Tensor<float>, CpuSlot>;
} // namespace

struct CpuModel::Impl {
    int threads;
    AttentionMode attention;
    MemoryOptions memory;
    std::size_t score_capacity;
    WeightReader weights;
    qwen35::ModelConfig config;
    std::vector<qwen35::BlockGraph> blocks;
    CpuCache cache;
    std::vector<qwen35::DecoderLayer> layers;
    cpu::Vector output_norm;
    std::optional<cpu::OutputProjection> output;
    std::optional<TokenId> eos;

    auto project(cpu::Input hidden) -> cpu::Vector;

    void read_embedding(TokenId id, std::span<float> row) {
        if (id >= config.vocab) {
            throw std::out_of_range("token ID " + std::to_string(id) + " outside vocabulary");
        }
        weights.read("token_embd.weight", std::uint64_t{id} * config.hidden, row);
    }

    Impl(qwen35::Definition&& def, const ModelOptions& options)
        : threads{options.threads}, attention{options.attention}, memory{options.memory},
          score_capacity{options.score_capacity}, weights{std::move(def.weights)},
          config{std::move(def.config)}, blocks{std::move(def.blocks)},
          cache{config, options.cache}, eos{def.eos} {}
};

auto CpuModel::max_threads() noexcept -> int {
#ifdef _OPENMP
    return std::min(omp_get_num_procs(), omp_get_thread_limit());
#else
    return 1;
#endif
}

CpuModel::CpuModel(const std::filesystem::path& path, int threads, CacheOptions cache,
                   AttentionMode attention, MemoryOptions memory, std::size_t score_capacity)
    : CpuModel{qwen35::Definition{WeightReader{path}},
               ModelOptions{.threads = threads,
                            .cache = cache,
                            .attention = attention,
                            .memory = memory,
                            .score_capacity = score_capacity}} {}

CpuModel::CpuModel(qwen35::Definition&& definition, const ModelOptions& options) {
    options.memory.validate();
    if (!options.score_capacity)
        throw std::invalid_argument("score capacity must be positive");
    if (options.threads < 1 || options.threads > max_threads())
        throw std::invalid_argument("CPU threads: expected 1.." + std::to_string(max_threads()));
    impl_ = std::make_shared<Impl>(std::move(definition), options);
}
CpuModel::~CpuModel() = default;
CpuModel::CpuModel(CpuModel&&) noexcept = default;
auto CpuModel::operator=(CpuModel&&) noexcept -> CpuModel& = default;

auto CpuModel::info() const -> BackendInfo {
    return {"cpu", vocab_size(), max_context(), eos_id()};
}

auto CpuModel::create_sequence() -> std::unique_ptr<BackendSequence> {
    return std::make_unique<CpuSequence>(start_sequence());
}

auto CpuModel::cache_stats() const -> CacheStats { return impl_->cache.stats(); }
void CpuModel::clear_cache() { impl_->cache.clear(); }

auto CpuModel::layer_count() const -> std::size_t { return impl_->config.layers.size(); }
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
    const std::size_t width = config.hidden;
    if (hidden.size() != width) {
        throw std::invalid_argument("projection expects " + std::to_string(width) +
                                    " values, got " + std::to_string(hidden.size()));
    }
    if (!output) {
        const auto& doc = weights.document();
        const auto* tensor = doc.find_tensor("output.weight");
        output.emplace(weights, tensor ? *tensor : *doc.find_tensor("token_embd.weight"), threads);
    }
    return output->project(hidden);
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
        const auto kind = impl_->config.layers[index];
        impl_->layers.emplace_back(impl_->weights, index, kind, std::move(impl_->blocks[index]),
                                   impl_->config, impl_->attention, impl_->memory,
                                   impl_->score_capacity);
    }
    if (count == depth && impl_->output_norm.empty()) {
        impl_->output_norm = impl_->weights.load("output_norm.weight");
    }
    return CpuSequence{impl_, count};
}

struct CpuSequence::Impl {
    std::shared_ptr<CpuModel::Impl> model;
    std::shared_ptr<CpuSlot> slot;
    CpuCache::Pages pages;
    qwen35::DecoderWorkspace work;
    // Only diagnostics need a contiguous copy of paged KV.
    mutable std::vector<qwen35::KvState> traces;
    std::size_t position = 0;

    Impl(std::shared_ptr<CpuModel::Impl> owner, std::size_t count)
        : model{std::move(owner)}, traces(count) {
        std::size_t size = 0;
        for (std::size_t i = 0; i < count; ++i)
            size = std::max(size, model->layers[i].arena_size());
        work.reserve(size, model->memory.alignment);
    }

    auto view(std::size_t layer) const -> qwen35::CpuKvPages {
        const auto& layout = model->cache.layout;
        return {pages, layout.tokens, layout.index[layer], position};
    }

    void ensure_slot() {
        if (!slot) {
            slot = model->cache.slot(model->config);
            slot->clear();
        }
    }
};

CpuSequence::CpuSequence(std::shared_ptr<CpuModel::Impl> model, std::size_t count)
    : impl_{std::make_unique<Impl>(std::move(model), count)} {}
CpuSequence::~CpuSequence() = default;
CpuSequence::CpuSequence(CpuSequence&&) noexcept = default;
auto CpuSequence::operator=(CpuSequence&&) noexcept -> CpuSequence& = default;

auto CpuSequence::workspace_bytes() const noexcept -> std::size_t {
    return impl_->work.arena.size() * sizeof(float);
}

auto CpuSequence::position() const -> std::size_t { return impl_->position; }
auto CpuSequence::layer_count() const -> std::size_t { return impl_->traces.size(); }

auto CpuSequence::checkpoint_interval() const noexcept -> std::size_t {
    const auto& cache = impl_->model->cache;
    if (!cache.options.max_prefixes || layer_count() != impl_->model->config.layers.size())
        return 0;
    return cache.layout.tokens;
}

auto CpuSequence::restore_prefix(std::span<const TokenId> prompt) -> std::size_t {
    impl_->ensure_slot();
    impl_->position = impl_->model->cache.restore(
        prompt, impl_->pages, [&](const CpuSlot& snapshot) { *impl_->slot = snapshot; });
    return position();
}

void CpuSequence::save_prefix(std::span<const TokenId> ids) {
    impl_->model->cache.checkpoint(impl_->model->config, ids, impl_->pages,
                                   [&](CpuSlot& snapshot) { snapshot = *impl_->slot; });
}

auto CpuSequence::layer(std::size_t index) const -> LayerTrace {
    auto& trace = impl_->traces.at(index);
    if (!position())
        return {};
    const auto& s = impl_->slot->layers[index];
    if (impl_->model->config.layers[index] == qwen35::LayerKind::full_attention) {
        const auto view = impl_->view(index);
        const auto width = impl_->model->cache.layout.width;
        if (trace.keys.size() != position() * width) {
            trace.keys.resize(position() * width);
            trace.values.resize(position() * width);
            for (std::size_t t = 0; t < position(); ++t) {
                std::ranges::copy(view.row(t, 0), trace.keys.data() + t * width);
                std::ranges::copy(view.row(t, 1), trace.values.data() + t * width);
            }
        }
    }
    return {s.hidden, s.delta.history, s.delta.memory, trace.keys, trace.values};
}

void CpuSequence::reset() noexcept {
    impl_->pages.clear();
    impl_->slot.reset();
    for (auto& trace : impl_->traces)
        trace = {};
    impl_->position = 0;
}

void CpuSequence::step(TokenId id, CpuProfile* profile) { step_impl(id, profile, nullptr, {}); }

void CpuSequence::trace_step(TokenId id, const TraceObserver& observer,
                             std::optional<std::size_t> layer) {
    if (!observer)
        throw std::invalid_argument("trace requires an observer");
    if (layer && *layer >= layer_count())
        throw std::out_of_range("trace layer outside sequence");
    step_impl(id, nullptr, &observer, layer);
}

void CpuSequence::step_impl(TokenId id, CpuProfile* profile, const TraceObserver* observer,
                            std::optional<std::size_t> layer) {
    auto& model = *impl_->model;
    if (position() >= model.config.max_context) {
        throw std::length_error("sequence context exhausted");
    }
    cpu::StageTimer timer{profile};
    cpu::Vector embedding(model.config.hidden);
    model.read_embedding(id, embedding);
    timer.lap(&CpuProfile::embedding);
    impl_->ensure_slot();
    model.cache.reserve(impl_->pages, position() + 1);
    cpu::Input input = embedding;
    try {
        for (std::size_t i = 0; i < layer_count(); ++i) {
            auto& state = impl_->slot->layers[i];
            const auto pages = impl_->view(i);
            model.layers[i].forward(
                model.config, input, state, impl_->work, model.threads, profile, &pages,
                {position(), i, id, !layer || *layer == i ? observer : nullptr});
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
    auto normalized = impl_->slot->layers.back().hidden;
    cpu::rms_norm(normalized, model.output_norm, model.config.rms_epsilon);
    return model.project(normalized);
}

} // namespace lumen
