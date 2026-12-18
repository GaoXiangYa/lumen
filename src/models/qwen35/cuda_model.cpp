#include "backends/cuda/attention.hpp"
#include "cache.hpp"
#include "decoder.hpp"
#include "definition.hpp"
#include <lumen/cuda_backend.hpp>

#include <algorithm>
#include <stdexcept>

namespace lumen {
namespace {
using cuda::Array;
using cuda::Stream;
using Weights = qwen35::LayerWeights<Array, Array>;
using Config = qwen35::ModelConfig;

auto to_device(cpu::Input data, Shape shape, const Stream& stream) -> Array {
    Array result{shape};
    cuda::upload(result.view(), data, stream);
    return result;
}

// The CPU and CUDA paths share GGUF validation, conversion and row ordering.
// Release each staging layer as soon as its transfers are complete.
auto transfer_layer(const qwen35::HostWeights& src, const Config& c,
                    const Stream& stream) -> Weights {
    const auto matrix = [&](const Tensor<float>& m) {
        return to_device(m.view().span(), m.shape(), stream);
    };
    const auto vector = [&](cpu::Input x) { return to_device(x, {x.size()}, stream); };
    const auto attention = [&]() -> Weights::Attention {
        if (const auto* w = std::get_if<qwen35::HostWeights::Linear>(&src.attention)) {
            return Weights::Linear{
                matrix(w->qkv_gate),
                matrix(w->beta_alpha),
                to_device(w->kernel, {static_cast<std::size_t>(c.conv_channels()), c.conv_kernel},
                          stream),
                vector(w->dt_bias),
                vector(w->decay_rate),
                vector(w->norm)};
        }
        const auto& w = std::get<qwen35::HostWeights::Full>(src.attention);
        return Weights::Full{matrix(w.qkv), vector(w.q_norm), vector(w.k_norm)};
    };
    return {attention(),      vector(src.attn_norm), vector(src.post_norm), matrix(src.output),
            matrix(src.gate), matrix(src.up),        matrix(src.down)};
}

auto table(WeightReader& reader, const Config& c, const char* name, const Stream& stream) -> Array {
    Array result{{static_cast<std::size_t>(c.vocab), c.hidden}};
    const auto flat = result.view().reshape({result.numel()});
    cpu::Vector staging(std::min<std::size_t>(flat.numel(), 1U << 20));
    for (std::size_t i = 0; i < flat.numel(); i += staging.size()) {
        const auto count = std::min(staging.size(), flat.numel() - i);
        auto block = std::span{staging}.first(count);
        reader.read(name, i, block);
        cuda::upload(flat.strided_slice(0, i, count), block, stream);
    }
    return result;
}

struct DeviceSlot {
    struct Linear {
        std::optional<Array> history, memory;
    };
    std::vector<Linear> layers;
    Array hidden; // One vector per layer for restoring exact-boundary logits and traces.

    explicit DeviceSlot(const Config& c)
        : layers(c.layers.size()), hidden{{c.layers.size(), c.hidden}} {
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (c.layers[i] != qwen35::LayerKind::delta_net)
                continue;
            layers[i].memory.emplace(Shape{c.value_heads, c.state_dim, c.state_dim});
            if (c.conv_kernel > 1)
                layers[i].history.emplace(
                    Shape{c.conv_kernel - 1, static_cast<std::size_t>(c.conv_channels())});
        }
    }
};
using DeviceCache = qwen35::CachePool<Array, DeviceSlot>;

// Only the small address table grows geometrically. Existing KV pages never move.
class PageTable {
    struct Release {
        void operator()(float** ptr) const noexcept { cudaFree(ptr); }
    };
    std::unique_ptr<float*, Release> device_;
    std::size_t capacity_{}, size_{};

  public:
    auto data() const noexcept -> const float* const* { return device_.get(); }
    void clear() noexcept { size_ = 0; }
    void update(const DeviceCache::Pages& pages, const Stream& stream) {
        if (pages.size() == size_)
            return;
        if (pages.size() > capacity_) {
            const auto capacity = std::max(2 * capacity_, pages.size());
            void* ptr = nullptr;
            cuda::check(cudaMalloc(&ptr, capacity * sizeof(float*)), "allocate KV page table");
            device_.reset(static_cast<float**>(ptr));
            capacity_ = capacity;
            size_ = 0;
        }
        std::vector<float*> addresses;
        for (auto i = size_; i < pages.size(); ++i)
            addresses.push_back(cuda::dense(pages[i]->view()));
        cuda::check(cudaMemcpyAsync(device_.get() + size_, addresses.data(),
                                    addresses.size() * sizeof(float*), cudaMemcpyHostToDevice,
                                    stream.get()),
                    "upload KV page table");
        stream.synchronize();
        size_ = pages.size();
    }
};

struct CudaModel final : Backend {
    Config config;
    DeviceCache cache;
    std::size_t chunk;
    AttentionMode attention;
    std::optional<TokenId> eos;
    Array embedding, output_norm;
    std::optional<Array> output;
    std::vector<Weights> layers;
    std::vector<qwen35::BlockGraph> blocks;

    CudaModel(qwen35::Definition&& def, const Stream& stream, const ModelOptions& options)
        : config{std::move(def.config)}, cache{config, options.cache},
          chunk{std::min<std::size_t>(config.max_context, options.prefill_chunk)},
          attention{options.attention}, eos{def.eos},
          embedding{table(def.weights, config, "token_embd.weight", stream)},
          output_norm{to_device(def.weights.load("output_norm.weight"), {config.hidden}, stream)},
          blocks{std::move(def.blocks)} {
        auto& reader = def.weights;
        if (reader.document().find_tensor("output.weight"))
            output.emplace(table(reader, config, "output.weight", stream));
        layers.reserve(config.layers.size());
        for (std::size_t i = 0; i < config.layers.size(); ++i)
            layers.push_back(
                transfer_layer(qwen35::load_layer(reader, i, config.layers[i]), config, stream));
    }
    auto info() const -> BackendInfo override {
        return {"cuda", static_cast<std::size_t>(config.vocab), config.max_context, eos};
    }
    auto cache_stats() const -> CacheStats override { return cache.stats(); }
    void clear_cache() override { cache.clear(); }
    auto create_sequence() -> std::unique_ptr<BackendSequence> override;
    auto decode_capacity() const noexcept -> std::size_t override { return chunk; }
    void decode_batch(std::span<const DecodeInput> rows) override;
};

// Work buffers are shared by successive layers within a single sequence.
class Sequence final : public BackendSequence {
  public:
    explicit Sequence(CudaModel& model)
        : model_{model}, c_{model.config}, chunk_{model.chunk}, norm_{{chunk_, c_.hidden}},
          embeddings_{{chunk_, c_.hidden}}, residual_{{chunk_, c_.hidden}},
          gate_{{chunk_, c_.intermediate}}, up_{{chunk_, c_.intermediate}},
          packed_{
              {chunk_ * std::max<std::size_t>(c_.conv_channels() + c_.value_width(),
                                              2 * (c_.query_heads + c_.kv_heads) * c_.head_dim)}},
          attention_{
              {chunk_ * std::max<std::size_t>(c_.value_width(), c_.query_heads * c_.head_dim)}},
          beta_alpha_{{chunk_, 2 * c_.value_heads}}, logits_{{static_cast<std::size_t>(c_.vocab)}} {
        for (std::size_t i = 0; i < c_.layers.size(); ++i)
            hidden_.emplace_back(Shape{chunk_, c_.hidden});
    }

    auto position() const -> std::size_t override { return position_; }
    void reset() override {
        position_ = 0;
        table_.clear();
        pages_.clear();
        slot_.reset();
    }
    void step(TokenId id) override { prefill(std::span{&id, 1}); }

    void prefill(std::span<const TokenId> prompt) override {
        if (prompt.size() > c_.max_context - position_)
            throw std::length_error("CUDA context exhausted");
        for (auto id : prompt)
            if (id >= c_.vocab)
                throw std::out_of_range("CUDA token outside vocabulary");
        while (!prompt.empty()) {
            const auto n = std::min(prompt.size(), chunk_);
            reserve_kv(position_ + n);
            auto x = model_.embedding.view().slice(prompt.front()).reshape({1, c_.hidden});
            if (n > 1) {
                auto rows = embeddings_.view().strided_slice(0, 0, n);
                for (std::size_t t = 0; t < n; ++t)
                    cuda::copy(rows.slice(t), model_.embedding.view().slice(prompt[t]), stream_);
                x = rows;
            }
            for (std::size_t i = 0; i < hidden_.size(); ++i)
                x = forward(i, x);
            stream_.synchronize();
            position_ += n;
            last_row_ = n - 1;
            prompt = prompt.subspan(n);
        }
    }

    auto logits() const -> cpu::Vector override {
        if (!position_)
            throw std::logic_error("CUDA logits require a completed step");
        cuda::rms_norm(hidden_.back().view().slice(last_row_), model_.output_norm.view(),
                       norm_.view().slice(0), c_.rms_epsilon, stream_);
        const auto& head = model_.output ? *model_.output : model_.embedding;
        cuda::matvec(head.view(), norm_.view().slice(0), logits_.view(), stream_);
        return cuda::download(logits_.view(), stream_);
    }
    auto trace() const -> std::vector<cpu::Vector> {
        if (!position_)
            throw std::logic_error("CUDA trace requires a completed step");
        std::vector<cpu::Vector> result;
        for (const auto& s : hidden_)
            result.push_back(cuda::download(s.view().slice(last_row_), stream_));
        return result;
    }

  private:
    friend struct CudaModel;

    void prepare_decode() override { reserve_kv(position_ + 1); }

    auto checkpoint_interval() const noexcept -> std::size_t override {
        return model_.cache.options.max_prefixes ? model_.cache.layout.tokens : 0;
    }

    void copy_delta(DeviceSlot& target, const DeviceSlot& source) {
        for (std::size_t i = 0; i < source.layers.size(); ++i) {
            const auto& src = source.layers[i];
            auto& dst = target.layers[i];
            if (src.memory)
                cuda::copy(dst.memory->view(), src.memory->view(), stream_);
            if (src.history)
                cuda::copy(dst.history->view(), src.history->view(), stream_);
        }
    }

    void save_prefix(std::span<const TokenId> ids) override {
        model_.cache.checkpoint(c_, ids, pages_, [&](DeviceSlot& snapshot) {
            copy_delta(snapshot, *slot_);
            for (std::size_t i = 0; i < hidden_.size(); ++i)
                cuda::copy(snapshot.hidden.view().slice(i), hidden_[i].view().slice(last_row_),
                           stream_);
            stream_.synchronize();
        });
    }

    auto restore_prefix(std::span<const TokenId> prompt) -> std::size_t override {
        ensure_slot();
        position_ = model_.cache.restore(prompt, pages_, [&](const DeviceSlot& snapshot) {
            copy_delta(*slot_, snapshot);
            for (std::size_t i = 0; i < hidden_.size(); ++i)
                cuda::copy(hidden_[i].view().slice(0), snapshot.hidden.view().slice(i), stream_);
            stream_.synchronize();
        });
        last_row_ = 0;
        return position_;
    }

    void ensure_slot() {
        if (slot_)
            return;
        auto slot = model_.cache.slot(c_);
        for (auto& layer : slot->layers) {
            if (layer.memory)
                cuda::zero(layer.memory->view(), stream_);
            if (layer.history)
                cuda::zero(layer.history->view(), stream_);
        }
        stream_.synchronize();
        slot_ = std::move(slot);
    }

    void reserve_kv(std::size_t required) {
        ensure_slot();
        model_.cache.reserve(pages_, required);
        table_.update(pages_, stream_);
        if (model_.attention == AttentionMode::standard && required > capacity_) {
            const auto next = std::min<std::size_t>(
                c_.max_context, std::max(required, capacity_ ? 2 * capacity_ : std::size_t{8}));
            scores_.emplace(Shape{c_.query_heads, next});
            capacity_ = next;
        }
    }

    auto kv(std::size_t layer, std::size_t position) -> cuda::FullState {
        const auto& layout = model_.cache.layout;
        const auto index = layout.index[layer];
        const auto page = pages_[position / layout.tokens]->view().slice(index);
        const Shape shape{layout.tokens, c_.kv_heads, c_.head_dim};
        return {page.slice(0).reshape(shape),
                page.slice(1).reshape(shape),
                scores_ ? std::optional{scores_->view()} : std::nullopt,
                table_.data(),
                pages_.size(),
                index};
    }

    void project(cuda::Input weights, cuda::Input x, cuda::Output result) {
        if (x.shape()[0] == 1)
            cuda::matvec(weights, x.slice(0), result.slice(0), stream_);
        else
            cuda::matmul(weights, x, result, stream_);
    }

    // Prefill rows are consecutive positions of this sequence. Decode rows
    // instead name distinct sequences, each at its own current position.
    auto forward(std::size_t layer, cuda::Output x,
                 std::span<Sequence* const> owners = {}) -> cuda::Output {
        const auto& w = model_.layers[layer];
        const auto owner = [&](std::size_t t) -> Sequence& {
            return owners.empty() ? *this : *owners[t];
        };
        const auto n = x.shape()[0];
        const auto rows = [n](Array& a) { return a.view().strided_slice(0, 0, n); };
        // Linear and full attention have different widths. Pack their scratch
        // rows tightly so that the same allocation can serve either branch.
        const auto scratch = [n](Array& a, std::size_t width) {
            return a.view().strided_slice(0, 0, n * width).reshape({n, width});
        };
        // The DAG supplies all input views. Only projections need a fresh
        // destination. Add and SwiGLU consume their first operand in place.
        const auto evaluate = [&](const qwen35::BlockGraph::Node& node, auto arg) -> cuda::Output {
            using enum qwen35::Op;
            const auto a = arg(0);
            const auto linear = [&](const Array& matrix, cuda::Output result) {
                project(matrix.view(), a, result);
                return result;
            };
            switch (node.op) {
            case attention_norm:
            case post_norm: {
                const auto norm = rows(norm_);
                const auto& scale = node.op == attention_norm ? w.attn_norm : w.post_norm;
                cuda::rms_norm(a, scale.view(), norm, c_.rms_epsilon, stream_);
                return norm;
            }
            case qkv: {
                const auto packed = scratch(packed_, node.width);
                if (const auto* delta = std::get_if<Weights::Linear>(&w.attention))
                    return linear(delta->qkv_gate, packed);
                return linear(std::get<Weights::Full>(w.attention).qkv, packed);
            }
            case beta_alpha:
                return linear(std::get<Weights::Linear>(w.attention).beta_alpha, rows(beta_alpha_));
            case delta_net: {
                const auto& delta_weights = std::get<Weights::Linear>(w.attention);
                const auto attn = scratch(attention_, node.width);
                const auto ba = arg(1);
                const cuda::DeltaWeights weights{
                    delta_weights.kernel.view(), delta_weights.dt_bias.view(),
                    delta_weights.decay_rate.view(), delta_weights.norm.view()};
                for (std::size_t t = 0; t < n; ++t) {
                    auto& state = owner(t).slot_->layers[layer];
                    cuda::DeltaState delta{std::nullopt, state.memory->view()};
                    if (state.history)
                        delta.history = state.history->view();
                    cuda::delta_net(a.slice(t), ba.slice(t), weights, delta, attn.slice(t),
                                    c_.key_heads, c_.rms_epsilon, stream_);
                }

                return attn;
            }
            case full_attention: {
                const auto& full = std::get<Weights::Full>(w.attention);
                const auto attn = scratch(attention_, node.width);
                for (std::size_t t = 0; t < n;) {
                    auto& seq = owner(t);
                    const auto position = owners.empty() ? position_ + t : seq.position_;
                    // A prefill block can share K/V reads, but writes must stay on
                    // one page. Decode rows always have independent page tables.
                    const auto page = model_.cache.layout.tokens;
                    const auto count = owners.empty() && model_.attention == AttentionMode::flash
                                           ? std::min(n - t, page - position % page)
                                           : 1;
                    cuda::full_attention(a.strided_slice(0, t, count), full.q_norm.view(),
                                         full.k_norm.view(), seq.kv(layer, position),
                                         attn.strided_slice(0, t, count), position, c_.rotary_dim,
                                         c_.rope_base, c_.rms_epsilon, stream_);
                    t += count;
                }

                return attn;
            }
            case attention_output:
                return linear(w.output, rows(residual_));
            case gate:
                return linear(w.gate, rows(gate_));
            case up:
                return linear(w.up, rows(up_));
            case down:
                return linear(w.down, rows(hidden_[layer]));
            case swiglu:
            case attention_residual:
            case ffn_residual:
                cuda::binary(node.op == swiglu ? cuda::Binary::swiglu : cuda::Binary::add, a,
                             arg(1), a, stream_);
                return a;
            }
            throw std::logic_error("unknown CUDA graph operation");
        };
        return model_.blocks[layer].run(x, values_, evaluate);
    }

    std::vector<cuda::Output> values_;
    CudaModel& model_;
    const Config& c_;
    std::size_t chunk_;
    Stream stream_;
    std::vector<Array> hidden_;
    std::shared_ptr<DeviceSlot> slot_;
    DeviceCache::Pages pages_;
    PageTable table_;
    mutable Array norm_;
    Array embeddings_, residual_, gate_, up_, packed_, attention_, beta_alpha_;
    mutable Array logits_;
    std::optional<Array> scores_;
    std::size_t position_{}, capacity_{}, last_row_{};
};

void CudaModel::decode_batch(std::span<const DecodeInput> rows) {
    if (rows.empty() || rows.size() > chunk)
        throw std::invalid_argument("CUDA batch size outside workspace capacity");
    std::vector<Sequence*> owners;
    owners.reserve(rows.size());
    for (const auto& row : rows) {
        auto* seq = dynamic_cast<Sequence*>(&row.sequence);
        if (!seq || &seq->model_ != this || std::ranges::find(owners, seq) != owners.end())
            throw std::invalid_argument("expected distinct sequences from this CUDA model");
        if (row.token >= config.vocab || seq->position_ >= config.max_context)
            throw std::out_of_range("invalid CUDA decode token or position");
        owners.push_back(seq);
    }
    for (auto* seq : owners)
        seq->reserve_kv(seq->position_ + 1);

    // Previous calls are synchronous. Borrow the first sequence's scratch
    // and stream until every row is written back, without a second workspace.
    auto& work = *owners.front();
    auto inputs = work.embeddings_.view().strided_slice(0, 0, rows.size());
    for (std::size_t row = 0; row < rows.size(); ++row)
        cuda::copy(inputs.slice(row), embedding.view().slice(rows[row].token), work.stream_);
    auto x = inputs;
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        x = work.forward(layer, x, owners);
        // Preserve each sequence's most recent hidden vector for logits and
        // layer diagnostics, even if the next batch has a different order.
        for (std::size_t row = 1; row < rows.size(); ++row)
            cuda::copy(owners[row]->hidden_[layer].view().slice(0), x.slice(row), work.stream_);
    }
    work.stream_.synchronize();
    for (auto* seq : owners) {
        ++seq->position_;
        seq->last_row_ = 0;
    }
}

auto CudaModel::create_sequence() -> std::unique_ptr<BackendSequence> {
    return std::make_unique<Sequence>(*this);
}
} // namespace

auto make_cuda_backend(const std::filesystem::path& path, std::size_t prefill_chunk,
                       CacheOptions cache, AttentionMode attention) -> std::unique_ptr<Backend> {
    return qwen35::make_cuda(qwen35::Definition{WeightReader{path}},
                             {.device = Device::cuda,
                              .prefill_chunk = prefill_chunk,
                              .cache = cache,
                              .attention = attention});
}

auto qwen35::make_cuda(Definition&& model,
                       const ModelOptions& options) -> std::unique_ptr<Backend> {
    if (!options.prefill_chunk || options.prefill_chunk > 65535 * 16)
        throw std::invalid_argument("invalid CUDA prefill chunk size");
    cuda::Stream stream;
    return std::make_unique<CudaModel>(std::move(model), stream, options);
}

auto cuda_layer_count(const Backend& backend) -> std::size_t {
    return dynamic_cast<const CudaModel&>(backend).layers.size();
}

auto cuda_hidden_layers(const BackendSequence& sequence) -> std::vector<std::vector<float>> {
    return dynamic_cast<const Sequence&>(sequence).trace();
}
} // namespace lumen
