#include "backends/cuda/attention.hpp"
#include "decoder.hpp"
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

struct Model final : Backend {
    Config config;
    std::size_t chunk;
    std::optional<TokenId> eos;
    Array embedding, output_norm;
    std::optional<Array> output;
    std::vector<Weights> layers;

    Model(WeightReader& reader, const Stream& stream, std::size_t chunk_size)
        : config{qwen35::read_config(reader.document())},
          chunk{std::min<std::size_t>(config.max_context, chunk_size)},
          eos{qwen35::validate_model(reader.document(), config)},
          embedding{table(reader, config, "token_embd.weight", stream)},
          output_norm{to_device(reader.load("output_norm.weight"), {config.hidden}, stream)} {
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
    auto create_sequence() -> std::unique_ptr<BackendSequence> override;
    auto decode_capacity() const noexcept -> std::size_t override { return chunk; }
    void decode_batch(std::span<const DecodeInput> rows) override;
};

struct State {
    Array hidden;
    std::optional<Array> history, memory, keys, values;

    State(const Config& c, qwen35::LayerKind kind, std::size_t chunk) : hidden{{chunk, c.hidden}} {
        if (kind == qwen35::LayerKind::delta_net) {
            memory.emplace(Shape{c.value_heads, c.state_dim, c.state_dim});
            if (c.conv_kernel > 1)
                history.emplace(
                    Shape{c.conv_kernel - 1, static_cast<std::size_t>(c.conv_channels())});
        }
    }
};

// Work buffers are shared by successive layers within a single sequence.
class Sequence final : public BackendSequence {
  public:
    explicit Sequence(const Model& model)
        : model_{model}, c_{model.config}, chunk_{model.chunk}, norm_{{chunk_, c_.hidden}},
          embeddings_{{chunk_, c_.hidden}}, residual_{{chunk_, c_.hidden}},
          gate_{{chunk_, c_.intermediate}}, up_{{chunk_, c_.intermediate}},
          packed_{
              {chunk_ * std::max<std::size_t>(c_.conv_channels() + c_.value_width(),
                                              2 * (c_.query_heads + c_.kv_heads) * c_.head_dim)}},
          attention_{
              {chunk_ * std::max<std::size_t>(c_.value_width(), c_.query_heads * c_.head_dim)}},
          beta_alpha_{{chunk_, 2 * c_.value_heads}}, logits_{{static_cast<std::size_t>(c_.vocab)}} {
        states_.reserve(c_.layers.size());
        for (auto kind : c_.layers)
            states_.emplace_back(c_, kind, chunk_);
        reset();
    }

    auto position() const -> std::size_t override { return position_; }
    void reset() override {
        position_ = 0;
        for (auto& s : states_) {
            if (s.memory)
                cuda::zero(s.memory->view(), stream_);
            if (s.history)
                cuda::zero(s.history->view(), stream_);
        }
        // KV only reads [0, position]. Each new position is overwritten first.
        stream_.synchronize();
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
            for (std::size_t i = 0; i < states_.size(); ++i)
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
        cuda::rms_norm(states_.back().hidden.view().slice(last_row_), model_.output_norm.view(),
                       norm_.view().slice(0), c_.rms_epsilon, stream_);
        const auto& head = model_.output ? *model_.output : model_.embedding;
        cuda::matvec(head.view(), norm_.view().slice(0), logits_.view(), stream_);
        return cuda::download(logits_.view(), stream_);
    }
    auto trace() const -> std::vector<cpu::Vector> {
        if (!position_)
            throw std::logic_error("CUDA trace requires a completed step");
        std::vector<cpu::Vector> result;
        for (const auto& s : states_)
            result.push_back(cuda::download(s.hidden.view().slice(last_row_), stream_));
        return result;
    }

  private:
    friend struct Model;

    void reserve_kv(std::size_t required) {
        if (required <= capacity_)
            return;
        const auto next = std::min<std::size_t>(
            c_.max_context, std::max(required, capacity_ ? 2 * capacity_ : std::size_t{8}));
        const auto grow = [&](std::optional<Array>& cache) {
            Array replacement{{next, c_.kv_heads, c_.head_dim}};
            if (position_) {
                cuda::copy(replacement.view().strided_slice(0, 0, position_),
                           cache->view().strided_slice(0, 0, position_), stream_);
                stream_.synchronize();
            }
            cache.emplace(std::move(replacement));
        };
        for (auto& s : states_) {
            if (s.memory)
                continue;
            grow(s.keys);
            grow(s.values);
        }
        scores_.emplace(Shape{c_.query_heads, next});
        capacity_ = next;
    }

    void project(cuda::Input weights, cuda::Input x, cuda::Output result) {
        if (x.shape()[0] == 1)
            cuda::matvec(weights, x.slice(0), result.slice(0), stream_);
        else
            cuda::matmul(weights, x, result, stream_);
    }

    // Prefill rows are consecutive positions of this sequence. Decode rows
    // instead name distinct sequences, each at its own current position.
    auto forward(std::size_t layer, cuda::Input x,
                 std::span<Sequence* const> owners = {}) -> cuda::Input {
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
        const auto norm = rows(norm_), hidden = rows(states_[layer].hidden),
                   residual = rows(residual_);
        cuda::rms_norm(x, w.attn_norm.view(), norm, c_.rms_epsilon, stream_);
        const auto attn = scratch(attention_, w.output.shape()[1]);

        // Projections process the entire block. Recurrent and causal updates
        // still consume positions in order on the same stream.
        if (const auto* linear = std::get_if<Weights::Linear>(&w.attention)) {
            const auto packed = scratch(packed_, linear->qkv_gate.shape()[0]);
            const auto ba = rows(beta_alpha_);
            project(linear->qkv_gate.view(), norm, packed);
            project(linear->beta_alpha.view(), norm, ba);
            const cuda::DeltaWeights weights{linear->kernel.view(), linear->dt_bias.view(),
                                             linear->decay_rate.view(), linear->norm.view()};
            for (std::size_t t = 0; t < n; ++t) {
                auto& state = owner(t).states_[layer];
                cuda::DeltaState delta{std::nullopt, state.memory->view()};
                if (state.history)
                    delta.history = state.history->view();
                cuda::delta_net(packed.slice(t), ba.slice(t), weights, delta, attn.slice(t),
                                c_.key_heads, c_.rms_epsilon, stream_);
            }
        } else {
            const auto& full = std::get<Weights::Full>(w.attention);
            const auto packed = scratch(packed_, full.qkv.shape()[0]);
            project(full.qkv.view(), norm, packed);
            for (std::size_t t = 0; t < n; ++t) {
                auto& seq = owner(t);
                auto& state = seq.states_[layer];
                const cuda::FullState kv{state.keys->view(), state.values->view(),
                                         seq.scores_->view()};
                const auto position = owners.empty() ? position_ + t : seq.position_;
                cuda::full_attention(packed.slice(t), full.q_norm.view(), full.k_norm.view(), kv,
                                     attn.slice(t), position, c_.rotary_dim, c_.rope_base,
                                     c_.rms_epsilon, stream_);
            }
        }
        project(w.output.view(), attn, residual);
        cuda::binary(cuda::Binary::add, residual, x, residual, stream_);
        cuda::rms_norm(residual, w.post_norm.view(), norm, c_.rms_epsilon, stream_);
        const auto gate = rows(gate_), up = rows(up_);
        project(w.gate.view(), norm, gate);
        project(w.up.view(), norm, up);
        cuda::binary(cuda::Binary::swiglu, gate, up, gate, stream_);
        project(w.down.view(), gate, hidden);
        cuda::binary(cuda::Binary::add, hidden, residual, hidden, stream_);
        return hidden;
    }

    const Model& model_;
    const Config& c_;
    std::size_t chunk_;
    Stream stream_;
    std::vector<State> states_;
    mutable Array norm_;
    Array embeddings_, residual_, gate_, up_, packed_, attention_, beta_alpha_;
    mutable Array logits_;
    std::optional<Array> scores_;
    std::size_t position_{}, capacity_{}, last_row_{};
};

void Model::decode_batch(std::span<const DecodeInput> rows) {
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
    cuda::Input x = inputs;
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        x = work.forward(layer, x, owners);
        // Preserve each sequence's most recent hidden vector for logits and
        // layer diagnostics, even if the next batch has a different order.
        for (std::size_t row = 1; row < rows.size(); ++row)
            cuda::copy(owners[row]->states_[layer].hidden.view().slice(0), x.slice(row),
                       work.stream_);
    }
    work.stream_.synchronize();
    for (auto* seq : owners) {
        ++seq->position_;
        seq->last_row_ = 0;
    }
}

auto Model::create_sequence() -> std::unique_ptr<BackendSequence> {
    return std::make_unique<Sequence>(*this);
}
} // namespace

auto make_cuda_backend(const std::filesystem::path& path,
                       std::size_t prefill_chunk) -> std::unique_ptr<Backend> {
    if (!prefill_chunk || prefill_chunk > 65535 * 16)
        throw std::invalid_argument("invalid CUDA prefill chunk size");
    WeightReader reader{path};
    cuda::Stream stream;
    return std::make_unique<Model>(reader, stream, prefill_chunk);
}

auto cuda_layer_count(const Backend& backend) -> std::size_t {
    return dynamic_cast<const Model&>(backend).layers.size();
}

auto cuda_hidden_layers(const BackendSequence& sequence) -> std::vector<std::vector<float>> {
    return dynamic_cast<const Sequence&>(sequence).trace();
}
} // namespace lumen
