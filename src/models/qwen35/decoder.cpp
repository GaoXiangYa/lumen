#include "decoder.hpp"
#include "backends/cpu/profile.hpp"

#include <algorithm>
#include <exception>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lumen::qwen35 {

namespace {
// GGUF stores [input, output] with input contiguous. The same bytes form a
// row-major [output, input] matrix. Split projections append complete rows.
auto read_rows(WeightReader& reader, std::initializer_list<std::string> names) -> Tensor<float> {
    std::vector<const ggufpp::tensor_info*> parts;
    parts.reserve(names.size());
    std::size_t rows = 0;
    std::size_t width = 0;
    for (const auto& name : names) {
        const auto* tensor = reader.document().find_tensor(name);
        if (!tensor || tensor->dimensions.size() != 2) {
            throw std::invalid_argument("expected a projection matrix: " + name);
        }
        parts.push_back(tensor);
        const auto& dims = tensor->dimensions;
        if (!std::in_range<std::size_t>(dims[0]) ||
            dims[1] > std::numeric_limits<std::size_t>::max() - rows) {
            throw std::overflow_error("projection dimensions overflow: " + name);
        }
        if (width && width != dims[0]) {
            throw std::invalid_argument("inconsistent projection input width: " + name);
        }
        width = static_cast<std::size_t>(dims[0]);
        rows += static_cast<std::size_t>(dims[1]);
    }

    Tensor<float> result{{rows, width}};
    auto remaining = result.view().span();
    for (const auto* part : parts) {
        const auto count = static_cast<std::size_t>(part->element_count);
        reader.read(part->name, 0, remaining.first(count));
        remaining = remaining.subspan(count);
    }
    return result;
}

auto load_attention(WeightReader& reader, const std::string& prefix,
                    LayerKind kind) -> HostWeights::Attention {
    const auto joined = [&](const std::string& fused, std::initializer_list<std::string> parts) {
        if (reader.document().find_tensor(prefix + fused)) {
            return read_rows(reader, {prefix + fused});
        }
        return read_rows(reader, parts);
    };
    if (kind == LayerKind::delta_net) {
        return HostWeights::Linear{joined("attn_qkv_gate.weight", {prefix + "attn_qkv.weight",
                                                                   prefix + "attn_gate.weight"}),
                                   joined("ssm_beta_alpha.weight", {prefix + "ssm_beta.weight",
                                                                    prefix + "ssm_alpha.weight"}),
                                   reader.load(prefix + "ssm_conv1d.weight"),
                                   reader.load(prefix + "ssm_dt.bias"),
                                   reader.load(prefix + "ssm_a"),
                                   reader.load(prefix + "ssm_norm.weight")};
    }
    return HostWeights::Full{
        joined("attn_qkv.weight",
               {prefix + "attn_q.weight", prefix + "attn_k.weight", prefix + "attn_v.weight"}),
        reader.load(prefix + "attn_q_norm.weight"), reader.load(prefix + "attn_k_norm.weight")};
}

} // namespace

auto load_layer(WeightReader& reader, std::size_t index, LayerKind kind) -> HostWeights {
    const auto prefix = "blk." + std::to_string(index) + ".";
    const auto* output = kind == LayerKind::delta_net ? "ssm_out.weight" : "attn_output.weight";
    return {load_attention(reader, prefix, kind),
            reader.load(prefix + "attn_norm.weight"),
            reader.load(prefix + "post_attention_norm.weight"),
            read_rows(reader, {prefix + output}),
            read_rows(reader, {prefix + "ffn_gate.weight"}),
            read_rows(reader, {prefix + "ffn_up.weight"}),
            read_rows(reader, {prefix + "ffn_down.weight"})};
}

void DecoderWorkspace::reserve(std::size_t count, std::size_t alignment) {
    if (arena.size() >= count && reinterpret_cast<std::uintptr_t>(arena.data()) % alignment == 0)
        return;
    const auto extra = alignment / sizeof(float) - 1;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float) - extra)
        throw std::overflow_error("aligned decoder workspace too large");
    auto next = std::make_unique_for_overwrite<float[]>(count + extra);
    void* base = next.get();
    auto bytes = (count + extra) * sizeof(float);
    if (!std::align(alignment, count * sizeof(float), base, bytes))
        throw std::logic_error("failed to align decoder workspace");
    storage = std::move(next);
    arena = {static_cast<float*>(base), count};
}

void DecoderLayer::forward(const ModelConfig& c, cpu::Input input, LayerState& state,
                           DecoderWorkspace& work, int threads, CpuProfile* profile,
                           const CpuKvPages* pages, TraceContext trace) const {
    if (input.size() != graph_.width(0))
        throw std::invalid_argument("decoder input width differs from memory plan");
    cpu::StageTimer timer{profile};
    // Grow before taking any spans, including when resuming a cached prefix.
    const bool standard = mode_ == AttentionMode::standard &&
                          std::holds_alternative<HostWeights::Full>(weights_.attention);
    if (standard) {
        const auto pos =
            pages ? pages->position : state.kv.keys.size() / (std::size_t{c.kv_heads} * c.head_dim);
        if (pos >= c.max_context)
            throw std::length_error("full attention context exhausted");
        const auto prior = std::max(capacity_, work.expanded_capacity);
        if (pos >= prior) {
            const auto next = std::max(pos + 1, prior + std::min(prior, c.max_context - prior));
            work.expanded = cpu_plan(graph_, c, mode_, plan_.options(), next);
            work.expanded_capacity = next;
        }
    }
    const auto& plan = standard && work.expanded ? *work.expanded : plan_;
    work.reserve(plan.arena_size(), plan.options().alignment);
    state.hidden.resize(c.hidden);
    const auto& w = weights_;
    std::vector<DeltaGate> gates;
    if (trace.observer && std::holds_alternative<HostWeights::Linear>(w.attention))
        gates.resize(c.value_heads);
    std::size_t id = 0;
    const auto scratch = [&](std::size_t index) { return plan.scratch(id, index, work.arena); };
    const auto evaluate = [&](const BlockGraph::Node& node, auto arg, std::span<float> dst) {
        const auto a = arg(0);
        const auto copy_first = [&] {
            if (dst.size() != a.size())
                throw std::logic_error("decoder copy requires equal graph widths");
            if (dst.data() != a.data())
                std::ranges::copy(a, dst.begin());
        };
        const auto linear = [&](const Tensor<float>& matrix) {
            cpu::matvec_into(matrix.view(), a, dst, threads);
        };
        switch (node.op) {
        case Op::attention_norm:
        case Op::post_norm:
            copy_first();
            cpu::rms_norm(dst, node.op == Op::attention_norm ? w.attn_norm : w.post_norm,
                          c.rms_epsilon);
            return;
        case Op::qkv:
            if (const auto* delta = std::get_if<HostWeights::Linear>(&w.attention))
                linear(delta->qkv_gate);
            else
                linear(std::get<HostWeights::Full>(w.attention).qkv);
            return;
        case Op::beta_alpha:
            linear(std::get<HostWeights::Linear>(w.attention).beta_alpha);
            return;
        case Op::delta_net: {
            const auto& delta = std::get<HostWeights::Linear>(w.attention);
            const auto b = arg(1);
            timer.lap(&CpuProfile::attention_projections);
            delta_net_into(c,
                           {a.first(c.conv_channels()), a.last(c.value_width()),
                            b.first(c.value_heads), b.last(c.value_heads)},
                           {delta.kernel, delta.dt_bias, delta.decay_rate, delta.norm}, state.delta,
                           dst, scratch(0), scratch(1), gates);
            timer.lap(&CpuProfile::delta_net);
            return;
        }
        case Op::full_attention: {
            const auto& full = std::get<HostWeights::Full>(w.attention);
            const auto qg = 2 * c.query_heads * c.head_dim, kv = c.kv_heads * c.head_dim;
            timer.lap(&CpuProfile::attention_projections);
            full_attention_into(c, {a.first(qg), a.subspan(qg, kv), a.last(kv)}, full.q_norm,
                                full.k_norm, state.kv, dst, pages, mode_, scratch(0), scratch(1));
            timer.lap(&CpuProfile::full_attention);
            return;
        }
        case Op::attention_output:
            linear(w.output);
            return;
        case Op::attention_residual:
        case Op::ffn_residual:
            copy_first();
            cpu::add(dst, arg(1));
            timer.lap(node.op == Op::attention_residual ? &CpuProfile::attention_projections
                                                        : &CpuProfile::ffn);
            return;
        case Op::gate:
            linear(w.gate);
            return;
        case Op::up:
            linear(w.up);
            return;
        case Op::swiglu:
            copy_first();
            cpu::swiglu(dst, arg(1));
            return;
        case Op::down:
            linear(w.down);
            return;
        }
        throw std::logic_error("unknown CPU graph operation");
    };
    // Capture the value before its next consumer can reuse the same storage.
    // No clock reads, statistics or output copies on the ordinary path.
    using Clock = OperatorTrace::Clock;
    const auto run = [&](const BlockGraph::Node& node, auto arg) {
        ++id;
        auto dst = plan.destination(id, work.arena, state.hidden);
        const auto start = trace.observer ? Clock::now() : Clock::time_point{};
        evaluate(node, arg, dst);
        const cpu::Input output = dst;
        if (trace.observer) {
            const auto elapsed = Clock::now() - start;
            StateUpdate update;
            if (node.op == Op::delta_net) {
                update = DeltaUpdate{state.delta.history, state.delta.memory, gates,
                                     static_cast<std::size_t>(c.conv_channels()), c.state_dim};
            } else if (node.op == Op::full_attention && pages) {
                update = KvUpdate{pages->row(pages->position, 0), pages->row(pages->position, 1),
                                  c.kv_heads, pages->tokens};
            }
            (*trace.observer)({trace.position,
                               trace.token,
                               {trace.layer, id, op_name(node.op), node.width, node.inputs, &plan},
                               output,
                               start,
                               elapsed,
                               update});
        }
        return output;
    };
    try {
        if (trace.observer)
            (*trace.observer)({trace.position,
                               trace.token,
                               {trace.layer, 0, "input", input.size(), {}, &plan},
                               input,
                               Clock::now(),
                               {}});
        (void)graph_.run(input, work.values, run);
    } catch (const std::exception&) {
        const auto name = id ? op_name(graph_.nodes()[id - 1].op) : "input";
        std::throw_with_nested(std::runtime_error(
            "CPU position=" + std::to_string(trace.position) +
            " token=" + std::to_string(trace.token) + " layer=" + std::to_string(trace.layer) +
            " node=%" + std::to_string(id) + " op=" + std::string{name}));
    }
}

} // namespace lumen::qwen35
