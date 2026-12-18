#include "decoder.hpp"
#include "backends/cpu/profile.hpp"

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

void DecoderLayer::forward(const ModelConfig& c, cpu::Input input, LayerState& state, int threads,
                           CpuProfile* profile, const CpuKvPages* pages, AttentionMode mode,
                           TraceContext trace) const {
    cpu::StageTimer timer{profile};
    cpu::Vector normalized, packed, ba, attention, residual, gate, up;
    const auto& w = weights_;
    std::vector<DeltaGate> gates;
    if (trace.observer && std::holds_alternative<HostWeights::Linear>(w.attention))
        gates.resize(c.value_heads);
    // Only values whose last consumer has run may be overwritten. In this
    // graph each Add and SwiGLU consumes its first input for the last time.
    const auto binary = [](auto op, cpu::Vector& dst, cpu::Input a, cpu::Input b) -> cpu::Input {
        if (dst.data() != a.data())
            dst.assign(a.begin(), a.end());
        op(dst, b);
        return dst;
    };
    const auto evaluate = [&](const BlockGraph::Node& node, auto arg) -> cpu::Input {
        const auto a = arg(0);
        switch (node.op) {
        case Op::attention_norm:
        case Op::post_norm:
            normalized.assign(a.begin(), a.end());
            cpu::rms_norm(normalized, node.op == Op::attention_norm ? w.attn_norm : w.post_norm,
                          c.rms_epsilon);
            return normalized;
        case Op::qkv:
            if (const auto* linear = std::get_if<HostWeights::Linear>(&w.attention))
                packed = cpu::matvec(linear->qkv_gate.view(), a, threads);
            else
                packed =
                    cpu::matvec(std::get<HostWeights::Full>(w.attention).qkv.view(), a, threads);
            return packed;
        case Op::beta_alpha:
            ba = cpu::matvec(std::get<HostWeights::Linear>(w.attention).beta_alpha.view(), a,
                             threads);
            return ba;
        case Op::delta_net: {
            const auto& linear = std::get<HostWeights::Linear>(w.attention);
            const auto b = arg(1);
            timer.lap(&CpuProfile::attention_projections);
            attention = delta_net(c,
                                  {a.first(c.conv_channels()), a.last(c.value_width()),
                                   b.first(c.value_heads), b.last(c.value_heads)},
                                  {linear.kernel, linear.dt_bias, linear.decay_rate, linear.norm},
                                  state.delta, gates);
            timer.lap(&CpuProfile::delta_net);
            return attention;
        }
        case Op::full_attention: {
            const auto& full = std::get<HostWeights::Full>(w.attention);
            const auto qg = 2 * c.query_heads * c.head_dim, kv = c.kv_heads * c.head_dim;
            timer.lap(&CpuProfile::attention_projections);
            attention = full_attention(c, {a.first(qg), a.subspan(qg, kv), a.last(kv)}, full.q_norm,
                                       full.k_norm, state.kv, pages, mode);
            timer.lap(&CpuProfile::full_attention);
            return attention;
        }
        case Op::attention_output:
            residual = cpu::matvec(w.output.view(), a, threads);
            return residual;
        case Op::attention_residual:
            binary(cpu::add, residual, a, arg(1));
            timer.lap(&CpuProfile::attention_projections);
            return residual;
        case Op::gate:
            gate = cpu::matvec(w.gate.view(), a, threads);
            return gate;
        case Op::up:
            up = cpu::matvec(w.up.view(), a, threads);
            return up;
        case Op::swiglu:
            return binary(cpu::swiglu, gate, a, arg(1));
        case Op::down:
            state.hidden = cpu::matvec(w.down.view(), a, threads);
            return state.hidden;
        case Op::ffn_residual:
            binary(cpu::add, state.hidden, a, arg(1));
            timer.lap(&CpuProfile::ffn);
            return state.hidden;
        }
        throw std::logic_error("unknown CPU graph operation");
    };
    std::vector<cpu::Input> values;
    // Capture the value before its next consumer can reuse the same storage.
    // No clock reads, statistics or output copies on the ordinary path.
    using Clock = OperatorTrace::Clock;
    std::size_t id = 0;
    const auto run = [&](const BlockGraph::Node& node, auto arg) {
        ++id;
        const auto start = trace.observer ? Clock::now() : Clock::time_point{};
        const auto output = evaluate(node, arg);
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
                               {trace.layer, id, op_name(node.op), node.width, node.inputs},
                               output,
                               start,
                               elapsed,
                               update});
        }
        return output;
    };
    cpu::Input result;
    try {
        if (trace.observer)
            (*trace.observer)({trace.position,
                               trace.token,
                               {trace.layer, 0, "input", input.size(), {}},
                               input,
                               Clock::now(),
                               {}});
        result = graph_.run(input, values, run);
    } catch (const std::exception&) {
        const auto name = id ? op_name(graph_.nodes()[id - 1].op) : "input";
        std::throw_with_nested(std::runtime_error(
            "CPU position=" + std::to_string(trace.position) +
            " token=" + std::to_string(trace.token) + " layer=" + std::to_string(trace.layer) +
            " node=%" + std::to_string(id) + " op=" + std::string{name}));
    }
    if (result.data() != state.hidden.data())
        state.hidden.assign(result.begin(), result.end());
}

} // namespace lumen::qwen35
