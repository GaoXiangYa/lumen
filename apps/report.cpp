#include "report.hpp"
#include "report_html.hpp"
#include <lumen/memory_plan.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>

namespace lumen::cli {
namespace {
constexpr std::string_view marker = "<!--DATA-->";
constexpr auto split = html.find(marker);
static_assert(split != html.npos);

// Names are also embedded in a non-executable HTML script element.
void quote(std::ostream& out, std::string_view value) {
    constexpr auto hex = "0123456789abcdef";
    out << '"';
    for (const char ch : value) {
        const auto c = static_cast<unsigned char>(ch);
        if (c < 32 || c == '<' || c == '>' || c == '&')
            out << "\\u00" << hex[c >> 4] << hex[c & 15];
        else {
            if (ch == '"' || ch == '\\')
                out << '\\';
            out << ch;
        }
    }
    out << '"';
}

void node_fields(std::ostream& out, const GraphNodeView& node) {
    out << R"("layer":)" << node.layer << R"(,"id":)" << node.id << R"(,"op":)";
    quote(out, node.op);
    out << R"(,"shape":[)" << node.width << R"(],"inputs":[)";
    bool comma = false;
    for (const auto id : node.inputs) {
        if (comma)
            out << ',';
        out << id;
        comma = true;
    }
    out << ']';
}

auto strategy_name(FitStrategy strategy) -> std::string_view {
    return strategy == FitStrategy::first_fit ? "first-fit" : "best-fit";
}

// The browser renders placements computed by the same C++ code as inference.
// Only offsets and totals vary across the alternative plans.
void placements(std::ostream& out, const MemoryPlan& plan, bool html_view) {
    out << R"(,"layouts":[)";
    bool comma = false;
    const auto selected = plan.options().alignment;
    const auto pair = [&](std::size_t alignment) {
        for (auto strategy : {FitStrategy::first_fit, FitStrategy::best_fit}) {
            const auto layout = plan.replan({strategy, alignment});
            if (comma)
                out << ',';
            comma = true;
            out << R"({"strategy":")" << strategy_name(strategy) << R"(","alignment":)" << alignment
                << R"(,"arena_bytes":)" << layout.arena_size() * sizeof(float) << R"(,"offsets":[)";
            for (std::size_t i = 0; i < layout.count(); ++i) {
                const auto& v = layout.value(i);
                if (i)
                    out << ',';
                out << '[' << v.offset * sizeof(float);
                for (const auto& r : v.scratch)
                    out << ',' << r.offset * sizeof(float);
                out << ']';
            }
            out << "]}";
        }
    };
    pair(selected);
    if (html_view)
        for (auto a : {4U, 16U, 64U})
            if (a != selected)
                pair(a);
    out << ']';
}

void memory_fields(std::ostream& out, const GraphNodeView& node, std::string_view format) {
    if (!node.memory)
        throw std::logic_error("this model does not provide a CPU memory plan");
    const auto& plan = *node.memory;
    const auto& v = plan.value(node.id);
    const auto options = plan.options();
    using enum MemoryPlan::Storage;
    const char* storage = v.storage == input ? "input" : v.storage == output ? "output" : "arena";
    constexpr auto unit = sizeof(float);
    if (format == "text") {
        if (!node.id) {
            out << "block " << node.layer
                << " | FP32 separate_bytes=" << plan.separate_size() * unit
                << " peak_live_bytes=" << plan.peak_live() * unit
                << " arena_bytes=" << plan.arena_size() * unit
                << " strategy=" << strategy_name(options.strategy)
                << " alignment=" << options.alignment << '\n';
            for (auto strategy : {FitStrategy::first_fit, FitStrategy::best_fit})
                out << "  " << strategy_name(strategy) << " arena_bytes="
                    << plan.replan({strategy, options.alignment}).arena_size() * unit << '\n';
        }
        out << "  %" << node.id << " " << node.op << " last_use=" << v.last_use
            << " bytes=" << v.width * unit << " " << storage;
        if (v.storage == arena)
            out << " offset=" << v.offset * unit;
        if (v.inplace_from)
            out << " inplace=%" << v.inplace_from;
        out << '\n';
        for (const auto& r : v.scratch)
            out << "    scratch " << r.name << " bytes=" << r.width * unit
                << " offset=" << r.offset * unit << '\n';
        return;
    }
    out << R"(,"memory":{"storage":")" << storage << R"(","last_use":)" << v.last_use
        << R"(,"bytes":)" << v.width * unit;
    if (v.storage == arena)
        out << R"(,"offset":)" << v.offset * unit;
    if (v.inplace_from)
        out << R"(,"inplace_from":)" << v.inplace_from;
    if (!node.id) {
        out << R"(,"separate_bytes":)" << plan.separate_size() * unit << R"(,"peak_live_bytes":)"
            << plan.peak_live() * unit << R"(,"arena_bytes":)" << plan.arena_size() * unit
            << R"(,"alignment":)" << options.alignment << R"(,"strategy":")"
            << strategy_name(options.strategy) << '"';
        placements(out, plan, format == "html");
    }
    if (!v.scratch.empty()) {
        out << R"(,"scratch":[)";
        bool comma = false;
        for (const auto& r : v.scratch) {
            if (comma)
                out << ',';
            comma = true;
            out << R"({"name":)";
            quote(out, r.name);
            out << R"(,"bytes":)" << r.width * unit << R"(,"offset":)" << r.offset * unit << '}';
        }
        out << ']';
    }
    out << '}';
}

// A deliberately fragmented graph for classes where both strategies happen
// to produce the same real layout. Keep this separate from the model events.
void lesson(std::ostream& out) {
    ComputeGraph<std::string_view> graph{1};
    auto a = graph.add("A", 8, {0});
    auto b = graph.add("B", 2, {a});
    auto c = graph.add("C", 4, {a});
    auto d = graph.add("D", 2, {a, b, c});
    auto e = graph.add("E", 4, {b, d});
    (void)graph.add("output", 1, {e});
    const MemoryPlan::Request requests[] = {{e, "wide", 8}};
    const MemoryPlan plan{graph, [](auto) { return false; }, {}, requests};
    out << R"(,"lesson":[)";
    for (std::size_t i = 0; i < plan.count(); ++i) {
        if (i)
            out << ',';
        GraphNodeView view{0, i, "input", graph.width(i), {}, &plan};
        if (i) {
            const auto& n = graph.nodes()[i - 1];
            view.inputs = n.inputs;
            view.op = n.op;
        }
        out << '{';
        node_fields(out, view);
        memory_fields(out, view, "html");
        out << '}';
    }
    out << ']';
}

// Previews are bounded per head and position. The browser reconstructs history
// from append events, so exporting a long prompt never walks old KV pages.
void number(std::ostream& out, double x) {
    if (std::isfinite(x))
        out << x;
    else
        out << "null";
}

void preview(std::ostream& out, std::span<const float> row) {
    out << '[';
    for (std::size_t i = 0; i < row.size(); ++i) {
        if (i)
            out << ',';
        number(out, row[i]);
    }
    out << ']';
}

void norm(std::ostream& out, std::span<const float> values) {
    double sum = 0;
    for (double x : values)
        sum += x * x;
    number(out, std::sqrt(sum));
}

void state_fields(std::ostream& out, const StateUpdate& update) {
    constexpr std::size_t features = 8, side = 6;
    if (std::holds_alternative<std::monostate>(update))
        return;

    const auto precision = out.precision(std::numeric_limits<float>::max_digits10);
    if (const auto* kv = std::get_if<KvUpdate>(&update)) {
        const auto dim = kv->keys.size() / kv->heads;
        out << R"(,"state":{"kind":"kv","page_tokens":)" << kv->page_tokens << R"(,"dim":)" << dim
            << R"(,"heads":[)";
        for (std::size_t h = 0; h < kv->heads; ++h) {
            if (h)
                out << ',';
            const auto k = kv->keys.subspan(h * dim, dim);
            const auto v = kv->values.subspan(h * dim, dim);
            out << R"({"k":)";
            preview(out, k.first(std::min(features, dim)));
            out << R"(,"v":)";
            preview(out, v.first(std::min(features, dim)));
            out << R"(,"k_l2":)";
            norm(out, k);
            out << R"(,"v_l2":)";
            norm(out, v);
            out << '}';
        }
    } else {
        const auto& d = std::get<DeltaUpdate>(update);
        out << R"(,"state":{"kind":"delta","channels":)" << d.channels << R"(,"dim":)" << d.dim
            << R"(,"history":[)";
        for (std::size_t offset = 0; offset < d.history.size(); offset += d.channels) {
            if (offset)
                out << ',';
            preview(out, d.history.subspan(offset, std::min(features, d.channels)));
        }
        out << R"(],"heads":[)";
        for (std::size_t h = 0; h < d.gates.size(); ++h) {
            if (h)
                out << ',';
            const auto size = d.dim * d.dim;
            const auto matrix = d.memory.subspan(h * size, size);
            out << R"({"decay":)";
            number(out, d.gates[h].decay);
            out << R"(,"beta":)";
            number(out, d.gates[h].beta);
            out << R"(,"l2":)";
            norm(out, matrix);
            out << R"(,"matrix":[)";
            const auto n = std::min(side, d.dim);
            for (std::size_t i = 0; i < n; ++i) {
                if (i)
                    out << ',';
                preview(out, matrix.subspan(i * d.dim, n));
            }
            out << "]}";
        }
    }
    out << "]}";
    out.precision(precision);
}

void stats_fields(std::ostream& out, const TensorStats& s) {
    const auto number = [&](double value) {
        if (s.finite)
            out << value;
        else
            out << "null";
    };
    out << R"(,"dtype":"f32","stride":[1],"min":)";
    number(s.min);
    out << R"(,"max":)";
    number(s.max);
    out << R"(,"mean":)";
    number(s.mean);
    out << R"(,"stddev":)";
    number(s.stddev);
    out << R"(,"l2":)";
    number(s.l2);
    out << R"(,"finite":)" << s.finite << R"(,"nan":)" << s.nan << R"(,"pos_inf":)" << s.pos_inf
        << R"(,"neg_inf":)" << s.neg_inf;
}
} // namespace

Report::Report(std::ostream& out, const Diagnostics& log, ReportOptions options, bool trace)
    : out_(out), log_(log), options_(options), origin_(OperatorTrace::Clock::now()) {
    const auto format = options.format;
    if (format == "text")
        return;
    if (format == "dot") {
        out_ << "digraph Lumen {\n  rankdir=TB;\n  node [shape=box,style=rounded];\n";
        return;
    }
    out_ << std::setprecision(std::numeric_limits<double>::max_digits10);
    if (format == "html")
        out_ << html.substr(0, split);
    if (format == "chrome")
        out_ << R"({"traceEvents":[)";
    else
        out_ << R"({"kind":")"
             << (trace            ? "trace"
                 : options.memory ? "memory"
                                  : "graph")
             << R"(","events":[)";
}

void Report::separate() {
    if (!first_)
        out_ << ',';
    first_ = false;
}

void Report::graph_node(const GraphNodeView& node) {
    if (options_.layer && node.layer != *options_.layer)
        return;
    if (options_.memory && options_.format == "text") {
        memory_fields(out_, node, options_.format);
        return;
    }
    if (options_.format == "dot") {
        const auto id = [&](std::size_t i) { out_ << 'L' << node.layer << '_' << i; };
        if (!node.id) {
            if (!first_)
                out_ << "  }\n  L" << node.layer - 1 << '_' << last_node_ << " -> L" << node.layer
                     << "_0 [style=dashed];\n";
            first_ = false;
            out_ << "  subgraph cluster_" << node.layer << " {\n    label=\"Layer " << node.layer
                 << "\";\n";
        }
        out_ << "    ";
        last_node_ = node.id;
        id(node.id);
        out_ << " [label=";
        quote(out_, "%" + std::to_string(node.id) + " " + std::string{node.op} + " [" +
                        std::to_string(node.width) + "]");
        out_ << "];\n";
        for (auto input : node.inputs) {
            out_ << "    ";
            id(input);
            out_ << " -> ";
            id(node.id);
            out_ << ";\n";
        }
    } else if (options_.format == "text") {
        if (!node.id)
            out_ << "block " << node.layer << '\n';
        out_ << "  %" << node.id << " = " << node.op;
        for (auto input : node.inputs)
            out_ << " %" << input;
        out_ << " [" << node.width << "]\n";
    } else {
        separate();
        out_ << '{';
        node_fields(out_, node);
        if (options_.memory || (options_.format == "html" && node.memory))
            memory_fields(out_, node, options_.format);
        out_ << '}';
    }
}

void Report::observe(const OperatorTrace& event) {
    const auto& node = event.node;
    const auto values = event.output;
    const auto s = tensor_stats(values);
    const auto first_bad =
        s.finite == values.size()
            ? values.end()
            : std::ranges::find_if(values, [](float x) { return !std::isfinite(x); });
    const double us = std::chrono::duration<double, std::micro>(event.elapsed).count();
    const double start = std::chrono::duration<double, std::micro>(event.start - origin_).count();
    if (options_.format == "text") {
        out_ << "position=" << event.position << " token=" << event.token << " layer=" << node.layer
             << " %" << node.id << " " << node.op << " f32[" << node.width << "] stride=1";
        if (s.finite)
            out_ << " min=" << s.min << " max=" << s.max << " mean=" << s.mean
                 << " stddev=" << s.stddev << " L2=" << s.l2;
        else
            out_ << " no finite values";
        out_ << " nan=" << s.nan << " +inf=" << s.pos_inf << " -inf=" << s.neg_inf << " us=" << us
             << '\n';
    } else {
        separate();
        const bool chrome = options_.format == "chrome";
        if (chrome) {
            out_ << R"({"ph":"X","pid":1,"tid":1,"cat":"cpu","name":)";
            quote(out_, node.op);
            out_ << R"(,"ts":)" << start << R"(,"dur":)" << us << R"(,"args":)";
        }
        out_ << R"({"position":)" << event.position << R"(,"token":)" << event.token
             << R"(,"start_us":)" << start << R"(,"duration_us":)" << us << ',';
        node_fields(out_, node);
        stats_fields(out_, s);
        // One plan per layer, shared by all positions in the offline viewer.
        if (!event.position && options_.format == "html" && node.memory)
            memory_fields(out_, node, options_.format);
        if (first_bad != values.end())
            out_ << R"(,"first_nonfinite":)" << first_bad - values.begin();
        if (options_.values) {
            out_ << R"(,"values":)";
            preview(out_, values);
        }
        if (options_.format == "html" || options_.values)
            state_fields(out_, event.state);
        out_ << (chrome ? "}}" : "}");
    }
    if (first_bad != values.end()) {
        const auto detail = "non-finite value at index " +
                            std::to_string(first_bad - values.begin()) + " (" +
                            std::to_string(*first_bad) + ")";
        if (options_.check_finite)
            throw std::runtime_error(detail);
        log_.warn("position=", event.position, " layer=", node.layer, " node=%", node.id,
                  " op=", node.op, " ", detail);
    }
}

void Report::finish(bool complete) {
    if (options_.format == "text")
        return;
    if (options_.format == "dot") {
        if (!first_)
            out_ << "  }\n";
        out_ << "}\n";
        return;
    }
    out_ << R"(],"complete":)" << (complete ? "true" : "false");
    if (options_.format == "html" && complete)
        lesson(out_);
    out_ << '}';
    if (options_.format == "html")
        out_ << html.substr(split + marker.size());
    out_ << '\n';
}
} // namespace lumen::cli
