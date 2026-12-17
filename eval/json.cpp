#include "json.hpp"

#include <nlohmann/json.hpp>

#include <limits>
#include <stdexcept>

namespace lumen::eval {
namespace {
using Json = nlohmann::json;

auto reason(StopReason value) -> const char* {
    switch (value) {
    case StopReason::eos:
        return "eos";
    case StopReason::context:
        return "context";
    case StopReason::max_new_tokens:
        return "max_new_tokens";
    case StopReason::cancelled:
        return "cancelled";
    }
    throw std::invalid_argument("unknown stop reason");
}

template <typename T> auto number(const Json& value) -> T {
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() > std::numeric_limits<T>::max()) {
        throw std::invalid_argument("expected an unsigned integer in range");
    }
    return value.get<T>();
}

auto ids(const Json& array) -> std::vector<TokenId> {
    if (!array.is_array()) {
        throw std::invalid_argument("expected token array");
    }
    std::vector<TokenId> result;
    for (const auto& id : array) {
        result.push_back(number<TokenId>(id));
    }
    return result;
}

template <typename T> auto nullable(std::optional<T> value) -> Json {
    return value ? Json(*value) : Json(nullptr);
}

auto metadata(const Reference& ref) -> Json {
    return {{"model_sha256", ref.sha256},  {"source", ref.source},
            {"backend", ref.backend},      {"vocab_size", ref.vocab_size},
            {"eos_id", nullable(ref.eos)}, {"prompt", ref.plan.prompt},
            {"context", ref.plan.context}, {"max_new_tokens", ref.plan.max_new_tokens},
            {"top_k", ref.plan.top_k},     {"sampling", "greedy"},
            {"stop", reason(ref.stop)}};
}
} // namespace

auto read_reference(std::istream& input) -> Reference {
    const auto data = Json::parse(input);
    if (data.at("format") != "lumen-reference-v1" || data.at("sampling") != "greedy" ||
        !data.at("frames").is_array()) {
        throw std::invalid_argument("invalid reference format or sampling mode");
    }
    Reference ref;
    data.at("model_sha256").get_to(ref.sha256);
    data.at("source").get_to(ref.source);
    data.at("backend").get_to(ref.backend);
    if (ref.source.empty() || ref.backend.empty() || ref.sha256.size() != 64 ||
        ref.sha256.find_first_not_of("0123456789abcdef") != std::string::npos) {
        throw std::invalid_argument("missing or invalid reference provenance");
    }
    ref.vocab_size = number<std::size_t>(data.at("vocab_size"));
    if (!data.at("eos_id").is_null()) {
        ref.eos = number<TokenId>(data.at("eos_id"));
    }
    ref.plan = {ids(data.at("prompt")), number<std::size_t>(data.at("context")),
                number<std::size_t>(data.at("max_new_tokens")),
                number<std::size_t>(data.at("top_k"))};
    const auto& stop = data.at("stop");
    if (stop == "eos") {
        ref.stop = StopReason::eos;
    } else if (stop == "context") {
        ref.stop = StopReason::context;
    } else if (stop == "max_new_tokens") {
        ref.stop = StopReason::max_new_tokens;
    } else {
        throw std::invalid_argument("invalid reference stop reason");
    }
    for (const auto& row : data.at("frames")) {
        auto& frame = ref.frames.emplace_back();
        frame.ids = ids(row.at("ids"));
        row.at("scores").get_to(frame.scores);
        row.at("hidden").get_to(frame.hidden);
    }
    return ref;
}

void write_reference(std::ostream& out, const Reference& ref) {
    auto data = metadata(ref);
    data["format"] = "lumen-reference-v1";
    auto& frames = data["frames"] = Json::array();
    for (const auto& frame : ref.frames) {
        frames.push_back({{"ids", frame.ids}, {"scores", frame.scores}, {"hidden", frame.hidden}});
    }
    out << data << '\n';
}

void write_report(std::ostream& out, const Report& report, const Reference& ref,
                  Tolerance tolerance, const std::string& build, int threads) {
    Json data{{"format", "lumen-report-v1"},
              {"reference", metadata(ref)},
              {"backend", report.backend.name},
              {"build", build},
              {"threads", threads},
              {"atol", tolerance.absolute},
              {"rtol", tolerance.relative},
              {"max_abs", report.max_absolute},
              {"max_rel", report.max_relative},
              {"first_difference", nullable(report.first_difference)},
              {"passed", !report.first_difference},
              {"generation_match", report.generation_match},
              {"tokens", report.generated.tokens},
              {"stop", reason(report.generated.stop_reason)},
              {"position", report.generated.position}};
    for (const auto& s : report.steps) {
        data["steps"].push_back({{"position", s.position},
                                 {"expected_top", s.expected_top},
                                 {"actual_top", s.actual_top},
                                 {"expected_scores", s.expected_scores},
                                 {"actual_scores", s.actual_scores},
                                 {"layers_compared", s.layers_compared},
                                 {"top_k_match", s.top_k_match},
                                 {"greedy_match", s.expected_top.front() == s.actual_top.front()},
                                 {"count", s.errors.count},
                                 {"max_abs", s.errors.max_absolute},
                                 {"max_rel", s.errors.max_relative},
                                 {"first_bad_id", nullable(s.first_bad_id)},
                                 {"first_bad_layer", nullable(s.first_bad_layer)}});
    }
    out << data.dump(2) << '\n';
}
} // namespace lumen::eval
