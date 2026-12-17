#pragma once

#include <lumen/engine.hpp>

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace lumen::eval {

struct Plan {
    std::vector<TokenId> prompt;
    std::size_t context{}, max_new_tokens{}, top_k{};
};

using Layers = std::vector<std::vector<float>>;
using LayerReader = std::function<Layers(const BackendSequence&)>;

struct Frame {
    // Empty ids means dense logits in vocabulary order. A sparse reference
    // must include the true top-k along with any extra diagnostic IDs.
    std::vector<TokenId> ids;
    std::vector<float> scores;
    Layers hidden;
};

struct Reference {
    std::string sha256, source, backend;
    std::size_t vocab_size{};
    std::optional<TokenId> eos;
    Plan plan;
    std::vector<Frame> frames;
    StopReason stop{};
};

struct Tolerance {
    double absolute{}, relative{};
};

struct Errors {
    double max_absolute{}, max_relative{};
    std::size_t count{};
    std::optional<std::size_t> first_bad;
};

struct Decision {
    std::size_t position{};
    std::vector<TokenId> expected_top, actual_top;
    std::vector<float> expected_scores, actual_scores;
    std::size_t layers_compared{};
    Errors errors;
    std::optional<TokenId> first_bad_id;
    std::optional<std::size_t> first_bad_layer;
    bool top_k_match{};
};

struct Report {
    BackendInfo backend;
    std::vector<Decision> steps;
    double max_absolute{}, max_relative{};
    std::optional<std::size_t> first_difference;
    GenerationResult generated;
    bool generation_match{};
};

[[nodiscard]] auto record(Backend& backend, const Plan& plan,
                          const LayerReader& layers = {}) -> Reference;
[[nodiscard]] auto evaluate(std::unique_ptr<Backend> backend, const Reference& ref,
                            Tolerance tolerance, const LayerReader& layers = {}) -> Report;
[[nodiscard]] auto compare(std::span<const float> expected, std::span<const float> actual,
                           Tolerance tolerance) -> Errors;

} // namespace lumen::eval
