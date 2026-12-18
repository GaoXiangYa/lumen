#pragma once

#include <string>

namespace lumen::test {

enum class Sample {
    normal,
    classroom,
    tokenizer,
    numeric,
    nonfinite,
    f16,
    projection,
    decoder,
    fused_decoder,
    deep_decoder,
    bad_mtp,
    generation,
    session,
    unsupported_encoding,
    explicit_layers,
    wrong_arch,
    bad_weights,
    zero_interval,
    wrong_version
};

[[nodiscard]] auto make_gguf(Sample sample = Sample::normal) -> std::string;

} // namespace lumen::test
