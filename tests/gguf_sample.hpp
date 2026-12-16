#pragma once

#include <string>

namespace lumen::test {

enum class Sample {
    normal,
    explicit_layers,
    wrong_arch,
    bad_weights,
    zero_interval,
    wrong_version
};

[[nodiscard]] auto make_gguf(Sample sample = Sample::normal) -> std::string;

} // namespace lumen::test
