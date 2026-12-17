#pragma once

#include "evaluation.hpp"

#include <iosfwd>

namespace lumen::eval {
[[nodiscard]] auto read_reference(std::istream& input) -> Reference;
void write_reference(std::ostream& out, const Reference& ref);
void write_report(std::ostream& out, const Report& report, const Reference& ref,
                  Tolerance tolerance, const std::string& build, int threads);
} // namespace lumen::eval
