#pragma once

#include "benchmark.hpp"

namespace lumen::bench {
auto run_scheduled(std::unique_ptr<Backend> model, const Options& options, std::size_t layers,
                   double load_ms) -> Report;
} // namespace lumen::bench
