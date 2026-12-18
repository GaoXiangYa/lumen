#pragma once

#include "diagnostics.hpp"
#include <lumen/trace.hpp>

namespace lumen::cli {
struct ReportOptions {
    std::string_view format = "text";
    std::optional<std::size_t> layer;
    bool check_finite = false;
    bool values = false;
    bool memory = false;
};

// One stream per invocation. Structured reports are closed even on a failed step.
class Report {
  public:
    Report(std::ostream& out, const Diagnostics& log, ReportOptions options, bool trace);
    void graph_node(const GraphNodeView& node);
    void observe(const OperatorTrace& event);
    void finish(bool complete);

  private:
    std::ostream& out_;
    const Diagnostics& log_;
    ReportOptions options_;
    bool first_ = true;
    std::size_t last_node_ = 0;
    OperatorTrace::Clock::time_point origin_;
    void separate();
};
} // namespace lumen::cli
