#pragma once

#include <lumen/cpu_model.hpp>

namespace lumen::cpu {

class StageTimer {
    using Clock = std::chrono::steady_clock;

  public:
    explicit StageTimer(CpuProfile* profile) : profile_{profile} {
        if (profile_) {
            start_ = Clock::now();
        }
    }

    void lap(CpuProfile::Duration CpuProfile::*field) {
        if (profile_) {
            const auto end = Clock::now();
            profile_->*field += end - start_;
            start_ = end;
        }
    }

  private:
    CpuProfile* profile_;
    Clock::time_point start_{};
};

} // namespace lumen::cpu
