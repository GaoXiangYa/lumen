#pragma once

#include "evaluation.hpp"
#include <lumen/cpu_model.hpp>

namespace lumen::eval {

// LayerTrace borrows sequence storage. Copy only the hidden vectors at each
// decision, before the next step can invalidate them.
inline auto cpu_layers(const BackendSequence& sequence) -> Layers {
    const auto& cpu = dynamic_cast<const CpuSequence&>(sequence);
    Layers hidden;
    for (std::size_t i = 0; i < cpu.layer_count(); ++i) {
        const auto values = cpu.layer(i).hidden;
        hidden.emplace_back(values.begin(), values.end());
    }
    return hidden;
}
} // namespace lumen::eval
