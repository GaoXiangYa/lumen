#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace lumen {

// Per model. The byte limit covers FP32 KV and fixed state slots including
// checkpoint hidden vectors. Weights, scratch space and metadata are separate.
struct CacheOptions {
    std::size_t page_tokens = 16;
    std::size_t max_bytes = std::numeric_limits<std::size_t>::max();
    std::size_t max_prefixes = 0; // Opt in to sharing completed prompt pages.
};

struct CacheStats {
    std::size_t page_tokens{}, page_bytes{}, slot_bytes{};
    std::size_t reserved_bytes{}, peak_bytes{};
    std::size_t used_pages{}, used_slots{}, page_reuses{}, slot_reuses{};
    std::size_t prefixes{}, hits{}, reused_tokens{}, evictions{};
};

class CacheExhausted : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

} // namespace lumen
