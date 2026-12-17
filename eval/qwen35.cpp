#include "qwen35.hpp"

#include <array>
#include <stdexcept>

namespace lumen::eval {

auto qwen35_reference(std::string_view sha256) -> Reference {
    constexpr std::string_view bf16_hash =
        "0725dd436546a8e3cefd6b1841e13262c5ee32c98ec30747e98e508fca6a5565";
    constexpr std::string_view f16_hash =
        "5eed180da446ad3abab6defd4b9775c7fb33cf87530fa742a82e6c8b789421e0";
    if (sha256 != bf16_hash && sha256 != f16_hash) {
        throw std::invalid_argument("no Qwen3.5-0.8B reference for model SHA-256 " +
                                    std::string{sha256});
    }
    struct Expected {
        std::array<TokenId, 5> top;
        std::array<float, 5> scores;
        float zero, eos;
    };
    constexpr std::array<Expected, 5> bf16{{
        {{3709, 198, 95849, 95761, 1710},
         {16.168293F, 14.181410F, 14.010608F, 13.946752F, 13.910212F},
         9.244040F,
         11.638101F},
        {{100590, 95761, 198, 95772, 95849},
         {13.591911F, 13.481937F, 12.879208F, 12.775263F, 12.745752F},
         4.924089F,
         9.692946F},
        {{102612, 108541, 110556, 95849, 97486},
         {17.071173F, 16.782944F, 15.656113F, 15.385226F, 14.886481F},
         5.404445F,
         10.098003F},
        {{97486, 145755, 99470, 103619, 96065},
         {18.072271F, 17.670645F, 16.947983F, 16.305853F, 16.243635F},
         5.767023F,
         8.837297F},
        {{99470, 96239, 104415, 145755, 96891},
         {19.088299F, 17.026276F, 16.321310F, 16.281956F, 16.266165F},
         6.660130F,
         11.027437F},
    }};
    constexpr std::array<Expected, 5> f16{{
        {{3709, 198, 95849, 95761, 1710},
         {16.1660366F, 14.1791649F, 14.0115471F, 13.9501305F, 13.9076996F},
         9.24584579F,
         11.6237106F},
        {{100590, 95761, 198, 95772, 95849},
         {13.586894F, 13.4840069F, 12.8875017F, 12.7745771F, 12.7491798F},
         4.92412472F,
         9.6934824F},
        {{102612, 108541, 110556, 95849, 97486},
         {17.0861664F, 16.7952824F, 15.6804562F, 15.3809681F, 14.9045935F},
         5.39245033F,
         10.0831079F},
        {{97486, 145755, 99470, 103619, 96065},
         {18.0665245F, 17.6862793F, 16.9350567F, 16.3046227F, 16.224762F},
         5.74891424F,
         8.82661629F},
        {{99470, 96239, 104415, 145755, 96891},
         {19.0751534F, 17.0026512F, 16.3239326F, 16.2668114F, 16.2504044F},
         6.6393671F,
         11.0301247F},
    }};
    Reference ref;
    ref.sha256 = sha256;
    ref.source = "llama.cpp 781dbc5ac98921dbdb5e5b2ec5b7a50960e937d4 fp32-kv flash=off threads=4";
    ref.backend = "cpu";
    ref.plan = {{114033, 134780, 96948}, 512, 5, 5};
    ref.vocab_size = 248320;
    ref.eos = 248046;
    ref.stop = StopReason::max_new_tokens;
    for (const auto& row : sha256 == bf16_hash ? bf16 : f16) {
        auto& frame = ref.frames.emplace_back();
        frame.ids.assign(row.top.begin(), row.top.end());
        frame.scores.assign(row.scores.begin(), row.scores.end());
        frame.ids.insert(frame.ids.end(), {0, *ref.eos});
        frame.scores.insert(frame.scores.end(), {row.zero, row.eos});
    }
    return ref;
}
} // namespace lumen::eval
