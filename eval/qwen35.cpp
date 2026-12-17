#include "qwen35.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace lumen::eval {

auto qwen35_reference(std::string_view sha256) -> Reference {
    constexpr std::string_view bf16_hash =
        "0725dd436546a8e3cefd6b1841e13262c5ee32c98ec30747e98e508fca6a5565";
    constexpr std::string_view f16_hash =
        "5eed180da446ad3abab6defd4b9775c7fb33cf87530fa742a82e6c8b789421e0";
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
    // Fresh exports from the pinned converter and CPU reference (see eval/README.md).
    constexpr std::string_view bf16_native_hash =
        "b49f9aa3a61b46bed2d275f8f1d8378bdb9cddc0b7f83143368ef42744bec724";
    constexpr std::array<Expected, 5> bf16_native{{
        {{3709, 198, 95849, 95761, 1710},
         {16.1668148F, 14.191906F, 14.0175581F, 13.9481983F, 13.9194002F},
         9.23690033F,
         11.6329746F},
        {{100590, 95761, 198, 95772, 95849},
         {13.5892944F, 13.4782181F, 12.8920107F, 12.7737093F, 12.7521801F},
         4.89568806F,
         9.69778824F},
        {{102612, 108541, 110556, 95849, 97486},
         {17.0833855F, 16.7915649F, 15.6912661F, 15.376688F, 14.8821039F},
         5.38377666F,
         10.0808077F},
        {{97486, 145755, 99470, 103619, 96065},
         {18.074028F, 17.6868629F, 16.9339371F, 16.3176956F, 16.2307568F},
         5.7385149F,
         8.81026649F},
        {{99470, 96239, 104415, 145755, 96891},
         {19.0765038F, 16.9928741F, 16.3164558F, 16.2651043F, 16.2541275F},
         6.62255192F,
         11.0237408F},
    }};
    constexpr std::string_view f16_native_hash =
        "baff141b008cc17319489fefa83c8f6b8a8c306fa2a4f91dd7ece1713b337123";
    constexpr std::array<Expected, 5> f16_native{{
        {{3709, 198, 95849, 95761, 1710},
         {16.1640549F, 14.1784286F, 14.0068684F, 13.9484329F, 13.9081955F},
         9.24755478F,
         11.621582F},
        {{100590, 95761, 198, 95772, 95849},
         {13.5874643F, 13.484376F, 12.8894691F, 12.7766285F, 12.7488756F},
         4.92546844F,
         9.69369316F},
        {{102612, 108541, 110556, 95849, 97486},
         {17.0848236F, 16.7919521F, 15.6789169F, 15.3836432F, 14.9024792F},
         5.39311695F,
         10.084343F},
        {{97486, 145755, 99470, 103619, 96065},
         {18.0664597F, 17.6856155F, 16.9323807F, 16.3033028F, 16.2236328F},
         5.7492609F,
         8.82723427F},
        {{99470, 96239, 104415, 145755, 96891},
         {19.0761967F, 17.0037708F, 16.3210716F, 16.2670479F, 16.2509079F},
         6.64018488F,
         11.0319481F},
    }};
    struct Sample {
        std::string_view hash;
        std::span<const Expected> rows;
    };
    const std::array samples{Sample{bf16_hash, bf16}, Sample{f16_hash, f16},
                             Sample{bf16_native_hash, bf16_native},
                             Sample{f16_native_hash, f16_native}};
    const auto sample = std::ranges::find(samples, sha256, &Sample::hash);
    if (sample == samples.end()) {
        throw std::invalid_argument("no Qwen3.5-0.8B reference for model SHA-256 " +
                                    std::string{sha256});
    }
    Reference ref;
    ref.sha256 = sha256;
    ref.source = "llama.cpp 781dbc5ac98921dbdb5e5b2ec5b7a50960e937d4 fp32-kv flash=off threads=4";
    ref.backend = "cpu";
    ref.plan = {{114033, 134780, 96948}, 512, 5, 5};
    ref.vocab_size = 248320;
    ref.eos = 248046;
    ref.stop = StopReason::max_new_tokens;
    for (const auto& row : sample->rows) {
        auto& frame = ref.frames.emplace_back();
        frame.ids.assign(row.top.begin(), row.top.end());
        frame.scores.assign(row.scores.begin(), row.scores.end());
        frame.ids.insert(frame.ids.end(), {0, *ref.eos});
        frame.scores.insert(frame.scores.end(), {row.zero, row.eos});
    }
    return ref;
}
} // namespace lumen::eval
