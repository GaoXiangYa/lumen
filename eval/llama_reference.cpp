#include "llama_reference.hpp"

#include <llama.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lumen::eval {
namespace {
struct Library {
    Library() { llama_backend_init(); }
    ~Library() { llama_backend_free(); }
};
} // namespace

auto record_llama(const std::filesystem::path& path, const Plan& plan, int threads) -> Reference {
    const Library library;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{
        llama_model_load_from_file(path.string().c_str(), mp), llama_model_free};
    if (!model) {
        throw std::runtime_error("llama.cpp could not load the model");
    }
    const auto* vocab = llama_model_get_vocab(model.get());
    const auto count = llama_vocab_n_tokens(vocab);
    const auto eos = llama_vocab_eos(vocab);
    if (plan.context <= plan.prompt.size() ||
        plan.context > static_cast<std::size_t>(llama_model_n_ctx_train(model.get())) ||
        plan.top_k > static_cast<std::size_t>(count)) {
        throw std::invalid_argument("invalid reference context or top-k");
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = static_cast<std::uint32_t>(plan.context);
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = false;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{
        llama_init_from_model(model.get(), cp), llama_free};
    if (!ctx) {
        throw std::runtime_error("llama.cpp could not create a context");
    }
    const auto step = [&](TokenId id) {
        if (id >= static_cast<TokenId>(count)) {
            throw std::out_of_range("invalid reference token ID");
        }
        auto token = static_cast<llama_token>(id);
        if (llama_decode(ctx.get(), llama_batch_get_one(&token, 1)) != 0) {
            throw std::runtime_error("llama.cpp decode failed");
        }
    };
    for (auto id : plan.prompt) {
        step(id);
    }

    Reference ref;
    ref.source =
        "llama.cpp " LUMEN_LLAMA_REVISION " fp32-kv flash=off threads=" + std::to_string(threads);
    ref.backend = "cpu";
    ref.vocab_size = static_cast<std::size_t>(count);
    if (eos >= 0) {
        ref.eos = static_cast<TokenId>(eos);
    }
    ref.plan = plan;
    const auto remaining = plan.context - plan.prompt.size();
    ref.stop = plan.max_new_tokens <= remaining ? StopReason::max_new_tokens : StopReason::context;
    const auto limit = std::min(remaining, plan.max_new_tokens);
    for (std::size_t i = 0; i < limit; ++i) {
        const auto* scores = llama_get_logits_ith(ctx.get(), -1);
        if (!scores ||
            !std::all_of(scores, scores + count, [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("invalid llama.cpp logits");
        }
        // Choose independently of the Lumen sampler and store the full row.
        const auto id = static_cast<TokenId>(std::max_element(scores, scores + count) - scores);
        ref.frames.emplace_back().scores.assign(scores, scores + count);
        if (id == ref.eos) {
            ref.stop = StopReason::eos;
            break;
        }
        if (i + 1 < limit) {
            step(id);
        }
    }
    return ref;
}
} // namespace lumen::eval
