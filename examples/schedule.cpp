// Run with the tiny deep.gguf fixture, or a Qwen3.5 GGUF with context >= 16.
#include <lumen/engine.hpp>

#include <array>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: lumen-schedule MODEL.gguf\n";
        return 2;
    }
    try {
        lumen::Engine engine{argv[1],
                             {.max_sequences = 2, .max_batched_tokens = 4, .prefill_chunk = 3}};
        lumen::GenerationOptions options;
        options.max_new_tokens = 3;
        const auto a = engine.submit(std::array<lumen::TokenId, 12>{}, options);
        options.max_new_tokens = 1;
        const auto b = engine.submit(std::array<lumen::TokenId, 1>{1}, options);

        for (std::size_t round = 1; engine.has_pending_requests(); ++round) {
            for (const auto& event : engine.step()) {
                if (event.error)
                    std::rethrow_exception(event.error);
                std::cout << "round=" << round << " id=" << event.id << " phase="
                          << (event.phase == lumen::Phase::prefill ? "prefill" : "decode")
                          << " processed=" << event.processed << " position=" << event.position;
                if (event.token)
                    std::cout << " token=" << *event.token;
                if (event.stop_reason == lumen::StopReason::cancelled)
                    std::cout << " cancelled";
                else if (event.finished())
                    std::cout << " finished";
                std::cout << '\n';

                // step() returned all events. It is now safe to submit more work.
                if (event.id == b && event.finished()) {
                    options.max_new_tokens = 3;
                    (void)engine.submit(std::array<lumen::TokenId, 2>{0, 1}, options);
                }
            }
            if (round == 2)
                (void)engine.cancel(a);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
