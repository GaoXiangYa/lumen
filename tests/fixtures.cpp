#include "gguf_sample.hpp"

#include <filesystem>
#include <fstream>

namespace {
using lumen::test::Sample;

void write_sample(const std::filesystem::path& path, Sample sample) {
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    file << lumen::test::make_gguf(sample);
    file.close();
}
} // namespace

auto main() -> int {
    write_sample("classroom.gguf", Sample::classroom);
    write_sample("tiny.gguf", Sample::normal);
    write_sample("decoder.gguf", Sample::decoder);
    write_sample("deep.gguf", Sample::deep_decoder);
    write_sample("generation.gguf", Sample::generation);
    write_sample("session.gguf", Sample::session);
    write_sample("numeric.gguf", Sample::numeric);
    write_sample("nonfinite.gguf", Sample::nonfinite);
    write_sample("tokenizer.gguf", Sample::tokenizer);
    write_sample("explicit.gguf", Sample::explicit_layers);
    write_sample("moe.gguf", Sample::wrong_arch);
    write_sample("bad-weights.gguf", Sample::bad_weights);
    write_sample("interval.gguf", Sample::zero_interval);
    write_sample("v2.gguf", Sample::wrong_version);
    write_sample("truncated.gguf", Sample::normal);
    std::filesystem::resize_file("truncated.gguf", 100);
}
