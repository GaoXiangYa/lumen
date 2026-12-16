#pragma once

#include "gguf_sample.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <random>

namespace lumen::test {

// gtest_discover_tests can run cases concurrently. Give each case its own file.
class SampleFile {
  public:
    explicit SampleFile(Sample sample) {
        const auto dir = std::filesystem::path{::testing::TempDir()} /
                         ("lumen-" + std::to_string(std::random_device{}()));
        if (!std::filesystem::create_directory(dir)) {
            throw std::runtime_error("cannot create sample directory");
        }
        path_ = dir / "sample.gguf";
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(path_, std::ios::binary);
        out << make_gguf(sample);
        out.close();
    }
    SampleFile(const SampleFile&) = delete;
    auto operator=(const SampleFile&) -> SampleFile& = delete;
    ~SampleFile() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
        std::filesystem::remove(path_.parent_path(), ec);
    }

    [[nodiscard]] auto path() const -> const std::filesystem::path& { return path_; }

  private:
    std::filesystem::path path_;
};

} // namespace lumen::test
