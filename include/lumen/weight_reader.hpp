#pragma once

#include <ggufpp/file.hpp>

#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace lumen {

// Reads a single tensor or a contiguous slice in GGUF storage order.
// Both the starting offset and the destination size count elements, not bytes.
class WeightReader {
  public:
    explicit WeightReader(const std::filesystem::path& path) : file_{ggufpp::File::open(path)} {}

    [[nodiscard]] static auto supports(ggufpp::tensor_type type) noexcept -> bool;
    static void check_encoding(const ggufpp::tensor_info& tensor);

    [[nodiscard]] auto document() const noexcept -> const ggufpp::Document& {
        return file_.document();
    }
    [[nodiscard]] auto load(std::string_view name) -> std::vector<float>;
    void read(std::string_view name, std::uint64_t first, std::span<float> destination);
    // Preserve the original BF16 or IEEE F16 bits for packed CPU kernels.
    void read_half(std::string_view name, std::uint64_t first,
                   std::span<std::uint16_t> destination);

  private:
    [[nodiscard]] auto lookup(std::string_view name) const -> const ggufpp::tensor_info&;
    auto checked_slice(std::string_view name, std::uint64_t first,
                       std::size_t count) const -> const ggufpp::tensor_info&;
    ggufpp::File file_;
};

} // namespace lumen
